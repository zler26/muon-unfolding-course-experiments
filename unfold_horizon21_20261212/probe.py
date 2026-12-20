"""One-step A prediction versus paired H-step continuations; no adaptive step search."""
import random,time,math
import numpy as np
import torch
import torch.nn.functional as F
from core import LABELS,digest,cpu_tree
from engine import capture,restore
from policy import lr_at
from numerical import ce,kl
from augmentation import cpu_reference

def winner(scores):
    best=max(scores.values())
    return next(k for k in LABELS if scores[k]>=best-1e-12)

def correlation(a,b):
    def ranks(x):
        return [sum(y<v for y in x)+(sum(y==v for y in x)-1)/2 for v in x]
    x,y=np.array(ranks(a)),np.array(ranks(b))
    if np.std(x)==0 or np.std(y)==0:return None
    return float(np.corrcoef(x,y)[0,1])

def metrics(z,y):
    return dict(CE=ce(z,y),accuracy=float((z.argmax(1)==y.cpu()).double().mean()),examples=len(y))

@torch.no_grad()
def logits(model,batch,chunk=256):
    modes={n:m.training for n,m in model.named_modules()};model.eval()
    try:
        z=torch.cat([model(x).float().cpu() for x in batch[0].split(chunk)])
        if not bool(torch.isfinite(z).all()):raise FloatingPointError('Nonfinite evaluation')
        return z
    finally:
        for n,m in model.named_modules():m.training=modes[n]

def prepare_update(model,main,aux,batch,u,c):
    x,y=batch[:2];model.train();model.zero_grad(set_to_none=True)
    main.param_groups[0]['lr']=lr_at(u,c['main_peak_lr'],c)
    aux.param_groups[0]['lr']=lr_at(u,c['aux_peak_lr'],c)
    loss=F.cross_entropy(model(x).float(),y)
    if not bool(torch.isfinite(loss)):raise FloatingPointError('Nonfinite loss')
    loss.backward()
    if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in model.parameters()):raise FloatingPointError('Nonfinite gradient')
    sources,standards=main.prepare();aux.step()
    return sources,standards,float(loss.detach())

def plan_batches(loader,horizon):
    iterator=iter(loader);rows=[]
    for _ in range(horizon):
        x,y=next(iterator)
        rows.append((x.cpu(),y.cpu(),loader.last_indices.clone(),loader.gen.get_state().clone()))
    return rows

def diagnostic(model,main,aux,loader,c,A,B,plan,health=lambda:None,progress=lambda **v:None,lock=lambda v:None,checkpoints=(1,5,20)):
    start=capture(model,main,aux,loader);initial_hash=digest(start);last=loader.last_indices
    start_u=main.updates;device=next(model.parameters()).device;horizon=len(plan)
    if max(checkpoints)!=horizon:raise ValueError('Horizon mismatch')
    tick=time.time();rows={};scores={};linear={};step1A={};selection=None
    try:
        # Compute first backward/EMA/aux only once, shared by every candidate.
        x,y,ids,gen=plan[0];loader.gen.set_state(gen);loader.last_indices=ids
        sources,standards,first_loss=prepare_update(model,main,aux,(x.to(device),y.to(device)),start_u+1,c)
        model.zero_grad(set_to_none=True)
        common=capture(model,main,aux,loader);common_hash=digest(common)
        eta=lr_at(start_u+1,c['main_peak_lr'],c)
        A0=logits(model,A);base_A=ce(A0,A[1])
        # Original linear Q1 retained as a secondary predictor, no extra update.
        modes={n:m.training for n,m in model.named_modules()};model.eval()
        with torch.enable_grad():
            loss=F.cross_entropy(model(A[0]).float(),A[1]);g=torch.autograd.grad(loss,tuple(main.named.values()))
        for n,m in model.named_modules():m.training=modes[n]
        gs=[v.detach().cpu().double() for v in g];del g,loss
        for k in LABELS:
            progress(stage='A_scoring',label=k,step=0,total=horizon)
            health();restore(common,model,main,aux,loader)
            d=main.candidate(sources,standards,k)
            linear[k]=eta*sum(float((gg*v.detach().cpu().double()).sum()) for gg,v in zip(gs,d.values()))
            main.policy_label=k;main.commit(d,eta);model.zero_grad(set_to_none=True)
            z=logits(model,A);scores[k]=base_A-ce(z,A[1]);step1A[k]=dict(gain=scores[k],KL=kl(A0,z))
        selection=dict(finite=winner(scores),linear=winner(linear),finite_scores=scores,linear_scores=linear,
            all_finite_nonpositive=max(scores.values())<=0,all_linear_nonpositive=max(linear.values())<=0,
            multiplier=1.,zero_candidate=False,tie_rule='LABELS order within 1e-12; prefer0',A=step1A,
            locked_before_any_B_evaluation=True,common_state_sha256=common_hash)
        lock(selection) # Persist before any B result can influence selection.
        restore(start,model,main,aux,loader);baseline_z=logits(model,B);baseline=metrics(baseline_z,B[1])
        for label,tag in [(k,k) for k in LABELS]+[('0','0_repeat')]:
            health();restore(common,model,main,aux,loader)
            if digest(capture(model,main,aux,loader))!=common_hash:raise AssertionError('Branch restoration differs')
            main.policy_label=label;main.commit(main.candidate(sources,standards,label),eta);model.zero_grad(set_to_none=True)
            row=dict(label=label,first_train_CE=first_loss,endpoints={},batch_sha256=[])
            for step in range(1,horizon+1):
                health()
                if step>1:
                    x,y,ids,gen=plan[step-1];loader.gen.set_state(gen);loader.last_indices=ids
                    ss,dd,loss=prepare_update(model,main,aux,(x.to(device),y.to(device)),start_u+step,c)
                    main.commit(main.candidate(ss,dd,label),lr_at(start_u+step,c['main_peak_lr'],c));model.zero_grad(set_to_none=True)
                row['batch_sha256'].append(digest(plan[step-1]))
                progress(stage='branch',label=tag,step=step,total=horizon)
                if step in checkpoints:
                    z=logits(model,B);m=metrics(z,B[1]);m['CE_gain']=baseline['CE']-m['CE'];m['KL_from_initial']=kl(baseline_z,z)
                    m['model_sha256']=digest(model.state_dict());row['endpoints'][str(step)]=m
            rows[tag]=row
        if any(r['batch_sha256']!=rows['0']['batch_sha256'] for r in rows.values()):raise AssertionError('Unpaired training batches')
        comparisons={}
        for h in checkpoints:
            gains={k:rows[k]['endpoints'][str(h)]['CE_gain'] for k in LABELS};best=winner(gains);random_mean=sum(gains.values())/7
            comparisons[str(h)]=dict(gains=gains,random_expectation=random_mean,posthoc_oracle=best,
                finite_selected_gain=gains[selection['finite']],linear_selected_gain=gains[selection['linear']],
                finite_minus_muon=gains[selection['finite']]-gains['0'],finite_minus_random=gains[selection['finite']]-random_mean,
                linear_minus_muon=gains[selection['linear']]-gains['0'],linear_minus_random=gains[selection['linear']]-random_mean,
                finite_regret=max(gains.values())-gains[selection['finite']],candidate_spread=max(gains.values())-min(gains.values()),
                finite_spearman=correlation(list(scores.values()),[gains[k] for k in LABELS]),
                linear_spearman=correlation(list(linear.values()),[gains[k] for k in LABELS]),
                repeat0_CE_difference=rows['0_repeat']['endpoints'][str(h)]['CE']-rows['0']['endpoints'][str(h)]['CE'])
        report=dict(status='complete',start_update=start_u,horizon=horizon,selection=selection,baseline_B=baseline,branches=rows,
            comparisons=comparisons,formal_training_updates=0,discarded_branch_updates=8*horizon,
            shared_first_backward_aux=True,matched_training_batches=True,seconds=time.time()-tick)
    finally:
        restore(start,model,main,aux,loader);loader.last_indices=last
    if digest(capture(model,main,aux,loader))!=initial_hash:raise AssertionError('Diagnostic changed original snapshot')
    report['initial_state_restored_exactly']=True
    return report

def reference_batches(loader,plan,seed):
    excluded=set(i for row in plan for i in row[2].tolist());gen=torch.Generator().manual_seed(261212721+seed)
    ids=torch.tensor([i for i in torch.randperm(len(loader.train_labels),generator=gen).tolist() if i not in excluded][:256])
    sh=torch.randint(0,9,(len(ids),2),generator=gen);fl=torch.rand(len(ids),generator=gen)<.5
    x=cpu_reference(loader.train_images[ids.to(loader.device)].cpu(),sh,fl,loader.mean.cpu(),loader.std.cpu()).to(loader.device)
    A=(x,loader.train_labels[ids.to(loader.device)])
    bg=torch.Generator().manual_seed(261212722+seed);bid=torch.randperm(len(loader.validation_labels),generator=bg)[:768]
    B=((loader.validation_images[bid.to(loader.device)]-loader.mean)/loader.std,loader.validation_labels[bid.to(loader.device)])
    if len(ids)!=256 or len(bid)!=768 or set(ids.tolist())&excluded:raise AssertionError('Reference allocation/leakage')
    if set(loader.original_indices.tolist())&set(loader.validation_original_indices[bid].tolist()):raise AssertionError('B overlaps TRAIN')
    return A,B,dict(A_train_positions=ids.tolist(),A_original_indices=loader.original_indices[ids].tolist(),
        B_validation_positions=bid.tolist(),B_original_indices=loader.validation_original_indices[bid].tolist(),
        excluded_all20_B0_positions=sorted(excluded),A_sha256=digest(A),B_sha256=digest(B),B_source='fixed768heldoutVAL_no_augmentation',
        A_disjoint_all_B0=not bool(set(ids.tolist())&excluded),B_disjoint_TRAIN=True)
