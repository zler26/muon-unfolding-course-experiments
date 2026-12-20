import hashlib,time
from pathlib import Path
import torch
import torch.nn.functional as F
from core import digest,cpu_tree
from state import capture as base_capture,restore as base_restore
from multi_models import route
from policy import Optimizer,lr_at,choose_policy
from util import save,read,sha,save_tensor

ATTRS=('policy_label','policy_scale','refreshes','reference_examples','reference_seconds','degenerate','unmatched','negative_selected','selected_counts','last_record')
def capture(model,main,aux,loader):return dict(**base_capture(model,main,aux,loader.gen),policy_state={k:cpu_tree(getattr(main,k)) for k in ATTRS})
def restore(v,model,main,aux,loader):
    base_restore(v,model,main,aux,loader.gen)
    for k,value in v['policy_state'].items():setattr(main,k,cpu_tree(value))
def optimizers(model,seed):
    main=Optimizer(route(model),seed);ids={id(p) for p in main.named.values()}
    aux=torch.optim.AdamW([p for p in model.parameters() if id(p) not in ids],lr=.0002,betas=(.9,.999),eps=1e-8,weight_decay=0.,foreach=False,fused=False)
    return main,aux

def update(model,main,aux,loader,iterator,u,method,c,health=lambda:None,exercise_all=False):
    health()
    try:x,y=next(iterator)
    except StopIteration:iterator=iter(loader);x,y=next(iterator)
    if main.updates+1!=u:raise AssertionError('Main update index mismatch')
    main.param_groups[0]['lr']=lr_at(u,c['main_peak_lr'],c);aux.param_groups[0]['lr']=lr_at(u,c['aux_peak_lr'],c)
    model.train();model.zero_grad(set_to_none=True);loss=F.cross_entropy(model(x).float(),y)
    if not bool(torch.isfinite(loss)):raise FloatingPointError('Nonfinite training loss')
    loss.backward()
    if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in model.parameters()):raise FloatingPointError('Nonfinite training gradient')
    sources,standards=main.prepare()
    if exercise_all:
        from core import LABELS
        for label in LABELS:main.candidate(sources,standards,label)
    aux.step();spec=c['methods'][method];record=None
    if spec['kind']=='raw':main.policy_label=spec['label'];main.policy_scale=1.
    elif u>c['prefix'] and (u-c['prefix']-1)%c['refresh']==0:
        record=choose_policy(model,main,aux,loader,sources,standards,method,u,c,health)
    else:
        if spec['kind']=='fixed_kl':main.policy_label=spec['label']
    d=main.candidate(sources,standards,main.policy_label);main.commit(d,main.param_groups[0]['lr']*main.policy_scale);model.zero_grad(set_to_none=True)
    trace=digest((loader.last_indices.tolist(),loader.gen.get_state()))
    sampled=digest((x,y)) if u%c['unit']==0 else None
    return iterator,dict(loss=float(loss.detach()),examples=len(y),data_identity_sha256=trace,sampled_batch_sha256=sampled,record=record)

def evaluate(model,images,labels,mean,std,health=lambda:None,batch=256):
    modes={n:m.training for n,m in model.named_modules()};model.eval();loss=0.;correct=0;count=0
    try:
        with torch.no_grad():
            for start in range(0,len(labels),batch):
                health();z=model((images[start:start+batch]-mean)/std).float().cpu();y=labels[start:start+batch].cpu()
                if not bool(torch.isfinite(z).all()):raise FloatingPointError('Nonfinite evaluation logits')
                loss+=float(F.cross_entropy(z.double(),y,reduction='sum'));correct+=int((z.argmax(1)==y).sum());count+=len(y)
    finally:
        for n,m in model.named_modules():m.training=modes[n]
    if count!=len(labels) or count==0:raise AssertionError('Evaluation sample count mismatch')
    return dict(accuracy=correct/count,CE=loss/count,examples=count,TTA=False)

def checkpoint(path,job,model,main,aux,loader,c,manifest_hash,trace):
    v=dict(**capture(model,main,aux,loader),task=job['task'],seed=job['seed'],method=job['method'],updates=main.updates,data_identity=dict(cache=loader.cache_sha256,split=loader.split_sha256),source_manifest_sha256=manifest_hash,data_trace_sha256=trace)
    h=save_tensor(v,path);meta=dict(path=str(path),sha256=h,state_sha256=digest(v),updates=main.updates);save(Path(path).with_suffix('.json'),meta);return meta

def discarded_preflight(model,main,aux,loader,c,health=lambda:None):
    initial=capture(model,main,aux,loader);before=digest(initial);last=loader.last_indices;rows=[]
    try:
        main.updates=c['prefix'];iterator=iter(loader)
        for u in (c['prefix']+1,c['prefix']+2):
            if u==c['prefix']+2:main.policy_label='0,3'
            iterator,row=update(model,main,aux,loader,iterator,u,'kl_select',c,health,exercise_all=u==c['prefix']+1);rows.append(dict(loss=row['loss'],examples=row['examples'],selection=row['record']))
        # Even an untrained/saturated model with tiny KL must exercise eval-mode A1 backward.
        x,y=next(iter(loader));model.eval();health()
        gradients=torch.autograd.grad(F.cross_entropy(model(x).float(),y),tuple(main.named.values()))
        if any(not bool(torch.isfinite(g).all()) for g in gradients):raise FloatingPointError('Nonfinite eval reference backward')
        v=evaluate(model,loader.validation_images[:c['batch']],loader.validation_labels[:c['batch']],loader.mean,loader.std,health,batch=c['batch'])
    finally:restore(initial,model,main,aux,loader);loader.last_indices=last
    if digest(capture(model,main,aux,loader))!=before:raise AssertionError('Discarded preflight changed initialization')
    return dict(status='preflight_passed',formal_training_updates=0,discarded_actual_updates=2,all7_unfoldings_exercised=True,eval_reference_backward_passed=True,second_update_forced_fold03_for_compatibility=True,restored_exactly=True,rows=rows,validation_smoke=v,spatial_convolutions=len(main.named))

def train(job,model,main,aux,loader,c,d,manifest_hash,health=lambda:None,progress=lambda **v:None,prefix=None):
    d=Path(d);d.mkdir(parents=True,exist_ok=True);tick=time.time();is_prefix=job['kind']=='prefix';first=1 if is_prefix else c['prefix']+1;last=c['prefix'] if is_prefix else c['total']
    if main.updates!=first-1:raise AssertionError('Wrong starting optimizer state')
    start_model=digest(model.state_dict());start_gen=digest(loader.gen.get_state());iterator=iter(loader);trace=hashlib.sha256();curve=[];weighted=0.;count=0;snapshots=[]
    for u in range(first,last+1):
        iterator,row=update(model,main,aux,loader,iterator,u,job['method'],c,health);trace.update(row['data_identity_sha256'].encode());weighted+=row['loss']*row['examples'];count+=row['examples']
        if row['record'] is not None:
            with (d/'selection.jsonl').open('a',encoding='utf8') as f:
                import json
                f.write(json.dumps(row['record'],allow_nan=False)+'\n')
        if u%20==0 or u==last:
            elapsed=time.time()-tick;rate=(u-first+1)/max(elapsed,1e-9);progress(stage='prefix' if is_prefix else 'training',updates=u,epoch=u/c['unit'],remaining_updates=last-u,last_loss=row['loss'],learning_rate=main.param_groups[0]['lr'],policy_label=main.policy_label,policy_scale=main.policy_scale,estimated_training_seconds_remaining=(last-u)/rate)
        if u%c['unit']==0:
            if count!=c['train_examples']:raise AssertionError('Epoch sample count mismatch')
            epoch=u//c['unit'];entry=dict(epoch=epoch,updates=u,train_CE=weighted/count,sampled_last_batch_sha256=row['sampled_batch_sha256']);weighted=0.;count=0
            if not is_prefix and (epoch%c['validation_every_epochs']==0 or u==last):
                progress(stage='validation',epoch=epoch,updates=u,remaining_updates=last-u)
                entry['validation']=evaluate(model,loader.validation_images,loader.validation_labels,loader.mean,loader.std,health,batch=c['batch'])
            curve.append(entry);save(d/'curve.json',curve)
        if is_prefix and u==last:
            cp=checkpoint(d/'checkpoint.pt',job,model,main,aux,loader,c,manifest_hash,trace.hexdigest())
            return dict(status='complete',**job,updates=u,checkpoint=cp,initial_model_sha256=start_model,data_identity=dict(cache=loader.cache_sha256,split=loader.split_sha256),seconds=time.time()-tick,formal_training_updates=u)
        if not is_prefix and u//c['unit'] in c['save_epochs'] and u%c['unit']==0:
            snapshots.append(checkpoint(d/f'snapshot_{u}.pt',job,model,main,aux,loader,c,manifest_hash,trace.hexdigest()))
    # Only final epoch100; no best-epoch or TEST-driven selection.
    validation=curve[-1]['validation'];progress(stage='final_test',updates=last,epoch=last/c['unit'],remaining_updates=0)
    from resnet_data import load_source
    source,cache_hash=load_source(job['task'])
    if cache_hash!=loader.cache_sha256:raise AssertionError('Final test cache changed')
    device=next(model.parameters()).device;images=source['test_images'].permute(0,3,1,2).contiguous().to(device).float()/255;labels=source['test_labels'].to(device)
    test=evaluate(model,images,labels,loader.mean,loader.std,health,batch=c['batch'])
    return dict(status='complete',**job,updates=last,continuation_updates=last-c['prefix'],formal_training_updates=last-c['prefix'],prefix=prefix,
        initial_model_sha256=start_model,final_model_sha256=digest(model.state_dict()),initial_data_RNG_sha256=start_gen,data_identity=dict(cache=loader.cache_sha256,split=loader.split_sha256),continuation_data_trace_sha256=trace.hexdigest(),validation=validation,test=test,test_evaluations=1,
        snapshots=snapshots,policy_diagnostics={k:cpu_tree(getattr(main,k)) for k in ATTRS if k!='last_record'},max_direction_norm_error=main.max_norm_error,seconds=time.time()-tick,
        selection='Final epoch100 VAL accuracy primary; official TEST once per run exploratory; no best-epoch/LR/TEST selection',equal_budget='Same main B0 steps; extra reference passes differ, compute/time not equalized')
