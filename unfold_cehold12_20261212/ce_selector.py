"""Finite TRAIN CE trial steps. Always keep positive scheduled multiplier1."""
import random,time
import numpy as np
import torch
from core import LABELS,digest
from numerical import ce
from augmentation import cpu_reference

def pick(scores):
    best=max(scores.values())
    return next(k for k in LABELS if scores[k]>=best-1e-12)

def reference(loader,seed,u,batch):
    gen=torch.Generator().manual_seed(261212721+seed*100003+u*101)
    exclude=set(loader.last_indices.tolist())
    ids=torch.tensor([i for i in torch.randperm(len(loader.train_images),generator=gen).tolist() if i not in exclude][:batch])
    if len(ids)!=batch or set(ids.tolist())&exclude:raise AssertionError('A sampling failed')
    shifts=torch.randint(0,9,(batch,2),generator=gen);flips=torch.rand(batch,generator=gen)<.5
    x=cpu_reference(loader.train_images[ids.to(loader.device)].cpu(),shifts,flips,loader.mean.cpu(),loader.std.cpu()).to(loader.device)
    y=loader.train_labels[ids.to(loader.device)]
    return x,y,dict(train_positions=ids.tolist(),original_indices=loader.original_indices[ids].tolist(),tensor_sha256=digest((x,y)),private_seed=261212721+seed*100003+u*101)

@torch.no_grad()
def choose(model,main,aux,loader,sources,standards,method,u,c,opt,health=lambda:None):
    if method!='select_ce':raise ValueError(method)
    tick=time.time();weights={n:p.detach().cpu().clone() for n,p in main.named.items()};buffers={n:b.clone() for n,b in model.named_buffers()}
    modes={n:m.training for n,m in model.named_modules()};cpu=torch.get_rng_state().clone();device=next(model.parameters()).device
    drng=torch.npu.get_rng_state(device.index).clone() if device.type=='npu' else None
    py=random.getstate();npstate=np.random.get_state();gen=loader.gen.get_state().clone();last=loader.last_indices
    grads={n:p.grad for n,p in model.named_parameters()};gh=digest(grads);mh=digest(model.state_dict());oh=digest((main.state_dict(),aux.state_dict(),main.updates));maxnorm=main.max_norm_error
    def reset():
        for n,p in main.named.items():p.copy_(weights[n].to(p.device))
        for n,b in model.named_buffers():b.copy_(buffers[n])
        model.eval();torch.set_rng_state(cpu)
        if drng is not None:torch.npu.set_rng_state(drng,device.index)
    try:
        x,y,meta=reference(loader,main.seed,u,opt['selector_A_batch']);reset();health();base=ce(model(x).float().cpu(),y)
        scores={};losses={};eta=main.param_groups[0]['lr']
        for k in LABELS:
            health();reset();d=main.candidate(sources,standards,k)
            for n,p in main.named.items():p.add_(d[n],alpha=-eta)
            loss=ce(model(x).float().cpu(),y)
            if not np.isfinite(loss):raise FloatingPointError('Nonfinite A CE')
            losses[k]=loss;scores[k]=base-loss
        selected=pick(scores)
        record=dict(update=u,method=method,selected=selected,multiplier=1.,zero_main=False,scores=scores,A_CE_before=base,A_CE_after=losses,
            all_nonpositive=max(scores.values())<=0,A=meta,excluded_B0=last.tolist(),reference_forward_calls=8,reference_example_visits=8*len(y),
            selection_rule='max actual finite CE gain; LABELS order within1e-12; keep positive scheduled step even if all negative',
            A_exclusion_scope='current B0 only; future training batches may overlap TRAIN A',seconds=time.time()-tick)
    finally:
        reset()
        for n,m in model.named_modules():m.training=modes[n]
        torch.set_rng_state(cpu)
        if drng is not None:torch.npu.set_rng_state(drng,device.index)
        random.setstate(py);np.random.set_state(npstate);loader.gen.set_state(gen);loader.last_indices=last;main.max_norm_error=maxnorm
        if digest(model.state_dict())!=mh or digest({n:p.grad for n,p in model.named_parameters()})!=gh:raise AssertionError('Reference changed model/gradient')
        if any(p.grad is not grads[n] for n,p in model.named_parameters()):raise AssertionError('Reference replaced gradient')
        if digest((main.state_dict(),aux.state_dict(),main.updates))!=oh:raise AssertionError('Reference changed optimizer')
    record['common_state_restored_exactly']=True
    main.refreshes+=1;main.reference_examples+=len(y);main.reference_seconds+=record['seconds'];main.negative_selected+=int(record['all_nonpositive']);main.last_record=record
    return record
