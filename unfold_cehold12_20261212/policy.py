"""Training-time KL control. One proposal source per step; references never advance RNG/BN."""
import hashlib,math,random,time
import numpy as np
import torch
import torch.nn.functional as F
from core import Geometry as Base,LABELS,unfold,fold,ns5,digest
from stable_geometry import directions,match,norm
from numerical import kl,ce,calibrated_step,pick
from augmentation import cpu_reference

def lr_at(u,peak,c):
    if not 1<=u<=c['total']:raise ValueError('Schedule bounds')
    return peak*u/c['warm'] if u<=c['warm'] else .5*peak*(1+math.cos(math.pi*(u-c['warm'])/(c['total']-c['warm'])))

class Optimizer(Base):
    def __init__(self,named,seed):
        super().__init__(named,seed);self.policy_label='0';self.policy_scale=1.;self.refreshes=0;self.reference_examples=0;self.reference_seconds=0.;self.degenerate=0;self.unmatched=0;self.negative_selected=0;self.selected_counts={};self.last_record=None
    @torch.no_grad()
    def prepare(self):
        sources={};standards={};u=self.updates+1
        for n,p in self.named.items():
            if p.grad is None or not bool(torch.isfinite(p.grad).all()):raise FloatingPointError('Missing/nonfinite main gradient')
            beta=self.param_groups[0]['momentum'];st=self.state[p];buf=st.setdefault('momentum_buffer',torch.zeros_like(p));buf.mul_(beta).add_(p.grad.float(),alpha=1-beta)
            source=buf.mul(beta).add(p.grad.float(),alpha=1-beta);sources[n]=source;standards[n]=directions(source)['0'];st['step']=u
        return sources,standards
    @torch.no_grad()
    def candidate(self,sources,standards,label):
        out={}
        for n,source in sources.items():
            if label=='0':d=standards[n]
            else:
                m,order=unfold(source,label);d=match(fold(ns5(m),source.shape,order),standards[n])
            error=abs(float(norm(d)-norm(standards[n])))/max(float(norm(standards[n])),1e-30)
            if error>1e-5 or not bool(torch.isfinite(d).all()):raise FloatingPointError('Direction norm/finite guard')
            self.max_norm_error=max(self.max_norm_error,error);out[n]=d
        return out
    @torch.no_grad()
    def commit(self,direction,eta):
        for n,p in self.named.items():p.add_(direction[n].to(p.device),alpha=-eta)
        self.updates+=1;self.selected_counts[self.policy_label]=self.selected_counts.get(self.policy_label,0)+1

def references(loader,seed,u,c,excluded):
    gen=torch.Generator().manual_seed(121121001+seed*100003+u*101);exclude=set(excluded);count=c['A0_batches']+1;batch=c['reference_batch']
    pool=[i for i in torch.randperm(len(loader.train_images),generator=gen).tolist() if i not in exclude][:count*batch]
    if len(pool)!=count*batch:raise ValueError('Insufficient TRAIN reference samples')
    out=[]
    for rep in range(count):
        ids=torch.tensor(pool[rep*batch:(rep+1)*batch]);sh=torch.randint(0,9,(batch,2),generator=gen);fl=torch.rand(batch,generator=gen)<.5
        x=cpu_reference(loader.train_images[ids.to(loader.device)].cpu(),sh,fl,loader.mean.cpu(),loader.std.cpu()).to(loader.device);y=loader.train_labels[ids.to(loader.device)]
        out.append((x,y,dict(train_positions=ids.tolist(),original_indices=loader.original_indices[ids].tolist(),tensor_sha256=digest((x,y)))))
    return out

@torch.no_grad()
def choose_policy(model,main,aux,loader,sources,standards,method,u,c,health=lambda:None):
    """Called after the common real auxiliary step, before committing main parameters."""
    tick=time.time();kind=c['methods'][method]['kind'];base_lr=main.param_groups[0]['lr'];fixed=c['methods'][method].get('label')
    private=random.Random(141121001+main.seed*100003+u);random_label=private.choice(LABELS)
    proposed=list(LABELS) if kind=='select_kl' else [random_label] if kind=='random_kl' else [fixed]
    weights={n:p.detach().cpu().clone() for n,p in main.named.items()};buffers={n:b.clone() for n,b in model.named_buffers()};modes={n:m.training for n,m in model.named_modules()}
    cpu=torch.get_rng_state().clone();device=next(model.parameters()).device;device_rng=torch.npu.get_rng_state(device.index).clone() if device.type=='npu' else None
    py=random.getstate();np_state=np.random.get_state();gen=loader.gen.get_state().clone();last=loader.last_indices
    gradient_objects={n:p.grad for n,p in model.named_parameters()};before=digest(model.state_dict());gradient_hash=digest(gradient_objects)
    optimizer_hash=digest((main.state_dict(),aux.state_dict(),main.updates))
    candidates={};forward_calls=0;example_visits=0
    def candidate(k):
        if k not in candidates:candidates[k]={n:d.cpu() for n,d in main.candidate(sources,standards,k).items()}
        return candidates[k]
    def reset(k=None,eta=0.):
        for n,p in main.named.items():p.copy_(weights[n].to(p.device))
        for n,b in model.named_buffers():b.copy_(buffers[n])
        model.eval();torch.set_rng_state(cpu)
        if device_rng is not None:torch.npu.set_rng_state(device_rng,device.index)
        if k is not None:
            for n,p in main.named.items():p.add_(candidate(k)[n].to(p.device),alpha=-eta)
    def forward(x,k=None,eta=0.):
        nonlocal forward_calls,example_visits
        health();reset(k,eta);z=model(x).float().cpu();forward_calls+=1;example_visits+=len(x)
        if not bool(torch.isfinite(z).all()):raise FloatingPointError('Nonfinite reference logits')
        return z
    record=None
    try:
        refs=references(loader,main.seed,u,c,loader.last_indices.tolist());a0=refs[:c['A0_batches']];a1=refs[-1]
        baseline=[forward(x) for x,y,info in a0];cache={}
        def measure(k,eta):
            token=(k,float(eta))
            if token not in cache:cache[token]=sum(kl(z,forward(x,k,eta))*len(y) for z,(x,y,info) in zip(baseline,a0))/sum(len(y) for x,y,info in a0)
            return cache[token]
        target=measure('0',base_lr) if base_lr>0 else 0.;cal={};scores={}
        if target<c['KL_floor']:
            label=main.policy_label if kind=='select_kl' else proposed[0];scale=1.;status='degenerate_use_scheduled_step';main.degenerate+=1
        else:
            for k in proposed:
                cal[k]=calibrated_step(lambda eta:measure(k,eta),target,[base_lr*v for v in c['scan_factors']],c['match_rtol'],c['match_atol'],c['max_refinements'])
            eligible=[k for k in proposed if cal[k]['eligible']]
            if not eligible:
                label=main.policy_label if kind=='select_kl' else proposed[0];scale=1.;status='no_match_use_scheduled_step';main.unmatched+=1
            elif kind=='select_kl':
                reset();x,y,_=a1
                with torch.enable_grad():
                    loss=F.cross_entropy(model(x).float(),y);gs=torch.autograd.grad(loss,tuple(main.named.values()))
                gradients={n:g.detach().cpu().double() for n,g in zip(main.named,gs)}
                if any(not bool(torch.isfinite(g).all()) for g in gradients.values()):raise FloatingPointError('Nonfinite selector gradient')
                numerator={k:sum(float((gradients[n]*d.double()).sum()) for n,d in candidate(k).items()) for k in eligible}
                scores={k:cal[k]['eta']*numerator[k] for k in eligible};label=pick(scores);scale=cal[label]['eta']/base_lr
                status='all7_matched' if len(eligible)==7 else 'partial_match_selection'
                if scores[label]<=0:main.negative_selected+=1
            else:label=proposed[0];scale=cal[label]['eta']/base_lr;status='matched'
        if not math.isfinite(scale) or not 0<=scale<=c['scan_factors'][-1]:raise FloatingPointError('Invalid calibrated multiplier')
        record=dict(update=u,method=method,kind=kind,target_KL=target,base_lr=base_lr,selected=label,multiplier=scale,status=status,
            calibration=cal,scores=scores,A0=[v[2] for v in a0],A1=a1[2] if kind=='select_kl' else None,excluded_B0=loader.last_indices.tolist(),
            reference_forward_calls=forward_calls,reference_example_visits=example_visits,reference_gradients=1 if scores else 0,
            private_random_label=random_label if kind=='random_kl' else None,seconds=time.time()-tick)
    finally:
        reset()
        for n,m in model.named_modules():m.training=modes[n]
        torch.set_rng_state(cpu)
        if device_rng is not None:torch.npu.set_rng_state(device_rng,device.index)
        random.setstate(py);np.random.set_state(np_state);loader.gen.set_state(gen);loader.last_indices=last
        if digest(model.state_dict())!=before:raise AssertionError('Selector changed common model/BN state')
        for n,p in model.named_parameters():
            if p.grad is not gradient_objects[n]:raise AssertionError('Selector replaced B0 gradients')
        if digest({n:p.grad for n,p in model.named_parameters()})!=gradient_hash:raise AssertionError('Selector changed B0 gradient values')
        if digest((main.state_dict(),aux.state_dict(),main.updates))!=optimizer_hash:raise AssertionError('Selector changed optimizer state')
        if not torch.equal(torch.get_rng_state(),cpu) or not torch.equal(loader.gen.get_state(),gen):raise AssertionError('Selector consumed training RNG')
    record['common_state_restored_exactly']=True
    main.policy_label=label;main.policy_scale=scale;main.refreshes+=1;main.reference_examples+=c['A0_batches']*c['reference_batch']+(c['reference_batch'] if scores else 0);main.reference_seconds+=record['seconds'];main.last_record=record
    return record
