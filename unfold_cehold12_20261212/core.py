"""One EMA/Nesterov advance; common-norm pure and mixed tensor directions."""
import copy
import hashlib
import math
import random
import torch

PARTS=((0,),(1,),(2,),(3,),(0,1),(0,2),(0,3))
LABELS=tuple(','.join(map(str,p)) for p in PARTS)
METHODS=('fixed3','fixed0','momentum','mix30','mixM0','random','adamw')

def cpu_tree(v):
    if isinstance(v,torch.Tensor):return v.detach().cpu().clone()
    if isinstance(v,dict):return {k:cpu_tree(x) for k,x in v.items()}
    if isinstance(v,list):return [cpu_tree(x) for x in v]
    if isinstance(v,tuple):return tuple(cpu_tree(x) for x in v)
    return copy.deepcopy(v)

def digest(value):
    h=hashlib.sha256()
    def walk(v):
        if isinstance(v,torch.Tensor):
            t=v.detach().cpu().contiguous();h.update(str((str(t.dtype),tuple(t.shape))).encode())
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(v,dict):
            for k in sorted(v,key=str):h.update(repr(k).encode());walk(v[k])
        elif isinstance(v,(list,tuple)):
            h.update(type(v).__name__.encode())
            for x in v:walk(x)
        else:h.update(repr(v).encode())
    walk(value);return h.hexdigest()

def ns5(m):
    x=m.float();transposed=x.shape[0]>x.shape[1]
    if transposed:x=x.T
    x=x/(x.norm()+1e-8)
    for _ in range(5):
        a=x@x.T;x=3.4445*x+(-4.775*a+2.0315*(a@a))@x
    return x.T if transposed else x

def unfold(t,label):
    rows=tuple(map(int,label.split(',')));order=rows+tuple(i for i in range(t.ndim) if i not in rows)
    return t.permute(order).reshape(math.prod(t.shape[i] for i in rows),-1),order

def fold(m,shape,order):
    return m.reshape([shape[i] for i in order]).permute(tuple(order.index(i) for i in range(len(shape))))

def match(d,reference):
    target=reference.norm();length=d.norm()
    if float(target)==0:return torch.zeros_like(d)
    if float(length)==0:raise FloatingPointError('Zero direction with nonzero anchor')
    return d*(target/length)

def mix(a,b,alpha):
    if not 0<=alpha<=1:raise ValueError(alpha)
    if abs(float(a.norm()-b.norm()))>1e-5*max(float(a.norm()),1e-30):raise AssertionError('Input norms differ')
    z=(1-alpha)*a+alpha*b
    if float(z.norm())<=1e-12*float(a.norm()):return a.clone(),True
    return match(z,a),False

def directions(source,all_labels=False,exact=False,extra_label=None):
    matrix=source.reshape(len(source),-1)
    standard=ns5(matrix).reshape_as(source)*(.2*math.sqrt(max(matrix.shape)))
    out={'0':standard,'M':match(source,standard)}
    labels=LABELS if all_labels else tuple(dict.fromkeys(('3',)+((extra_label,) if extra_label else ())))
    for label in labels:
        if label=='0':continue
        m,order=unfold(source,label)
        if exact:
            u,_,vh=torch.linalg.svd(m,full_matrices=False);q=u@vh
        else:q=ns5(m)
        out[label]=match(fold(q,source.shape,order),standard)
    if exact:
        u,_,vh=torch.linalg.svd(matrix,full_matrices=False)
        out['0']=match((u@vh).reshape_as(source),standard)
    if any(not bool(torch.isfinite(x).all()) for x in out.values()):raise FloatingPointError('Nonfinite direction')
    return out

def random_label(seed,step,name):
    token=f'geometry_independent_v1:{seed}:{step}:{name}'
    return random.Random(int(hashlib.sha256(token.encode()).hexdigest(),16)).choice(LABELS)

def policy_direction(ds,method,alpha,label='0'):
    if method=='fixed3':return ds['3'],False
    if method=='fixed0':return ds['0'],False
    if method=='momentum':return ds['M'],False
    if method=='mix30':return mix(ds['3'],ds['0'],alpha)
    if method=='mixM0':return mix(ds['M'],ds['0'],alpha)
    if method=='random':return mix(ds['3'],ds[label],alpha)
    raise ValueError(method)

class Geometry(torch.optim.Optimizer):
    def __init__(self,named,seed=45):
        self.named=dict(named);self.names=tuple(self.named);self.seed=seed;self.updates=0
        self.method='fixed3';self.alpha=.5;self.refresh=100;self.prefix=0
        super().__init__(self.named.values(),dict(lr=.0004,momentum=.95))
        self.max_norm_error=0.;self.fallbacks=0
    @torch.no_grad()
    def forecast(self,all_labels=False):
        result={}
        for name,p in self.named.items():
            if p.grad is None:raise AssertionError('Missing main gradient')
            beta=self.param_groups[0]['momentum'];g=p.grad.float()
            b=self.state.get(p,{}).get('momentum_buffer',torch.zeros_like(g))
            b=beta*b+(1-beta)*g;source=beta*b+(1-beta)*g
            result[name]=(source,directions(source,all_labels))
        return result
    @torch.no_grad()
    def step(self):
        u=self.updates+1
        # First five standard Muon updates, then common fixed3 prefix.
        method='fixed0' if u<=5 else 'fixed3' if u<=self.prefix else self.method
        for name,p in self.named.items():
            if p.grad is None:raise AssertionError('Missing main gradient')
            st=self.state[p];beta=self.param_groups[0]['momentum'];g=p.grad.float()
            b=st.setdefault('momentum_buffer',torch.zeros_like(g));b.mul_(beta).add_(g,alpha=1-beta)
            source=b.mul(beta).add(g,alpha=1-beta)
            if method=='random':
                if 'label' not in st or (u-self.prefix-1)%self.refresh==0:st['label']=random_label(self.seed,u,name)
            ds=directions(source,extra_label=st.get('label') if method=='random' else None)
            d,fallback=policy_direction(ds,method,self.alpha,st.get('label','0'))
            error=abs(float(d.norm()-ds['3'].norm()))/max(float(ds['3'].norm()),1e-30)
            if error>1e-5 or not bool(torch.isfinite(d).all()):raise FloatingPointError('Norm/finite guard')
            self.max_norm_error=max(self.max_norm_error,error);self.fallbacks+=int(fallback)
            p.add_(d,alpha=-self.param_groups[0]['lr']);st['step']=u
        self.updates=u

def capture(model,main,aux,gen=None):
    device=next(model.parameters()).device
    return dict(model=cpu_tree(model.state_dict()),main=cpu_tree(main.state_dict()) if main else None,
        aux=cpu_tree(aux.state_dict()),updates=main.updates if main else 0,
        main_attributes={k:getattr(main,k) for k in ('method','alpha','refresh','prefix','max_norm_error','fallbacks','seed')} if main else None,
        cpu_rng=torch.get_rng_state(),device_rng=torch.npu.get_rng_state(device.index).cpu() if device.type=='npu' else None,
        gen_rng=gen.get_state() if gen is not None else None,modes={n:m.training for n,m in model.named_modules()})

def restore(s,model,main,aux,gen=None):
    model.load_state_dict(s['model']);aux.load_state_dict(copy.deepcopy(s['aux']))
    if main:
        main.load_state_dict(copy.deepcopy(s['main']));main.updates=s['updates']
        for k,v in s['main_attributes'].items():setattr(main,k,v)
    for n,m in model.named_modules():m.training=s['modes'][n]
    model.zero_grad(set_to_none=True);torch.set_rng_state(s['cpu_rng'])
    device=next(model.parameters()).device
    if device.type=='npu':torch.npu.set_rng_state(s['device_rng'],device.index)
    if gen is not None:gen.set_state(s['gen_rng'])
