"""Original NS5/EMA with consistent FP32 sum-of-squares norm matching.

The pinned core remains unchanged for provenance and preflight comparison.
Some large, differently-strided CPU tensors make Tensor.norm() disagree by
>1e-5 after matching. Use the same reduction for matching, mixing and checks.
"""
import math
import torch
from core import Geometry as ReferenceGeometry,ns5,unfold,fold
def norm(x):return x.float().reshape(-1).square().sum().sqrt()
def match(d,anchor):
    r=norm(anchor);n=norm(d)
    if float(r)==0:return torch.zeros_like(d)
    if float(n)==0:raise FloatingPointError('Zero candidate with nonzero anchor')
    return d*(r/n)
def directions(source):
    m=source.reshape(len(source),-1);d0=ns5(m).reshape_as(source)*(.2*math.sqrt(max(m.shape)))
    m3,order=unfold(source,'3');d3=match(fold(ns5(m3),source.shape,order),d0)
    if not bool(torch.isfinite(d0).all()) or not bool(torch.isfinite(d3).all()):raise FloatingPointError('Nonfinite direction')
    return {'0':d0,'3':d3}
def choose(ds,method):
    if method=='fixed0':return ds['0']
    if method=='fixed3':return ds['3']
    if method!='mix30':raise ValueError('Only fixed0/fixed3/mix30 supported')
    z=.5*ds['3']+.5*ds['0']
    if float(norm(z))<=1e-12*float(norm(ds['0'])):raise FloatingPointError('Mixture cancellation; no fallback')
    return match(z,ds['0'])
class Geometry(ReferenceGeometry):
    @torch.no_grad()
    def step(self):
        u=self.updates+1;method='fixed0' if u<=5 else 'fixed3' if u<=self.prefix else self.method
        if self.alpha!=.5:raise ValueError('Frozen half-mixture only')
        for name,p in self.named.items():
            if p.grad is None:raise AssertionError('Missing gradient')
            beta=self.param_groups[0]['momentum'];g=p.grad.float();st=self.state[p]
            b=st.setdefault('momentum_buffer',torch.zeros_like(g));b.mul_(beta).add_(g,alpha=1-beta)
            source=b.mul(beta).add(g,alpha=1-beta);ds=directions(source);d=choose(ds,method)
            error=abs(float(norm(d)-norm(ds['0'])))/max(float(norm(ds['0'])),1e-30)
            if error>1e-5 or not bool(torch.isfinite(d).all()):raise FloatingPointError('Stable norm/finite guard')
            self.max_norm_error=max(self.max_norm_error,error);p.add_(d,alpha=-self.param_groups[0]['lr']);st['step']=u
        self.updates=u
@torch.no_grad()
def reference_comparison(main):
    from core import directions as old_directions,policy_direction
    result=[]
    for name,p in main.named.items():
        beta=main.param_groups[0]['momentum'];g=p.grad.float();b=main.state[p]['momentum_buffer'].clone().mul_(beta).add_(g,alpha=1-beta)
        source=b.mul(beta).add(g,alpha=1-beta);old=old_directions(source);new=directions(source)
        a,_=policy_direction(old,main.method,.5);b=choose(new,main.method)
        aa=a.detach().cpu().double();bb=b.detach().cpu().double();err=float((aa-bb).norm()/aa.norm().clamp_min(1e-30))
        result.append(dict(layer=name,relative_direction_difference=err,reference_norm=float(aa.norm()),new_norm=float(bb.norm())))
    return dict(max_relative_difference=max(x['relative_direction_difference'] for x in result),layers=result,
        tolerance=1e-5,meaning='Numerical norm-reduction change only; NS5,EMA and scales unchanged')
