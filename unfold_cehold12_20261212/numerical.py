"""CPU64 CE/KL, bounded measured-KL matching, and ranking utilities."""
import math
import torch
import torch.nn.functional as F

def ce(logits,y):return float(F.cross_entropy(logits.detach().cpu().double(),y.detach().cpu()))

def kl(z0,z1):
    a=z0.detach().cpu().double().log_softmax(1);b=z1.detach().cpu().double().log_softmax(1)
    v=float((a.exp()*(a-b)).sum(1).mean())
    if not math.isfinite(v) or v< -1e-10:raise FloatingPointError('Invalid forward predictive KL')
    return max(v,0.)

def fisher_direction(z,h):
    p=z.detach().cpu().double().softmax(1);h=h.detach().cpu().double()
    # Softmax model Fisher quadratic form, not squared true-label gradients.
    centered=h-(p*h).sum(1,keepdim=True)
    v=float((p*centered.square()).sum(1).mean())
    if not math.isfinite(v):raise FloatingPointError('Nonfinite directional Fisher')
    return max(0.,v)

def pick(values,maximize=True):
    if not values:return None
    if any(not math.isfinite(v) for v in values.values()):raise FloatingPointError('Nonfinite score')
    best=(max if maximize else min)(values.values());tol=1e-12+1e-10*abs(best)
    ties=[k for k,v in values.items() if abs(v-best)<=tol]
    return '0' if '0' in ties else ties[0]

def calibrated_step(measure,target,scan,rtol=.05,atol=1e-12,refinements=8):
    """Scan first, refine first upward crossing; never assume global monotonicity."""
    if not math.isfinite(target) or target<=0:raise ValueError('Positive KL target required')
    if sorted(set(scan))!=scan or scan[0]!=0 or len(scan)<2:raise ValueError('Sorted unique nonnegative scan starting0 required')
    cache={}
    def f(eta):
        eta=float(eta)
        if eta not in cache:
            v=float(measure(eta))
            if not math.isfinite(v) or v<0:raise FloatingPointError('Invalid measured KL')
            cache[eta]=v
        return cache[eta]
    for eta in scan:f(eta)
    tol=atol+rtol*target
    noise=max(atol,1e-4*max(cache.values()))
    nonmono=any(f(b)<f(a)-noise for a,b in zip(scan,scan[1:]));refine_nonmono=False
    brackets=[(a,b) for a,b in zip(scan,scan[1:]) if f(a)<=target<=f(b)]
    if brackets:
        lo,hi=brackets[0]
        for _ in range(refinements):
            if min(abs(v-target) for v in cache.values())<=tol:break
            mid=(lo+hi)/2;v=f(mid)
            if v<f(lo)-noise or v>f(hi)+noise:refine_nonmono=True;break
            if v<target:lo=mid
            else:hi=mid
    eta=min(cache,key=lambda x:(abs(cache[x]-target),x));observed=cache[eta];matched=abs(observed-target)<=tol
    status='matched' if matched else 'cap_below_target' if max(cache.values())<target else 'not_matched_within_search'
    return dict(eta=eta,actual_KL=observed,target_KL=target,relative_error=abs(observed-target)/target,eligible=matched,status=status,
        at_step_cap=eta==scan[-1],nonmonotone_scan=nonmono,nonmonotone_refinement=refine_nonmono,
        evaluations=[dict(eta=x,KL=cache[x]) for x in sorted(cache)])

def rank_correlation(a,b):
    keys=list(a)
    if len(keys)<2:return None
    def ranks(v):
        return torch.tensor([sum(v[j]<v[k] for j in keys)+(sum(v[j]==v[k] for j in keys)-1)/2 for k in keys],dtype=torch.double)
    x=ranks(a);y=ranks(b);x-=x.mean();y-=y.mean();den=float(x.norm()*y.norm())
    return float(x@y)/den if den else None
