"""Online max, denominator, and weighted values without invalid empty-row arithmetic."""

from numbers import Integral
import torch
from .complexity import _positive
from .dense_attention import mask_view


def tile_starts(length,step,order=None):
    starts=list(range(0,length,step))
    if order is None:
        return starts
    indices=list(order)
    if any(isinstance(i,bool) or not isinstance(i,Integral) for i in indices) or sorted(indices)!=list(range(len(starts))):
        raise ValueError("Tile order must be a permutation of tile indices")
    return [starts[i] for i in indices]


def initial_state(shape,dv,like):
    return (like.new_full(shape+(1,),-torch.inf),like.new_zeros(shape+(1,)),like.new_zeros(shape+(dv,)))


def update_state(state,logits,values,allow=None):
    m,den,u=state
    local=logits if allow is None else logits.masked_fill(~allow,-torch.inf)
    m_new=torch.maximum(m,local.max(-1,keepdim=True).values)
    safe=torch.where(torch.isfinite(m_new),m_new,0.)
    alpha=(m-safe).exp()
    weights=(local-safe).exp()
    return (m_new,alpha*den+weights.sum(-1,keepdim=True),alpha*u+weights@values),alpha


def finalize(state,empty_policy):
    if empty_policy not in ("error","zero"):
        raise ValueError("Empty policy must be 'error' or 'zero'")
    _,den,u=state
    valid=den>0
    if empty_policy=="error" and not valid.all():
        raise ValueError("An online row has no valid source")
    return u/torch.where(valid,den,1.)


def online_softmax(logits,values,block_size,allow=None,*,order=None,empty_policy="error",trace=False):
    """Accept (...,n_q,n_k) logits and matching (...,n_k,d_v) values."""
    (step,)=_positive(block_size)
    a,b=torch.as_tensor(logits),torch.as_tensor(values)
    if (min(a.ndim,b.ndim)<2 or not a.numel() or not b.numel() or
        not a.is_floating_point() or not b.is_floating_point() or a.dtype!=b.dtype or a.device!=b.device
        or a.shape[:-2]!=b.shape[:-2] or a.shape[-1]!=b.shape[-2]
        or not torch.isfinite(a).all() or not torch.isfinite(b).all()):
        raise ValueError("Expected finite compatible real logits and values")
    mask=None if allow is None else mask_view(allow,a.shape,a.device)
    state=initial_state(a.shape[:-1],b.shape[-1],a)
    history=[]
    for start in tile_starts(a.shape[-1],step,order):
        s=slice(start,start+step)
        state,alpha=update_state(state,a[...,s],b[...,s,:],None if mask is None else mask[...,s])
        if trace:
            history.append(dict(start=start,stop=min(start+step,a.shape[-1]),m=state[0],normalizer=state[1],
                                u=state[2],alpha=alpha))
    z=finalize(state,empty_policy)
    return (z,history) if trace else z

