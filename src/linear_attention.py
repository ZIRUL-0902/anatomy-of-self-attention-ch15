"""Positive feature attention with an explicit matched-kernel reference."""
import math
import torch
from .dense_attention import check_qkv


def elu_plus_one(x):
    return torch.where(x>=0,x+1,x.clamp_max(0).exp())


def linear_attention(q,k,v,*,implementation="factorized",causal=False,epsilon=1e-12,
                     precomputed_features=False,validate=True,details=False):
    check_qkv(q,k,v,validate=validate)
    if not math.isfinite(epsilon) or epsilon<=0:
        raise ValueError("Epsilon must be positive and finite")
    if causal and q.shape[2]!=k.shape[2]:
        raise ValueError("Causal recurrence requires aligned equal-length sequences")
    dtype=q.dtype
    if dtype in (torch.float16,torch.bfloat16):
        q,k,v=q.float(),k.float(),v.float()
    if not precomputed_features:
        q,k=elu_plus_one(q),elu_plus_one(k)
    elif validate and ((q<0).any() or (k<0).any()):
        raise ValueError("Expected nonnegative feature values")
    kt=k.transpose(-1,-2)
    if implementation=="dense":
        kernel=q@kt
        if causal:
            kernel=kernel.tril()
        return ((kernel@v)/kernel.sum(-1,keepdim=True).clamp_min(epsilon)).to(dtype)
    if implementation!="factorized":
        raise ValueError("Unknown linear implementation")
    if not causal:
        t=kt@v
        c=k.sum(-2)
        z=((q@t)/(q@c.unsqueeze(-1)).clamp_min(epsilon)).to(dtype)
        return (z,t,c) if details else z
    t=q.new_zeros((*q.shape[:2],q.shape[-1],v.shape[-1]))
    c=torch.zeros_like(k[:,:,0])
    steps=[]
    for qi,ki,vi in zip(q.unbind(2),k.unbind(2),v.unbind(2)):
        t=t+ki.unsqueeze(-1)*vi.unsqueeze(-2)
        c=c+ki
        qi=qi.unsqueeze(-2)
        steps.append((qi@t)/(qi@c.unsqueeze(-1)).clamp_min(epsilon))
    z=torch.cat(steps,dim=2).to(dtype)
    return (z,t,c) if details else z

