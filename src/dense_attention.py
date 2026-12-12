"""Output-only explicit reference; diagnostic mode retains S, L and A."""
import math
import torch


def check_qkv(q,k,v,*,grouped=False,validate=True):
    for t in (q,k,v):
        if not isinstance(t,torch.Tensor) or t.ndim!=4 or not t.numel() or not t.is_floating_point():
            raise ValueError("Q/K/V must be nonempty real floating rank-four tensors")
        if t.dtype!=q.dtype or t.device!=q.device:
            raise ValueError("Q/K/V must share dtype and device")
        if validate and not torch.isfinite(t).all():
            raise ValueError("Q/K/V must be finite")
    if (q.shape[0]!=k.shape[0] or k.shape[:3]!=v.shape[:3] or q.shape[-1]!=k.shape[-1]
            or (not grouped and q.shape[1]!=k.shape[1])):
        raise ValueError("Incompatible batch, head, sequence or feature dimensions")


def mask_view(allow,shape,device):
    if not isinstance(allow,torch.Tensor) or allow.dtype!=torch.bool or allow.device!=device:
        raise ValueError("Allow mask must be Boolean and on the same device")
    try:
        return torch.broadcast_to(allow,shape)
    except RuntimeError as exc:
        raise ValueError("Allow mask cannot broadcast") from exc


def position_ids(ids,length,device):
    if ids is None:
        return torch.arange(length,device=device)
    t=torch.as_tensor(ids,device=device)
    if t.shape!=(length,) or t.dtype not in (torch.uint8,torch.int8,torch.int16,torch.int32,torch.int64) or (t<0).any():
        raise ValueError("Position IDs must be nonnegative integers matching the sequence length")
    return t.long()


def align_mask(qpos,kpos,window=None):
    delta=qpos[:,None]-kpos[None,:]
    return delta>=0 if window is None else (delta>=0)&(delta<window)


def padding_mask(valid,b,n,device):
    if not isinstance(valid,torch.Tensor) or valid.dtype!=torch.bool or valid.shape!=(b,n) or valid.device!=device:
        raise ValueError("Key validity needs Boolean shape (B,n_k) on the same device")
    return valid[:,None,None,:]


def masked_softmax(logits,allowed=None,empty_policy="error"):
    if empty_policy not in ("error","zero"):
        raise ValueError("Empty policy must be 'error' or 'zero'")
    if allowed is None:
        return torch.softmax(logits,dim=-1)
    allow=mask_view(allowed,logits.shape,logits.device)
    has_source=allow.any(-1,keepdim=True)
    if empty_policy=="error" and not has_source.all():
        raise ValueError("An attention row has no valid source")
    selected=logits.masked_fill(~allow,-torch.inf)
    safe=torch.where(has_source,selected,0.)
    return torch.softmax(safe,dim=-1).masked_fill(~allow,0.)


def dense_attention(q,k,v,allowed=None,*,empty_policy="error",details=False,validate=True):
    check_qkv(q,k,v,validate=validate)
    s=q@k.transpose(-1,-2)
    if validate and not torch.isfinite(s).all():
        raise FloatingPointError("QK matrix product overflowed")
    l=s/math.sqrt(q.shape[-1])
    a=masked_softmax(l,allowed,empty_policy)
    z=a@v
    return dict(S=s,L=l,A=a,Z=z) if details else z


def official_sdpa(q,k,v,allowed=None,*,backend="Auto",enable_gqa=False):
    from contextlib import nullcontext
    import torch.nn.functional as F
    if backend=="Auto":
        ctx=nullcontext()
    else:
        from torch.nn.attention import SDPBackend,sdpa_kernel
        if not hasattr(SDPBackend,backend):
            raise NotImplementedError("Backend selection unavailable: "+backend)
        ctx=sdpa_kernel(getattr(SDPBackend,backend))
    grouped={"enable_gqa":True} if enable_gqa else {}
    with ctx:
        return F.scaled_dot_product_attention(q,k,v,attn_mask=allowed,dropout_p=0.,
                                              is_causal=False,**grouped)


def canonical_qkv():
    x=torch.tensor([[.2,.1,-.4,.7],[.3,.8,.1,-.2],[.6,-.1,.5,.4]],dtype=torch.float64)
    w=(torch.tensor(a,dtype=x.dtype) for a in (
        [[1,0],[0,1],[1,0],[0,1]],[[0,1],[1,0],[0,-1],[1,0]],[[1,0,0],[0,1,0],[0,0,1],[1,-1,1]]))
    return tuple((x@a)[None,None] for a in w)

