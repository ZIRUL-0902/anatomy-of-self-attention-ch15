"""Compact GQA, expanded reference, and a separate official API path."""
import math
import torch
from .dense_attention import check_qkv,dense_attention,mask_view,masked_softmax,official_sdpa


def grouped_query_attention(q,k,v,allowed=None,*,implementation="compact",validate=True):
    check_qkv(q,k,v,grouped=True,validate=validate)
    b,hq,nq,dk=q.shape
    hk,nk=k.shape[1:3]
    if hq%hk:
        raise ValueError("KV heads must divide query heads")
    g=hq//hk
    if implementation=="repeat":
        return dense_attention(q,k.repeat_interleave(g,dim=1),v.repeat_interleave(g,dim=1),
                               allowed,validate=validate)
    if implementation=="official":
        return official_sdpa(q,k,v,allowed,enable_gqa=hq!=hk)
    if implementation!="compact":
        raise ValueError("Unknown GQA implementation")
    # Each KV head multiplies a contiguous group of query heads.
    q=q.reshape(b,hk,g,nq,dk)
    logits=(q@k.unsqueeze(2).transpose(-1,-2))/math.sqrt(dk)
    if allowed is not None:
        allowed=mask_view(allowed,(b,hq,nq,nk),q.device).reshape(b,hk,g,nq,nk)
    return (masked_softmax(logits,allowed)@v.unsqueeze(2)).reshape(b,hq,nq,v.shape[-1])


def kv_tensor_bytes(k,v):
    return sum(t.numel()*t.element_size() for t in (k,v))

