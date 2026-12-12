"""Educational online reduction over Q/K tiles with local position masks."""
import math
import torch
from .complexity import _positive
from .dense_attention import check_qkv,mask_view,position_ids,align_mask,padding_mask
from .online_softmax import initial_state,update_state,finalize,tile_starts


def tiled_attention(q,k,v,q_block=128,k_block=128,*,causal=False,query_positions=None,key_positions=None,
                    key_valid=None,window=None,allowed=None,empty_policy="error",key_order=None,
                    stats=None,validate=True):
    qb,kb=_positive(q_block,k_block)
    check_qkv(q,k,v,validate=validate)
    b,h,nq,dk=q.shape
    nk=k.shape[-2]
    if window is not None:
        (window,)=_positive(window)
        causal=True
    qid=position_ids(query_positions,nq,q.device)
    kid=position_ids(key_positions,nk,q.device)
    # Avoid a full score allocation even when both user-supplied blocks exceed the input.
    if qb>=nq and kb>=nk:
        if nk>1:
            kb=(nk+1)//2
        elif nq>1:
            qb=(nq+1)//2
    valid=None if key_valid is None else padding_mask(key_valid,b,nk,q.device)
    mask=None if allowed is None else mask_view(allowed,(b,h,nq,nk),q.device)
    chunks=[]
    max_tile=[0,0]
    count=0
    dtype=q.dtype if q.dtype in (torch.float32,torch.float64) else torch.float32
    for i in range(0,nq,qb):
        qt=q[:,:,i:i+qb].to(dtype)
        state=initial_state(qt.shape[:-1],v.shape[-1],qt)
        for j in tile_starts(nk,kb,key_order):
            score=qt@k[:,:,j:j+kb].to(dtype).transpose(-1,-2)/math.sqrt(dk)
            if validate and not torch.isfinite(score).all():
                raise FloatingPointError("Tiled QK matrix product overflowed")
            m=None if mask is None else mask[:,:,i:i+qb,j:j+kb]
            if causal:
                cm=align_mask(qid[i:i+qb],kid[j:j+kb],window)
                m=cm if m is None else m&cm
            if valid is not None:
                vk=valid[...,j:j+kb]
                m=vk if m is None else m&vk
            state,_=update_state(state,score,v[:,:,j:j+kb].to(dtype),m)
            max_tile=[max(max_tile[0],score.shape[-2]),max(max_tile[1],score.shape[-1])]
            count+=1
        chunks.append(finalize(state,empty_policy).to(q.dtype))
    if stats is not None:
        stats.update(max_score_tile=max_tile,score_tiles=count,actual_q_block=qb,actual_k_block=kb)
    return torch.cat(chunks,dim=-2)

