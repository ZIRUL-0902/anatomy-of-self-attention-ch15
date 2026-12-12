"""Causal sliding window over explicit, strictly increasing key positions."""
import torch
from .dense_attention import check_qkv,padding_mask,position_ids
from .sparse_attention import indexed_chunk


def sliding_window_attention(q,k,v,window,*,query_positions=None,key_positions=None,key_valid=None,
                             chunk_size=32,empty_policy="error",stats=None,validate=True):
    check_qkv(q,k,v,validate=validate)
    if type(window) is not int or window<=0 or type(chunk_size) is not int or chunk_size<=0:
        raise ValueError("Window and chunk sizes must be positive integers")
    nq,nk=q.shape[2],k.shape[2]
    qp=position_ids(query_positions,nq,q.device)
    kp=position_ids(key_positions,nk,q.device)
    if validate and (kp[1:]<=kp[:-1]).any():
        raise ValueError("Key positions must be strictly increasing")
    if key_valid is not None:
        padding_mask(key_valid,q.shape[0],nk,q.device)
    width=min(window,nk)
    left=torch.searchsorted(kp,(qp-window+1).clamp_min(0))
    right=torch.searchsorted(kp,qp,right=True)
    offsets=torch.arange(width,device=q.device)
    out=[]
    legal=slots=0
    for start in range(0,nq,chunk_size):
        s=slice(start,start+chunk_size)
        indices=left[s,None]+offsets
        allow=indices<right[s,None]
        idx=indices.clamp_max(nk-1)
        if key_valid is not None:
            allow=allow[None,None]&key_valid[:,None,idx]
        if stats is not None:
            legal+=int(allow.sum())*(q.shape[0] if key_valid is None else 1)
            slots+=idx.numel()*q.shape[0]
        out.append(indexed_chunk(q[:,:,s],k,v,idx,allow,empty_policy=empty_policy))
    if stats is not None:
        stats.update(legal_pairs_across_batch=legal,padded_slots_across_batch=slots-legal,
                     evaluated_slots_across_batch=slots)
    return torch.cat(out,dim=2)

