"""Connectivity and selected-pair evaluation for educational sparse attention."""
import math
import torch
from .dense_attention import check_qkv,masked_softmax

PATTERNS=("dense","causal","local causal","strided","block-sparse","local-plus-global")


def connectivity(n,pattern,*,device=None):
    if type(n) is not int or n<1 or pattern not in PATTERNS:
        raise ValueError("Invalid pattern or sequence length")
    i=torch.arange(n,device=device)
    delta=i[:,None]-i[None,:]
    causal=delta>=0
    if pattern=="dense":
        return torch.ones_like(causal)
    if pattern=="causal":
        return causal
    if pattern=="local causal":
        return causal&(delta<3)
    if pattern=="strided":
        return causal&(delta%3==0)
    if pattern=="block-sparse":
        return causal&(i[:,None]//4==i[None,:]//4)
    return causal&((delta<3)|(i[None,:]%4==0))


def legal_sources(mask):
    if mask.ndim!=2 or mask.dtype!=torch.bool or not mask.numel():
        raise ValueError("Connectivity must be a nonempty 2D Boolean tensor")
    return tuple(row.nonzero().flatten() for row in mask)


def indexed_chunk(q,k,v,idx,allow,*,empty_policy="error"):
    # Placeholder slots reference an in-range key. They contribute zero weight.
    keys=k[:,:,idx,:]
    values=v[:,:,idx,:]
    logits=torch.einsum("bhqd,bhqsd->bhqs",q,keys)/math.sqrt(q.shape[-1])
    weights=masked_softmax(logits,allow,empty_policy)
    return torch.einsum("bhqs,bhqsv->bhqv",weights,values)


def indexed_sparse_attention(q,k,v,sources,*,chunk_size=32,empty_policy="error",stats=None,validate=True):
    check_qkv(q,k,v,validate=validate)
    if len(sources)!=q.shape[2] or type(chunk_size) is not int or chunk_size<=0:
        raise ValueError("Provide one source list per query and a positive chunk size")
    if validate:
        for row in sources:
            if row.device!=q.device or row.dtype!=torch.long or row.ndim!=1 or (row<0).any() or (row>=k.shape[2]).any() or row.unique().numel()!=row.numel():
                raise ValueError("Invalid sparse source indices")
    blocks=[]
    legal=slots=0
    for start in range(0,len(sources),chunk_size):
        rows=sources[start:start+chunk_size]
        width=max(1,max(row.numel() for row in rows))
        idx=torch.zeros((len(rows),width),dtype=torch.long,device=q.device)
        allow=torch.zeros_like(idx,dtype=torch.bool)
        for j,row in enumerate(rows):
            length=row.numel()
            idx[j,:length]=row
            allow[j,:length]=True
            legal+=length
        slots+=idx.numel()
        blocks.append(indexed_chunk(q[:,:,start:start+len(rows)],k,v,idx,allow,empty_policy=empty_policy))
    if stats is not None:
        stats.update(legal_pairs_per_head=legal,padded_slots_per_head=slots-legal,evaluated_slots_per_head=slots)
    return torch.cat(blocks,dim=2)

