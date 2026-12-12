"""Execute the reference comparisons and serialize their numerical evidence."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
from src.complexity import (attention_core_flops,attention_matrix_bytes,attention_parameter_count,
    bytes_to_gib,bytes_to_mib,causal_pair_count,complexity_state,dense_pair_count,
    kv_cache_bytes,projection_flops,sliding_window_pair_count)
from src.dense_attention import align_mask,canonical_qkv,dense_attention,masked_softmax,official_sdpa
from src.grouped_query_attention import grouped_query_attention,kv_tensor_bytes
from src.kv_cache import DecodeModule,KVCache
from src.linear_attention import linear_attention
from src.online_softmax import online_softmax
from src.sliding_window_attention import sliding_window_attention
from src.sparse_attention import PATTERNS,connectivity,indexed_sparse_attention,legal_sources
from src.tiled_attention import tiled_attention


def error_metrics(reference,candidate,atol=1e-12,rtol=1e-12):
    reference=torch.as_tensor(reference,dtype=torch.float64).detach().cpu()
    candidate=torch.as_tensor(candidate,dtype=torch.float64).detach().cpu()
    if reference.shape!=candidate.shape:
        raise ValueError(f"Comparison shape mismatch: {reference.shape} vs {candidate.shape}")
    error=(reference-candidate).abs()
    norm=float(reference.norm())
    difference=float(error.norm())
    passed=bool(torch.allclose(candidate,reference,atol=atol,rtol=rtol))
    return dict(maximum_absolute_error=float(error.max()),mean_absolute_error=float(error.mean()),
                relative_l2_error=difference/norm if norm else (0. if difference==0 else None),
                reference_output_norm=norm,candidate_output_norm=float(candidate.norm()),
                numerical_tolerance=dict(atol=atol,rtol=rtol),status="PASS" if passed else "FAIL")


def online_state(block_size=2,scale=1.):
    weights=torch.arange(1,5,dtype=torch.float64)
    logits=weights.log()[None]*scale
    values=weights[:,None]
    result,states=online_softmax(logits,values,block_size,trace=True)
    return dict(logits=logits.tolist()[0],weights=logits.softmax(-1).tolist()[0],output=float(result.item()),
                trace=[{k:(v.item() if isinstance(v,torch.Tensor) else v) for k,v in s.items()} for s in states])


def verify_examples():
    checks={}
    def check(name,expected,actual,atol=1e-12,rtol=1e-12):
        check=error_metrics(expected,actual,atol,rtol)
        assert check["status"]=="PASS",(name,check)
        check.update(expected=torch.as_tensor(expected,dtype=torch.float64).tolist(),
                     actual=torch.as_tensor(actual,dtype=torch.float64).tolist())
        checks[name]=check
    g=torch.Generator().manual_seed(42)
    def rand(*shape):
        return torch.randn(shape,generator=g,dtype=torch.float64)
    lengths=[512,1024,2048,4096,8192,16384,32768]
    mib=[bytes_to_mib(attention_matrix_bytes(1,32,n,n,2)) for n in lengths]
    check("single FP16 attention matrix MiB",[16,64,256,1024,4096,16384,65536],mib,0,0)
    core=attention_core_flops(1,32,4096,4096,128,128)
    proj=projection_flops(1,4096,4096,32,32,128,128)
    check("canonical FLOPs",[274877906944,549755813888,824633720832],[core,proj,core+proj],0,0)
    cache_heads=(32,8,4,1)
    cache_mib=[bytes_to_mib(kv_cache_bytes(32,1,4096,h,128,128,2)) for h in cache_heads]
    check("KV cache MiB",[2048,512,256,64],cache_mib,0,0)
    contexts=[1024,2048,4096,8192,16384]
    kv_curves={str(h):[kv_cache_bytes(32,1,n,h,128,128,2) for n in contexts] for h in (32,16,8,4,2,1)}
    for h,m in zip(cache_heads,cache_mib):
        check(f"cache curve cross-section {h} heads",[m],[bytes_to_mib(kv_curves[str(h)][2])],0,0)
    param_heads=(32,8,1)
    params=[attention_parameter_count(4096,32,h,128,128) for h in param_heads]
    check("MHA/GQA/MQA parameters",[67108864,41943040,34603008],params,0,0)
    for hk in (8,2,1):
        shapes=[(16,8*3),(16,hk*3),(16,hk*2),(8*2,16)]
        actual=sum(torch.empty(shape).numel() for shape in shapes)
        check(f"projection tensor parameter count {hk} heads",[attention_parameter_count(16,8,hk,3,2)],[actual],0,0)
    exercises=(bytes_to_gib(attention_matrix_bytes(2,16,4096,4096,2)),
               bytes_to_gib(kv_cache_bytes(24,2,8192,8,128,128,2)),
               sliding_window_pair_count(1024,128),causal_pair_count(1024),
               attention_parameter_count(2048,16,4,128,128))
    check("complexity exercise references",[1,1.5,122944,524800,10485760],exercises,0,0)
    q,k,v=canonical_qkv()
    d=dense_attention(q,k,v,details=True)
    check("canonical Q",[[-.2,.8],[.4,.6],[1.1,.3]],q[0,0])
    check("canonical K",[[.8,.6],[.6,.2],[.3,.1]],k[0,0])
    check("canonical V",[[.9,-.6,.3],[.1,1.,-.1],[1.,-.5,.9]],v[0,0])
    check("canonical S",[[.32,.04,.02],[.68,.36,.18],[1.06,.72,.36]],d["S"][0,0])
    check("canonical A rounded",[[.38033862,.31202149,.30763989],[.40004994,.31903959,.28091047],
                                [.41738200,.32818765,.25443035]],d["A"][0,0],1e-8,0)
    check("canonical source row sums",torch.ones_like(d["A"].sum(-1)),d["A"].sum(-1))
    check("SDPA canonical",d["Z"],official_sdpa(q,k,v))
    np_rng=np.random.default_rng(42)
    q,k,v=(torch.from_numpy(np_rng.standard_normal(shape)) for shape in ((2,3,5,4),(2,3,7,4),(2,3,7,6)))
    qp,kp=torch.arange(3,8),torch.arange(7)
    valid=torch.tensor([[False,True,True,True,True,True,False],[True,True,False,True,True,True,True]])
    mask=align_mask(qp,kp)&valid[:,None,None,:]
    ref=dense_attention(q,k,v,mask)
    check("SDPA rectangular with padding",ref,official_sdpa(q,k,v,mask))
    tile={}
    check("tiled rectangular",dense_attention(q,k,v),tiled_attention(q,k,v,2,3,stats=tile))
    check("tiled position-aware causal with padding",ref,
          tiled_attention(q,k,v,2,3,causal=True,query_positions=qp,key_positions=kp,key_valid=valid,key_order=[2,0,1]))
    check("tiled all masked zero",torch.zeros_like(ref),
          tiled_attention(q,k,v,2,3,allowed=torch.zeros_like(mask),empty_policy="zero"))
    online=online_state()
    check("online canonical weights",[.1,.2,.3,.4],online["weights"])
    check("online canonical output",[3.],[online["output"]])
    t1,t2=online["trace"]
    check("online canonical state 1",[math.log(2),1.5,2.5,0.],[t1[k] for k in ("m","normalizer","u","alpha")])
    check("online canonical state 2",[math.log(4),2.5,7.5,.5],[t2[k] for k in ("m","normalizer","u","alpha")])
    l=rand(2,4,9)*1000
    v2=rand(2,9,3)
    lm=torch.ones(4,9,dtype=torch.bool)
    lm[0,:3]=False
    lm[2,:]=False
    z=masked_softmax(l,lm,"zero")@v2
    for block in (1,3,4,10):
        order=list(reversed(range(math.ceil(9/block))))
        check(f"online masked reversed blocks {block}",z,online_softmax(l,v2,block,lm,order=order,empty_policy="zero"))
    q,k,v=rand(2,2,9,4),rand(2,2,9,4),rand(2,2,9,3)
    pos=torch.arange(4,22,2)
    full=dense_attention(q,k,v,align_mask(pos,pos))
    for capacity in (None,9):
        cache=KVCache(2,2,4,3,dtype=q.dtype,device=q.device,capacity=capacity)
        steps=[]
        for i in range(9):
            prefix=dense_attention(q[:,:,:i+1],k[:,:,:i+1],v[:,:,:i+1],align_mask(pos[:i+1],pos[:i+1]))
            check(f"causal prefix {capacity} {i}",full[:,:,i:i+1],prefix[:,:,-1:])
            cache.append(k[:,:,i:i+1],v[:,:,i:i+1],pos[i:i+1])
            steps.append(cache.attend(q[:,:,i:i+1],pos[i:i+1]))
        check(f"cache stored keys {capacity}",k,cache.view()[0])
        check(f"cache stored values {capacity}",v,cache.view()[1])
        check(f"cache positions {capacity}",pos,cache.view()[2])
        check(f"cache incremental {capacity}",full,torch.cat(steps,dim=2))
        cache.reset()
        cache.append(k[:,:,:3],v[:,:,:3],pos[:3])
        cache.append(k[:,:,3:],v[:,:,3:],pos[3:])
        check(f"cache multiple new queries {capacity}",full[:,:,3:],cache.attend(q[:,:,3:],pos[3:]))
    # Chapter 12 block pattern: pre-norm attention, residual, pre-norm FFN, residual.
    with torch.random.fork_rng(devices=[]),torch.inference_mode():
        torch.manual_seed(42)
        layers=[(DecodeModule(8,2,4,3,device="cpu",dtype=q.dtype),
                 torch.nn.LayerNorm(8,dtype=q.dtype),torch.nn.LayerNorm(8,dtype=q.dtype),
                 torch.nn.Sequential(torch.nn.Linear(8,12,dtype=q.dtype),torch.nn.GELU(),torch.nn.Linear(12,8,dtype=q.dtype)))
                for _ in range(2)]
        x=rand(2,9,8)
        caches=[m.make_cache(2,9) for m,*_ in layers]
        def forward(x,p,cached=False):
            for j,(m,n1,n2,ff) in enumerate(layers):
                x=x+(m.decode(n1(x),p,caches[j]) if cached else m(n1(x),p))
                x=x+ff(n2(x))
            return x
        check("two-layer per-layer caching",forward(x,pos),
              torch.cat([forward(x[:,i:i+1],pos[i:i+1],True) for i in range(9)],dim=1))
    head_info={}
    for hkv in (8,2,1):
        q,k,v=rand(3,8,5,4),rand(3,hkv,7,4),rand(3,hkv,7,3)
        expected=grouped_query_attention(q,k,v,implementation="repeat")
        check(f"compact GQA {hkv}",expected,grouped_query_attention(q,k,v))
        try:
            candidate=grouped_query_attention(q,k,v,implementation="official")
        except (RuntimeError,TypeError,NotImplementedError) as exc:
            head_info[str(hkv)]=dict(official="UNSUPPORTED",reason=str(exc))
        else:
            check(f"official GQA {hkv}",expected,candidate)
            head_info[str(hkv)]=dict(official="PASS")
        head_info[str(hkv)].update(compact_bytes=kv_tensor_bytes(k,v),
                                  expanded_bytes=kv_tensor_bytes(k,v)*8//hkv)
    q,k,v=rand(2,3,12,4),rand(2,3,12,4),rand(2,3,12,2)
    sparse={}
    for pattern in PATTERNS:
        mask=connectivity(12,pattern)
        stats={}
        check(f"sparse {pattern}",dense_attention(q,k,v,mask),
              indexed_sparse_attention(q,k,v,legal_sources(mask),chunk_size=4,stats=stats))
        sparse[pattern]=dict(connectivity=mask.tolist(),density=float(mask.double().mean()),**stats)
    for window in (1,3,12,19):
        p=torch.arange(12)
        check(f"sliding window {window}",dense_attention(q,k,v,align_mask(p,p,window)),
              sliding_window_attention(q,k,v,window))
    q,k,v=q[:,:,:7],k,v
    p=torch.arange(5,12)
    kpos=torch.arange(12)
    valid=(kpos[None]>=torch.tensor([[4],[2]]))
    check("sliding window rectangular plus left padding",
          dense_attention(q,k,v,align_mask(p,kpos,3)&valid[:,None,None,:]),
          sliding_window_attention(q,k,v,3,query_positions=p,key_positions=kpos,key_valid=valid))
    q,k,v=rand(2,3,9,4),rand(2,3,9,4),rand(2,3,9,2)
    for causal in (False,True):
        check(f"linear matched kernel causal={causal}",linear_attention(q,k,v,implementation="dense",causal=causal),
              linear_attention(q,k,v,causal=causal))
    q,k,v=[torch.tensor(t,dtype=torch.float64)[None,None] for t in ([[1.,2.]],[[1.,0.],[1.,1.]],[[2.],[4.]])]
    z,t,c=linear_attention(q,k,v,precomputed_features=True,details=True)
    check("linear canonical T",[[6.],[4.]],t[0,0])
    check("linear canonical c",[2.,1.],c[0,0])
    check("linear canonical Z",[[3.5]],z[0,0])
    canonical={name:t[0,0].tolist() for name,t in d.items()}
    canonical.update(zip(("Q","K","V"),(t[0,0].tolist() for t in canonical_qkv())))
    return dict(status="PASS",seed=42,dtype="float64",checks=checks,canonical_dense=canonical,
                complexity=dict(lengths=lengths,attention_mib=mib,core_flops=core,projection_flops=proj,
                                cache_heads=cache_heads,cache_mib=cache_mib,context_lengths=contexts,kv_curves_bytes=kv_curves,parameter_heads=param_heads,parameters=params,
                                exercises=exercises),online=online,tile=tile,grouped=head_info,sparse=sparse,
                canonical_linear=dict(T=t[0,0].tolist(),c=c[0,0].tolist(),Z=z[0,0].tolist()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("results/numerical-verification.json"))
    args=parser.parse_args()
    torch.set_num_threads(1)
    result=verify_examples()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,allow_nan=False,indent=2)+"\n",encoding="utf-8")
    print(f"{len(result['checks'])} numerical comparisons passed: {args.output}")


if __name__=="__main__":
    main()

