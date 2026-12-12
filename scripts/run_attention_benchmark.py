"""Run a reproducible attention benchmark, optionally with isolated RSS workers."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys
import warnings
import torch
from scripts.verify_ch15_numerical_examples import error_metrics
from src.benchmarking import (FIELDS,cuda_memory,environment,failure_status,interleaved_samples,
    latency_statistics,observed_sdpa,process_peak_rss,tensor_bytes,write_results)
from src.complexity import attention_matrix_bytes
from src.dense_attention import align_mask,dense_attention,official_sdpa
from src.grouped_query_attention import grouped_query_attention
from src.kv_cache import DecodeModule
from src.linear_attention import linear_attention
from src.sliding_window_attention import sliding_window_attention
from src.sparse_attention import indexed_sparse_attention
from src.tiled_attention import tiled_attention

BACKENDS=("Auto","MATH","FLASH_ATTENTION","EFFICIENT_ATTENTION","CUDNN_ATTENTION","OVERRIDEABLE")
DESCRIPTIONS={
    "dense":"Explicit dense output only","sdpa":"Official SDPA output only",
    "tiled":"Python Q/K tiles + online reduction", "window":"Causal local attention",
    "sparse":"Local causal indexed connectivity", "linear":"Matched ELU+1 kernel",
    "sharing":"Same compact head-sharing definition","training":"Differentiable attention kernel",
    "decode":"Last-position output, same module/attention parameters",
    "append":"KV append only; cache restored outside timing",
    "cumulative":"All P+1 through P+G last-position outputs; prefill setup outside timing"}
TOLERANCE={"float32":(3e-5,3e-5),"float16":(3e-2,3e-2),"bfloat16":(.15,.15)}


def no_setup():
    pass


def make_qkv(config,n,*,hk=None):
    device=config["device"]
    g=torch.Generator(device=device).manual_seed(config["seed"]+n)
    b,h,d,v=(config[k] for k in ("batch_size","query_heads","head_dimension","value_head_dimension"))
    hk=h if hk is None else hk
    opts=dict(generator=g,device=device,dtype=getattr(torch,config["dtype"]))
    return (torch.randn((b,h,n,d),**opts),torch.randn((b,hk,n,d),**opts),torch.randn((b,hk,n,v),**opts))


def rss_observation(config,n,implementation):
    q,k,v=make_qkv(config,n)
    baseline=process_peak_rss()
    with torch.inference_mode():
        if implementation=="explicit":
            value=dense_attention(q,k,v,validate=False)
        elif implementation=="online tiles":
            value=tiled_attention(q,k,v,config["query_block_size"],config["key_block_size"],validate=False)
        else:
            value=official_sdpa(q,k,v)
    return dict(cpu_baseline_peak_rss_bytes=baseline,cpu_rss_bytes=process_peak_rss())


def run_benchmarks(config,*,isolate_rss=False,timing_method=None):
    torch.set_num_threads(config["cpu_threads"])
    env=environment(config["device"])
    device=torch.device(config["device"])
    method=timing_method or ("synchronized_wall" if device.type=="cuda" else "perf_counter")
    rows,raw,orders=[],{},{}
    precisions=config.get("dtype_candidates") or [config["dtype"]]
    dtype_bytes={"float32":4,"float16":2,"bfloat16":2}
    for dtype in precisions:
        cfg=dict(config,dtype=dtype)
        atol,rtol=TOLERANCE[dtype]
        b,h,d,dv,D=(cfg[k] for k in ("batch_size","query_heads","head_dimension",
                                     "value_head_dimension","model_dimension"))
        s=dtype_bytes[dtype]
        w,qb,kb=(cfg[k] for k in ("window_size","query_block_size","key_block_size"))

        def row(family,name,n,*,nq=None,nk=None,hkv=None,stage="prefill-like",mask="none",**extra):
            nq=n if nq is None else nq
            nk=n if nk is None else nk
            hkv=h if hkv is None else hkv
            base=dict.fromkeys(FIELDS)
            base.update(experiment_id=f"{cfg['mode']}:{dtype}:{n}:{family}:{name}",implementation=name,
                attention_type=family,execution_stage=stage,comparison_boundary=DESCRIPTIONS[family],
                device=str(device),device_name=env["cpu"] if device.type=="cpu" else env["cuda_device"],
                software_version=env["software"]["pytorch"],dtype=dtype,batch_size=b,query_heads=h,kv_heads=hkv,
                query_length=nq,key_length=nk,key_dimension=d,value_dimension=dv,mask_type=mask,
                warmup_iterations=cfg["warmup_iterations"],measured_iterations=cfg["measured_iterations"],
                operations_per_sample=1,timing_method=method,cpu_threads=cfg["cpu_threads"],
                theoretical_attention_matrix_bytes=attention_matrix_bytes(b,h,nq,nk,s))
            base.update(extra)
            return base

        def suite(family,n,entries,reference,*,tokens=None,values=None,training=False):
            rows_by_name={}
            prepared={}
            context=torch.enable_grad() if training else torch.inference_mode()
            with context:
                for r,setup,fn in entries:
                    name=r["implementation"]
                    rows.append(r)
                    rows_by_name[name]=r
                    r["reference_definition"]=reference
                    caught=[]
                    try:
                        setup()
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            out=fn()
                        if caught:
                            r["notes"]="; ".join(filter(None,(r["notes"],*(str(x.message) for x in caught))))
                        outputs=out if isinstance(out,tuple) else (out,)
                        if values is not None:
                            candidate=torch.cat([t.detach().flatten() for t in outputs]) if len(outputs)>1 else out
                            r.update(error_metrics(values,candidate,atol,rtol))
                            del candidate
                        else:
                            r["status"]="PASS"
                        r["logical_output_bytes"]=tensor_bytes(*outputs)
                        del out,outputs
                        if r["status"]!="PASS":
                            r["error_message"]="Output exceeded documented numerical tolerance"
                            continue
                        if r["requested_backend"] is not None:
                            try:
                                setup()
                                r["observed_backend"]=observed_sdpa(fn,device)
                            except (RuntimeError,NotImplementedError) as exc:
                                r["notes"]="; ".join(filter(None,(r["notes"],"Profiler: "+str(exc))))
                        if device.type=="cuda":
                            r.update(cuda_memory(setup,fn,device))
                        prepared[name]=(setup,fn)
                    except (RuntimeError,TypeError,NotImplementedError) as exc:
                        r.update(status=failure_status(exc),error_message=str(exc))
                        if caught:
                            r["notes"]="; ".join(str(x.message) for x in caught)
                timings,order,failures=interleaved_samples(prepared,cfg,method=method)
                orders[next(iter(rows_by_name.values()))["experiment_id"]]=order
                for name,(status,error) in failures.items():
                    rows_by_name[name].update(status=status,error_message=error)
                for name,samples in timings.items():
                    r=rows_by_name[name]
                    raw[r["experiment_id"]]=samples
                    if name in failures:
                        continue
                    r.update(latency_statistics(samples))
                    if tokens is not None:
                        count,unit=tokens
                        r.update(throughput_definition=f"{count} {unit} / median seconds",
                                 throughput_tokens_per_second=1000*count/r["median_latency_ms"])
            return rows_by_name

        for n in cfg["sequence_lengths"]:
            if device.type=="cuda":
                reason=None
                if not env["cuda_available"]:
                    reason="CUDA runtime unavailable"
                elif dtype=="bfloat16" and not torch.cuda.is_bf16_supported():
                    reason="Device does not support bfloat16"
                else:
                    free,_=torch.cuda.mem_get_info(device)
                    budget=min(cfg["cuda_budget_bytes"],int(free*cfg["cuda_free_fraction"]))
                    # Conservative bound covers FP32 intermediates and multiple training matrices.
                    bound=12*b*h*n*n*max(s,4)+32*b*n*D*max(s,4)+12*D*D*max(s,4)
                    if bound>budget:
                        reason=f"Theoretical working-set bound {bound} B exceeds budget {budget} B"
                if reason:
                    status="SKIPPED_PREFLIGHT" if reason.startswith("Theoretical") else "NOT TESTED"
                    for family,name in [("dense","explicit")]+[("sdpa",x) for x in BACKENDS]+[
                        ("tiled","online tiles"),("decode","full and cached"),("append","two cache strategies"),
                        ("training","forward and backward"),("sparse","dense and indexed"),("window","dense and local"),
                        ("linear","matched implementations"),("sharing","compact and repeated")]:
                        rows.append(row(family,name,n,status=status,error_message=reason,
                                        requested_backend=name if family=="sdpa" else None))
                    continue
            q,k,v=make_qkv(cfg,n)
            pos=torch.arange(n,device=device)
            input_bytes=tensor_bytes(q,k,v)

            def entry(family,name,fn,**kwargs):
                return row(family,name,n,logical_input_bytes=input_bytes,**kwargs),no_setup,fn

            with torch.inference_mode():
                reference_inputs=tuple(t.double() for t in (q,k,v))
                dense_ref=dense_attention(*reference_inputs)
                plain=lambda: dense_attention(q,k,v,validate=False)
                dense_rows=suite("dense",n,[entry("dense","explicit",plain)],"Validated float64 explicit softmax on actual candidate inputs",
                                 values=dense_ref,tokens=(b*n,"query token positions"))
                sdpa_rows=suite("sdpa",n,[entry("sdpa",backend,lambda backend=backend:official_sdpa(q,k,v,backend=backend),
                            requested_backend=backend) for backend in BACKENDS],"Float64 explicit softmax on actual candidate inputs",
                            values=dense_ref,tokens=(b*n,"query token positions"))
                tiled_rows=suite("tiled",n,[entry("tiled","online tiles",lambda:tiled_attention(q,k,v,qb,kb,validate=False),
                    query_block_size=min(qb,n),key_block_size=(n+1)//2 if min(qb,kb)>=n and n>1 else min(kb,n))],
                    "Float64 explicit softmax on actual candidate inputs",values=dense_ref,tokens=(b*n,"query token positions"))
                if isolate_rss and device.type=="cpu":
                    for label,result in (("explicit",dense_rows["explicit"]),("Auto",sdpa_rows["Auto"]),("online tiles",tiled_rows["online tiles"])):
                        if result["status"]!="PASS":
                            continue
                        proc=subprocess.run([sys.executable,"-m","scripts.run_attention_benchmark","--rss-worker",
                                              json.dumps(dict(config=cfg,n=n,implementation=label))],
                                             text=True,capture_output=True)
                        if proc.returncode==0:
                            result.update(json.loads(proc.stdout))
                            result["memory_measurement_method"]="Isolated process ru_maxrss; absolute lifetime high water"
                        else:
                            result["memory_measurement_method"]="Unavailable: isolated RSS worker failed"
                            result["notes"]="; ".join(filter(None,(result["notes"],proc.stderr.strip())))
                for family,width in (("sparse",3),("window",w)):
                    # Mask setup stays outside timing for both implementations.
                    mask=align_mask(pos,pos,width)
                    ref=dense_attention(*reference_inputs,mask)
                    if family=="sparse":
                        sources=tuple(torch.arange(max(0,i-width+1),i+1,device=device) for i in range(n))
                        candidate=lambda:indexed_sparse_attention(q,k,v,sources,validate=False)
                    else:
                        candidate=lambda:sliding_window_attention(q,k,v,width,validate=False)
                    suite(family,n,[entry(family,"dense mask",lambda:dense_attention(q,k,v,mask,validate=False),
                                          mask_type="causal local",window_size=width),
                                    entry(family,"indexed" if family=="sparse" else "sliding window",candidate,
                                          mask_type="causal local",window_size=width)],
                          f"Float64 explicit softmax over causal local width {width}",values=ref,
                          tokens=(b*n,"query token positions"))
                for causal in (False,True):
                    family="linear"
                    suffix=" causal" if causal else ""
                    ref=linear_attention(*reference_inputs,implementation="dense",causal=causal)
                    entries=[entry(family,label+suffix,lambda kind=kind:linear_attention(
                        q,k,v,implementation=kind,causal=causal,validate=False),
                        mask_type="causal" if causal else "none")
                        for label,kind in (("matched dense","dense"),("recurrent" if causal else "factorized","factorized"))]
                    suite(family,n,entries,"Float64 explicit ELU+1 kernel, same epsilon and causality",
                          values=ref,tokens=(b*n,"query token positions"))
                for hk in sorted({h,max(1,h//4),1},reverse=True):
                    gq,gk,gv=make_qkv(cfg,n,hk=hk)
                    ref=grouped_query_attention(gq.double(),gk.double(),gv.double(),implementation="repeat")
                    kvbytes=tensor_bytes(gk,gv)
                    entries=[(row("sharing",f"{kind} h_kv={hk}",n,hkv=hk,logical_input_bytes=tensor_bytes(gq,gk,gv),
                        logical_cache_bytes=kvbytes,compact_kv_bytes=kvbytes,expanded_kv_bytes=kvbytes*h//hk,
                        requested_backend="Auto" if kind=="official" else None),
                        no_setup,lambda kind=kind:grouped_query_attention(gq,gk,gv,implementation=kind,validate=False))
                        for kind in ("compact","repeat","official")]
                    suite("sharing",n,entries,"Float64 explicit repetition for the same candidate KV values",
                          values=ref,tokens=(b*n,"query token positions"))

            del reference_inputs,ref,dense_ref
            training_inputs=tuple(t.detach().requires_grad_() for t in (q,k,v))
            def training_call(kind,backward):
                y=(dense_attention(*training_inputs,validate=False) if kind=="explicit" else official_sdpa(*training_inputs))
                loss=y.square().mean()
                if backward:
                    gradients=torch.autograd.grad(loss,training_inputs)
                    return (y,*gradients)
                return y
            for back in (False,True):
                stage="training-forward-backward" if back else "training-forward"
                expected=training_call("explicit",back)
                if back:
                    expected=torch.cat([t.detach().flatten() for t in expected])
                else:
                    expected=expected.detach()
                suite("training",n,[entry("training",f"{kind} {stage}",lambda kind=kind:training_call(kind,back),
                                    stage=stage,notes="Loss = mean(Z²); no optimizer or accumulated gradients")
                                    for kind in ("explicit","SDPA Auto")],
                      "Explicit dense outputs" + (" and Q/K/V gradients" if back else ""),
                      values=expected,training=True,tokens=(b*n,"input token positions"))

            with torch.inference_mode():
                g=torch.Generator(device=device).manual_seed(cfg["seed"])
                x=torch.randn((b,n+1,D),generator=g,device=device,dtype=getattr(torch,dtype))
                positions=torch.arange(n+1,device=device)
                torch.manual_seed(cfg["seed"])
                model=DecodeModule(D,h,d,dv,device=device,dtype=x.dtype).eval()
                dq,dk,dvalue=model.project(x)
                next_q,next_k,next_v=(t[:,:,-1:] for t in (dq,dk,dvalue))
                causal=align_mask(positions,positions)
                cachebytes=tensor_bytes(dk,dvalue)
                a=lambda:dense_attention(dq,dk,dvalue,causal,validate=False)[:,:,-1:]
                c=lambda:model(x,positions)[:,-1:]
                for boundary,reference in (("attention-only",a),("module-level",c)):
                    entries=[(row("decode",f"{boundary} full prefix",n,nq=n+1,nk=n+1,mask="causal",
                                  stage="decode",comparison_boundary=f"{boundary}; full prefix causal output, keep last",
                                  logical_input_bytes=tensor_bytes(dq,dk,dvalue) if boundary=="attention-only" else tensor_bytes(x)),
                              no_setup,reference)]
                    for label,cap in (("dynamic",None),("preallocated",n+1)):
                        cache=model.make_cache(b,cap)
                        def restore(cache=cache):
                            cache.reset()
                            cache.append(dk[:,:,:-1],dvalue[:,:,:-1],positions[:-1],validate=False)
                        if boundary=="attention-only":
                            # B is the read path, so populate the new token outside timing.
                            def setup(restore=restore,cache=cache):
                                restore()
                                cache.append(next_k,next_v,positions[-1:],validate=False)
                            fn=lambda cache=cache:cache.attend(next_q,positions[-1:],validate=False)
                        else:
                            setup=restore
                            fn=lambda cache=cache:model.decode(x[:,-1:],positions[-1:],cache)
                        entries.append((row("decode",f"{boundary} {label}",n,nq=1,nk=n+1,mask="absolute causal",
                            stage="decode",cache_length=n+1 if boundary=="attention-only" else n,cache_capacity=cap,
                            comparison_boundary=f"{boundary}; " + ("existing cache read" if boundary=="attention-only" else "new QKV + append + read + output projection"),
                            logical_cache_bytes=cachebytes,
                            logical_input_bytes=tensor_bytes(next_q) if boundary=="attention-only" else tensor_bytes(x[:,-1:])),
                            setup,fn))
                    suite("decode",n,entries,f"{boundary} full prefix, return last output",
                          values=reference(),tokens=(b,"last-position outputs"))
                append_entries=[]
                for label,cap in (("dynamic",None),("preallocated",n+1)):
                    cache=model.make_cache(b,cap)
                    def setup(cache=cache):
                        cache.reset()
                        cache.append(dk[:,:,:-1],dvalue[:,:,:-1],positions[:-1],validate=False)
                    def append(cache=cache):
                        cache.append(next_k,next_v,positions[-1:],validate=False)
                        ck,cv,_=cache.view()
                        return ck
                    append_entries.append((row("append",label,n,nq=1,nk=n+1,stage="decode",cache_length=n,
                        cache_capacity=cap,logical_cache_bytes=cachebytes,logical_input_bytes=tensor_bytes(next_k,next_v),
                        theoretical_attention_matrix_bytes=None),setup,append))
                suite("append",n,append_entries,"Final stored key tensor",values=dk)
        if any(r["dtype"]==dtype and r["status"]=="PASS" for r in rows):
            with torch.inference_mode():
                P,G=(cfg[k] for k in ("prompt_length","decode_passes"))
                N=P+G
                g=torch.Generator(device=device).manual_seed(cfg["seed"])
                x=torch.randn((b,N,D),generator=g,device=device,dtype=getattr(torch,dtype))
                p=torch.arange(N,device=device)
                torch.manual_seed(cfg["seed"])
                model=DecodeModule(D,h,d,dv,device=device,dtype=x.dtype).eval()
                _,pk,pv=model.project(x[:,:P])
                def recompute():
                    return torch.cat([model(x[:,:i+1],p[:i+1])[:,-1:] for i in range(P,N)],dim=1)
                entries=[(row("cumulative","full prefix",P,nq=G,nk=N,stage="decode",prompt_length=P,decode_passes=G,
                              theoretical_attention_matrix_bytes=None,logical_input_bytes=tensor_bytes(x)),
                          no_setup,recompute)]
                for label,cap in (("dynamic",None),("preallocated",N)):
                    cache=model.make_cache(b,cap)
                    def setup(cache=cache):
                        cache.reset()
                        cache.append(pk,pv,p[:P],validate=False)
                    def decode(cache=cache):
                        return torch.cat([model.decode(x[:,i:i+1],p[i:i+1],cache) for i in range(P,N)],dim=1)
                    entries.append((row("cumulative",label,P,nq=G,nk=N,stage="decode",prompt_length=P,decode_passes=G,
                        cache_length=P,cache_capacity=cap,logical_cache_bytes=b*h*N*(d+dv)*s,
                        theoretical_attention_matrix_bytes=None,logical_input_bytes=tensor_bytes(x[:,P:])),setup,decode))
                suite("cumulative",P,entries,"Full prefix module, stacked last-position outputs",values=recompute(),
                      tokens=(b*G,"post-prefill forward position outputs"))
    return env,rows,raw,orders


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,default=Path("configs/benchmark-cpu.json"))
    p.add_argument("--quick",action="store_true")
    p.add_argument("--output",type=Path,default=Path("results"))
    p.add_argument("--no-rss",action="store_true")
    p.add_argument("--timing",choices=("synchronized_wall","cuda_event"))
    p.add_argument("--rss-worker")
    args=p.parse_args()
    if args.rss_worker:
        worker=json.loads(args.rss_worker)
        torch.set_num_threads(worker["config"]["cpu_threads"])
        print(json.dumps(rss_observation(**worker),allow_nan=False))
        return
    cfg=json.loads(args.config.read_text())
    if args.quick:
        cfg.update(cfg["quick"])
    cfg["mode"]="quick" if args.quick else "full"
    env,rows,raw,orders=run_benchmarks(cfg,isolate_rss=not args.no_rss,timing_method=args.timing)
    write_results(args.output,env,cfg,rows,raw,orders)
    counts=defaultdict(int)
    for r in rows:
        counts[r["status"]]+=1
    print(dict(counts),args.output)
    if counts["FAIL"] or counts["OOM"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()

