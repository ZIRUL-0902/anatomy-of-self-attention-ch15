"""Numerical callbacks shared by the notebook and tests."""
import math
import torch
from .online_softmax import online_softmax


def complexity_options(heads):
    if type(heads) is not int or not 1<=heads<=128:
        raise ValueError("Select between 1 and 128 query heads")
    return tuple(h for h in range(1,heads+1) if heads%h==0)


def online_explorer(logits,values,block_size,order):
    l=torch.as_tensor(logits,dtype=torch.float64)
    v=torch.as_tensor(values,dtype=torch.float64)
    if l.ndim!=1 or v.ndim!=2 or v.shape[0]!=l.numel() or type(block_size) is not int or block_size<=0:
        raise ValueError("Expected (n,) logits, (n,d_v) values and a positive integer block size")
    if order not in ("forward","reverse"):
        raise ValueError("Choose forward or reverse order")
    indices=None if order=="forward" else list(reversed(range(math.ceil(l.numel()/block_size))))
    result,trace=online_softmax(l[None],v,block_size,order=indices,trace=True)
    ref=l.softmax(-1)@v
    return dict(output=result[0].tolist(),reference=ref.tolist(),max_error=(ref-result[0]).abs().max().item(),
                trace=[dict(start=s["start"],stop=s["stop"],m=s["m"].item(),
                            normalizer=s["normalizer"].item(),u=s["u"].flatten().tolist(),
                            alpha=s["alpha"].item()) for s in trace])


def benchmark_selection(rows,implementation,stage,length,device,dtype,backend):
    keys=("implementation","execution_stage","key_length","device","dtype","requested_backend")
    targets=(implementation,stage,length,device,dtype,backend)
    matches=[r for r in rows if all(r[k]==v for k,v in zip(keys,targets))]
    if not matches:
        return [dict(status="NOT TESTED",error_message="No measured configuration matches this selection")]
    fields=("experiment_id","median_latency_ms","iqr_latency_ms","throughput_tokens_per_second",
            "throughput_definition","cpu_rss_bytes","incremental_peak_allocated_bytes",
            "maximum_absolute_error","status","error_message","observed_backend")
    return [{k:r.get(k) for k in fields} for r in matches]

