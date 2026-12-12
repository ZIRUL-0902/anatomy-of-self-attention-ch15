"""Timing, device observation, allocator accounting and strict result exports."""
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time
import warnings
import torch

FIELDS=("experiment_id implementation attention_type execution_stage comparison_boundary device device_name "
        "software_version dtype batch_size query_heads kv_heads query_length key_length key_dimension "
        "value_dimension window_size query_block_size key_block_size mask_type requested_backend observed_backend "
        "warmup_iterations measured_iterations operations_per_sample timing_method cpu_threads median_latency_ms "
        "mean_latency_ms std_latency_ms min_latency_ms max_latency_ms q1_latency_ms q3_latency_ms iqr_latency_ms "
        "p95_latency_ms throughput_tokens_per_second throughput_definition logical_input_bytes logical_output_bytes "
        "logical_cache_bytes compact_kv_bytes expanded_kv_bytes theoretical_attention_matrix_bytes "
        "baseline_allocated_bytes baseline_reserved_bytes peak_allocated_bytes incremental_peak_bytes "
        "incremental_peak_allocated_bytes peak_reserved_bytes cpu_rss_bytes cpu_baseline_peak_rss_bytes "
        "memory_measurement_method maximum_absolute_error mean_absolute_error relative_l2_error "
        "reference_output_norm candidate_output_norm reference_definition numerical_tolerance cache_length "
        "cache_capacity prompt_length decode_passes status error_message notes").split()


def environment(device="cpu"):
    import importlib.metadata as meta
    gpu=torch.cuda.is_available()
    name=platform.processor() or platform.machine()
    physical=None
    if sys.platform=="darwin":
        for attr,key in (("machdep.cpu.brand_string","name"),("hw.memsize","physical")):
            raw=subprocess.run(["sysctl","-n",attr],capture_output=True,text=True).stdout.strip()
            if raw and key=="name":
                name=raw
            if raw.isdigit() and key=="physical":
                physical=int(raw)
    elif hasattr(os,"sysconf"):
        physical=os.sysconf("SC_PHYS_PAGES")*os.sysconf("SC_PAGE_SIZE")
    software={"python":platform.python_version(),"pytorch":str(torch.__version__)}
    for pkg in ("numpy","matplotlib","ipywidgets","nbformat","nbclient","ipykernel"):
        try:
            software[pkg]=meta.version(pkg)
        except meta.PackageNotFoundError:
            software[pkg]=None
    return dict(platform=platform.platform(),architecture=platform.machine(),cpu=name,
                cpu_logical_cores=os.cpu_count(),physical_memory_bytes=physical,software=software,
                threads=torch.get_num_threads(),requested_device=device,cuda_available=gpu,
                cuda_version=torch.version.cuda,cuda_device=torch.cuda.get_device_name(0) if gpu else None,
                cuda_total_memory_bytes=torch.cuda.get_device_properties(0).total_memory if gpu else None,
                cuda_compute_capability=torch.cuda.get_device_capability(0) if gpu else None,
                cudnn_version=torch.backends.cudnn.version() if gpu else None,
                mps_available=torch.backends.mps.is_available())


def tensor_bytes(*tensors):
    return sum(t.numel()*t.element_size() for t in tensors)


def quantile(samples,p):
    x=sorted(samples)
    i=(len(x)-1)*p
    j=int(i)
    return x[j]+(i-j)*(x[min(j+1,len(x)-1)]-x[j])


def latency_statistics(samples):
    lo,hi=quantile(samples,.25),quantile(samples,.75)
    return dict(median_latency_ms=statistics.median(samples),mean_latency_ms=statistics.mean(samples),
                std_latency_ms=statistics.stdev(samples) if len(samples)>1 else None,
                min_latency_ms=min(samples),max_latency_ms=max(samples),q1_latency_ms=lo,q3_latency_ms=hi,
                iqr_latency_ms=hi-lo,p95_latency_ms=quantile(samples,.95) if len(samples)>=20 else None)


def measure_call(fn,device,method):
    if device.type=="cuda":
        torch.cuda.synchronize(device)
        if method=="cuda_event":
            with torch.cuda.device(device):
                stream=torch.cuda.current_stream(device)
                start=torch.cuda.Event(enable_timing=True)
                stop=torch.cuda.Event(enable_timing=True)
                start.record(stream)
                value=fn()
                stop.record(stream)
                stop.synchronize()
                return start.elapsed_time(stop)
    start=time.perf_counter_ns()
    value=fn()
    if device.type=="cuda":
        torch.cuda.synchronize(device)
    return (time.perf_counter_ns()-start)/1e6


def interleaved_samples(candidates,config,*,method):
    """Prepare outside timing and use a deterministically shuffled order each trial."""
    rng=random.Random(config["seed"])
    device=torch.device(config["device"])
    warmup,measured=(config[k] for k in ("warmup_iterations","measured_iterations"))
    live=dict(candidates)
    raw=defaultdict(list)
    order=[]
    errors={}
    for i in range(warmup+measured):
        names=list(live)
        rng.shuffle(names)
        if i>=warmup:
            order.append(names)
        for name in names:
            try:
                setup,fn=live[name]
                setup()
                sample=measure_call(fn,device,method)
            except (RuntimeError,NotImplementedError) as exc:
                errors[name]=(failure_status(exc),str(exc))
                live.pop(name)
            else:
                if i>=warmup:
                    raw[name].append(sample)
    return raw,order,errors


def failure_status(exc):
    if isinstance(exc,torch.OutOfMemoryError) or "out of memory" in str(exc).lower():
        return "OOM"
    if isinstance(exc,(NotImplementedError,TypeError)) or any(x in str(exc).lower() for x in
            ("no available kernel","no viable backend","not implemented","not supported","no suitable kernel")):
        return "UNSUPPORTED"
    return "FAIL"


def observed_sdpa(fn,device):
    act=[torch.profiler.ProfilerActivity.CPU]
    if device.type=="cuda":
        act.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=act) as prof:
        fn()
        if device.type=="cuda":
            torch.cuda.synchronize(device)
    names=sorted({e.key for e in prof.key_averages() if
                  "_scaled_dot_product" in e.key or "fused_attention" in e.key})
    return ", ".join(names) or None


def cuda_memory(setup,fn,device):
    setup()
    torch.cuda.synchronize(device)
    baseline=torch.cuda.memory_allocated(device)
    reserved=torch.cuda.memory_reserved(device)
    torch.cuda.reset_peak_memory_stats(device)
    value=fn()
    torch.cuda.synchronize(device)
    peak=torch.cuda.max_memory_allocated(device)
    return dict(baseline_allocated_bytes=baseline,baseline_reserved_bytes=reserved,peak_allocated_bytes=peak,
                incremental_peak_bytes=peak-baseline,incremental_peak_allocated_bytes=peak-baseline,
                peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                memory_measurement_method="CUDA allocator high water during one call; prepared inputs in baseline")


def process_peak_rss():
    if sys.platform not in ("darwin","linux"):
        return None
    import resource
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak)*(1 if sys.platform=="darwin" else 1024)


def dump_json(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def write_results(output,env,config,rows,raw,orders):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    dump_json(output/"environment.json",env)
    dump_json(output/"benchmark-results.json",dict(environment=env,configuration=config,observations=rows))
    dump_json(output/"raw-timing-samples.json",dict(units="ms",trial_orders=orders,samples=raw))
    with (output/"benchmark-results.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v
                             for k,v in row.items()})

