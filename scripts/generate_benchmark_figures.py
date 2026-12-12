"""Render actual benchmark observations with matched comparison boundaries."""
import argparse
import json
from pathlib import Path
from scripts.generate_ch15_figures import A,GRAY,IO,K,PINK,Q,axes,page,plot_grid,plt


FIGURES=("benchmark-latency-scaling.png","benchmark-memory-scaling.png","benchmark-numerical-error.png",
         "benchmark-kv-cache-decode.png","benchmark-throughput-comparison.png")


def measured(rows,family,name=None,metric="median_latency_ms"):
    return sorted((r for r in rows if r["attention_type"]==family and
                   (name is None or r["implementation"]==name) and r["status"]=="PASS" and
                   r.get(metric) is not None),key=lambda r:r["key_length"])


def series(ax,rows,field,label,color,*,factor=1.,variability=False):
    if not rows:
        return False
    x=[r["key_length"] for r in rows]
    ax.plot(x,[r[field]/factor for r in rows],"o-",lw=2,markersize=5.5,label=label,color=color)
    if variability:
        ax.fill_between(x,[r["q1_latency_ms"]/factor for r in rows],
                        [r["q3_latency_ms"]/factor for r in rows],color=color,alpha=.14)
    return True


def legend(ax):
    handles,labels=ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles,labels,frameon=False,fontsize=10)


def space_axis(ax,xlabel="Key sequence length"):
    ax.set_xscale("log",base=2)
    lengths=sorted({int(x) for line in ax.lines for x in line.get_xdata()})
    if lengths:
        ax.set_xticks(lengths,labels=[f"{n:,}" for n in lengths])
    ax.set_xlabel(xlabel)
    plot_grid(ax)


def generate(source,output):
    doc=json.loads(Path(source).read_text(encoding="utf-8"))
    rows=doc["observations"]
    cfg=doc["configuration"]
    device=cfg["device"]
    dtype=cfg.get("dtype") or (cfg.get("dtype_candidates") or ["float32"])[0]
    rows=[r for r in rows if r["device"]==device and r["dtype"]==dtype]
    env=doc["environment"]
    name=env["cpu"] if device=="cpu" else env["cuda_device"] or "CUDA unavailable"
    tag=f"{name}   ·   {cfg['mode']}   ·   {dtype}   ·   {cfg['measured_iterations']} repetitions per method"
    s=[("dense","explicit","Explicit dense",A),("sdpa","Auto","SDPA Auto",Q),("tiled","online tiles","Educational tiles",IO)]
    figs=[]
    f=page("LAB 09 A","Attention Latency by Sequence Length",tag,
           "Output-only kernel. Lines are medians. Shading spans the 25th to 75th percentiles.")
    a=axes(f,[.12,.21,.78,.55])
    for family,method,label,color in s:
        series(a,measured(rows,family,method),"median_latency_ms",label,color,variability=True)
    a.set(yscale="log",ylabel="Median wall time (ms)" if device=="cpu" else "Median latency (ms)")
    space_axis(a)
    legend(a)
    figs.append(f)

    f=page("LAB 09 B","Measured Memory and Theoretical Tensor Size",tag,
           "CPU RSS includes process startup and allocator behavior. CUDA uses the PyTorch allocator boundary.")
    a=axes(f,[.11,.225,.355,.51])
    field="cpu_rss_bytes" if device=="cpu" else "incremental_peak_allocated_bytes"
    found=False
    for family,method,label,color in s:
        found=series(a,measured(rows,family,method,field),field,label,color,factor=2**20) or found
    a.set(ylabel="Process lifetime peak RSS (MiB)" if device=="cpu" else "Incremental allocated peak (MiB)",
          title="Measured memory")
    if not found:
        a.text(.5,.5,"No measured memory",ha="center",transform=a.transAxes)
    space_axis(a)
    legend(a)
    a=axes(f,[.575,.225,.345,.51])
    series(a,measured(rows,"dense","explicit","theoretical_attention_matrix_bytes"),
           "theoretical_attention_matrix_bytes","One dense matrix",GRAY,factor=2**20)
    a.set(yscale="log",ylabel="One dense matrix (MiB)",title="Theoretical storage")
    space_axis(a)
    legend(a)
    figs.append(f)

    f=page("LAB 09 C","Numerical Differences Against Matching References",tag,
           "Each curve uses the mathematical reference of its own formulation. Exact zeros are plotted at the baseline.")
    a=axes(f,[.12,.21,.78,.55])
    for family,method,label,color in s[1:]+[
            ("window","sliding window","Sliding vs. dense window",PINK),("linear","factorized","Factorized vs. matched kernel",K)]:
        series(a,measured(rows,family,method,"maximum_absolute_error"),"maximum_absolute_error",label,color)
    a.set(ylabel="Maximum absolute output error",ylim=(0,None))
    a.ticklabel_format(axis="y",style="sci",scilimits=(0,0))
    space_axis(a)
    legend(a)
    figs.append(f)

    f=page("LAB 09 D","KV Cache Decode Latency",tag,
           "Each method contributes the last-position output. Left panel times preprojected tensors. Right includes projections.")
    for boundary,x in (("attention-only",.11),("module-level",.575)):
        a=axes(f,[x,.225,.345,.51])
        for method,color in (("full prefix",A),("dynamic",K),("preallocated",Q)):
            series(a,measured(rows,"decode",f"{boundary} {method}"),"median_latency_ms",method.title(),color,
                   variability=True)
        a.set(title=boundary.title(),yscale="log",ylabel="Median latency (ms)")
        space_axis(a,"Key length after append")
        legend(a)
    figs.append(f)

    f=page("LAB 09 E","Output-Only Kernel Throughput",tag,
           "Unit = query positions across the batch divided by median seconds. Prompt-kernel work unit.")
    a=axes(f,[.12,.21,.78,.55])
    for family,method,label,color in s:
        series(a,measured(rows,family,method,"throughput_tokens_per_second"),"throughput_tokens_per_second",label,color)
    a.set(yscale="log",ylabel="Query positions / second")
    space_axis(a)
    legend(a)
    figs.append(f)

    destination=Path(output)
    destination.mkdir(parents=True,exist_ok=True)
    for file,fig in zip(FIGURES,figs):
        fig.savefig(destination/file,dpi=300,facecolor="white")
        plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",default="results/benchmark-results.json")
    p.add_argument("--output",default="assets/figures/lab09")
    args=p.parse_args()
    generate(args.input,args.output)


if __name__=="__main__":
    main()

