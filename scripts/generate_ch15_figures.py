"""Generate the twelve Chapter 15 educational figures with original layouts."""
import argparse
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.font_manager import get_font_names
from matplotlib.patches import FancyBboxPatch, Rectangle
from scripts.verify_ch15_numerical_examples import verify_examples
from src.dense_attention import align_mask

INK="#0F172A"
Q="#2563EB"
K="#D97706"
V="#059669"
A="#7C3AED"
IO="#0D9488"
GRAY="#64748B"
GRID="#E2E8F0"
ALLOW="#D1FAE5"
PINK="#DB2777"
plt.rcParams.update({"font.family":"Inter" if "Inter" in get_font_names() else "DejaVu Sans",
    "text.color":INK,"axes.labelcolor":INK,"axes.edgecolor":GRID,"xtick.color":GRAY,
    "ytick.color":GRAY,"axes.titlecolor":INK,"font.size":13,"axes.spines.top":False,"axes.spines.right":False})


def page(number,title,subtitle,caption):
    f=plt.figure(figsize=(16,9),dpi=300,facecolor="white")
    label=f"FIGURE 15-{number}" if isinstance(number,int) else str(number)
    f.text(.065,.94,f"ANATOMY OF SELF-ATTENTION     /     CHAPTER 15     /     {label}",fontsize=11,weight="bold",color=IO)
    f.text(.065,.875,title,fontsize=28,weight="bold")
    f.text(.065,.817,subtitle,fontsize=14,color=GRAY)
    f.add_artist(plt.Line2D([.065,.935],[.102,.102],transform=f.transFigure,color=GRID,lw=1))
    f.text(.065,.064,caption,fontsize=11,color=GRAY)
    return f


def axes(f,rect):
    return f.add_axes(rect)


def canvas(f,rect=(.065,.13,.87,.66)):
    ax=axes(f,rect)
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis("off")
    return ax


def box(ax,x,y,w,h,text,*,color=GRAY,fill="#F8FAFC",size=13):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.008,rounding_size=.014",
                                linewidth=1.4,edgecolor=color,facecolor=fill))
    ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=size,linespacing=1.45)


def arrow(ax,a,b,color=GRAY,bidirectional=False):
    ax.annotate("",xy=b,xytext=a,arrowprops={"arrowstyle":"<->" if bidirectional else "-|>",
                "color":color,"lw":1.7,"mutation_scale":14,"shrinkA":2,"shrinkB":2})


def plot_grid(ax,axis="both"):
    ax.grid(which="major",axis=axis,color=GRID)
    ax.set_axisbelow(True)


def mask_plot(ax,mask,*,labels=True,highlight=None):
    n,m=mask.shape
    ax.imshow(mask,cmap=ListedColormap([GRID,ALLOW]),vmin=0,vmax=1,interpolation="nearest",aspect="equal")
    ax.set_xticks(np.arange(-.5,m,1),minor=True)
    ax.set_yticks(np.arange(-.5,n,1),minor=True)
    ax.grid(which="minor",color="white",lw=.65)
    ax.tick_params(which="both",length=0,labelsize=9)
    ax.set_xticks(range(m) if labels else [],labels=list(range(m)) if labels else [])
    ax.set_yticks(range(n) if labels else [],labels=list(range(n)) if labels else [])
    if highlight is not None:
        ax.add_patch(Rectangle((-.5,highlight-.5),m,1,fill=False,edgecolor=Q,lw=2,clip_on=False))


def dense_memory(data):
    f=page(1,"The Memory Cost of a Dense Attention Matrix",
           "B = 1   ·   32 query heads   ·   2 bytes per element",
           "Theoretical storage of one explicitly stored matrix. Logarithmic axes in base 2.")
    ax=axes(f,[.12,.21,.77,.56])
    n=np.array(data["complexity"]["lengths"])
    y=np.array(data["complexity"]["attention_mib"])/1024
    ax.loglog(n,y,"o-",base=2,c=A,lw=2.5,markersize=8)
    ax.set(xticks=n,xticklabels=[f"{i:,}" for i in n],ylim=(1/128,128),
           yticks=y,yticklabels=[f"{i:g}" for i in y],xlabel="Sequence length n",
           ylabel="One matrix (GiB)")
    plot_grid(ax)
    for xx,yy in zip(n[3:],y[3:]):
        ax.annotate(f"{yy:g} GiB",(xx,yy),xytext=(0,10),textcoords="offset points",ha="center",color=A,weight="bold")
    return f


def quadratic(_):
    f=page(2,"Why Dense Attention Scales Quadratically",
        "Each cell is one Query–Source pair. Doubling n doubles both matrix axes.",
        "All three square grids use the same cell size. The curve counts theoretical pairs.")
    for x,n in zip((.078,.190,.35),(4,8,16)):
        width=.014*n
        ax=axes(f,[x,.28,width,width*16/9])
        mask_plot(ax,np.ones((n,n),dtype=bool),labels=False)
        ax.set_title(f"n = {n}",fontsize=13,pad=9,weight="bold")
        f.text(x+width/2,.24,f"{n*n} pairs   ·   {n*n//16}×",ha="center",fontsize=11,color=IO)
    ax=axes(f,[.665,.245,.255,.49])
    n=np.arange(1,17)
    ax.plot(n,n*n,color=A,lw=2.5,label="n²")
    ax.scatter([4,8,16],[16,64,256],color=A)
    ax.set(xlabel="Sequence length",ylabel="Query–Source pairs",xticks=[4,8,12,16],ylim=(0,280))
    plot_grid(ax)
    ax.legend(frameon=False)
    return f


def gpu(_):
    f=page(3,"GPU Memory Hierarchy and Data Movement",
        "Conceptual data paths from host memory to GPU compute.",
        "Architecture-dependent schematic. Shared memory is explicitly managed. L1/L2 are hardware caches.")
    ax=canvas(f)
    box(ax,.01,.60,.19,.14,"Host memory",color=GRAY)
    box(ax,.33,.60,.23,.14,"Device global memory\nHBM or GDDR",color=IO)
    box(ax,.67,.60,.27,.14,"GPU L2 cache",color=IO)
    arrow(ax,(.20,.67),(.33,.67),IO,True)
    ax.text(.265,.76,"Host–device\ninterconnect",ha="center",fontsize=10,color=GRAY)
    arrow(ax,(.56,.67),(.67,.67),IO,True)
    ax.add_patch(FancyBboxPatch((.25,.05),.71,.43,boxstyle="round,pad=.014",fill=False,edgecolor=GRID,lw=1.5))
    ax.text(.28,.43,"Streaming multiprocessor",weight="bold",fontsize=13)
    box(ax,.29,.23,.19,.12,"L1 cache",color=IO)
    box(ax,.52,.23,.19,.12,"Shared memory",color=IO,fill="#ECFDF5")
    box(ax,.75,.23,.18,.12,"Register file",color=K)
    box(ax,.56,.075,.23,.085,"Compute units",color=Q)
    arrow(ax,(.72,.60),(.39,.35),IO,True)
    arrow(ax,(.8,.60),(.62,.35),IO,True)
    arrow(ax,(.39,.23),(.57,.12),GRAY,True)
    arrow(ax,(.615,.23),(.65,.16),GRAY,True)
    arrow(ax,(.84,.23),(.79,.12),GRAY,True)
    return f


def roofline(_):
    f=page(4,"The Roofline Model",
        "Hypothetical peak compute = 100 TFLOP/s   ·   Memory bandwidth = 1 TB/s",
        "Theoretical upper bound on attainable performance. No measured workloads.")
    ax=axes(f,[.12,.21,.77,.55])
    intensity=np.geomspace(1,10000,400)
    ax.loglog(intensity,np.minimum(100,intensity),color=IO,lw=3)
    ax.axvline(100,color=PINK,ls="--",lw=1.5)
    ax.axhline(100,color=GRID,lw=1.5,zorder=0)
    ax.scatter([100],[100],color=PINK,zorder=3)
    ax.annotate("Crossover\n100 FLOPs/Byte",(100,100),xytext=(-16,22),textcoords="offset points",ha="right",color=PINK)
    ax.text(3,18,"Memory-bound",color=IO)
    ax.text(650,60,"Compute-bound",color=IO)
    ax.set(xlabel="Arithmetic Intensity (FLOPs/Byte)",ylabel="Attainable Performance Bound (TFLOP/s)",ylim=(.9,260))
    plot_grid(ax)
    return f


def prefill(_):
    f=page(5,"Prefill and Cached Decoding Have Different Shapes",
        "B = 1   ·   h = 2   ·   dₖ = dᵥ = 4   ·   Prompt length P = 4",
        "The panels display one head's causal connectivity. Decode projects only the new position.")
    for x,title in ((.085,"Causal prefill"),(.545,"Cached decode of one new token")):
        f.text(x,.736,title,fontsize=17,weight="bold")
    f.text(.085,.673,"Q, K, V  (1, 2, 4, 4)\nAttention  (1, 2, 4, 4)",fontsize=14,linespacing=1.5)
    f.text(.545,.657,"Q  (1, 2, 1, 4)     K, V  (1, 2, 5, 4)\nAttention  (1, 2, 1, 5)",fontsize=14,linespacing=1.5)
    p=torch.arange(4)
    m=axes(f,[.13,.24,.23,.36])
    mask_plot(m,align_mask(p,p).numpy())
    m.set(xlabel="Key position",ylabel="Query position")
    m2=axes(f,[.56,.387,.35,.15])
    mask_plot(m2,align_mask(torch.tensor([4]),torch.arange(5)).numpy())
    m2.set_yticklabels(["4"])
    m2.add_patch(Rectangle((3.5,-.5),1,1,fill=False,ec=K,lw=2))
    m2.set(xlabel="Key position",ylabel="Query")
    f.text(.565,.305,"0–3  stored K/V positions",color=IO,fontsize=12)
    f.text(.565,.263,"4     newly appended K/V",color=K,fontsize=12)
    return f


def heads(_):
    f=page(6,"From Multi-Head to Grouped-Query Attention",
        "Every panel uses eight query heads. Sharing only changes which K/V each attention head reads.",
        "KV is the source of keys and values for its assigned group. Each query head produces its own Z.")
    for i,(name,hkv) in enumerate((("MHA",8),("GQA",2),("MQA",1))):
        ax=canvas(f,(.067+.294*i,.155,.272,.61))
        ax.text(.5,.945,f"{name}   ·   {hkv} KV "+("head" if hkv==1 else "heads"),
                ha="center",fontsize=15,weight="bold")
        for x,role,color in ((.135,"KV",V),(.5,"Query",Q),(.865,"Output",A)):
            ax.text(x,.855,role,ha="center",color=color,weight="bold",fontsize=11)
        y=np.linspace(.75,.10,8)
        for j in range(8):
            box(ax,.39,y[j]-.028,.22,.056,f"Q{j}",color=Q,size=10)
            arrow(ax,(.61,y[j]),(.75,y[j]),Q)
            box(ax,.755,y[j]-.028,.22,.056,f"Z{j}",color=A,size=10)
        for kv in range(hkv):
            group=np.arange(kv*8//hkv,(kv+1)*8//hkv)
            ky=float(y[group].mean())
            box(ax,.025,ky-.028,.22,.056,f"KV{kv}",color=V,size=10)
            for j in group:
                arrow(ax,(.245,ky),(.39,y[j]),V)
    return f


def cache_memory(data):
    f=page(7,"KV Cache Storage Depends on KV Head Count",
        "Nᴸ = 32   ·   B = 1   ·   n = 4,096   ·   h_q = 32   ·   dₖ = dᵥ = 128   ·   FP16",
        "Theoretical K/V tensor storage over all layers. Bars share a linear scale. Context curves use base-2 axes.")
    ax=axes(f,[.16,.22,.36,.51])
    vals=data["complexity"]["cache_mib"]
    labels=("MHA  ·  32 KV heads","GQA  ·  8 KV heads","GQA  ·  4 KV heads","MQA  ·  1 KV head")
    ax.barh(labels,vals,color=(Q,IO,V,K),height=.58)
    ax.invert_yaxis()
    ax.set(xlabel="KV cache (MiB)",xlim=(0,2615),xticks=range(0,2305,512),title="Context length 4,096")
    plot_grid(ax,"x")
    for j,a in enumerate(vals):
        ax.text(a+32,j,f"{a:,.0f} MiB  ·  {100*a/vals[0]:g}%",va="center",fontsize=9)
    ax=axes(f,[.61,.22,.295,.51])
    contexts=data["complexity"]["context_lengths"]
    for (head,curve),color in zip(data["complexity"]["kv_curves_bytes"].items(),(Q,A,IO,V,K,PINK)):
        ax.loglog(contexts,[val/2**20 for val in curve],"o-",ms=4,lw=1.6,base=2,label=f"{head} KV",color=color)
    ax.set(xlabel="Context length",ylabel="KV cache (MiB)",title="Scaling with context",
           xticks=contexts,xticklabels=[f"{n:,}" for n in contexts])
    plot_grid(ax)
    ax.legend(frameon=False,fontsize=8,ncol=2,loc="upper left")
    return f


def dataflow(_):
    f=page(8,"Explicit Attention vs. IO-Aware Tiled Attention",
        "Conceptual dataflow for two exact dense attention implementations.",
        "Exact dense attention remains quadratic in sequence-length arithmetic. Specific kernel schedules vary.")
    ax=canvas(f)
    ax.text(.015,.93,"A  /  Explicit materialization",fontsize=16,weight="bold")
    ax.text(.015,.49,"B  /  Tiled exact attention",fontsize=16,weight="bold")
    for i,(label,c) in enumerate((("Q / K",Q),("Full scores",A),("Softmax",A),("Full weights",A),("Weights × V",V))):
        x=.01+i*.2
        box(ax,x,.65,.165,.155,label,color=c)
        if i<4:
            arrow(ax,(x+.167,.728),(x+.198,.728))
    ax.text(.33,.57,"Full matrices can incur global-memory reads and writes.",ha="center",fontsize=11,color=IO)
    box(ax,.01,.20,.18,.17,"Query block\nK/V blocks",color=Q)
    box(ax,.25,.20,.16,.17,"Local scores",color=A)
    box(ax,.47,.17,.33,.23,"Running max m  ·  normalizer λ\nRunning weighted output u",color=IO)
    box(ax,.86,.20,.12,.17,"Final u / λ",color=V)
    for a,b in ((.19,.25),(.41,.47),(.80,.86)):
        arrow(ax,(a,.285),(b,.285))
    ax.annotate("Next K/V tile",xy=(.34,.20),xytext=(.63,.08),ha="center",fontsize=11,color=IO,
                arrowprops={"arrowstyle":"-|>","color":IO,"connectionstyle":"arc3,rad=-.18"})
    return f


def softmax(data):
    f=page(9,"Online Softmax Preserves Global Normalization",
        "Logits [0, ln(2), ln(3), ln(4)]   ·   Values [1, 2, 3, 4]",
        "The running denominator and weighted numerator use the same running maximum.")
    ax=canvas(f)
    result=data["online"]
    s1,s2=result["trace"]
    for x,state,label in ((.025,s1,"After block 1"),(.395,s2,"After block 2")):
        m=int(round(np.exp(state["m"])))
        box(ax,x,.44,.23,.35,f"{label}\nm = ln({m})\nλ = {state['normalizer']:g}\nu = {state['u']:g}",color=A,size=15)
    arrow(ax,(.255,.61),(.395,.61),IO)
    ax.text(.325,.68,f"α = {s2['alpha']:g}",ha="center",color=IO,weight="bold")
    ax.text(.325,.52,"Rescale\nold state",ha="center",fontsize=11,color=GRAY)
    arrow(ax,(.625,.61),(.735,.61),IO)
    box(ax,.735,.44,.245,.35,f"Final output\n{s2['u']:g} / {s2['normalizer']:g} = {result['output']:g}",color=V,size=15)
    weights=", ".join(f"{i:g}" for i in result["weights"])
    box(ax,.16,.12,.68,.15,f"Full Softmax  [{weights}]  ×  [1, 2, 3, 4]  →  {result['output']:g}",color=GRAY)
    return f


def sparse(data):
    f=page(11,"Different Attention Connectivity Patterns",
        "Synthetic patterns for n = 12. Rows are Query positions, columns are Source positions.",
        "Green cells allow a Query–Source pair. Gray cells block it. Original educational patterns.")
    definitions=("All j","j ≤ i","0 ≤ i−j < 3","j ≤ i and (i−j) mod 3 = 0",
                 "j ≤ i, same block of 4","Local + causal sources {0, 4, 8}")
    for i,((name,rec),definition) in enumerate(zip(data["sparse"].items(),definitions)):
        col,row=i%3,i//3
        x=.095+.294*col
        y=.490-.330*row
        ax=axes(f,[x,y,.205,.221])
        mask_plot(ax,np.asarray(rec["connectivity"]))
        ax.set_title(f"{name.title()}  ·  {rec['legal_pairs_per_head']} pairs",pad=9,weight="bold",fontsize=12)
        f.text(x+.1025,y-.043,definition,ha="center",fontsize=10,color=GRAY)
    return f


def sliding(_):
    f=page(12,"Causal Sliding Window Attention",
        "n = 8   ·   w = 3   ·   Allow source j when 0 ≤ i − j < 3.",
        "Multiple layers can extend theoretical reachability. Learned information retention is a separate empirical question.")
    p=torch.arange(8)
    mask=align_mask(p,p,3)
    ax=axes(f,[.10,.235,.33,.52])
    mask_plot(ax,mask.numpy(),highlight=5)
    ax.set(xlabel="Source position j",ylabel="Query position i")
    ax.set_title(f"{int(mask.sum())} allowed pairs",weight="bold",fontsize=13,pad=10)
    ax=canvas(f,(.49,.19,.44,.56))
    allowed=mask[5].nonzero().flatten().tolist()
    ax.text(.02,.93,"Query position 5",fontsize=16,weight="bold")
    ax.text(.02,.82,"Visible sources  "+", ".join(map(str,allowed)),fontsize=13,color=IO)
    for j in range(8):
        box(ax,.02+j*.119,.61,.103,.12,str(j),color=Q if j==5 else IO if j in allowed else GRAY,
            fill=ALLOW if j in allowed else "#F8FAFC")
    ax.text(.02,.49,"The window includes the current position.",fontsize=12)
    ax.text(.02,.34,"Maximum backward span within one sequence",fontsize=13,weight="bold")
    for i,l in enumerate((1,2,3)):
        ax.text(.02,.24-.095*i,f"L = {l}",fontsize=11,color=GRAY)
        span=1+l*(3-1)
        ax.add_patch(Rectangle((.17,.228-.095*i),span*.080,.042,facecolor=IO))
        ax.text(.18+span*.080,.223-.095*i,f"{span} positions",fontsize=10)
    return f


def linear(data):
    f=page(13,"Reordering Kernel-Based Attention",
        "The same kernel-based definition admits two different computation orders.",
        "Equivalence applies to the matched feature kernel and denominator policy. Exponential Softmax uses a different kernel.")
    ax=canvas(f)
    ax.text(.02,.91,"A  /  Explicit kernel",fontsize=16,weight="bold")
    ax.text(.53,.91,"B  /  Factorized computation",fontsize=16,weight="bold")
    ax.text(.02,.80,"Φ_Q, Φ_K  (n, r)     V  (n, dᵥ)",fontsize=12,color=GRAY)
    ax.text(.53,.80,"Φ_Q, Φ_K  (n, r)     V  (n, dᵥ)",fontsize=12,color=GRAY)
    box(ax,.02,.57,.43,.14,"K = Φ_Q Φ_Kᵀ   (n, n)",color=A,size=14)
    box(ax,.53,.57,.45,.14,"T = Φ_Kᵀ V   (r, dᵥ)      c = Σᵢ Φ_K[i]   (r,)",color=IO,size=13)
    arrow(ax,(.235,.57),(.235,.49))
    arrow(ax,(.755,.57),(.755,.49))
    box(ax,.02,.35,.43,.14,"K V ÷ row sums of K",color=V,size=14)
    box(ax,.53,.35,.45,.14,"Φ_Q T ÷ (Φ_Q c), row-wise",color=V,size=14)
    lin=data["canonical_linear"]
    T=[int(t[0]) for t in lin["T"]]
    c=[int(t) for t in lin["c"]]
    box(ax,.055,.07,.89,.17,
        f"φ(q) = [1, 2]    Φ_K = [[1, 0], [1, 1]]    V = [[2], [4]]\nT = [[{T[0]}], [{T[1]}]]    c = {c}    Z = {lin['Z'][0][0]:g}",color=GRAY,size=12)
    return f


FIGURES={
    "ch15-01-dense-attention-memory-scaling.png":dense_memory,
    "ch15-02-quadratic-sequence-length-scaling.png":quadratic,
    "ch15-03-gpu-memory-hierarchy.png":gpu,
    "ch15-04-roofline-model.png":roofline,
    "ch15-05-prefill-vs-decode-tensor-layout.png":prefill,
    "ch15-06-mha-mqa-gqa-comparison.png":heads,
    "ch15-07-kv-cache-memory-comparison.png":cache_memory,
    "ch15-08-standard-vs-flashattention-dataflow.png":dataflow,
    "ch15-09-online-softmax-numerical-walkthrough.png":softmax,
    "ch15-11-sparse-attention-connectivity-patterns.png":sparse,
    "ch15-12-sliding-window-attention.png":sliding,
    "ch15-13-linear-attention-computation-order.png":linear,
}


def generate(output):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    data=verify_examples()
    for name,draw in FIGURES.items():
        f=draw(data)
        f.savefig(output/name,dpi=300,facecolor="white")
        plt.close(f)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default="assets/figures/ch15")
    args=parser.parse_args()
    generate(args.output)


if __name__=="__main__":
    main()

