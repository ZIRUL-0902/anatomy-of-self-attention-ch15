"""Build and optionally execute the standalone Lab 09 notebook."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time
import warnings
import nbformat as nbf
from nbclient import NotebookClient

NAME="lab09-attention-efficiency-benchmark.ipynb"
REFERENCES=[
"Vaswani et al. (2017). Multi-Head Attention 與 scaled dot-product 定義。[Attention Is All You Need](https://arxiv.org/abs/1706.03762)",
"Shazeer (2019). 解碼時共享 K/V，降低儲存與讀取需求。[Fast Transformer Decoding](https://arxiv.org/abs/1911.02150)",
"Ainslie et al. (2023). GQA 介於 MHA 與 MQA，論文評估模型品質與解碼表現。[GQA](https://aclanthology.org/2023.emnlp-main.298/)",
"Dao et al. (2022). IO-aware tiling 減少 HBM 傳輸並計算 exact dense attention。[FlashAttention](https://arxiv.org/abs/2205.14135)",
"Child et al. (2019). 以稀疏連接降低特定 attention 結構的計算量。[Sparse Transformers](https://arxiv.org/abs/1904.10509)",
"Beltagy et al. (2020). Longformer 結合局部與任務用途的全域連接。[Longformer](https://arxiv.org/abs/2004.05150)",
"Katharopoulos et al. (2020). 以正值特徵與結合律建立遞迴狀態。[Transformers are RNNs](https://proceedings.mlr.press/v119/katharopoulos20a.html)",
"Williams, Waterman, & Patterson (2009). 以運算強度建模硬體效能上界。[Roofline](https://doi.org/10.1145/1498765.1498785)",
"官方 API。[PyTorch SDPA](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html) [PyTorch sdpa_kernel](https://docs.pytorch.org/docs/2.15/generated/torch.nn.attention.sdpa_kernel.html) [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/) [CUDA Best Practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)",
]


def build():
    cells=[]
    def md(text):
        cells.append(nbf.v4.new_markdown_cell(text.strip()))
    def code(text,**meta):
        cells.append(nbf.v4.new_code_cell(text.strip(),metadata=meta))
    md(r"""
# Lab 09 — Attention Efficiency Benchmark

Anatomy of Self-Attention · Chapter 15 — Computational Complexity and Modern Attention

## Learning Objectives

- 由 Tensor Shape 推導 Attention Core、Projection 和 KV Cache 的理論成本。
- 用同定義參考驗證 SDPA、分塊聚合、KV Cache、共享頭、稀疏配置和核函數重排。
- 核對 latency、throughput、memory 與 error 的裝置、後端及量測邊界。

## Prerequisites

Chapter 07 的矩陣例、Chapter 10 的 head layout、Chapter 11 的位置與遮罩，以及 Chapter 12–14 的 Transformer Block 和驗證方法。

## Mathematical Background

$Q\in\mathbb R^{B\times h_q\times n_q\times d_k}$，$K\in\mathbb R^{B\times h_{kv}\times n_k\times d_k}$，$V\in\mathbb R^{B\times h_{kv}\times n_k\times d_v}$。Head sharing 讓每個 KV Head 對應 $h_q/h_{kv}$ 個 Query Heads。

$$S=QK^\top,\quad L=S/\sqrt{d_k},\quad A=\operatorname{softmax}_{\mathrm{source}}(L),\quad Z=AV.$$

Boolean mask 的 True 表示允許。Query 和 Source 軸分別是橫列和直欄。Position IDs 從 0 開始。數值驗證使用 float64，CPU benchmark 採 float32。

## Environment and Device Detection

Notebook 在暫存目錄解開內嵌的同步 Python 模組。可在 CPU 執行，不需資料集或模型權重。預設 QUICK_DEMO。若要跑五種完整 CPU 尺寸，將 execution mode 設成 FULL_BENCHMARK。CUDA 量測使用獨立設定檔與 CLI。
""")
    paths=sorted(Path("src").glob("*.py"))+[Path(p) for p in (
        "scripts/verify_ch15_numerical_examples.py","scripts/run_attention_benchmark.py","configs/benchmark-cpu.json")]
    sources={str(p):p.read_text(encoding="utf-8") for p in paths}
    parts=["SOURCES = {"]
    for name,source in sources.items():
        parts.append(f"    {name!r}: (")
        parts.extend(f"        {line!r}" for line in source.splitlines(keepends=True))
        parts.append("    ),")
    parts.append("}")
    code("\n".join(parts),tags=["embedded-source"],jupyter={"source_hidden":True})
    code("""
import json, math, sys, tempfile
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
import ipywidgets as widgets
from IPython.display import display, clear_output

workspace = tempfile.TemporaryDirectory(prefix="lab09-")
src_root = Path(workspace.name)
for relative, source in SOURCES.items():
    target = src_root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8")
sys.path.insert(0, str(src_root))

from src.benchmarking import environment
from src.complexity import *
from src.dense_attention import align_mask, canonical_qkv, dense_attention, official_sdpa
from src.explorers import benchmark_selection, complexity_options, online_explorer
from src.grouped_query_attention import grouped_query_attention
from src.kv_cache import KVCache
from src.linear_attention import linear_attention
from src.sliding_window_attention import sliding_window_attention
from src.sparse_attention import PATTERNS, connectivity, indexed_sparse_attention, legal_sources
from src.tiled_attention import tiled_attention
from scripts.run_attention_benchmark import run_benchmarks
from scripts.verify_ch15_numerical_examples import verify_examples

QUICK_DEMO = "QUICK_DEMO"
FULL_BENCHMARK = "FULL_BENCHMARK"
EXECUTION_MODE = QUICK_DEMO
torch.set_num_threads(1)
print(json.dumps(environment(), indent=2))
""")
    md(r"""
## Experiment 01 — Complexity Calculator

以 2 FLOPs/MAC 計量兩個 attention matmul。方形 dense attention 有 $n^2$ 個配對，因果配對數為 $n(n+1)/2$。令 $w'=\min(w,n)$，包含目前位置的 window 有 $nw'-w'(w'-1)/2$ 個配對。

$$F_{\mathrm{core}}=2Bh_qn_qn_k(d_k+d_v),\qquad
F_{\mathrm{proj}}=2BnD(h_q+h_{kv})(d_k+d_v).$$

先驗算模型寬度 4,096 的情況。觀察 $n$ 加倍後，一張矩陣的理論儲存量 $Bh_qn_qn_kb_{\mathrm{elem}}$ 如何改變。此估算的範圍是一張張量。
""")
    code("""
verified = verify_examples()
assert all(r["status"] == "PASS" for r in verified["checks"].values())
print(f"{len(verified['checks'])} checks")
display(verified["complexity"])
""")
    md(r"""
## Experiment 02 — Dense Attention Scaling

重建 Chapter 07 的 $Q,K\in\mathbb R^{1\times1\times3\times2}$ 與 $V\in\mathbb R^{1\times1\times3\times3}$。依序執行 QK 乘法、$1/\sqrt{d_k}$ scaling、沿 source 的 softmax 與 $AV$。觀察 $A$ 的橫列和及輸出 shape。Experiment 09 使用固定 thread 的 CPU 實測來對照 $n^2$ 配對曲線，小尺寸仍受固定 dispatch 開銷影響。
""")
    code("""
q, k, v = canonical_qkv()
explicit = dense_attention(q, k, v, details=True)
for name, array in explicit.items():
    print(name, tuple(array.shape), "\\n", array[0,0])
torch.testing.assert_close(explicit["A"].sum(-1), torch.ones_like(explicit["A"][...,0]))
assert explicit["Z"].shape == (1,1,3,3)
fig, ax = plt.subplots(figsize=(5,3))
im = ax.imshow(explicit["A"][0,0], vmin=0, vmax=1, cmap="Purples")
ax.set(xlabel="Source position", ylabel="Query position", title="Canonical Attention")
fig.colorbar(im, ax=ax)
plt.show()
""")
    md("""
## Experiment 03 — SDPA Backend Comparison

固定 Q/K/V、零 dropout、遮罩與 output-only 條件。先驗證官方 Auto 與顯式 attention。Experiment 09 會列出 forced backend 的成功、拒絕或 profiler events。名稱含 flash 的 CPU operator 仍屬於 CPU 實作。
""")
    code("""
official = official_sdpa(q,k,v)
torch.testing.assert_close(official,explicit["Z"],atol=1e-12,rtol=1e-12)
print(verified["checks"]["SDPA canonical"])
""")
    md(r"""
## Experiment 04 — Online Softmax and Tiling

每個 Query 保存 running max $m$、normalizer $\lambda$ 和 weighted sum $u$。新 tile 改變 $m$ 時，把舊 $\lambda,u$ 乘上 $\exp(m_\mathrm{old}-m_\mathrm{new})$ 再加入 tile 貢獻，最後以 $u/\lambda$ 正規化。全遮罩橫列可選 strict error 或 zero 政策。此 Python 實作走訪所有密集配對並保持 exact dense attention 的算式。
""")
    code("""
default_online = online_explorer(np.log([1,2,3,4]), [[1],[2],[3],[4]], 2, "forward")
display(default_online)
assert abs(default_online["output"][0]-3) < 1e-12
trace = default_online["trace"]
fig, ax = plt.subplots(figsize=(5,3))
ax.plot([1,2], [x["normalizer"] for x in trace], "o-", label="Denominator")
ax.plot([1,2], [x["u"][0] for x in trace], "s-", label="Weighted sum")
ax.set(xlabel="Processed block",xticks=[1,2])
ax.legend()
plt.show()
sizes = {}
tiled = tiled_attention(q,k,v,2,2,stats=sizes)
torch.testing.assert_close(tiled,explicit["Z"],atol=1e-12,rtol=1e-12)
display(sizes, verified["checks"]["tiled position-aware causal with padding"])
""")
    md(r"""
## Experiment 05 — KV Cache

歷史 K/V 存在 $B\times h_{kv}\times n_{\mathrm{valid}}\times d_{k/v}$。最新 Query 可讀取全部有效 prefix。多個 Query 同時 append 時，依真實 position IDs 建立 $j\le i$ 的遮罩。模組級 cache 的路徑包含新位置的投影、append、attention 和輸出 projection。比較各路徑時保持相同的最後位置輸出。
""")
    code("""
p = torch.tensor([8,10,15])
target = dense_attention(q,k,v,align_mask(p,p))
for capacity in (None,3):
    cache = KVCache(1,1,2,3,dtype=q.dtype,device=q.device,capacity=capacity)
    out = []
    for i in range(3):
        cache.append(k[:,:,i:i+1],v[:,:,i:i+1],p[i:i+1])
        out.append(cache.attend(q[:,:,i:i+1],p[i:i+1]))
    torch.testing.assert_close(torch.cat(out,dim=2),target,atol=1e-12,rtol=1e-12)
    print(capacity,cache.length,torch.cat(out,dim=2))
display(verified["checks"]["two-layer per-layer caching"])
""")
    md(r"""
## Experiment 06 — MHA, MQA, and GQA

固定八個 Query Heads，將 $h_{kv}$ 設為 8、2、1。每組用相同 compact KV tensor 驗證分組重排與顯式 repeat。令 $D$ 是模型寬度。Bias-free 參數量為 $D(h_q+h_{kv})(d_k+d_v)$，$N_L$ 層的 KV bytes 為 $N_L Bn h_{kv}(d_k+d_v)b_{\mathrm{elem}}$。模型品質須依相同任務實測。
""")
    code("""
g = torch.Generator().manual_seed(42)
Q = torch.randn(3,8,5,4,generator=g,dtype=torch.float64)
for hk in [8,2,1]:
    K = torch.randn(3,hk,7,4,generator=g,dtype=Q.dtype)
    V = torch.randn(3,hk,7,3,generator=g,dtype=Q.dtype)
    z = grouped_query_attention(Q,K,V)
    ref = grouped_query_attention(Q,K,V,implementation="repeat")
    torch.testing.assert_close(z,ref,atol=1e-12,rtol=1e-12)
    print(hk,tuple(z.shape),(z-ref).abs().max().item())
display(verified["grouped"])
""")
    md(r"""
## Experiment 07 — Sparse and Sliding Window

為六種 connectivity 畫出 $12\times12$ Boolean 矩陣。Indexed sparse 從合法來源索引 gather K/V，以補齊槽位對應 chunk 的長度。Window gather 使用 $0\le i-j<w$，涵蓋 self，並可套用 padding。觀察配對數減少時，gather、padding、迴圈和記憶體區域性仍會影響實測時間。
""")
    code("""
fig, maps = plt.subplots(2,3,figsize=(10,6),layout="constrained")
latent = torch.randn(1,2,12,5,generator=g,dtype=torch.float64)
for ax,pattern in zip(maps.flat,PATTERNS):
    mask = connectivity(12,pattern)
    stats = {}
    restricted = indexed_sparse_attention(latent,latent,latent[...,:3],legal_sources(mask),stats=stats)
    torch.testing.assert_close(restricted,dense_attention(latent,latent,latent[...,:3],mask))
    assert stats["legal_pairs_per_head"] == int(mask.sum())
    ax.imshow(mask,cmap="Greens",vmin=0,vmax=1,interpolation="nearest")
    ax.set(title=f"{pattern} ({int(mask.sum())})",xlabel="Source",ylabel="Query")
plt.show()
window = sliding_window_attention(latent,latent,latent[...,:3],3)
torch.testing.assert_close(window,dense_attention(latent,latent,latent[...,:3],connectivity(12,"local causal")))
""")
    md(r"""
## Experiment 08 — Linear Attention

正值特徵 $\phi(x)=\operatorname{ELU}(x)+1$ 定義新的 kernel。顯式版構造 $\Phi_Q\Phi_K^\top$。重排版先算 $T=\Phi_K^\top V$ 與 $c=\sum_j\phi(k_j)$，輸出 $\phi(q_i)T/\max(\phi(q_i)c,\epsilon)$。因果版累加 $T_i,c_i$ 當下及歷史貢獻。兩條路徑共享同一個核函數及分母政策。
""")
    code("""
display(verified["canonical_linear"])
assert verified["canonical_linear"]["Z"] == [[3.5]]
for causal in [False,True]:
    z, T, c = linear_attention(latent,latent,latent[...,:3],causal=causal,details=True)
    ref = linear_attention(latent,latent,latent[...,:3],causal=causal,implementation="dense")
    torch.testing.assert_close(z,ref,atol=1e-12,rtol=1e-12)
    print(causal,z.shape,T.shape,c.shape,(z-ref).abs().max().item())
""")
    md("""
## Experiment 09 — Integrated Benchmark

每個 CPU 樣本用 perf_counter 量一次 operation。暖機後按照固定 seed 打亂同組方法順序。比較涵蓋 kernel、training forward / backward、KV append、decode 與 cumulative decode。Quick 尺寸為 32、64、128、256。完整模式使用 128、256、512、1024、2048。Notebook 顯示本次量測，套件的正式實測圖使用 CLI 完整 CPU 結果。Notebook 的程序 RSS 留空，CLI 可透過子程序量測它。
""")
    code("""
config = json.loads((src_root/"configs/benchmark-cpu.json").read_text())
if EXECUTION_MODE == QUICK_DEMO:
    config.update(config["quick"])
elif EXECUTION_MODE != FULL_BENCHMARK:
    raise ValueError("Use QUICK_DEMO or FULL_BENCHMARK")
config["mode"] = "quick" if EXECUTION_MODE == QUICK_DEMO else "full"
run_env, measured, timings, order = run_benchmarks(config,isolate_rss=False)
assert measured and timings and not any(x["status"] in ("FAIL","OOM") for x in measured)
active = [x for x in measured if x["status"]=="PASS"]
print(config["mode"],len(active),"PASS;",len(measured)-len(active),"other statuses")
display([{k:r[k] for k in ("implementation","requested_backend","observed_backend","status","error_message")}
         for r in measured if r["attention_type"]=="sdpa" and r["key_length"]==config["sequence_lengths"][0]])
fig, (ax, theory) = plt.subplots(1,2,figsize=(10,3.5),layout="constrained")
for family,name in [("dense","explicit"),("sdpa","Auto"),("tiled","online tiles")]:
    selected = [r for r in active if r["attention_type"]==family and r["implementation"]==name]
    if selected:
        x = [r["key_length"] for r in selected]
        ax.plot(x,[r["median_latency_ms"] for r in selected],"o-",label=name)
        ax.fill_between(x,[r["q1_latency_ms"] for r in selected],[r["q3_latency_ms"] for r in selected],alpha=.15)
ax.set(xlabel="Sequence length",ylabel="Median CPU latency (ms)",xscale="log",yscale="log")
ax.legend()
n = np.array(config["sequence_lengths"])
theory.plot(n,n**2,"o-")
theory.set(xlabel="Sequence length",ylabel="Dense pairs per head",xscale="log",yscale="log")
plt.show()
""")
    md("""
## Interactive Experiments

三個 Explorer 分別算公式、重播 online state、篩選已量測結果。滑桿放開後更新。Frontend 若缺少 widget 支援，可閱讀各節的預設輸出。
""")
    code("""
def slide(start, low, high, name):
    return widgets.IntSlider(value=start,min=low,max=high,description=name,continuous_update=False)

def dropdown(opts, name, value=None):
    args = {} if value is None else {"value":value}
    return widgets.Dropdown(options=opts, description=name, **args)

def show_controls(controls, read):
    panel = widgets.Output()
    def update(*_):
        with panel:
            clear_output(wait=True)
            display(read())
    for c in controls:
        c.observe(update,"value")
    display(widgets.VBox([*controls,panel]))
    update()

head = dropdown([1,2,4,8,16,32,64,128],"Query heads",32)
kv = dropdown(complexity_options(head.value),"KV heads",8)
def update_kv(change):
    kv.options = complexity_options(change["new"])
head.observe(update_kv,"value")
n = dropdown([128,512,1024,2048,4096,8192,16384,32768],"Sequence",4096)
b = slide(1,1,16,"Batch")
layers = slide(32,1,96,"Layers")
dim = dropdown([16,32,64,128,256],"Head width",128)
dt = dropdown(["float16","bfloat16","float32","float64"],"Dtype","float16")
w = dropdown([1,16,32,64,128,256,512,1024],"Window",128)
show_controls([n,b,layers,head,kv,dim,dt,w],
              lambda:{"Theoretical Estimates — Not Measured Performance":
              complexity_state(n.value,b.value,layers.value,head.value,kv.value,dim.value,dt.value,w.value)})
""")
    code("""
def float_slide(value,label):
    return widgets.FloatSlider(value=value,min=-12,max=12,step=.1,description=label,continuous_update=False)

logits = [float_slide(float(x),f"Logit {j}") for j,x in enumerate(np.log([1,2,3,4]))]
first = [float_slide(float(i+1),f"V[{i},0]") for i in range(4)]
vector_dim = dropdown([1,2],"Value width")
second = [float_slide(0.,f"V[{i},1]") for i in range(4)]
block = slide(2,1,4,"Block size")
direction = dropdown(["forward","reverse"],"Order")
def online_read():
    values = [[x.value,y.value] if vector_dim.value==2 else [x.value] for x,y in zip(first,second)]
    return online_explorer([x.value for x in logits],values,block.value,direction.value)
show_controls(logits + first + [vector_dim] + second + [block,direction], online_read)
""")
    code("""
def opts(key):
    return sorted({r[key] for r in measured if r.get(key) is not None})
impl = dropdown(opts("implementation"),"Method","Auto")
stage = dropdown(opts("execution_stage"),"Stage","prefill-like")
length = dropdown(opts("key_length"),"Key length",min(config["sequence_lengths"]))
device = dropdown(["cpu","cuda"],"Device","cpu")
dtype_widget = dropdown(["float32","float16","bfloat16"],"Dtype","float32")
backend = dropdown([("None",None),*[(x,x) for x in opts("requested_backend")]],"Backend","Auto")
def bench_read():
    return benchmark_selection(measured,impl.value,stage.value,length.value,device.value,dtype_widget.value,backend.value)
show_controls([impl,stage,length,device,dtype_widget,backend],bench_read)
assert benchmark_selection(measured,"Auto","prefill-like",config["sequence_lengths"][0],"cuda","float32","Auto")[0]["status"]=="NOT TESTED"
""")
    md(r"""
## Results and Interpretation

Dense 與 SDPA 在同一定義維持 $Z$。IO-aware attention 可減少某些中間張量與傳輸。縮短 window、減少 KV heads 或改 kernel 會改變連接、配置或核函數。Latency 取決於裝置、資料布局、threading 和後端。論文的品質評估使用各自的模型與任務。

## Exercises

1. $B=2,h_q=16,n=4096$ 時，一張 BF16 attention matrix 占多少 GiB？
2. 24 層、$B=2,n=8192,h_{kv}=8,d_k=d_v=128$ 的 BF16 KV cache 多大？
3. $n=1024,w=128$ 時，window 與完整因果配對分別有幾個？
4. $D=2048,h_q=16,h_{kv}=4,d_k=d_v=128$，bias-free projection 參數有多少？
5. 改變 block size 與順序，以二維 Value 檢查 online output 的兩個分量。
6. 選擇 CUDA / FP16，說明目前資料表支援的結論。
7. 對照 preprojected cache read 與 module decode 的量測邊界。

## Reference Solutions

第 6 題在 CPU Notebook 執行屬於未測。第 7 題可依輸出列出的 comparison boundary 驗證。下列程式核對前五題。
""")
    code("""
answers = [bytes_to_gib(attention_matrix_bytes(2,16,4096,4096,2)),
           bytes_to_gib(kv_cache_bytes(24,2,8192,8,128,128,2)),
           sliding_window_pair_count(1024,128),causal_pair_count(1024),
           attention_parameter_count(2048,16,4,128,128)]
assert answers == [1,1.5,122944,524800,10485760]
res = online_explorer(np.log([1,2,3,4]),[[1,4],[2,3],[3,2],[4,1]],3,"reverse")
assert np.allclose(res["output"],[3,2],atol=1e-12,rtol=0)
display(answers,res)
print(sorted({r["comparison_boundary"] for r in measured if r["attention_type"]=="decode"}))
""")
    md("""
## Limitations

CPU 量測來自目前 software build 與機器。短樣本受系統狀態與 Python 開銷影響。GPU kernels、低精度誤差與部署吞吐需在對應系統量測。Python tiled、indexed、recurrent 皆為教學參考。合成資料實驗未驗證模型準確率、訓練收斂或 LLM serving throughput。

## Lab Summary

先驗證數學定義，再沿著相同輸出與邊界比較實作。理論 FLOPs、理論 bytes、process RSS、allocator peaks 與實測時間各自有明確單位和範圍。

## References
""")
    cells[-1].source += "\n\n"+"\n".join(f"- {item}" for item in REFERENCES)
    return nbf.v4.new_notebook(cells=cells,metadata={
        "kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
        "language_info":{"name":"python"},"colab":{"name":NAME},
        "embedded_sha256":{name:hashlib.sha256(s.encode()).hexdigest() for name,s in sources.items()}})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute",action="store_true")
    p.add_argument("--output",type=Path,default=Path("notebooks")/NAME)
    p.add_argument("--evidence",type=Path)
    args=p.parse_args()
    nb=build()
    nbf.validate(nb)
    if args.execute:
        with tempfile.TemporaryDirectory(prefix="lab09-fresh-") as empty:
            started=time.perf_counter()
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                NotebookClient(nb,timeout=600,kernel_name="python3",
                               resources={"metadata":{"path":empty}}).execute()
            elapsed=time.perf_counter()-started
        nbf.validate(nb)
        stderr=[o.text for c in nb.cells for o in c.get("outputs",[]) if o.output_type=="stream" and o.name=="stderr"]
        evidence=dict(status="PASS",duration_seconds=elapsed,kernel="python3",cwd="fresh empty temporary directory",
            code_cells=sum(c.cell_type=="code" for c in nb.cells),
            executed_cells=sum(c.get("execution_count") is not None for c in nb.cells),
            warnings=[str(w.message) for w in captured],stderr_messages=stderr,
            widget_views=sum("application/vnd.jupyter.widget-view+json" in o.get("data",{})
                             for c in nb.cells for o in c.get("outputs",[])))
        if args.evidence:
            args.evidence.write_text(json.dumps(evidence,indent=2,allow_nan=False)+"\n")
        print({k:v for k,v in evidence.items() if k!="stderr_messages"})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    nbf.write(nb,args.output)


if __name__=="__main__":
    main()

