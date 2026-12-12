# Anatomy of Self-Attention

## Chapter 15 — Computational Complexity and Modern Attention

## Lab 09 — Attention Efficiency Benchmark

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/178XvVp98ML8zKmpyivumMVeO4TFg0mY5)

[View Source on GitHub](https://github.com/ZIRUL-0902/anatomy-of-self-attention-ch15/blob/main/notebooks/lab09-attention-efficiency-benchmark.ipynb)

用可執行的數值實驗銜接 Chapter 07 的 scaled dot-product attention 與 Chapter 11–14 的因果遮罩、Transformer Block 和實作驗證。章節對應保留 15.1–15.15，依序涵蓋 Time Complexity、Space Complexity、Quadratic Scaling、FLOPs / Latency / Throughput、GPU Memory Hierarchy、Training / Prefill / Decode、KV Cache、MQA、GQA、FlashAttention、Sparse、Sliding Window、Linear Attention、Benchmarking Methodology 與 Accuracy / Memory / Speed Trade-offs。

## Learning Objectives

- 由 Tensor Shape 計算配對數、主要 matmul FLOPs、參數量和理論 tensor bytes。
- 比對數學定義相同的實作，追蹤遮罩、流式正規化、頭分組和快取的作用。
- 用實測方法解讀 latency、throughput、CPU RSS、CUDA allocator 指標和誤差。

## Repository Structure

| 路徑 | 內容 |
|---|---|
| `notebooks/` | 獨立 Notebook，附九個實驗和三個 Explorer |
| `src/` | Attention 實作、複雜度公式、callback 和量測工具 |
| `scripts/` | 數值驗證、benchmark、Notebook 組裝及兩組製圖入口 |
| `configs/` | CPU 完整與 quick 配置、獨立的 CUDA 設定 |
| `tests/` | 十個 unittest 模組 |
| `assets/figures/` | Chapter 15 正式圖與 Lab 09 實測圖 |
| `results/` | 環境、逐列結果、原始樣本、數值證據及選用平台狀態 |
| `reports/`、`integration/` | 驗證報告、實測報告、Obsidian 入口和圖表索引 |

## Installation

在專案根目錄執行。套件版本範圍涵蓋實測 PyTorch 2.15.0、NumPy 2.5.5、Matplotlib 3.11.2 及 ipywidgets 8.1.9。CUDA 裝置需使用適合當地環境的 PyTorch build。

```bash
python -m pip install -r requirements.txt
```

## Device Compatibility

CPU 可完整執行。Apple M5 Pro，macOS 27.2.1 arm64，本機使用 1 個 PyTorch CPU thread。CUDA runtime 在此機不可用，MPS 與實際 Colab 執行狀態為 NOT TESTED。無外部資料集、模型權重或自訂 CUDA 編譯需求。

## Quick Start

```bash
python -m scripts.verify_ch15_numerical_examples
python -m scripts.run_attention_benchmark --quick --no-rss --output results/quick
```

[Lab 09 Notebook](notebooks/lab09-attention-efficiency-benchmark.ipynb) 預設 QUICK_DEMO。CPU quick 長度為 32、64、128、256。CLI 用另外的輸出目錄保留完整 CPU 結果。

## Mathematical Verification

使用 float64、固定 seed 42 與 Chapter 07 的原始 $X$ 和 QKV projection。$Q,K,V$ 依 batch、head、position、feature 排列，矩陣橫列為 Query，直欄為 Source。True 表示允許配對。數值證據記錄每個對照的 max / mean absolute error、relative L2、雙方輸出 norm 與判定公差。

## CPU Benchmark

```bash
python -m scripts.run_attention_benchmark --config configs/benchmark-cpu.json
```

以 `perf_counter_ns` 計時，輸出換算 ms。每樣本執行一次。暖機 10 次，量測 30 次。參數、相同遮罩的準備、正確性檢查、backend profiler 與序列化均在計時區段外。記錄 trial 次序、median、IQR、P95 等統計。

## Optional CUDA Benchmark

```bash
python -m scripts.run_attention_benchmark --config configs/benchmark-cuda.json --output results/cuda
python -m scripts.run_attention_benchmark --config configs/benchmark-cuda.json --timing cuda_event --output results/cuda-event
```

CUDA wall-clock 在 operation 前後同步，Event 在指定 device 的 current stream 記錄。兩者邊界不同。FP32、FP16 與裝置支援的 BF16 先做記憶體 preflight，使用 2 GiB 與當下可用記憶體 50% 的較小值。實測組合在 CUDA 目錄保留不支援、未測或失敗原因。

## Benchmark Configurations

| 模式 | B / Query Heads | $d_k,d_v$ | 長度 | 暖機 / 記錄 |
|---|---:|---:|---|---:|
| CPU full FP32 | 1 / 8 | 64,64 | 128, 256, 512, 1024, 2048 | 10 / 30 |
| CPU quick FP32 | 1 / 4 | 32,32 | 32, 64, 128, 256 | 3 / 10 |
| CUDA optional | 1 / 8 | 64,64 | 128, 256, 512, 1024, 2048, 4096 | 10 / 30 |

所有實測設為 dropout 0。完整累積解碼組使用 prompt 128、後續 32 次 forward。Dtype、安全容量與模型維度可查看 JSON 設定。

## Numerical Error Methodology

FP64 等價性使用 `atol=rtol=1e-12`，提供八位小數的 $A$ 使用 `atol=1e-8, rtol=0`。CPU FP32 benchmark 使用 `atol=rtol=3e-5`，容許不同 kernel 的累加次序。選用 CUDA 低精度判定門檻載於 source 與每行結果，待對應硬體驗證。Relative L2 用雙精度計算 $\lVert Y-Z\rVert_2/\lVert Z\rVert_2$，零分母且非零差異時記為缺值。

## Memory Measurement Methodology

CPU 在三種 output-only 路徑各啟動隔離子程序，取 `ru_maxrss` 的生命週期峰值，包含 import 和輸入。Darwin 已是 bytes，Linux KiB 換算後入檔。CUDA 項目保存 baseline、peak allocated 與 reserved。理論單張 Attention Matrix bytes 和 logical cache bytes 從 shape 計算，保留獨立欄位。

## KV Cache Experiments

A/B 為 preprojected attention 的全 prefix 重算及已準備 cache 讀取。C/D 為 Module 重算及新 QKV、append、attention、output projection。Dynamic 每次 concatenate，preallocated 原位寫入，程序在每個樣本前重建同一有效 prefix。兩層 pre-norm Transformer 的 cache 以獨立的 full causal forward 核對。

## MHA, MQA, and GQA Experiments

八個 Query Heads 對照 8、2、1 個 KV Heads。每組用相同 compact KV 比較 grouped、explicit repeat 和官方 SDPA。Logical KV 規模按 head count 變動，matmul 內部暫存記憶體依後端而異。

## FlashAttention and SDPA Backend Comparison

記錄 Auto 和可用的官方 forced API。Active backend 只採 profiler operator evidence。FlashAttention 的 IO-aware 設計以較少全球記憶體讀寫保持 exact dense attention，本文 Python tiled reference 用來觀察 running reduction。相關來源。[FlashAttention](https://arxiv.org/abs/2205.14135) [PyTorch SDPA](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html) [sdpa_kernel](https://docs.pytorch.org/docs/2.15/generated/torch.nn.attention.sdpa_kernel.html)

## Sparse and Linear Attention

Indexed sparse 依合法索引和補齊槽位聚合，驗證同一組 connectivity。Sliding window 限制 $0\le i-j<w$，含 self。Chunked gather 的主要暫存包含 $B h_q q_{\text{chunk}} w(d_k+d_v)$ 個 K/V 元素。Linear Attention 用 $\operatorname{ELU}(x)+1$ 特徵，factorized 及 causal recurrent 僅與同 kernel 的顯式版本比對。

## Automated Tests

執行前需保留或重建已生成的 results、Notebook 和 figures。

```bash
OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
```

## Notebook Execution

```bash
python -m scripts.build_lab09_notebook --execute --evidence results/notebook-execution.json
```

組裝器將實驗用的 Python 原始碼、設定與 SHA-256 內嵌至 Notebook。nbclient 以空白工作目錄啟動新 Python 3 kernel。讀者可直接啟動產出的 ipynb，FULL_BENCHMARK 選項會依內嵌設定執行完整 CPU 配置。

## Figure Regeneration

```bash
python -m scripts.generate_ch15_figures
python -m scripts.generate_benchmark_figures
```

正式圖保留 15-1 至 15-9 與 15-11 至 15-13，全部 16:9、4,800 × 2,700 px、300 DPI。15-10 與 15-14 預留給教材 Mermaid。實測圖載入完整 CPU JSON。

## Experimental Results

[完整 CPU JSON](results/benchmark-results.json) · [CSV](results/benchmark-results.csv) · [Timing samples](results/raw-timing-samples.json) · [數值驗證](results/numerical-verification.json) · [實測報告](reports/attention-efficiency-benchmark-report.md) · [驗證報告](reports/lab09-validation-report.md)

## Obsidian Integration

使用 [Lab 09 實驗入口](integration/lab09-obsidian-integration.md) 與圖檔索引。GitHub 專案與 Colab 的 Google Drive 副本皆使用私人存取權限。

## Known Limitations

結果支援本機設定與同一比較邊界下的推論。Python 迴圈、gather layout 與 PyTorch dispatch 都會影響速度。Roofline 採假設硬體數字。合成數值測試沒有評估下游 accuracy、訓練收斂或 LLM serving throughput。Colab 相容性設計尚待實際 Colab runtime 驗證。

