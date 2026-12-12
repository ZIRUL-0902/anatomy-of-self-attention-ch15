# Attention Efficiency Benchmark Report

## Research Questions

在固定 device、dtype、shape 和相同輸出需求下，量測顯式 dense、官方 SDPA、教學 tiled、KV cache 和匹配的稀疏／線性實作。探討配對數、理論記憶體量和 CPU 實測能支持哪些結論。

## Methods

每組固定 seed 42，輸入準備和數值檢查在計時外。暖機後，以固定 seed 洗牌每組候選順序。一次 operation 記錄一個 CPU wall-time sample。報告中數字適度捨入，完整 timing、IQR、P95 和每輪順序可核對紀錄。[逐列 JSON](../results/benchmark-results.json) [CSV](../results/benchmark-results.csv) [Raw timing](../results/raw-timing-samples.json)

## Hardware and Software

Apple M5 Pro · macOS-27.2.1-arm64-arm-64bit · 18 個邏輯 CPU · 24 GiB 主記憶體。Python 3.12.16，PyTorch 2.15.0，NumPy 2.5.5，Matplotlib 3.11.2，ipywidgets 8.1.9，nbformat 5.11.1，nbclient 0.11.0，ipykernel 7.4.0。

## Measurement Boundaries

| 邊界 | 包含的運算 |
|---|---|
| Output-only kernel | 已備妥 Q/K/V 至 Z |
| Training forward | Attention forward、scalar loss 建圖 |
| Training forward + backward | Forward、相同 scalar loss、Q/K/V gradients |
| Decode A | 預投影 Q/K/V 完整 prefix causal scores，取最後位置 |
| Decode B | 單 Query 讀取含最新 K/V 的快取 |
| Decode C | 完整 prefix 的 QKV、causal attention、output projection，取最後位置 |
| Decode D | 新位置的 QKV、append、讀取和 output projection |
| Cache append | 準備相同 cache contents 後，單次 append，再以 view 回傳 K |
| Cumulative decode | Prompt setup 在計時外。依序執行後續 32 次 forward 並收集輸出 |

Dropout 0。Training 使用相同的 mean(Z²)、每輪新圖、autograd.grad，optimizer 不在邊界內。動態 cache 及預配置 cache 在所有 timed trials 用同一 prefix、容量及新位置重建狀態。

## Experimental Configurations

CPU full $B=1,h_q=8,d_k=d_v=64,D=512$，float32，序列長 128、256、512、1,024、2,048，單 thread。Warm-up 10 次，measured 30 次。Tiled 要求採 128×128，首個長度實際選 128×64，避免完整 scores 一次物化。Win=128，generic indexed sparse 使用 win=3。完整 C/D 累積組的 prompt 為 128，後續 forward 為 32。總計 173 PASS、15 UNSUPPORTED，5,190 筆時間樣本。

## Numerical Correctness

82 組理論與 FP64 reference 通過。Benchmark 相等功能的對照逐列紀錄 reference、公差、max/mean absolute error、relative L2 和雙方 norm。核心 kernel 的 FP64 reference 使用原候選的已量化輸入，cache 和 training 比較沿用同 dtype 模組或梯度的定義。最大 FP32 絕對差 1.15e-06。稀疏與線性比較使用各自匹配的 connectivity 或 kernel。[數值驗證](../results/numerical-verification.json)

## Latency Results

單位 ms，顯示 median [P25, P75]。

| n | Explicit | SDPA Auto | Educational tiled |
|---:|---:|---:|---:|
| 128 | 0.166 [0.165, 0.166] | 0.166 [0.165, 0.166] | 0.322 [0.318, 0.329] |
| 256 | 0.588 [0.584, 0.594] | 0.491 [0.490, 0.493] | 0.981 [0.973, 0.987] |
| 512 | 2.406 [2.386, 2.433] | 1.945 [1.924, 1.956] | 3.847 [3.832, 3.861] |
| 1,024 | 9.731 [9.654, 9.804] | 6.865 [6.800, 6.925] | 15.245 [15.214, 15.273] |
| 2,048 | 38.592 [38.500, 38.687] | 27.769 [27.678, 27.861] | 60.859 [60.779, 61.165] |

訓練於 $n=2048$ 的結果如下。

| 階段 | Explicit | SDPA Auto |
|---|---:|---:|
| Forward | 39.703 | 24.956 |
| Forward + Backward | 70.706 | 83.161 |

## Throughput Results

$n=2048$ 的 Explicit、SDPA Auto、Tiled 分別為 53,069 positions/s、73,752 positions/s、33,652 positions/s。工作單位為 batch 內 Query positions / median seconds。單位置 decode 及 cumulative 解碼各有獨立的最後位置輸出工作單位。

## Memory Results

| n | Explicit peak RSS (MiB) | SDPA Auto peak RSS (MiB) | Tiled peak RSS (MiB) | 單張理論矩陣 (MiB) |
|---:|---:|---:|---:|---:|
| 128 | 200.0 | 198.1 | 202.0 | 0.5 |
| 256 | 206.4 | 199.2 | 203.1 | 2 |
| 512 | 226.4 | 201.3 | 206.9 | 8 |
| 1,024 | 302.1 | 206.0 | 211.0 | 32 |
| 2,048 | 599.3 | 213.7 | 222.0 | 128 |

每個 CPU 指標來自對應的獨立 process，包含 import、輸入、執行和 allocator 在程序生命週期中的最高 RSS。單張理論矩陣與 RSS 範圍不同。CUDA allocator 的 allocated / reserved 均留空。

## KV Cache Results

Prefix 2,048，append 後 key length 2,049。所有 latency 為中位 ms。

| 比較邊界 | Full prefix | Dynamic | Preallocated |
|---|---:|---:|---:|
| attention-only | 80.148 | 0.141 | 0.131 |
| module-level | 85.250 | 0.550 | 0.214 |

邏輯 K/V 共 8.004 MiB。Dynamic append 的中位時間 0.270 ms，preallocated 0.0078 ms。讀取路徑與模組級路徑回答不同的問題。累積測試的 32 次 forward 共 24.891 ms、2.306 ms、1.983 ms，結果包括完整 prefix 重算及兩種 cached 路徑。此處計數的 32 是 prompt 以後真正執行的 forward 次數。

## Head-Sharing Results

$n=2048,h_q=8$。每列使用同一 compact K/V、不同求值方式。

| $h_{kv}$ | Compact KV (MiB) | Repeated KV (MiB) | Compact (ms) | Repeat (ms) | Official Auto (ms) |
|---:|---:|---:|---:|---:|---:|
| 8 | 8 | 8 | 38.816 | 38.987 | 27.948 |
| 2 | 2 | 8 | 41.074 | 39.012 | 27.755 |
| 1 | 1 | 8 | 38.721 | 38.949 | 27.724 |

各實作的 measured allocator peaks 在本次 CPU head-sharing suite 未採樣，對應欄位為 null。展開 K/V 欄位描述顯式 repeat，matmul 或官方 backend 的暫存另由 allocator 決定。

## SDPA Backend Results

Auto 及 forced FLASH_ATTENTION 都觀察到 `aten::_scaled_dot_product_flash_attention_for_cpu`，forced MATH 行觀察 `aten::_scaled_dot_product_attention_math`。Forced EFFICIENT_ATTENTION、CUDNN_ATTENTION、OVERRIDEABLE 在五個長度均回報 UNSUPPORTED。CUDA availability 檢查產生 270 條 NOT TESTED 狀態。[CUDA 狀態](../results/cuda/benchmark-results.json)

## Sparse Attention Results

在 $n=2048$ 比較同一 width=3 的 local causal connectivity，dense mask 中位 80.243 ms，indexed 6.107 ms。n=12 測試另交叉驗證六種 pattern 的每個 cell。Indexed gather 補齊槽位會占用暫存，validation JSON 有記錄。

## Sliding Window Results

在 $n=2048,w=128$，dense window mask 中位 81.562 ms，window-limited gather 中位 78.154 ms。合法位置條件為 $0\le i-j<128$。Gather 的暫存包含 K/V feature，資料布局、執行緒與記憶體行為均能影響比較。

## Linear Attention Results

$n=2048$ 的匹配 reference 中位時間如下。各組只比較相同 ELU+1 feature kernel。

| 模式 | Explicit kernel (ms) | 重排或 recurrence (ms) |
|---|---:|---:|
| Noncausal | 12.152 | 2.751 |
| Causal | 15.936 | 35.450 |

## Theoretical vs. Observed Scaling

由 128 至 2,048，單頭配對增加 256 倍。顯式 kernel 的 CPU 中位延遲增加約 233 倍。理論配對數精確描述問題規模。小尺寸的固定 dispatch、cache 層級與處理器利用率會影響得出的時間比例。一張矩陣在 $n=2048$ 的理論值 128 MiB，完整程序峰值另見表。

## Accuracy, Memory, and Speed Trade-offs

同定義實作的數值誤差與速度可一起讀取。Python tiled 的逐片 reduction 在本機 RSS 較小，CPU 時間較長。KV sharing 使邏輯 KV bytes 隨 head count 改變，實際 latency 取決於 backend。Sparse window 或 feature kernel 改變可用連接或相似度，需另做任務品質評估。

## Threats to Validity

單機單執行緒 CPU、FP32 與合成張量。Profiler 識別來自執行過的 operator。CPU RSS 是程序生命週期高水位，主機負載與 allocator 可能影響數字。每組 30 次實測可提供本次分布；硬體延遲尾端、GPU、能源、資料集及真實 LLM serving 表現仍待對應實驗。

## Reproducibility Instructions

```bash
python -m scripts.verify_ch15_numerical_examples
python -m scripts.run_attention_benchmark --config configs/benchmark-cpu.json
python -m scripts.run_attention_benchmark --config configs/benchmark-cuda.json --output results/cuda
python -m scripts.generate_benchmark_figures
OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
```

## Conclusion

確認五個 CPU 長度的輸出精度，保留被拒絕的 backend 和完整 timing samples。對同輸出邊界，結果可追溯到配置、耗時分布、記憶體方法及 reference。選用 CUDA 路徑明確保留未測狀態。

