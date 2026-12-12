# Lab 09 Validation Report

## 1. Task Summary

完成 Chapter 15 — Computational Complexity and Modern Attention 的 Lab 09。交付九個實驗、三個 Explorer、兩套 benchmark 配置、十二張正式圖及五張 CPU 實測圖。使用合成 tensor 與同定義 reference。臺北時間 2026-12-13 驗證。

## 2. Execution Environment

Apple M5 Pro · macOS-27.2.1-arm64-arm-64bit · 18 個邏輯 CPU · 24 GiB 主記憶體。Python 3.12.16，PyTorch 2.15.0，NumPy 2.5.5，Matplotlib 3.11.2，ipywidgets 8.1.9，nbformat 5.11.1，nbclient 0.11.0，ipykernel 7.4.0。

CPU 使用單 thread。本機 CUDA runtime 不可用，偵測到 MPS。實驗在 CPU 執行。[環境 JSON](../results/environment.json)

## 3. Deliverables

| 內容 | 路徑 | 狀態 |
|---|---|---|
| 建置與入口 | [README](../README.md) · [requirements](../requirements.txt) | PASS |
| 設定 | [CPU](../configs/benchmark-cpu.json) · [CUDA](../configs/benchmark-cuda.json) | PASS |
| Notebook | [Lab 09](../notebooks/lab09-attention-efficiency-benchmark.ipynb) | PASS |
| 共用程式、腳本及測試 | [src](../src/) · [scripts](../scripts/) · [tests](../tests/) | PASS |
| 量測與圖表 | [results](../results/) · [正式圖](../assets/figures/ch15/) · [實測圖](../assets/figures/lab09/) | PASS |
| 實測報告與整合 | [Benchmark Report](attention-efficiency-benchmark-report.md) · [Integration](../integration/lab09-obsidian-integration.md) | PASS |

專案沿用每章獨立套件與 Notebook 內嵌共用程式的既有作法。課程工作目錄沒有可提交本章的 Git checkout。

## 4. Complexity Formula Verification

Dense 是 $n_qn_k$，causal 是 $n(n+1)/2$。Window 令 $w'=\min(n,w)$，配對 $nw'-w'(w'-1)/2$。索引列舉與整數公式一致。$n=1024,w=128$ 的 window 配對為 122,944，causal 為 524,800，差異皆為 0。

## 5. FLOP Count Verification

2 FLOPs/MAC。配置為 $B=1,n=D=4096,h_q=h_{kv}=32,d_k=d_v=128$。

| 矩陣乘法 | 期望 FLOPs | 實算 FLOPs | 差異 |
|---|---:|---:|---:|
| Core | 274,877,906,944 | 274,877,906,944 | 0 |
| QKV 及 Output Projection | 549,755,813,888 | 549,755,813,888 | 0 |
| 總量 | 824,633,720,832 | 824,633,720,832 | 0 |

這些數字涵蓋主矩陣乘法。Softmax、mask、scaling、反向傳播、FFN 與 optimizer 成本另計。

## 6. Memory Formula Verification

$B=1,h_q=32$、每元素 2 bytes，序列長度由 512 倍增至 32,768，單張矩陣期望與實算皆為 16、64、256、1,024、4,096、16,384、65,536 MiB。$B=2,h_q=16,n=4096$ 的 BF16 矩陣為 1 GiB。24 層 FP16 KV 練習值為 1.5 GiB（1,610,612,736 bytes）。理論估算使用整數公式。

## 7. Dense Attention Numerical Verification

以 Chapter 07 的 $X$ 與原矩陣重算 $Q,K=(1,1,3,2)$、$V=(1,1,3,3)$、$S,L,A=(1,1,3,3)$、$Z=(1,1,3,3)$。$S$ 期望與實算顯示值均為 [[.32,.04,.02],[.68,.36,.18],[1.06,.72,.36]]。八位小數版 $A$ 的最大差異 4.53e-09，門檻 $10^{-8}$。$Z$ 第二橫列為 [0.6728593711, −0.0614456021, 0.3409304423]。[完整期望與實算資料](../results/numerical-verification.json)

## 8. Official SDPA Reference Comparison

Canonical SDPA 最大絕對誤差 1.11e-16。$B=2,h=3$ 的矩形位置與 padding 比較通過。Auto 和 Forced Flash 在本機 profiler 顯示 CPU operator，Math 為 Math operator。Efficient、CuDNN 與 Overrideable 保留 UNSUPPORTED 及 runtime 訊息。

## 9. Online Softmax Verification

| 階段 | 期望 $m,\lambda,u,\alpha$ | 實算 |
|---|---|---|
| Tile 1 | $\ln 2,1.5,2.5,0$ | 0.693147, 1.5, 2.5, 0 |
| Tile 2 | $\ln 4,2.5,7.5,0.5$ | 1.38629, 2.5, 7.5, 0.5 |

最終值 3.0。驗證負 logits、大幅度 logits、重排 block、尾塊、向量 Value、空有效區塊及全遮罩列政策。

## 10. Tiled Attention Verification

$B=2,h=3,n_q=5,n_k=7,d_k=4,d_v=6$，Query Block 2、Key Block 3，觀察最大的 score tile 為 $2\times3$。矩形最大差 4.44e-16，帶 padding 的絕對位置因果最大差 4.44e-16。另測試 tile 設定超過輸入的情形及多 tile 順序。局部 mask 由 tile position IDs 生成。

## 11. KV Cache Correctness

Dynamic 和 preallocated 各比對全部九個位置的逐 prefix 重算與 full-sequence causal。通過多個新 Query、非連續 position IDs、有效長度、reset、容量溢位與原資料保留測試。兩層 pre-norm block 各自保存 K/V，最大誤差 4.44e-16。

## 12. MQA and GQA Verification

八個 Query Heads 對照 8、2、1 個 KV Heads，依 $\lfloor r/(h_q/h_{kv})\rfloor$ 映射。矩形 $B=3,n_q=5,n_k=7,d_k=4,d_v=3$ 產出 $(3,8,5,3)$，compact 與官方 GQA 對 explicit repeat 通過。典型 $D=4096$ 時 MHA、GQA、MQA 投影依序為 67,108,864、41,943,040、34,603,008 個參數。另在小型設定以真實 Tensor 的 numel 核對。理論 KV cache 曲線涵蓋六種 KV head count 和五個 context length。

## 13. Sparse Attention Verification

$n=12$ 時 dense、causal、local causal、strided causal、causal block-sparse、local-plus-global 配對依序為 144、78、33、30、30、48。獨立 predicate 全元素驗證通過。Indexed 記錄合法配對、補齊槽位與實際計算槽位。

## 14. Sliding Window Verification

$n=8,w=3$ 得 21 個合法配對，完整因果為 36。Query 5 讀取位置 3、4、5。$w=1$ 在有效位置還原 Value，$w\ge n$ 還原因果 connectivity。矩形、左側 padding 及 future-token invariance 通過。

## 15. Linear Attention Verification

期望與實算皆為 $T=[[6],[4]]$、$c=[2,1]$、$Z=[[3.5]]$。ELU+1 factorized 和 causal recurrent 對各自顯式 reference 最大差為 3.33e-16、4.44e-16。比較使用相同 epsilon $10^{-12}$。

## 16. Benchmark Methodology

每樣本一個 operation，暖機後固定 seed shuffle 同組順序。CPU 使用 wall time，CUDA 路徑支援同步 wall clock、Event。正確性檢查、準備、profiler 與存檔均在時間區段外。訓練每次建新 graph，用 $\mathrm{mean}(Z^2)$，forward-plus-backward 以 autograd.grad 取 Q/K/V gradients。

## 17. CPU Benchmark Execution

$B=1,h_q=8,d_k=d_v=64,D=512$，float32、seed 42、dropout 0、長度 128–2048、window 128、暖機 10 次與正式量測 30 次。173 組通過、15 組不支援，收錄 5,190 筆樣本。[JSON](../results/benchmark-results.json) [CSV](../results/benchmark-results.csv) [Raw samples](../results/raw-timing-samples.json)

## 18. CUDA Benchmark Execution

CUDA NOT TESTED。可用性檢查記錄 270 條 NOT TESTED，理由為 CUDA runtime unavailable。有 GPU 時採 2 GiB 與可用容量 50% 較小者做 preflight。Unit test 驗證同步、Event 與 unavailable / preflight 分支。[CUDA 記錄](../results/cuda/benchmark-results.json)

## 19. Memory Measurement Validation

三條 output-only 路徑、五個長度以隔離程序取 ru_maxrss。Darwin 為 bytes，Linux KiB 轉換為 bytes。$n=2048$ 的 Explicit、SDPA Auto、Tiled 分別是 599.3 MiB、213.7 MiB、222.0 MiB。同規格單張理論矩陣為 128 MiB。CUDA allocated 與 reserved 在本機均待測。

## 20. Numerical Error Analysis

共 82 項數值比較。JSON 每項含 expected、actual、雙方 norm、最大與平均絕對誤差、relative L2、公差及狀態。八位小數 fixture 以外的 FP64 最大差 7.77e-16。FP32 實測最大差 1.15e-06。核心 benchmark 先將候選輸入精確轉成 FP64 算 reference，保留輸入量化。訓練與 cache 使用相同 dtype 的 reference，逐列標示。FP32 的 atol=rtol=3e-5 容許不同的 reduction 次序。CUDA 低精度門檻待實機驗證。

## 21. Automated Test Results

```bash
OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
```

40 通過，0 失敗，0 錯誤，0 跳過，耗時 0.357 秒。測試涵蓋公式、數值、錯誤政策、cache reset、CUDA API 模擬、raw timing traceability、Notebook SHA-256 與圖檔。

## 22. Notebook Execution

```bash
python -m scripts.build_lab09_notebook --execute --evidence results/notebook-execution.json
```

nbformat 驗證通過，nbclient 在空白目錄與新 Python 3 kernel 執行 15 個 code cells，約 2.82 秒。無未處理例外或 Python warnings。stderr 有 profiler USDT trace，kernel 啟動曾輸出本機 TCP transport 訊息。保存三個 widget MIME views。[執行記錄](../results/notebook-execution.json)

## 23. Interactive Experiment Validation

Callback 與 kernel 端預設輸出 PASS。涵蓋 head divisors、dtype bytes、向量 Value、tile 順序及查無資料時的 NOT TESTED。瀏覽器實際操作為 NOT TESTED。Explorer 直接從本次記錄篩選。

## 24. Scientific Visualization Validation

17 張圖均為 4,800 × 2,700 px、16:9、300 DPI。核對 PNG header、資料來源與縮圖版面。

| 圖檔 | 資料來源 | 視覺檢查 |
|---|---|---|
| [ch15-01-dense-attention-memory-scaling.png](../assets/figures/ch15/ch15-01-dense-attention-memory-scaling.png) | 理論單張矩陣 bytes | PASS |
| [ch15-02-quadratic-sequence-length-scaling.png](../assets/figures/ch15/ch15-02-quadratic-sequence-length-scaling.png) | n² 配對數 | PASS |
| [ch15-03-gpu-memory-hierarchy.png](../assets/figures/ch15/ch15-03-gpu-memory-hierarchy.png) | CUDA Programming Guide 的概念關係 | PASS |
| [ch15-04-roofline-model.png](../assets/figures/ch15/ch15-04-roofline-model.png) | 假設硬體的 min(peak, bandwidth × intensity) | PASS |
| [ch15-05-prefill-vs-decode-tensor-layout.png](../assets/figures/ch15/ch15-05-prefill-vs-decode-tensor-layout.png) | position-aware causal mask 與 shape | PASS |
| [ch15-06-mha-mqa-gqa-comparison.png](../assets/figures/ch15/ch15-06-mha-mqa-gqa-comparison.png) | 八個 Q heads 的整數分組映射 | PASS |
| [ch15-07-kv-cache-memory-comparison.png](../assets/figures/ch15/ch15-07-kv-cache-memory-comparison.png) | KV cache 公式、六條 context 曲線 | PASS |
| [ch15-08-standard-vs-flashattention-dataflow.png](../assets/figures/ch15/ch15-08-standard-vs-flashattention-dataflow.png) | Explicit / tiled dataflow | PASS |
| [ch15-09-online-softmax-numerical-walkthrough.png](../assets/figures/ch15/ch15-09-online-softmax-numerical-walkthrough.png) | 實際 Online Softmax trace | PASS |
| [ch15-11-sparse-attention-connectivity-patterns.png](../assets/figures/ch15/ch15-11-sparse-attention-connectivity-patterns.png) | 六種 Boolean 矩陣與實際配對 | PASS |
| [ch15-12-sliding-window-attention.png](../assets/figures/ch15/ch15-12-sliding-window-attention.png) | 滑動視窗布林 mask 與 reachability | PASS |
| [ch15-13-linear-attention-computation-order.png](../assets/figures/ch15/ch15-13-linear-attention-computation-order.png) | 同特徵 reference 與 canonical T、c、Z | PASS |
| [benchmark-kv-cache-decode.png](../assets/figures/lab09/benchmark-kv-cache-decode.png) | 完整 CPU benchmark JSON | PASS |
| [benchmark-latency-scaling.png](../assets/figures/lab09/benchmark-latency-scaling.png) | 完整 CPU benchmark JSON | PASS |
| [benchmark-memory-scaling.png](../assets/figures/lab09/benchmark-memory-scaling.png) | 完整 CPU benchmark JSON | PASS |
| [benchmark-numerical-error.png](../assets/figures/lab09/benchmark-numerical-error.png) | 完整 CPU benchmark JSON | PASS |
| [benchmark-throughput-comparison.png](../assets/figures/lab09/benchmark-throughput-comparison.png) | 完整 CPU benchmark JSON | PASS |

## 25. Cross-Chapter Consistency

依可用本機資料核對 Chapter 03 的矩陣維度、Chapter 06 的 scaling / softmax、Chapter 07 的 canonical $A$、Chapter 10 的 layout、Chapter 11 的 True=allow 與 absolute positions、Chapter 12 的 pre-LN residual block、Chapter 13–14 的共用實作與數值驗證。用 Chapter 13 fixture 重新計算 QKV，與本章最大差為 0.0。

Chapter 15 Master Task 用於核對公式、計數、編號及檔名。Chapter 15 原正文與 Mermaid 未取得，原 Figure 15-10、15-14 語法與渲染均為 NOT TESTED。保留 15.1–15.15、圖序及 Lab 09。可查閱 Notebook 中的論文與版本相依 API 來源。

## 26. Known Limitations

- CPU 實測代表特定機器、threads、dtype 和軟體版本。不同後端、資料布局和 allocator 可能改變結果。
- Python tiling、indexed gather 與 recurrence 為教學實作。CUDA kernels、低精度、MPS 與完整模型 serving 未實機驗證。
- 使用合成資料，未測任務 accuracy、模型品質或訓練收斂。
- Google Colab runtime 與 browser widget 操作為 NOT TESTED。

## 27. Obsidian Integration

[Lab 09 入口](../integration/lab09-obsidian-integration.md) 附正式圖、實測圖和位置。上傳至私人 GitHub 儲存庫，另提供私人 Google Drive 的 Colab 副本。Drive 回讀的 SHA-256 與交付 Notebook 相同。教材圖說依 vault 已確認版本。

## 28. Final Acceptance Status

| 項目 | 狀態 | 證據 |
|---|---|---|
| 理論公式與 FP64 實作 | PASS | 82 個數值比較 |
| 完整 CPU 量測 | PASS | 173 組通過，5,190 筆原始樣本 |
| Forced Efficient、CuDNN、Overrideable | UNSUPPORTED | 15 組被本機 runtime 拒絕 |
| Notebook、測試與圖 | PASS | 15 個 code cells、40 個測試、17 張 PNG |
| 跨章來源檔案 | PARTIAL PASS | 可用教材已核對，缺少 Chapter 15 原文與 Mermaid |
| CUDA、MPS、Colab、瀏覽器互動 | NOT TESTED | 執行證據取自本地 CPU |

