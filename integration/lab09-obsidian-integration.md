## Code Lab — Lab 09: Attention Efficiency Benchmark

用同一組輸入和量測邊界比較 Attention 實作，再核對理論 FLOPs、邏輯 tensor bytes 與 CPU 的實測 latency、throughput 和程序峰值 RSS。Notebook 涵蓋九個實驗，預設執行 QUICK_DEMO。

### Learning Objectives

- 算出 dense、causal 和 sliding window 的配對數、主要 matmul FLOPs 與 KV cache 理論儲存量。
- 驗證 SDPA、online softmax、分塊運算、KV cache、head sharing、sparse 與 linear attention。
- 比對可重現的實測數字，辨認 kernel、模組、訓練與 decode 的量測邊界。

### 執行環境與驗證

- Python 3.12.16、PyTorch 2.15.0，Apple M5 Pro CPU。Notebook 在 fresh Python 3 kernel 完成九項實驗，並產生三個 widget 的預設輸出。
- 完整 CPU 測試使用 float32、單 thread、每組暖機 10 次及量測 30 次，序列長度為 128、256、512、1024、2048。報告附逐筆結果與原始樣本。
- CUDA、實際 Colab runtime 與瀏覽器 widget 互動為 NOT TESTED。這些合成實驗以數值正確性及局部效能為範圍。

### Notebook 入口

[本機 Notebook](../notebooks/lab09-attention-efficiency-benchmark.ipynb) · [驗證報告](../reports/lab09-validation-report.md) · [完整 benchmark 報告](../reports/attention-efficiency-benchmark-report.md)

GitHub 與 Colab 入口各需對應平台的存取權限。Colab 開啟的是同一份 Notebook 的 Google Drive 副本。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/178XvVp98ML8zKmpyivumMVeO4TFg0mY5)

[View Source on GitHub](https://github.com/ZIRUL-0902/anatomy-of-self-attention-ch15/blob/main/notebooks/lab09-attention-efficiency-benchmark.ipynb)

### Chapter 15 圖片位置

對照 `assets/figures/ch15/`。圖說下列為本次圖檔的建議文字，合併時沿用 vault 中已確認的 caption。Figure 15-10（online tiled attention flow）與 Figure 15-14（causal linear state update）保留為原 Mermaid 位置。

#### 15.2.3

![[ch15-01-dense-attention-memory-scaling.png]]

*Figure 15-1. 單張密集注意力矩陣的理論儲存量隨序列長度平方成長。*

#### 15.3.1

![[ch15-02-quadratic-sequence-length-scaling.png]]

*Figure 15-2. 序列長度加倍時，密集的 Query–Source 配對數增加為四倍。*

#### 15.5.2

![[ch15-03-gpu-memory-hierarchy.png]]

*Figure 15-3. GPU 記憶體階層示意，分別標示硬體快取與可由程式管理的 shared memory。*

#### 15.5.5

![[ch15-04-roofline-model.png]]

*Figure 15-4. 假設硬體的 Roofline 效能上界與運算強度交界。*

#### 15.6.6

![[ch15-05-prefill-vs-decode-tensor-layout.png]]

*Figure 15-5. 以四個 prompt positions 與一個新增位置比較 prefill 和 cached decode 的張量布局。*

#### 15.9.1

![[ch15-06-mha-mqa-gqa-comparison.png]]

*Figure 15-6. 八個 Query Heads 採用 MHA、GQA 和 MQA 時的 KV 分組。*

#### 15.9.7

![[ch15-07-kv-cache-memory-comparison.png]]

*Figure 15-7. 固定 Query Head Count 時，理論 KV cache bytes 與 KV Head Count 和 context length 成正比。*

#### 15.10.2

![[ch15-08-standard-vs-flashattention-dataflow.png]]

*Figure 15-8. 顯式完整張量與 IO-aware tiled attention 的概念資料流。*

#### 15.10.6

![[ch15-09-online-softmax-numerical-walkthrough.png]]

*Figure 15-9. Online Softmax 在最大值更新時同步調整分母與加權和。*

#### 15.11.3

![[ch15-11-sparse-attention-connectivity-patterns.png]]

*Figure 15-11. 六種合成 Attention Connectivity、配對數與遮罩定義。*

#### 15.12.1

![[ch15-12-sliding-window-attention.png]]

*Figure 15-12. 因果視窗包含目前位置，多層 attention 可擴大理論可達範圍。*

#### 15.13.3

![[ch15-13-linear-attention-computation-order.png]]

*Figure 15-13. 同一特徵核函數的顯式計算與乘法重排。*

### Lab 09 實測圖

對照 `assets/figures/lab09/`。實測來源為完整 CPU 設定，理論儲存另列於記憶體圖右側。

![[benchmark-latency-scaling.png]]

*各序列長度的 kernel 中位 latency 與四分位範圍。*

![[benchmark-memory-scaling.png]]

*隔離子程序峰值 RSS 與單張理論 Attention Matrix 的比較視圖。*

![[benchmark-numerical-error.png]]

*各方法對應到同定義參考的最大絕對誤差。*

![[benchmark-kv-cache-decode.png]]

*Attention-only 與 Module-level 兩種邊界內的最後位置輸出量測。*

![[benchmark-throughput-comparison.png]]

*單次 kernel 中位時間換算的 Query Positions/s。*

