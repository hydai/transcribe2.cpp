# macOS 效能分析與實驗紀錄

基準版本為 `d759862`，ggml 為 `4b326040`。以 Apple Silicon 上的 Metal 為主，保留 CPU 與其他後端的相容性。原有的 [M5 Max 測試](feasibility-and-design.md#43-效能apple-m5-max986-s-音訊) 只提供背景資料。每項修改都要與同一台機器、相同設定下的前一版比較。

第一輪保留 CTC 分數篩選、Accelerate vDSP 實數 FFT 和 Metal decoder KV 對齊。以 Nano Q8_0 轉錄 98.58 秒英文音訊，純轉錄的配對耗時降幅中位數為 9.48%，加上字詞時間戳時為 30.46%。見[逐項測量](#metal-完整轉錄)和[每對原始數據](macos-benchmark.csv)。

[第二輪](#第二輪實驗)以第一輪的最終版本為基準。同一段英文音訊的純轉錄，先加入 mel 與 encoder 並行，配對節省 7.32%，接著重用單 token 計算圖，再節省 3.69%。兩項都各自跑了獨立比較。

## 初始實作與待驗證的假設

以下是從程式及 Nano 參考輸出推算的工作量，不能直接換算成加速比例。

| 適用情境 | 現況 | 可獨立比較的改動 |
| --- | --- | --- |
| Greedy decoder | `t2_decode` 每步重建圖、重設 scheduler 並同步。KV 寫入位移和 view 長度隨步數改變 | 分開 prefill 和單 token 圖。以位置 tensor 寫入 KV，遮蔽未使用的列，再按有效 batch 和 KV 長度重用已分配的圖。scheduler reset 後不可重用失效的 tensor |
| Metal decoder attention | head dimension 128，文字上限 512、音訊約 438 frames。ggml 對短 KV 使用 baseline，向量路徑每 32 列一組，未對齊時另外派送補齊工作 | 先對齊 KV 容量和 view 並加 mask，再獨立測試短 KV 專用的 reduction。更動 workgroup 數時也要檢查 reduction 的索引與 SIMD 寬度 |
| Greedy 選詞 | 每步每個 slot 複製 16,384 個 float 到 CPU，再取第一個最大值 | 比較 GPU argmax 與 CPU 選詞。既有 Metal argmax 在平手時可能選不同 index，需保留第一個最大值。beam 和 dump 仍需完整分數 |
| 字詞時間戳與串流 | CTC 頭輸出每格 14,965 個 float，CPU 計算完整 log-softmax。98.6 秒樣本共 1,233 格，約 70.4 MiB 分數 | Viterbi 每條路徑每格取一個分數，理論上可省略共同正規化項。驗證浮點平手與跨段對齊。另可保留 hidden states，等文字確定後只投影目標類別和 blank |
| Encoder subsampling | 兩個 depthwise convolution 保留 channel-contiguous 排列，permute 回來後仍呼叫 `ggml_cont` | 用 `ggml_is_contiguous` 檢查後略過冗餘複製，保留非連續排列的處理 |
| Encoder block | FFN 約占 35 秒片段主要矩陣乘加的七成。卷積每層做 transpose、copy、pad、SSM conv、bias 和 SiLU | 評估 bias + SwiGLU、residual + scale、Q/K norm + RoPE 融合。用 9×1 depthwise 或專用 Metal kernel 比較卷積的中間讀寫 |
| 2B encoder | 這版 Metal flash attention 支援 Nano 的 head dimension 96，未支援 160 | 先量測一般 attention 路徑占比，再評估 160 專用 kernel |
| 長音訊 | 多段 decoder 已批次化，但每段 mel 與 encoder 依序執行，已結束的中間 slot 仍佔 batch | 用雙緩衝區預先計算下一段 mel，維持單一 GPU scheduler。另測 encoder batching 和 slot 壓縮，保留遮罩、回呼和輸出順序 |
| 特徵抽取 | 自製 double FFT、每次建立 worker 和 plan，dither 依樣本數設種子 | 測試 Accelerate vDSP 批次實數 FFT、重用暫存空間與 plan、向量化正規化。確認 DC、Nyquist、FFT 比例和 PyTorch 相容 dither |
| 音訊輸入 | 先將整個檔案讀入試解 WAV，其他格式再用 ffmpeg。WAV 以純迴圈重取樣 | 先檢查檔頭，另測 vDSP 的 48 kHz 到 16 kHz 整數抽取及原生音訊解碼。保留任意取樣率路徑 |
| 冷啟動 | Metal shared buffer 仍經 staging buffer 複製權重 | 測試 GGUF mmap 和 ggml 的 buffer_from_host_ptr。連同第一輪推論及記憶體一起量，注意對齊、檔案長度和生命週期 |
| 即時辨識 | 每次更新重算緩衝區。雙向 encoder、整段正規化和長度相關 dither 限制增量快取。麥克風回呼持鎖追加 vector | 先降低每輪計算，再評估獨立低延遲模式的視窗、增量特徵、CTC 與 boundary 切換及 SPSC ring buffer。比較實際確認延遲、WER 和漏字 |
| 替代後端 | Metal 和 CPU 路徑已可用 | 如測量顯示 encoder 仍受限，再評估 Core ML / ANE 的端到端成本、模型格式和精度 |

98.6 秒英文參考音訊的三段有效 mel 長度為 3480、3010、3368。依 Nano 參考 token 推算，三段各需 101、75、93 步，同步解碼共 101 步。假設沿用這組 token、4 層 decoder、預設 Metal 向量 attention，self KV 長度 6 到 106 中有 98 次未對齊，cross KV 長度 435 則有 101 次。合計推算 796 次補齊和 808 次 reduction 派送。若按 32 列分組，含 prefill 約有 6 種圖形。這些數字尚未經 Metal trace 驗證。

## 如何判斷是否保留

- 每次只改一個變因，保留前版 Release 執行檔。用相同的模型、音訊、語言、batch、執行緒與時間戳設定交錯跑 A/B。報告重複次數、中位數和變動範圍，分開記錄各次改動與累積差異。
- `transcribe2-bench` 只計暖機後的 `t2_full`。另行量測冷啟動、輸入處理與串流。串流 `--fast` 的確認延遲不含運算時間。
- 檢查完整文字、分段、字詞時間戳與強制對齊。對照前版和官方樣本，記下既有差異。必要時用 `T2_DUMP_DIR` 和 `scripts/compare.py` 比較中間張量。
- 改善無法重現、只靠推算、或輸出退步時，不把實驗留在預設路徑。保留失敗實驗的結果供後續參考。

## 重現方式

本次用 Apple M5 Max、128 GB、macOS 26.7.3、Apple Clang 21、CMake Release、Metal、Accelerate 和 Apple BLAS。Nano 權重先用專案工具轉成 f16，再量化為 Q8_0。模型 SHA-256 為 `1bb1f9ca927aff51425e34250b88af9334287c8454c453eeb2d8e4a0bbe8b6bb`。

98.58 秒測試檔由官方兩段英文樣本組成，每段後保留 0.3 秒靜音，包含最後一段。以下程式產生的檔案與本次測試檔逐位元相同，SHA-256 為 `695889b456d542f78de292d03d0edca500900b431a832fbff75fa6945c1332d0`。

```sh
mkdir -p tmp/long
python3 - <<'PY'
from pathlib import Path
import wave

audio = Path("models/cohere-transcribe-2.0-nano/tests/audio")
a = "en_us-1852__row_000300.wav"
b = "en_us-1671__row_000110.wav"
with wave.open("tmp/long/en_long.wav", "wb") as out:
    out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
    for name in [a, b, a, b, a]:
        with wave.open(str(audio / name), "rb") as src:
            out.writeframes(src.readframes(src.getnframes()) + bytes(4800 * 2))
PY
```

每次修改前先複製靜態連結的執行檔，修改後用相同 CMake 設定重建。先把兩個路徑都指向原版跑 A/A，檢查系統負載。加入 `-wt` 量詞級時間戳，移除它量純轉錄。

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DGGML_METAL=ON -DGGML_ACCELERATE=ON -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=Apple -DGGML_CCACHE=OFF
cmake --build build
cp build/bin/transcribe2-bench tmp/before
# 在這裡套用單一變更
cmake --build build && ctest --test-dir build --output-on-failure
python3 scripts/compare-bench.py --pairs 6 --backend MTL0 tmp/before build/bin/transcribe2-bench -- \
    -m models/nano-q8_0.gguf -f tmp/long/en_long.wav -l en -t 6 -b 8 -n 3 -wt
```

每組都分別啟動 A、B，每個程序先暖機一次，再計算 3 次 `t2_full` 的平均毫秒。交替使用 AB 和 BA 順序。分別列出 A、B 的中位數，節省時間取每對 `100 × (1 − B/A)` 的中位數，因此未必等於兩欄中位數的比值。階段統計是每次完整轉錄的耗時，不同階段可以重疊。

## 實驗紀錄

首次 A/A 開啟時間戳時，原版從 270.7 ms 到 2881.1 ms 不等。同時有其他 GPU benchmark 和編譯工作。該輪及緊接的純轉錄 A/A 整組排除，未挑選其中較快的樣本。

### Metal 完整轉錄

所有列都使用 `MTL0`。表內範圍是每對節省時間的最小值到最大值。負值表示改版較慢。測試分不同時段執行，只比較同一列的 A 與 B。各項百分比不能直接相加。[逐對數據](macos-benchmark.csv)中 `base`、`ctc`、`vdsp`、`kv` 依序代表原版、第一項、前兩項與三項全開，`excluded-` 開頭的是上述受干擾的兩輪。

| A → B | 字詞時間戳 | A 中位 ms | B 中位 ms | 配對節省時間 | 範圍 | B 較快 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 原版 → 原版，重測 A/A | 開 | 289.80 | 287.35 | 0.84% | −5.94% ～ 4.21% | 4/6 |
| 原版 → CTC | 開 | 269.80 | 213.75 | 20.18% | 15.88% ～ 24.70% | 8/8 |
| CTC → CTC + vDSP | 關 | 209.25 | 205.30 | 1.42% | −0.92% ～ 6.19% | 8/10 |
| 原版 → CTC + vDSP | 開 | 270.25 | 209.60 | 21.88% | 20.51% ～ 24.98% | 8/8 |
| CTC + vDSP → 再加 Metal KV 對齊 | 關 | 191.00 | 175.90 | 7.54% | 5.60% ～ 9.39% | 10/10 |
| 原版 → 三項全開 | 關 | 192.60 | 174.35 | 9.48% | 8.71% ～ 10.06% | 8/8 |
| 原版 → 三項全開 | 開 | 267.35 | 186.85 | 30.46% | 26.17% ～ 31.77% | 8/8 |
| 原版 → 三項全開，10.02 秒短音訊 | 開 | 54.60 | 44.00 | 19.41% | 19.04% ～ 20.00% | 8/8 |

最後一列改用官方 `tests/audio/en_us-1671__row_000110.wav` 和 `-n 6`。其餘各列都使用上述 98.58 秒音訊和 `-n 3`。本輪未測 2B、冷啟動、麥克風即時延遲或其他機型。

### 1. CTC 對齊

原本每格對所有 14,965 類做 log-softmax。Viterbi 的每條候選路徑每格都取一個分數，減去相同常數不影響實數運算下的排名。現在只取目標文字用到的類別和 blank，再逐格減去這些類別的最大值。單段辨識和跨段強制對齊共用這條路徑。GPU 仍會產生並回傳完整 CTC logits。這項改動也適用 CPU，關閉字詞時間戳的普通轉錄不經過這段程式。

在 98.58 秒完整轉錄裡，`align` 階段中位耗時從 53.16 ms 降到 1.13 ms。另用第一段 34.8 秒的 float32 參考 logits 和原始文字直接呼叫 `t2_align_chunk`，每個程序暖機一次再跑 20 次。6 對中位數從 22.03 ms 降到 0.174 ms，62 個字詞的起訖時間相同。這次單段測試仍有其他工作負載，完整轉錄另行重測。浮點累加的捨入順序改變，分數極接近時仍可能改變最佳路徑。

### 2. Accelerate vDSP 實數 FFT

Apple 平台開啟 `GGML_ACCELERATE` 且找到 Accelerate 時，使用每個 worker 自有的 double 精度 vDSP FFT。實數正向轉換的結果乘 0.5，分開處理 DC 和 Nyquist。其餘平台、停用 Accelerate 或無法建立計畫時沿用原實作。dither 和正規化維持原本的計算方式。

完整轉錄裡的 `mel` 中位數從 19.81 ms 降到 17.23 ms。另以相同 PCM、模型濾波器和視窗連續處理三段，每個程序暖機一次再跑 15 次。穩定後 A/A 的配對中位差為 1.00%，A/B 中位數從 20.03 ms 降到 17.50 ms，配對節省 13.29%（11.55% ～ 16.65%，8/8）。三段共 1,261,824 個 float32 特徵逐位元相同。這個改善可以在特徵抽取重現，對完整轉錄的影響較小，單次測量容易受系統負載干擾。

### 3. Metal decoder KV 對齊

只在 Metal 使用 decoder flash attention 時，將 self 和 cross attention 的 KV 儲存空間與讀取長度向上對齊到 32 列。以負無限大遮蔽補齊位置，保留原本的因果遮罩、各段有效長度和模型上限。這讓 ggml 的向量 attention 可以略過未對齊 KV 的補齊工作。沒有做 Metal trace，實際省下的派送次數仍未確認。

在 98.58 秒純轉錄的單項比較中，`decode` 階段中位數從 93.50 ms 降到 78.37 ms，`encode` 從 76.85 ms 到 76.83 ms。Nano 的音訊快取由 438 列增為 448 列，文字快取原本就是 512 列。batch 8 時額外的 K/V 資料量為 10 列 × 1024 個元素 × 2 bytes × K/V 兩份 × 4 層 × 8 個 slot，合計 1.25 MiB，未計算配置器和遮罩的開銷。

### 輸出與回歸測試

- 三個改版都各自與原版逐位元比對 132 份 CLI JSON，包含完整文字、分段、字詞及時間戳，三次均為 132/132 相同。
- 官方 14 種語言各兩段音訊，分別測 verbatim、clean，搭配 boundary 和 CTC 兩種時間戳，共 112 份。對照官方 float32 文字，verbatim 27/28、clean 28/28。原版和改版都在 `cmn_hans_cn-1759__row_000709.wav` 的 verbatim 有差異。對文字完全一致的樣本，允許起訖各差 20 ms，boundary 符合 1831/1843 詞，CTC 符合 1791/1843 詞。
- 其餘 20 份涵蓋英文、混合語言和 14 語言長音訊的三種時間戳設定，以及 beam 4、停用 flash attention、CPU、batch 1、關閉 dither 和三份文字的兩種強制對齊。這些測試檢查改版前後的一致性。
- 新單元測試涵蓋 DC、Nyquist、FFT 比例、CTC 重複標籤、分割時間格和跨段對齊。原版函式庫、最終 Release 和另一份停用 Metal、Accelerate、BLAS 的 Release 均通過。

## 第二輪實驗

本輪從合併後的 `887d838` 開始。模型、音訊、執行檔的 SHA-256 均與第一輪末版相同。比較時使用本輪重新量測的基準。各階段的絕對耗時會隨系統負載變化。要判斷累積效果，請直接看「基準 → 兩項全開」，兩個單項數字不能相加。

[原始數據](macos-benchmark.csv)沿用第一輪的 `kv` 作為基準。`overlap` 是 `bce46e4`，`reuse` 是在該版上加入計算圖重用的 `e17e93f`。重現時在各版用相同的 Release 設定建置，將各自的 `transcribe2-bench` 複製出來，再照前面的指令交錯測量。每列的 `runs` 是每個程序暖機後轉錄的次數，對應 `-n`。

- 98.58 秒長音訊最初使用 `-n 3`，複驗時增加到 `-n 5`。為減少其他 GPU 工作在測量途中啟動的機會，`r2-quick-` 組縮為 `-n 2`，仍保留 8 對 AB/BA。最後用 `-n 3` 重測含時間戳的長音訊和 A/A。
- 10.02 秒短音訊用 `-n 6`，`r2-quick-graph-short` 用 `-n 3`。25.68 秒的對照使用官方 `tests/audio/en_us-1852__row_000300.wav` 和 `-b 1 -n 3`，其餘皆為 `-b 8`。

同機有其他 GPU 工作間歇執行。前兩輪原版自比的配對中位差達 −34.01% 和 −18.10%。因此整理第二輪結果時，對每組 A/B 套用相同的波動檢查。若任一版本組內最慢值超過最快值的 1.25 倍，整組標為 `excluded-r2-` 並保留原始時間，包含看起來更快的組別。這是看到初期干擾後選取的篩選條件。負載穩定後重跑 6 對 A/A，中位差為 0.03%，範圍為 −0.74% ～ 0.45%。

### 逐項與累積結果

A 與 B 的中位數、配對節省時間及「B 較快」採用通過波動檢查的完整輪次。最後兩欄包含同一情境的全部配對，不同 `-n` 的每一對都等權計算，方便檢查排除干擾是否改變結論。

| 比較 | 秒數 | 字詞時間戳 | A 中位 ms | B 中位 ms | 配對節省時間 | B 較快 | 含干擾的配對節省時間 | 含干擾的 B 較快 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 基準自比 | 98.58 | 關 | 176.20 | 176.50 | 0.03% | 3/6 | −1.09% | 6/18 |
| 基準自比 | 98.58 | 開 | 217.55 | 217.55 | −0.44% | 3/6 | −0.44% | 3/6 |
| 增加 mel 並行 | 98.58 | 關 | 175.20 | 161.20 | 7.32% | 8/8 | 7.15% | 25/26 |
| 增加 mel 並行 | 98.58 | 開 | 186.25 | 175.05 | 5.96% | 8/8 | 5.99% | 19/24 |
| 增加 mel 並行 | 25.68 | 關 | 72.55 | 72.50 | 0.07% | 3/6 | 0.07% | 3/6 |
| 增加 mel 並行 | 10.02 | 開 | 44.35 | 44.20 | 0.23% | 3/6 | 0.23% | 3/6 |
| 再加計算圖重用 | 98.58 | 關 | 167.15 | 160.80 | 3.69% | 8/8 | 3.02% | 14/16 |
| 再加計算圖重用 | 98.58 | 開 | 210.85 | 200.45 | 5.60% | 8/8 | 3.99% | 19/24 |
| 再加計算圖重用 | 10.02 | 開 | 44.05 | 42.00 | 4.67% | 7/8 | 4.67% | 20/24 |
| 基準 → 兩項全開 | 98.58 | 關 | 203.80 | 185.30 | 7.79% | 8/8 | 8.39% | 20/24 |
| 基準 → 兩項全開 | 98.58 | 開 | — | — | — | — | 7.59% | 42/48 |
| 基準 → 兩項全開 | 10.02 | 開 | 45.65 | 43.95 | 5.85% | 8/8 | 5.85% | 8/8 |

本輪共 30 組、230 對測量，其中 19 組、150 對未通過波動檢查。純轉錄的累積比較有一組 8 對通過，配對節省時間從 4.32% 到 17.63%。短音訊開啟時間戳的累積比較也有 8 對通過，範圍為 3.06% 到 18.74%。各組是在不同時段交錯測量，同一張表中各列的 A 耗時可能不同。

98.58 秒開啟時間戳的累積比較以破折號標記。6 組共 48 對有 42 對較快，全部納入的配對中位降幅為 7.59%，但沒有任何一組完整通過波動檢查。即使在 8 對都較快的 `excluded-r2-final-wt` 中，B 的範圍仍為 168.0 ～ 212.6 ms，最慢值為最快值的 1.27 倍。這個情境的穩定改善幅度仍須在 GPU 空閒時確認。

### 重疊計算 mel 與執行 encoder

`bce46e4` 在 Metal 提交 encoder 計算後、等待輸出前，於呼叫執行緒計算同一批次下一段的 mel。此時 ggml 已將當段特徵複製到輸入 tensor，因此可以重用原緩衝區。沒有第二個 GPU scheduler。讀取輸出前仍會同步。

單段音訊、強制對齊、其他後端以及需要保留原始特徵的 `T2_DUMP_DIR` 模式都維持依序執行。若某段過短而跳過 encoder，下一段會自行準備特徵。時間統計中的 `encode` 包含等待期間的 CPU 工作，不能和 `mel` 相加推算總耗時。

在 98.58 秒英文音訊的純轉錄複驗中，mel 本身約 18 ms，encoder 約 77 ms。配對耗時降幅中位數為 7.32%。另以兩段不需分段的官方音訊做對照。10.02 秒開啟字詞時間戳的差異為 0.23%，25.68 秒關閉時間戳並設 `-b 1` 的差異為 0.07%，均在 A/A 波動範圍內。

### 重用 greedy decoder 的單 token 計算圖

`e17e93f` 使用 RoPE 的位置輸入和 `ggml_set_rows` 更新 KV 快取。每輪 greedy 解碼只保留一張單 token 圖，有效序列數或對齊後的 KV 長度改變時重建。每 32 列的最後一步仍提供全零遮罩，使該步能沿用同一張圖。離開解碼迴圈就釋放圖的 context。Prefill、beam search、CPU 和停用 flash attention 的路徑仍逐步建圖。

第一組 98.58 秒純轉錄的 `decode` 階段從 80.48 ms 降到 73.83 ms。比較完整轉錄時仍包含同一版的 mel 與 encoder 處理。

### 正確性驗證

- `overlap` 和 `reuse` 各與 `kv` 比對第一輪的 132 份 JSON，兩版各 132/132 逐位元一致。涵蓋一般轉錄、兩種字詞時間戳、多段、CPU、beam search 及強制對齊。
- `tests/test-metal.cpp` 以同一模型比對依序準備特徵且每步建圖的參考路徑，以及重疊準備特徵且重用圖的版本。兩輪之間清空 KV。三段輸入的 mel 長度不同，批次由 3 縮到 2 再縮到 1，跨越 KV 第 32 與 64 列。逐步檢查所有 logits，容許誤差為 `1e-5 × (1 + abs(reference))`。
- Nano Q8_0 的 Metal 測試和單元測試均通過。另行關閉 Metal、Accelerate 與 BLAS 的 Release 建置通過單元測試。測試使用檔案輸入，未測量麥克風確認延遲。

```sh
cmake -S . -B build -DT2_TEST_MODEL="$PWD/models/nano-q8_0.gguf"
cmake --build build
ctest --test-dir build --output-on-failure
```

未指定模型時只會建置一般單元測試。Metal flash attention 無法使用時，`metal-inference` 會顯示為跳過。
