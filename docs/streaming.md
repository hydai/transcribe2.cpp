# 串流辨識：主流做法分析與 transcribe2.cpp 的設計

Cohere Transcribe 2 是**離線**模型：encoder 是雙向 attention 的 FastConformer，訓練時看得到整段音訊，
模型卡也明確寫「No native streaming」。要做即時（串流）辨識，只能像 Whisper 生態系那樣，
在離線模型外面加一層「串流策略」：不斷把最新的一段音訊重新辨識，再決定哪些字已經穩定、可以輸出。

## 1. 主流框架怎麼做

| 框架 | 模型 | 串流策略 | 優點 | 缺點 |
| --- | --- | --- | --- | --- |
| **whisper.cpp** `whisper-stream` | Whisper | (a) 固定步長滑動視窗：每 `--step`（例 500 ms）把最近 `--length`（例 5 s）音訊整段重新辨識、覆寫同一行；每 `length/step` 次換行並保留 `--keep` ms 重疊、上一行文字當 prompt。(b) VAD 模式：每 2 秒用能量 VAD（`vad_simple`：高通 + 最後 1 s 能量 vs 全段能量）判斷講完一句，才辨識最近 `--length` 音訊 | 簡單 | (a) 沒有「穩定/不穩定」區分，視窗邊界會切斷或重複字；(b) 延遲至少一整句 |
| **whisper_streaming**（UFAL，2023） | Whisper | **LocalAgreement-2**：音訊緩衝持續增長，每收到 ≥1 s 新音訊就整段重新辨識（含字詞時間戳），連續兩次假設的**最長共同前綴**才確認輸出；緩衝超過 15 s 時在已確認的句子/segment 結尾裁掉；已確認文字的最後 200 字元當 init prompt；可選 Silero VAD 做斷句（VAC） | 品質高、穩定，論文延遲約 3.3 s | 每次重算整段；需要字詞時間戳 |
| **SimulStreaming**（UFAL，2025） | Whisper | **AlignAtt**：逐 token 解碼，看 cross-attention 對齊到哪；一旦注意力落入音訊最後 `frame_threshold` 幀（「危險區」）就停，等更多音訊 | 比 whisper_streaming 快約 5 倍、延遲更低 | 需要 cross-attention 權重與調整門檻 |
| **WhisperLive**（Collabora） | faster-whisper / TensorRT | VAD 過濾；反覆辨識未確認音訊；除最後一個 segment 外其餘視為完成；同樣輸出重複 N 次就強制確認；超過 25 s 裁切 | 工程完整（WebSocket 伺服器） | 依賴 Whisper 的 segment 切分 |
| **sherpa-onnx** | 原生串流模型（Zipformer transducer、Paraformer）＋離線模型 | 原生串流模型直接逐塊解碼；離線模型則用 **Silero VAD 切句**，講話期間每 0.2 s 重新解碼目前這句給「暫定結果」，VAD 判定句尾後做最終解碼 | 簡單、延遲低 | 長句沒有中途確認；需要 VAD 模型 |
| **NeMo** | FastConformer CTC/RNNT（cache-aware）、Canary（AED） | cache-aware streaming 需要**以有限右側 context 訓練**的模型；AED 用 wait-k / AlignAtt 之類的同步策略 | 真正的低延遲 | 需專門訓練的模型 |
| **vLLM**（官方建議） | Cohere Transcribe 2 等 | 依 VAD 切段後在 WebSocket 上串流送出每段結果 | 吞吐量高 | 以句為單位，句中沒有部分結果 |

歸納：對**沒有為串流訓練**的 encoder-decoder 模型，主流做法可分成三類：

1. **VAD 切句 + 重新解碼**（whisper.cpp VAD 模式、sherpa-onnx、vLLM、WhisperLive）：以句為單位輸出，
   句中只有暫定結果。
2. **重疊視窗 + 一致性確認**（whisper_streaming 的 LocalAgreement）：任何時刻都能確認已穩定的字，
   需要字詞時間戳來裁切緩衝。
3. **注意力對齊的同步策略**（SimulStreaming 的 AlignAtt）：解碼時就避開音訊尾端不完整的部分。

## 2. Transcribe 2 的條件

| 特性 | 對串流的影響 |
| --- | --- |
| encoder 全域雙向 attention，未為串流訓練 | 不能做 cache-aware 串流；每次更新都要重算整段緩衝的 encoder（但很快：Nano 在 Metal 上 35 s 只要約 25 ms） |
| **不支援文字 prompt** | 不能像 Whisper 用 init prompt 延續上下文 → 改用「已確認文字當 decoder 強制前綴」（見下） |
| **內建字詞時間戳**（CTC 頭 80 ms、boundary 頭 10 ms，與轉錄同一次 encoder） | LocalAgreement 需要的時間戳是現成的，還能精準地在字與字之間裁切緩衝、判斷句尾停頓 |
| **靜音不幻聽**（HushBench 0%） | VAD 不是正確性的必要條件，只用來省算力與斷句 |
| 短於 4 s 的音訊自動語言偵測較不準 | 串流時建議指定語言；自動模式也可用 |

## 3. transcribe2.cpp 的串流設計

採用 whisper_streaming 的 **LocalAgreement-2** 為主體，再利用模型自己的時間戳與「強制前綴」補上 Whisper 做不到的部分：

```
音訊 ──feed──▶ 緩衝區（≤ 30 s，從某個已確認的字的結尾開始）
                 │ 每累積 step_ms（預設 500 ms）新音訊做一次更新：
                 ▼
  ① 能量 VAD：緩衝區內沒有語音、也沒有待確認的字 → 只保留最後 1 s，跳過
  ② 特徵 + encoder（整段緩衝）
  ③ decoder：prompt + 「緩衝區內已確認的字」當強制前綴（一次 prefill），只 greedy 解出後面的新字
  ④ 對齊頭：整段文字對齊到緩衝區 → 每個新字的起訖時間（10 ms）
  ⑤ LocalAgreement-2：新假設與上一次假設的最長共同前綴 → 確認（final）
     另加 guard：字的結尾距緩衝區尾端 < guard_ms（預設 200 ms）不確認，避免確認被切到一半的字
  ⑥ 斷句（endpoint）：最後一個字之後的 VAD 靜音 ≥ endpoint_ms（預設 800 ms）→ 全部確認、換行、
     緩衝區從最後一個字之後重新開始
  ⑦ 裁切：緩衝 > trim_ms（預設 15 s）→ 在已確認的句尾（。．？！ 等）或已確認字之間最長的停頓裁掉前段；
     緩衝 > max_ms（30 s，模型上限 35 s）→ 強制確認較早的字再裁切
```

與其他做法的差異：

* **強制前綴取代 init prompt**：緩衝區內已確認的字以 token 形式強制餵給 decoder（一次 prefill，不必逐步解碼），
  模型只需要接著解新的字。好處：(1) 已確認的部分保證一致，不會因為重新辨識而改字或重複；
  (2) 省下重複解碼的時間；(3) 模型仍看得到這段音訊與文字，上下文（大小寫、標點）延續。
* **時間戳來自模型本身**：不需要額外的對齊模型；裁切點落在字與字之間的空隙，不會切到字。
* **guard + LocalAgreement**：概念上接近 AlignAtt 的「尾端危險區」，但用對齊頭的時間戳判斷，
  不需要取出 cross-attention。
* **VAD 只管省算力與斷句**：內建簡單的能量 VAD（自適應雜訊底線），不需要另外下載 VAD 模型。

## 4. API 與工具

* C API：`t2_stream_init` / `t2_stream_feed`（餵音訊，必要時自動更新）/ `t2_stream_finish`，
  以及已確認文字、暫定文字、字詞時間戳、斷句事件的查詢函式（見 `include/transcribe2.h`）。
* `transcribe2-stream`：麥克風（miniaudio）、檔案（依實際時間或 `--fast` 盡快餵入）或 stdin 的 16 kHz PCM；
  終端機上已確認文字正常顯示、暫定文字以灰色即時覆寫；`--json` 輸出事件供程式串接；
  檔案模式會統計確認延遲（字的結尾 → 被確認的時間）與最終結果。

## 5. 實測（Apple M5 Max）

`transcribe2-stream --fast --compare`：以串流方式處理整個檔案（延遲以串流時間計，即「運算不計時」的下限），
並和同一模型的離線轉錄比較。延遲 = 字被確認的時間 − 字在音訊中結束的時間。

98.6 秒英文（Nano q8_0、Metal、`-l en`）：

| 設定 | 平均延遲 | 中位數 | p90 | 與離線轉錄的 WER 差 | 運算速度 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `--step 250` | 0.54 s | 0.48 s | 0.88 s | 3.03% | 11× 即時 |
| **預設**（step 500、guard 200、LocalAgreement-2、強制前綴） | 1.00 s | 0.88 s | 1.29 s | 1.82% | 20× 即時 |
| `--step 1000` | 1.68 s | 1.59 s | 2.18 s | 1.82% | 34× 即時 |
| `--agreement 3` | 1.55 s | 1.35 s | 2.13 s | 1.82% | 19× 即時 |
| `--no-prefix`（不強制前綴，像 whisper_streaming 一樣每次重解整段） | 0.87 s | 0.83 s | 1.22 s | 1.82% | 14× 即時 |
| `--ctc`（80 ms 時間戳） | 0.94 s | 0.86 s | 1.28 s | 1.82% | 20× 即時 |

剩下的 1.82% 差異集中在模型本身就不確定的片段（例如把同一個模糊的詞聽成 "Oroctive" 或 "Prerogative"）。
強制前綴省下約 30% 運算，輸出相同。

其他觀察：

* **8.4 分鐘、14 種語言輪流出現（自動語言偵測）**：平均延遲 0.83 s（Nano）/ 0.79 s（2B），
  運算 18× / 7.8× 即時；字元層級與離線結果相差 5.96%。比對差異發現，其中有好幾句是**離線版漏掉、串流版反而有**的
  （離線把音訊切成 35 s 段，一段裡出現兩種語言時，自動語言模式偶爾會略過其中一種）；串流依停頓斷句，每句獨立偵測語言。
* **CJK**：中文、日文以 token 為單位確認，確認延遲 0.7–0.9 s。為了串流把 byte-fallback token 合併回完整字元
  （官方時間戳程式會把每個 byte 當成一個「�」字，離線模式仍維持與官方一致）。
* **只用 CPU**（6 執行緒 + Accelerate）：Nano 4.4× 即時、2B 1.25× 即時（2B 在 CPU 上建議 `--step 1000`）。
* 麥克風（miniaudio）、stdin（`ffmpeg … -f s16le - | transcribe2-stream -m … -`）、依實際時間播放檔案都已實測。

## 6. 使用

```bash
make stream L=en                                   # 麥克風
make stream FILE=talk.wav L=en                     # 依實際時間串流一個檔案
./build/bin/transcribe2-stream -m model.gguf -l zh --json              # JSON 事件（partial / final / endpoint）
./build/bin/transcribe2-stream -m model.gguf -l en --fast --compare a.wav  # 延遲與準確度評估
```
