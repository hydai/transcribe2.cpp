# transcribe2.cpp

[Cohere Transcribe 2](https://cohere.com/blog/transcribe-2)（[2B](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) /
[Nano 450M](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)）語音辨識模型的純 C/C++ 推論實作。
以 [ggml](https://github.com/ggml-org/ggml) 為張量後端，執行期不需要 Python / PyTorch。

- 14 種語言（ar de el en es fr it ja ko nl pl pt vi zh）與自動語言偵測
- verbatim / clean 兩種轉錄模式
- 字詞時間戳：CTC 頭（80 ms）或 CTC + word boundary 頭（10 ms）
- 強制對齊（forced alignment）：給定文字，對任意長度的音訊標出每個字的時間
- 長音訊自動切段（與 transformers 相同的能量切點），多段平行解碼
- **即時串流辨識**（麥克風 / 檔案 / stdin）：LocalAgreement + 模型自帶時間戳，平均確認延遲約 1 秒（見 [docs/streaming.md](docs/streaming.md)）
- greedy（官方預設）或 beam search，兩者都與 transformers 逐字相同
- CPU（NEON / AVX、Apple Accelerate）、Metal、CUDA、Vulkan …（ggml 支援的後端）
- F32 / F16 / BF16 / Q8_0 / Q6_K / Q5_K / Q4_K … 量化
- C API（`include/transcribe2.h`）、命令列工具、輸出 txt / json / srt / vtt

輸出與官方 `transformers` 實作逐位元比對過（見[驗證](#驗證)）：F32 權重在 CPU 上的轉錄文字與字詞時間戳和參考輸出完全相同。

可行性分析與設計說明見 [docs/feasibility-and-design.md](docs/feasibility-and-design.md)。

## 快速開始（Makefile）

不想自己下指令的話，`make` 會處理建置、下載模型（curl，不需要 Python）、轉檔、量化與執行：

```bash
git clone --recursive <this repo> transcribe2.cpp && cd transcribe2.cpp
make                                            # 建置（macOS 預設 Metal）
make models                                     # 下載 + 轉檔 + 量化 Nano（q8_0）
make run FILE=audio.mp3                         # 轉錄（自動偵測語言）
make run FILE=talk.wav L=en ARGS="-wt -osrt"    # 指定語言、10 ms 字詞時間戳、輸出 .srt
make test                                       # 單元測試 + 官方參考樣本比對
make help                                       # 全部目標與變數
```

常用變數：`MODEL=nano|2b`、`QUANT=f16|q8_0|q5_k|q4_k|…`、`GPU=auto|metal|cuda|vulkan|cpu`、
`L=auto|en|zh|…`、`FILE=…`、`ARGS=…`。例如 `make run MODEL=2b QUANT=q4_k FILE=meeting.mp3`
會自動下載並準備 2B 的 q4_k 模型再轉錄。

## 建置

```bash
git clone --recursive <this repo> transcribe2.cpp
cd transcribe2.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release        # macOS 預設啟用 Metal + Accelerate
cmake --build build -j
```

其他後端沿用 ggml 的 CMake 選項，例如 `-DGGML_CUDA=ON`、`-DGGML_VULKAN=ON`。
產生的執行檔在 `build/bin/`：`transcribe2-cli`、`transcribe2-stream`、`transcribe2-convert`、`transcribe2-quantize`、`transcribe2-bench`、`transcribe2-simple`。

## 模型轉檔

`transcribe2-convert`（C++）直接讀取 Hugging Face 的 safetensors、config 與 tokenizer.json，**完全不需要 Python**：

```bash
hf download CohereLabs/cohere-transcribe-2.0-nano --local-dir models/cohere-transcribe-2.0-nano
./build/bin/transcribe2-convert models/cohere-transcribe-2.0-nano \
    models/cohere-transcribe-2.0-nano-f16.gguf f16        # f32 | f16 | bf16 | q8_0

# 再量化（支援 k-quants）
./build/bin/transcribe2-quantize models/cohere-transcribe-2.0-nano-f16.gguf \
    models/cohere-transcribe-2.0-nano-q8_0.gguf q8_0
```

也可以用等價的 Python 轉檔器（兩者輸出的張量逐位元相同，僅 STFT window 有 1 ulp 的差異）：

```bash
uv venv --python=3.12 .venv && source .venv/bin/activate && uv pip install numpy gguf
python scripts/convert-hf-to-gguf.py models/cohere-transcribe-2.0-nano --outtype f16 \
    -o models/cohere-transcribe-2.0-nano-f16.gguf
```

轉檔器支援 `f32`、`f16`、`bf16`、`q8_0`；`transcribe2-quantize` 另支援
`q6_k q5_k q5_0 q5_1 q4_k q4_0 q4_1 q3_k`。

| 模型 | f16 | q8_0 | q5_k | q4_k |
| --- | ---: | ---: | ---: | ---: |
| Transcribe 2（2B） | 4.30 GB | 2.29 GB | 1.49 GB | 1.22 GB |
| Transcribe 2 Nano | 0.92 GB | 0.49 GB | 0.32 GB | 0.27 GB |

## 使用

```bash
# 轉錄（自動偵測語言）
./build/bin/transcribe2-cli -m models/cohere-transcribe-2.0-nano-q8_0.gguf audio.wav

# 指定語言、clean 模式
./build/bin/transcribe2-cli -m model.gguf -l en --clean meeting.mp3

# 字詞時間戳（10 ms），輸出 json / srt / vtt
./build/bin/transcribe2-cli -m model.gguf -l ja -wt -ojson -osrt -ovtt talk.wav

# 強制對齊：給定逐字稿，標出每個字的時間
./build/bin/transcribe2-cli -m model.gguf -l en --align-file transcript.txt -ojson lecture.wav
```

WAV（8/16/24/32-bit PCM、float、多聲道、任意取樣率）由內建讀取器處理，其他格式（mp3、flac、m4a、影片…）
會透過系統上的 `ffmpeg` 解碼。主要選項：

| 選項 | 說明 |
| --- | --- |
| `-l LANG` | 語言代碼或 `auto`（預設）。短於 4 秒的音訊建議明確指定語言 |
| `--clean` | 去除贅詞與重複（預設 verbatim） |
| `-wt` / `--ctc-timestamps` | 10 ms / 80 ms 字詞時間戳 |
| `--align TEXT` / `--align-file F` | 強制對齊 |
| `-otxt -ojson -osrt -ovtt`、`-of PREFIX` | 輸出檔案 |
| `-bs N`、`--length-penalty F` | beam search（預設 1 = greedy，與官方預設相同） |
| `-ng`、`-t N`、`-b N`、`-nfa` | 只用 CPU、CPU 執行緒數、平行解碼段數（預設 8）、關閉 flash attention |

### 即時串流

```bash
make stream L=en                                  # 麥克風（Ctrl+C 結束）
make stream FILE=talk.wav L=en                    # 把檔案依實際時間「播放」並串流辨識
./build/bin/transcribe2-stream -m model.gguf -l en --json        # JSON 事件，方便串接
ffmpeg -i in.mp4 -f s16le -ac 1 -ar 16000 - | ./build/bin/transcribe2-stream -m model.gguf -l en -
```

已確認的文字正常顯示，尚未確認的部分以灰色即時更新；停頓超過 0.8 秒自動斷句換行。
可調整 `--step`（更新間隔）、`--guard`、`--endpoint`、`--agreement` 等，取捨延遲與穩定度。
設計與各框架（whisper.cpp、whisper_streaming、SimulStreaming、sherpa-onnx、WhisperLive…）的比較見
[docs/streaming.md](docs/streaming.md)。

### C API

```c
#include "transcribe2.h"

struct t2_context * ctx = t2_init_from_file("model.gguf", t2_context_default_params());
float * pcm; int n;
t2_load_audio_file("audio.wav", &pcm, &n);          // 16 kHz mono float

struct t2_full_params p = t2_full_default_params();
p.language   = "en";                                // NULL: 自動偵測
p.timestamps = T2_TIMESTAMPS_BOUNDARY;
if (t2_full(ctx, p, pcm, n) == 0) {
    printf("%s\n", t2_full_get_text(ctx));
    for (int i = 0; i < t2_full_n_words(ctx); ++i)
        printf("%.2f %.2f %s\n", t2_full_get_word_t0(ctx, i), t2_full_get_word_t1(ctx, i),
               t2_full_get_word_text(ctx, i));
}
t2_free_audio(pcm);
t2_free(ctx);
```

串流 API：

```c
struct t2_stream_params sp = t2_stream_default_params();
sp.language = "en";
struct t2_stream * st = t2_stream_init(ctx, sp);
while (capturing) {
    t2_stream_feed(st, chunk, n_chunk);               // 任意長度的 16 kHz 音訊
    printf("%s", t2_stream_get_new_text(st));         // 新確認的文字
    show_gray(t2_stream_get_partial(st));             // 暫定文字
}
t2_stream_finish(st);
t2_stream_free(st);
```

完整範例：[examples/simple.c](examples/simple.c)、[tools/cli/main.cpp](tools/cli/main.cpp)、[tools/stream/stream.cpp](tools/stream/stream.cpp)。

## 效能

macOS 的瓶頸分析、逐項 A/B 實測和重現方式見 [macOS 效能實驗紀錄](docs/macos-performance.md)。

Apple M5 Max（128 GB），98.6 秒英文音訊（3 段），`transcribe2-bench`（暖機後 3 次平均），RTFx = 音訊秒數 / 處理秒數：

| 模型 | Metal | CPU（6 執行緒 + Accelerate） |
| --- | ---: | ---: |
| 2B f16 | 220× | 22× |
| 2B q8_0 | 230× | 24× |
| Nano f16 | 440× | 79× |
| Nano q8_0 | 509× | 90× |

8.4 分鐘、14 種語言混合的音訊（Nano f16、自動語言、含字詞時間戳）在 Metal 上連同載入模型約 1.5 秒完成。

## 驗證

`scripts/` 中的工具以官方 `transformers` 實作（float32）為真值：

| 工具 | 用途 |
| --- | --- |
| `reference.py` | 輸出 transformers 的中間張量（mel、每層 encoder、decoder logits、對齊頭 logits）與轉錄、時間戳 |
| `compare.py` | 比對 `T2_DUMP_DIR=dir transcribe2-cli …` 輸出的張量 |
| `run-samples.py` | 用模型 repo 附的 `tests/samples.json`（14 語言 × 2 段 × verbatim/clean，含時間戳）做回歸測試，並計算對 FLEURS 標準答案的 WER |
| `reference_align.py` | 強制對齊的參考輸出 |

結果摘要：

- **逐層數值**（Nano、f32、CPU）：mel 特徵相對誤差 2e-6、encoder 各層 ≤ 3e-5、decoder logits 8e-7。
  dither 使用與 PyTorch 逐位元相同的 `torch.randn` 實作。
- **samples.json**：Nano f32（CPU）56/56 轉錄、953/953 字詞時間戳（兩種時間戳）完全相同；
  2B f16（Metal）56/56 轉錄相同、時間戳 100% 在 20 ms 內；Nano f16（Metal）55/56（一處標點的近似平手）。
- **長音訊**：98.6 秒英文、73.8 秒多語、8.4 分鐘 14 語言音訊的切點、各段文字與全部字詞時間戳都與 transformers 相同。
- **強制對齊**：短音訊、跨段長音訊（含文字超出音訊的情況）與 transformers 完全相同。
- **beam search**：與 `transformers` 的 `generate(num_beams=4)` 逐字相同（Nano f32 CPU 56/56、2B f16 Metal 28/28、
  長音訊多段平行）。注意在這些樣本上 beam search 的 WER 反而略高於 greedy（2B 11.43% vs 11.25%），官方也預設 greedy。
- **量化**（samples.json、verbatim，對 FLEURS 參考答案的 WER）：2B 11.25%（f16 / q8_0）、11.16%（q5_k）、10.89%（q4_k）；
  Nano 11.88%（f16 / q8_0 / q5_k）、12.15%（q4_k）。

```bash
python scripts/run-samples.py -m models/cohere-transcribe-2.0-nano-f16.gguf \
    --samples models/cohere-transcribe-2.0-nano/tests
```

## 專案結構

```
include/transcribe2.h   C API
src/
  transcribe2.cpp       API 實作：切段、批次解碼、結果組合
  t2-model.*            GGUF 載入、後端、encoder / decoder / 對齊頭計算圖
  t2-mel.*              特徵抽取（含 torch 相容 dither）
  t2-audio.*            WAV 讀取、ffmpeg、重取樣、長音訊切段
  t2-tokenizer.*        BPE（byte fallback）、SentencePiece charsmap 正規化
  t2-align.*            CTC forced alignment、word boundary 動態規劃、跨段對齊
  t2-unicode.*          NFKC / casefold / Unicode 類別 / grapheme（utf8proc）
  t2-stream.cpp         串流辨識（LocalAgreement、強制前綴、裁切、斷句）
  t2-vad.*              能量 VAD（自適應雜訊底線）
tools/                  cli、stream、convert（HF → GGUF）、quantize、bench
scripts/                轉檔與驗證工具
tests/                  單元測試（ctest）
third_party/            子模組：utf8proc、miniaudio（麥克風）
ggml/                   子模組
```

## 授權

本專案以 [Apache License 2.0](LICENSE) 授權，版權聲明見 [NOTICE](NOTICE)。

* **移植自其他專案的程式碼**：部分功能是由其他開源專案翻譯 / 改寫而來，各檔案開頭都標註了來源、
  原作者版權與授權，完整清單與授權全文見 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)：
  Hugging Face transformers / tokenizers / spm_precompiled（Apache-2.0）、torchaudio（BSD-2-Clause）、
  PyTorch（BSD-3-Clause）、darts-clone（BSD-2-Clause）、librosa（ISC）、whisper_streaming（MIT）。
* **子模組**（編進執行檔）：[ggml](https://github.com/ggml-org/ggml)（MIT）、
  [utf8proc](https://github.com/JuliaStrings/utf8proc)（MIT + Unicode 資料授權）、
  [miniaudio](https://github.com/mackron/miniaudio)（Unlicense / MIT-0）。散布執行檔時必須附上這些授權，
  `cmake --install build --prefix <dir>` 會一併安裝到 `<dir>/share/doc/transcribe2/`。
* **模型權重**不包含在本 repo：Cohere Transcribe 2 由 Cohere 以 Apache 2.0 釋出，需另行下載。
  轉出的 GGUF 是權重的修改版本（張量重新命名 / 合併、BatchNorm 折疊、量化）；若要散布，請附上
  Apache License 2.0 並註明經過轉換。
* **測試音訊**（FLEURS，CC BY 4.0）由 `make test` 從模型 repo 下載，不在本 repo 中散布。

本專案為社群實作，與 Cohere 無關，也未經 Cohere 背書或贊助。「Cohere」與「Transcribe」為其所有者的商標，
此處僅用於說明本軟體所執行的模型。

### 致謝

模型參考實作來自 Cohere 與 Hugging Face 的 transformers；CLI 與 C API 的設計參考了
[whisper.cpp](https://github.com/ggml-org/whisper.cpp)；串流策略參考了
[whisper_streaming](https://github.com/ufal/whisper_streaming) 的 LocalAgreement。
