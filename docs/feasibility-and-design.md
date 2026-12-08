# transcribe2.cpp — 可行性分析與設計

本文件記錄把 Cohere Transcribe 2（`CohereLabs/cohere-transcribe-2.0` 與
`CohereLabs/cohere-transcribe-2.0-nano`）移植成純 C/C++ 推論程式的可行性分析與設計決策。

## 1. 目標模型概況

| 項目 | Transcribe 2 (2B) | Transcribe 2 Nano (450M) |
| --- | --- | --- |
| 權重 | `model.safetensors` BF16，4.29 GB | `model.safetensors` BF16，0.91 GB |
| 參數 | 2147M（encoder blocks 1968M、decoder 152M、對齊頭 21M） | 456M（encoder 358M、decoder 85M、對齊頭 13M） |
| Encoder | FastConformer 變體，48 層，d=1280，8 heads（head_dim 160），FFN 3840 | 24 層，d=768，8 heads（head_dim 96），FFN 2304 |
| Decoder | Transformer，8 層，d=1024，GQA 8q/4kv，head_dim 128，FFN 3072 | 4 層，其餘同左 |
| 詞表 | 16384（SentencePiece 風格 BPE，byte fallback） | 同左 |
| 對齊頭 | CTC 頭（讀第 8 層，14965 類）+ word boundary 頭（讀第 24 層） | CTC 頭（第 8 層）+ boundary 頭（第 18 層） |
| 授權 | Apache 2.0 | Apache 2.0 |

官方實作只有 Python（`transformers` 的 `cohere_asr_v2`、vLLM、fast-gpu-asr）。

### 1.1 完整的推論資料流

```
waveform (16 kHz mono float)
  │  >30 s 時：在每個 35 s 視窗最後 5 s 內找能量最低的 0.1 s 位置切段（各段獨立推論）
  ▼
特徵抽取（CohereAsrFeatureExtractor）
  dither 1e-5（以有效樣本數為 seed 的 torch.randn，決定性）
  → pre-emphasis 0.97 → STFT(n_fft 512, win 400 對稱 Hann, hop 160, center, 零填充)
  → |X|² → 128 維 Slaney mel → log(x + 2^-24)
  → 每個 mel 維度做時間軸 mean / std(unbiased) 正規化，padding 補 0
  ▼
Encoder
  Subsampling（×8）：Conv2d(1→256,3x3,s2) SiLU → [DWConv2d(3x3,s2) → PWConv 1x1 → SiLU] ×2
                     → flatten(256×16) → Linear(4096→d)
  N × Macaron Conformer block（pre-RMSNorm, eps=2^-32）：
      x += 0.5·SwiGLU-FFN(RMSNorm(x))                    (FFN 有 bias)
      x += MHSA(RMSNorm(x))  — q/k 每 head RMSNorm → RoPE(NeoX, θ=1e4) → 雙向 attention
      x += ConvModule(RMSNorm(x)) — PW(d→2d) → GLU → DWConv1d(k=9) → BatchNorm → SiLU → PW(d→d)
      x += 0.5·SwiGLU-FFN(RMSNorm(x))
  RMSNorm
  ▼
Linear(d_enc → 1024)（encoder_bridge）
  ▼
Decoder（自回歸，greedy，max_length 512）
  prompt = ▁ <|startofcontext|> <|startoftranscript|> <|pnc|> <|verbatim|或|clean|> <|lang|或|unklang|>
  每層：x += GQA-SelfAttn(RMSNorm(x))（q/k norm + RoPE）
        x += CrossAttn(RMSNorm(x))（q/k norm，無 RoPE）
        x += SwiGLU-MLP(RMSNorm(x))
  RMSNorm → tied embedding 投影成 logits → argmax，直到 <|endoftext|>
  ▼
BPE detokenize（▁→空白、<0xXX> byte fallback、去掉開頭空白）
  ▼
（選用）字詞時間戳
  CTC 頭：encoder 第 8 層輸出 → Linear → log_softmax（80 ms/格）
  文字 → 以 alignment tokenizer 轉成 CTC label → Viterbi forced alignment
  boundary 頭：第 24 層輸出投影 + subframe embedding + mel Conv1d → 4 個 dilated conv block
              → 每 10 ms 的 word start/end logits → 動態規劃微調每個字的起訖
```

## 2. 可行性分析

### 2.1 運算元覆蓋 — 可行

所有運算元都是常見元件，沒有自訂 CUDA kernel 或特殊算子：

| 模型元件 | 需要的運算 | ggml 對應 |
| --- | --- | --- |
| Subsampling | Conv2d、depthwise Conv2d（stride 2） | `ggml_conv_2d`(im2col+matmul)、`ggml_conv_2d_dw_direct` |
| Linear / 1x1 conv | GEMM | `ggml_mul_mat`（支援 F16/BF16/量化權重） |
| RMSNorm、q/k norm | RMSNorm | `ggml_rms_norm` |
| RoPE | NeoX 式 rotate_half | `ggml_rope_ext(GGML_ROPE_TYPE_NEOX)` |
| Attention | softmax(QKᵀ)V、GQA、KV cache | `ggml_mul_mat`+`ggml_soft_max_ext` 或 `ggml_flash_attn_ext` |
| SwiGLU | silu(a)·b | `ggml_swiglu_split` |
| GLU | a·sigmoid(b) | `ggml_sigmoid`+`ggml_mul` |
| Depthwise Conv1d (k=9) | 時間軸逐通道卷積 | `ggml_ssm_conv`（輸入先轉置/補零） |
| BatchNorm（推論） | 仿射變換 | 轉檔時折疊進 depthwise conv 權重 |
| boundary 頭 | GroupNorm(1 group)、dilated Conv1d、GELU(erf) | `ggml_norm`、移位 matmul 累加、`ggml_gelu_erf` |

已知限制：Metal 的 flash attention 不支援 head_dim 160（2B encoder），因此 encoder 使用一般的
`mul_mat + soft_max` attention（每段最多約 440 個 encoder frame，attention 矩陣很小，影響不大）。

### 2.2 算力與記憶體 — 可行

* Encoder 每個輸出 frame（80 ms）約需「參數量 × 2」FLOPs：2B 約 4 GFLOP/frame，
  35 s 片段（約 438 frames）約 1.7 TFLOP；Nano 約 0.35 TFLOP。
* Decoder 每個 token 約 0.27 GFLOP（2B），相對 encoder 可忽略，但它是循序的（延遲主要來自 kernel 啟動）。
* 權重記憶體：2B F16 ≈ 4.3 GB、Q8_0 ≈ 2.3 GB、Q4_K ≈ 1.3 GB；Nano F16 ≈ 0.9 GB。
* 結論：CPU 可跑（Apple Silicon / x86 AVX2），Metal / CUDA 可達數十～數百倍即時。

### 2.3 數值一致性風險與對策

| 風險 | 對策 |
| --- | --- |
| dither 使用 `torch.randn`（以樣本數為 seed） | 在 C++ 重現 PyTorch CPU 的 mt19937 + Box-Muller（16 個一組）演算法，可逐位元一致 |
| STFT / mel 細節（對稱 Hann、補零位置、Slaney mel） | 依 transformers 原始碼逐步移植；mel filterbank 在轉檔時由 Python 算好存入 GGUF |
| F16 / 量化造成誤差 | 建立參考資料 dump（Python float32），逐層比較；以 HF repo 附的 `tests/samples.json`（28 段、14 語言）驗證逐字轉錄與時間戳 |
| batch padding 遮罩 | 單一序列推論時把序列截到有效長度，數學上與 HF 的遮罩版本完全等價（見 §3.4） |
| tokenizer 正規化（precompiled charsmap、NFKC、casefold、Unicode 類別） | 轉錄只需 decode（簡單）；時間戳需要的 encode 端以 darts-clone trie 解析器 + utf8proc 實作 |
| CTC forced alignment 的平手規則 | 依 torchaudio CPU 實作逐行移植 |

### 2.4 既有生態

模型卡列出 mlx-audio（Python/MLX）、CrispASR（多模型 ggml hub）、cohere_transcribe_rs（Rust）。
這證明移植可行；本專案則是**專門針對 Transcribe 2、零 Python 執行期依賴、
可嵌入的 C/C++ 函式庫 + CLI**，並以官方 transformers 實作為唯一真值來源（不參考其他移植的程式碼）。

**結論：可行。** 主要工作量在 (1) 用 ggml 建 encoder/decoder 計算圖、(2) 特徵抽取逐位元對齊、
(3) 時間戳後處理（tokenizer encode + forced alignment + DP）。

## 3. 設計

### 3.1 技術選型

* **張量後端：ggml**（git submodule）。理由：與 whisper.cpp / llama.cpp 同生態、
  單一程式碼支援 CPU（NEON/AVX）、Metal、CUDA、Vulkan，內建量化（Q8_0/Q5_K/Q4_K…）與 GGUF 格式。
* **模型格式：GGUF**。`scripts/convert-hf-to-gguf.py` 將 safetensors + config + tokenizer 轉成單一檔案；
  C++ 端 `transcribe2-quantize` 可再量化。
* **語言：C++17**，對外提供 C API（`include/transcribe2.h`），方便其他語言綁定。
* **音訊輸入**：內建 WAV 讀取（PCM16/24/32、float32、多聲道平均、重取樣）；其他格式可透過 `ffmpeg` 轉換。

### 3.2 目錄結構

```
transcribe2.cpp/
├── CMakeLists.txt
├── ggml/                      # submodule
├── include/transcribe2.h      # C API
├── src/
│   ├── transcribe2.cpp        # context、模型載入、高階流程（切段、解碼、合併）
│   ├── t2-model.{h,cpp}       # GGUF 載入、encoder/decoder/對齊頭計算圖
│   ├── t2-audio.{h,cpp}       # WAV 讀取、重取樣、長音訊切段
│   ├── t2-mel.{h,cpp}         # 特徵抽取（含 torch 相容 RNG、FFT）
│   ├── t2-tokenizer.{h,cpp}   # BPE decode / encode、normalizer
│   └── t2-align.{h,cpp}       # CTC forced alignment、word boundary DP
├── tools/
│   ├── cli/                   # transcribe2-cli
│   └── quantize/              # transcribe2-quantize
├── scripts/
│   ├── convert-hf-to-gguf.py  # HF → GGUF
│   ├── reference.py           # 以 transformers 產生參考輸出 / 中間張量
│   └── run-samples.py         # 以官方 tests/samples.json 驗證
└── docs/
```

### 3.3 GGUF 內容

* **超參數**：encoder / decoder / 對齊頭 config、特徵抽取參數、prompt 相關 token id。
* **Tokenizer**：主詞表（16384 pieces + 類型 + merges）、alignment 詞表（14965 + merges）、
  SentencePiece precompiled charsmap（bytes）。
* **前處理常數**：mel filterbank（128×257，F32）。
* **張量**：改名為短名稱（如 `enc.blk.3.attn_q.weight`）；1x1 conv 壓成 2D 矩陣；
  BatchNorm 折疊進 depthwise conv；norm 權重、bias、卷積核保留 F32，大矩陣為 F16（或 BF16/F32/Q8_0）。

### 3.4 為何單序列可直接截斷而不需遮罩

HF 的 batch 實作在每個 subsampling conv 後把超出有效長度的 frame 清零、attention 遮掉 padding key、
conv module 在 depthwise conv 前清零 padding frame。對單一序列而言，把輸入截到有效長度
`L = n_samples / 160`、encoder frame 截到 `ceil(L/8)` 後，有效 frame 看到的鄰居
（卷積的零填充、attention 的 key 集合）與遮罩版本完全相同，因此可省去所有遮罩。
長音訊切出的各段逐段處理。

### 3.5 執行流程（C API）

```c
struct t2_context * ctx = t2_init_from_file("cohere-transcribe-2.0-nano-f16.gguf", cparams);
struct t2_full_params p = t2_full_default_params();
p.language = "en";            // NULL = 自動偵測（<|unklang|>）
p.transcript_mode = T2_MODE_VERBATIM;
p.word_timestamps = true;
t2_full(ctx, p, pcm, n_samples);
for (int i = 0; i < t2_full_n_words(ctx); ++i) { ... }
```

### 3.6 驗證策略

1. `scripts/reference.py` 以 transformers（float32、CPU）跑同一段音訊，輸出 mel、
   各層 encoder 輸出、decoder logits、token 序列，存成 `.npy`。
2. C++ 端提供 `--dump` 除錯選項輸出相同張量，`scripts/compare.py` 計算最大絕對/相對誤差。
3. 端到端：以 HF repo 附的 `tests/samples.json`（28 段 FLEURS、14 語言、兩種模式）
   比對轉錄文字與字詞時間戳。

### 3.7 開發階段（每階段一個 commit）

1. 專案骨架、可行性分析與設計文件
2. Python 參考工具（transformers 參考輸出 / 中間張量 dump）
3. HF → GGUF 轉檔器
4. C++ 骨架：CMake + ggml + WAV 讀取 + 特徵抽取（與參考逐值比對）
5. Encoder 計算圖（與參考逐層比對）
6. Decoder + greedy 解碼 + detokenize → 端到端轉錄
7. 長音訊切段、CLI 輸出格式（txt / json / srt / vtt）
8. 字詞時間戳（CTC 頭 + forced alignment + boundary 頭 + DP）
9. 效能：Metal / 多執行緒、量化工具、benchmark
10. 測試（samples.json 回歸測試）與文件

## 4. 實作結果與設計調整

以下是實作過程中相對於原始設計的調整與實測結果。

### 4.1 與原設計不同之處

* **融合投影權重（GGUF 格式 v2）**：轉檔時把 encoder / decoder self-attention 的 q/k/v、SwiGLU 的
  gate/up、cross-attention 的 k/v 各自拼成一個矩陣，減少 kernel 數量（decoder 每步約 28 個 kernel/層）。
  載入時檢查 `cohere_asr_v2.t2.format_version`，舊格式會提示重新轉檔。
* **多段平行解碼**：長音訊切出的各段（每段 ≤ 35 s）以 batch 方式同步解碼（預設最多 8 段），每段有自己的
  cross-attention K/V 與 self-attention cache slot，長度不同的段以 mask 處理。decoder 在 GPU 上主要受
  kernel 啟動延遲限制，平行解碼讓 98.6 秒音訊的解碼步數從 269 降到 101。
* **flash attention**：在後端支援的形狀上使用（以 `ggml_backend_supports_op` 實測判斷），KV cache 用 F16；
  否則退回 `mul_mat + soft_max`，V cache 改存轉置版本。Metal 不支援 head_dim 160，因此 2B encoder 一律走一般路徑。
* **depthwise conv**：subsampling 的 2D depthwise conv 以 channel-contiguous（CWHN）排列直接計算，
  kernel 在轉檔時存成 channel 優先；conformer 的 1D depthwise conv 用 `ggml_ssm_conv`。
* **CPU 後端**：在 macOS 上搭配 ggml 的 BLAS（Accelerate）後端處理大型矩陣乘法，比純 ggml CPU 快約 5 倍；
  執行緒預設為效能核心數（M5 Max 為 6），開到全部 18 核反而大幅變慢。

### 4.2 數值驗證

| 項目 | 結果 |
| --- | --- |
| mel 特徵（含 dither） | 相對 RMS 誤差 2e-6（`torch.randn` 逐位元重現） |
| encoder 各層（Nano f32 CPU） | 相對 RMS 誤差 ≤ 3e-5 |
| decoder logits（teacher forcing） | 相對 RMS 誤差 8e-7 |
| samples.json（Nano f32 CPU） | 轉錄 56/56、時間戳 953/953 × 2 完全相同 |
| samples.json（2B f16 Metal） | 轉錄 56/56 相同、時間戳 100% 在 20 ms 內 |
| 長音訊 / 多語 / 強制對齊 | 切點、文字、字詞時間戳與 transformers 相同 |

Metal 上的 F32 權重仍有約 1e-3 的相對誤差：ggml-metal 的矩陣乘法內部以 half 精度累積輸入，屬預期行為。

### 4.3 效能（Apple M5 Max，98.6 s 音訊）

| 模型 | Metal RTFx | CPU RTFx |
| --- | ---: | ---: |
| 2B f16 / q8_0 | 220 / 230 | 22 / 24 |
| Nano f16 / q8_0 | 440 / 509 | 79 / 90 |

2B 在 Metal 上每段 35 s 的 encoder 約 82 ms（約 20 TFLOPS，使用 Metal tensor API），decoder 每步約 1.8 ms。

### 4.4 後續加入

* **beam search**：官方 transformers 透過通用的 `generate(num_beams=N)` 支援（預設 greedy）。已移植
  `GenerationMixin._beam_search`，輸出與 transformers 逐字相同；同一段的各 beam 佔用連續的 decoder slot，
  每步以 `get_rows` 重排 self-attention cache。
* **串流辨識**：見 [streaming.md](streaming.md)。
* **Makefile**：`make` / `make models` / `make run` / `make stream` / `make test`。

### 4.5 可再改進

* encoder 多段批次計算、decoder 的 graph 重用以進一步降低 GPU kernel 啟動開銷。
* 串流：以 cross-attention（AlignAtt）或 CTC 機率做更早的確認；可選的 Silero VAD。
