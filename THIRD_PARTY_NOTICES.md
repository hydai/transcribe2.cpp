# Third-party notices

transcribe2.cpp is licensed under the [Apache License 2.0](LICENSE). Parts of it are
derived from other open-source projects, and its binaries link libraries built from git
submodules. This file lists them, the files concerned, and the full text of every license
that is not the Apache License 2.0 (whose text is in [LICENSE](LICENSE)).

## 1. Code derived from other projects

These portions were translated to C++ (or adapted in Python) from the upstream sources
and modified for this project. Each file names its sources in its header.

| File(s) in this repository | Derived from | License |
| --- | --- | --- |
| `src/t2-model.cpp`, `src/t2-model.h` | Hugging Face transformers — `models/cohere_asr_v2/modeling_cohere_asr_v2.py` (model definition, re-implemented with ggml) | Apache-2.0 |
| `src/t2-mel.cpp` | transformers — `models/cohere_asr/feature_extraction_cohere_asr.py` (`CohereAsrFeatureExtractor`) | Apache-2.0 |
| `src/t2-mel.cpp` (`t2_torch_randn`) | PyTorch — `aten/src/ATen/native/cpu/DistributionTemplates.h` (`normal_fill`, `normal_fill_16`), `aten/src/ATen/core/TransformationHelper.h` (`uniform_real`) | BSD-3-Clause |
| `src/t2-audio.cpp` (`t2_split_audio`) | transformers — `feature_extraction_cohere_asr.py` (`_split_audio_chunks_energy`, `_find_split_point_energy`) | Apache-2.0 |
| `src/t2-align.cpp` (`t2_ctc_forced_align`, `t2_merge_tokens`) | torchaudio — `src/libtorchaudio/forced_align/cpu/compute.cpp`, `src/torchaudio/functional/_alignment.py` (`merge_tokens`) | BSD-2-Clause |
| `src/t2-align.cpp` (word timing, word boundary program, alignment across chunks) | transformers — `models/cohere_asr_v2/processing_cohere_asr_v2.py` (`CohereAsrV2Processor`) | Apache-2.0 |
| `src/t2-tokenizer.cpp` (BPE, normalizers, decoders) | Hugging Face tokenizers — BPE model with byte fallback, `Precompiled` normalizer, `ByteFallback` / `Strip` decoders | Apache-2.0 |
| `src/t2-tokenizer.cpp` (`t2_charsmap`) | spm_precompiled — `src/lib.rs`; darts-clone — `include/darts.h` (double-array unit layout) | Apache-2.0; BSD-2-Clause |
| `src/t2-unicode.cpp` (`t2_is_cj_char`, `t2_is_cj_script`) | transformers — `processing_cohere_asr_v2.py` | Apache-2.0 |
| `src/transcribe2.cpp` (beam search) | transformers — `generation/utils.py` (`GenerationMixin._beam_search`) | Apache-2.0 |
| `src/transcribe2.cpp` (decoder prompt, joining of chunk transcripts) | transformers — `processing_cohere_asr_v2.py` | Apache-2.0 |
| `src/t2-stream.cpp` (LocalAgreement policy, de-duplication of re-transcribed words) | whisper_streaming — `whisper_online.py` (`HypothesisBuffer`, `OnlineASRProcessor`) | MIT |
| `tools/convert/convert.cpp`, `scripts/convert-hf-to-gguf.py` (mel filterbank) | transformers — `audio_utils.py` (`mel_filter_bank`, `hertz_to_mel`, `mel_to_hertz`), itself adapted from librosa (`librosa/core/convert.py`, `librosa/filters.py`) | Apache-2.0; ISC |

Upstream copyright notices:

* **Hugging Face transformers** — <https://github.com/huggingface/transformers>, Apache License 2.0
  * Copyright 2018- The Hugging Face team. All rights reserved.
  * Copyright 2026 Cohere and the HuggingFace Inc. team. All rights reserved. (`cohere_asr_v2`)
  * Copyright 2025 The HuggingFace Inc. team. All rights reserved. (`cohere_asr` feature extractor)
  * Copyright 2023 The HuggingFace Inc. team and the librosa & torchaudio authors. (`audio_utils.py`)
  * Copyright 2020 The Google AI Language Team Authors, Facebook AI Research authors and The HuggingFace Inc. team. Copyright (c) 2020, NVIDIA CORPORATION. All rights reserved. (`generation/utils.py`)
* **Hugging Face tokenizers** — <https://github.com/huggingface/tokenizers>, Apache License 2.0
* **spm_precompiled** — <https://github.com/huggingface/spm_precompiled>, Apache License 2.0
* **torchaudio** — <https://github.com/pytorch/audio>, BSD 2-Clause License (text below)
* **PyTorch** — <https://github.com/pytorch/pytorch>, BSD 3-Clause License (text below)
* **darts-clone** — <https://github.com/s-yata/darts-clone>, BSD 2-Clause License (text below)
* **librosa** — <https://github.com/librosa/librosa>, ISC License (text below)
* **whisper_streaming** — <https://github.com/ufal/whisper_streaming>, MIT License (text below)

The Apache-licensed projects above do not ship a NOTICE file.

## 2. Libraries built from git submodules

They are not part of this repository's own source, but are compiled into the libraries and
executables it builds. **Binary distributions must include their license texts**;
`cmake --install` installs them next to this project's LICENSE, NOTICE and this file.

| Submodule | License | License file |
| --- | --- | --- |
| `ggml` (incl. `ggml-cpu/llamafile/sgemm.cpp`, Copyright 2024 Mozilla Foundation, MIT; YaRN RoPE code, Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng, MIT) | MIT | `ggml/LICENSE` |
| `third_party/utf8proc` (incl. `utf8proc_data.c`, derived from the Unicode data files) | MIT + Unicode data license | `third_party/utf8proc/LICENSE.md` |
| `third_party/miniaudio` (microphone capture in `transcribe2-stream`) | Unlicense or MIT No Attribution (no attribution required) | `third_party/miniaudio/LICENSE` |

## 3. Not included in this repository

* **Model weights** — Cohere Transcribe 2 and Transcribe 2 Nano are released by Cohere under the
  Apache License 2.0 and are downloaded separately (`make models`, `scripts/download-model.sh`).
  GGUF files produced by `transcribe2-convert` / `transcribe2-quantize` are modified versions of
  those weights (renamed, fused and converted tensors, folded BatchNorm, quantization); if you
  redistribute them, include the Apache License 2.0 and state that they were converted.
* **Test audio** — the reference clips used by `make test` / `scripts/run-samples.py` come from the
  checkpoint repositories (FLEURS recordings, CC BY 4.0) and are downloaded, not redistributed.
* **ffmpeg** — optionally executed as a separate program to decode non-WAV audio; it is not linked
  or distributed.
* **Python packages** used by `scripts/` (transformers, torch, torchaudio, numpy, gguf, safetensors, …)
  are development-time dependencies and are not distributed.

## 4. License texts

### torchaudio — BSD 2-Clause License

```
BSD 2-Clause License

Copyright (c) 2017 Facebook Inc. (Soumith Chintala), 
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### PyTorch — BSD 3-Clause License

```
From PyTorch:

Copyright (c) 2016-     Facebook, Inc            (Adam Paszke)
Copyright (c) 2014-     Facebook, Inc            (Soumith Chintala)
Copyright (c) 2011-2014 Idiap Research Institute (Ronan Collobert)
Copyright (c) 2012-2014 Deepmind Technologies    (Koray Kavukcuoglu)
Copyright (c) 2011-2012 NEC Laboratories America (Koray Kavukcuoglu)
Copyright (c) 2011-2013 NYU                      (Clement Farabet)
Copyright (c) 2006-2010 NEC Laboratories America (Ronan Collobert, Leon Bottou, Iain Melvin, Jason Weston)
Copyright (c) 2006      Idiap Research Institute (Samy Bengio)
Copyright (c) 2001-2004 Idiap Research Institute (Ronan Collobert, Samy Bengio, Johnny Mariethoz)

From Caffe2:

Copyright (c) 2016-present, Facebook Inc. All rights reserved.

All contributions by Facebook:
Copyright (c) 2016 Facebook Inc.

All contributions by Google:
Copyright (c) 2015 Google Inc.
All rights reserved.

All contributions by Yangqing Jia:
Copyright (c) 2015 Yangqing Jia
All rights reserved.

All contributions by Kakao Brain:
Copyright 2019-2020 Kakao Brain

All contributions by Cruise LLC:
Copyright (c) 2022 Cruise LLC.
All rights reserved.

All contributions by Tri Dao:
Copyright (c) 2024 Tri Dao.
All rights reserved.

All contributions by Arm:
Copyright (c) 2021, 2023-2025 Arm Limited and/or its affiliates

All contributions from Caffe:
Copyright(c) 2013, 2014, 2015, the respective contributors
All rights reserved.

All other contributions:
Copyright(c) 2015, 2016 the respective contributors
All rights reserved.

Caffe2 uses a copyright model similar to Caffe: each contributor holds
copyright over their contributions to Caffe2. The project versioning records
all such contribution and copyright details. If a contributor wants to further
mark their specific copyright on a particular contribution, they should
indicate their copyright solely in the commit message of the change when it is
committed.

All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

3. Neither the names of Facebook, Deepmind Technologies, NYU, NEC Laboratories America
   and IDIAP Research Institute nor the names of its contributors may be
   used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

### darts-clone — BSD 2-Clause License

```
The BSD 2-clause license

Copyright (c) 2008-2014, Susumu Yata
All rights reserved.

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
* Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### librosa — ISC License

```
ISC License

Copyright (c) 2013--2026, librosa development team.

Permission to use, copy, modify, and/or distribute this software for any
purpose with or without fee is hereby granted, provided that the above
copyright notice and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
```

### whisper_streaming — MIT License

```
MIT License

Copyright (c) 2023 ÚFAL

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
