# transcribe2.cpp

Cohere Transcribe 2（[2B](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) /
[Nano 450M](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)）語音辨識模型的純 C/C++ 推論實作，
以 [ggml](https://github.com/ggml-org/ggml) 為張量後端（CPU / Metal / CUDA …）。

> 狀態：開發中。可行性分析與設計見 [docs/feasibility-and-design.md](docs/feasibility-and-design.md)。
