# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The transcribe2.cpp Authors
#
# transcribe2.cpp — one-command targets on top of CMake and the tools.
# Run `make help` for the list.

# ---------------------------------------------------------------------------
# settings: override on the command line, e.g. `make run MODEL=2b QUANT=q4_k FILE=a.mp3 L=en`
# (plain assignments, so that unrelated environment variables such as JOBS or FILE are ignored)
# ---------------------------------------------------------------------------

# nano | 2b
MODEL      := nano
# f32 | f16 | bf16 | q8_0 | q6_k | q5_k | q5_0 | q5_1 | q4_k | q4_0 | q4_1 | q3_k
QUANT      := q8_0
# auto (Metal on macOS, CPU elsewhere) | metal | cuda | vulkan | cpu
GPU        := auto
# language for run / stream: auto (detect) | ar de el en es fr it ja ko nl pl pt vi zh
L          := auto
# audio file for run / stream / bench
FILE       :=
# extra arguments for the CLI tools, e.g. ARGS='-wt -osrt'
ARGS       :=
# extra arguments for CMake
CMAKE_ARGS :=
BUILD_DIR  := build
BUILD_TYPE := Release
MODELS_DIR := models
JOBS       := $(shell getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)
PYTHON     ?= python3

REPO_nano := CohereLabs/cohere-transcribe-2.0-nano
REPO_2b   := CohereLabs/cohere-transcribe-2.0
REPO      := $(REPO_$(MODEL))
ifeq ($(REPO),)
$(error MODEL must be nano or 2b, got '$(MODEL)')
endif
NAME     := $(notdir $(REPO))
HF_DIR   := $(MODELS_DIR)/$(NAME)
GGUF_F16 := $(MODELS_DIR)/$(NAME)-f16.gguf
GGUF     := $(MODELS_DIR)/$(NAME)-$(QUANT).gguf
BIN      := $(BUILD_DIR)/bin

CMAKE_FLAGS := -DCMAKE_BUILD_TYPE=$(BUILD_TYPE)
ifeq ($(GPU),cuda)
CMAKE_FLAGS += -DGGML_CUDA=ON
else ifeq ($(GPU),vulkan)
CMAKE_FLAGS += -DGGML_VULKAN=ON
else ifeq ($(GPU),metal)
CMAKE_FLAGS += -DGGML_METAL=ON
else ifeq ($(GPU),cpu)
CMAKE_FLAGS += -DGGML_METAL=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF
endif
CMAKE_FLAGS += $(CMAKE_ARGS)

LANG_ARG := $(if $(filter auto,$(L)),,-l $(L))
CLI_GPU  := $(if $(filter cpu,$(GPU)),-ng,)

.PHONY: all help info submodules configure build models model download convert quantize \
        run stream bench test test-unit test-samples clean distclean FORCE

all: build

help:
	@echo "transcribe2.cpp"
	@echo ""
	@echo "  make                       build everything (GPU=$(GPU))"
	@echo "  make models                download + convert + quantize a model (MODEL=$(MODEL) QUANT=$(QUANT))"
	@echo "  make run FILE=a.wav        transcribe a file with that model (L=$(L), ARGS='-wt -osrt' ...)"
	@echo "  make stream                live transcription from the microphone (L=en recommended)"
	@echo "  make stream FILE=a.wav     streaming transcription of a file, paced in real time"
	@echo "  make test                  unit tests + the reference clips of the checkpoint"
	@echo "  make bench [FILE=a.wav]    benchmark"
	@echo "  make clean / distclean     remove the build / also the converted models"
	@echo ""
	@echo "variables: MODEL=nano|2b  QUANT=f16|q8_0|q5_k|q4_k|...  GPU=auto|metal|cuda|vulkan|cpu"
	@echo "           L=auto|en|zh|ja|...  FILE=...  ARGS=...  CMAKE_ARGS=...  BUILD_DIR=$(BUILD_DIR)"
	@echo ""
	@echo "examples:"
	@echo "  make models MODEL=2b QUANT=q4_k"
	@echo "  make run MODEL=2b QUANT=q4_k FILE=meeting.mp3 L=en ARGS='-wt -osrt'"
	@echo "  make GPU=cuda"

info:
	@echo "model repo  : $(REPO)"
	@echo "checkpoint  : $(HF_DIR)"
	@echo "gguf        : $(GGUF)"
	@echo "cmake flags : $(CMAKE_FLAGS)"

# ---------------------------------------------------------------------------
# build (CMake is re-configured only when the flags change)
# ---------------------------------------------------------------------------
FLAGS_STAMP := $(BUILD_DIR)/.make-cmake-flags

submodules:
	@if [ ! -f ggml/CMakeLists.txt ] || [ ! -f third_party/utf8proc/utf8proc.c ] || \
	    [ ! -f third_party/miniaudio/miniaudio.c ]; then \
		echo "fetching git submodules"; git submodule update --init --recursive; fi

$(FLAGS_STAMP): FORCE
	@mkdir -p $(BUILD_DIR)
	@echo '$(CMAKE_FLAGS)' | cmp -s - $@ || echo '$(CMAKE_FLAGS)' > $@

$(BUILD_DIR)/CMakeCache.txt: $(FLAGS_STAMP) | submodules
	cmake -S . -B $(BUILD_DIR) $(CMAKE_FLAGS)

configure: $(BUILD_DIR)/CMakeCache.txt

build: $(BUILD_DIR)/CMakeCache.txt
	cmake --build $(BUILD_DIR) -j $(JOBS)

# ---------------------------------------------------------------------------
# models: download (curl) -> transcribe2-convert -> transcribe2-quantize
# ---------------------------------------------------------------------------
models: model
model: $(GGUF)
	@echo "model ready: $(GGUF)"

download: $(HF_DIR)/.complete

$(HF_DIR)/.complete:
	bash scripts/download-model.sh $(REPO) $(HF_DIR)
	@touch $@

convert: $(GGUF_F16)

$(GGUF_F16): $(HF_DIR)/.complete | build
	$(BIN)/transcribe2-convert $(HF_DIR) $@ f16

# f32 / bf16 are converted from the checkpoint, the other types quantized from f16
$(MODELS_DIR)/$(NAME)-f32.gguf: $(HF_DIR)/.complete | build
	$(BIN)/transcribe2-convert $(HF_DIR) $@ f32

$(MODELS_DIR)/$(NAME)-bf16.gguf: $(HF_DIR)/.complete | build
	$(BIN)/transcribe2-convert $(HF_DIR) $@ bf16

$(MODELS_DIR)/$(NAME)-%.gguf: $(GGUF_F16) | build
	$(BIN)/transcribe2-quantize $(GGUF_F16) $@ $*

quantize: $(GGUF)

# ---------------------------------------------------------------------------
# use
# ---------------------------------------------------------------------------
run: build $(GGUF)
	@if [ -z "$(FILE)" ]; then echo "usage: make run FILE=audio.wav [L=en] [ARGS='-wt -osrt']"; exit 1; fi
	$(BIN)/transcribe2-cli -m $(GGUF) $(LANG_ARG) $(CLI_GPU) $(ARGS) "$(FILE)"

stream: build $(GGUF)
	$(BIN)/transcribe2-stream -m $(GGUF) $(LANG_ARG) $(CLI_GPU) $(ARGS) $(if $(FILE),"$(FILE)",)

bench: build $(GGUF)
	@f="$(FILE)"; if [ -z "$$f" ]; then f=$$(ls $(HF_DIR)/tests/audio/*.wav | head -1); fi; \
	echo "$(BIN)/transcribe2-bench -m $(GGUF) -f $$f $(CLI_GPU) $(ARGS)"; \
	$(BIN)/transcribe2-bench -m $(GGUF) -f "$$f" $(CLI_GPU) $(ARGS)

# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------
test: test-unit test-samples

test-unit: build
	cd $(BUILD_DIR) && ctest --output-on-failure -R units

# needs only the Python standard library
test-samples: build $(GGUF)
	$(PYTHON) scripts/run-samples.py -m $(GGUF) --samples $(HF_DIR)/tests --cli $(BIN)/transcribe2-cli \
		--modes verbatim,clean --timestamps boundary --min-match 0.9 $(if $(CLI_GPU),-- $(CLI_GPU),)

# ---------------------------------------------------------------------------
# cleanup
# ---------------------------------------------------------------------------
clean:
	rm -rf $(BUILD_DIR)

distclean: clean
	rm -f $(MODELS_DIR)/*.gguf

FORCE:
