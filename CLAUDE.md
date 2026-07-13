# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Qwen3-ASR is a speech recognition package supporting language identification and ASR for 52 languages/dialects, plus a forced-alignment model. It provides two inference backends: **transformers** and **vLLM**.

## Setup & Installation

```bash
# Create environment
conda create -n qwen3-asr python=3.12 -y && conda activate qwen3-asr

# Install from source (editable, transformers backend)
pip install -e .

# With vLLM backend
pip install -e ".[vllm]"

# Optional: FlashAttention 2 (requires compatible GPU, bfloat16/float16)
pip install -U flash-attn --no-build-isolation
```

Model weights are downloaded automatically on first use. To pre-download locally:
```bash
bash install.sh  # downloads via ModelScope
```

## Running

```bash
# Quick test (transcribes a sample audio)
./test.py

# CLI entrypoints (installed via pyproject.toml [project.scripts])
qwen-asr-demo              # Gradio web UI demo
qwen-asr-demo-streaming    # Streaming demo
qwen-asr-serve             # Flask serving endpoint
```

## Fine-tuning

```bash
# Single GPU
python finetuning/qwen3_asr_sft.py \
  --model_path Qwen/Qwen3-ASR-1.7B \
  --train_file ./train.jsonl \
  --output_dir ./output \
  --batch_size 32 --grad_acc 4 --lr 2e-5 --epochs 1

# Multi-GPU
torchrun --nproc_per_node=2 finetuning/qwen3_asr_sft.py [same args]
```

Training data is JSONL with `{"audio": "/path/to.wav", "text": "language English<asr_text>transcript"}`.

## Architecture

```
qwen_asr/
├── __init__.py                  # Public API: Qwen3ASRModel, Qwen3ForcedAligner, parse_asr_output
├── __main__.py                  # Package entrypoint (prints CLI usage)
├── inference/
│   ├── qwen3_asr.py             # Qwen3ASRModel - unified wrapper for both backends
│   │                            #   .from_pretrained() → transformers backend
│   │                            #   .LLM() → vLLM backend
│   │                            #   .transcribe() → returns List[ASRTranscription]
│   │                            #   .transcribe_streaming() → streaming state machine
│   ├── qwen3_forced_aligner.py  # Qwen3ForcedAligner - timestamp alignment
│   └── utils.py                 # Audio loading, chunking, language normalization, output parsing
├── core/
│   ├── transformers_backend/    # HuggingFace model implementation
│   │   ├── configuration_qwen3_asr.py
│   │   ├── modeling_qwen3_asr.py
│   │   └── processing_qwen3_asr.py
│   └── vllm_backend/           # vLLM model registration
│       └── qwen3_asr.py
└── cli/
    ├── demo.py                  # Gradio UI
    ├── demo_streaming.py        # Streaming Gradio UI
    └── serve.py                 # Flask API server
```

**Key data flow:** Audio input (path/URL/base64/ndarray) → `normalize_audios()` → chunked at 16kHz → processor builds prompt with chat template → model generates tokens → `parse_asr_output()` extracts language + text → `ASRTranscription` dataclass returned.

**ASRTranscription fields:** `.language` (detected language string), `.text` (transcribed text), `.time_stamps` (optional, from ForcedAligner).

## Key Constants (in `qwen_asr/inference/utils.py`)

- `SAMPLE_RATE = 16000`
- `MAX_ASR_INPUT_SECONDS = 1200` (20 min max per audio)
- `MAX_FORCE_ALIGN_INPUT_SECONDS = 180` (3 min for forced aligner)
- `SUPPORTED_LANGUAGES` — list of 52 language/dialect names

## Available Models

- `Qwen/Qwen3-ASR-1.7B` — full-size, state-of-the-art accuracy
- `Qwen/Qwen3-ASR-0.6B` — smaller, faster, accuracy-efficiency trade-off
- `Qwen/Qwen3-ForcedAligner-0.6B` — non-autoregressive timestamp alignment (11 languages)

Local model directories: `./Qwen3-ASR-1.7B/`, `./Qwen3-ASR-0.6B/`, `./Qwen3-ForcedAligner-0.6B/`

## Dependencies

Key pinned versions (from pyproject.toml): `transformers==4.57.6`, `accelerate==1.12.0`, `nagisa==0.2.11`, `soynlp==0.0.493`. vLLM optional: `vllm==0.14.0`.
