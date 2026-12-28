# vramknit

> **Stop guessing whether a local LLM will OOM before downloading 40 GB of weights — pure-Go GGUF v2/v3 binary header parser, exact GQA KV-cache VRAM calculator, GPU bandwidth decode tok/s estimator, and copy-paste `llama-server` / `vLLM` / `Ollama` flag tuner.**

Running local LLMs (`Qwen2.5-32B`, `Llama-3.3-70B`, `DeepSeek-R1-70B`, `Gemma-3-27B`) frequently blows past GPU VRAM because of **KV-cache explosion** across long context windows (`16K`–`128K`) and concurrent slots (`-np` / `--max-num-seqs`).

**`vramknit`** is a zero-dependency Go 1.22+ CLI that either parses a real local `.gguf` binary header in milliseconds (without loading weights) or uses 14 built-in model + 14 GPU / Apple Silicon Unified Memory presets to compute exact weights + GQA KV-cache + CUDA buffer, GPU layer offload (`-ngl`), max safe context, estimated decode speed, and ready-to-run launch commands.

## Install

```bash
go install github.com/zhaizhoux/vramknit/cmd/vramknit@latest
```

Or build from source:

```bash
git clone https://github.com/zhaizhoux/vramknit.git
cd vramknit
go build -o vramknit ./cmd/vramknit
```

## Quick Start

Run the built-in 100% offline 3-hardware scenario demo:

```bash
vramknit demo
```

Real output (excerpt):

```text
vramknit — Local LLM VRAM, GQA KV-Cache & Runtime Tuner
============================================================
Model          : qwen2.5-coder-32b (64 layers, 40 Q-heads, 8 KV-heads, dim=128)
Config         : quant=Q4_K_M | kv=Q8_0 | ctx=16384 | slots=1
Hardware       : 1x RTX 4090 24GB (24.0 GB total, 22.6 GB usable)
Fit Verdict    : FULL_GPU  (GPU layers: 64/64 | Est. decode: 38.1 tok/s)

Memory Breakdown
------------------------------------------------------------
  Model Weights    :  18.52 GB
  GQA KV-Cache     :   2.13 GB
  CUDA/Act Buffer  :   1.36 GB
  Total Required   :  22.00 GB  (Headroom: +0.56 GB | Max safe ctx: 20702)

Copy-Paste Launch Commands
------------------------------------------------------------
  llama.cpp : llama-server -m qwen2.5-coder-32b-Q4_K_M.gguf -c 16384 -np 1 -ngl 64 -ctk q8_0 -ctv q8_0 --flash-attn
  vLLM      : vllm serve qwen2.5-coder-32b --tensor-parallel-size 1 --max-model-len 16384 --max-num-seqs 1 --gpu-memory-utilization 0.92 --kv-cache-dtype fp8
  Ollama    : FROM qwen2.5-coder-32b ; PARAMETER num_ctx 16384 ; PARAMETER num_gpu 64
```

## Common Workflows

```bash
# Plan from built-in presets
vramknit plan --model qwen2.5-coder-32b --quant Q4_K_M --kv-quant Q8_0 --ctx 16384 --gpu rtx-4090

# Inspect a real local GGUF v2/v3 file header directly (reads only metadata KB, never weights)
vramknit plan --gguf ./Qwen2.5-32B-Q4_K_M.gguf --ctx 32768 --concurrency 2 --gpu rtx-5090

# Multi-GPU datacenter planning
vramknit plan --model deepseek-r1-70b --quant FP8 --kv-quant FP8 --ctx 32768 --concurrency 4 --gpu h100-80g --gpus 2
```

## Architecture

```text
vramknit/
├── cmd/vramknit/          # CLI entrypoint (plan, list, demo, version)
├── internal/vram/
│   ├── gguf.go            # Pure-Go GGUF v2/v3 binary header metadata parser
│   ├── calc.go            # GQA KV-cache math, 14 models, 14 GPUs, tok/s estimator & command generator
│   ├── render.go          # Terminal summary & JSON renderers
│   └── vram_test.go       # Unit tests including real binary GGUF v3 header verification
└── scripts/smoke.sh       # End-to-end compiled binary verification
```

## License

MIT — see [LICENSE](LICENSE).
