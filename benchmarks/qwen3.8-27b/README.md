# Qwen 3.8 27B on Google Colab (1x T4) — llama.cpp benchmark

**Result: SUCCESS — Qwen3.8-27B (Q4_K_M, 15.43 GiB) runs on a single Colab Tesla T4 (15.36 GB VRAM, 12 GiB RAM) with full `-ngl 64` offload at 2048 context, averaging ~5.26 decode tok/s (8.19 total tok/s, 1.36 s TTFT).**

- Upstream repo: <https://github.com/prithwiraj84/Qwen-3.8-27B-Kaggle-2xT4-Continue-extension> (`qwen3.8-27b-kaggle-2xT4-continue.ipynb`)
- Model: `unsloth/Qwen3.8-27B-GGUF` → `Qwen3.8-27B-UD-Q4_K_M.gguf` (15.43 GiB; the repo's `QUANT="Q4_K_M"` selects this file)
- Engine: `llama.cpp` `llama-server` build **b13748** (`version: 1.2.0-dev`, commit `b95d4dc4c`), prebuilt `llama-b13748-bin-ubuntu-cuda-12.8-x64.tar.gz` + `cudart-llama-b13748-bin-ubuntu-cuda-12.8-x64.tar.gz`
- Colab profile: default `colab` CLI profile, `--gpu T4` (1x T4 allocated). A100/L4/etc. were not requested because the task targets 1x T4; prior profile attempts in this workspace showed those accelerators are quota-blocked on all three profiles anyway.

## Hardware inspected on the Colab VM

| Resource | Value |
|---|---|
| GPU | NVIDIA Tesla T4, 15360 MiB, compute capability 7.5 (`sm_75`) |
| Driver / CUDA | 580.82.07 / CUDA 13.0 (`nvcc` V13.0.88), prebuilt binary linked against cudart 12.8 |
| CPU | 2 vCPU, Intel Xeon @ 2.00 GHz |
| RAM | 12 GiB total (~11 GiB available), no swap |
| Disk | 113 GB overlay, 113 GB free |
| OS / Python | Ubuntu 24.04, Python 3.13.18, cmake 3.31.10 |

## Exact commands run

Provision and inspect:

```sh
colab new -s qwen38-27b --gpu T4
colab exec -s qwen38-27b --timeout 0 -f inspect_vm.py   # nvidia-smi, free -h, df -h, lscpu
```

Install llama.cpp (prebuilt CUDA 12.8 binary; avoids the 30–45 min source build on 2 vCPUs):

```sh
mkdir -p /content/llama /content/models
curl -L --fail -o /content/llama/llama-b13748-cuda12.8.tar.gz \
  https://github.com/ggml-org/llama.cpp/releases/download/b13748/llama-b13748-bin-ubuntu-cuda-12.8-x64.tar.gz
tar -xzf /content/llama/llama-b13748-cuda12.8.tar.gz -C /content/llama/bin

curl -L --fail -o /content/llama/cudart-b13748-cuda12.8.tar.gz \
  https://github.com/ggml-org/llama.cpp/releases/download/b13748/cudart-llama-b13748-bin-ubuntu-cuda-12.8-x64.tar.gz
tar -xzf /content/llama/cudart-b13748-cuda12.8.tar.gz -C /content/llama/bin
# the cudart tarball unpacks into its own subdir; copy the .so files next to llama-server
BIN=/content/llama/bin/llama-b13748
cp /content/llama/bin/cudart-*/lib*.so.12 "$BIN"/

LD_LIBRARY_PATH=$BIN $BIN/llama-server --list-devices
# Available devices:
#   CUDA0: Tesla T4 (14912 MiB, 14807 MiB free)
```

Download model:

```sh
curl -L --fail -o /content/models/Qwen3.8-27B-UD-Q4_K_M.gguf \
  https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-UD-Q4_K_M.gguf
# 15.43 GiB, downloaded in 190 s
```

Launch server (upstream flags adapted from 2x T4 to 1x T4; port 8090 because Colab infra binds 8080):

```sh
LD_LIBRARY_PATH=$BIN $BIN/llama-server \
  -m /content/models/Qwen3.8-27B-UD-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8090 \
  -ngl 64 -c 2048 --parallel 1 -b 2048 -ub 512 \
  --flash-attn on \
  --cache-type-k q4_0 --cache-type-v q4_0 \
  --jinja --alias qwen3.8-27b --no-warmup --metrics
```

Cleanup:

```sh
colab stop -s qwen38-27b
colab sessions   # -> No active sessions found on server.
```

## Why it fits on 1x T4

The model file is 15.43 GiB (15,800 MiB), larger than the T4's 15,360 MiB VRAM, but:

- `-ngl 64` offloads all 64 decoder layers; llama.cpp ignores the unused `blk.64.*` MTP-head tensors in the file and keeps a small remainder on the host via mmap.
- With `-c 2048` and **q4_0 KV cache** + Flash Attention, the KV/compute overhead is small.
- Measured peak VRAM was **14843 MiB (14.495 GiB)** — about 517 MiB of headroom, no OOM and no CPU fallback warnings.

The upstream Kaggle notebook used `-ngl 999`, `-c 131072`, `q4_0` KV, and MTP speculative decoding (`--spec-type draft-mtp --spec-draft-n-max 2`) on 2x T4 (~30 GB total). On a single T4 we reduced context to 2048, set `-ngl 64`, and did **not** enable MTP speculative decoding (baseline decode numbers below). The upstream source-build flags, if a prebuilt binary is unavailable, are: `cmake -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA_F16=ON -DCUDAToolkit_ROOT=/usr/local/cuda -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF`, then `cmake --build build --target llama-server -j$(nproc)`.

## Measurement method

- One fresh server start measured `load_time_s` = Popen → `/health` = 200 (65.097 s, reading 15.43 GiB via mmap from Colab disk).
- Explicit 32-token warmup request (first request after `--no-warmup`; note the very first request after process start also triggers CUDA/PTX kernel warm-up, so warmup is required).
- Then **3 timed streaming runs** against `POST /v1/chat/completions` with:
  `messages=[user: "Explain in detail how a modern GPU executes a matrix multiplication, covering memory hierarchy, tiling, and tensor cores. Be thorough and precise."]`, `max_tokens=128`, `temperature=0`, `seed=42`, `stream=true`, `stream_options.include_usage=true`, and `cache_prompt=false` (forces fresh prompt eval each run).
- Metrics:
  - `ttft_s` = request start → first streamed token delta (thinking/reasoning deltas counted, thinking mode left at model default).
  - `gen_tok_per_s` = `(completion_tokens - 1) / (last_token_time - first_token_time)` (decode phase only).
  - `total_tok_per_s` = `(prompt_tokens + completion_tokens) / total_request_time`.
  - `peak_vram_gb` = max `nvidia-smi --query-gpu=memory.used` sampled at 5 Hz during load and runs (MiB/1024).

Deterministic prompt token count: 81 prompt tokens; 128 completion tokens per run.

## Measured results (1x Tesla T4, `-ngl 64`, `-c 2048`, q4_0 KV, FA on)

| Run | Prompt tok | Gen tok | Load (s) | TTFT (s) | Decode tok/s | Total tok/s | Peak VRAM (GiB) |
|---|---|---|---|---|---|---|---|
| 1 | 81 | 128 | 65.097 | 1.2553 | 5.2771 | 8.2535 | 14.495 |
| 2 | 81 | 128 | 65.097 | 1.4504 | 5.1169 | 7.9553 | 14.495 |
| 3 | 81 | 128 | 65.097 | 1.3696 | 5.3710 | 8.3546 | 14.495 |
| **Avg** | | | **65.1 s** | **1.36 s** | **5.26 tok/s** | **8.19 tok/s** | **14.50 GiB peak** |

Server-side `print_timing` confirms the streaming numbers: prompt eval ≈ 60 tok/s for the 81-token prompt (TTFT ≈ 1.25–1.45 s), decode eval ≈ 5.12–5.37 tok/s, GPU utilization observed ~45–65%, SM clocks 750–1200 MHz.

## Caveats

- Prebuilt CUDA 12.8 `libggml-cuda.so` works on the T4 driver 580.82.07 (first request after launch pays a one-time kernel warm-up; the 32-token warmup absorbs it).
- `-ngl 64` at `-c 2048` leaves ~0.5 GiB VRAM; larger context (4096+, f16 KV) or MTP was not tested and would likely require lowering `-ngl` or KV quantization.
- This is slower than the repo's reported 2x T4 agent setting, as expected for 1x T4, reduced context, and no MTP speculative decoding.
- Session cleaned up: `colab stop -s qwen38-27b` followed by `colab sessions` reporting no active sessions.
