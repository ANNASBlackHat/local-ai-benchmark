# Muse-Glimmer-1.5-30B (Ora-2.5bpw + DFlash-2) on Google Colab (1x T4) — llama.cpp benchmark

**Result: SUCCESS — `oracomputing` `Ora-2.5bpw` + `DFlash-2` drafter runs on a single Colab Tesla T4 (15.36 GB VRAM, 12 GiB RAM) at `10.27 gen tok/s` (`22.28 total tok/s`, `1.41 s` TTFT, `10.41 GiB` peak VRAM) and scores `7/7` on the deterministic eval suite (`290.3 s` total wall).**

- Recipe / reference repo: <https://github.com/VibeCodyH/glimmer15-16gb-mac> (`README.md`, `bench_llamacpp.py`, `build-llamacpp.sh`, `serve.sh`)
- Model repo: <https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF>
  - `Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf` — 8,878,616,000 bytes (8.88 GB / 8.27 GiB), 2.55 bpw
  - `Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf` — 10,740,545,472 bytes (10.74 GB / 10.00 GiB), 3.08 bpw
  - `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` — 1,883,980,192 bytes (1.88 GB / 1.75 GiB), Meta DFlash-2 drafter
- Engine: `llama.cpp` `llama-server` build **b13795** (`version: 1.2.0-dev`, commit `b20d25c00`), prebuilt `llama-b13795-bin-ubuntu-cuda-12.8-x64.tar.gz` + `cudart-llama-b13795-bin-ubuntu-cuda-12.8-x64.tar.gz`. Newer than the `b13748` used for `qwen3.8-27b`; Ora's model card says it was tested with llama.cpp v1.2.0 and DFlash-2 drafting is supported (`--spec-type draft-dflash`).
- Colab profile: default `colab` CLI profile, `--gpu T4` (1x Tesla T4, `sm_75`)

## Hardware inspected on the Colab VM

| Resource | Value |
|---|---|
| GPU | NVIDIA Tesla T4, 15360 MiB, compute capability 7.5 (`sm_75`) |
| Driver / CUDA | 580.82.07 / CUDA 13.0 (`nvcc` V13.0.88); prebuilt llama.cpp binary linked against CUDA 12.8 runtime |
| CPU | 2 vCPU, Intel Xeon @ 2.00 GHz |
| RAM | 12 GiB total (~11 GiB available), no swap |
| Disk | 113 GB overlay, 113 GB free |
| OS / Python | Ubuntu 24.04, Python 3.13.18 |

## Exact commands run

Provision and inspect:

```sh
colab new -s glimmer15 --gpu T4
```

Install llama.cpp CUDA 12.8 prebuilt and download weights:

```sh
mkdir -p /content/llama/bin /content/models

# llama.cpp b13795 prebuilt + cudart
curl -L --fail -o /content/llama/llama.tar.gz \
  https://github.com/ggml-org/llama.cpp/releases/download/b13795/llama-b13795-bin-ubuntu-cuda-12.8-x64.tar.gz
curl -L --fail -o /content/llama/cudart.tar.gz \
  https://github.com/ggml-org/llama.cpp/releases/download/b13795/cudart-llama-b13795-bin-ubuntu-cuda-12.8-x64.tar.gz
tar -xzf /content/llama/llama.tar.gz -C /content/llama/bin
tar -xzf /content/llama/cudart.tar.gz -C /content/llama/bin
cp /content/llama/bin/cudart-llama-b13795*/lib*.so.12 /content/llama/bin/llama-b13795/

# List devices (run from the binary directory; do not override LD_LIBRARY_PATH,
# which would hide Colab's /usr/lib64-nvidia/libcuda.so.1)
cd /content/llama/bin/llama-b13795
./llama-server --version   # version: 1.2.0-dev (build 13795, commit b20d25c00)
./llama-server --list-devices
# Available devices:
#   CUDA0: Tesla T4 (14912 MiB, 14807 MiB free)

# Weights (HF repo oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF)
HF=https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF/resolve/main
curl -L --fail -o /content/models/Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf \
  $HF/Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf
curl -L --fail -o /content/models/Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf \
  $HF/Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf
curl -L --fail -o /content/models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  $HF/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
```

Launch server (primary config: `Ora-2.5bpw` + DFlash-2, port 8081):

```sh
cd /content/llama/bin/llama-b13795
./llama-server \
  -m /content/models/Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf \
  --alias muse-glimmer-1.5-30b \
  --host 127.0.0.1 --port 8081 \
  -ngl 999 -c 12288 -fa on \
  -ctk q8_0 -ctv q8_0 \
  --parallel 1 -b 512 -ub 256 \
  --jinja --reasoning-effort low \
  --temp 1.0 --top-p 0.95 --top-k 64 \
  --fit off --no-warmup \
  --spec-type draft-dflash --spec-draft-n-max 4 \
  -md /content/models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf -ngld 999
```

Run the 7-task eval suite against the warmed server:

```sh
PYTHONPATH=/content python3 /content/run_eval.py \
  --base-url http://127.0.0.1:8081/v1 \
  --model muse-glimmer-1.5-30b \
  --output /content/eval_glimmer15.json \
  --timeout 180
```

Cleanup:

```sh
colab stop -s glimmer15
colab sessions   # -> No active sessions found on server.
```

## Measurement method

- `load_time_s` = Popen -> `GET /health` = 200. The **first-ever** server start on a fresh VM paid a one-time CUDA PTX/kernel JIT compile (cold load 228.3 s, first warmup request 189.4 s TTFT). After that cache was populated, the reported warm-cache load was 50.675 s.
- One explicit 32-token warmup request after `--no-warmup`.
- Then **3 timed streaming runs** against `POST /v1/chat/completions` with:
  `messages=[user: "Explain in detail how a modern GPU executes a matrix multiplication, covering memory hierarchy, tiling, and tensor cores. Be thorough and precise."]`, `max_tokens=128`, `temperature=0`, `seed=42`, `stream=true`, `stream_options.include_usage=true`, `cache_prompt=false`, `chat_template_kwargs.reasoning_effort="low"` (179 prompt tokens, 128 completion tokens per run).
- `ttft_s` = request start -> first streamed content/reasoning delta.
- `gen_tok_per_s` = `(completion_tokens - 1) / (last_token_time - first_token_time)` (decode phase only).
- `total_tok_per_s` = `(prompt_tokens + completion_tokens) / total_request_time`.
- `peak_vram_gb` = max `nvidia-smi --query-gpu=memory.used` sampled at 5 Hz during load and runs (`MiB / 1024`).

## Measured results — primary config (`Ora-2.5bpw` + DFlash-2)

| Run | Prompt tok | Gen tok | Load (s) | TTFT (s) | Decode tok/s | Total tok/s | Peak VRAM (GiB) |
|---|---|---|---|---|---|---|---|
| 1 | 179 | 128 | 50.675 | 1.3764 | 10.6073 | 22.9967 | 10.409 |
| 2 | 179 | 128 | 50.675 | 1.3970 | 10.2899 | 22.3429 | 10.409 |
| 3 | 179 | 128 | 50.675 | 1.4628 | 9.9021 | 21.4856 | 10.409 |
| **Avg** | | | **50.7 s** | **1.412 s** | **10.266 tok/s** | **22.275 tok/s** | **10.41 GiB peak** |

Server `timings` per run confirmed 128 predicted tokens in 12.19 / 12.56 / 13.06 s and DFlash acceptance of 70/219 drafted tokens per run.

## All four configurations compared (same 1x T4, `-c 12288`, q8_0 KV, FA on)

| Config | Gen tok/s | Total tok/s | TTFT (s) | Load (s) | Peak VRAM (GiB) | Status |
|---|---:|---:|---:|---:|---:|---|
| `Ora-2.5bpw` solo | 7.94 | 17.39 | 1.654 | 41.313 | 8.368 | fits easily |
| **`Ora-2.5bpw` + DFlash-2 (primary)** | **10.27** | **22.28** | **1.412** | **50.675** | **10.409** | **fits, +29% decode** |
| `Ora-3.1bpw` solo | 7.26 | 16.13 | 1.531 | 49.164 | 9.841 | fits easily |
| `Ora-3.1bpw` + DFlash-2 | 9.14 | 20.11 | 1.375 | 58.845 | 11.88 | fits, +26% decode |

`Ora-3.1bpw` + DFlash-2 also fits on the T4 without OOM (11.88 GiB peak, ~3.5 GiB headroom) and has the higher upstream accuracy card (100.1% vs 98.9% retention), but `Ora-2.5bpw` + DFlash-2 is the faster decode configuration on the T4 and leaves more VRAM headroom, so it is the recorded/evalled primary config.

## 7-task eval suite results (primary config)

`eval.json` summary: **7/7 passed**, `total_wall_time_s = 290.315`, `avg_wall_time_s = 41.474`, `avg_gen_tok_per_s = 17.833`, `avg_ttft_s = 7.173`, `needle_8k_ttft_s = 38.300`.

| Task | Result | Wall (s) | TTFT (s) | Prompt tok | Completion tok | Gen tok/s |
|---|---|---:|---:|---:|---:|---:|
| `bugfix_1` | PASS | 27.404 | 2.280 | 515 | 457 | 18.19 |
| `bugfix_2` | PASS | 64.004 | 3.097 | 735 | 1022 | 16.78 |
| `json_1` | PASS | 12.312 | 2.022 | 446 | 203 | 19.73 |
| `json_2` | PASS | 11.485 | 1.465 | 323 | 200 | 19.96 |
| `needle_8k` | PASS | 43.241 | 38.300 | 9863 | 87 | 17.61 |
| `multiturn_2` | PASS | 121.130 | 1.596 | 1226 | 1610 | 13.84 |
| `format_strict` | PASS | 10.739 | 1.450 | 294 | 174 | 18.73 |

Eval generation throughput (~17.8 tok/s) is higher than the single 128-token benchmark prompt because DFlash acceptance is much higher on code/JSON output.

## Caveats

- Server-level `--reasoning-effort low` was set (recommended by Ora's model card for IFEval/MBPP-style tasks) and request-level `chat_template_kwargs: {"reasoning_effort": "low"}` was used for benchmark requests. Token budget and throughput include any reasoning tokens emitted.
- Context was set to `12288` (fits the 8K-token needle task plus max output); `65536` is not needed and would consume extra KV/compute margin.
- Prebuilt CUDA 12.8 binary runs cleanly on the T4's 580.82.07 driver, but the first server process on a fresh VM incurs a multi-minute PTX/JIT compile; subsequent starts use the on-disk CUDA cache.
- Session cleaned up: `colab stop -s glimmer15` followed by `colab sessions` reporting no active sessions.
