# Inkling-2-Mini on Google Colab (1x T4) — Strata Engine Benchmark

**Result: SUCCESS via prebuilt `Strata` v0.2.44 (`strata-inkling` 0.1.83 CUDA 13) — `44.37 gen tok/s` (`56.79 total tok/s`, `0.653 s` TTFT) with `Inkling-2-Mini-SQ-10.strata` and DFlash 2 drafting.**

- Engine repo: <https://github.com/Niko1221/Strata> (v0.2.44 / Control 0.1.96 / `strata-inkling` 0.1.83 `linux-x86_64-cuda-cuda13`)
- Model repo: <https://huggingface.co/strata-engine/Inkling-2-Mini-Strata>
- Pack chosen: `Inkling-2-Mini-SQ-10.strata` (10.47 GB) — fits 100% of all 3,072 MoE experts in T4 VRAM (`0` host offload), leaving headroom for FP8 KV cache (128K max context) and the DFlash 2 drafter (`540 MiB`). `SQ-15` (14.35 GB) and `SQ-20` (19.35 GB) exceed or crowd 15.36 GB VRAM alongside KV cache and drafter on a 12 GiB CPU RAM VM.
- Colab profile: default `colab` CLI profile, `--gpu T4` (1x Tesla T4, `sm_75`)

## Hardware inspected on the Colab VM

| Resource | Value |
|---|---|
| GPU | NVIDIA Tesla T4, 15360 MiB, compute capability 7.5 (`sm_75`) |
| Driver / CUDA | Driver 580.82.07, CUDA 13.0 (`nvcc` V13.0.88) |
| CPU | 2 vCPU, Intel(R) Xeon(R) CPU @ 2.00GHz |
| RAM | 12 GiB total (~11 GiB available), no swap |
| Disk | 113 GB overlay, 113 GB free |

## Exact commands run (1x T4)

```sh
# 1. Install Strata Terminal CLI (automatically detects NVIDIA Tesla T4, linux-x86_64)
curl -fsSL --connect-timeout 15 --max-time 120 \
  https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o /tmp/install.sh && sh /tmp/install.sh

# 2. Download Inkling-2-Mini CUDA 13 engine (0.1.83, 467 MB) + SQ-10 pack (10.5 GB) and start server
# Note: port 8081 is used because Colab occupies port 8080.
~/.local/bin/strata launch \
  --model sq-10 \
  --family inkling-2-mini \
  --context 128k \
  --vision off \
  --tune skip \
  --access local \
  --port 8081 \
  --no-tui \
  --yes
```

`strata launch` automatically fetched `strata-inkling` `0.1.83-linux-x86_64-cuda-cuda13` and `Inkling-2-Mini-SQ-10.strata` + `dflash2.safetensors`, verified signatures/checksums, and ran a one-time DFlash 2 drafting probe on the T4 (`1.68x` speedup over `22 tok/s` plain decoding).

Engine log (`sq-10-128k.engine.log`) load breakdown:
- Trunk: `1.87 GB` (`6.97 s`)
- Experts: `3072 VRAM / 0 host` (`31.09 s`)
- DFlash 2 drafter: `540 MiB` GPU memory (`2.29 s`)
- Total engine model load time: `40.35 s` (initial `strata launch` including the one-time drafting probe took `214.904 s`)

Benchmarking used streaming `POST http://127.0.0.1:8081/v1/chat/completions` (`model="inkling-2-mini-sq-10"`, `max_tokens=128`, `temperature=0.0`, `stream_options={"include_usage": true}`) after 1 warmup (32 tokens), appending a unique per-request nonce for fresh prefill on each timed run.

## Results (1x Tesla T4, `SQ-10` + DFlash 2)

- **Model load time**: `40.35 s`
- **Peak VRAM**: `12.343 GB` (`12343 MiB / 15360 MiB`)
- **Averages (3 runs)**: `44.3719 gen tok/s` | `56.7930 total tok/s` | `0.6534 s TTFT`

| Run | Prompt tok | Gen tok | TTFT (s) | Gen tok/s | Total tok/s | Peak VRAM (MiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 71 | 128 | 0.6503 | 44.8163 | 57.1166 | 12331 |
| 2 | 72 | 128 | 0.6590 | 43.5339 | 55.9236 | 12343 |
| 3 | 72 | 128 | 0.6510 | 44.7656 | 57.3389 | 12343 |
