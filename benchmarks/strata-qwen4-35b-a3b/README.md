# Qwen4-35B-A3B + Strata + DFlash-2 on Google Colab (1x T4)

**Result: SUCCESS via prebuilt `Strata` v0.2.44 (`q4_lite` engine 0.1.94 CUDA 13) — `31.84 gen tok/s` (`35.13 total tok/s`, `1.60 s` TTFT) with `Qwen4-35B-A3B-Compact-v3.strata`, `PLE-Q4`, and `DFlash-2` drafting.**

- Engine repo: <https://github.com/Niko1221/Strata> (v0.2.44 / Control 0.1.96 / `q4_lite` engine `0.1.94-linux-x86_64-cuda-cuda13`)
- Model repo: <https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata>
- Inspiration / reference: <https://github.com/shento256/qwen4-35b-8gb-strata-p07> (8 GB RTX 3070 Ti P07 using `AtomicChat/Qwen4-35B-A3B-GGUF` `AD-IQ2` + `DFlash-2`)
- Pack chosen: `Qwen4-35B-A3B-Compact-v3.strata` (15.26 GB) + `Qwen4-35B-A3B-PLE-Q4.gguf` (11.52 GB) + `qwen4-35b-a3b-dflash2.q4_0.pack` (0.79 GB)
- Colab profile: default `colab` CLI profile, `--gpu T4` (1x Tesla T4, `sm_75`)

## Hardware inspected on the Colab VM

| Resource | Value |
|---|---|
| GPU | NVIDIA Tesla T4, 15360 MiB (15.36 GB), compute capability 7.5 (`sm_75`) |
| Driver / CUDA | Driver 580.82.07, CUDA 13.0 |
| CPU | 2 vCPU (1 core, 2 threads), Intel(R) Xeon(R) CPU @ 2.00GHz (AVX-2 / AVX-512) |
| RAM | 12 GiB total (~11 GiB available), 0 B swap |
| Disk | 113 GB overlay, 113 GB free |

## Native Strata support vs. P07 custom pack

Strata v0.2.44 natively supports the `qwen4-35b-a3b` family (`Compact`, `Balanced`, `Ultra` `.strata` builds) and `--drafting dflash2` out of the box, without needing to manually pack `AtomicChat/Qwen4-35B-A3B-GGUF` (`AD-IQ2`) or run `strata_openai_shim.py`.

On the 12 GiB CPU RAM + 15.36 GB VRAM Colab T4 VM:
- **VRAM (`13,689 MiB / 15,360 MiB` peak)**: Holds the native dense trunk (`1,770.66 MiB`), `7,391` hot MoE expert cache slots (`8.45 GiB`), `int8` KV cache (`16K` context), `DFlash-2` `Q4_0` drafter (`634 MiB` + `220.6 MiB` draft head), and CUDA graphs, leaving `1,287 MiB` free.
- **Host RAM (`9.3 GiB / 12 GiB` used, `3.3 GiB` available)**: Holds the mapped BF16 token embedding (`970 MiB`) and a `Q4S` page-locked host RAM tier for `4,649` colder experts (`4.86 GiB`). Strata's memory guard automatically disabled the conversation cache (`conversation cache off: not enough free RAM to park conversations`), avoiding host OOM despite `0 B` swap.
- **Disk I/O**: `Qwen4-35B-A3B-PLE-Q4.gguf` (`11.52 GB`) is streamed from disk via `--ple-io direct` (`~2,242 rows/s`, `~9 MB/s`).

## Exact commands run (1x T4)

```sh
# 1. Install Strata Terminal CLI
curl -fsSL --connect-timeout 15 --max-time 120 \
  https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o /tmp/install.sh && sh /tmp/install.sh

# 2. Download Qwen4-35B-A3B q4_lite CUDA 13 engine (0.1.94, 638 MB), Compact-v3 + PLE-Q4 + DFlash-2, and start server
# Note: port 8081 is used because Colab occupies port 8080.
~/.local/bin/strata launch \
  --model compact \
  --family qwen4-35b-a3b \
  --context 16k \
  --kv int8 \
  --vision off \
  --drafting dflash2 \
  --effort off \
  --ple q4 \
  --tune skip \
  --access local \
  --port 8081 \
  --no-tui \
  --yes
```

Underlying engine command launched by `strata`:
```sh
/root/.local/share/strata/components/shapes/q4_lite/engine/0.1.94-linux-x86_64-cuda-cuda13/strata \
  --serve \
  --pack /root/.local/share/strata/Strata-data/models/qwen4-35b-a3b/main/compact/pack \
  --native /root/.local/share/strata/Strata-data/models/qwen4-35b-a3b/main/compact/Compact.gguf \
  --native-dense-gguf /root/.local/share/strata/Strata-data/models/qwen4-35b-a3b/main/compact/Compact.gguf \
  --ple-gguf /root/.local/share/strata/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-PLE-Q4.gguf \
  --expert-profile /root/.local/share/strata/Strata-data/models/qwen4-35b-a3b/main/compact/profile.bin \
  --ple-io direct --expert-cache auto --kv-grow --prefill 4096 --kv int8 --max-context 16384 \
  --draft dflash2 \
  --draft-model /root/.local/share/strata/Strata-data/dflash2/qwen4-35b-a3b-dflash2.q4_0.pack \
  --draft-fallback none \
  --mtp-draft-vocab /root/.local/share/strata/Strata-data/dflash2/draft_vocab.bin \
  --spec 6 --draft-conf 0.35 --draft-tap block-input --batch 8
```

Benchmarking used streaming `POST http://127.0.0.1:8081/v1/chat/completions` (`model="qwen4-35b-a3b-compact"`, `max_tokens=128`, `temperature=0.0`, `stream_options={"include_usage": true}`) after 1 warmup (`max_tokens=32`), prepending a unique per-request nonce for fresh prefill on each timed run.

## Results (1x Tesla T4, `Compact` + `PLE-Q4` + `DFlash-2`)

- **Model load time**: `121.9 s`
- **Peak VRAM**: `13.689 GB` (`13689 MiB / 15360 MiB`)
- **Averages (3 runs)**: `31.8426 gen tok/s` | `35.1334 total tok/s` | `1.5976 s TTFT`

| Run | Prompt tok | Gen tok | TTFT (s) | Gen tok/s | Total tok/s | Peak VRAM (MiB) | Expert hit rate | DFlash-2 accepted |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 62 | 128 | 3.0110 | 28.7253 | 25.4453 | 13677 | 99.7% | 78 / 110 |
| 2 | 54 | 128 | 0.7735 | 32.0617 | 38.1885 | 13677 | 100.0% | 74 / 122 |
| 3 | 68 | 128 | 1.0083 | 34.7409 | 41.7665 | 13689 | 100.0% | 75 / 167 |
