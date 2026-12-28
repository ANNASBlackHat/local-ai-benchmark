# Neutrino-2 on Google Colab (1x T4) — Fermion & llama.cpp benchmark

**Result: SUCCESS via `fermion-research` 0.3.44 (51.62 gen tok/s with draft-chain speculative decoding; 37.41 gen tok/s without spec); upstream `llama.cpp` b13748 cannot load `shurenberg23/Neutrino-2-GGUF`.**

- Target GGUF repo: <https://huggingface.co/shurenberg23/Neutrino-2-GGUF> (`neutrino-2-packed.gguf` ~4.9 GB, `neutrino-2-draft.gguf` ~234 MB)
- Working runner: `fermion-research==0.3.44` using `FermionResearch/Neutrino-2` + `FermionResearch/Neutrino-2-Draft` (Fermion native `TRTC/QRB8/QRL8` format)
- Colab profile: default `colab` CLI profile, `--gpu T4` (1x Tesla T4, `sm_75`)

## Hardware inspected on the Colab VM

| Resource | Value |
|---|---|
| GPU | NVIDIA Tesla T4, 15360 MiB (14910 MiB free), compute capability 7.5 (`sm_75`) |
| Driver | 580.82.07 |
| CPU | 2 vCPU, Intel(R) Xeon(R) CPU @ 2.00GHz |
| RAM | 12 GiB total (~11 GiB available), no swap |
| Disk | 113 GB overlay, 99 GB free |
| OS / Python | Ubuntu 24.04.5 LTS, Python 3.13.18 |

## Upstream `llama.cpp` compatibility check (failed)

Tested prebuilt `llama.cpp` `b13748` (`version: 1.2.0-dev`, commit `b95d4dc4c`, `ubuntu-cuda-12.8-x64`) against the downloaded files from `shurenberg23/Neutrino-2-GGUF`:

- `neutrino-2-packed.gguf` (`llama-cli` / `llama-server -ngl 99 -c 4096 --flash-attn on`):
  ```
  E llama_model_load: error loading model: check_tensor_dims: tensor 'output.weight' not found
  ```
- `neutrino-2-packed.gguf` + `neutrino-2-draft.gguf` (`--model-draft`):
  ```
  I spec common_specu: auto-detected speculative type 'draft-dflash' from the draft model metadata
  E llama_model_load: error loading model: check_tensor_dims: tensor 'output.weight' not found
  ```
- `neutrino-2-draft.gguf` alone:
  ```
  E llama_model_load: error loading model: check_tensor_dims: tensor 'blk.0.ctx_mix.weight' has wrong shape; expected      4, got   2304,      4,      1,      1
  ```

Passing `neutrino-2-packed.gguf` directly to `fermion serve --allow-legacy-gguf` also fails:
```
/content/models/neutrino-2-packed.gguf: unknown magic b'GGUF' (want TRTC/QRB8/QRL8)
```

## Exact commands run (`fermion-research` on 1x T4)

```sh
pip install -U fermion-research
# Installed fermion-research==0.3.44; works on T4 (sm_75) without requiring sm_80+

# Speculative decoding (default draft-chain):
fermion serve neutrino-2 --host 127.0.0.1 --port 8092 --parallel 1 --temperature 0.0 --ctx 32k --effort medium

# Baseline without speculative decoding:
fermion serve neutrino-2 --host 127.0.0.1 --port 8091 --parallel 1 --temperature 0.0 --ctx 32k --effort medium --no-spec
```

Benchmarking used streaming `POST /v1/chat/completions` (`max_tokens=128`, `temperature=0`, `seed=42`) after 1 warmup (32 tokens), appending a unique per-request nonce so `cached_prompt_tokens=0` (fresh prefill on every timed run).

## Results (1x Tesla T4)

### 1. With draft-chain speculative decoding (default)

- **Load time**: `19.125 s`
- **Peak VRAM**: `7.544 GiB`
- **Averages (3 runs)**: `51.6216 gen tok/s` | `71.5313 total tok/s` | `0.3682 s TTFT`

| Run | Prompt tok | Gen tok | TTFT (s) | Gen tok/s | Total tok/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 74 | 128 | 0.3552 | 50.4851 | 70.3496 |
| 2 | 75 | 128 | 0.3540 | 52.5815 | 73.3006 |
| 3 | 74 | 128 | 0.3954 | 51.7983 | 70.9436 |

### 2. Without speculative decoding (`--no-spec`)

- **Load time**: `23.640 s`
- **Peak VRAM**: `6.896 GiB`
- **Averages (3 runs)**: `37.4077 gen tok/s` | `54.1959 total tok/s` | `0.3195 s TTFT`

| Run | Prompt tok | Gen tok | TTFT (s) | Gen tok/s | Total tok/s |
|---:|---:|---:|---:|---:|
| 1 | 74 | 128 | 0.3164 | 37.4824 | 54.5247 |
| 2 | 73 | 128 | 0.3166 | 37.4605 | 54.2132 |
| 3 | 73 | 128 | 0.3254 | 37.2801 | 53.8498 |

Draft-chain speculative decoding yields a **+38.0% decode speedup** (`51.62` vs `37.41 gen tok/s`) for `+0.65 GiB` VRAM overhead (`7.544` vs `6.896 GiB`, well within the T4's 15.36 GB VRAM).
