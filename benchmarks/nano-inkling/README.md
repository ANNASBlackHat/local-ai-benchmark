# nano-inkling on Google Colab — benchmark result

**Status: FAILED to run inference on the only available Colab GPU (Tesla T4, sm_75). No tokens/sec were measured.**

Repo: <https://github.com/brillard1/nano-inkling> @ `b1e09660248634bd902e74192e5a97482ec736f7`
Model: `thinkingmachines/Inkling-2-Mini` + `intuit/Inkling-2-Mini-dspark` (20 GB total)

## GPU allocation attempts

| Profile | A100 | L4 | G4 | H100 | T4 |
|---|---|---|---|---|---|
| `colab` (default) | rejected (no quota/entitlement) | rejected | rejected | rejected | **allocated** |
| `colab-uniqlocal` | rejected | rejected | rejected | rejected | not tried |
| `colab-onepercent` | rejected | rejected | rejected | rejected | not tried |

Only a **Tesla T4** could be provisioned (default profile). No profile had quota/entitlement for A100, L4, G4 or H100.

## T4 environment

- GPU: NVIDIA Tesla T4, 15.36 GB VRAM, **compute capability 7.5 (sm_75, Turing)**
- Driver 580.82.07 / CUDA 13.0 / nvcc 13.0 (V13.0.88)
- 12 GB RAM, 113 GB disk, Ubuntu 24.04.5 LTS, Python 3.13.18
- torch 2.14.1+cu130, triton 3.8.0, transformers 5.27.1

## Exact commands run

```sh
# provisioning attempts (A100/L4 rejected on all profiles; T4 succeeded on default)
colab new -s nano-inkling --gpu A100
colab new -s nano-inkling --gpu L4
colab new -s nano-inkling --gpu T4
colab-uniqlocal new -s nano-inkling --gpu A100   # + L4, G4, H100
colab-onepercent new -s nano-inkling --gpu A100  # + L4, G4, H100

# on the Colab VM (via `colab exec -s nano-inkling --timeout 0 -f <script>`)
git clone https://github.com/brillard1/nano-inkling /content/nano-inkling
cd /content/nano-inkling && pip install -e . --extra-index-url https://download.pytorch.org/whl/cu126
nano-inkling --help
nano-inkling download

# cleanup
colab stop -s nano-inkling
colab sessions
```

Install succeeded in 21.1 s (`nano-inkling 0.1.0`, `huggingface_hub 2.7.0`, `transformers 5.27.1`).
`nano-inkling download` succeeded and fetched the ~20 GB checkpoint + drafter into `~/.cache/huggingface` in under ~30 s.

## Why inference failed

`nano-inkling` targets NVIDIA compute capability **>= 8.0 (sm_80)** (README: tested on RTX A4000, L40S, A100, H100; `session.py` warns for other capabilities). On T4 (sm_75) loading with `--gpu-mem 12GB` (CPU-expert mode, spec off, FP8 dense weights) fails during `load_session`'s internal warm-up generation:

1. **Upstream code:** `RuntimeError: gemm input type at::BFloat16 and output type float is only supported for CUDA devices with compute capability 8.0 or higher` — from `nano_inkling/kernels/moe.py:740` (`torch.mm(bf16, bf16, out_dtype=torch.float32)`).
2. **After patching** the four cuBLAS bf16→fp32 matmuls (`moe.py`, `fused_ops.py`, `prefill_ops.py`) to fp32 on the VM: Triton kernel compilation fails with `ptxas error: Feature '.bf16' requires .target sm_80 or higher` / `Feature 'cvt.bf16.f32' requires .target sm_80 or higher` — `ptxas fatal: Ptx assembly aborted due to errors`.

Porting the Triton kernels from bf16 to fp16/fp32 would be a substantial fork of the engine (and would not represent upstream nano-inkling), so it was not attempted. Full-GPU mode is also impossible on T4 (model needs ~30 GB VRAM vs 15.36 GB).

## Metrics

| Metric | Value |
|---|---|
| Model load time | n/a (load_session failed during warm-up) |
| TTFT | n/a |
| Generation tokens/sec | n/a |
| End-to-end tokens/sec | n/a |
| Peak GPU VRAM | n/a |
| Warm-up / timed runs completed | 0 / 0 |

## Cleanup

`colab stop -s nano-inkling` terminated the session; `colab sessions` reports **no active sessions** on all profiles.

## What would be needed to get real numbers

A Colab account with quota for **L4 (24 GB, sm_89)**, **A100 (40/80 GB, sm_80)** or **H100 (sm_90)**. On L4/A100 the upstream install + download steps above are known to work; then run 1 warm-up + 3 timed 128-token generations via the Python `load_session(...).generate()` API (or `nano-inkling serve` with a streaming OpenAI client), recording load time, TTFT, decode tokens/sec, end-to-end tokens/sec and peak VRAM.
