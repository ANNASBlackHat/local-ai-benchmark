# LocalMaxxer Qwen 4 Benchmark on Google Colab (1x T4)

Benchmarking [`LocalMaxxer/LocalMaxxer`](https://github.com/LocalMaxxer/LocalMaxxer) (`v0.3.0`, Rust + Vulkan `lmx-engine`) running `Qwen4-35B-A3B-UD-IQ2_XXS` on a Google Colab `T4 GPU` runtime against its claimed **100+ tok/s** (and its built-in `lmx-engine bench` estimate of **40.4–53.8 tok/s** on T4).

## Summary

- **Did it run?** **Yes**, after enabling headless Vulkan via `libEGL_nvidia.so.0` (`VK_ICD_FILENAMES`).
- **Measured generation speed (avg of 3 timed 128-token runs):** **3.04 tok/s** (`avg_ttft_s`: **6.17 s**, `avg_total_tok_per_s`: **3.62 tok/s**).
- **Peak VRAM:** **3.796 GB** (`3,620 MiB` via `nvidia-smi`; `3.77 GB` reported by `lmx-engine`).
- **Why not 100+ tok/s (or 53.8 tok/s)?**
  `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ2_XXS`, the only Qwen 4 variant that fits Colab's 12.67 GB CPU RAM / 15.36 GB VRAM budget) uses Unsloth Dynamic mixed quantization across MoE expert tensors. In `engine/src/gmodel.rs`, `lmx-engine` requires `gate` and `up` expert tensors in every layer to share a supported GPU quant type (`gpu_kind(ty[0]) == gpu_kind(ty[1])`); when `UD-IQ2_XXS` fails that check, `gpu_exp` is set to `false`, `lmx-engine` allocates only 420 KV-cache slots (`3.77 GB` VRAM), and all MoE expert computation falls back to the 1-core Xeon CPU (`GPU + CPU experts`, `0/420` cache hits, `0 swaps`, `~228 ms/token` in CPU experts).

## Hardware & Environment

- **Colab profile:** `T4 GPU` (default `colab` profile)
- **GPU:** NVIDIA Tesla T4 (`sm_75`, `15,360 MiB` / `15.36 GB` VRAM, Driver `580.82.07`, CUDA `13.0`)
- **CPU:** Intel Xeon @ 2.00 GHz (1 physical core, 2 vCPUs, AVX2/FMA/AVX-512)
- **RAM:** `12 GiB` (`12.67 GB` total, `0 B` swap)
- **Disk:** `113 GB` overlay (`/content`)
- **Vulkan status on headless Colab T4:**
  - `libvulkan1` (`1.3.275.0-1build1`) is pre-installed, but Colab sets `NVIDIA_DRIVER_CAPABILITIES=compute,utility` and leaves `/etc/vulkan/icd.d/` empty.
  - `vulkaninfo --summary` initially fails with `vkCreateInstance: Found no drivers!`.
  - Creating an ICD JSON pointing to `libGLX_nvidia.so.0` fails with `Could not get 'vkCreateInstance' via 'vk_icdGetInstanceProcAddr'`.
  - Pointing `VK_ICD_FILENAMES` to `/usr/lib64-nvidia/libEGL_nvidia.so.0` exposes **Vulkan 1.4.312** (`coopmat+int8dot`, `14.56 GB` usable VRAM, `245.9 GB/s` VRAM bandwidth, `12.0 GB/s` RAM bandwidth, `12.4 GB/s` H2D).

## Reproduction Commands

```bash
# 1. Provision Colab T4 session
colab new -s localmaxxer --gpu T4

# 2. Install vulkan-tools and configure headless NVIDIA Vulkan ICD via libEGL_nvidia.so.0
apt-get update -qq && apt-get install -y -qq vulkan-tools
cat << 'JSON' > /tmp/nvidia_egl_icd.json
{
    "file_format_version" : "1.0.1",
    "ICD" : {
        "library_path" : "libEGL_nvidia.so.0",
        "api_version" : "1.4.312"
    }
}
JSON

# 3. Download LocalMaxxer v0.3.0 headless engine binary
curl -fsSL https://github.com/LocalMaxxer/LocalMaxxer/releases/latest/download/LocalMaxxer-linux-x64.tar.gz -o /tmp/lmx.tgz
tar -xzf /tmp/lmx.tgz -C /tmp LocalMaxxer/resources/engine/lmx-engine

# 4. Probe & benchmark hardware
VK_ICD_FILENAMES=/tmp/nvidia_egl_icd.json /tmp/LocalMaxxer/resources/engine/lmx-engine bench

# 5. Download Qwen4-35B-A3B-UD-IQ2_XXS (23.92 GB)
mkdir -p /content/models/qwen4-ud-iq2-xxs && cd /content/models/qwen4-ud-iq2-xxs
curl -fSL -O "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
curl -fSL -O "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"

# 6. Run 1 warmup + 3 timed 128-token runs
VK_ICD_FILENAMES=/tmp/nvidia_egl_icd.json LMX_WARMWAIT=1 LMX_REPEAT=4 \
  /tmp/LocalMaxxer/resources/engine/lmx-engine generate \
  /content/models/qwen4-ud-iq2-xxs/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
  "Explain how Mixture-of-Experts routing works in modern large language models, including load balancing and expert capacity." \
  128 off
```

## Measured Results

Model load: `0.4s` mmap + `47.5s` GPU upload (`47.9s` total; `29.5s` RAM warm-up).

| Run | Prompt Tokens | Gen Tokens | Prefill (s) | TTFT (s) | Decode (s) | Gen tok/s | Total tok/s | Peak VRAM (GB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Warmup | 46 | 128 | 10.53 | 10.91 | 48.4 | 2.65 | 2.95 | 3.796 |
| Run 1 | 46 | 128 | 5.22 | 5.55 | 42.7 | 3.00 | 3.63 | 3.796 |
| Run 2 | 46 | 128 | 5.87 | 6.20 | 41.8 | 3.06 | 3.65 | 3.796 |
| Run 3 | 46 | 128 | 6.44 | 6.77 | 42.0 | 3.05 | 3.59 | 3.796 |
| **Avg (Runs 1–3)** | **46** | **128** | **5.84** | **6.17** | **42.17** | **3.04** | **3.62** | **3.796** |
