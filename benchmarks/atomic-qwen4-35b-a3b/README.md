# AtomicBot-ai/atomic-chat-cli (`atc` / Atomic Server) on Google Colab (1x T4)

**Status: BLOCKED — `atc` v0.1.0 is a scaffold binary and cannot load any model or start its API. No tokens/sec or eval score could be measured.**

- Engine repo: <https://github.com/AtomicBot-ai/atomic-chat-cli> (only release `v0.1.0`, published 2026-09-25, commit `9d8b850b92ef`; embedded `atomic-chat-core 0.5.1`)
- Target model: `Qwen4-35B-A3B` (never reached: `atc` has no working model/engine commands at all)
- Colab profile: default `colab` CLI profile, `--gpu T4` (1x Tesla T4, `sm_75`)
- Session: `atomic-engine` (stopped after testing; `colab sessions` reports no active sessions)

## Headline

Running `AtomicBot-ai/atomic-chat-cli` on Colab 1x T4 did **not** produce a benchmark. The install script succeeds and `atc` installs cleanly (v0.1.0, sha256 `d331d7ad473e72e0ac5c8868e7bed26343424536b892747e025c6a00103d7bf9`), and `atc doctor` sees the Tesla T4, but the release is an explicitly-labelled **scaffold**:

- `atc start` boots the embedded core 0.5.1 daemon + web admin on `127.0.0.1:1338`, but reports `"api": {"running": false, ...}` and nothing listens on `127.0.0.1:1337`. Both `GET /v1/models` and `POST /v1/chat/completions` fail with `Connection refused`.
- Every command needed to install an engine, pull a model, load it or start the API exits with code `3` (`ATC_NOT_IMPLEMENTED`), naming its planned iteration:
  - `atc serve`, `atc run`, `atc api start`, `atc api status` → planned for iteration 2
  - `atc models pull`, `atc models list`, `atc models search`, `atc models load`, `atc models unload` → iteration 2/3
  - `atc engines install`, `atc engines list`, `atc engines status`, `atc setup`, `atc hardware show` → iteration 4
- Only daemon lifecycle (`start`/`stop`/`status`/`logs`), the web admin, `config`, `doctor`, `tui`, `version` and shell completion are implemented. The repo README itself says "Status: scaffold", `src/cli/not-implemented.ts` on `main` still registers all of the above as stubs, and v0.1.0 is the only GitHub release.

Because no engine or model can be installed through `atc`, the `Qwen4-35B-A3B` compatibility question (15.36 GB VRAM / 12.7 GB CPU RAM, `sm_75`) is moot: the blocker occurs before any model download, quantization selection, or CUDA kernel dispatch. The 7-task eval suite was therefore not run and there is no `eval.json`.

## Hardware inspected on the Colab VM

| Resource | Value |
|---|---|
| GPU | NVIDIA Tesla T4, 15360 MiB (15.36 GB), compute capability 7.5 (`sm_75`) |
| Driver / CUDA | Driver 580.82.07, CUDA 13.0, `nvcc` 13.0 (V13.0.88) |
| CPU | 2 vCPU (1 core, 2 threads), Intel(R) Xeon(R) CPU @ 2.00GHz (AVX-2 / AVX-512) |
| RAM | 12 GiB total (~11 GiB available), 0 B swap |
| Disk | 113 GB overlay, 113 GB free |
| OS / Python | Ubuntu 24.04.5 LTS, Python 3.13.18 |

## Exact commands run

```sh
# 1. Provision Colab T4 session
colab new -s atomic-engine --gpu T4

# 2. VM inspection and install (via `colab exec -s atomic-engine --timeout 0 -f <script>`)
nvidia-smi
nvidia-smi --query-gpu=name,memory.total,memory.used,compute_cap --format=csv
free -h
df -h /content /tmp
nvcc --version
curl -fsSL https://github.com/AtomicBot-ai/atomic-chat-cli/releases/latest/download/install.sh \
  -o /tmp/atc_install.sh && sh /tmp/atc_install.sh

# 3. CLI / server probing
~/.local/bin/atc version
~/.local/bin/atc --help
~/.local/bin/atc doctor
~/.local/bin/atc serve --help
~/.local/bin/atc run --help
~/.local/bin/atc engines install --help
~/.local/bin/atc setup --help
~/.local/bin/atc models --help
~/.local/bin/atc api --help
~/.local/bin/atc serve Qwen/Qwen4-35B-A3B-GGUF --json
~/.local/bin/atc engines install --json
~/.local/bin/atc models pull Qwen/Qwen3-8B-GGUF --json
~/.local/bin/atc models load --help
~/.local/bin/atc models list --json
~/.local/bin/atc api start --json
~/.local/bin/atc api status --json
~/.local/bin/atc start --json
~/.local/bin/atc status --json
ss -ltnp
~/.local/bin/atc logs -n 100
# HTTP probes on 127.0.0.1:1337 and :1338
curl http://127.0.0.1:1337/v1/models
# POST http://127.0.0.1:1337/v1/chat/completions
~/.local/bin/atc stop --json
~/.local/bin/atc status --json

# 4. Cleanup
colab stop -s atomic-engine
colab sessions
```

## What the VM actually returned

Install and diagnostics work:

```text
$ atc version
atc 0.1.0 (9d8b850b92ef, 2026-09-25)
core 0.5.1
admin-ui 20c5dcc94ba9f314
linux x64

$ atc doctor
ok    atc and core versions: atc 0.1.0, core 0.5.1
ok    data folder is writable: /root/.local/share/atomic-chat-cli/data
ok    config file parses: no config file; defaults apply
ok    daemon: not running
ok    API and admin ports: 1337 and 1338 are free
ok    atc on PATH: /root/.local/bin/atc
ok    GPU driver: Tesla T4, 580.82.07
skip  container runtime (managed engines): probing Docker/WSL lands in iteration 4
```

Every inference path is a stub (exit code 3):

```text
$ atc serve Qwen/Qwen4-35B-A3B-GGUF --json
[exit 3]
{"error":{"code":"ATC_NOT_IMPLEMENTED","message":"`atc serve` is not implemented yet.","details":"planned for iteration 2 (daemon lifecycle, serve/run, api start/stop)","hint":"this build is the scaffold; see docs/commands.md for what works today"}}

$ atc engines install --json
[exit 3]
{"error":{"code":"ATC_NOT_IMPLEMENTED","message":"`atc engines install` is not implemented yet.","details":"planned for iteration 4 (engines, setup, managed environment, elevation)","hint":"this build is the scaffold; see docs/commands.md for what works today"}}

$ atc models pull Qwen/Qwen3-8B-GGUF --json
[exit 3]
{"error":{"code":"ATC_NOT_IMPLEMENTED","message":"`atc models pull` is not implemented yet.","details":"planned for iteration 3 (models: catalog, pull, list, rm; API keys)","hint":"this build is the scaffold; see docs/commands.md for what works today"}}

$ atc api start --json
[exit 3]
{"error":{"code":"ATC_NOT_IMPLEMENTED","message":"`atc api start` is not implemented yet.","details":"planned for iteration 2 (daemon lifecycle, serve/run, api start/stop)","hint":"this build is the scaffold; see docs/commands.md for what works today"}}
```

The daemon starts, but only as a control daemon + web admin; the public API stays stopped:

```text
$ atc start --json
{"started":true,"running":true,"pid":743,"core_version":"0.5.1","atc_version":"0.1.0", ...,
 "api":{"running":false,"host":"127.0.0.1","port":1337,"prefix":"/v1","requires_api_key":false,"pid":null},
 "admin_url":"http://127.0.0.1:1338","state":"ready","sessions":[],"clients":[]}

$ atc status
daemon       running (pid 743, up 3s)
versions     atc 0.1.0, core 0.5.1
data folder  /root/.local/share/atomic-chat-cli/data
API          stopped
admin        http://127.0.0.1:1338
models       none loaded

$ ss -ltnp
LISTEN ... 127.0.0.1:1338   users:(("atc",pid=743,...))   # admin UI only
LISTEN ... 127.0.0.1:36321  users:(("atc",pid=743,...))   # core control API
# nothing on 127.0.0.1:1337

$ GET http://127.0.0.1:1337/v1/models
URLError <urlopen error [Errno 111] Connection refused>
$ POST http://127.0.0.1:1337/v1/chat/completions
URLError <urlopen error [Errno 111] Connection refused>
```

`atc config list --json` shows plausible defaults (`serve.engine: llamacpp-upstream`, `api.autoStart: true`, `engines.autoInstall: true`, `models.autoLoad: []`), but the code paths that would act on them are stubs, and there is no installed engine or model to auto-load. `atc start` logs `hardware: 1 GPU(s), cpu avx,avx2,avx512` and leaves `models none loaded`.

## Metrics

| Metric | Value |
|---|---|
| Model load time | n/a (no model could be installed or loaded) |
| TTFT | n/a |
| Generation tokens/sec | n/a |
| End-to-end tokens/sec | n/a |
| Peak GPU VRAM | 0 MiB used (no inference process ever ran) |
| Warm-up / timed runs completed | 0 / 0 |
| 7-task eval score | n/a (no `/v1/chat/completions` endpoint) |

## Head-to-head vs Strata (`benchmarks/strata-qwen4-35b-a3b/`)

| | Atomic Server (`atc`) 0.1.0 | Strata 0.2.44 + DFlash-2 |
|---|---|---|
| Ran on Colab 1x T4 (`sm_75`) | **No** — scaffold build, no model/engine/API commands | **Yes** |
| Qwen4-35B-A3B quant | none (cannot be installed) | `Qwen4-35B-A3B-Compact-v3.strata` + `PLE-Q4` + `DFlash-2` |
| Gen / total tok/s (avg 3 runs) | n/a | 31.84 / 35.13 |
| TTFT (avg) | n/a | 1.60 s |
| Peak VRAM | 0 MiB | 13.69 GB |
| 7-task eval | n/a (not run) | 7/7 in 68.9 s |

## Cleanup

`colab stop -s atomic-engine` terminated the session ("Session terminated."); `colab sessions` then reported "No active sessions found on server." The `atc` daemon was already stopped with `atc stop --json` before the VM was released.

## What would be needed to get real numbers

A release of `atomic-chat-cli` that implements iteration 2 (and the model/engine commands from iterations 3-4), i.e. working `atc engines install`, `atc models pull`, `atc run`/`atc serve` and `atc api start`. Only then can `Qwen4-35B-A3B` (or a T4-fitting GGUF quant) be benchmarked through `atc` with the standard 1 warm-up + 3 timed 128-token streaming runs and the 7-task eval suite. The underlying `@atomic-chat/core` 0.5.1 package is published separately and does include an `atomic-chat-core serve` CLI, but that is a different package from `atomic-chat-cli`/`atc` and was not substituted here.
