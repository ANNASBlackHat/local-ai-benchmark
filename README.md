# local-ai-benchmark

A lightweight framework for tracking speed benchmarks of open-source / local AI
engines and models running on Google Colab via the `colab` CLI. Each benchmark
lives in its own directory under `benchmarks/` and records hardware, run-level
timings, and a summary in a standard JSON file so results can be compared at a
glance.

## Purpose

- Keep reproducible records of local AI inference performance (TTFT, generation
  throughput, total throughput, load time, peak VRAM) measured on Colab.
- Standardize result files with a JSON Schema.
- Summarize every benchmark in the repository as one Markdown comparison table.

This repository only tracks benchmark definitions, schemas, and results. It does
not launch or manage Colab sessions itself.

## Results Leaderboard (Colab 1× Tesla T4)

Generated from `benchmarks/*/results.json` and `benchmarks/*/eval.json` via `python3 scripts/summarize.py`:

| Target | Model | GPU | Gen tok/s | TTFT | Total tok/s | Peak VRAM | Status | Eval Score | Eval Wall |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | :---: | ---: |
| [atomic-qwen4-35b-a3b](benchmarks/atomic-qwen4-35b-a3b/README.md) | `Qwen4-35B-A3B` (not loadable: `atc 0.1.0` scaffold supports no models) | NVIDIA Tesla T4 | n/a | n/a | n/a | n/a | failed | n/a | n/a |
| [strata-qwen4-35b-a3b](benchmarks/strata-qwen4-35b-a3b/README.md) | `Qwen4-35B-A3B` (`Compact-v3` + `PLE-Q4` + DFlash-2) | NVIDIA Tesla T4 | 31.84 | 1.60s | 35.13 | 13.7 GB | success | **7/7** | **68.9s** |
| [neutrino-2](benchmarks/neutrino-2/README.md) | `Neutrino-2` + `Neutrino-2-Draft` (`fermion-research 0.3.44`) | NVIDIA Tesla T4 | **51.62** | **0.37s** | **71.53** | **7.5 GB** | success | **7/7** | 128.7s |
| [strata-inkling-2-mini](benchmarks/strata-inkling-2-mini/README.md) | `Inkling-2-Mini` (`SQ-10` + DFlash-2) | NVIDIA Tesla T4 | 44.37 | 0.65s | 56.79 | 12.3 GB | success | 6/7 | 258.1s |
| [qwen3.8-27b](benchmarks/qwen3.8-27b/README.md) | `Qwen3.8-27B` (`UD-Q4_K_M`, `llama.cpp b13748`) | NVIDIA Tesla T4 | 5.25 | 1.36s | 8.19 | 14.5 GB | success | 5/7 | 2275.1s |
| [muse-glimmer-1.5-30b](benchmarks/muse-glimmer-1.5-30b/README.md) | `Muse-Glimmer-1.5-30B` (`Ora-2.5bpw` + DFlash-2) | NVIDIA Tesla T4 | 10.27 | 1.41s | 22.28 | 10.4 GB | success | **7/7** | 290.3s |
| [localmaxxer-qwen4](benchmarks/localmaxxer-qwen4/README.md) | `Qwen4-35B-A3B` (`UD-IQ2_XXS`, Vulkan CPU-expert fallback) | NVIDIA Tesla T4 | 3.04 | 6.17s | 3.62 | 3.8 GB | success | n/a | n/a |
| [nano-inkling](benchmarks/nano-inkling/README.md) | `Inkling-2-Mini` + `dspark` (`sm_80+` required) | NVIDIA Tesla T4 | n/a | n/a | n/a | n/a | failed_unsupported_gpu | n/a | n/a |

## Directory layout

```text
.
├── README.md
├── benchmarks/
│   └── <target>/
│       ├── results.json        # required, conforms to schemas/result.schema.json
│       └── ...                 # optional per-target setup scripts/notes
├── schemas/
│   └── result.schema.json      # JSON Schema (draft 2020-12) for results.json
├── scripts/
│   └── summarize.py            # build the Markdown comparison table
└── tests/
    └── test_summarize.py       # unittest coverage for summarize.py
```

`<target>` is a short slug for the thing being benchmarked, for example
`ollama-llama3-8b` or `llama-cpp-qwen2.5-7b`.

## Summarizing results

Python 3 standard library only; no external dependencies.

```sh
python3 scripts/summarize.py
```

By default the script scans `benchmarks/*/results.json` relative to the
repository root. It prints a Markdown table with the columns:

`Target | Model | GPU | Gen tok/s | TTFT | Total tok/s | Peak VRAM | Status`

If any target directory also contains an `eval.json` produced by
`scripts/run_eval.py`, two extra columns are appended:

`... | Eval Score | Eval Wall`

where `Eval Score` is `pass_count/total_count` (for example `6/7`) and
`Eval Wall` is `total_wall_time_s` (for example `42.1s`). Targets without an
`eval.json` show `n/a` in those columns; when no `eval.json` exists anywhere the
table keeps its original columns.

You can point it at another directory:

```sh
python3 scripts/summarize.py --benchmarks-dir path/to/benchmarks
```

## Quality + Speed evaluation suite

`scripts/run_eval.py` runs 7 deterministic tasks (two subprocess-validated
bugfixes, two strict JSON schema tasks, an ~8K-token needle-in-codebase TTFT
task, a two-turn `parse_semver` repair task, and a strict raw-code-only task)
against any OpenAI-compatible streaming endpoint:

```sh
python3 scripts/run_eval.py \
  --base-url http://127.0.0.1:8081/v1 \
  --model my-model \
  --output benchmarks/<target>/eval.json
```

Optional flags: `--api-key` (default `dummy`), `--timeout` (default `120`),
`--max-tokens` (default `2048`). The output JSON records per-task `passed`,
`wall_time_s`, `ttft_s`, token counts, `gen_tok_per_s`, and `error`, plus an
aggregate `summary` with `pass_count`, `total_count`, `pass_rate`,
`total_wall_time_s`, `avg_wall_time_s`, `avg_gen_tok_per_s`, `avg_ttft_s`, and
`needle_8k_ttft_s`. Task definitions live in `evals/tasks.py`.

## Adding a new benchmark

1. Create a directory under `benchmarks/` named after the target:

   ```sh
   mkdir -p benchmarks/<target>
   ```

2. Write `benchmarks/<target>/results.json` following
   `schemas/result.schema.json`. Required top-level fields:

   - `target` — benchmark target slug/name
   - `repo_url` — source repository URL for the engine/model
   - `model` — model name and tag
   - `engine` — inference engine name/version
   - `hardware` — `gpu`, `vram_gb`, `cpu_ram_gb`, `colab_profile`
   - `status` — `"success"`, `"failed"`, or `"partial"`
   - `timestamp` — ISO-8601 date-time of the run
   - `runs` — array of per-run measurements:
     `prompt_tokens`, `gen_tokens`, `ttft_s`, `gen_tok_per_s`,
     `total_tok_per_s`, `load_time_s`, `peak_vram_gb`
   - `summary` — averages: `avg_gen_tok_per_s`, `avg_ttft_s`,
     `avg_total_tok_per_s`
   - `notes` — free-form notes (may be empty)

   Minimal example:

   ```json
   {
     "target": "ollama-llama3-8b",
     "repo_url": "https://github.com/ollama/ollama",
     "model": "llama3:8b",
     "engine": "ollama 0.5.0",
     "hardware": {
       "gpu": "NVIDIA T4",
       "vram_gb": 15,
       "cpu_ram_gb": 12.7,
       "colab_profile": "T4 GPU"
     },
     "status": "success",
     "timestamp": "2026-01-15T12:30:00Z",
     "runs": [
       {
         "prompt_tokens": 128,
         "gen_tokens": 256,
         "ttft_s": 0.42,
         "gen_tok_per_s": 38.5,
         "total_tok_per_s": 30.2,
         "load_time_s": 4.8,
         "peak_vram_gb": 5.9
       }
     ],
     "summary": {
       "avg_gen_tok_per_s": 38.5,
       "avg_ttft_s": 0.42,
       "avg_total_tok_per_s": 30.2
     },
     "notes": "Measured with default Ollama settings."
   }
   ```

3. (Optional) Keep any target-specific Colab notebook, setup script, or command
   log alongside `results.json` inside `benchmarks/<target>/`.

4. Run the summarizer and include the new row:

   ```sh
   python3 scripts/summarize.py
   ```

5. Run the tests:

   ```sh
   python3 -m unittest discover -s tests -v
   ```
