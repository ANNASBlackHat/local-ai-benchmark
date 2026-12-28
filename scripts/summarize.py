#!/usr/bin/env python3
"""Build a Markdown comparison table from benchmarks/*/results.json.

Standard library only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "benchmarks"

COLUMNS = [
    "Target",
    "Model",
    "GPU",
    "Gen tok/s",
    "TTFT",
    "Total tok/s",
    "Peak VRAM",
    "Status",
]


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _avg_from_runs(runs: Any, key: str) -> float | None:
    if not isinstance(runs, list):
        return None
    values = [
        run[key]
        for run in runs
        if isinstance(run, dict) and _is_number(run.get(key))
    ]
    if not values:
        return None
    return sum(values) / len(values)


def _peak_vram(runs: Any) -> float | None:
    if not isinstance(runs, list):
        return None
    values = [
        run["peak_vram_gb"]
        for run in runs
        if isinstance(run, dict) and _is_number(run.get("peak_vram_gb"))
    ]
    return max(values) if values else None


def _summary_value(data: dict[str, Any], key: str, run_key: str) -> float | None:
    summary = data.get("summary")
    if isinstance(summary, dict) and _is_number(summary.get(key)):
        return float(summary[key])
    return _avg_from_runs(data.get("runs"), run_key)


def _fmt_num(value: Any, digits: int = 2, suffix: str = "") -> str:
    if not _is_number(value):
        return "n/a"
    return f"{float(value):.{digits}f}{suffix}"


def _clean_text(value: Any) -> str:
    if value is None:
        return "n/a"
    text = str(value).strip()
    if not text:
        return "n/a"
    return text.replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def load_results(benchmarks_dir: Path) -> list[dict[str, Any]]:
    """Load all valid benchmarks/*/results.json files under benchmarks_dir."""
    records: list[dict[str, Any]] = []
    if not benchmarks_dir.is_dir():
        return records

    for result_path in sorted(benchmarks_dir.glob("*/results.json")):
        try:
            with result_path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            print(f"warning: skipping {result_path}: {exc}", file=sys.stderr)
            continue

        if not isinstance(data, dict):
            print(
                f"warning: skipping {result_path}: top-level JSON value is not an object",
                file=sys.stderr,
            )
            continue

        record = dict(data)
        if not isinstance(record.get("target"), str) or not record["target"].strip():
            record["target"] = result_path.parent.name
        records.append(record)

    records.sort(
        key=lambda item: (
            str(item.get("target", "")).lower(),
            str(item.get("model", "")).lower(),
        )
    )
    return records


def render_row(data: dict[str, Any]) -> list[str]:
    hardware = data.get("hardware") if isinstance(data.get("hardware"), dict) else {}
    runs = data.get("runs")

    model = data.get("model")
    if not isinstance(model, str):
        model = data.get("engine")

    avg_gen = _summary_value(data, "avg_gen_tok_per_s", "gen_tok_per_s")
    avg_ttft = _summary_value(data, "avg_ttft_s", "ttft_s")
    avg_total = _summary_value(data, "avg_total_tok_per_s", "total_tok_per_s")
    peak_vram = _peak_vram(runs)

    return [
        _clean_text(data.get("target")),
        _clean_text(model),
        _clean_text(hardware.get("gpu")),
        _fmt_num(avg_gen),
        _fmt_num(avg_ttft),
        _fmt_num(avg_total),
        _fmt_num(peak_vram, digits=1, suffix=" GB"),
        _clean_text(data.get("status")),
    ]


def build_table(records: Iterable[dict[str, Any]]) -> str:
    lines = [
        "| " + " | ".join(COLUMNS) + " |",
        "| " + " | ".join("---" for _ in COLUMNS) + " |",
    ]
    for data in records:
        lines.append("| " + " | ".join(render_row(data)) + " |")
    return "\n".join(lines)


def summarize(benchmarks_dir: Path) -> str:
    return build_table(load_results(benchmarks_dir))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Summarize benchmarks/*/results.json as a Markdown table."
    )
    parser.add_argument(
        "--benchmarks-dir",
        type=Path,
        default=DEFAULT_BENCHMARKS_DIR,
        help="Directory containing <target>/results.json entries "
        "(default: benchmarks/ next to scripts/).",
    )
    args = parser.parse_args(argv)

    benchmarks_dir = args.benchmarks_dir
    if not benchmarks_dir.is_dir():
        print(
            f"warning: benchmarks directory not found: {benchmarks_dir}",
            file=sys.stderr,
        )

    print(summarize(benchmarks_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
