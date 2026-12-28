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

EVAL_COLUMNS = ["Eval Score", "Eval Wall"]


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
        record["_eval"] = _load_eval(result_path.parent / "eval.json")
        records.append(record)

    records.sort(
        key=lambda item: (
            str(item.get("target", "")).lower(),
            str(item.get("model", "")).lower(),
        )
    )
    return records


def _load_eval(eval_path: Path) -> dict[str, Any] | None:
    """Load a sibling eval.json if present and valid, else None."""
    if not eval_path.is_file():
        return None
    try:
        with eval_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        print(f"warning: skipping {eval_path}: {exc}", file=sys.stderr)
        return None
    if not isinstance(data, dict):
        print(
            f"warning: skipping {eval_path}: top-level JSON value is not an object",
            file=sys.stderr,
        )
        return None
    return data


def _has_eval_files(benchmarks_dir: Path) -> bool:
    if not benchmarks_dir.is_dir():
        return False
    return any(path.is_file() for path in benchmarks_dir.glob("*/eval.json"))


def _fmt_eval_score(eval_data: Any) -> str:
    if not isinstance(eval_data, dict):
        return "n/a"
    summary = eval_data.get("summary")
    pass_count: Any = None
    total_count: Any = None
    if isinstance(summary, dict):
        pass_count = summary.get("pass_count")
        total_count = summary.get("total_count")
    if not (isinstance(pass_count, int) and not isinstance(pass_count, bool)):
        pass_count = None
    if not (isinstance(total_count, int) and not isinstance(total_count, bool)):
        total_count = None
    if pass_count is None or total_count is None or total_count <= 0:
        tasks = eval_data.get("tasks")
        if isinstance(tasks, list) and tasks:
            pass_count = sum(
                1 for item in tasks if isinstance(item, dict) and item.get("passed") is True
            )
            total_count = len(tasks)
    if pass_count is None or total_count is None or total_count <= 0:
        return "n/a"
    return f"{pass_count}/{total_count}"


def _fmt_eval_wall(eval_data: Any) -> str:
    if not isinstance(eval_data, dict):
        return "n/a"
    total_wall: Any = None
    summary = eval_data.get("summary")
    if isinstance(summary, dict) and _is_number(summary.get("total_wall_time_s")):
        total_wall = float(summary["total_wall_time_s"])
    if total_wall is None:
        tasks = eval_data.get("tasks")
        if isinstance(tasks, list):
            values = [
                float(item["wall_time_s"])
                for item in tasks
                if isinstance(item, dict) and _is_number(item.get("wall_time_s"))
            ]
            if values:
                total_wall = sum(values)
    if total_wall is None:
        return "n/a"
    return f"{total_wall:.1f}s"


def render_row(data: dict[str, Any], include_eval: bool = False) -> list[str]:
    hardware = data.get("hardware") if isinstance(data.get("hardware"), dict) else {}
    runs = data.get("runs")

    model = data.get("model")
    if not isinstance(model, str):
        model = data.get("engine")

    avg_gen = _summary_value(data, "avg_gen_tok_per_s", "gen_tok_per_s")
    avg_ttft = _summary_value(data, "avg_ttft_s", "ttft_s")
    avg_total = _summary_value(data, "avg_total_tok_per_s", "total_tok_per_s")
    peak_vram = _peak_vram(runs)

    row = [
        _clean_text(data.get("target")),
        _clean_text(model),
        _clean_text(hardware.get("gpu")),
        _fmt_num(avg_gen),
        _fmt_num(avg_ttft),
        _fmt_num(avg_total),
        _fmt_num(peak_vram, digits=1, suffix=" GB"),
        _clean_text(data.get("status")),
    ]
    if include_eval:
        eval_data = data.get("_eval")
        row.extend([_fmt_eval_score(eval_data), _fmt_eval_wall(eval_data)])
    return row


def build_table(records: Iterable[dict[str, Any]], include_eval: bool = False) -> str:
    columns = COLUMNS + EVAL_COLUMNS if include_eval else COLUMNS
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for data in records:
        lines.append("| " + " | ".join(render_row(data, include_eval=include_eval)) + " |")
    return "\n".join(lines)


def summarize(benchmarks_dir: Path) -> str:
    records = load_results(benchmarks_dir)
    return build_table(records, include_eval=_has_eval_files(benchmarks_dir))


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
