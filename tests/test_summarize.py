"""Tests for scripts/summarize.py using only the Python standard library."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "summarize.py"


def _load_summarize_module():
    spec = importlib.util.spec_from_file_location("summarize", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class SummarizeTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.benchmarks_dir = Path(self._tmp.name) / "benchmarks"
        self.benchmarks_dir.mkdir(parents=True)
        self.summarize = _load_summarize_module()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write_result(self, target: str, payload: dict) -> None:
        target_dir = self.benchmarks_dir / target
        target_dir.mkdir(parents=True, exist_ok=True)
        with (target_dir / "results.json").open("w", encoding="utf-8") as handle:
            json.dump(payload, handle)

    def _write_eval(self, target: str, payload: dict) -> None:
        target_dir = self.benchmarks_dir / target
        target_dir.mkdir(parents=True, exist_ok=True)
        with (target_dir / "eval.json").open("w", encoding="utf-8") as handle:
            json.dump(payload, handle)

    def _sample_eval(self, **overrides) -> dict:
        data = {
            "target_model": "test-model:7b",
            "base_url": "http://127.0.0.1:8081/v1",
            "timestamp": "2026-12-28T12:00:00Z",
            "summary": {
                "pass_count": 6,
                "total_count": 7,
                "pass_rate": 6 / 7,
                "total_wall_time_s": 42.14,
                "avg_wall_time_s": 6.02,
                "avg_gen_tok_per_s": 45.0,
                "avg_ttft_s": 0.35,
                "needle_8k_ttft_s": 0.5,
            },
            "tasks": [],
        }
        data.update(overrides)
        return data

    def _sample(self, target: str, **overrides) -> dict:
        data = {
            "target": target,
            "repo_url": "https://example.com/engine",
            "model": "test-model:7b",
            "engine": "test-engine 1.0",
            "hardware": {
                "gpu": "NVIDIA T4",
                "vram_gb": 15,
                "cpu_ram_gb": 12.7,
                "colab_profile": "T4 GPU",
            },
            "status": "success",
            "timestamp": "2026-01-15T12:30:00Z",
            "runs": [
                {
                    "prompt_tokens": 128,
                    "gen_tokens": 256,
                    "ttft_s": 0.4,
                    "gen_tok_per_s": 40.0,
                    "total_tok_per_s": 30.0,
                    "load_time_s": 4.5,
                    "peak_vram_gb": 5.9,
                },
                {
                    "prompt_tokens": 128,
                    "gen_tokens": 256,
                    "ttft_s": 0.6,
                    "gen_tok_per_s": 20.0,
                    "total_tok_per_s": 10.0,
                    "load_time_s": 4.5,
                    "peak_vram_gb": 6.5,
                },
            ],
            "summary": {
                "avg_gen_tok_per_s": 30.0,
                "avg_ttft_s": 0.5,
                "avg_total_tok_per_s": 20.0,
            },
            "notes": "",
        }
        data.update(overrides)
        return data

    def test_empty_directory_prints_header_only_table(self) -> None:
        output = self.summarize.summarize(self.benchmarks_dir)
        lines = output.splitlines()
        self.assertEqual(
            lines[0],
            "| Target | Model | GPU | Gen tok/s | TTFT | Total tok/s | Peak VRAM | Status |",
        )
        self.assertEqual(lines[1], "| --- | --- | --- | --- | --- | --- | --- | --- |")
        self.assertEqual(len(lines), 2)

    def test_renders_expected_table_sorted_by_target(self) -> None:
        self._write_result(
            "zebra-engine",
            self._sample(
                "alpha-target",
                model="llama3:8b",
                hardware={
                    "gpu": "NVIDIA T4",
                    "vram_gb": 15,
                    "cpu_ram_gb": 12.7,
                    "colab_profile": "T4 GPU",
                },
                status="partial",
            ),
        )
        self._write_result(
            "alpha-engine",
            self._sample(
                "zeta-target",
                model="qwen2.5:7b",
                hardware={
                    "gpu": "NVIDIA L4",
                    "vram_gb": 24,
                    "cpu_ram_gb": 52.0,
                    "colab_profile": "L4 GPU",
                },
            ),
        )

        output = self.summarize.summarize(self.benchmarks_dir)
        lines = output.splitlines()
        self.assertEqual(len(lines), 4)
        self.assertIn(
            "| alpha-target | llama3:8b | NVIDIA T4 | 30.00 | 0.50 | 20.00 | 6.5 GB | partial |",
            lines[2],
        )
        self.assertIn(
            "| zeta-target | qwen2.5:7b | NVIDIA L4 | 30.00 | 0.50 | 20.00 | 6.5 GB | success |",
            lines[3],
        )

    def test_falls_back_to_run_averages_when_summary_missing(self) -> None:
        payload = self._sample("fallback-target")
        del payload["summary"]
        self._write_result("fallback-target", payload)

        output = self.summarize.summarize(self.benchmarks_dir)
        row = output.splitlines()[2]
        self.assertIn("| 30.00 | 0.50 | 20.00 | 6.5 GB | success |", row)

    def test_skips_malformed_json_without_crashing(self) -> None:
        bad_dir = self.benchmarks_dir / "broken-target"
        bad_dir.mkdir()
        (bad_dir / "results.json").write_text("{not valid json", encoding="utf-8")
        self._write_result("good-target", self._sample("good-target"))

        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            records = self.summarize.load_results(self.benchmarks_dir)
        self.assertEqual([record["target"] for record in records], ["good-target"])
        self.assertIn("skipping", stderr.getvalue())

    def test_no_eval_columns_without_eval_json(self) -> None:
        self._write_result("plain-target", self._sample("plain-target"))
        output = self.summarize.summarize(self.benchmarks_dir)
        header = output.splitlines()[0]
        self.assertNotIn("Eval Score", header)
        self.assertNotIn("Eval Wall", header)

    def test_eval_columns_added_when_any_eval_json_exists(self) -> None:
        self._write_result("alpha-target", self._sample("alpha-target"))
        self._write_eval("alpha-target", self._sample_eval())
        self._write_result("beta-target", self._sample("beta-target"))

        output = self.summarize.summarize(self.benchmarks_dir)
        lines = output.splitlines()
        self.assertEqual(
            lines[0],
            "| Target | Model | GPU | Gen tok/s | TTFT | Total tok/s | Peak VRAM | Status | Eval Score | Eval Wall |",
        )
        self.assertTrue(
            lines[2].endswith("| success | 6/7 | 42.1s |"),
            msg=lines[2],
        )
        self.assertTrue(
            lines[3].endswith("| success | n/a | n/a |"),
            msg=lines[3],
        )

    def test_malformed_eval_json_skipped_with_n_a_columns(self) -> None:
        self._write_result("broken-eval", self._sample("broken-eval"))
        (self.benchmarks_dir / "broken-eval" / "eval.json").write_text(
            "{not valid json", encoding="utf-8"
        )

        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            output = self.summarize.summarize(self.benchmarks_dir)
        self.assertIn("Eval Score", output.splitlines()[0])
        self.assertTrue(output.splitlines()[2].endswith("| success | n/a | n/a |"))
        self.assertIn("skipping", stderr.getvalue())

    def test_eval_columns_fall_back_to_task_counts_and_wall_times(self) -> None:
        self._write_result("task-fallback", self._sample("task-fallback"))
        payload = self._sample_eval()
        del payload["summary"]
        payload["tasks"] = [
            {"name": "a", "passed": True, "wall_time_s": 1.25},
            {"name": "b", "passed": False, "wall_time_s": 2.35},
        ]
        self._write_eval("task-fallback", payload)
        output = self.summarize.summarize(self.benchmarks_dir)
        self.assertTrue(output.splitlines()[2].endswith("| success | 1/2 | 3.6s |"))

    def test_cli_produces_markdown_table(self) -> None:
        self._write_result("cli-target", self._sample("cli-target"))
        completed = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "--benchmarks-dir",
                str(self.benchmarks_dir),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, msg=completed.stderr)
        self.assertIn(
            "| Target | Model | GPU | Gen tok/s | TTFT | Total tok/s | Peak VRAM | Status |",
            completed.stdout,
        )
        self.assertIn(
            "| cli-target | test-model:7b | NVIDIA T4 | 30.00 | 0.50 | 20.00 | 6.5 GB | success |",
            completed.stdout,
        )


if __name__ == "__main__":
    unittest.main()
