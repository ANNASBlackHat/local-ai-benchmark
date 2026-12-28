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
