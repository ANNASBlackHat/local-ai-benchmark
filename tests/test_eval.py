"""End-to-end tests for scripts/run_eval.py using a local mock streaming server."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals import tasks as evaltasks  # noqa: E402

RUN_EVAL_PATH = REPO_ROOT / "scripts" / "run_eval.py"


def _load_run_eval_module():
    spec = importlib.util.spec_from_file_location("run_eval", RUN_EVAL_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Reference (correct) model responses used by the mock server
# ---------------------------------------------------------------------------

CORRECT_MERGE_RANGES = '''```python
def merge_ranges(ranges):
    """Merge overlapping or adjacent closed integer ranges."""
    items = list(ranges)
    if not items:
        return []

    normalized = []
    for start, end in items:
        if start > end:
            raise ValueError(f"invalid range: {(start, end)!r}")
        normalized.append((start, end))

    normalized.sort(key=lambda pair: (pair[0], pair[1]))
    merged = []
    cur_start, cur_end = normalized[0]

    for start, end in normalized[1:]:
        if start <= cur_end + 1:
            if end > cur_end:
                cur_end = end
        else:
            merged.append((cur_start, cur_end))
            cur_start, cur_end = start, end

    merged.append((cur_start, cur_end))
    return merged
```'''

BUGGY_MERGE_RANGES = '''```python
def merge_ranges(ranges):
    """Merge overlapping or adjacent closed integer ranges."""
    items = list(ranges)
    if not items:
        return []

    normalized = []
    for start, end in items:
        if start > end:
            raise ValueError(f"invalid range: {(start, end)!r}")
        normalized.append((start, end))

    normalized.sort(key=lambda pair: (pair[0], pair[1]))
    merged = []
    cur_start, cur_end = normalized[0]

    for start, end in normalized[1:]:
        if start < cur_end:
            if end > cur_end:
                cur_end = end
        else:
            merged.append((cur_start, cur_end))
            cur_start, cur_end = start, end

    merged.append((cur_start, cur_end))
    return merged
```'''

CORRECT_PARSE_INI = '''def _strip_inline_comment(value: str) -> str:
    quote = ""
    for i, ch in enumerate(value):
        if quote:
            if ch == quote:
                quote = ""
        elif ch in ("'", '"'):
            quote = ch
        elif ch in ("#", ";") and i > 0 and value[i - 1].isspace():
            return value[:i].rstrip()
    return value


def parse_ini(text: str) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    current = "DEFAULT"
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line[0] in "#;":
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            if not section:
                raise ValueError("empty section name")
            current = section
            result.setdefault(current, {})
            continue
        if "=" not in line:
            raise ValueError(f"malformed line: {raw_line!r}")
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"empty key: {raw_line!r}")
        value = _strip_inline_comment(value.strip()).strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        result.setdefault(current, {})[key] = value
    return result
'''

BUGGY_PARSE_INI = '''def parse_ini(text: str) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    current = "DEFAULT"
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line[0] in "#;":
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            if not section:
                raise ValueError("empty section name")
            current = section
            result.setdefault(current, {})
            continue
        if "=" not in line:
            raise ValueError(f"malformed line: {raw_line!r}")
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"empty key: {raw_line!r}")
        value = value.strip()
        for marker in ("#", ";"):
            index = value.find(marker)
            if index != -1:
                value = value[:index].rstrip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        result.setdefault(current, {})[key] = value
    return result
'''

CORRECT_JSON_1 = json.dumps(evaltasks.JSON_1_EXPECTED)

BAD_JSON_1 = json.dumps({"service": "billing-api", "unexpected": True})

CORRECT_JSON_2 = json.dumps(
    [
        {"tool": "read_file", "arguments": {"path": "app/config.py"}},
        {
            "tool": "edit_file",
            "arguments": {
                "path": "app/config.py",
                "old": "TIMEOUT = 30",
                "new": "TIMEOUT = 60",
            },
        },
        {
            "tool": "run_command",
            "arguments": {"command": "python -m unittest discover -s tests"},
        },
    ]
)

BAD_JSON_2 = json.dumps(
    [
        {
            "tool": "read_file",
            "arguments": {"path": "app/config.py", "extra": "nope"},
        }
    ]
)

MULTITURN_TURN1 = '''import re

_RE = re.compile(
    r"^(0|[1-9]\\d*)\\.(0|[1-9]\\d*)\\.(0|[1-9]\\d*)(?:-([^+\\s]+))?$"
)


def parse_semver(version: str) -> tuple[int, int, int, str]:
    if not isinstance(version, str):
        raise ValueError("version must be a string")
    match = _RE.fullmatch(version)
    if match is None:
        raise ValueError(f"invalid semantic version: {version!r}")
    major, minor, patch, prerelease = match.groups()
    return int(major), int(minor), int(patch), prerelease or ""
'''

MULTITURN_TURN2 = '''```python
import re

_SEMVER_RE = re.compile(
    r"^(0|[1-9]\\d*)\\.(0|[1-9]\\d*)\\.(0|[1-9]\\d*)"
    r"(?:-([^+\\s]+))?"
    r"(?:\\+([^\\s]+))?$"
)


def parse_semver(version: str) -> tuple[int, int, int, str]:
    if not isinstance(version, str):
        raise ValueError("version must be a string")
    match = _SEMVER_RE.fullmatch(version)
    if match is None:
        raise ValueError(f"invalid semantic version: {version!r}")
    major, minor, patch, prerelease, _build = match.groups()
    return int(major), int(minor), int(patch), prerelease or ""
```'''

CORRECT_IPV4 = '''def is_valid_ipv4(s: str) -> bool:
    if not isinstance(s, str):
        return False
    parts = s.split(".")
    if len(parts) != 4:
        return False
    for part in parts:
        if not part or not part.isascii() or not part.isdigit():
            return False
        if len(part) > 1 and part[0] == "0":
            return False
        if int(part) > 255:
            return False
    return True
'''

FENCED_IPV4 = "```python\n" + CORRECT_IPV4 + "```"

DEFAULT_RESPONSES: dict[str, str] = {
    "bugfix_1": CORRECT_MERGE_RANGES,
    "bugfix_2": CORRECT_PARSE_INI,
    "json_1": CORRECT_JSON_1,
    "json_2": CORRECT_JSON_2,
    "needle_8k": evaltasks.NEEDLE_TOKEN,
    "multiturn_2_turn1": MULTITURN_TURN1,
    "multiturn_2_turn2": MULTITURN_TURN2,
    "format_strict": CORRECT_IPV4,
}

BAD_RESPONSES: dict[str, str] = {
    "bugfix_1": BUGGY_MERGE_RANGES,
    "bugfix_2": BUGGY_PARSE_INI,
    "json_1": BAD_JSON_1,
    "json_2": BAD_JSON_2,
    "needle_8k": "I cannot find that value.",
    "multiturn_2_turn2": MULTITURN_TURN1,
    "format_strict": FENCED_IPV4,
}


class _MockHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send_json_error(self, status: int, message: str) -> None:
        body = json.dumps({"error": message}).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        state: MockOpenAIServer = self.server.mock_state  # type: ignore[attr-defined]
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length)
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except json.JSONDecodeError:
            self._send_json_error(400, "invalid JSON")
            return

        state.requests.append(
            {
                "path": self.path,
                "headers": {key.lower(): value for key, value in self.headers.items()},
                "payload": payload,
            }
        )
        if self.path != "/v1/chat/completions":
            self._send_json_error(404, "not found")
            return

        messages = payload.get("messages", [])
        last_user = ""
        for message in reversed(messages):
            if isinstance(message, dict) and message.get("role") == "user":
                last_user = str(message.get("content", ""))
                break
        key = state.route(last_user)
        text = state.responses.get(key, "")

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        chunk_size = state.chunk_size
        chunks = [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]
        if not chunks:
            chunks = [""]

        time.sleep(state.first_token_delay)
        for index, chunk in enumerate(chunks):
            if index > 0:
                time.sleep(state.chunk_delay)
            event = {
                "id": "chatcmpl-mock",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": payload.get("model", "mock-model"),
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": chunk},
                        "finish_reason": None,
                    }
                ],
            }
            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode("utf-8"))
            self.wfile.flush()

        finish_event = {
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": payload.get("model", "mock-model"),
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        self.wfile.write(f"data: {json.dumps(finish_event)}\n\n".encode("utf-8"))
        self.wfile.flush()

        prompt_tokens = max(1, len(json.dumps(messages)) // 4)
        completion_tokens = len(text.split())
        usage_event = {
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": payload.get("model", "mock-model"),
            "choices": [],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
        self.wfile.write(f"data: {json.dumps(usage_event)}\n\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class MockOpenAIServer:
    """Tiny local OpenAI-compatible streaming server for tests."""

    def __init__(
        self,
        responses: dict[str, str] | None = None,
        first_token_delay: float = 0.03,
        chunk_delay: float = 0.004,
        chunk_size: int = 96,
    ) -> None:
        self.responses = dict(DEFAULT_RESPONSES)
        if responses:
            self.responses.update(responses)
        self.requests: list[dict[str, Any]] = []
        self.first_token_delay = first_token_delay
        self.chunk_delay = chunk_delay
        self.chunk_size = chunk_size
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
        self._httpd.mock_state = self  # type: ignore[attr-defined]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}/v1"

    def route(self, last_user: str) -> str:
        if "AssertionError: parse_semver" in last_user:
            return "multiturn_2_turn2"
        if "parse_semver" in last_user:
            return "multiturn_2_turn1"
        if "merge_ranges" in last_user:
            return "bugfix_1"
        if "def parse_ini" in last_user:
            return "bugfix_2"
        if "billing-api" in last_user:
            return "json_1"
        if "app/config.py" in last_user:
            return "json_2"
        if "DEPLOY_TOKEN" in last_user:
            return "needle_8k"
        if "is_valid_ipv4" in last_user:
            return "format_strict"
        return "unknown"

    def start(self) -> "MockOpenAIServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


class EvalTasksTest(unittest.TestCase):
    def test_python_code_extraction_supports_fences_and_raw(self) -> None:
        self.assertIn(
            "def merge_ranges",
            evaltasks.extract_python_code(CORRECT_MERGE_RANGES),
        )
        extracted = evaltasks.extract_python_code(
            "Here is the fix:\n\n" + CORRECT_PARSE_INI + "\nHope this helps!"
        )
        self.assertIn("def parse_ini", extracted)
        self.assertNotIn("Hope this helps", extracted)

    def test_json_validators_reject_prose_and_fences(self) -> None:
        self.assertTrue(evaltasks.validate_json_1(CORRECT_JSON_1).passed)
        self.assertFalse(
            evaltasks.validate_json_1("```json\n" + CORRECT_JSON_1 + "\n```").passed
        )
        self.assertFalse(
            evaltasks.validate_json_1("Config: " + CORRECT_JSON_1).passed
        )
        self.assertTrue(evaltasks.validate_json_2(CORRECT_JSON_2).passed)
        self.assertFalse(
            evaltasks.validate_json_2(
                json.dumps([{"tool": "read_file", "arguments": {"path": "x", "y": 1}}])
            ).passed
        )

    def test_needle_context_is_deterministic_and_buried_near_60_percent(self) -> None:
        context1, needle1, index1 = evaltasks.build_needle_context()
        context2, needle2, index2 = evaltasks.build_needle_context()
        self.assertEqual(context1, context2)
        self.assertEqual(needle1, needle2)
        self.assertEqual(needle1, evaltasks.NEEDLE_TOKEN)
        self.assertEqual(index1, index2)
        self.assertAlmostEqual(index1 / evaltasks.NEEDLE_MODULE_COUNT, 0.6, places=2)
        # Roughly 8K tokens: ~4 chars per token is a standard approximation.
        self.assertGreater(len(context1) // 4, 7000)
        self.assertLess(len(context1) // 4, 9000)
        self.assertEqual(context1.count(evaltasks.NEEDLE_TOKEN), 1)


class EvalEndToEndTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmpdir = Path(self._tmp.name)
        self.run_eval_module = _load_run_eval_module()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _start_server(self, responses: dict[str, str] | None = None) -> MockOpenAIServer:
        server = MockOpenAIServer(responses=responses)
        server.start()
        self.addCleanup(server.stop)
        return server

    def _run_cli(self, server: MockOpenAIServer, output: Path, model: str = "mock-model"):
        return subprocess.run(
            [
                sys.executable,
                str(RUN_EVAL_PATH),
                "--base-url",
                server.base_url,
                "--model",
                model,
                "--output",
                str(output),
                "--timeout",
                "10",
                "--max-tokens",
                "512",
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    def _assert_common_report_fields(self, report: dict[str, Any], model: str, base_url: str) -> None:
        self.assertEqual(
            set(report.keys()),
            {"target_model", "base_url", "timestamp", "summary", "tasks"},
        )
        self.assertEqual(report["target_model"], model)
        self.assertEqual(report["base_url"], base_url)
        self.assertIsInstance(report["timestamp"], str)
        self.assertTrue(report["timestamp"].endswith("Z"))
        self.assertEqual(
            set(report["summary"].keys()),
            {
                "pass_count",
                "total_count",
                "pass_rate",
                "total_wall_time_s",
                "avg_wall_time_s",
                "avg_gen_tok_per_s",
                "avg_ttft_s",
                "needle_8k_ttft_s",
            },
        )
        self.assertEqual(len(report["tasks"]), 7)
        self.assertEqual(
            [item["name"] for item in report["tasks"]],
            [
                "bugfix_1",
                "bugfix_2",
                "json_1",
                "json_2",
                "needle_8k",
                "multiturn_2",
                "format_strict",
            ],
        )
        for item in report["tasks"]:
            self.assertEqual(
                set(item.keys()),
                {
                    "name",
                    "description",
                    "passed",
                    "wall_time_s",
                    "ttft_s",
                    "prompt_tokens",
                    "completion_tokens",
                    "gen_tok_per_s",
                    "error",
                },
            )
            self.assertIsInstance(item["passed"], bool)
            self.assertGreater(item["wall_time_s"], 0.0)
            self.assertIsNotNone(item["ttft_s"])
            self.assertGreater(item["ttft_s"], 0.0)
            self.assertGreaterEqual(item["ttft_s"], 0.02)
            self.assertLessEqual(item["ttft_s"], item["wall_time_s"] + 1e-6)
            self.assertGreater(item["prompt_tokens"], 0)
            self.assertGreater(item["completion_tokens"], 0)
            self.assertIsNotNone(item["gen_tok_per_s"])
            self.assertGreater(item["gen_tok_per_s"], 0.0)

    def test_all_seven_tasks_pass_end_to_end(self) -> None:
        server = self._start_server()
        output = self.tmpdir / "benchmarks" / "mock-target" / "eval.json"
        completed = self._run_cli(server, output)
        self.assertEqual(completed.returncode, 0, msg=completed.stderr + completed.stdout)
        self.assertTrue(output.is_file())
        report = json.loads(output.read_text(encoding="utf-8"))

        self._assert_common_report_fields(report, "mock-model", server.base_url)
        summary = report["summary"]
        self.assertEqual(summary["pass_count"], 7)
        self.assertEqual(summary["total_count"], 7)
        self.assertEqual(summary["pass_rate"], 1.0)
        self.assertGreater(summary["total_wall_time_s"], 0.0)
        self.assertAlmostEqual(
            summary["avg_wall_time_s"],
            summary["total_wall_time_s"] / 7,
            places=4,
        )
        self.assertGreater(summary["avg_gen_tok_per_s"], 0.0)
        self.assertGreater(summary["avg_ttft_s"], 0.0)
        self.assertIsNotNone(summary["needle_8k_ttft_s"])
        needle_task = next(t for t in report["tasks"] if t["name"] == "needle_8k")
        self.assertEqual(summary["needle_8k_ttft_s"], needle_task["ttft_s"])

        for item in report["tasks"]:
            self.assertTrue(item["passed"], msg=f"{item['name']} failed: {item['error']}")
            self.assertIsNone(item["error"])

        # 6 single-turn requests + 2 requests for multiturn_2.
        self.assertEqual(len(server.requests), 8)
        for request in server.requests:
            self.assertEqual(request["path"], "/v1/chat/completions")
            self.assertEqual(request["headers"].get("authorization"), "Bearer dummy")
            payload = request["payload"]
            self.assertEqual(payload["model"], "mock-model")
            self.assertIs(payload["stream"], True)
            self.assertEqual(payload["temperature"], 0.0)
            self.assertEqual(payload["stream_options"], {"include_usage": True})
            self.assertEqual(payload["max_tokens"], 512)

        multiturn_requests = [
            request["payload"]["messages"]
            for request in server.requests
            if any("parse_semver" in str(m.get("content", "")) for m in request["payload"]["messages"])
        ]
        self.assertEqual(len(multiturn_requests), 2)
        self.assertEqual(len(multiturn_requests[0]), 1)
        self.assertEqual(len(multiturn_requests[1]), 3)
        self.assertEqual(multiturn_requests[1][1]["role"], "assistant")
        self.assertEqual(multiturn_requests[1][2]["role"], "user")
        self.assertIn("AssertionError", multiturn_requests[1][2]["content"])

        multiturn_result = next(
            t for t in report["tasks"] if t["name"] == "multiturn_2"
        )
        self.assertGreater(multiturn_result["wall_time_s"], 0.04)
        self.assertGreater(multiturn_result["prompt_tokens"], 0)
        self.assertGreater(multiturn_result["completion_tokens"], 0)

    def test_all_seven_tasks_fail_detection_and_error_reporting(self) -> None:
        server = self._start_server(responses=BAD_RESPONSES)
        output = self.tmpdir / "eval-fail.json"
        completed = self._run_cli(server, output)
        self.assertEqual(completed.returncode, 0, msg=completed.stderr + completed.stdout)
        report = json.loads(output.read_text(encoding="utf-8"))

        self._assert_common_report_fields(report, "mock-model", server.base_url)
        summary = report["summary"]
        self.assertEqual(summary["pass_count"], 0)
        self.assertEqual(summary["total_count"], 7)
        self.assertEqual(summary["pass_rate"], 0.0)
        for item in report["tasks"]:
            self.assertFalse(item["passed"], msg=f"{item['name']} unexpectedly passed")
            self.assertIsInstance(item["error"], str)
            self.assertTrue(item["error"])
        self.assertGreater(summary["total_wall_time_s"], 0.0)

    def test_python_api_run_eval_returns_report(self) -> None:
        server = self._start_server()
        report = self.run_eval_module.run_eval(
            base_url=server.base_url,
            model="api-model",
            api_key="secret",
            timeout=10.0,
            max_tokens=256,
        )
        self._assert_common_report_fields(report, "api-model", server.base_url)
        self.assertEqual(report["summary"]["pass_count"], 7)
        self.assertTrue(
            all(
                request["headers"].get("authorization") == "Bearer secret"
                for request in server.requests
            )
        )
        self.assertTrue(all(req["payload"]["max_tokens"] == 256 for req in server.requests))


if __name__ == "__main__":
    unittest.main()
