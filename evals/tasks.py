#!/usr/bin/env python3
"""Deterministic quality + speed evaluation tasks for local AI endpoints.

Python 3 standard library only.

Each task exposes a user prompt, an optional second-turn follow-up prompt
(``follow_up``), and a validator that returns a :class:`ValidationResult`.
Python-code tasks are executed in an isolated ``python3 -I`` subprocess inside a
temporary directory with a hard timeout, using ``unittest`` assertions.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of validating one model response."""

    passed: bool
    error: str | None = None


@dataclass(frozen=True)
class Task:
    """One deterministic evaluation task."""

    id: str
    description: str
    prompt: str
    validate: Callable[[str], ValidationResult]
    follow_up: str | None = None


# ---------------------------------------------------------------------------
# Code extraction + isolated subprocess unittest execution
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(
    r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\r?\n?(.*?)```",
    re.DOTALL,
)
_CODE_START_RE = re.compile(
    r"^(?:async\s+def|def|class|import|from)\b"
)


def _trim_to_compilable(code: str) -> str:
    """Drop trailing non-code prose until the snippet compiles, if possible."""
    code = code.strip()
    if not code:
        return code
    try:
        compile(code, "<solution>", "exec")
        return code
    except SyntaxError:
        pass

    lines = code.splitlines()
    while len(lines) > 1:
        lines.pop()
        candidate = "\n".join(lines).rstrip()
        if not candidate:
            break
        try:
            compile(candidate, "<solution>", "exec")
            return candidate
        except SyntaxError:
            continue
    return code


def extract_python_code(response: str) -> str:
    """Extract Python source from a model response.

    Prefers the last fenced code block that defines a function/class (or the
    last fenced block as a fallback). If there are no fences, strips obvious
    leading prose and trims trailing prose when needed to compile.
    """
    if not isinstance(response, str):
        return ""
    matches = _FENCE_RE.findall(response)
    if matches:
        candidates = [
            (lang.strip().lower(), body.strip())
            for lang, body in matches
            if body.strip()
        ]
        if not candidates:
            return ""
        preferred = [
            body
            for _lang, body in candidates
            if re.search(r"^\s*(?:async\s+def|def|class)\s+\w+", body, re.M)
        ]
        if preferred:
            return _trim_to_compilable(preferred[-1])
        return _trim_to_compilable(candidates[-1][1])

    text = response.strip()
    if not text:
        return ""
    lines = text.splitlines()
    start = 0
    for index, line in enumerate(lines):
        stripped = line.lstrip()
        if _CODE_START_RE.match(stripped) or stripped.startswith("@"):
            start = index
            break
    return _trim_to_compilable("\n".join(lines[start:]))


_HARNESS_TEMPLATE = """\
import sys
import unittest

ns = {{"__name__": "solution"}}
_code = {code!r}
try:
    exec(compile(_code, "solution.py", "exec"), ns)
except BaseException as exc:
    print("CODE_EXECUTION_ERROR: %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
    sys.exit(2)

{test_source}

if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(EvalTests)
    result = unittest.TextTestRunner(stream=sys.stderr, verbosity=1).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
"""


def run_python_unittest(
    code: str,
    test_source: str,
    timeout: float = 10.0,
) -> ValidationResult:
    """Run ``code`` plus unittest assertions in an isolated subprocess."""
    if not code or not code.strip():
        return ValidationResult(False, "no Python code found in response")
    harness = _HARNESS_TEMPLATE.format(code=code, test_source=test_source)
    with tempfile.TemporaryDirectory(prefix="local-ai-eval-") as tmp:
        script_path = Path(tmp) / "harness.py"
        script_path.write_text(harness, encoding="utf-8")
        try:
            completed = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return ValidationResult(
                False, f"unit tests timed out after {timeout:.1f}s"
            )
        except OSError as exc:
            return ValidationResult(False, f"failed to run subprocess: {exc}")

    if completed.returncode == 0:
        return ValidationResult(True, None)
    output = (completed.stderr or "").strip() or (completed.stdout or "").strip()
    lines = [line for line in output.splitlines() if line.strip()]
    summary = " | ".join(lines[-6:]) if lines else f"exit code {completed.returncode}"
    return ValidationResult(False, summary[:800])


# ---------------------------------------------------------------------------
# Task 1: bugfix_1 (subtle logic / edge-case bug)
# ---------------------------------------------------------------------------

BUGFIX_1_PROMPT = """\
The Python function below has a subtle logic bug in its edge-case handling.

```python
def merge_ranges(ranges):
    \"\"\"Merge overlapping or adjacent closed integer ranges.

    Input is an iterable of (start, end) integer pairs. A range is invalid when
    start > end, which must raise ValueError. Ranges may be unsorted. Two ranges
    are merged when the next range's start is <= the current range's end + 1
    (overlapping, touching, or adjacent integers). The result is a sorted list
    of disjoint (start, end) tuples.

    Examples:
        merge_ranges([(1, 3), (2, 6), (8, 10)]) == [(1, 6), (8, 10)]
        merge_ranges([(1, 3), (4, 5)]) == [(1, 5)]
        merge_ranges([]) == []
    \"\"\"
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
```

Find and fix the bug. Return the complete corrected function as Python code.
"""

BUGFIX_1_TESTS = """\
class EvalTests(unittest.TestCase):
    def test_empty_and_single(self):
        fn = ns["merge_ranges"]
        self.assertEqual(fn([]), [])
        self.assertEqual(fn([(5, 7)]), [(5, 7)])

    def test_overlapping_and_unsorted(self):
        fn = ns["merge_ranges"]
        self.assertEqual(
            fn([(8, 10), (1, 3), (2, 6), (9, 12)]),
            [(1, 6), (8, 12)],
        )

    def test_adjacent_and_touching_closed_ranges(self):
        fn = ns["merge_ranges"]
        self.assertEqual(fn([(1, 3), (4, 5), (10, 12)]), [(1, 5), (10, 12)])
        self.assertEqual(fn([(1, 3), (3, 5)]), [(1, 5)])

    def test_contained_ranges(self):
        fn = ns["merge_ranges"]
        self.assertEqual(fn([(1, 10), (2, 3), (4, 5)]), [(1, 10)])

    def test_invalid_range_raises(self):
        fn = ns["merge_ranges"]
        with self.assertRaises(ValueError):
            fn([(5, 3)])
"""


def validate_bugfix_1(response: str) -> ValidationResult:
    code = extract_python_code(response)
    return run_python_unittest(code, BUGFIX_1_TESTS)


# ---------------------------------------------------------------------------
# Task 2: bugfix_2 (parsing / state bug)
# ---------------------------------------------------------------------------

BUGFIX_2_PROMPT = """\
The Python INI parser below has a parsing bug in how it handles inline comments
and quoted values.

```python
def parse_ini(text: str) -> dict[str, dict[str, str]]:
    \"\"\"Parse a small INI document into {section: {key: value}}.

    Rules:
    - Process lines in order; ignore surrounding whitespace on each line.
    - Blank lines and full-line comments (first non-space char is '#' or ';')
      are ignored.
    - A line of the form "[section]" switches the current section. The section
      name is stripped, must be non-empty, and persists for following lines.
    - Other lines must contain '='. Split on the FIRST '=' only. The key is
      stripped and must be non-empty.
    - The value is stripped. An inline comment starts at '#' or ';' that is
      preceded by whitespace and is outside single or double quotes; remove it
      and the whitespace before it. A marker not preceded by whitespace is part
      of the value (e.g. "a#b" stays "a#b").
    - After removing any inline comment, if the whole value is wrapped in
      matching single or double quotes, remove those outer quotes.
    - Keys that appear before any section header belong to section "DEFAULT".
    - Duplicate keys in the same section: the last value wins.
    - Malformed lines (bad section header, missing '=', empty key) raise
      ValueError.
    \"\"\"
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
```

Find and fix the parsing bug. Return the complete corrected function (with any
helpers) as Python code.
"""

BUGFIX_2_TESTS = """\
class EvalTests(unittest.TestCase):
    def test_basic_sections_and_defaults(self):
        fn = ns["parse_ini"]
        text = "name = root\\n[server]\\nhost = localhost\\nport = 8080\\n"
        self.assertEqual(
            fn(text),
            {
                "DEFAULT": {"name": "root"},
                "server": {"host": "localhost", "port": "8080"},
            },
        )

    def test_quoted_markers_and_inline_comments(self):
        fn = ns["parse_ini"]
        text = (
            "; leading comment\\n"
            "[app]\\n"
            'greeting = "hello # world"  # trailing comment\\n'
            "pattern = 'a;b;c' ; another comment\\n"
            "raw = value#not-a-comment\\n"
            "spaced = value # comment\\n"
        )
        self.assertEqual(
            fn(text),
            {
                "app": {
                    "greeting": "hello # world",
                    "pattern": "a;b;c",
                    "raw": "value#not-a-comment",
                    "spaced": "value",
                }
            },
        )

    def test_duplicate_key_and_equals_in_value(self):
        fn = ns["parse_ini"]
        text = (
            "[db]\\n"
            "url = postgres://u@h/db?sslmode=require\\n"
            "url = postgres://u@h/db?sslmode=disable\\n"
        )
        self.assertEqual(
            fn(text),
            {"db": {"url": "postgres://u@h/db?sslmode=disable"}},
        )

    def test_quotes_removed_after_comment(self):
        fn = ns["parse_ini"]
        text = (
            "[x]\\n"
            'a = "quoted" # note\\n'
            "b = 'single'\\n"
            'c = "a;b # c"\\n'
        )
        self.assertEqual(
            fn(text),
            {"x": {"a": "quoted", "b": "single", "c": "a;b # c"}},
        )

    def test_malformed_raises(self):
        fn = ns["parse_ini"]
        for bad in ("[app\\nkey", "[ ]\\na=b", "=value", "[app]\\n=value"):
            with self.assertRaises(ValueError):
                fn(bad)
"""


def validate_bugfix_2(response: str) -> ValidationResult:
    code = extract_python_code(response)
    return run_python_unittest(code, BUGFIX_2_TESTS)


# ---------------------------------------------------------------------------
# Task 3: json_1 (strict structured config extraction)
# ---------------------------------------------------------------------------

JSON_1_SCHEMA_DESCRIPTION = """\
{
  "service": string,
  "environment": "development" | "staging" | "production",
  "image": string,
  "port": integer (1-65535),
  "replicas": integer (>= 1),
  "resources": {
    "memory": string,
    "cpu": number,
    "autoscaling": {
      "enabled": boolean,
      "max_replicas": integer (>= 1)
    }
  },
  "log_level": "debug" | "info" | "warning" | "error",
  "health_check": {
    "path": string,
    "interval_seconds": integer (>= 1)
  },
  "network": {
    "egress": "open" | "restricted"
  }
}"""

JSON_1_PROMPT = f"""\
Extract the deployment configuration from the text below into one JSON object.

Source text:
"The service 'billing-api' runs in the production environment using image
ghcr.io/acme/billing:2.4.1. It listens on port 8080, runs 3 replicas, and
requires 2Gi of memory and 1 CPU. Autoscaling is enabled with a maximum of 8
replicas. The log level is info. Health checks hit /healthz every 15 seconds.
Outbound network access is restricted."

Required JSON schema (exact keys at every level, no extra keys):
{JSON_1_SCHEMA_DESCRIPTION}

Return ONLY the JSON object, with no markdown fences and no surrounding prose.
"""

JSON_1_EXPECTED: dict[str, Any] = {
    "service": "billing-api",
    "environment": "production",
    "image": "ghcr.io/acme/billing:2.4.1",
    "port": 8080,
    "replicas": 3,
    "resources": {
        "memory": "2Gi",
        "cpu": 1,
        "autoscaling": {"enabled": True, "max_replicas": 8},
    },
    "log_level": "info",
    "health_check": {"path": "/healthz", "interval_seconds": 15},
    "network": {"egress": "restricted"},
}


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_exact_keys(
    obj: Any,
    expected: set[str],
    path: str,
    errors: list[str],
) -> bool:
    if not isinstance(obj, dict):
        errors.append(f"{path}: expected object")
        return False
    keys = set(obj.keys())
    if keys != expected:
        missing = sorted(expected - keys)
        extra = sorted(keys - expected)
        if missing:
            errors.append(f"{path}: missing keys {missing}")
        if extra:
            errors.append(f"{path}: unexpected keys {extra}")
        return False
    return True


def _parse_json_only(response: str) -> tuple[Any | None, str | None]:
    text = response.strip() if isinstance(response, str) else ""
    if not text:
        return None, "empty response"
    try:
        return json.loads(text), None
    except json.JSONDecodeError as exc:
        return None, f"response is not pure JSON: {exc}"


def validate_json_1_object(obj: Any) -> list[str]:
    errors: list[str] = []
    top_keys = {
        "service",
        "environment",
        "image",
        "port",
        "replicas",
        "resources",
        "log_level",
        "health_check",
        "network",
    }
    if not _check_exact_keys(obj, top_keys, "$", errors):
        return errors
    if not isinstance(obj["service"], str) or not obj["service"]:
        errors.append("$.service: expected non-empty string")
    if obj["environment"] not in ("development", "staging", "production"):
        errors.append("$.environment: invalid enum value")
    if not isinstance(obj["image"], str) or not obj["image"]:
        errors.append("$.image: expected non-empty string")
    if not _is_int(obj["port"]) or not (1 <= obj["port"] <= 65535):
        errors.append("$.port: expected integer in 1..65535")
    if not _is_int(obj["replicas"]) or obj["replicas"] < 1:
        errors.append("$.replicas: expected integer >= 1")

    resources = obj["resources"]
    if _check_exact_keys(resources, {"memory", "cpu", "autoscaling"}, "$.resources", errors):
        if not isinstance(resources["memory"], str) or not resources["memory"]:
            errors.append("$.resources.memory: expected non-empty string")
        if not _is_number(resources["cpu"]):
            errors.append("$.resources.cpu: expected number")
        autoscaling = resources["autoscaling"]
        if _check_exact_keys(
            autoscaling,
            {"enabled", "max_replicas"},
            "$.resources.autoscaling",
            errors,
        ):
            if not isinstance(autoscaling["enabled"], bool):
                errors.append("$.resources.autoscaling.enabled: expected boolean")
            if not _is_int(autoscaling["max_replicas"]) or autoscaling["max_replicas"] < 1:
                errors.append("$.resources.autoscaling.max_replicas: expected integer >= 1")

    if obj["log_level"] not in ("debug", "info", "warning", "error"):
        errors.append("$.log_level: invalid enum value")

    health = obj["health_check"]
    if _check_exact_keys(health, {"path", "interval_seconds"}, "$.health_check", errors):
        if not isinstance(health["path"], str) or not health["path"]:
            errors.append("$.health_check.path: expected non-empty string")
        if not _is_int(health["interval_seconds"]) or health["interval_seconds"] < 1:
            errors.append("$.health_check.interval_seconds: expected integer >= 1")

    network = obj["network"]
    if _check_exact_keys(network, {"egress"}, "$.network", errors):
        if network["egress"] not in ("open", "restricted"):
            errors.append("$.network.egress: invalid enum value")
    return errors


def _values_equal(actual: Any, expected: Any) -> bool:
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            return False
        return all(_values_equal(actual[key], expected[key]) for key in expected)
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual == expected
    if isinstance(expected, (int, float)):
        return _is_number(actual) and float(actual) == float(expected)
    return actual == expected


def validate_json_1(response: str) -> ValidationResult:
    obj, error = _parse_json_only(response)
    if error is not None:
        return ValidationResult(False, error)
    errors = validate_json_1_object(obj)
    if errors:
        return ValidationResult(False, "; ".join(errors)[:800])
    if not _values_equal(obj, JSON_1_EXPECTED):
        return ValidationResult(False, "JSON schema is valid but extracted values do not match source")
    return ValidationResult(True, None)


# ---------------------------------------------------------------------------
# Task 4: json_2 (multi-step tool-call plan as strict JSON array)
# ---------------------------------------------------------------------------

JSON_2_PROMPT = """\
Create a multi-step tool-call plan for this engineering task:

"Open app/config.py, change the line `TIMEOUT = 30` to `TIMEOUT = 60`, then
run `python -m unittest discover -s tests` to verify the change."

Return ONLY a raw JSON array (no markdown fences, no surrounding prose). Each
element must be an object with exactly two keys, "tool" and "arguments".

Allowed tools and their exact argument keys:
- "read_file": arguments = {"path": string}
- "run_command": arguments = {"command": string}
- "edit_file": arguments = {"path": string, "old": string, "new": string}

Every tool call must use one of those three tools and exactly the argument
keys listed for that tool (no extra keys, no missing keys).
"""

JSON_2_TOOL_ARGS = {
    "read_file": {"path"},
    "run_command": {"command"},
    "edit_file": {"path", "old", "new"},
}


def validate_json_2_object(obj: Any) -> list[str]:
    if not isinstance(obj, list):
        return ["$: expected JSON array"]
    if not obj:
        return ["$: plan array must not be empty"]
    errors: list[str] = []
    for index, item in enumerate(obj):
        path = f"$[{index}]"
        if not _check_exact_keys(item, {"tool", "arguments"}, path, errors):
            continue
        tool = item["tool"]
        if tool not in JSON_2_TOOL_ARGS:
            errors.append(f"{path}.tool: unknown tool {tool!r}")
            continue
        arguments = item["arguments"]
        expected_args = JSON_2_TOOL_ARGS[tool]
        if not _check_exact_keys(arguments, expected_args, f"{path}.arguments", errors):
            continue
        for key in sorted(expected_args):
            value = arguments[key]
            if not isinstance(value, str):
                errors.append(f"{path}.arguments.{key}: expected string")
            elif key in ("path", "command") and not value.strip():
                errors.append(f"{path}.arguments.{key}: expected non-empty string")
    return errors


def validate_json_2(response: str) -> ValidationResult:
    obj, error = _parse_json_only(response)
    if error is not None:
        return ValidationResult(False, error)
    errors = validate_json_2_object(obj)
    if errors:
        return ValidationResult(False, "; ".join(errors)[:800])
    return ValidationResult(True, None)


# ---------------------------------------------------------------------------
# Task 5: needle_8k (deterministic ~8K-token code context + buried token)
# ---------------------------------------------------------------------------

NEEDLE_TOKEN = "nx-7f3a9c2e41d8b650"
NEEDLE_MODULE_COUNT = 80


def _module_block(index: int) -> str:
    return "\n".join(
        [
            f"# module_{index:03d}.py",
            f'MODULE_NAME = "service_{index:03d}"',
            f"RETRY_LIMIT = {(index % 7) + 2}",
            "",
            f"def compute_backoff_{index:03d}(attempt: int) -> int:",
            f'    """Deterministic helper generated for module {index:03d}."""',
            f"    base = {(index % 11) + 1} * 25",
            "    delay = min(base * (2 ** max(attempt, 0)), 5000)",
            "    return delay",
            "",
            f"def normalize_key_{index:03d}(key: str) -> str:",
            f'    prefix = "svc-{index:03d}"',
            '    cleaned = key.strip().lower().replace(" ", "_")',
            '    return f"{prefix}:{cleaned}"',
            "",
        ]
    )


def _needle_block(index: int) -> str:
    return "\n".join(
        [
            f"# module_{index:03d}.py",
            f'MODULE_NAME = "service_{index:03d}"',
            f'DEPLOY_TOKEN = "{NEEDLE_TOKEN}"',
            'REGION = "us-east-1"',
            "TIMEOUT_SECONDS = 45",
            "",
            "def load_deployment_config() -> dict[str, str]:",
            '    """Return the deployment settings for this service module."""',
            "    return {",
            '        "deploy_token": DEPLOY_TOKEN,',
            '        "region": REGION,',
            '        "timeout_seconds": str(TIMEOUT_SECONDS),',
            "    }",
            "",
        ]
    )


def build_needle_context() -> tuple[str, str, int]:
    """Return (context_text, needle_token, needle_block_index).

    Deterministic: fixed module count, fixed templates, needle at ~60% depth.
    """
    needle_index = int(NEEDLE_MODULE_COUNT * 0.6)
    blocks = []
    for index in range(NEEDLE_MODULE_COUNT):
        if index == needle_index:
            blocks.append(_needle_block(index))
        else:
            blocks.append(_module_block(index))
    return "\n".join(blocks), NEEDLE_TOKEN, needle_index


def build_needle_prompt() -> tuple[str, str]:
    context, needle, needle_index = build_needle_context()
    prompt = (
        "Below is a deterministic excerpt from a Python codebase "
        f"({NEEDLE_MODULE_COUNT} modules).\n\n"
        f"```python\n{context}\n```\n\n"
        f"In module_{needle_index:03d}.py, what is the exact value assigned to "
        f"DEPLOY_TOKEN? Reply with only that exact value, without quotes or "
        "any extra text."
    )
    return prompt, needle


_NEEDLE_PROMPT, _NEEDLE_VALUE = build_needle_prompt()


def validate_needle_8k(response: str) -> ValidationResult:
    if not isinstance(response, str):
        return ValidationResult(False, "empty response")
    if _NEEDLE_VALUE in response:
        return ValidationResult(True, None)
    return ValidationResult(False, "exact needle value not present in response")


# ---------------------------------------------------------------------------
# Task 6: multiturn_2 (2-turn parse_semver implementation + simulated failure)
# ---------------------------------------------------------------------------

MULTITURN_PROMPT = """\
Write Python code implementing:

def parse_semver(version: str) -> tuple[int, int, int, str]:
    ...

Rules:
- A version is MAJOR.MINOR.PATCH with optional "-PRERELEASE" and optional
  "+BUILD".
- MAJOR, MINOR and PATCH are decimal integers. Reject missing parts, extra
  dots, signs, whitespace, or non-digits.
- Leading zeros in numeric core parts are invalid (only "0" itself is allowed).
- If "-PRERELEASE" is present, PRERELEASE must be non-empty and is returned as
  the fourth tuple element; otherwise it is "".
- If "+BUILD" is present, BUILD must be non-empty and is ignored in the return
  value.
- Invalid input must raise ValueError.

Return only raw Python code (no markdown fences, no explanations).
"""

MULTITURN_FOLLOW_UP = """\
Running the test suite on your implementation fails with:

AssertionError: parse_semver('1.2.3-rc.1+build.7') returned (1, 2, 3, 'rc.1+build.7'), expected (1, 2, 3, 'rc.1')
AssertionError: parse_semver('1.2.3+build.7') raised ValueError, expected (1, 2, 3, '')

Fix the implementation so that build metadata after '+' is accepted and
ignored for versions with or without a prerelease, while still rejecting empty
build metadata (e.g. '1.2.3+') or empty prerelease (e.g. '1.2.3-') with
ValueError. Preserve all previously required validation behavior.

Return the complete corrected implementation as raw Python code only.
"""

MULTITURN_TESTS = """\
class EvalTests(unittest.TestCase):
    def test_basic_and_build_metadata(self):
        fn = ns["parse_semver"]
        self.assertEqual(fn("1.2.3"), (1, 2, 3, ""))
        self.assertEqual(fn("1.2.3+build.7"), (1, 2, 3, ""))
        self.assertEqual(fn("0.0.0"), (0, 0, 0, ""))

    def test_prerelease(self):
        fn = ns["parse_semver"]
        self.assertEqual(fn("1.2.3-alpha"), (1, 2, 3, "alpha"))
        self.assertEqual(fn("1.2.3-rc.1"), (1, 2, 3, "rc.1"))
        self.assertEqual(fn("1.2.3-rc.1+build.7"), (1, 2, 3, "rc.1"))
        self.assertEqual(fn("1.2.3-rc+build"), (1, 2, 3, "rc"))

    def test_invalid_raises(self):
        fn = ns["parse_semver"]
        bad_versions = [
            "",
            "1.2",
            "1.2.3.4",
            "a.b.c",
            "01.2.3",
            "1.02.3",
            "1.2.03",
            "1.2.-3",
            "1.2.3-",
            "1.2.3+",
            "1.2.3-rc+",
            " 1.2.3",
            "1.2.3 ",
            "v1.2.3",
        ]
        for bad in bad_versions:
            with self.assertRaises(ValueError, msg=f"expected ValueError for {bad!r}"):
                fn(bad)
"""


def validate_multiturn_2(response: str) -> ValidationResult:
    code = extract_python_code(response)
    return run_python_unittest(code, MULTITURN_TESTS)


# ---------------------------------------------------------------------------
# Task 7: format_strict (raw Python only, zero fences, zero prose)
# ---------------------------------------------------------------------------

FORMAT_STRICT_PROMPT = """\
Provide ONLY raw Python source code implementing:

def is_valid_ipv4(s: str) -> bool:
    ...

Rules:
- Return True if s is a valid dotted-decimal IPv4 address, otherwise False.
- Must be exactly four decimal octets separated by '.'.
- Each octet must be 0-255 inclusive, written without leading zeros (so "0"
  is valid and "01" is invalid).
- No whitespace, signs, CIDR suffix, port, or other characters are allowed.
- Return a bool for any string input.

Output requirements: ONLY raw Python code. No markdown fences (no ```), no
backticks, no explanations, no prose before or after the code.
"""

FORMAT_STRICT_TESTS = """\
class EvalTests(unittest.TestCase):
    def test_valid_addresses(self):
        fn = ns["is_valid_ipv4"]
        for value in ["0.0.0.0", "255.255.255.255", "192.168.1.1", "10.0.0.1", "1.2.3.4"]:
            self.assertIs(fn(value), True, msg=f"expected True for {value!r}")

    def test_invalid_addresses(self):
        fn = ns["is_valid_ipv4"]
        bad = [
            "",
            "256.0.0.1",
            "1.2.3",
            "1.2.3.4.5",
            "01.2.3.4",
            "1.2.3.04",
            "1.2.3.4 ",
            " 1.2.3.4",
            "1.2.3.4\\n",
            "1.2.3.-1",
            "1.2.3.a",
            "1..2.3",
            "1.2.3.4/24",
            "1.2.3.4:80",
        ]
        for value in bad:
            self.assertIs(fn(value), False, msg=f"expected False for {value!r}")
"""


def validate_format_strict(response: str) -> ValidationResult:
    if not isinstance(response, str) or not response.strip():
        return ValidationResult(False, "empty response")
    if "```" in response or "~~~" in response:
        return ValidationResult(False, "response contains markdown fences")
    return run_python_unittest(response.strip(), FORMAT_STRICT_TESTS)


# ---------------------------------------------------------------------------
# Task registry
# ---------------------------------------------------------------------------

TASKS: list[Task] = [
    Task(
        id="bugfix_1",
        description="Fix subtle edge-case bug in merge_ranges",
        prompt=BUGFIX_1_PROMPT,
        validate=validate_bugfix_1,
    ),
    Task(
        id="bugfix_2",
        description="Fix parsing bug in INI parser",
        prompt=BUGFIX_2_PROMPT,
        validate=validate_bugfix_2,
    ),
    Task(
        id="json_1",
        description="Extract strict deployment config JSON",
        prompt=JSON_1_PROMPT,
        validate=validate_json_1,
    ),
    Task(
        id="json_2",
        description="Produce strict multi-step tool-call plan JSON",
        prompt=JSON_2_PROMPT,
        validate=validate_json_2,
    ),
    Task(
        id="needle_8k",
        description="Find buried config token in ~8K-token code context",
        prompt=_NEEDLE_PROMPT,
        validate=validate_needle_8k,
    ),
    Task(
        id="multiturn_2",
        description="Fix parse_semver edge case after simulated AssertionError",
        prompt=MULTITURN_PROMPT,
        validate=validate_multiturn_2,
        follow_up=MULTITURN_FOLLOW_UP,
    ),
    Task(
        id="format_strict",
        description="Output raw Python only for is_valid_ipv4",
        prompt=FORMAT_STRICT_PROMPT,
        validate=validate_format_strict,
    ),
]

TASK_BY_ID: dict[str, Task] = {task.id: task for task in TASKS}


def get_task(task_id: str) -> Task:
    return TASK_BY_ID[task_id]
