#!/usr/bin/env python3
"""Run the deterministic 7-task quality + speed eval against a local endpoint.

Python 3 standard library only. Talks to an OpenAI-compatible
``/v1/chat/completions`` streaming endpoint and writes a JSON report with
per-task pass/fail, wall time, TTFT, token counts, and throughput.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.tasks import TASKS, Task, ValidationResult  # noqa: E402


def _round_or_none(value: float | None, digits: int = 6) -> float | None:
    if value is None:
        return None
    return round(float(value), digits)


def _post_stream(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    api_key: str,
    timeout: float,
    max_tokens: int,
) -> dict[str, Any]:
    """Send one streaming chat-completions request and collect metrics."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "temperature": 0.0,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
    }
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Authorization": f"Bearer {api_key}",
        },
    )

    start = time.perf_counter()
    first_token_at: float | None = None
    text_parts: list[str] = []
    usage: dict[str, Any] = {}

    def handle_object(obj: Any) -> str | None:
        nonlocal first_token_at
        if not isinstance(obj, dict):
            return None
        if "error" in obj:
            raise RuntimeError(f"server error: {obj['error']}")
        if isinstance(obj.get("usage"), dict):
            usage.update(obj["usage"])
        choices = obj.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                if not isinstance(choice, dict):
                    continue
                delta = choice.get("delta")
                if isinstance(delta, dict):
                    content = delta.get("content")
                    reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                    if first_token_at is None and (content or reasoning):
                        first_token_at = time.perf_counter()
                    if isinstance(content, str) and content:
                        text_parts.append(content)
                message = choice.get("message")
                if isinstance(message, dict):
                    content = message.get("content")
                    if first_token_at is None and isinstance(content, str) and content:
                        first_token_at = time.perf_counter()
                    if isinstance(content, str) and content:
                        text_parts.append(content)
        return "DONE"

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            content_type = response.headers.get("Content-Type", "")
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                if line.startswith("data:"):
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        obj = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    handle_object(obj)
                elif line.startswith("{"):
                    # Non-streaming JSON fallback some local servers emit.
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    handle_object(obj)
                elif "text/event-stream" not in content_type:
                    continue
            end = time.perf_counter()
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", errors="replace").strip()
        except Exception:  # pragma: no cover - defensive
            body = ""
        detail = f"HTTP {exc.code}"
        if body:
            detail += f": {body[:400]}"
        raise RuntimeError(detail) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"connection error: {exc.reason}") from exc

    wall_time_s = end - start
    ttft_s = (first_token_at - start) if first_token_at is not None else wall_time_s
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    if not isinstance(prompt_tokens, int) or isinstance(prompt_tokens, bool):
        prompt_tokens = None
    if not isinstance(completion_tokens, int) or isinstance(completion_tokens, bool):
        completion_tokens = None
    return {
        "text": "".join(text_parts),
        "wall_time_s": wall_time_s,
        "ttft_s": ttft_s,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }


def run_task(
    task: Task,
    base_url: str,
    model: str,
    api_key: str,
    timeout: float,
    max_tokens: int,
) -> dict[str, Any]:
    """Execute one task (including optional second turn) and validate output."""
    messages: list[dict[str, str]] = [{"role": "user", "content": task.prompt}]
    total_wall = 0.0
    first_ttft: float | None = None
    total_gen_time = 0.0
    prompt_tokens_total = 0
    completion_tokens_total = 0
    saw_usage = True
    final_text = ""
    error: str | None = None

    turns = 2 if task.follow_up else 1
    for turn_index in range(turns):
        if turn_index == 1:
            messages.append({"role": "assistant", "content": final_text})
            messages.append({"role": "user", "content": task.follow_up or ""})
        try:
            result = _post_stream(
                base_url=base_url,
                model=model,
                messages=messages,
                api_key=api_key,
                timeout=timeout,
                max_tokens=max_tokens,
            )
        except Exception as exc:  # noqa: BLE001 - report any request failure
            error = f"{type(exc).__name__}: {exc}"
            break

        total_wall += float(result["wall_time_s"])
        if first_ttft is None:
            first_ttft = float(result["ttft_s"])
        total_gen_time += max(float(result["wall_time_s"]) - float(result["ttft_s"]), 0.0)
        if result["prompt_tokens"] is None or result["completion_tokens"] is None:
            saw_usage = False
        else:
            prompt_tokens_total += result["prompt_tokens"]
            completion_tokens_total += result["completion_tokens"]
        final_text = result["text"]

    passed = False
    if error is None:
        validation: ValidationResult = task.validate(final_text)
        passed = validation.passed
        if not validation.passed:
            error = validation.error or "validation failed"

    if saw_usage:
        prompt_tokens: int | None = prompt_tokens_total
        completion_tokens: int | None = completion_tokens_total
    else:
        prompt_tokens = None
        completion_tokens = None

    if completion_tokens is not None and total_gen_time > 0:
        gen_tok_per_s: float | None = round(completion_tokens / total_gen_time, 4)
    else:
        gen_tok_per_s = None

    return {
        "name": task.id,
        "description": task.description,
        "passed": passed,
        "wall_time_s": round(total_wall, 6),
        "ttft_s": _round_or_none(first_ttft),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "gen_tok_per_s": gen_tok_per_s,
        "error": error,
    }


def _average(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def summarize_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    total_count = len(results)
    pass_count = sum(1 for item in results if item.get("passed") is True)
    wall_values = [
        float(item["wall_time_s"])
        for item in results
        if isinstance(item.get("wall_time_s"), (int, float))
        and not isinstance(item.get("wall_time_s"), bool)
    ]
    gen_values = [
        float(item["gen_tok_per_s"])
        for item in results
        if isinstance(item.get("gen_tok_per_s"), (int, float))
        and not isinstance(item.get("gen_tok_per_s"), bool)
    ]
    ttft_values = [
        float(item["ttft_s"])
        for item in results
        if isinstance(item.get("ttft_s"), (int, float))
        and not isinstance(item.get("ttft_s"), bool)
    ]
    total_wall = sum(wall_values)
    needle_ttft = None
    for item in results:
        if item.get("name") == "needle_8k":
            value = item.get("ttft_s")
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                needle_ttft = float(value)
            break
    return {
        "pass_count": pass_count,
        "total_count": total_count,
        "pass_rate": round(pass_count / total_count, 6) if total_count else 0.0,
        "total_wall_time_s": round(total_wall, 6),
        "avg_wall_time_s": _round_or_none(
            total_wall / total_count if total_count else None
        ),
        "avg_gen_tok_per_s": _round_or_none(_average(gen_values), 4),
        "avg_ttft_s": _round_or_none(_average(ttft_values)),
        "needle_8k_ttft_s": _round_or_none(needle_ttft),
    }


def run_eval(
    base_url: str,
    model: str,
    api_key: str = "dummy",
    timeout: float = 120.0,
    max_tokens: int = 2048,
    tasks: list[Task] | None = None,
) -> dict[str, Any]:
    """Run all tasks and return the structured report dictionary."""
    task_list = list(tasks) if tasks is not None else list(TASKS)
    results = [
        run_task(
            task=task,
            base_url=base_url,
            model=model,
            api_key=api_key,
            timeout=timeout,
            max_tokens=max_tokens,
        )
        for task in task_list
    ]
    return {
        "target_model": model,
        "base_url": base_url,
        "timestamp": datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
        "summary": summarize_results(results),
        "tasks": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the 7-task quality + speed eval against an OpenAI-compatible endpoint."
    )
    parser.add_argument(
        "--base-url",
        required=True,
        help="OpenAI-compatible base URL including /v1, e.g. http://127.0.0.1:8081/v1",
    )
    parser.add_argument("--model", required=True, help="Model name to send in requests.")
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output JSON report path, e.g. benchmarks/<target>/eval.json",
    )
    parser.add_argument(
        "--api-key",
        default="dummy",
        help="Bearer token for Authorization header (default: dummy).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Per-request socket timeout in seconds (default: 120).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=2048,
        help="max_tokens sent with each request (default: 2048).",
    )
    args = parser.parse_args(argv)

    report = run_eval(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        timeout=args.timeout,
        max_tokens=args.max_tokens,
    )

    output_path: Path = args.output
    if output_path.parent:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    summary = report["summary"]
    for item in report["tasks"]:
        status = "PASS" if item["passed"] else "FAIL"
        wall = item["wall_time_s"]
        ttft = item["ttft_s"]
        gen = item["gen_tok_per_s"]
        ttft_text = f"{ttft:.3f}s" if isinstance(ttft, (int, float)) else "n/a"
        line = f"{item['name']:<14} {status}  wall={wall:.3f}s  ttft={ttft_text}  gen={gen if gen is not None else 'n/a'} tok/s"
        if item.get("error"):
            line += f"  error={item['error']}"
        print(line)
    print(
        f"Summary: {summary['pass_count']}/{summary['total_count']} passed "
        f"(rate={summary['pass_rate']:.3f}), total_wall={summary['total_wall_time_s']:.3f}s, "
        f"avg_ttft={summary['avg_ttft_s']}s, needle_8k_ttft={summary['needle_8k_ttft_s']}s"
    )
    print(f"Wrote report: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
