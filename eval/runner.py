"""Shared by the evaluation scripts: a result cache and rate-limited Groq calls.

Groq's free tier allows (per model) 10 requests a minute, 8,000 tokens a minute and
100 requests a day (https://console.groq.com/docs/rate-limits, read 2026-12-22). So:

- Every LLM result is cached in eval/results/cache/. A rerun only makes the calls that
  are missing, and a run stopped by the daily limit carries on where it stopped.
- Calls are paced to stay under the per-minute limits. If Groq still says "slow down",
  we wait and retry ourselves (the client's own retries are off), and only the attempt
  that succeeded is timed. So latency numbers never include time spent waiting for the
  rate limit.
"""

import asyncio
import json
import re
import time
from collections import deque
from pathlib import Path

import groq
from langchain_core.callbacks import get_usage_metadata_callback

RESULTS = Path(__file__).parent / "results"
CACHE = RESULTS / "cache"

RPM, TPM = 10, 8000  # free-tier per-minute limits, per model


class QuotaExhausted(Exception):
    """The daily request or token limit is used up: stop and rerun later."""


class Cache:
    """A JSON-lines file of {"key": ..., ...} rows, loaded into a dict."""

    def __init__(self, name: str) -> None:
        CACHE.mkdir(parents=True, exist_ok=True)
        self.path = CACHE / f"{name}.jsonl"
        self.rows: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.rows[row["key"]] = row

    def get(self, key: str) -> dict | None:
        return self.rows.get(key)

    def put(self, key: str, row: dict) -> dict:
        row = {"key": key, **row}
        self.rows[key] = row
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row


class Pacer:
    """Waits before a call so the last minute's requests and tokens stay under the limit."""

    def __init__(self) -> None:
        self.log: dict[str, deque] = {}

    async def wait(self, model: str, expected_tokens: int) -> None:
        log = self.log.setdefault(model, deque())
        while True:
            now = time.monotonic()
            while log and now - log[0][0] > 60:
                log.popleft()
            used = sum(tokens for _, tokens in log)
            if len(log) < RPM - 1 and used + expected_tokens < TPM * 0.9:
                return
            await asyncio.sleep(1)

    def record(self, model: str, tokens: int) -> None:
        self.log.setdefault(model, deque()).append((time.monotonic(), tokens))


PACER = Pacer()


async def timed_call(model: str, make_call, expected_tokens: int = 2500) -> dict:
    """Run one LLM call under the pacer. Returns {"result", "ms", "tokens_in",
    "tokens_out", "rate_limit_retries"}. Raises QuotaExhausted on a daily limit."""
    retries = 0
    while True:
        await PACER.wait(model, expected_tokens)
        started = time.perf_counter()
        try:
            with get_usage_metadata_callback() as usage:
                result = await make_call()
        except groq.RateLimitError as exc:
            message = str(exc)
            PACER.record(model, expected_tokens)
            if "per day" in message or "(RPD)" in message or "(TPD)" in message:
                raise QuotaExhausted(message) from exc
            retries += 1
            if retries > 8:
                raise
            await asyncio.sleep(_retry_after(message))
            continue
        ms = (time.perf_counter() - started) * 1000
        tokens_in = sum(u.get("input_tokens", 0) for u in usage.usage_metadata.values())
        tokens_out = sum(u.get("output_tokens", 0) for u in usage.usage_metadata.values())
        PACER.record(model, tokens_in + tokens_out)
        return {
            "result": result,
            "ms": round(ms),
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "rate_limit_retries": retries,
        }


def _retry_after(message: str) -> float:
    """Groq says "Please try again in 794.99ms" or "in 1m2.5s"."""
    m = re.search(r"try again in (?:(\d+)m)?([\d.]+)(ms|s)", message)
    if not m:
        return 10.0
    minutes, value, unit = m.groups()
    seconds = float(value) / (1000 if unit == "ms" else 1)
    return seconds + 60 * int(minutes or 0) + 0.5
