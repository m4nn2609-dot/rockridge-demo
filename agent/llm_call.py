"""Token-aware rate limiting and a development response cache for LLM calls.

TokenBudget
    Groq limits each model by tokens per minute (TPM) and requests per minute
    (RPM). A fixed requests-per-second cap has to assume the worst-case call
    size, so it wastes budget when calls are small. TokenBudget keeps a 60 s
    sliding window of *actual* token usage per model, reserves an estimate
    (running average of recent calls) before each call, and corrects it with
    the real usage afterwards. Calls go out as fast as the budget allows.

Dev cache (DEV_CACHE=1)
    temperature=0 calls are effectively deterministic, so during development an
    unchanged prompt can be answered from a local SQLite cache. Cached results
    are flagged so the evaluator can refuse to report their latency. Never
    enable it for benchmark runs.
"""

import asyncio
import hashlib
import json
import os
import pickle
import sqlite3
import time
from collections import deque
from pathlib import Path

CACHE_PATH = Path(__file__).resolve().parent.parent / ".dev_cache.sqlite"


class TokenBudget:
    def __init__(self, tpm: int, rpm: int, safety: float = 0.9, first_estimate: int = 800):
        self.tpm = int(tpm * safety)
        self.rpm = int(rpm * safety)
        self.window: deque[list] = deque()  # [timestamp, tokens] entries, mutable for correction
        self.recent: deque[int] = deque([first_estimate], maxlen=20)
        self.lock = asyncio.Lock()

    def _trim(self, now: float) -> None:
        while self.window and now - self.window[0][0] >= 60:
            self.window.popleft()

    @property
    def estimate(self) -> int:
        return int(sum(self.recent) / len(self.recent) * 1.2)  # small margin over the average

    async def reserve(self) -> list:
        while True:
            async with self.lock:
                now = time.monotonic()
                self._trim(now)
                used = sum(t for _, t in self.window)
                if used + self.estimate <= self.tpm and len(self.window) < self.rpm:
                    entry = [now, self.estimate]
                    self.window.append(entry)
                    return entry
                # Wait until the oldest entry leaves the window (at least a short tick).
                wait = 60 - (now - self.window[0][0]) if self.window else 0.1
            await asyncio.sleep(max(wait, 0.05))

    def settle(self, entry: list, actual_tokens: int) -> None:
        entry[1] = actual_tokens  # replace the estimate with real usage
        if actual_tokens:
            self.recent.append(actual_tokens)


# Groq free-tier limits for the models we use (tokens/min, requests/min).
_BUDGETS: dict[str, TokenBudget] = {}
LIMITS = {"default": (int(os.getenv("GROQ_TPM", "8000")), int(os.getenv("GROQ_RPM", "30")))}


def budget_for(model: str) -> TokenBudget:
    if model not in _BUDGETS:
        from agent.models import is_local
        tpm, rpm = (10**9, 10**6) if is_local() else LIMITS.get(model, LIMITS["default"])
        _BUDGETS[model] = TokenBudget(tpm, rpm)
    return _BUDGETS[model]


def _cache_db() -> sqlite3.Connection:
    db = sqlite3.connect(CACHE_PATH)
    db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value BLOB)")
    return db


def _key(model: str, kind: str, messages) -> str:
    return hashlib.sha256(json.dumps([model, kind, messages], default=str).encode()).hexdigest()


async def call(runnable, messages, *, model: str, kind: str, usage_of) -> tuple[object, bool]:
    """Invoke `runnable` under the model's token budget. Returns (result, from_cache).

    `usage_of(result)` must return the call's total token count.
    """
    use_cache = os.getenv("DEV_CACHE") == "1"
    if use_cache:
        key = _key(model, kind, messages)
        with _cache_db() as db:
            row = db.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
        if row:
            return pickle.loads(row[0]), True

    budget = budget_for(model)
    entry = await budget.reserve()
    try:
        result = await runnable.ainvoke(messages)
    except Exception:
        budget.settle(entry, budget.estimate)  # a failed call may still have used tokens
        raise
    budget.settle(entry, usage_of(result))

    if use_cache:
        with _cache_db() as db:
            db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, pickle.dumps(result)))
    return result, False
