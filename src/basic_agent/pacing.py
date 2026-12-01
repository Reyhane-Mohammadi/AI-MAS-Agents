from __future__ import annotations

import asyncio
import os
import time
from collections import deque
from typing import Any

import openai
from langchain_core.callbacks import AsyncCallbackHandler


class Pacer:
    """Sliding-window throttle on TOKENS (in+out) and REQUESTS.

    `acquire_for_run()` reserves `reserve` tokens *before* the call issues,
    so N concurrent callers can't slip through the same window. `release_for_run()`
    adjusts the reservation to actual usage. Deduped by run_id so nested
    `delegate_research` calls that attach a second callback don't double-count.
    """

    def __init__(
        self, tpm=8000, rpm=30, tpd=200_000, rpd=1000,
        safety=0.85, reserve=1500,
    ):
        self.tpm_budget = int(tpm * safety)
        self.rpm_budget = int(rpm * safety)
        self.tpd_budget = int(tpd * safety)
        self.rpd_budget = int(rpd * safety)
        self.reserve = reserve
        self._lock = asyncio.Lock()
        self._next_id = 0
        self._reservations: dict[int, tuple[float, int]] = {}
        self._events: deque[tuple[float, int]] = deque()
        self._active_runs: set[str] = set()
        self._last_log = 0.0

    def _prune(self, now):
        while self._events and now - self._events[0][0] > 86400:
            self._events.popleft()

    def _stats(self, now, window):
        tokens = reqs = 0
        for s, t in self._events:
            if now - s <= window:
                tokens += t
                reqs += 1
        return tokens, reqs

    async def acquire_for_run(self, run_id):
        if run_id is not None:
            if run_id in self._active_runs:
                return None
            self._active_runs.add(run_id)
        while True:
            async with self._lock:
                now = time.monotonic()
                self._prune(now)
                day_tok, day_req = self._stats(now, 86400)
                if day_tok + self.reserve > self.tpd_budget:
                    raise RuntimeError(
                        f"Daily token budget nearly exhausted "
                        f"({day_tok:,}/{self.tpd_budget:,})."
                    )
                if day_req + 1 > self.rpd_budget:
                    raise RuntimeError(
                        f"Daily request budget nearly exhausted "
                        f"({day_req:,}/{self.rpd_budget:,})."
                    )
                min_tok, min_req = self._stats(now, 60)
                reserved_tok = sum(t for _, t in self._reservations.values())
                inflight_req = len(self._reservations)
                if (min_tok + reserved_tok + self.reserve <= self.tpm_budget
                        and min_req + inflight_req + 1 <= self.rpm_budget):
                    rid = self._next_id
                    self._next_id += 1
                    self._reservations[rid] = (now, self.reserve)
                    return rid
                stamps = [s for s, _ in self._events if now - s <= 60]
                wait = (60 - (now - min(stamps)) + 0.5) if stamps else 5.0
                if now - self._last_log > 5.0:
                    print(f"  [pace] min {min_tok}+{reserved_tok}/"
                          f"{self.tpm_budget}tok "
                          f"{min_req}+{inflight_req}/{self.rpm_budget}req | "
                          f"day {day_tok}/{self.tpd_budget}tok | "
                          f"sleep {wait:.1f}s")
                    self._last_log = now
            await asyncio.sleep(wait)

    def release_for_run(self, run_id, rid, tokens):
        if run_id is not None:
            self._active_runs.discard(run_id)
        if rid is None:
            return
        entry = self._reservations.pop(rid, None)
        if entry is None:
            return
        _, reserved = entry
        actual = reserved if tokens is None else max(int(tokens), 0)
        self._events.append((time.monotonic(), actual))


class PacingCallback(AsyncCallbackHandler):
    def __init__(self, pacer):
        self.pacer = pacer
        self._rids: dict[str, int | None] = {}

    async def on_chat_model_start(self, serialized, messages, *,
                                  run_id=None, **kwargs: Any) -> None:
        key = str(run_id) if run_id is not None else None
        rid = await self.pacer.acquire_for_run(key)
        if key is not None:
            self._rids[key] = rid

    async def on_llm_end(self, response, *, run_id=None, **kwargs: Any) -> None:
        key = str(run_id) if run_id is not None else None
        rid = self._rids.pop(key, None) if key is not None else None
        tokens = self._extract_tokens(response)
        self.pacer.release_for_run(key, rid, tokens)

    async def on_llm_error(self, error, *, run_id=None, **kwargs: Any) -> None:
        key = str(run_id) if run_id is not None else None
        rid = self._rids.pop(key, None) if key is not None else None
        self.pacer.release_for_run(key, rid, 0)

    @staticmethod
    def _extract_tokens(response):
        llm_out = getattr(response, "llm_output", None) or {}
        usage = llm_out.get("token_usage") or {}
        total = (usage.get("prompt_tokens", 0)
                 + usage.get("completion_tokens", 0))
        if total:
            return total
        if getattr(response, "generations", None):
            for gen_list in response.generations:
                for gen in gen_list:
                    msg = getattr(gen, "message", None)
                    u = getattr(msg, "usage_metadata", None) if msg else None
                    if u:
                        total += u.get("input_tokens", 0)
                        total += u.get("output_tokens", 0)
        return total or None


_pacer: Pacer | None = None


def _build_pacer_from_env():
    return Pacer(
        tpm=int(os.environ.get("GROQ_TPM", "8000")),
        rpm=int(os.environ.get("GROQ_RPM", "30")),
        tpd=int(os.environ.get("GROQ_TPD", "200000")),
        rpd=int(os.environ.get("GROQ_RPD", "1000")),
        safety=float(os.environ.get("GROQ_SAFETY", "0.85")),
        reserve=int(os.environ.get("GROQ_RESERVE", "1500")),
    )


def get_pacer():
    global _pacer
    if _pacer is None:
        _pacer = _build_pacer_from_env()
    return _pacer


def reset_pacer():
    global _pacer
    _pacer = _build_pacer_from_env()
    return _pacer


_USAGE = {"in": 0, "out": 0, "calls": 0}


def track(messages):
    for m in messages:
        u = getattr(m, "usage_metadata", None)
        if u:
            _USAGE["in"] += u.get("input_tokens", 0)
            _USAGE["out"] += u.get("output_tokens", 0)
            _USAGE["calls"] += 1


def reset_usage():
    _USAGE.update({"in": 0, "out": 0, "calls": 0})


def _retry_after(e):
    resp = getattr(e, "response", None)
    if resp is None:
        return None
    try:
        h = getattr(resp, "headers", {}) or {}
        v = h.get("retry-after") or h.get("Retry-After")
        return float(v) if v is not None else None
    except Exception:
        return None


async def invoke_with_retry(runnable, payload, config=None, attempts=8):
    pacer = get_pacer()
    cfg = dict(config or {})
    cbs = list(cfg.get("callbacks") or [])
    if not any(isinstance(cb, PacingCallback) for cb in cbs):
        cbs.append(PacingCallback(pacer))
    cfg["callbacks"] = cbs
    delay = 5.0
    for i in range(attempts):
        try:
            return await runnable.ainvoke(payload, config=cfg)
        except openai.RateLimitError as e:
            if i == attempts - 1:
                raise
            ra = _retry_after(e)
            wait = max(ra if ra is not None else delay, delay)
            print(f"  [429] attempt {i + 1}/{attempts}; waiting {wait:.0f}s")
            await asyncio.sleep(wait)
            delay = min(delay * 2, 60.0)
