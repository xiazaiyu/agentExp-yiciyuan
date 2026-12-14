"""High-throughput, cache-friendly, multi-client adaptive bulk document reading.

Designed for large corpora (tens to hundreds of thousands of papers) shared across multiple
independent users hitting the same rate-limited or reverse-proxied LLM gateway:

1. **No online maintenance / SQLite bottleneck**: writes append-only JSONL checkpoints
   (``papers_done.jsonl``, ``reviews_done.jsonl``, ``failures.jsonl``) with exact paper- and
   unit-level resume. Import one or many teammates' output folders into SQLite offline via
   :func:`import_bulk_to_library` (``agentexp import-bulk``).
2. **Cache-friendly 3-tier priority scheduler** (lazy file feeder -> constant RAM):
   - Priority 0: continuation windows (``w1..wN``) of already-started papers, reusing the hot
     per-paper ``<document_context>`` prompt cache written by ``w0`` immediately.
   - Priority 1: cross-paper isolated small-batch reviews (default ``batch_size=3``), keeping
     the review system-prompt prefix warm and memory bounded.
   - Priority 2: opening window (``w0``) of new papers, fed lazily on demand.
3. **Decentralized multi-client adaptive concurrency (TTFB + Error Hybrid AIMD)**:
   - Starts gently (default ``start=16``) with wide elastic bounds (``min=4``, ``max=600``)
     so multiple independent teammates can launch together without thundering-herd collisions,
     automatically share capacity fairly while co-running, and elastically expand up to full
     off-peak/nighttime capacity (e.g. 240 daytime, 400–600 off-peak) once others finish.
   - Defaults to SSE streaming (``stream=True``) so long-reasoning models defeat reverse-proxy
     non-streaming response timeouts and expose accurate per-call time-to-first-byte (TTFB)
     signals before proxy disconnects cascade.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import re
import signal
import statistics
import time
from collections import Counter, deque
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from agentexp.evaluation.review import (
    _BATCH_SYSTEM_PROMPT,
    _BATCH_USER_PROMPT,
    CRITERIA,
    DEFAULT_BATCH_SIZE,
    _BatchReviewOut,
    _build_review,
    _evidence,
    _format_conditions,
    _ReviewOut,
    review_language_clause,
)
from agentexp.evaluation.review import (
    _SYSTEM_PROMPT as _REV_SYSTEM_PROMPT,
)
from agentexp.evaluation.review import (
    _USER_PROMPT as _REV_USER_PROMPT,
)
from agentexp.formation.base import DEFAULT_LANGUAGE, language_help
from agentexp.formation.checks import check_candidate
from agentexp.formation.document import (
    _DOC_ANALYSIS_BLOCK,
    _DOC_CONDITION_BLOCK,
    _DOMAIN_HELP,
    _PUBLISHED_HELP,
    DocumentFormer,
    _grounding_problem,
    _LessonOut,
    _norm,
    _ProcedureOut,
    _ReadOut,
    _render,
    _stated_date,
    build_anchor_context,
    normalize_domain,
)
from agentexp.formation.document import (
    _SYSTEM_PROMPT as _DOC_SYSTEM_PROMPT,
)
from agentexp.formation.document import (
    _USER_PROMPT as _DOC_USER_PROMPT,
)
from agentexp.io.documents import (
    DOCUMENT_EXTENSIONS,
    DocumentError,
    ReadLimitError,
    discover_documents,
    document_info,
    read_file,
    to_trajectory,
)
from agentexp.library import ExperienceLibrary
from agentexp.llm.base import ScriptedLLM, _extract_json
from agentexp.llm.openai_compat import OpenAICompatLLM, _extract_usage_details
from agentexp.llm.specs import llm_from_spec
from agentexp.model import Cost, ExperienceUnit, Review, Trajectory, parse_source_time
from agentexp.text import _CJK_RUN, STOPWORDS

T = TypeVar("T", bound=BaseModel)
Zone = Literal["green", "yellow", "red", "fixed"]

DEFAULT_START_CONCURRENCY = 16
DEFAULT_MIN_CONCURRENCY = 4
DEFAULT_MAX_CONCURRENCY = 600


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil(pct / 100.0 * len(sorted_vals))) - 1))
    return sorted_vals[idx]


def _normalize_source_key(path_or_source: str | Path) -> str:
    p = Path(path_or_source)
    with suppress(OSError):
        return p.resolve().as_posix()
    return p.as_posix()


def _clamp_max_concurrency_for_fds(
    max_concurrency: int, min_concurrency: int
) -> tuple[int, str | None]:
    """Ensure OS open-file limits can support ``max_concurrency`` sockets safely."""
    try:
        import resource
    except ImportError:  # pragma: no cover - Windows
        return max_concurrency, None

    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        desired = max(4096, max_concurrency * 4)
        target_soft = desired if hard == resource.RLIM_INFINITY else min(hard, desired)
        if target_soft > soft:
            with suppress(OSError, ValueError):
                resource.setrlimit(resource.RLIMIT_NOFILE, (target_soft, hard))
                soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft != resource.RLIM_INFINITY and soft < max_concurrency + 64:
            clamped = max(min_concurrency, soft - 64)
            return (
                clamped,
                f"clamped max_concurrency from {max_concurrency} to {clamped} "
                f"(RLIMIT_NOFILE soft={soft})",
            )
    except (OSError, ValueError):
        return max_concurrency, None
    return max_concurrency, None


# --- Configuration & Input Discovery ------------------------------------------------------------


@dataclass
class BulkConfig:
    """Knobs for :func:`run_bulk_read`."""

    start_concurrency: int = DEFAULT_START_CONCURRENCY
    min_concurrency: int = DEFAULT_MIN_CONCURRENCY
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY
    adaptive: bool = True
    stream: bool = True
    read_timeout: float = 180.0
    max_retries: int = 6
    review: bool = True
    review_batch_size: int = DEFAULT_BATCH_SIZE
    single_review_via_batch: bool = False
    focus: str = ""
    task_family: str | None = None
    project: str | None = None
    max_units: int = 12
    max_windows: int = 20
    window_chars: int = 25_000
    strip_backmatter: bool = True
    strip_boilerplate: bool = True
    anchor_context: bool = True
    section_aware: bool = True
    language: str = DEFAULT_LANGUAGE
    # Hybrid AIMD tuning (defaults calibrated for ~120-125s reverse-proxy gateways)
    eval_interval: float = 15.0
    decrease_cooldown: float = 20.0
    warn_ttfb_s: float = 68.0
    crit_ttfb_s: float = 88.0
    p90_warn_ttfb_s: float = 98.0
    p90_crit_ttfb_s: float = 112.0
    report_interval: float = 15.0
    install_signal_handlers: bool = False
    reasoning_effort: str | None = None


@dataclass
class BulkDocumentInput:
    """One document scheduled for bulk extraction."""

    path: Path
    title: str | None = None
    published: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def source_key(self) -> str:
        return _normalize_source_key(self.path)


def discover_bulk_inputs(
    source: str | Path,
    *,
    recursive: bool = True,
    extensions: Sequence[str] = DOCUMENT_EXTENSIONS,
    offset: int = 0,
    limit: int | None = None,
) -> list[BulkDocumentInput]:
    """Resolve a directory, single file, or JSON/JSONL manifest into document inputs.

    Manifest files (``.json`` list or ``.jsonl``) accept objects with ``path`` (required) and
    optional ``title``, ``published``, and arbitrary extra metadata fields.
    """
    src = Path(source).expanduser()
    if not src.exists():
        raise DocumentError(f"path not found: {src}")

    items: list[BulkDocumentInput] = []
    if src.is_dir():
        for path in discover_documents(src, recursive=recursive, extensions=extensions):
            items.append(BulkDocumentInput(path=path))
    elif src.suffix.lower() in (".json", ".jsonl"):
        raw = src.read_text(encoding="utf-8")
        if src.suffix.lower() == ".json":
            rows = json.loads(raw)
            if not isinstance(rows, list):
                raise DocumentError(f"manifest {src} must be a JSON list")
        else:
            rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        for row in rows:
            if isinstance(row, str):
                items.append(BulkDocumentInput(path=Path(row).expanduser()))
            elif isinstance(row, dict) and row.get("path"):
                meta = {k: v for k, v in row.items() if k not in ("path", "title", "published")}
                items.append(
                    BulkDocumentInput(
                        path=Path(str(row["path"])).expanduser(),
                        title=row.get("title"),
                        published=row.get("published"),
                        meta=meta,
                    )
                )
            else:
                raise DocumentError(f"invalid manifest entry in {src}: {row!r}")
    else:
        items.append(BulkDocumentInput(path=src))

    if offset < 0:
        raise ValueError("offset must be >= 0")
    if limit is not None and limit < 0:
        raise ValueError("limit must be >= 0")
    sliced = items[offset:] if limit is None else items[offset : offset + limit]
    return sliced


# --- Decentralized Multi-Client Adaptive Concurrency Gate --------------------------------------


class AdaptiveConcurrencyGate:
    """TTFB + Error hybrid AIMD concurrency controller with circuit breaker.

    Designed for multiple uncoordinated clients sharing one variable-capacity gateway:
    - Gentle slow-start (``start_limit``) prevents synchronized launch storms.
    - Wide bounds (``min_limit`` .. ``max_limit``) let many teammates back off below the
      gateway ceiling while allowing a lone runner (or off-peak shift) to expand freely.
    - Combines relative queuing inflation (``p50_ttfb / base_ttfb``), absolute proxy-timeout
      proximity (``warn_ttfb_s`` / ``crit_ttfb_s``), and hard error rate so congestion is
      detected before a 120–125s reverse-proxy timeout avalanche begins.
    - Tags samples with ``dispatched_at`` so stale high-latency completions from before a
      backoff do not trigger cascaded false decreases, and jitters control epochs so
      independent clients do not oscillate in lockstep.
    """

    def __init__(
        self,
        *,
        start_limit: int = DEFAULT_START_CONCURRENCY,
        min_limit: int = DEFAULT_MIN_CONCURRENCY,
        max_limit: int = DEFAULT_MAX_CONCURRENCY,
        adaptive: bool = True,
        eval_interval: float = 15.0,
        decrease_cooldown: float = 20.0,
        warn_ttfb_s: float = 68.0,
        crit_ttfb_s: float = 88.0,
        p90_warn_ttfb_s: float = 98.0,
        p90_crit_ttfb_s: float = 112.0,
        clock: Callable[[], float] = time.monotonic,
        rng: random.Random | None = None,
    ) -> None:
        self.min_limit = max(1, min_limit)
        self.max_limit = max(self.min_limit, max_limit)
        self.adaptive = adaptive
        self.limit = (
            max(self.min_limit, min(self.max_limit, start_limit)) if adaptive else self.max_limit
        )
        self.ssthresh = self.max_limit
        self.eval_interval = max(1.0, eval_interval)
        self.decrease_cooldown = max(1.0, decrease_cooldown)
        self.warn_ttfb_s = warn_ttfb_s
        self.crit_ttfb_s = crit_ttfb_s
        self.p90_warn_ttfb_s = p90_warn_ttfb_s
        self.p90_crit_ttfb_s = p90_crit_ttfb_s
        self._clock = clock
        self._rng = rng or random.Random()

        self.in_flight = 0
        self.peak_in_flight = 0
        self.peak_limit = self.limit
        self.min_limit_reached = self.limit
        self.base_ttfb: float | None = None
        self.last_zone: Zone = "green" if adaptive else "fixed"

        self.aimd_increases = 0
        self.aimd_decreases = 0
        self.circuit_trips = 0

        self._cond = asyncio.Condition()
        self._outcomes: deque[tuple[float, str]] = deque(maxlen=32)
        self._ttfbs: deque[tuple[float, float]] = deque(maxlen=32)
        self._consec_hard_err = 0
        self._consec_green_ticks = 0
        self._yellow_ticks = 0
        self._consec_circuit_trips = 0
        self._ok_since_change = 0

        now = self._clock()
        self._next_eval_at = now + self._jittered(self.eval_interval)
        self._last_decrease_at = -1e9
        self._paused_until = 0.0

    def _jittered(self, seconds: float, spread: float = 0.15) -> float:
        return seconds * self._rng.uniform(1.0 - spread, 1.0 + spread)

    def current_ttfb_quantiles(self) -> tuple[float, float]:
        vals = sorted(v for _, v in self._ttfbs)
        if not vals:
            return 0.0, 0.0
        return _percentile(vals, 50), _percentile(vals, 90)

    def _recent_hard_err_stats(self, *, only_post_decrease: bool = False) -> tuple[float, int, int]:
        items = [
            kind
            for ts, kind in self._outcomes
            if not only_post_decrease or ts >= self._last_decrease_at
        ]
        if not items:
            return 0.0, 0, 0
        hard = sum(1 for k in items if k == "hard_err")
        return hard / len(items), hard, len(items)

    def _classify_zone(self, *, only_post_decrease: bool = True) -> Zone:
        if not self.adaptive:
            return "fixed"

        hard_rate, hard_cnt, n_out = self._recent_hard_err_stats(
            only_post_decrease=only_post_decrease
        )
        if self._consec_hard_err >= 3 or (n_out >= 10 and hard_cnt >= 2 and hard_rate >= 0.06):
            return "red"

        fresh_ttfbs = sorted(
            v for ts, v in self._ttfbs if not only_post_decrease or ts >= self._last_decrease_at
        )
        all_ttfbs = sorted(v for _, v in self._ttfbs)
        sample = fresh_ttfbs if len(fresh_ttfbs) >= 6 else []
        if len(sample) >= 6:
            p50 = _percentile(sample, 50)
            p90 = _percentile(sample, 90)
            base = self.base_ttfb
            ratio = p50 / base if base and base > 0 else 1.0
            delta = (p50 - base) if base and base > 0 else 0.0
            if (
                p50 >= self.crit_ttfb_s
                or p90 >= self.p90_crit_ttfb_s
                or (ratio >= 1.80 and delta >= 12.0)
            ):
                return "red"
            if (
                p50 >= self.warn_ttfb_s
                or p90 >= self.p90_warn_ttfb_s
                or (ratio >= 1.45 and delta >= 6.0)
            ):
                return "yellow"
        elif len(all_ttfbs) >= 6:
            # Post-decrease grace window: avoid immediately accelerating on stale data.
            p50_all = _percentile(all_ttfbs, 50)
            p90_all = _percentile(all_ttfbs, 90)
            if p50_all >= self.warn_ttfb_s or p90_all >= self.p90_warn_ttfb_s:
                return "yellow"

        if n_out >= 10 and hard_cnt >= 2 and hard_rate >= 0.02:
            return "yellow"
        return "green"

    def _apply_decrease(self, now: float, *, severe: bool, reason_429: bool = False) -> bool:
        if not self.adaptive:
            return False
        if not severe and (now - self._last_decrease_at) < self._jittered(
            self.decrease_cooldown, spread=0.12
        ):
            return False

        factor = 0.62 if (severe or reason_429) else 0.75
        new_lim = max(self.min_limit, int(self.limit * factor))
        if new_lim == self.limit and self.limit > self.min_limit:
            new_lim = self.limit - 1
        changed = new_lim < self.limit
        self.limit = new_lim
        self.min_limit_reached = min(self.min_limit_reached, self.limit)
        self.ssthresh = max(self.min_limit, int(self.limit * 1.15))
        self._last_decrease_at = now
        self._consec_green_ticks = 0
        self._yellow_ticks = 0
        self._ok_since_change = 0
        self.last_zone = "red"
        # Reset outcome window so post-decrease error rate reflects the new concurrency.
        self._outcomes.clear()
        if changed:
            self.aimd_decreases += 1
        return changed

    def _evaluate_locked(self, now: float, *, active_slots: int, has_demand: bool) -> None:
        if not self.adaptive or now < self._next_eval_at:
            return
        self._next_eval_at = now + self._jittered(self.eval_interval)

        zone = self._classify_zone(only_post_decrease=True)
        self.last_zone = zone

        if zone == "red":
            self._apply_decrease(now, severe=False)
            return

        if not has_demand or active_slots < max(1, int(self.limit * 0.70)):
            # Do not inflate limit while mostly idle (e.g., tail drain or small batch).
            return

        # Never grow blindly before real completions arrive (prevents startup burst overshoot
        # and silent-stall ratcheting).
        if len(self._outcomes) < 4 or self._ok_since_change < 2:
            return

        if zone == "yellow":
            self._consec_green_ticks = 0
            self._yellow_ticks += 1
            hard_rate, _, _ = self._recent_hard_err_stats(only_post_decrease=True)
            # Constant additive fairness probe (+2 per yellow tick) guarantees Chiu-Jain
            # convergence to equal 1/K shares for latecomers without large overshoots.
            if hard_rate < 0.03 and self.limit < self.max_limit:
                self._ok_since_change = 0
                self.limit = min(self.max_limit, self.limit + 2)
                self.peak_limit = max(self.peak_limit, self.limit)
                self.aimd_increases += 1
                self._cond.notify_all()
            return

        # Green zone: strictly additive increase (independent of current limit!) so multiple
        # uncoordinated teammates provably converge to fair 1/K shares under AIMD.
        self._yellow_ticks = 0
        self._consec_green_ticks += 1
        if self.limit >= self.max_limit:
            return

        p50, _ = self.current_ttfb_quantiles()
        ratio = p50 / self.base_ttfb if (self.base_ttfb and p50 > 0) else 1.0
        very_green = p50 > 0 and p50 < self.warn_ttfb_s * 0.85 and ratio < 1.22

        if self.aimd_decreases == 0 and self.limit < self.ssthresh:
            # Cold-start ramp before first congestion signal (bounded constant step).
            inc = min(20, max(6, int(self.limit * 0.20)))
        elif very_green and self._consec_green_ticks >= 3:
            # Sustained low latency (teammates finished or off-peak shift): fast additive climb.
            inc = 16
        else:
            # Steady congestion avoidance: pure constant additive step.
            inc = 6
        self._ok_since_change = 0
        self.limit = min(self.max_limit, self.limit + inc)
        self.peak_limit = max(self.peak_limit, self.limit)
        self.aimd_increases += 1
        self._cond.notify_all()

    async def acquire(self) -> float:
        """Acquire one concurrency slot and return the dispatch monotonic timestamp."""
        while True:
            now = self._clock()
            if now < self._paused_until:
                await asyncio.sleep(min(2.0, self._paused_until - now))
                continue
            async with self._cond:
                while self.in_flight >= self.limit:
                    await self._cond.wait()
                now = self._clock()
                if now < self._paused_until:
                    continue
                self.in_flight += 1
                if self.in_flight > self.peak_in_flight:
                    self.peak_in_flight = self.in_flight
                return now

    async def release(self) -> None:
        async with self._cond:
            self.in_flight = max(0, self.in_flight - 1)
            self._cond.notify_all()

    async def record_ok(
        self, dispatched_at: float, ttfb_s: float, *, has_demand: bool = True
    ) -> None:
        async with self._cond:
            now = self._clock()
            self._outcomes.append((dispatched_at, "ok"))
            if ttfb_s > 0:
                self._ttfbs.append((dispatched_at, ttfb_s))
                # Track uncongested rolling p50 baseline (not p20, so mixed review/extract
                # latency spread does not create false inflation at zero load).
                if len(self._ttfbs) >= 8:
                    p50 = _percentile(sorted(v for _, v in self._ttfbs), 50)
                    floor_val = max(1.0, p50)
                    if self.base_ttfb is None or floor_val < self.base_ttfb:
                        self.base_ttfb = floor_val
            self._consec_hard_err = 0
            self._consec_circuit_trips = 0
            self._ok_since_change += 1
            self._evaluate_locked(now, active_slots=self.in_flight + 1, has_demand=has_demand)

    async def record_error(
        self, dispatched_at: float, kind: str, *, hard: bool, has_demand: bool = True
    ) -> None:
        async with self._cond:
            now = self._clock()
            self._outcomes.append((dispatched_at, "hard_err" if hard else "soft_err"))
            if hard:
                self._consec_hard_err += 1
            else:
                # Soft errors (e.g. occasional empty reasoning) don't trip the outage breaker.
                self._evaluate_locked(now, active_slots=self.in_flight + 1, has_demand=has_demand)
                return

            # Circuit breaker for complete relay outages (>= 10 consecutive hard errors).
            if self._consec_hard_err >= 10 and self._consec_hard_err % 10 == 0:
                self._consec_circuit_trips += 1
                cooldown = min(60.0, 8.0 * (2 ** min(3, self._consec_circuit_trips - 1)))
                self._paused_until = max(self._paused_until, now + self._jittered(cooldown, 0.2))
                self.circuit_trips += 1
                if self.adaptive:
                    self.limit = max(self.min_limit, self.limit // 2)
                    self.min_limit_reached = min(self.min_limit_reached, self.limit)
                    self.ssthresh = max(self.min_limit, self.limit)
                    self._last_decrease_at = now
                    self._outcomes.clear()
                    self.aimd_decreases += 1
                    self.last_zone = "red"
                return

            hard_rate, hard_cnt, n_out = self._recent_hard_err_stats(only_post_decrease=True)
            severe = (
                kind == "429"
                or self._consec_hard_err >= 6
                or (n_out >= 12 and hard_cnt >= 3 and hard_rate >= 0.18)
            )
            trigger = (
                severe
                or self._consec_hard_err >= 3
                or (n_out >= 10 and hard_cnt >= 2 and hard_rate >= 0.06)
            )
            if self.adaptive and trigger:
                self._apply_decrease(now, severe=severe, reason_429=(kind == "429"))
                return

            self._evaluate_locked(now, active_slots=self.in_flight + 1, has_demand=has_demand)

    async def tick(self, *, has_demand: bool = True) -> None:
        """Periodic maintenance tick so slow/quiet windows still evaluate cleanly."""
        async with self._cond:
            self._evaluate_locked(self._clock(), active_slots=self.in_flight, has_demand=has_demand)


# --- Telemetry & Resilient Async Client --------------------------------------------------------


@dataclass
class BulkTelemetry:
    attempts_total: int = 0
    attempts_ok: int = 0
    error_kinds: Counter[str] = field(default_factory=Counter)
    latencies_extract: list[float] = field(default_factory=list)
    latencies_review: list[float] = field(default_factory=list)
    ttfbs: list[float] = field(default_factory=list)
    call_events: list[tuple[float, str, bool, int, float]] = field(default_factory=list)
    formation_cost: Cost = field(default_factory=Cost)
    evaluation_cost: Cost = field(default_factory=Cost)
    review_fallbacks: int = 0
    hard_failed_calls: int = 0
    started_monotonic: float = field(default_factory=time.perf_counter)

    def add_cost(self, stage: str, cost: Cost) -> None:
        if stage == "formation":
            self.formation_cost = self.formation_cost + cost
        else:
            self.evaluation_cost = self.evaluation_cost + cost


class AsyncBulkLLM(Protocol):
    """Protocol for async structured-JSON LLM clients used by :func:`run_bulk_read`."""

    name: str

    async def complete_json(
        self,
        prompt: str,
        schema: type[T],
        *,
        system: str,
        stage: str,
        json_retries: int = 1,
    ) -> tuple[T | None, Cost, str | None]: ...

    async def close(self) -> None: ...


_SECRET_REDACT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"sk-[A-Za-z0-9_\-]{8,}"), "sk-[REDACTED]"),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-/+=]{8,}"), r"\1[REDACTED]"),
    (
        re.compile(
            r"""(?i)((?:api[_-]?key|authorization|access[_-]?token|secret)\s*[:=]\s*['"]?)[A-Za-z0-9._\-/+=]{8,}"""
        ),
        r"\1[REDACTED]",
    ),
)


def redact_secrets(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Redact API keys and auth tokens from error text BEFORE logging or truncation."""
    out = text
    for secret in extra_secrets:
        if secret and len(secret) >= 6 and secret in out:
            out = out.replace(secret, "[REDACTED_KEY]")
    for pat, repl in _SECRET_REDACT_PATTERNS:
        out = pat.sub(repl, out)
    return out


def _safe_exc_summary(
    exc: Exception,
    kind: str,
    *,
    openai_mod: Any = None,
    extra_secrets: Sequence[str] = (),
    max_len: int = 180,
) -> str:
    """Format a safe, redacted exception summary prioritizing structured metadata."""
    parts: list[str] = [kind]
    status = getattr(exc, "status_code", None)
    if status is not None and f"http_{status}" != kind:
        parts.append(f"status={status}")
    req_id = getattr(exc, "request_id", None)
    if req_id:
        parts.append(f"req_id={redact_secrets(str(req_id), extra_secrets)[:48]}")
    # Avoid dumping raw gateway bodies on auth/permission errors where gateways often echo keys
    if status in (401, 403):
        parts.append("authentication/authorization rejected by upstream")
        return ": ".join(parts[:1]) + (" (" + ", ".join(parts[1:]) + ")" if len(parts) > 1 else "")
    clean_msg = redact_secrets(str(exc), extra_secrets)
    header = ": ".join(parts[:1]) + (" (" + ", ".join(parts[1:]) + ")" if len(parts) > 1 else "")
    return f"{header}: {clean_msg[:max_len]}"


def _classify_exception(exc: Exception, openai_mod: Any, httpx_mod: Any) -> tuple[str, bool, bool]:
    """Return ``(kind, retryable, hard_congestion)``."""
    if isinstance(
        exc, asyncio.TimeoutError | httpx_mod.TimeoutException | openai_mod.APITimeoutError
    ):
        return "timeout", True, True
    if isinstance(exc, openai_mod.RateLimitError):
        return "429", True, True
    if isinstance(exc, openai_mod.InternalServerError):
        code = getattr(exc, "status_code", 500)
        return f"http_{code}", True, True
    if isinstance(exc, openai_mod.APIStatusError):
        code = getattr(exc, "status_code", 0)
        if code in (408, 409, 429) or code >= 500:
            return f"http_{code}", True, True
        return f"http_{code}", False, False
    if isinstance(
        exc, openai_mod.APIConnectionError | httpx_mod.HTTPError | ConnectionError | OSError
    ):
        return "conn_err", True, True
    if isinstance(exc, openai_mod.APIError):
        return "stream_api_err", True, False
    if isinstance(exc, json.JSONDecodeError):
        return "stream_decode_err", True, False
    return f"other:{type(exc).__name__}", False, False


_PROSE_FIELDS = {
    "title",
    "name",
    "task",
    "text",
    "analysis",
    "decision_guide",
    "when",
    "scope",
    "statement",
    "description",
    "steps",
    "preconditions",
    "termination",
    "comment",
    "feedback",
}


def _english_prose_field(item: BaseModel) -> str | None:
    """Find clear English prose, ignoring quoted source text, metadata and technical labels."""
    for key, value in item:
        for i, part in enumerate(value if isinstance(value, list) else [value]):
            path = f"{key}[{i}]" if isinstance(value, list) else key
            if isinstance(part, BaseModel):
                if child := _english_prose_field(part):
                    return f"{path}.{child}"
            elif key in _PROSE_FIELDS and isinstance(part, str) and not _CJK_RUN.search(part):
                prose = re.sub(r'`[^`]*`|"[^"]*"|“[^”]*”|https?://\S+', " ", part)
                if re.search(r"[{}=]|\w\(|^\s*[$#>]|(?:^|\s)--\w", prose):
                    continue
                words = re.findall(r"\b[A-Za-z]+\b", prose)
                if (
                    len(words) >= 5
                    and sum(word.islower() for word in words) >= 4
                    and any(word.lower() in STOPWORDS for word in words)
                ):
                    return path
    return None


class AsyncOpenAICompatClient:
    """Resilient SSE-streaming OpenAI-compatible async client with explicit retries & TTFB."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str | None,
        api_key: str | None,
        gate: AdaptiveConcurrencyGate,
        telemetry: BulkTelemetry,
        name: str | None = None,
        max_tokens: int = 16384,
        read_timeout: float = 180.0,
        max_retries: int = 6,
        stream: bool = True,
        log_error_samples: bool = True,
        reasoning_effort: str | None = None,
        language: str = "",
    ) -> None:
        try:
            import httpx
            import openai
        except ImportError as exc:  # pragma: no cover - optional extra
            raise ImportError(
                'Bulk async reading needs OpenAI + httpx: pip install "agentexp[openai]"'
            ) from exc

        self._httpx = httpx
        self._openai = openai
        self._api_key_secret = api_key or ""
        self.model = model
        self.name = name or f"openai-compat:{model}"
        self.max_tokens = max_tokens
        self.read_timeout = read_timeout
        self.max_retries = max_retries
        self.stream = stream
        self.reasoning_effort = reasoning_effort
        self.language = language
        self.gate = gate
        self.telemetry = telemetry
        self._log_error_samples = log_error_samples

        max_conn = max(64, gate.max_limit + 64)
        self._http = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=15.0, read=read_timeout, write=30.0, pool=30.0),
            limits=httpx.Limits(
                max_connections=max_conn,
                max_keepalive_connections=max_conn,
                keepalive_expiry=60.0,
            ),
        )
        self._client = openai.AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            http_client=self._http,
            max_retries=0,
        )

    async def close(self) -> None:
        await self._http.aclose()

    async def complete_json(
        self,
        prompt: str,
        schema: type[T],
        *,
        system: str,
        stage: str,
        json_retries: int = 1,
    ) -> tuple[T | None, Cost, str | None]:
        schema_block = (
            "Respond with only a JSON object that matches this JSON schema:\n"
            f"{json.dumps(schema.model_json_schema(), separators=(',', ':'))}"
        )
        effective_system = f"{system}\n\n{schema_block}"
        current_prompt = prompt
        total_cost = Cost()
        last_err: str | None = None

        for j_attempt in range(json_retries + 1):
            text, call_cost, err = await self._complete_with_retries(
                current_prompt, effective_system, stage=stage
            )
            total_cost = total_cost + call_cost
            if text is None:
                return None, total_cost, err
            try:
                parsed = schema.model_validate(json.loads(_extract_json(text)))
            except (ValueError, ValidationError) as exc:
                kind, problem = "json_invalid", str(exc)
            else:
                field = _english_prose_field(parsed) if self.language == "zh" else None
                if not field:
                    return parsed, total_cost, None
                kind = "language_mismatch"
                problem = (
                    f"{field} contains English prose. Rewrite all generated prose in Simplified "
                    "Chinese (简体中文). Preserve verbatim quotes, code, IDs and fixed labels."
                )
            self.telemetry.error_kinds[kind] += 1
            last_err = f"{kind}: {problem[:200]}"
            if j_attempt == json_retries:
                return None, total_cost, last_err
            current_prompt = (
                f"{prompt}\n\nYour previous response was invalid: {problem[:500]}\n"
                f"Previous response:\n{text[:2000]}\n\nRespond again with only the JSON object."
            )
        return None, total_cost, last_err

    async def _complete_with_retries(
        self, prompt: str, system: str, *, stage: str
    ) -> tuple[str | None, Cost, str | None]:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        # Use extra_body so older compatible SDKs can pass both fields through.
        extra_body: dict[str, Any] = {}
        if self.reasoning_effort:
            extra_body["reasoning_effort"] = self.reasoning_effort
            if self.model.rsplit("/", 1)[-1].lower().startswith("deepseek-"):
                extra_body["thinking"] = {"type": "enabled"}
        acc_cost = Cost()
        last_err = ""

        for attempt in range(self.max_retries + 1):
            dispatched_at = await self.gate.acquire()
            self.telemetry.attempts_total += 1
            t0 = time.perf_counter()
            ttfb_s: float | None = None
            try:
                if self.stream:

                    async def _consume(start_t: float = t0) -> tuple[str, Any, float | None]:
                        stream_usage = None
                        stream_parts: list[str] = []
                        first_content_t: float | None = None
                        st = await self._client.chat.completions.create(
                            model=self.model,
                            messages=messages,
                            max_tokens=self.max_tokens,
                            stream=True,
                            stream_options={"include_usage": True},
                            extra_body=extra_body or None,
                        )
                        async with st:
                            async for ch in st:
                                if (
                                    ch.choices
                                    and ch.choices[0].delta
                                    and ch.choices[0].delta.content
                                ):
                                    if first_content_t is None:
                                        first_content_t = time.perf_counter() - start_t
                                    stream_parts.append(ch.choices[0].delta.content)
                                if getattr(ch, "usage", None) is not None:
                                    stream_usage = ch.usage
                        return "".join(stream_parts), stream_usage, first_content_t

                    content, usage, ttfb_s = await asyncio.wait_for(
                        _consume(), timeout=max(self.read_timeout + 120.0, 300.0)
                    )
                else:
                    resp = await asyncio.wait_for(
                        self._client.chat.completions.create(
                            model=self.model,
                            messages=messages,
                            max_tokens=self.max_tokens,
                            extra_body=extra_body or None,
                        ),
                        timeout=self.read_timeout + 30.0,
                    )
                    usage = getattr(resp, "usage", None)
                    choices = getattr(resp, "choices", None) or []
                    content = getattr(choices[0].message, "content", None) if choices else None
                dt = time.perf_counter() - t0
                if ttfb_s is None:
                    ttfb_s = dt
            except Exception as exc:
                dt = time.perf_counter() - t0
                await self.gate.release()
                kind, retryable, hard = _classify_exception(exc, self._openai, self._httpx)
                prev = self.telemetry.error_kinds[kind]
                self.telemetry.error_kinds[kind] = prev + 1
                if self._log_error_samples and prev < 5:
                    cause = (
                        redact_secrets(repr(exc.__cause__), (self._api_key_secret,))
                        if exc.__cause__
                        else ""
                    )
                    safe_msg = redact_secrets(str(exc), (self._api_key_secret,))
                    print(
                        f"  [ERR SAMPLE {kind} @{dt:.1f}s] {type(exc).__name__}: "
                        f"{safe_msg[:140]} | cause={cause[:140]}",
                        flush=True,
                    )
                self.telemetry.call_events.append(
                    (time.perf_counter() - self.telemetry.started_monotonic, stage, False, 0, dt)
                )
                last_err = _safe_exc_summary(
                    exc, kind, openai_mod=self._openai, extra_secrets=(self._api_key_secret,)
                )
                if retryable:
                    await self.gate.record_error(dispatched_at, kind, hard=hard)
                if not retryable or attempt == self.max_retries:
                    self.telemetry.hard_failed_calls += 1
                    return None, acc_cost, last_err
                backoff = min(45.0, 1.5 * (2**attempt)) * random.uniform(0.5, 1.0)
                await asyncio.sleep(backoff)
                continue
            else:
                await self.gate.release()

            if usage is not None:
                details = _extract_usage_details(usage)
                call_cost = Cost(
                    llm_calls=1,
                    input_tokens=int(usage.prompt_tokens or 0),
                    cached_input_tokens=details["cached_input_tokens"],
                    output_tokens=int(usage.completion_tokens or 0),
                    reasoning_tokens=details["reasoning_tokens"],
                    llm_seconds=dt,
                    seconds=dt,
                )
            else:
                call_cost = Cost(llm_calls=1, unmetered_calls=1, llm_seconds=dt, seconds=dt)
            acc_cost = acc_cost + call_cost
            self.telemetry.add_cost(stage, call_cost)

            if not content or not content.strip():
                self.telemetry.error_kinds["empty_content"] += 1
                self.telemetry.call_events.append(
                    (time.perf_counter() - self.telemetry.started_monotonic, stage, False, 0, dt)
                )
                await self.gate.record_error(dispatched_at, "empty_content", hard=False)
                last_err = "empty_content"
                if attempt == self.max_retries:
                    self.telemetry.hard_failed_calls += 1
                    return None, acc_cost, last_err
                backoff = min(30.0, 1.5 * (2**attempt)) * random.uniform(0.5, 1.0)
                await asyncio.sleep(backoff)
                continue

            self.telemetry.attempts_ok += 1
            self.telemetry.ttfbs.append(ttfb_s)
            self.telemetry.call_events.append(
                (
                    time.perf_counter() - self.telemetry.started_monotonic,
                    stage,
                    True,
                    call_cost.output_tokens,
                    dt,
                )
            )
            if stage == "formation":
                self.telemetry.latencies_extract.append(dt)
            else:
                self.telemetry.latencies_review.append(dt)
            await self.gate.record_ok(dispatched_at, ttfb_s)
            return content, acc_cost, None

        return None, acc_cost, last_err


def resolve_async_llm_params(spec: str) -> dict[str, Any]:
    """Resolve an ``agentexp`` ``--llm`` spec for :class:`AsyncOpenAICompatClient`."""
    sync_llm = llm_from_spec(spec)
    if sync_llm is None:
        raise ValueError("bulk reading needs an LLM spec (e.g. deepseek or openai:<model>@<url>)")
    if not isinstance(sync_llm, OpenAICompatLLM):
        raise ValueError(
            f"bulk async reading requires an OpenAI-compatible provider (deepseek, glm, openai); "
            f"got {sync_llm.name!r}"
        )
    client = sync_llm.client
    base_url = getattr(sync_llm, "base_url", None) or (
        str(client.base_url) if getattr(client, "base_url", None) is not None else None
    )
    api_key = getattr(client, "api_key", None) or os.environ.get("OPENAI_API_KEY")
    # Ensure reasoning models have generous completion budget even when configured via openai:.
    max_tokens = max(int(getattr(sync_llm, "max_tokens", 16384) or 16384), 8192)
    return {
        "model": sync_llm.model,
        "base_url": base_url,
        "api_key": api_key,
        "max_tokens": max_tokens,
        "name": sync_llm.name,
    }


# --- Prompt Helpers -----------------------------------------------------------------------------


def _build_doc_system(*, ask_published: bool, ask_domain: bool, language: str) -> str:
    system = _DOC_SYSTEM_PROMPT.format(
        condition_block=_DOC_CONDITION_BLOCK,
        analysis_block=_DOC_ANALYSIS_BLOCK,
        published_help=_PUBLISHED_HELP if ask_published else "",
        domain_help=_DOMAIN_HELP if ask_domain else "",
    )
    instruction = language_help(language)
    return f"{system}\n\n{instruction}" if instruction else system


def _build_review_systems(language: str) -> tuple[str, str]:
    criteria_block = "\n".join(f"- {name}: {desc}" for name, desc in CRITERIA.items())
    instruction = review_language_clause(language)
    return (
        _REV_SYSTEM_PROMPT.format(criteria=criteria_block) + instruction,
        _BATCH_SYSTEM_PROMPT.format(criteria=criteria_block) + instruction,
    )


def _iter_valid_jsonl(path: Path, *, repair_tail: bool = False) -> list[dict[str, Any]]:
    """Read a JSONL file, gracefully ignoring a partial final line from an abrupt crash.

    When ``repair_tail=True``, any truncated trailing fragment (or missing final newline) is
    trimmed cleanly before further appends so subsequent writes never glue onto a broken line.
    """
    if not path.exists():
        return []
    raw = path.read_text(encoding="utf-8", errors="replace")
    lines = raw.splitlines()
    rows: list[dict[str, Any]] = []
    valid_lines: list[str] = []
    repaired = False
    for idx, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            if idx == len(lines) - 1:
                repaired = True
                continue
            raise
        if isinstance(obj, dict):
            rows.append(obj)
            valid_lines.append(line)
    if repair_tail and (repaired or (raw and not raw.endswith("\n"))):
        clean = ("\n".join(valid_lines) + "\n") if valid_lines else ""
        path.write_text(clean, encoding="utf-8")
    return rows


# --- High-Speed Cache-Friendly Async Bulk Pipeline ----------------------------------------------


@dataclass
class _PaperState:
    doc_input: BulkDocumentInput
    traj: Trajectory
    title: str
    published: str | None
    windows: list[tuple[int, int]]
    anchor: str
    system: str
    domain: str | None = None
    max_units: int = 12
    pending_windows: int = 0
    attempted_windows: int = 0
    finalized: bool = False
    window_outputs: dict[int, tuple[_ReadOut | None, str | None]] = field(default_factory=dict)
    cost: Cost = field(default_factory=Cost)


async def run_bulk_read(
    inputs: Sequence[BulkDocumentInput],
    out_dir: str | Path,
    *,
    llm_spec: str | None = None,
    config: BulkConfig | None = None,
    llm_client: AsyncBulkLLM | None = None,
    gate: AdaptiveConcurrencyGate | None = None,
    telemetry: BulkTelemetry | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run high-throughput, resumable, adaptive extraction + review over ``inputs``.

    Writes append-only ``papers_done.jsonl``, ``reviews_done.jsonl``, ``failures.jsonl``, and
    ``summary.json`` into ``out_dir``. Re-running with the same ``out_dir`` automatically skips
    already-extracted papers and finishes any pending unit reviews.
    """
    cfg = config or BulkConfig()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    papers_jsonl = out_path / "papers_done.jsonl"
    windows_jsonl = out_path / "windows_done.jsonl"
    reviews_jsonl = out_path / "reviews_done.jsonl"
    failures_jsonl = out_path / "failures.jsonl"

    def log(msg: str) -> None:
        if on_progress is not None:
            on_progress(msg)
        else:
            print(msg, flush=True)

    max_conc, clamp_warn = _clamp_max_concurrency_for_fds(cfg.max_concurrency, cfg.min_concurrency)
    if clamp_warn:
        log(f"[WARN] {clamp_warn}")

    # Load resume checkpoints (trimming any half-written trailing crash line before appending)
    done_sources: set[str] = set()
    legacy_partial_in_done = 0
    existing_for_review: dict[str, tuple[Trajectory, list[ExperienceUnit]]] = {}
    for row in _iter_valid_jsonl(papers_jsonl, repair_tail=True):
        src_key = str(row.get("source") or row.get("paper_id") or "")
        if row.get("errors"):
            legacy_partial_in_done += 1
        if src_key:
            done_sources.add(src_key)
            done_sources.add(_normalize_source_key(src_key))
        if cfg.review and "trajectory" in row and "units" in row:
            traj = Trajectory.model_validate(row["trajectory"])
            units = [ExperienceUnit.model_validate(u) for u in row["units"]]
            existing_for_review[src_key] = (traj, units)

    if legacy_partial_in_done:
        log(
            f"[WARN] 检测到旧版 papers_done.jsonl 中有 {legacy_partial_in_done} 篇含非空 errors 的历史记录"
            "（原文件已保留不改写，请单独核查其缺失窗口）。"
        )

    # Load per-window resume checkpoints for partial papers (P0-1)
    resumed_windows: dict[str, dict[int, tuple[_ReadOut, Cost, tuple[int, int]]]] = {}
    for row in _iter_valid_jsonl(windows_jsonl, repair_tail=True):
        src_key = str(row.get("source") or "")
        if not src_key:
            continue
        norm_key = _normalize_source_key(src_key)
        if src_key in done_sources or norm_key in done_sources:
            continue
        try:
            widx = int(row["win_idx"])
            span = (int(row["start"]), int(row["end"]))
            out_obj = _ReadOut.model_validate(row["out"])
            w_cost = Cost.model_validate(row["cost"]) if row.get("cost") else Cost()
        except Exception:
            continue
        resumed_windows.setdefault(norm_key, {})[widx] = (out_obj, w_cost, span)

    done_review_ids: set[str] = set()
    for row in _iter_valid_jsonl(reviews_jsonl, repair_tail=True):
        uid = row.get("unit_id")
        if uid:
            done_review_ids.add(str(uid))

    todo_inputs = [
        item
        for item in inputs
        if item.source_key not in done_sources and item.path.as_posix() not in done_sources
    ]
    skipped_papers = len(inputs) - len(todo_inputs)

    tel = telemetry or BulkTelemetry()
    ctrl_gate = gate or AdaptiveConcurrencyGate(
        start_limit=cfg.start_concurrency,
        min_limit=cfg.min_concurrency,
        max_limit=max_conc,
        adaptive=cfg.adaptive,
        eval_interval=cfg.eval_interval,
        decrease_cooldown=cfg.decrease_cooldown,
        warn_ttfb_s=cfg.warn_ttfb_s,
        crit_ttfb_s=cfg.crit_ttfb_s,
        p90_warn_ttfb_s=cfg.p90_warn_ttfb_s,
        p90_crit_ttfb_s=cfg.p90_crit_ttfb_s,
    )

    owns_client = llm_client is None
    if llm_client is None:
        if not llm_spec:
            raise ValueError("either llm_spec or llm_client must be provided")
        params = resolve_async_llm_params(llm_spec)
        llm: AsyncBulkLLM = AsyncOpenAICompatClient(
            model=params["model"],
            base_url=params["base_url"],
            api_key=params["api_key"],
            max_tokens=params["max_tokens"],
            name=params["name"],
            gate=ctrl_gate,
            telemetry=tel,
            read_timeout=cfg.read_timeout,
            max_retries=cfg.max_retries,
            stream=cfg.stream,
            reasoning_effort=cfg.reasoning_effort,
            language=cfg.language,
        )
    else:
        llm = llm_client

    dummy_former = DocumentFormer(
        ScriptedLLM([]),
        focus=cfg.focus,
        language=cfg.language,
        max_units=cfg.max_units,
        window_chars=cfg.window_chars,
        anchor_context=cfg.anchor_context,
        section_aware=cfg.section_aware,
    )
    rev_single_sys, rev_batch_sys = _build_review_systems(cfg.language)

    active_trajs: dict[str, Trajectory] = {}
    review_pool: dict[str, deque[ExperienceUnit]] = {}
    unit_source_key: dict[str, str] = {}
    remaining_reviews_per_paper: Counter[str] = Counter()

    pq: asyncio.PriorityQueue[tuple[int, int, str, Any]] = asyncio.PriorityQueue()
    wakeup = asyncio.Event()
    seq = 0
    p2_queued = 0
    stopping = False

    def enqueue(priority: int, kind: str, payload: Any) -> None:
        nonlocal seq, p2_queued
        seq += 1
        if priority == 2:
            p2_queued += 1
        pq.put_nowait((priority, seq, kind, payload))
        wakeup.set()

    papers_fh = papers_jsonl.open("a", encoding="utf-8")
    windows_fh = windows_jsonl.open("a", encoding="utf-8")
    reviews_fh = reviews_jsonl.open("a", encoding="utf-8")
    failures_fh = failures_jsonl.open("a", encoding="utf-8")
    llm_secrets: tuple[str, ...] = (getattr(llm, "_api_key_secret", "") or "",)
    active_papers: dict[str, _PaperState] = {}

    stats: dict[str, Any] = {
        "papers_input": len(inputs),
        "papers_skipped": skipped_papers,
        "papers_total": len(todo_inputs),
        "papers_done": 0,
        "papers_partial": 0,
        "papers_failed": 0,
        "papers_not_started": 0,
        "legacy_partial_in_done": legacy_partial_in_done,
        "units_formed": 0,
        "units_rejected": 0,
        "reviews_resumed_pending": 0,
        "reviews_done": 0,
        "reviews_failed": 0,
        "review_scores": [],
        "interrupted": False,
        "aborted": False,
        "abort_reason": None,
    }

    def check_client_abort() -> bool:
        nonlocal stopping
        reason = getattr(llm, "abort_reason", None)
        if not reason:
            return False
        if not stats["aborted"]:
            safe_reason = redact_secrets(str(reason), llm_secrets)
            stats["aborted"] = True
            stats["abort_reason"] = safe_reason
            stats["interrupted"] = True
            stopping = True
            log(f"[ABORT] 上游通道保护触发，立即停止领取新任务并保存检查点：{safe_reason}")
        return True

    def try_emit_review_batches(*, flush: bool = False) -> None:
        if not cfg.review:
            return
        bs = max(1, cfg.review_batch_size)
        while True:
            active_keys = [k for k, q in review_pool.items() if q]
            if not active_keys:
                return
            if not flush and len(active_keys) < bs:
                total_waiting = sum(len(review_pool[k]) for k in active_keys)
                if total_waiting < bs * 2:
                    return
            batch: list[ExperienceUnit] = []
            active_keys.sort(key=lambda k: (-len(review_pool[k]), k))
            for k in active_keys:
                if len(batch) >= bs:
                    break
                batch.append(review_pool[k].popleft())
                if not review_pool[k]:
                    del review_pool[k]
            while len(batch) < bs and review_pool:
                rem = sorted(review_pool, key=lambda k: (-len(review_pool[k]), k))
                k = rem[0]
                batch.append(review_pool[k].popleft())
                if not review_pool[k]:
                    del review_pool[k]
            if batch:
                enqueue(1, "review_batch", batch)

    def register_units_for_review(
        src_key: str, traj: Trajectory, units: list[ExperienceUnit], *, resumed: bool = False
    ) -> None:
        if not cfg.review or not units:
            return
        pending = [u for u in units if u.id not in done_review_ids]
        if not pending:
            return
        if resumed:
            stats["reviews_resumed_pending"] += len(pending)
        active_trajs[traj.id] = traj
        review_pool.setdefault(src_key, deque()).extend(pending)
        for u in pending:
            unit_source_key[u.id] = src_key
        remaining_reviews_per_paper[src_key] += len(pending)
        try_emit_review_batches(flush=False)

    def mark_unit_review_finished(unit: ExperienceUnit) -> None:
        src_key = unit_source_key.pop(unit.id, None)
        if src_key is None:
            return
        remaining_reviews_per_paper[src_key] -= 1
        if remaining_reviews_per_paper[src_key] <= 0:
            remaining_reviews_per_paper.pop(src_key, None)
            if unit.evidence:
                active_trajs.pop(unit.evidence[0].trajectory_id, None)

    def finalize_paper(ps: _PaperState, *, force_partial: bool = False) -> None:
        if ps.finalized:
            return
        ps.finalized = True
        active_papers.pop(ps.doc_input.source_key, None)

        seen: set[str] = set()
        units: list[ExperienceUnit] = []
        rejected: list[tuple[ExperienceUnit, str]] = []
        errors: list[str] = []
        completed_idxs: list[int] = []
        missing_idxs: list[int] = []
        trajs_map = {ps.traj.id: ps.traj}
        published = ps.published
        domain = ps.domain

        for idx in range(len(ps.windows)):
            out, err = ps.window_outputs.get(idx, (None, "not_executed" if force_partial else "missing window output"))
            start, end = ps.windows[idx]
            if out is None:
                missing_idxs.append(idx)
                safe_err = redact_secrets(str(err or "missing"), llm_secrets)
                errors.append(f"window {idx} ({start}-{end}): {safe_err}")
                continue
            completed_idxs.append(idx)
            if not published and out.published:
                published = _stated_date(out.published, ps.traj, start, end)
            if not domain and out.domain:
                domain = normalize_domain(out.domain)
            items: list[_LessonOut | _ProcedureOut] = [*out.lessons, *out.procedures]
            room = ps.max_units - len(units)
            if room <= 0:
                break
            quota = DocumentFormer.quota(room, len(ps.windows) - idx)
            for item in items[:quota]:
                unit = dummy_former._unit(item, ps.traj, ps.title, "doc", cfg.language)
                key = _norm(item.text if isinstance(item, _LessonOut) else item.name)
                if key in seen:
                    continue
                seen.add(key)
                problem = _grounding_problem(
                    item, ps.traj, window=(start, end) if ps.anchor else None
                ) or ("states no evidence scope" if not item.scope.strip() else None)
                if not problem:
                    c_probs = check_candidate(unit, trajs_map)
                    if c_probs:
                        problem = "; ".join(c_probs)
                if problem:
                    rejected.append((unit, problem))
                else:
                    units.append(unit)

        if published or domain:
            for unit in [*units, *(u for u, _ in rejected)]:
                if published:
                    unit.source_time = published
                if domain:
                    unit.domain = domain

        # P0-1: Separate complete, partial, and failed states strictly.
        if not completed_idxs:
            stats["papers_failed"] += 1
            failures_fh.write(
                json.dumps(
                    {"kind": "paper", "source": ps.doc_input.source_key, "errors": errors},
                    ensure_ascii=False,
                )
                + "\n"
            )
            failures_fh.flush()
            return

        if missing_idxs:
            # Partial completion: succeeded windows are already safely saved in windows_done.jsonl.
            # Do NOT write into papers_done.jsonl so resume fills ONLY the missing windows!
            stats["papers_partial"] += 1
            failures_fh.write(
                json.dumps(
                    {
                        "kind": "paper_partial",
                        "source": ps.doc_input.source_key,
                        "completed_windows": completed_idxs,
                        "missing_windows": missing_idxs,
                        "total_windows": len(ps.windows),
                        "errors": errors,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            failures_fh.flush()
            return

        stats["papers_done"] += 1
        stats["units_formed"] += len(units)
        stats["units_rejected"] += len(rejected)

        row = {
            "source": ps.doc_input.source_key,
            "title": ps.title,
            "meta": ps.doc_input.meta,
            "trajectory": ps.traj.model_dump(mode="json"),
            "units": [u.model_dump(mode="json") for u in units],
            "rejected": len(rejected),
            "errors": errors,
            "cost": ps.cost.model_dump(),
        }
        papers_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        papers_fh.flush()
        register_units_for_review(ps.doc_input.source_key, ps.traj, units)

    # Seed any unreviewed units from previously extracted papers on resume
    for src_key, (traj, units) in existing_for_review.items():
        register_units_for_review(src_key, traj, units, resumed=True)

    todo_iter = iter(todo_inputs)
    feeder_exhausted = len(todo_inputs) == 0

    async def prepare_paper(item: BulkDocumentInput) -> _PaperState | None:
        try:
            if item.path.suffix.lower() == ".pdf":
                doc = await asyncio.to_thread(
                    read_file, item.path, title=item.title, published=item.published
                )
            else:
                doc = read_file(item.path, title=item.title, published=item.published)
            traj = to_trajectory(
                doc,
                task_family=cfg.task_family,
                project=cfg.project,
                strip_backmatter=cfg.strip_backmatter,
                strip_boilerplate=cfg.strip_boilerplate,
            )
            windows = dummy_former.windows(traj)
            if len(windows) > cfg.max_windows:
                raise ReadLimitError(len(windows), cfg.max_windows)
            anchor = ""
            if cfg.anchor_context and len(windows) > 1:
                ab = build_anchor_context(traj, max_chars=dummy_former.anchor_chars)
                if ab:
                    anchor = f"<document_context>\n{ab}\n</document_context>\n\n"
            published = parse_source_time(doc.published)
            system = _build_doc_system(
                ask_published=not published, ask_domain=True, language=cfg.language
            )
            ps = _PaperState(
                doc_input=item,
                traj=traj,
                title=doc.title,
                published=published,
                windows=windows,
                anchor=anchor,
                system=system,
                max_units=cfg.max_units,
                pending_windows=len(windows),
            )
            # Restore any previously succeeded windows from windows_done.jsonl (P0-1)
            saved_map = resumed_windows.get(item.source_key, {})
            for widx, (w_out, w_cost, w_span) in saved_map.items():
                if 0 <= widx < len(windows) and windows[widx] == w_span:
                    ps.window_outputs[widx] = (w_out, None)
                    ps.cost = ps.cost + w_cost
                    if widx == 0 and w_out.domain:
                        ps.domain = normalize_domain(w_out.domain)
            ps.pending_windows = len(windows) - len(ps.window_outputs)
            return ps
        except Exception as exc:
            stats["papers_failed"] += 1
            failures_fh.write(
                json.dumps(
                    {
                        "kind": "read",
                        "source": item.source_key,
                        "error": redact_secrets(str(exc), llm_secrets),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            failures_fh.flush()
            return None

    async def refill_p2() -> None:
        nonlocal feeder_exhausted
        if feeder_exhausted or stopping or check_client_abort():
            return
        buffer_target = max(24, ctrl_gate.limit)
        while p2_queued < buffer_target and not stopping and not check_client_abort():
            nxt = next(todo_iter, None)
            if nxt is None:
                feeder_exhausted = True
                return
            ps = await prepare_paper(nxt)
            if ps is not None:
                if ps.pending_windows == 0:
                    finalize_paper(ps)
                elif 0 not in ps.window_outputs:
                    enqueue(2, "window", (ps, 0))
                else:
                    # Window 0 already persisted on a prior partial run: enqueue only missing windows
                    active_papers[ps.doc_input.source_key] = ps
                    for widx in range(1, len(ps.windows)):
                        if widx not in ps.window_outputs:
                            enqueue(0, "window", (ps, widx))

    async def execute_window(ps: _PaperState, win_idx: int) -> None:
        if check_client_abort() or stats["aborted"]:
            return
        active_papers[ps.doc_input.source_key] = ps
        start, end = ps.windows[win_idx]
        if win_idx == 0:
            quota = DocumentFormer.quota(ps.max_units, len(ps.windows))
        else:
            w0_out = ps.window_outputs.get(0, (None, None))[0]
            w0_used = (
                min(
                    DocumentFormer.quota(ps.max_units, len(ps.windows)),
                    len(w0_out.lessons) + len(w0_out.procedures),
                )
                if w0_out is not None
                else 0
            )
            rem_room = max(1, ps.max_units - w0_used)
            quota = DocumentFormer.quota(rem_room, max(1, len(ps.windows) - 1))

        focus_line = f"Focus: {cfg.focus}\n" if cfg.focus else ""
        prompt = _DOC_USER_PROMPT.format(
            title=ps.title,
            focus=focus_line,
            anchor=ps.anchor,
            domain_line=f"Document domain: {ps.domain}\n" if (win_idx > 0 and ps.domain) else "",
            first=start,
            last=end,
            total=len(ps.traj.steps),
            passages=_render(ps.traj, start, end),
            n=quota,
        )
        ps.attempted_windows += 1
        out, cost, err = await llm.complete_json(
            prompt, _ReadOut, system=ps.system, stage="formation"
        )
        safe_err = redact_secrets(err, llm_secrets) if err else None
        ps.cost = ps.cost + cost
        ps.window_outputs[win_idx] = (out, safe_err)
        ps.pending_windows -= 1

        # P0-1: Persist every succeeded window immediately so resume never re-bills it
        if out is not None:
            windows_fh.write(
                json.dumps(
                    {
                        "source": ps.doc_input.source_key,
                        "win_idx": win_idx,
                        "start": start,
                        "end": end,
                        "out": out.model_dump(mode="json"),
                        "cost": cost.model_dump(),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            windows_fh.flush()

        aborted_now = check_client_abort()
        if win_idx == 0 and not aborted_now:
            if out is not None and out.domain:
                ps.domain = normalize_domain(out.domain)
            for nxt in range(1, len(ps.windows)):
                if nxt not in ps.window_outputs:
                    enqueue(0, "window", (ps, nxt))

        if ps.pending_windows == 0 and not aborted_now:
            finalize_paper(ps)

    async def execute_review_single(unit: ExperienceUnit) -> None:
        if check_client_abort() or stats["aborted"]:
            return
        if cfg.single_review_via_batch:
            await execute_review_batch([unit], allow_fallback=False)
            return
        prompt = _REV_USER_PROMPT.format(
            evidence=_evidence(unit, active_trajs.get) or "(none cited)",
            form=unit.form,
            origin=unit.origin.replace("_", " "),
            guidance=unit.guidance_text(),
            when=unit.conditions.when or "(not stated)",
            conditions=_format_conditions(unit),
        )
        out, call_cost, err = await llm.complete_json(
            prompt, _ReviewOut, system=rev_single_sys, stage="evaluation"
        )
        aborted_now = check_client_abort()
        rev = _build_review(unit, out.scores, out.feedback, llm.name) if out is not None else None
        if rev is not None:
            stats["reviews_done"] += 1
            stats["review_scores"].append(rev.score)
            reviews_fh.write(
                json.dumps(
                    {
                        "unit_id": unit.id,
                        "source": unit_source_key.get(unit.id, ""),
                        "review": rev.model_dump(mode="json"),
                        "cost": call_cost.model_dump(),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            reviews_fh.flush()
        elif not aborted_now:
            stats["reviews_failed"] += 1
            failures_fh.write(
                json.dumps(
                    {
                        "kind": "review",
                        "unit_id": unit.id,
                        "error": redact_secrets(err or "invalid_review", llm_secrets),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            failures_fh.flush()
        mark_unit_review_finished(unit)

    async def execute_review_batch(
        batch: list[ExperienceUnit], *, allow_fallback: bool = True
    ) -> None:
        if check_client_abort() or stats["aborted"]:
            return
        if len(batch) == 1 and not cfg.single_review_via_batch:
            await execute_review_single(batch[0])
            return
        id_map: dict[str, ExperienceUnit] = {}
        blocks: list[str] = []
        for idx, unit in enumerate(batch, 1):
            alias = f"U{idx}"
            id_map[alias] = unit
            ev = _evidence(unit, active_trajs.get) or "(none cited)"
            blocks.append(
                f'<item id="{alias}">\n'
                f"<evidence>\n{ev}\n</evidence>\n"
                f'<unit form="{unit.form}" origin="{unit.origin.replace("_", " ")}">\n'
                f"{unit.guidance_text()}\n"
                f"When it applies: {unit.conditions.when or '(not stated)'}\n"
                f"Conditions:\n{_format_conditions(unit)}\n"
                f"</unit>\n"
                f"</item>"
            )
        prompt = _BATCH_USER_PROMPT.format(items="\n\n".join(blocks))
        out, call_cost, err = await llm.complete_json(
            prompt, _BatchReviewOut, system=rev_batch_sys, stage="evaluation"
        )
        aborted_now = check_client_abort()
        found: dict[str, Review] = {}
        if out is not None:
            for item in out.reviews:
                unit = id_map.get(item.id.strip().upper())
                if unit is None or unit.id in found:
                    continue
                rev = _build_review(unit, item.scores, item.feedback, llm.name)
                if rev is not None:
                    found[unit.id] = rev

        # Split batch cost across reviews; attach llm_calls=1 to the first row so totals match.
        ok_count = max(1, len(found))
        first_written = False
        for unit in batch:
            if unit.id in found:
                rev = found[unit.id]
                stats["reviews_done"] += 1
                stats["review_scores"].append(rev.score)
                is_first = not first_written
                first_written = True
                row_cost = Cost(
                    llm_calls=call_cost.llm_calls if is_first else 0,
                    input_tokens=(
                        call_cost.input_tokens // ok_count
                        + (call_cost.input_tokens % ok_count if is_first else 0)
                    ),
                    cached_input_tokens=(
                        call_cost.cached_input_tokens // ok_count
                        + (call_cost.cached_input_tokens % ok_count if is_first else 0)
                    ),
                    output_tokens=(
                        call_cost.output_tokens // ok_count
                        + (call_cost.output_tokens % ok_count if is_first else 0)
                    ),
                    reasoning_tokens=(
                        call_cost.reasoning_tokens // ok_count
                        + (call_cost.reasoning_tokens % ok_count if is_first else 0)
                    ),
                    llm_seconds=call_cost.llm_seconds / ok_count,
                    seconds=call_cost.seconds / ok_count,
                )
                reviews_fh.write(
                    json.dumps(
                        {
                            "unit_id": unit.id,
                            "source": unit_source_key.get(unit.id, ""),
                            "review": rev.model_dump(mode="json"),
                            "cost": row_cost.model_dump(),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                mark_unit_review_finished(unit)
            elif not aborted_now:
                if allow_fallback and len(batch) > 1:
                    tel.review_fallbacks += 1
                    enqueue(1, "review_single", unit)
                else:
                    stats["reviews_failed"] += 1
                    failures_fh.write(
                        json.dumps(
                            {
                                "kind": "review",
                                "unit_id": unit.id,
                                "error": redact_secrets(err or "invalid_review", llm_secrets),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    failures_fh.flush()
                    mark_unit_review_finished(unit)
        reviews_fh.flush()

    started_wall = time.perf_counter()
    tel.started_monotonic = started_wall

    log(
        f"[START] papers={len(todo_inputs)} (skipped={skipped_papers}) "
        f"resumed_rev={stats['reviews_resumed_pending']} "
        f"conc={ctrl_gate.limit}..{ctrl_gate.max_limit} (min={ctrl_gate.min_limit}) "
        f"adaptive={ctrl_gate.adaptive} stream={cfg.stream} "
        f"review={cfg.review} (bs={cfg.review_batch_size})"
    )

    stop_event = asyncio.Event()
    running_tasks: set[asyncio.Task[None]] = set()
    inflight_samples: list[tuple[float, int, int]] = []

    def request_stop() -> None:
        nonlocal stopping
        if not stopping:
            stopping = True
            stats["interrupted"] = True
            log("[STOP] Interrupt received: draining in-flight work and flushing checkpoints...")
            wakeup.set()
        else:
            for t in list(running_tasks):
                t.cancel()
            wakeup.set()

    installed_signals: list[signal.Signals] = []
    if cfg.install_signal_handlers:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            with suppress(NotImplementedError, RuntimeError, ValueError):
                loop.add_signal_handler(sig, request_stop)
                installed_signals.append(sig)

    async def reporter() -> None:
        interval = max(1.0, cfg.report_interval)
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=interval)
            except TimeoutError:
                has_demand = (not pq.empty()) or (not feeder_exhausted and not stopping)
                await ctrl_gate.tick(has_demand=has_demand)
                elapsed = time.perf_counter() - started_wall
                inflight_samples.append((elapsed, ctrl_gate.in_flight, ctrl_gate.limit))
                fc = tel.formation_cost
                ec = tel.evaluation_cost
                fc_pct = fc.cached_input_tokens / max(1, fc.input_tokens) * 100
                ec_pct = ec.cached_input_tokens / max(1, ec.input_tokens) * 100
                pph = stats["papers_done"] / (elapsed / 3600.0) if elapsed > 1 else 0.0
                ttfb_p50, ttfb_p90 = ctrl_gate.current_ttfb_quantiles()
                log(
                    f"[T+{elapsed:5.0f}s] papers={stats['papers_done']}/{stats['papers_total']} "
                    f"(fail={stats['papers_failed']}) rev={stats['reviews_done']}/"
                    f"{stats['units_formed'] + stats['reviews_resumed_pending']} "
                    f"| conc={ctrl_gate.in_flight}/{ctrl_gate.limit} "
                    f"(peak={ctrl_gate.peak_in_flight}, zone={ctrl_gate.last_zone}) "
                    f"| ttfb={ttfb_p50:.0f}/{ttfb_p90:.0f}s | rate={pph:.0f} p/h "
                    f"| cache F={fc_pct:.1f}% R={ec_pct:.1f}% | errs={dict(tel.error_kinds)}"
                )

    rep_task = asyncio.create_task(reporter())

    async def run_one(kind: str, payload: Any) -> None:
        try:
            if kind == "window":
                ps, widx = payload
                await execute_window(ps, widx)
            elif kind == "review_batch":
                await execute_review_batch(payload)
            elif kind == "review_single":
                await execute_review_single(payload)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            key = f"worker_exc:{type(exc).__name__}"
            if tel.error_kinds[key] < 5:
                safe_exc = redact_secrets(str(exc), llm_secrets)
                log(f"  [WORKER ERR {kind}] {type(exc).__name__}: {safe_exc[:200]}")
            tel.error_kinds[key] += 1
        finally:
            check_client_abort()
            wakeup.set()

    try:
        while True:
            check_client_abort()
            await refill_p2()

            if stats["aborted"]:
                # Drain any queued unstarted work without dispatching to the broken channel
                while not pq.empty():
                    prio, _, _, _ = pq.get_nowait()
                    pq.task_done()
                    if prio == 2:
                        p2_queued = max(0, p2_queued - 1)
                if not running_tasks:
                    break
            else:
                while len(running_tasks) < ctrl_gate.limit and not pq.empty():
                    prio, _, kind, payload = pq.get_nowait()
                    pq.task_done()
                    if prio == 2:
                        p2_queued = max(0, p2_queued - 1)
                        if stopping:
                            continue
                    if check_client_abort():
                        break
                    task = asyncio.create_task(run_one(kind, payload))
                    running_tasks.add(task)
                    task.add_done_callback(lambda t: (running_tasks.discard(t), wakeup.set()))

                if not running_tasks and pq.empty():
                    if not stopping and any(review_pool.values()):
                        try_emit_review_batches(flush=True)
                        continue
                    if stopping or feeder_exhausted:
                        break

            wakeup.clear()
            with suppress(TimeoutError):
                await asyncio.wait_for(wakeup.wait(), timeout=0.5)
    finally:
        stop_event.set()
        with suppress(asyncio.CancelledError):
            await rep_task
        if running_tasks:
            await asyncio.gather(*running_tasks, return_exceptions=True)
        # Reconcile any active papers cut short by channel abort / interruption
        for ps in list(active_papers.values()):
            if not ps.finalized and (ps.attempted_windows > 0 or ps.window_outputs):
                finalize_paper(ps, force_partial=True)
        stats["papers_not_started"] = max(
            0,
            stats["papers_total"]
            - stats["papers_done"]
            - stats["papers_partial"]
            - stats["papers_failed"],
        )
        for sig in installed_signals:
            with suppress(NotImplementedError, RuntimeError, ValueError):
                asyncio.get_running_loop().remove_signal_handler(sig)
        if owns_client:
            await llm.close()
        papers_fh.close()
        windows_fh.close()
        reviews_fh.close()
        failures_fh.close()

    wall = time.perf_counter() - started_wall
    fc = tel.formation_cost
    ec = tel.evaluation_cost
    all_lats = sorted(tel.latencies_extract + tel.latencies_review)
    all_ttfbs = sorted(tel.ttfbs)
    tot_out = fc.output_tokens + ec.output_tokens
    n_ok = max(1, stats["papers_done"])
    pph = stats["papers_done"] / (wall / 3600.0) if wall > 0 else 0.0
    eff_conc = (fc.llm_seconds + ec.llm_seconds) / wall if wall > 0 else 0.0

    summary = {
        "ts": datetime.now(UTC).isoformat(),
        "config": {
            "papers_input": stats["papers_input"],
            "papers_skipped": stats["papers_skipped"],
            "papers_target": stats["papers_total"],
            "start_concurrency": cfg.start_concurrency,
            "min_concurrency": ctrl_gate.min_limit,
            "max_concurrency": ctrl_gate.max_limit,
            "adaptive": ctrl_gate.adaptive,
            "stream": cfg.stream,
            "reasoning_effort": cfg.reasoning_effort,
            "review": cfg.review,
            "review_batch_size": cfg.review_batch_size,
        },
        "outcomes": {
            "papers_done": stats["papers_done"],
            "papers_partial": stats["papers_partial"],
            "papers_failed": stats["papers_failed"],
            "papers_not_started": stats["papers_not_started"],
            "legacy_partial_in_done": stats["legacy_partial_in_done"],
            "units_formed": stats["units_formed"],
            "units_per_paper": round(stats["units_formed"] / n_ok, 2)
            if stats["papers_done"]
            else 0.0,
            "units_rejected": stats["units_rejected"],
            "reviews_resumed_pending": stats["reviews_resumed_pending"],
            "reviews_done": stats["reviews_done"],
            "reviews_failed": stats["reviews_failed"],
            "review_fallbacks": tel.review_fallbacks,
            "mean_review_score": round(statistics.mean(stats["review_scores"]), 3)
            if stats["review_scores"]
            else None,
            "interrupted": stats["interrupted"],
            "aborted": stats["aborted"],
            "abort_reason": stats["abort_reason"],
        },
        "throughput": {
            "wall_seconds": round(wall, 1),
            "papers_per_hour": round(pph, 1),
            "peak_in_flight": ctrl_gate.peak_in_flight,
            "peak_limit": ctrl_gate.peak_limit,
            "min_limit_reached": ctrl_gate.min_limit_reached,
            "final_limit": ctrl_gate.limit,
            "effective_concurrency": round(eff_conc, 1),
            "output_tokens_per_sec": round(tot_out / max(0.1, wall), 1),
        },
        "latency_seconds": {
            "all_p50": round(_percentile(all_lats, 50), 1),
            "all_p90": round(_percentile(all_lats, 90), 1),
            "all_p95": round(_percentile(all_lats, 95), 1),
            "ttfb_p50": round(_percentile(all_ttfbs, 50), 1),
            "ttfb_p90": round(_percentile(all_ttfbs, 90), 1),
            "base_ttfb": round(ctrl_gate.base_ttfb, 1) if ctrl_gate.base_ttfb else None,
        },
        "reliability": {
            "attempts_total": tel.attempts_total,
            "attempts_ok": tel.attempts_ok,
            "attempt_success_rate_pct": round(
                tel.attempts_ok / max(1, tel.attempts_total) * 100, 2
            ),
            "hard_failed_calls": tel.hard_failed_calls,
            "error_kinds": dict(tel.error_kinds),
            "aimd_increases": ctrl_gate.aimd_increases,
            "aimd_decreases": ctrl_gate.aimd_decreases,
            "circuit_trips": ctrl_gate.circuit_trips,
        },
        "cache_and_cost": {
            "formation_calls": fc.llm_calls,
            "formation_in": fc.input_tokens,
            "formation_cached": fc.cached_input_tokens,
            "formation_cache_pct": round(fc.cached_input_tokens / max(1, fc.input_tokens) * 100, 1),
            "formation_out": fc.output_tokens,
            "formation_reasoning": fc.reasoning_tokens,
            "evaluation_calls": ec.llm_calls,
            "evaluation_in": ec.input_tokens,
            "evaluation_cached": ec.cached_input_tokens,
            "evaluation_cache_pct": round(
                ec.cached_input_tokens / max(1, ec.input_tokens) * 100, 1
            ),
            "evaluation_out": ec.output_tokens,
            "evaluation_reasoning": ec.reasoning_tokens,
        },
    }
    (out_path / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


# --- Offline Batched SQLite Importer ------------------------------------------------------------


@dataclass
class BulkImportResult:
    directories: int = 0
    papers_imported: int = 0
    papers_skipped: int = 0
    units_imported: int = 0
    reviews_imported: int = 0
    reviews_skipped: int = 0
    formation_cost: Cost = field(default_factory=Cost)
    evaluation_cost: Cost = field(default_factory=Cost)


def import_bulk_to_library(
    lib: ExperienceLibrary,
    bulk_dirs: Sequence[str | Path],
    *,
    project: str | None = None,
    commit_every: int = 200,
) -> BulkImportResult:
    """Import one or more :func:`run_bulk_read` output folders into ``lib`` in fast batches.

    Idempotent: existing trajectories (by ``trajectory.id`` or normalized document source path),
    units (by ``unit.id``), and reviews (by ``review.id`` or ``unit_id``) are skipped cleanly.
    Runs no online maintenance or embedding calls.
    """
    result = BulkImportResult(directories=len(bulk_dirs))
    existing_traj_ids: set[str] = set()
    existing_sources: set[str] = set()
    for traj in lib.store.list_trajectories():
        existing_traj_ids.add(traj.id)
        info = document_info(traj)
        src = info.get("source") if info else None
        if src:
            existing_sources.add(src)
            existing_sources.add(_normalize_source_key(src))

    existing_unit_ids: set[str] = {u.id for u in lib.store.list_units()}
    existing_review_unit_ids: set[str] = set()
    existing_review_ids: set[str] = set()
    for rev in lib.store.reviews():
        existing_review_ids.add(rev.id)
        existing_review_unit_ids.add(rev.unit_id)

    pending_papers: list[tuple[Trajectory, list[ExperienceUnit], Cost]] = []
    pending_reviews: list[tuple[Review, Cost]] = []

    def flush_papers() -> None:
        if not pending_papers:
            return
        batch_cost = Cost()
        with lib.store.transaction():
            for traj, units, pcost in pending_papers:
                batch_cost = batch_cost + pcost
                lib.store.put_trajectory(traj)
                for unit in units:
                    if unit.id in existing_unit_ids:
                        continue
                    stamp: dict[str, Any] = {}
                    if unit.mechanism_id is None:
                        stamp["mechanism_id"] = lib.mechanism.id
                    if unit.project is None and traj.project is not None:
                        stamp["project"] = traj.project
                    if stamp:
                        unit = unit.model_copy(update=stamp)
                    lib.store.put_unit(
                        unit, operation="propose", reason=f"formed by {unit.formed_by}"
                    )
                    existing_unit_ids.add(unit.id)
                    result.units_imported += 1
        if batch_cost.llm_calls or batch_cost.input_tokens or batch_cost.output_tokens:
            lib._spend("formation", batch_cost)
            result.formation_cost = result.formation_cost + batch_cost
        pending_papers.clear()

    def flush_reviews() -> None:
        if not pending_reviews:
            return
        batch_cost = Cost()
        with lib.store.transaction():
            for rev, rcost in pending_reviews:
                batch_cost = batch_cost + rcost
                if rev.mechanism_id is None:
                    rev = rev.model_copy(update={"mechanism_id": lib.mechanism.id})
                lib.store.put_review(rev)
                result.reviews_imported += 1
        if batch_cost.llm_calls or batch_cost.input_tokens or batch_cost.output_tokens:
            lib._spend("evaluation", batch_cost)
            result.evaluation_cost = result.evaluation_cost + batch_cost
        pending_reviews.clear()

    for raw_dir in bulk_dirs:
        bdir = Path(raw_dir)
        papers_file = bdir / "papers_done.jsonl"
        reviews_file = bdir / "reviews_done.jsonl"

        for row in _iter_valid_jsonl(papers_file):
            traj = Trajectory.model_validate(row["trajectory"])
            if project is not None and traj.project != project:
                traj = traj.model_copy(update={"project": project})
            src_raw = str(row.get("source") or "")
            src_norm = _normalize_source_key(src_raw) if src_raw else ""
            if traj.id in existing_traj_ids or (
                src_raw and (src_raw in existing_sources or src_norm in existing_sources)
            ):
                result.papers_skipped += 1
                continue
            units = [ExperienceUnit.model_validate(u) for u in row.get("units", [])]
            pcost = Cost.model_validate(row["cost"]) if row.get("cost") else Cost()
            existing_traj_ids.add(traj.id)
            if src_raw:
                existing_sources.add(src_raw)
                existing_sources.add(src_norm)
            pending_papers.append((traj, units, pcost))
            result.papers_imported += 1
            if len(pending_papers) >= commit_every:
                flush_papers()
        flush_papers()

        for row in _iter_valid_jsonl(reviews_file):
            if "review" not in row:
                continue
            rev = Review.model_validate(row["review"])
            if (
                rev.id in existing_review_ids
                or rev.unit_id in existing_review_unit_ids
                or rev.unit_id not in existing_unit_ids
            ):
                result.reviews_skipped += 1
                continue
            rcost = Cost.model_validate(row["cost"]) if row.get("cost") else Cost()
            existing_review_ids.add(rev.id)
            existing_review_unit_ids.add(rev.unit_id)
            pending_reviews.append((rev, rcost))
            if len(pending_reviews) >= commit_every * 5:
                flush_reviews()
        flush_reviews()

    return result
