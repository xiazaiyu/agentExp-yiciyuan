"""Tests for high-throughput multi-client adaptive bulk reading and offline SQLite import."""

from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path
from typing import TypeVar

import pytest
from pydantic import BaseModel
from typer.testing import CliRunner

from agentexp.bulk import (
    AdaptiveConcurrencyGate,
    AsyncOpenAICompatClient,
    BulkConfig,
    BulkTelemetry,
    _build_doc_system,
    _build_review_systems,
    discover_bulk_inputs,
    import_bulk_to_library,
    run_bulk_read,
)
from agentexp.cli import app
from agentexp.evaluation.review import CRITERIA, _BatchReviewOut, _ReviewOut
from agentexp.formation.base import language_help, language_name
from agentexp.formation.document import _ReadOut
from agentexp.library import ExperienceLibrary
from agentexp.model import Cost

T = TypeVar("T", bound=BaseModel)


# --- Multi-client decentralized AIMD simulation ------------------------------------------------


def _simulate_relay_step(
    gates: list[AdaptiveConcurrencyGate],
    active_indices: list[int],
    *,
    now: float,
    capacity: float,
    base_ttfb: float = 42.0,
    rng: random.Random,
) -> tuple[float, int]:
    """Advance one 5-second simulated step on a shared variable-capacity reverse-proxied relay.

    Models queueing TTFB inflation as total load approaches ``capacity`` and hard proxy
    disconnects once TTFB exceeds a 125s reverse-proxy wall.
    """
    total_load = sum(gates[i].limit for i in active_indices)
    util = total_load / max(1.0, capacity)
    # Realistic convex queueing curve matching api.site empirical data:
    # util=0.1 -> ~42s, util=0.83 -> ~60s, util=1.0 -> ~74s, util=1.25 -> ~102s, util>1.4 -> >125s
    mean_ttfb = base_ttfb + 32.0 * (util**2.6)
    hard_errs = 0

    for idx in active_indices:
        g = gates[idx]
        # Approximate completions during this 5s step proportional to concurrency / latency.
        g.in_flight = g.limit
        completions = max(1, int(round(g.limit * 5.0 / max(20.0, mean_ttfb))))
        for _ in range(completions):
            sample_ttfb = max(5.0, rng.gauss(mean_ttfb, mean_ttfb * 0.14))
            dispatched_at = now - sample_ttfb
            if sample_ttfb >= 125.0:
                hard_errs += 1
                asyncio.run(g.record_error(dispatched_at, "conn_err", hard=True, has_demand=True))
            else:
                asyncio.run(g.record_ok(dispatched_at, sample_ttfb, has_demand=True))
        asyncio.run(g.tick(has_demand=True))
    return mean_ttfb, hard_errs


def test_multiclient_aimd_shares_reclaims_and_expands_offpeak() -> None:
    """Five uncoordinated teammates share a 240-slot daytime gateway, reclaim full capacity
    as teammates finish, and automatically expand past 350+ when off-peak capacity rises to 520."""
    sim_time = [0.0]
    rng = random.Random(42)

    gates = [
        AdaptiveConcurrencyGate(
            start_limit=16,
            min_limit=4,
            max_limit=600,
            adaptive=True,
            clock=lambda: sim_time[0],
            rng=random.Random(100 + i),
        )
        for i in range(5)
    ]

    # Phase 1: 5 teammates run together on a 240-slot daytime gateway (15 minutes simulated).
    for _ in range(180):
        sim_time[0] += 5.0
        _simulate_relay_step(gates, [0, 1, 2, 3, 4], now=sim_time[0], capacity=240.0, rng=rng)

    p1_limits = [g.limit for g in gates]
    p1_total = sum(p1_limits)
    assert 150 <= p1_total <= 310, f"5-client total should settle near 240, got {p1_limits}"
    assert min(p1_limits) >= 20, f"no teammate should starve in 5-way share: {p1_limits}"

    # Phase 2: Teammates 2, 3, 4 finish; only 0 and 1 remain (10 minutes simulated).
    for _ in range(120):
        sim_time[0] += 5.0
        _simulate_relay_step(gates, [0, 1], now=sim_time[0], capacity=240.0, rng=rng)

    p2_limits = [gates[0].limit, gates[1].limit]
    assert sum(p2_limits) >= 165, f"2 remaining clients should reclaim capacity: {p2_limits}"
    assert min(p2_limits) >= 60, f"2 remaining clients should share fairly: {p2_limits}"

    # Phase 3: Teammate 1 finishes; only 0 remains on the 240-slot daytime gateway (10 minutes).
    for _ in range(120):
        sim_time[0] += 5.0
        _simulate_relay_step(gates, [0], now=sim_time[0], capacity=240.0, rng=rng)

    assert 170 <= gates[0].limit <= 290, (
        f"lone runner should claim full ~240 daytime capacity, got {gates[0].limit}"
    )

    # Phase 4: Night/weekend off-peak arrives -> gateway capacity expands to 520 slots (15 min).
    for _ in range(180):
        sim_time[0] += 5.0
        _simulate_relay_step(gates, [0], now=sim_time[0], capacity=520.0, rng=rng)

    assert gates[0].limit >= 360, (
        f"lone runner should automatically expand off-peak toward 520 (max=600), got {gates[0].limit}"
    )


def test_latecomer_fairness_and_anti_starvation() -> None:
    """A latecomer joining at start=16 catches up to an incumbent already saturating the gateway."""
    sim_time = [0.0]
    rng = random.Random(7)
    incumbent = AdaptiveConcurrencyGate(
        start_limit=220,
        min_limit=4,
        max_limit=600,
        clock=lambda: sim_time[0],
        rng=random.Random(1),
    )
    latecomer = AdaptiveConcurrencyGate(
        start_limit=16,
        min_limit=4,
        max_limit=600,
        clock=lambda: sim_time[0],
        rng=random.Random(2),
    )
    gates = [incumbent, latecomer]
    for _ in range(240):  # 20 simulated minutes
        sim_time[0] += 5.0
        _simulate_relay_step(gates, [0, 1], now=sim_time[0], capacity=240.0, rng=rng)

    assert latecomer.limit >= 60, (
        f"latecomer should catch up from 16, got incumbent={incumbent.limit} late={latecomer.limit}"
    )
    assert incumbent.limit < 200, (
        f"incumbent should yield share, got incumbent={incumbent.limit} late={latecomer.limit}"
    )


def test_gate_startup_guard_refractory_and_circuit_breaker() -> None:
    """Verify startup no-blind-growth, post-decrease stale-sample protection, and outage breaker."""
    now = [0.0]
    g = AdaptiveConcurrencyGate(
        start_limit=16,
        min_limit=4,
        max_limit=600,
        eval_interval=10.0,
        decrease_cooldown=20.0,
        clock=lambda: now[0],
        rng=random.Random(0),
    )
    g.in_flight = 16

    # Before any completions arrive, advancing time must NOT blindly increase limit.
    now[0] = 30.0
    asyncio.run(g.tick(has_demand=True))
    assert g.limit == 16

    # Soft errors (e.g. stream_api_err) do not trip the hard-error circuit breaker.
    for _ in range(12):
        now[0] += 1.0
        asyncio.run(g.record_error(now[0] - 5.0, "stream_api_err", hard=False))
    assert g.circuit_trips == 0
    assert g.limit == 16

    # Severe 429 triggers immediate multiplicative decrease.
    g.limit = 100
    g.in_flight = 100
    now[0] += 1.0
    t_dec = now[0]
    asyncio.run(g.record_error(t_dec - 10.0, "429", hard=True))
    after_429 = g.limit
    assert after_429 == 62
    assert g.aimd_decreases == 1

    # Stale high-TTFB samples dispatched BEFORE t_dec must not cause a second decrease.
    now[0] = t_dec + 30.0
    for i in range(8):
        asyncio.run(g.record_ok(t_dec - 5.0 - i, 118.0))
    assert g.limit == after_429

    # 10 consecutive hard errors trip the outage circuit breaker and halve limit.
    for _ in range(10):
        now[0] += 0.5
        asyncio.run(g.record_error(now[0] - 2.0, "conn_err", hard=True))
    assert g.circuit_trips == 1
    assert g.limit <= after_429 // 2


# --- End-to-end bulk pipeline, exact resume, and SQLite import ---------------------------------


class _FakeAsyncBulkLLM:
    """Deterministic fake async LLM supporting extraction, batch review, and single fallback."""

    def __init__(self, *, drop_alias_once: str | None = None) -> None:
        self.name = "fake:bulk-model"
        self.calls: list[tuple[str, str]] = []
        self._drop_alias_once = drop_alias_once

    async def complete_json(
        self,
        prompt: str,
        schema: type[T],
        *,
        system: str,
        stage: str,
        json_retries: int = 1,
    ) -> tuple[T | None, Cost, str | None]:
        self.calls.append((stage, prompt[:80]))
        await asyncio.sleep(0.001)
        cost = Cost(
            llm_calls=1,
            input_tokens=1000,
            cached_input_tokens=400,
            output_tokens=300,
            reasoning_tokens=150,
            llm_seconds=0.05,
            seconds=0.05,
        )
        if schema is _ReadOut:
            # Extract the LAST passage in the prompt (skipping any <document_context> excerpts).
            import re

            matches = re.findall(r"(?m)^\[(\d+)\][^\n]*\n([^\n]+)", prompt)
            if matches:
                p0 = int(matches[-1][0])
                quote_text = matches[-1][1].strip()[:80]
            else:
                p0, quote_text = 0, "hybrid lexical and dense retrieval"
            title_m = re.search(r"Document: ([^\n]+)", prompt)
            doc_tag = title_m.group(1).strip() if title_m else "Paper"
            out = _ReadOut.model_validate(
                {
                    "published": "2025",
                    "domain": "IR / Neural Search",
                    "lessons": [
                        {
                            "title": f"Hybrid retrieval on {doc_tag} p{p0}",
                            "text": f"Use hybrid lexical and dense retrieval on {doc_tag} window {p0}",
                            "analysis": "Dense embeddings capture semantics while BM25 preserves exact rare term matching.",
                            "decision_guide": "Combine both signals when queries mix domain jargon and paraphrase.",
                            "when": f"when ranking long academic documents in {doc_tag}",
                            "scope": "evaluated on two IR benchmarks in this paper",
                            "evidence_spans": [[p0, p0]],
                            "quote": quote_text,
                        }
                    ],
                    "procedures": [],
                }
            )
            return out, cost, None

        if schema is _BatchReviewOut:
            import re

            aliases = re.findall(r'<item id="(U\d+)">', prompt)
            reviews = []
            for alias in aliases:
                if self._drop_alias_once == alias:
                    self._drop_alias_once = None
                    continue
                reviews.append(
                    {
                        "id": alias,
                        "scores": [
                            {"criterion": c, "comment": "well grounded", "score": 4}
                            for c in CRITERIA
                        ],
                        "feedback": "clear and grounded",
                    }
                )
            return _BatchReviewOut.model_validate({"reviews": reviews}), cost, None

        if schema is _ReviewOut:
            out = _ReviewOut.model_validate(
                {
                    "scores": [
                        {"criterion": c, "comment": "solid fallback review", "score": 5}
                        for c in CRITERIA
                    ],
                    "feedback": "strong single-unit review",
                }
            )
            return out, cost, None

        raise AssertionError(f"unexpected schema: {schema}")

    async def close(self) -> None:
        return None


def _write_paper(directory: Path, name: str, *, multi_window: bool = False) -> Path:
    body = (
        f"# {name}\n\n"
        "## Abstract\n\n"
        "We evaluate hybrid lexical and dense retrieval across diverse academic queries.\n\n"
        "## Method\n\n"
        "Combining BM25 with neural embeddings improves recall at 100 by 6.4 points.\n\n"
    )
    if multi_window:
        body += ("## Experiments\n\n" + ("Detailed experimental passage on ranking metrics. " * 120) + "\n\n") * 4
    p = directory / f"{name}.md"
    p.write_text(body, encoding="utf-8")
    return p


def test_bulk_read_pipeline_fallback_resume_and_sqlite_import(tmp_path: Path) -> None:
    papers_dir = tmp_path / "papers"
    papers_dir.mkdir()
    for i in range(4):
        _write_paper(papers_dir, f"paper_{i}", multi_window=(i == 0))

    out_alice = tmp_path / "out_alice"
    fake = _FakeAsyncBulkLLM(drop_alias_once="U2")
    tel = BulkTelemetry()
    cfg = BulkConfig(
        start_concurrency=4,
        min_concurrency=2,
        max_concurrency=16,
        window_chars=4_000,
        review=True,
        review_batch_size=3,
        report_interval=60.0,
    )

    inputs = discover_bulk_inputs(papers_dir)
    assert len(inputs) == 4

    summary = asyncio.run(
        run_bulk_read(
            inputs,
            out_alice,
            config=cfg,
            llm_client=fake,
            telemetry=tel,
            on_progress=lambda _: None,
        )
    )
    assert summary["outcomes"]["papers_done"] == 4
    assert summary["outcomes"]["papers_failed"] == 0
    assert summary["outcomes"]["units_formed"] >= 5  # paper_0 has multiple windows
    assert summary["outcomes"]["reviews_done"] == summary["outcomes"]["units_formed"]
    assert summary["outcomes"]["review_fallbacks"] == 1  # dropped U2 fell back cleanly
    assert (out_alice / "summary.json").exists()

    # Simulate partial crash: truncate last review, append a corrupt trailing JSONL fragment,
    # and add 1 new paper -> resume must skip the 4 done papers, finish the missing review,
    # and extract only the 1 new paper.
    reviews_path = out_alice / "reviews_done.jsonl"
    rev_lines = [ln for ln in reviews_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    removed_count = 1
    reviews_path.write_text("\n".join(rev_lines[:-removed_count]) + "\n", encoding="utf-8")

    papers_path = out_alice / "papers_done.jsonl"
    with papers_path.open("a", encoding="utf-8") as fh:
        fh.write('{"truncated_crash_line": ')

    _write_paper(papers_dir, "paper_4")
    fake2 = _FakeAsyncBulkLLM()
    resumed = asyncio.run(
        run_bulk_read(
            discover_bulk_inputs(papers_dir),
            out_alice,
            config=cfg,
            llm_client=fake2,
            on_progress=lambda _: None,
        )
    )
    assert resumed["config"]["papers_skipped"] == 4
    assert resumed["outcomes"]["papers_done"] == 1
    assert resumed["outcomes"]["reviews_resumed_pending"] == removed_count
    assert resumed["outcomes"]["reviews_done"] == removed_count + resumed["outcomes"]["units_formed"]
    # Only paper_4 should have triggered formation calls.
    formation_calls = [c for c in fake2.calls if c[0] == "formation"]
    assert len(formation_calls) == 1

    # Second teammate's independent output folder
    bob_dir = tmp_path / "bob_papers"
    bob_dir.mkdir()
    _write_paper(bob_dir, "bob_paper_0")
    out_bob = tmp_path / "out_bob"
    asyncio.run(
        run_bulk_read(
            discover_bulk_inputs(bob_dir),
            out_bob,
            config=cfg,
            llm_client=_FakeAsyncBulkLLM(),
            on_progress=lambda _: None,
        )
    )

    # Merge both Alice's and Bob's folders into one SQLite library offline.
    db_path = tmp_path / "merged.db"
    with ExperienceLibrary.open(db_path, embedder=None) as lib:
        imp = import_bulk_to_library(lib, [out_alice, out_bob])
        assert imp.directories == 2
        assert imp.papers_imported == 6
        assert imp.papers_skipped == 0
        assert imp.units_imported >= 7
        assert imp.reviews_imported == imp.units_imported
        assert imp.formation_cost.llm_calls > 0
        assert imp.evaluation_cost.llm_calls > 0

        # Every imported unit has a stored review readable via standard library API.
        units = lib.store.list_units()
        assert len(units) == imp.units_imported
        for u in units:
            rev = lib.review_of(u.id)
            assert rev is not None
            assert 1.0 <= rev.score <= 5.0

        # Idempotent re-import skips everything cleanly.
        imp2 = import_bulk_to_library(lib, [out_alice, out_bob])
        assert imp2.papers_imported == 0
        assert imp2.papers_skipped == 6
        assert imp2.units_imported == 0
        assert imp2.reviews_imported == 0


def test_discover_bulk_inputs_manifest_and_sharding(tmp_path: Path) -> None:
    p1 = _write_paper(tmp_path, "a")
    p2 = _write_paper(tmp_path, "b")
    p3 = _write_paper(tmp_path, "c")

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            [
                {"path": str(p1), "title": "Paper A", "published": "2024", "venue": "WWW"},
                {"path": str(p2), "title": "Paper B", "venue": "SIGIR"},
                {"path": str(p3)},
            ]
        ),
        encoding="utf-8",
    )
    shard = discover_bulk_inputs(manifest, offset=1, limit=2)
    assert len(shard) == 2
    assert shard[0].title == "Paper B"
    assert shard[0].meta == {"venue": "SIGIR"}
    assert shard[1].path == p3


@pytest.mark.parametrize("language", ["zh", "en"])
def test_bulk_language_is_in_extraction_and_both_review_prompts(language: str) -> None:
    expected = language_name(language)
    for ask_published in (True, False):
        opts = {"ask_published": ask_published, "ask_domain": True}
        base = _build_doc_system(**opts, language="")
        system = _build_doc_system(**opts, language=language)
        assert expected in system
        assert system == base + "\n\n" + language_help(language)
    for base, localized in zip(
        _build_review_systems(""), _build_review_systems(language), strict=True
    ):
        assert localized.startswith(base)
        assert expected in localized[len(base) :]
        assert "comment" in localized[len(base) :] and "feedback" in localized[len(base) :]


def test_cli_bulk_uses_chinese_by_default_and_allows_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []

    async def capture_config(*args, config: BulkConfig, **kwargs):
        seen.append(config.language)
        return {}

    monkeypatch.setattr("agentexp.bulk.run_bulk_read", capture_config)
    paper = _write_paper(tmp_path, "english-paper")
    runner = CliRunner(env={"AGENTEXP_NO_DOTENV": "1"})
    args = ["bulk-read", str(paper), "--out", str(tmp_path / "out"), "--llm", "fake"]
    for extra in ([], ["--language", "en"]):
        result = runner.invoke(app, [*args, *extra])
        assert result.exit_code == 0, result.output
    assert seen == ["zh", "en"]
    assert BulkConfig().language == "zh"


@pytest.mark.parametrize(
    ("model", "effort", "stream"),
    [
        ("deepseek-v4.1-flash", "high", True),
        ("deepseek-v4-flash", "high", False),
        ("deepseek-v4-flash", None, True),
        ("other-model", "high", False),
    ],
)
def test_cli_bulk_reasoning_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str, effort: str | None, stream: bool
) -> None:
    """Capture the SDK's serialized extraction and review requests without making network calls."""
    pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    fake = _FakeAsyncBulkLLM()
    bodies = []

    async def send(_client, request, **kwargs):
        body = json.loads(request.content)
        bodies.append(body)
        system, user = body["messages"]
        schema = _ReadOut if len(bodies) == 1 else _ReviewOut
        result, _, _ = await fake.complete_json(
            user["content"], schema, system=system["content"], stage="test"
        )
        answer = {"content": result.model_dump_json()}
        if body.get("stream"):
            chunk = json.dumps({"choices": [{"index": 0, "delta": answer}]})
            return httpx.Response(
                200,
                request=request,
                headers={"content-type": "text/event-stream"},
                content=f"data: {chunk}\n\ndata: [DONE]\n\n",
            )
        return httpx.Response(200, request=request, json={"choices": [{"message": answer}]})

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    monkeypatch.setattr(
        "agentexp.bulk.resolve_async_llm_params",
        lambda spec: dict(
            model=model,
            base_url="https://example.invalid/v1",
            api_key="unused",
            name="fake",
            max_tokens=16384,
        ),
    )
    paper = _write_paper(tmp_path, "paper")
    out = tmp_path / "out"
    args = ["bulk-read", str(paper), "--out", str(out), "--llm", "fake", "--language", "en"]
    if effort is not None:
        args.extend(["--reasoning-effort", effort])
    if not stream:
        args.append("--no-stream")
    result = CliRunner(env={"AGENTEXP_NO_DOTENV": "1"}).invoke(app, args)
    assert result.exit_code == 0, result.output
    summary = json.loads((out / "summary.json").read_text())
    assert summary["outcomes"]["reviews_done"] == 1, result.output
    assert summary["config"]["reasoning_effort"] == effort
    assert len(bodies) == 2
    for body in bodies:
        assert body.get("stream", False) == stream
        if effort is None:
            assert "reasoning_effort" not in body
        else:
            assert body["reasoning_effort"] == effort
        if model.startswith("deepseek-") and effort:
            assert body["thinking"] == {"type": "enabled"}
        else:
            assert "thinking" not in body


class _ScriptedBulkClient(AsyncOpenAICompatClient):
    """Keep the real JSON validation and correction loop, replacing just the HTTP calls."""

    def __init__(self, language: str, *replies: BaseModel) -> None:
        self.language = language
        self.telemetry = BulkTelemetry()
        self.replies = iter(replies)
        self.prompts: list[str] = []

    async def _complete_with_retries(self, prompt: str, system: str, *, stage: str):
        self.prompts.append(prompt)
        return next(self.replies).model_dump_json(), Cost(llm_calls=1), None


def test_bulk_zh_corrects_english_prose_but_keeps_quotes_and_technical_terms() -> None:
    lesson = dict(
        title="Retrieval Augmented Generation",
        text="Combine lexical and dense retrieval when the query contains rare identifiers.",
        when="当 BM25 和 dense retrieval 的召回结果差异较大时",
        evidence_spans=[[0, 0]],
        quote="We evaluate hybrid lexical and dense retrieval across diverse academic queries.",
    )
    original = _ReadOut(lessons=[lesson])
    fixed = original.model_copy(deep=True)
    fixed.domain = "IR / Information Retrieval and Natural Language Processing"
    fixed.lessons[0].text = "查询包含罕见标识符时，结合 BM25 和 dense retrieval。"
    fixed.lessons[0].analysis = "BERT / LoRA / PR-AUC"
    fixed.lessons[0].decision_guide = "`if not found: return the next available result`"
    client = _ScriptedBulkClient("zh", original, fixed)
    result, cost, error = asyncio.run(
        client.complete_json("read", _ReadOut, system="extract", stage="formation")
    )
    assert result == fixed and error is None
    assert cost.llm_calls == 2
    assert "lessons[0].text" in client.prompts[1]
    assert "Simplified Chinese" in client.prompts[1]


@pytest.mark.parametrize("language", ["zh", "en", "fr", ""])
def test_bulk_english_review_only_rejected_in_chinese_mode(language: str) -> None:
    review = _BatchReviewOut.model_validate(
        {
            "reviews": [
                {"id": "U1", "scores": [], "feedback": "证据充分。"},
                {
                    "id": "U2",
                    "scores": [
                        {
                            "criterion": "actionability",
                            "score": 3,
                            "comment": "The suggested steps lack enough detail to reproduce the result.",
                        }
                    ],
                    "feedback": "补充步骤。",
                },
            ]
        }
    )
    client = _ScriptedBulkClient(language, review, review)
    result, cost, error = asyncio.run(
        client.complete_json("rate", _BatchReviewOut, system="review", stage="evaluation")
    )
    if language == "zh":
        assert result is None and cost.llm_calls == 2
        assert error and "language_mismatch: reviews[1].scores[0].comment" in error
        assert client.telemetry.error_kinds == {"language_mismatch": 2}
    else:
        assert result == review and cost.llm_calls == 1 and error is None


def test_cli_bulk_help_and_import_bulk(tmp_path: Path) -> None:
    runner = CliRunner(env={"NO_COLOR": "1", "COLUMNS": "200"})
    res = runner.invoke(app, ["bulk-read", "--help"])
    assert res.exit_code == 0
    assert "--max-concurrency" in res.output
    assert "--start-concurrency" in res.output

    # Run bulk-read programmatically then test `agentexp import-bulk` via CLI.
    papers_dir = tmp_path / "docs"
    papers_dir.mkdir()
    _write_paper(papers_dir, "cli_doc")
    out_dir = tmp_path / "out_cli"
    asyncio.run(
        run_bulk_read(
            discover_bulk_inputs(papers_dir),
            out_dir,
            config=BulkConfig(report_interval=60.0),
            llm_client=_FakeAsyncBulkLLM(),
            on_progress=lambda _: None,
        )
    )
    db_path = tmp_path / "cli.db"
    imp_res = runner.invoke(app, ["import-bulk", str(out_dir), "--db", str(db_path)])
    assert imp_res.exit_code == 0, imp_res.output
    payload = json.loads(imp_res.output)
    assert payload["papers_imported"] == 1
    assert payload["units_imported"] >= 1
    assert payload["reviews_imported"] == payload["units_imported"]
