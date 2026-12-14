"""Unit tests for scripts/yiciyuan_bulk.py lowest-cost base-hit strategy runner."""

from __future__ import annotations

import asyncio
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import yiciyuan_bulk as yb  # noqa: E402
from agentexp.bulk import AdaptiveConcurrencyGate, _build_doc_system, _build_review_systems  # noqa: E402
from agentexp.evaluation.review import _BatchReviewOut, _ReviewOut  # noqa: E402
from agentexp.formation.document import _LessonOut, _ProcedureOut, _ReadOut  # noqa: E402


def test_embedded_examples_strictly_match_pydantic_schema():
    blocks = re.findall(
        r"```json\s*(\{.*?\})\s*```", yb._EXT_SEC_EXAMPLES_A + yb._EXT_SEC_EXAMPLES_B, re.S
    )
    assert len(blocks) == 8
    for blk in blocks:
        obj = json.loads(blk)
        if "steps" in obj:
            _ProcedureOut.model_validate(obj)
        else:
            _LessonOut.model_validate(obj)


def _make_stream(content: str, prompt_tokens: int, cached_tokens: int | None, out_tokens: int, reasoning_tokens: int = 100):
    usage_kwargs: dict = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": out_tokens,
        "completion_tokens_details": SimpleNamespace(reasoning_tokens=reasoning_tokens),
    }
    if cached_tokens is not None:
        usage_kwargs["prompt_tokens_details"] = SimpleNamespace(cached_tokens=cached_tokens)

    chunks = [
        SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content=content), finish_reason=None)],
            usage=None,
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content=""), finish_reason="stop")],
            usage=None,
        ),
        SimpleNamespace(choices=[], usage=SimpleNamespace(**usage_kwargs)),
    ]

    class _AsyncStream:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def __aiter__(self):
            self._it = iter(chunks)
            return self

        async def __anext__(self):
            try:
                return next(self._it)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

    return _AsyncStream()


def test_pricing_base_vs_base2():
    p = yb.Pricing()
    # base hit: 0.15*(8000-4096) + 0.12*4096 + 0.30*10000 = 585.6 + 491.52 + 3000 = 4077.12 microUSD
    assert p.call_usd(8000, 4096, 10000) == pytest.approx(0.00407712, rel=1e-6)
    # base2 miss: 0.375*8000 + 0.75*10000 = 3000 + 7500 = 10500 microUSD
    assert p.call_usd(8000, 0, 10000) == pytest.approx(0.0105, rel=1e-6)
    assert p.call_usd(8000, None, 10000) == pytest.approx(0.0105, rel=1e-6)


def test_unify_formation_system_merges_published_variants():
    s_no_pub = _build_doc_system(ask_published=False, ask_domain=True, language="zh")
    s_with_pub = _build_doc_system(ask_published=True, ask_domain=True, language="zh")
    assert s_no_pub != s_with_pub
    assert yb.unify_formation_system(s_no_pub) == s_with_pub
    assert yb.unify_formation_system(s_with_pub) == s_with_pub


def test_verified_builtin_tiers_zero_dep_match_targets():
    gate = AdaptiveConcurrencyGate(start_limit=1, min_limit=1, max_limit=1)
    tel = yb.BaseCostTelemetry(yb.Pricing())
    client = yb.YiciyuanBaseClient(
        model=yb.DEFAULT_MODEL,
        base_url=yb.DEFAULT_URL,
        api_key="dummy",
        gate=gate,
        telemetry=tel,
        cost_telemetry=tel,
        reasoning_effort="high",
        review_reasoning_effort="low",
        strategy="static",
        tokenizer=None,
    )
    doc_sys = _build_doc_system(ask_published=True, ask_domain=True, language="zh")
    doc_sys += "\n\nRespond with only a JSON object that matches this JSON schema:\n" + json.dumps(
        _ReadOut.model_json_schema(), separators=(",", ":")
    )
    ext_tiers = client._build_tiers(doc_sys, "formation", "high")
    assert [t.target_1024 for t in ext_tiers] == [5120, 7168]

    rs, rb = _build_review_systems("zh")
    rb += "\n\nRespond with only a JSON object that matches this JSON schema:\n" + json.dumps(
        _BatchReviewOut.model_json_schema(), separators=(",", ":")
    )
    rs += "\n\nRespond with only a JSON object that matches this JSON schema:\n" + json.dumps(
        _ReviewOut.model_json_schema(), separators=(",", ":")
    )
    rb_tiers = client._build_tiers(rb, "evaluation", "low")
    assert [t.target_1024 for t in rb_tiers] == [4096, 6144]
    rs_tiers = client._build_tiers(rs, "evaluation", "low")
    assert [t.target_1024 for t in rs_tiers] == [3072]
    asyncio.run(client.close())


def test_static_tier_lazy_warmup_dedupes_concurrency_and_auto_heals():
    async def _run():
        gate = AdaptiveConcurrencyGate(start_limit=8, min_limit=1, max_limit=8)
        tel = yb.BaseCostTelemetry(yb.Pricing())
        client = yb.YiciyuanBaseClient(
            model=yb.DEFAULT_MODEL,
            base_url=yb.DEFAULT_URL,
            api_key="dummy",
            gate=gate,
            telemetry=tel,
            cost_telemetry=tel,
            reasoning_effort="high",
            review_reasoning_effort="low",
            strategy="static",
            warmup_delay_s=0.0,
            idle_rewarm_s=60.0,
            tokenizer=None,
        )
        calls: list[dict] = []

        async def fake_create(**kwargs):
            calls.append(kwargs)
            is_warm = kwargs["max_tokens"] == 1
            if is_warm:
                await asyncio.sleep(0.02)
                return _make_stream("", prompt_tokens=5393, cached_tokens=0, out_tokens=1, reasoning_tokens=1)
            return _make_stream('{"ok": true}', prompt_tokens=8500, cached_tokens=5120, out_tokens=500, reasoning_tokens=400)

        client._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
        doc_sys = _build_doc_system(ask_published=False, ask_domain=True, language="zh")
        doc_sys += "\n\nRespond with only a JSON object that matches this JSON schema:\n" + json.dumps(
            _ReadOut.model_json_schema(), separators=(",", ":")
        )

        # Fire 5 concurrent windows fitting T5120 -> MUST trigger ONLY 1 init warmup!
        res = await asyncio.gather(
            *(client._complete_with_retries(f"paper body {i} " * 400, doc_sys, stage="formation") for i in range(5))
        )
        assert all(err is None for _, _, err in res)
        warm_calls = [c for c in calls if c["max_tokens"] == 1]
        formal_calls = [c for c in calls if c["max_tokens"] != 1]
        assert len(warm_calls) == 1
        assert len(formal_calls) == 5
        rep = tel.report(units_formed=10)
        assert rep["stages"]["init_warmup"]["calls"] == 1
        assert rep["stages"]["formation"]["base_hits"] == 5
        assert rep["stages"]["formation"]["base2_misses"] == 0
        await client.close()

    asyncio.run(_run())


def test_channel_integrity_guard_blocks_dropped_system_by_default():
    async def _run():
        gate = AdaptiveConcurrencyGate(start_limit=2, min_limit=1, max_limit=2)
        tel = yb.BaseCostTelemetry(yb.Pricing())
        client = yb.YiciyuanBaseClient(
            model=yb.DEFAULT_MODEL,
            base_url=yb.DEFAULT_URL,
            api_key="dummy",
            gate=gate,
            telemetry=tel,
            cost_telemetry=tel,
            reasoning_effort="high",
            strategy="static",
            warmup_delay_s=0.0,
            tokenizer=None,
            strict_channel_guard=True,
        )
        call_count = 0

        async def broken_create(**kwargs):
            nonlocal call_count
            call_count += 1
            # Simulate upstream silently dropping the entire system prompt during warmup!
            return _make_stream("bad non-json", prompt_tokens=300, cached_tokens=None, out_tokens=50, reasoning_tokens=0)

        client._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=broken_create)))
        doc_sys = _build_doc_system(ask_published=True, ask_domain=True, language="zh")
        doc_sys += "\n\nRespond with only a JSON object that matches this JSON schema:\n" + json.dumps(
            _ReadOut.model_json_schema(), separators=(",", ":")
        )
        text, _, err = await client._complete_with_retries("short user text", doc_sys, stage="formation")
        assert text is None and err and "channel_aborted" in err
        # Must NOT have dispatched the formal request after warmup detected system_dropped!
        assert call_count == 1
        assert any(a["kind"] == "system_dropped_warmup" for a in tel.channel_anomalies)
        # Subsequent requests are immediately blocked without sending any network call
        text2, _, err2 = await client._complete_with_retries("another paper", doc_sys, stage="formation")
        assert text2 is None and err2 and "channel_aborted" in err2
        assert call_count == 1
        await client.close()

    asyncio.run(_run())


def test_formal_system_drop_detected_even_with_long_user_prompt():
    async def _run():
        gate = AdaptiveConcurrencyGate(start_limit=2, min_limit=1, max_limit=2)
        tel = yb.BaseCostTelemetry(yb.Pricing())
        client = yb.YiciyuanBaseClient(
            model=yb.DEFAULT_MODEL,
            base_url=yb.DEFAULT_URL,
            api_key="dummy",
            gate=gate,
            telemetry=tel,
            cost_telemetry=tel,
            reasoning_effort="high",
            strategy="static",
            warmup_delay_s=0.0,
            tokenizer=None,
            strict_channel_guard=True,
        )

        async def mixed_create(**kwargs):
            if kwargs["max_tokens"] == 1:
                # Healthy T7168 warmup (~7523 sys tokens)
                return _make_stream("", prompt_tokens=7530, cached_tokens=7168, out_tokens=1, reasoning_tokens=1)
            # Formal call has ~7523 sys + ~7500 user ≈ 15,000 expected, but upstream returns 6900
            # (above sys_tokens*0.85=6394, yet missing the entire system prompt!)
            return _make_stream('{"lessons":[]}', prompt_tokens=6900, cached_tokens=0, out_tokens=50, reasoning_tokens=20)

        client._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=mixed_create)))
        doc_sys = _build_doc_system(ask_published=True, ask_domain=True, language="zh")
        doc_sys += "\n\nRespond with only a JSON object that matches this JSON schema:\n" + json.dumps(
            _ReadOut.model_json_schema(), separators=(",", ":")
        )
        long_user = ("实验步骤与对比结果分析说明。" * 800)
        text, _, err = await client._complete_with_retries(long_user, doc_sys, stage="formation")
        assert text is None and err and "channel_aborted" in err
        assert any(a["kind"] == "system_dropped" for a in tel.channel_anomalies)
        await client.close()

    asyncio.run(_run())


def test_failed_timeout_and_missing_usage_recorded_in_cost_report():
    async def _run():
        gate = AdaptiveConcurrencyGate(start_limit=2, min_limit=1, max_limit=2)
        tel = yb.BaseCostTelemetry(yb.Pricing())
        client = yb.YiciyuanBaseClient(
            model=yb.DEFAULT_MODEL,
            base_url=yb.DEFAULT_URL,
            api_key="dummy",
            gate=gate,
            telemetry=tel,
            cost_telemetry=tel,
            reasoning_effort="high",
            strategy="static",
            warmup_delay_s=0.0,
            max_retries=0,
            tokenizer=None,
        )

        async def flaky_create(**kwargs):
            if kwargs["max_tokens"] == 1:
                return _make_stream("", prompt_tokens=5390, cached_tokens=5120, out_tokens=1, reasoning_tokens=1)
            raise asyncio.TimeoutError("simulated gateway timeout")

        client._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=flaky_create)))
        doc_sys = _build_doc_system(ask_published=True, ask_domain=True, language="zh")
        doc_sys += "\n\nRespond with only a JSON object that matches this JSON schema:\n" + json.dumps(
            _ReadOut.model_json_schema(), separators=(",", ":")
        )
        text, cost, err = await client._complete_with_retries("paper body " * 200, doc_sys, stage="formation")
        assert text is None and err and "timeout" in err
        assert cost.unmetered_calls == 1
        rep = tel.report()
        assert rep["stages"]["formation"]["calls"] == 1
        assert rep["stages"]["formation"]["failed_calls"] == 1
        assert rep["stages"]["formation"]["unmetered_errors"] == 1
        assert rep["stages"]["formation"]["unknown"] == 1
        assert rep["total_failed_calls"] == 1
        assert rep["total_unknown_calls"] == 1
        await client.close()

    asyncio.run(_run())


def test_review_reasoning_effort_none_not_overridden_by_extraction_high():
    args = yb.parse_args(
        ["./papers", "--out", "/tmp/out", "--reasoning-effort", "high", "--review-reasoning-effort", "none"]
    )
    ext_e, rev_e = yb._resolve_efforts(args)
    assert ext_e == "high"
    assert rev_e is None

    gate = AdaptiveConcurrencyGate(start_limit=1, min_limit=1, max_limit=1)
    tel = yb.BaseCostTelemetry(yb.Pricing())
    client = yb.YiciyuanBaseClient(
        model=yb.DEFAULT_MODEL,
        base_url=yb.DEFAULT_URL,
        api_key="dummy",
        gate=gate,
        telemetry=tel,
        cost_telemetry=tel,
        reasoning_effort=ext_e,
        review_reasoning_effort=rev_e,
        tokenizer=None,
    )
    assert client._effort_for_stage("formation") == "high"
    assert client._effort_for_stage("evaluation") is None
    asyncio.run(client.close())

    # Default when omitted uses extraction high + review low
    args_default = yb.parse_args(["./papers", "--out", "/tmp/out", "--reasoning-effort", "high"])
    assert yb._resolve_efforts(args_default) == ("high", "low")
    args_hh = yb.parse_args(
        ["./papers", "--out", "/tmp/out", "--reasoning-effort", "high", "--review-reasoning-effort", "high"]
    )
    assert yb._resolve_efforts(args_hh) == ("high", "high")
    # Default tokenizer_dir must NOT point to any personal hardcoded path
    assert args_default.tokenizer_dir is None
    assert args_default.api_key_env == "YICIYUAN_API_KEY"


def test_cascade_single_and_batch_review_use_distinct_tier_keys():
    async def _run():
        gate = AdaptiveConcurrencyGate(start_limit=2, min_limit=1, max_limit=2)
        tel = yb.BaseCostTelemetry(yb.Pricing())
        client = yb.YiciyuanBaseClient(
            model=yb.DEFAULT_MODEL,
            base_url=yb.DEFAULT_URL,
            api_key="dummy",
            gate=gate,
            telemetry=tel,
            cost_telemetry=tel,
            reasoning_effort="high",
            strategy="cascade",
            warmup_delay_s=0.0,
            tokenizer=None,
        )
        warm_prompts: list[str] = []

        async def fake_create(**kwargs):
            sys_m = kwargs["messages"][0]["content"]
            if kwargs["max_tokens"] == 1:
                warm_prompts.append(sys_m)
                return _make_stream("", prompt_tokens=3300, cached_tokens=0, out_tokens=1, reasoning_tokens=1)
            return _make_stream('{"ok": true}', prompt_tokens=4500, cached_tokens=3072, out_tokens=100, reasoning_tokens=80)

        client._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
        rs, rb = _build_review_systems("zh")
        rs += "\n\nRespond with only a JSON object that matches this JSON schema:\n" + json.dumps(
            _ReviewOut.model_json_schema(), separators=(",", ":")
        )
        rb += "\n\nRespond with only a JSON object that matches this JSON schema:\n" + json.dumps(
            _BatchReviewOut.model_json_schema(), separators=(",", ":")
        )
        await client._complete_with_retries("batch review body", rb, stage="evaluation")
        await client._complete_with_retries("single review body", rs, stage="evaluation")
        # Both are T3072 in cascade mode, yet MUST trigger separate init warmups!
        assert len(warm_prompts) == 2
        assert warm_prompts[0] != warm_prompts[1]
        assert len(client.used_prompt_hashes) == 2
        await client.close()

    asyncio.run(_run())


def test_main_does_not_silently_fallback_to_deepseek_api_key(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(yb, "_load_yiciyuan_dotenv", lambda: None)
    monkeypatch.delenv("YICIYUAN_API_KEY", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-other-provider-secret")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)

    async def _forbid_network(*args, **kwargs):
        raise AssertionError("execute() must NEVER be called when YICIYUAN_API_KEY is missing!")

    monkeypatch.setattr(yb, "execute", _forbid_network)
    sample = tmp_path / "p1.md"
    sample.write_text("# Sample Paper\n\nBody content for testing.\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="YICIYUAN_API_KEY"):
        yb.main([str(sample), "--out", str(tmp_path / "out")])


def test_offline_check_scans_real_windows_without_network(tmp_path, capsys):
    sample = tmp_path / "paper1.md"
    sample.write_text("# Test Paper\n\n" + ("Method details and experimental findings. " * 200), encoding="utf-8")
    yb.main([str(sample), "--out", str(tmp_path / "out"), "--check"])
    err_out = capsys.readouterr().err
    assert "[check] tokenizer=exact_v41" in err_out or "[check] tokenizer=zero_dep_est" in err_out
    assert "[check-corpus] runnable=1" in err_out
    assert "zero_warm=" in err_out


def test_bundled_v41_tokenizer_loads_and_renders_cleanly():
    assert yb._BUNDLED_V41_TOKENIZER.is_file()
    tok = yb.LocalV41Tokenizer(yb._BUNDLED_V41_TOKENIZER)
    assert tok.available
    msgs = [
        {"role": "system", "content": "You are helpful.\n中文规则测试"},
        {"role": "user", "content": "Paper text paragraph one.\nParagraph two."},
    ]
    ids_high = tok.encode_ids(msgs, effort="high")
    ids_low = tok.encode_ids(msgs, effort="low")
    ids_none = tok.encode_ids(msgs, effort=None)
    assert len(ids_high) == len(ids_low) > len(ids_none)
    offs = tok.text_offsets("Paper text paragraph one.")
    assert len(offs) >= 4 and offs[0] == 0
    tok.close()


def test_yiciyuan_adaptive_gate_429_pause_and_stream_truncated_classification():
    import httpx
    import openai

    req = httpx.Request("POST", "https://yiciyuan.one/v1/chat/completions")
    trunc = openai.APIError(
        "Upstream response stream ended before completion",
        request=req,
        body={"code": "upstream_stream_truncated", "message": "Upstream response stream ended"},
    )
    assert yb._classify_yiciyuan_exception(trunc, openai, httpx) == ("stream_truncated", True, True)

    async def _run():
        now_t = 100.0
        gate = yb.YiciyuanAdaptiveGate(
            start_limit=20,
            min_limit=2,
            max_limit=100,
            clock=lambda: now_t,
            rng=random.Random(7),
        )
        await gate.record_error(now_t - 32.0, "429", hard=True)
        # Immediate multiplicative decrease + short jittered dispatch pause (4..8s) + ~35s growth hold
        assert gate.limit == 12
        assert 104.0 <= gate._paused_until <= 108.0
        assert gate._hold_growth_until >= 128.0

        # During the ~35s hold window, healthy completions do NOT prematurely bump limit (prevents thrashing)
        now_t = 122.0
        gate.in_flight = gate.limit
        for _ in range(6):
            await gate.record_ok(now_t - 4.0, 3.5)
        assert gate.limit == 12

        # Once hold window expires and latency stays green, limit smoothly climbs back up
        now_t = 160.0
        for _ in range(6):
            await gate.record_ok(now_t - 4.0, 3.5)
        assert gate.limit > 12

    import random

    asyncio.run(_run())


def test_yiciyuan_adaptive_gate_multi_student_decentralized_convergence():
    """Simulate K=1, K=5, K=10 uncoordinated students sharing a 105-slot gateway wall,
    plus dynamic student departure, verifying fair 1/K convergence and solo re-expansion.
    """
    import random

    async def _simulate(k_clients: int, *, ceiling: int = 180, steps: int = 160, drop_after: int | None = None):
        clock_t = [0.0]
        gates = [
            yb.YiciyuanAdaptiveGate(
                start_limit=6,
                min_limit=2,
                max_limit=170,
                clock=lambda: clock_t[0],
                rng=random.Random(100 + i),
            )
            for i in range(k_clients)
        ]
        active = [True] * k_clients
        total_ok = 0
        total_429 = 0

        sim_rng = random.Random(2026)
        for step in range(steps):
            clock_t[0] += 6.0  # 6s virtual time step (~16 min simulated run)
            if drop_after is not None and step == drop_after:
                for i in range(1, k_clients):
                    active[i] = False

            live_idxs = [i for i in range(k_clients) if active[i]]
            total_demand = sum(gates[i].limit for i in live_idxs)
            # Gateway latency model: flat 3.5s under 80% load, climbing near ceiling, 429 above ceiling
            util = total_demand / ceiling
            for i in live_idxs:
                g = gates[i]
                if clock_t[0] < g._paused_until:
                    continue
                g.in_flight = g.limit
                if total_demand > ceiling:
                    # Realistic proportional overflow: heavier clients see proportionally more 429s
                    overflow_prob = min(1.0, (total_demand - ceiling) / ceiling * (g.limit / max(1, total_demand / len(live_idxs))))
                    if sim_rng.random() < overflow_prob or util > 1.15:
                        await g.record_error(clock_t[0] - 32.0, "429", hard=True)
                        total_429 += 1
                    else:
                        await g.record_ok(clock_t[0] - 20.0, 18.0)
                        total_ok += 1
                else:
                    ttfe = 3.5 if util < 0.80 else 3.5 + (util - 0.80) * 65.0
                    await g.record_ok(clock_t[0] - 4.0, ttfe)
                    total_ok += 1
                g.in_flight = 0
        return [g.limit for g in gates], total_ok, total_429

    # 1) Lone student: climbs smoothly all the way to max_limit=170 with zero 429s!
    lims_1, ok_1, err_1 = asyncio.run(_simulate(1, steps=180))
    assert lims_1[0] == 170 and err_1 == 0 and ok_1 > 100

    # 2) 5 uncoordinated students: aggregate stays safely near/under 180 ceiling, fair share each
    lims_5, ok_5, err_5 = asyncio.run(_simulate(5, steps=180))
    assert 100 <= sum(lims_5) <= 195
    assert min(lims_5) >= 12 and max(lims_5) / min(lims_5) <= 3.0
    assert err_5 / max(1, ok_5 + err_5) < 0.08

    # 3) 10 uncoordinated students: gentle start (60 < 180), fair share each, low 429 rate
    lims_10, ok_10, err_10 = asyncio.run(_simulate(10, steps=180))
    assert 100 <= sum(lims_10) <= 195
    assert min(lims_10) >= 6
    assert err_10 / max(1, ok_10 + err_10) < 0.12

    # 4) Dynamic leave: 5 students run together, then 4 finish at step 60 -> lone survivor re-expands >= 140!
    lims_dyn, _, _ = asyncio.run(_simulate(5, steps=260, drop_after=60))
    assert lims_dyn[0] >= 140


def test_dotenv_loads_only_yiciyuan_vars(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("YICIYUAN_API_KEY", raising=False)
    monkeypatch.delenv("YICIYUAN_MODEL", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    (tmp_path / ".env").write_text(
        "# comment\n"
        "YICIYUAN_API_KEY=from-dotenv-key\n"
        "export YICIYUAN_MODEL=deepseek-v4.1-flash\n"
        "DEEPSEEK_API_KEY=must-be-ignored\n",
        encoding="utf-8",
    )
    yb._load_yiciyuan_dotenv()
    assert yb.os.environ.get("YICIYUAN_API_KEY") == "from-dotenv-key"
    assert yb.os.environ.get("YICIYUAN_MODEL") == "deepseek-v4.1-flash"
    assert yb.os.environ.get("DEEPSEEK_API_KEY") is None


def test_warmup_strategy_preserves_unmodified_system_prompt():
    async def _run():
        gate = AdaptiveConcurrencyGate(start_limit=2, min_limit=1, max_limit=2)
        tel = yb.BaseCostTelemetry(yb.Pricing())
        client = yb.YiciyuanBaseClient(
            model=yb.DEFAULT_MODEL,
            base_url=yb.DEFAULT_URL,
            api_key="dummy",
            gate=gate,
            telemetry=tel,
            cost_telemetry=tel,
            reasoning_effort="high",
            strategy="warmup",
            warmup_delay_s=0.0,
            tokenizer=None,
        )
        seen_sys: list[str] = []

        async def fake_create(**kwargs):
            seen_sys.append(kwargs["messages"][0]["content"])
            if kwargs["max_tokens"] == 1:
                return _make_stream("", prompt_tokens=3200, cached_tokens=0, out_tokens=1, reasoning_tokens=1)
            return _make_stream('{"ok": true}', prompt_tokens=5500, cached_tokens=3072, out_tokens=200, reasoning_tokens=150)

        client._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
        orig_sys = _build_doc_system(ask_published=False, ask_domain=True, language="zh")
        orig_sys += "\n\nRespond with only a JSON object that matches this JSON schema:\n" + json.dumps(
            _ReadOut.model_json_schema(), separators=(",", ":")
        )
        text, _, err = await client._complete_with_retries("paper content " * 900, orig_sys, stage="formation")
        assert err is None and text == '{"ok": true}'
        assert len(seen_sys) == 2  # 1 per-window warmup + 1 formal
        assert all(s == orig_sys for s in seen_sys)  # ZERO prompt modification!
        await client.close()

    asyncio.run(_run())


def test_sse_gateway_concurrency_limit_classified_as_hard_429():
    import httpx
    import openai

    req = httpx.Request("POST", "https://yiciyuan.one/v1/chat/completions")
    exc = openai.APIError(
        "Concurrency limit exceeded for account, please retry later",
        request=req,
        body={"code": "gateway_concurrency_limit", "message": "Concurrency limit exceeded"},
    )
    kind, retryable, hard = yb._classify_yiciyuan_exception(exc, openai, httpx)
    assert (kind, retryable, hard) == ("429", True, True)

    other = openai.APIError("transient internal stream glitch", request=req, body={"code": "internal"})
    assert yb._classify_yiciyuan_exception(other, openai, httpx) == ("stream_api_err", True, False)


def test_ttfb_measures_first_reasoning_token_not_post_thinking_content():
    async def _run():
        gate = AdaptiveConcurrencyGate(start_limit=4, min_limit=1, max_limit=4)
        tel = yb.BaseCostTelemetry(yb.Pricing())
        client = yb.YiciyuanBaseClient(
            model=yb.DEFAULT_MODEL,
            base_url=yb.DEFAULT_URL,
            api_key="dummy",
            gate=gate,
            telemetry=tel,
            cost_telemetry=tel,
            reasoning_effort="high",
            strategy="static",
            warmup_delay_s=0.0,
            tokenizer=None,
        )

        class _DelayedContentStream:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            def __aiter__(self):
                self._step = 0
                return self

            async def __anext__(self):
                self._step += 1
                if self._step == 1:
                    return SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                delta=SimpleNamespace(content=None, reasoning_content="thinking..."),
                                finish_reason=None,
                            )
                        ],
                        usage=None,
                    )
                if self._step == 2:
                    await asyncio.sleep(0.12)
                    return SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                delta=SimpleNamespace(content='{"ok": true}', reasoning_content=None),
                                finish_reason="stop",
                            )
                        ],
                        usage=None,
                    )
                if self._step == 3:
                    return SimpleNamespace(
                        choices=[],
                        usage=SimpleNamespace(
                            prompt_tokens=8000,
                            completion_tokens=400,
                            prompt_tokens_details=SimpleNamespace(cached_tokens=5120),
                            completion_tokens_details=SimpleNamespace(reasoning_tokens=300),
                        ),
                    )
                raise StopAsyncIteration

        async def fake_create(**kwargs):
            if kwargs["max_tokens"] == 1:
                return _make_stream("", prompt_tokens=5393, cached_tokens=5120, out_tokens=1, reasoning_tokens=1)
            return _DelayedContentStream()

        client._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
        doc_sys = _build_doc_system(ask_published=True, ask_domain=True, language="zh")
        doc_sys += "\n\nRespond with only a JSON object that matches this JSON schema:\n" + json.dumps(
            _ReadOut.model_json_schema(), separators=(",", ":")
        )
        text, _, err = await client._complete_with_retries("paper body " * 200, doc_sys, stage="formation")
        assert err is None and text == '{"ok": true}'
        assert len(tel.ttfbs) == 1
        # First reasoning token arrived immediately (< 0.06s), long before the 0.12s delayed content chunk
        assert tel.ttfbs[0] < 0.08
        await client.close()

    asyncio.run(_run())


def _valid_readout_json(quote: str, span_idx: int = 0) -> str:
    return json.dumps(
        {
            "domain": "systems",
            "published": "",
            "lessons": [
                {
                    "title": f"窗口{span_idx}经验规则",
                    "task": "系统性能优化",
                    "text": f"在窗口{span_idx}对应的场景下应先核查关键约束再调整参数配置。",
                    "analysis": "提前核查约束可避免盲目调参带来的额外开销与失败。",
                    "decision_guide": "若满足约束则直接启用配置，否则保持默认设置。",
                    "when": "执行系统批量调优前",
                    "conditions": [
                        {"kind": "task", "statement": "存在可复现的验证基线", "essential": True, "excludes": False}
                    ],
                    "scope": "合成测试论文对照实验",
                    "evidence_spans": [[span_idx, span_idx]],
                    "quote": quote,
                    "types": ["success"],
                    "granularity": "task",
                }
            ],
            "procedures": [],
        },
        ensure_ascii=False,
    )


def test_p0_1_partial_window_failure_persists_completed_windows_and_resumes_only_missing(tmp_path):
    """P0-1: A 6-window paper where window 0 succeeds and window 1 fails must NOT be written
    into papers_done.jsonl; resuming must execute ONLY the 5 missing windows (never re-calling w0)
    and produce 1 complete record with errors=[].
    """
    from agentexp.bulk import BulkConfig, discover_bulk_inputs, run_bulk_read

    paper = tmp_path / "long_paper.md"
    # Build 6 distinct sections long enough to split into 6 windows under window_chars=800
    sections = []
    quotes = []
    for i in range(6):
        q = f"unique empirical anchor sentence number {i} proves mechanism {i} works"
        quotes.append(q)
        sections.append(f"## Section {i}\n\n" + (f"{q}. " * 14))
    paper.write_text("# Six Window Paper\n\n" + "\n\n".join(sections) + "\n", encoding="utf-8")
    out_dir = tmp_path / "out"
    items = discover_bulk_inputs(paper)

    # First run: window 0 succeeds, window 1 triggers channel abort!
    class _Run1FakeLLM:
        name = "fake:v41"
        _api_key_secret = ""

        def __init__(self) -> None:
            self.calls: list[str] = []
            self.abort_reason: str | None = None

        async def complete_json(self, prompt, schema, *, system, stage, json_retries=1):
            self.calls.append(prompt)
            m = re.search(r"passages (\d+)", prompt, re.I) or re.search(r"\[(\d+)\]", prompt)
            idx = int(m.group(1)) if m else 0
            if len(self.calls) == 1:
                # Extract exact passage number & quote from prompt
                pm = re.search(r"\[(\d+)\]\s*(.+)", prompt)
                pno = int(pm.group(1)) if pm else 0
                q = quotes[0] if quotes[0] in prompt else (pm.group(2).strip()[:40] if pm else "anchor")
                parsed = _ReadOut.model_validate(json.loads(_valid_readout_json(q, pno)))
                return parsed, yb.Cost(llm_calls=1, input_tokens=5000, cached_input_tokens=3072, output_tokens=500), None
            # Window 1 trips channel guard!
            self.abort_reason = "system_dropped simulated on window 1"
            return None, yb.Cost(llm_calls=1, input_tokens=300), f"channel_aborted: {self.abort_reason}"

        async def close(self):
            pass

    cfg = BulkConfig(
        start_concurrency=1,
        min_concurrency=1,
        max_concurrency=1,
        review=False,
        window_chars=800,
        max_windows=20,
        language="zh",
    )
    fake1 = _Run1FakeLLM()
    res1 = asyncio.run(run_bulk_read(items, out_dir, config=cfg, llm_client=fake1, on_progress=lambda _: None))
    assert res1["outcomes"]["aborted"] is True
    assert res1["outcomes"]["papers_done"] == 0
    assert res1["outcomes"]["papers_partial"] == 1
    assert (out_dir / "papers_done.jsonl").read_text(encoding="utf-8").strip() == ""
    win_rows = [json.loads(l) for l in (out_dir / "windows_done.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(win_rows) == 1 and win_rows[0]["win_idx"] == 0

    # Second run (channel recovered): MUST reuse window 0 and execute ONLY the remaining windows!
    class _Run2FakeLLM:
        name = "fake:v41"
        _api_key_secret = ""
        abort_reason = None

        def __init__(self) -> None:
            self.calls: list[str] = []

        async def complete_json(self, prompt, schema, *, system, stage, json_retries=1):
            self.calls.append(prompt)
            pm = re.search(r"\[(\d+)\]\s*([^\n]+)", prompt)
            pno = int(pm.group(1)) if pm else 0
            # Pick a quote actually inside passage [pno]
            snippet = pm.group(2).strip()[:50] if pm else "anchor"
            parsed = _ReadOut.model_validate(json.loads(_valid_readout_json(snippet, pno)))
            return parsed, yb.Cost(llm_calls=1, input_tokens=5000, cached_input_tokens=3072, output_tokens=500), None

        async def close(self):
            pass

    fake2 = _Run2FakeLLM()
    res2 = asyncio.run(run_bulk_read(items, out_dir, config=cfg, llm_client=fake2, on_progress=lambda _: None))
    assert res2["outcomes"]["aborted"] is False
    assert res2["outcomes"]["papers_done"] == 1
    assert res2["outcomes"]["papers_partial"] == 0
    # Total windows of this paper minus the 1 already saved window!
    total_wins = len(
        [l for l in (out_dir / "windows_done.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    )
    assert total_wins >= 4
    assert len(fake2.calls) == total_wins - 1  # window 0 was NEVER re-called!
    done_rows = [json.loads(l) for l in (out_dir / "papers_done.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(done_rows) == 1
    assert done_rows[0]["errors"] == []

    # Legacy compatibility check: an old-version partial row already in papers_done.jsonl
    # with non-empty `errors` is preserved (not deleted/rewritten) and counted in legacy_partial_in_done.
    legacy_dir = tmp_path / "legacy_out"
    legacy_dir.mkdir()
    (legacy_dir / "papers_done.jsonl").write_text(
        json.dumps({"source": items[0].source_key, "errors": ["win 1: old partial error"], "units_formed": 1}) + "\n",
        encoding="utf-8",
    )
    fake3 = _Run2FakeLLM()
    res3 = asyncio.run(run_bulk_read(items, legacy_dir, config=cfg, llm_client=fake3, on_progress=lambda _: None))
    assert res3["outcomes"]["legacy_partial_in_done"] == 1
    assert res3["config"]["papers_skipped"] == 1
    assert len(fake3.calls) == 0  # preserved without deleting or re-running legacy record


def test_p0_2_upstream_401_echoed_secret_redacted_everywhere(monkeypatch, tmp_path, capsys):
    """P0-2: Upstream 401 echoing API key during warmup, extraction, and review must NEVER leak
    the key into stdout, stderr, failures.jsonl, summary.json, or cost reports.
    """
    import httpx
    import openai

    # Construct a realistic-looking sk-... token at runtime without committing a literal secret pattern
    fake_key = "sk-" + "FAKELEAKTEST" + "999888777666"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(yb, "_load_yiciyuan_dotenv", lambda: None)
    monkeypatch.setenv("YICIYUAN_API_KEY", fake_key)

    papers_dir = tmp_path / "papers"
    papers_dir.mkdir()
    # Paper 0: long enough to trigger cascade_warmup + formal extraction; BOTH return HTTP 401 echoing fake_key
    (papers_dir / "01_ext_fail.md").write_text(
        "# Ext Auth Fail\n\n" + ("Empirical observation details for warmup failure path. " * 220),
        encoding="utf-8",
    )
    # Paper 1: extraction succeeds so real review stage runs and hits HTTP 401 echoing fake_key
    (papers_dir / "02_rev_fail.md").write_text(
        "# Rev Auth Fail\n\n" + ("Review anchor evidence sentence holds steadily. " * 25),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"

    req = httpx.Request("POST", "https://yiciyuan.one/v1/chat/completions")
    resp_401 = httpx.Response(
        401,
        request=req,
        headers={"x-request-id": "req-auth-401-test"},
        text=f"Invalid API key provided: Bearer {fake_key}",
    )

    orig_init = yb.YiciyuanBaseClient.__init__

    def _patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._max_retries = 0
        self._warmup_delay_s = 0.0

        async def auth_fail_create(**ckwargs):
            user_txt = ckwargs["messages"][1]["content"]
            # Allow paper 1 extraction to succeed so the real review pipeline executes and hits 401!
            if "Review anchor evidence sentence holds steadily." in user_txt and ckwargs.get("max_tokens") != 1:
                if "lessons" in ckwargs["messages"][0]["content"] and "evidential_support" not in ckwargs["messages"][0]["content"]:
                    pm = re.search(r"\[(\d+)\]\s*[^\n]*Review anchor evidence", user_txt)
                    span_idx = int(pm.group(1)) if pm else 0
                    body = _valid_readout_json("Review anchor evidence sentence holds steadily.", span_idx)
                    return _make_stream(body, prompt_tokens=4500, cached_tokens=3072, out_tokens=1200, reasoning_tokens=800)
            raise openai.AuthenticationError(
                f"Incorrect API key provided: {fake_key} (Bearer {fake_key})",
                response=resp_401,
                body={"error": {"message": f"Invalid key {fake_key}"}},
            )

        self._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=auth_fail_create)))

    monkeypatch.setattr(yb.YiciyuanBaseClient, "__init__", _patched_init)

    # Full CLI run exercises warmup 401, formal extraction 401, AND review 401 end-to-end!
    yb.main([
        str(papers_dir), "--out", str(out_dir),
        "--start-concurrency", "1", "--min-concurrency", "1", "--max-concurrency", "1",
    ])

    captured = capsys.readouterr()
    assert fake_key not in captured.out
    assert fake_key not in captured.err
    assert "http_401" in captured.err and "req-auth-401-test" in captured.err
    checked_files = [p.name for p in out_dir.rglob("*") if p.is_file()]
    assert "failures.jsonl" in checked_files
    assert "summary.json" in checked_files
    assert "cost-runs.jsonl" in checked_files
    assert "cost-events.jsonl" in checked_files
    rep_files = sorted(out_dir.glob("cost-report-*.json"))
    assert rep_files
    rep_data = json.loads(rep_files[-1].read_text(encoding="utf-8"))
    assert rep_data["stages"]["cascade_warmup"]["failed_calls"] >= 1
    assert rep_data["stages"]["formation"]["failed_calls"] >= 1
    assert rep_data["stages"]["evaluation"]["failed_calls"] >= 1
    for fpath in out_dir.rglob("*"):
        if fpath.is_file():
            content = fpath.read_text(encoding="utf-8", errors="replace")
            assert fake_key not in content, f"Secret leaked into {fpath}!"


def test_p1_1_channel_abort_stops_queue_and_exits_nonzero(monkeypatch, tmp_path):
    """P1-1: Across 9 papers, if formal call #1 triggers channel guard abort, remaining 8 papers
    must be counted as `papers_not_started` (NOT `papers_failed`), and `main()` exits non-zero (2).
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(yb, "_load_yiciyuan_dotenv", lambda: None)
    monkeypatch.setenv("YICIYUAN_API_KEY", "sk-test-channel-abort-12345678")

    papers_dir = tmp_path / "papers"
    papers_dir.mkdir()
    for i in range(9):
        (papers_dir / f"paper_{i}.md").write_text(
            f"# Paper {i}\n\n" + (f"Experiment finding {i} details. " * 60), encoding="utf-8"
        )
    out_dir = tmp_path / "out"

    dispatched = {"formal": 0}
    orig_init = yb.YiciyuanBaseClient.__init__

    def _patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)

        async def broken_create(**ckwargs):
            if ckwargs.get("max_tokens") == 1:
                return _make_stream("", prompt_tokens=3072, cached_tokens=0, out_tokens=1, reasoning_tokens=1)
            dispatched["formal"] += 1
            # Return tiny prompt_tokens << expected full y_tokens -> triggers strict system_dropped abort!
            return _make_stream('{"lessons":[]}', prompt_tokens=400, cached_tokens=0, out_tokens=30, reasoning_tokens=10)

        self._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=broken_create)))

    monkeypatch.setattr(yb.YiciyuanBaseClient, "__init__", _patched_init)
    with pytest.raises(SystemExit) as excinfo:
        yb.main([
            str(papers_dir),
            "--out",
            str(out_dir),
            "--start-concurrency",
            "1",
            "--min-concurrency",
            "1",
            "--max-concurrency",
            "1",
            "--no-review",
        ])
    assert excinfo.value.code == 2
    assert dispatched["formal"] == 1
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["outcomes"]["aborted"] is True
    assert summary["outcomes"]["abort_reason"]
    assert summary["outcomes"]["papers_failed"] == 1
    assert summary["outcomes"]["papers_not_started"] == 8


def test_p1_2_crash_safe_cost_events_preserve_killed_run_and_dedupe_empty_resume(monkeypatch, tmp_path):
    """P1-2: Simulate hard crash after paper 1 finishes (before cost-runs.jsonl is written),
    then resume paper 2 and run an empty 3rd resume. Cumulative cost must equal BOTH papers
    and empty resume must add $0.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(yb, "_load_yiciyuan_dotenv", lambda: None)
    monkeypatch.setenv("YICIYUAN_API_KEY", "sk-test-crash-cost-12345678")

    papers_dir = tmp_path / "papers"
    papers_dir.mkdir()
    for i in range(2):
        (papers_dir / f"p{i}.md").write_text(
            f"# Paper {i}\n\n" + (f"Anchor fact {i} holds consistently. " * 20), encoding="utf-8"
        )
    out_dir = tmp_path / "out"

    # Run 1: extract only paper 0 (via --limit 1), then delete cost-runs.jsonl & cost-report-*.json
    # to simulate an abrupt SIGKILL right after paper 0 & cost-events.jsonl flushed!
    orig_init = yb.YiciyuanBaseClient.__init__

    def _patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)

        async def ok_create(**ckwargs):
            if ckwargs.get("max_tokens") == 1:
                return _make_stream("", prompt_tokens=3072, cached_tokens=0, out_tokens=1, reasoning_tokens=1)
            prompt_txt = ckwargs["messages"][1]["content"]
            m = re.search(r"Anchor fact (\d+) holds consistently\.", prompt_txt)
            idx = int(m.group(1)) if m else 0
            pm = re.search(r"\[(\d+)\]\s*[^\n]*Anchor fact", prompt_txt)
            span_idx = int(pm.group(1)) if pm else 0
            body = _valid_readout_json(f"Anchor fact {idx} holds consistently.", span_idx)
            return _make_stream(body, prompt_tokens=4500, cached_tokens=3072, out_tokens=2000, reasoning_tokens=1500)

        self._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=ok_create)))

    monkeypatch.setattr(yb.YiciyuanBaseClient, "__init__", _patched_init)
    yb.main([
        str(papers_dir), "--out", str(out_dir), "--limit", "1",
        "--start-concurrency", "1", "--min-concurrency", "1", "--max-concurrency", "1", "--no-review",
    ])
    sum1 = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert sum1["outcomes"]["papers_done"] == 1
    assert sum1["outcomes"]["units_formed"] == 1
    # Simulate abrupt SIGKILL after paper 0 checkpointed: cost-runs.jsonl never got written!
    (out_dir / "cost-runs.jsonl").unlink()
    for rp in out_dir.glob("cost-report-*.json"):
        rp.unlink()

    # Run 2: resume on all 2 papers -> processes ONLY paper 1, yet cumulative MUST include paper 0!
    yb.main([
        str(papers_dir), "--out", str(out_dir),
        "--start-concurrency", "1", "--min-concurrency", "1", "--max-concurrency", "1", "--no-review",
    ])
    sum2 = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert sum2["config"]["papers_skipped"] == 1
    assert sum2["outcomes"]["papers_done"] == 1
    reports_2 = sorted(out_dir.glob("cost-report-*.json"))
    rep2 = json.loads(reports_2[-1].read_text(encoding="utf-8"))
    single_paper_usd = rep2["total_est_usd"]
    assert single_paper_usd > 0
    assert rep2["cumulative"]["total_est_usd"] == pytest.approx(single_paper_usd * 2.0, rel=1e-4)
    assert rep2["cumulative"]["units_formed"] == 2

    # Run 3: empty resume -> must add $0 and NOT double-count!
    yb.main([
        str(papers_dir), "--out", str(out_dir),
        "--start-concurrency", "1", "--min-concurrency", "1", "--max-concurrency", "1", "--no-review",
    ])
    sum3 = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert sum3["config"]["papers_skipped"] == 2
    assert sum3["outcomes"]["papers_done"] == 0
    reports_3 = sorted(out_dir.glob("cost-report-*.json"))
    rep3 = json.loads(reports_3[-1].read_text(encoding="utf-8"))
    assert rep3["total_est_usd"] == 0.0
    assert rep3["cumulative"]["total_est_usd"] == pytest.approx(single_paper_usd * 2.0, rel=1e-4)


def test_p1_3_offline_check_enforces_max_windows_and_fails_on_unrunnable(tmp_path, capsys):
    """P1-3: --check must match prepare_paper window limits (20 ok, 21 over_limit, empty read_err)
    and return non-zero exit code whenever zero runnable papers exist.
    """
    from agentexp.formation.document import DocumentFormer
    from agentexp.io.documents import read_file, to_trajectory
    from agentexp.llm.base import ScriptedLLM

    def _make_n_window_doc(path: Path, n_sections: int, window_chars: int = 800) -> int:
        # Each ~850-char section becomes exactly 1 window under window_chars=800
        body = "# Boundary Doc\n\n" + "\n\n".join(
            f"## Section {i}\n\n" + (f"Detailed empirical result {i:02d} in benchmark run. " * 20)
            for i in range(n_sections)
        )
        path.write_text(body, encoding="utf-8")
        doc = read_file(path)
        traj = to_trajectory(doc, strip_boilerplate=True)
        return len(DocumentFormer(ScriptedLLM([]), window_chars=window_chars).windows(traj))

    batch_dir = tmp_path / "batch"
    batch_dir.mkdir()
    empty_file = batch_dir / "01_empty.md"
    empty_file.write_text("   \n", encoding="utf-8")

    # Build exact 20-window and 21-window docs (default max_windows=20)
    doc_20 = batch_dir / "02_win20.md"
    w20 = _make_n_window_doc(doc_20, 20, window_chars=800)
    assert w20 == 20
    doc_21 = batch_dir / "03_win21.md"
    w21 = _make_n_window_doc(doc_21, 21, window_chars=800)
    assert w21 == 21

    # 1) Empty file -> read_err=1, runnable=0 -> non-zero SystemExit
    with pytest.raises(SystemExit):
        yb.main([str(empty_file), "--out", str(tmp_path / "out_empty"), "--window-chars", "800", "--check"])
    assert "runnable=0" in capsys.readouterr().err

    # 2) 21-window file under default --max-windows 20 -> over_limit=1, runnable=0 -> non-zero SystemExit
    with pytest.raises(SystemExit):
        yb.main([str(doc_21), "--out", str(tmp_path / "out_21"), "--window-chars", "800", "--check"])
    err_over = capsys.readouterr().err
    assert "[check-over-limit]" in err_over and "over_limit=1" in err_over and "runnable=0" in err_over

    # 3) 20-window file under default --max-windows 20 -> runnable=1 -> exit 0
    yb.main([str(doc_20), "--out", str(tmp_path / "out_20"), "--window-chars", "800", "--check"])
    err_ok = capsys.readouterr().err
    assert "runnable=1, over_limit=0 (max_windows=20), read_err=0" in err_ok

    # 4) Mixed directory (empty + 20-win + 21-win) -> runnable=1, over_limit=1, read_err=1 -> exit 0
    yb.main([str(batch_dir), "--out", str(tmp_path / "out_mix"), "--window-chars", "800", "--check"])
    err_mix = capsys.readouterr().err
    assert "runnable=1, over_limit=1 (max_windows=20), read_err=1" in err_mix


def test_cli_help_matches_actual_defaults(capsys):
    with pytest.raises(SystemExit) as excinfo:
        yb.parse_args(["--help"])
    assert excinfo.value.code == 0
    help_txt = capsys.readouterr().out
    assert "--strategy warmup" in help_txt or "warmup" in help_txt
    assert "static` strategy (default" not in help_txt
    assert "wait `1.5s`" not in help_txt
    assert "170" in help_txt
    assert "2.0s" in help_txt
