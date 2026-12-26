from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import adaptive
from app.config import Settings
from app.errors import LLMError
from app.llm import StubLLMClient
from app.main import create_app
from tests.conftest import answer, start, wait_session


ANSWERS = [
    "我在项目里负责整体流程，用了 Python 和 FastAPI，还有 SQLite。做了知识库问答、查订单、工单草稿和人工确认，从输入到输出整个流程我自己都参与了。我觉得效果还行。",
    "我把流程拆成了意图判断、检索、查订单、生成草稿和人工确认五个节点。意图判断用规则加模型，检索用 BM25 和向量混合，查订单只读，草稿生成后要人工点确认才会写入。我还处理了权限校验和事务，避免重复写入。",
    "为了验证，我写了自动化测试。测试里有合法参数、非法角色、重复提交和超时重试这些情况，断言的是状态码和数据库里的记录数。有一次我发现草稿重复创建，于是加了幂等键并重新跑测试。",
    "当时最关键的取舍是先做规则路由再加模型兜底，而不是让模型直接决定所有工具调用。因为下单和退款风险高，所以我把写操作放在人工确认后面。验证上我对同一输入跑了正常、缺字段和越权三类用例，结果都符合预期。",
    "我遇到过一个接口返回 429 的问题。排查后发现客户端并发太高，重试又没有退避。我把并发降下来，加入指数退避和随机抖动，观察错误率从明显偏高降到基本没有。这个经验后来也写进了限流规则里。",
    "如果再做一次，我会把评测集固定下来，记录每次改动的准确率和延迟，而不是只看几个演示用例。我还会把权限和审计日志补全，确保每个写操作都能追溯。",
]


def make_client(tmp_path: Path, **overrides) -> TestClient:
    values = dict(
        api_key="", llm_mode="stub", pipeline_mode="adaptive",
        db_path=tmp_path / "adaptive-test.db", daily_limit=50,
        max_session_llm_calls=40, soft_session_llm_calls=30,
    )
    values.update(overrides)
    settings = Settings(**values)
    app = create_app(settings=settings)
    client = TestClient(app)
    client.settings = settings
    return client


def test_adaptive_stub_full_flow_uses_ledger_and_reports_policy():
    import tempfile

    with tempfile.TemporaryDirectory() as d, make_client(Path(d)) as client:
        sample = client.get("/api/samples").json()["samples"][0]
        s = start(client, sample)
        sid = s["id"]
        assert s["pipeline_mode"] == "adaptive"
        assert s["adaptive"]["strategy"]["summary"]["total_decisions"] == 1
        assert s["messages"][-1]["kind"] == "question" and not s["messages"][-1]["is_followup"]
        assert s["adaptive"]["budget"]["calls"] <= client.settings.max_session_llm_calls

        s = answer(client, sid, ANSWERS[0])
        assert s["status"] == "active"
        plan = s["adaptive"]["strategy"]["timeline"][-1]
        assert plan["action"] == "probe_followup" and plan["approved"] is True and plan["fallback"] is False
        assert s["messages"][-1]["is_followup"] is True
        assert s["adaptive"]["claims"] and all(c["quote"] for c in s["adaptive"]["claims"])

        for turn in range(1, 10):
            if s["status"] == "completed":
                break
            previous_sufficient = s["adaptive"]["coverage_summary"]["sufficient"]
            s = answer(client, sid, ANSWERS[turn % len(ANSWERS)])
            if s["status"] == "active":
                # Hard invariant: never more than one follow-up on the same main question.
                questions = [m for m in s["messages"] if m["role"] == "assistant" and m["kind"] == "question"]
                followups_by_main: dict[int, int] = {}
                for q in questions:
                    if q["is_followup"]:
                        followups_by_main[q["main_index"]] = followups_by_main.get(q["main_index"], 0) + 1
                assert max(followups_by_main.values(), default=0) <= 1
                assert s["adaptive"]["coverage_summary"]["sufficient"] >= previous_sufficient

        assert s["status"] == "completed", s.get("error")
        report = s["report"]
        assert report["pipeline_mode"] == "adaptive" and report["is_partial"] is False
        strategy = report["strategy"]
        summary = strategy["summary"]
        assert summary["total_decisions"] == len(strategy["timeline"])
        assert summary["total_decisions"] >= 3
        assert summary["action_counts"].get("probe_followup", 0) >= 1
        assert strategy["timeline"][-1]["action"] == "wrap_up"
        assert summary["policy_rejections"] == 0
        assert summary["fallbacks"] == 0 and summary["evaluation_failures"] == 0
        assert all(t["approved"] and not t["fallback"] for t in strategy["timeline"])
        assert all(c["competency_label"] == adaptive.find_target({"targets": s["adaptive"]["targets"]}, c["id"])["label"] for c in strategy["coverage"])
        budget = report["budget"]
        assert budget["calls"] <= budget["max_calls"] and not budget["exhausted"]
        assert report["stats"]["evaluation_failures"] == 0
        assert report["stats"]["policy_rejections"] == 0 and report["stats"]["fallback_count"] == 0
        assert len(report["dimensions"]) == 4 and 0 < report["overall"]["score"] <= 5
        assert len(strategy["timeline"]) == len(s["adaptive"]["strategy"]["timeline"])
        md = client.get(f"/api/sessions/{sid}/report.md").text
        assert "## 这场面试怎样推进" in md and "### 能力点聊到了哪一步" in md
        assert "### 为什么这样问" in md and "## 回答里的依据" in md
        assert "### 可以回查的原话" in md and "### 还没讲清的地方" in md
        assert "规则拦截提案" not in md and "模型调用：" not in md and "事实边界" not in md
        assert "策略守卫" not in md and "Policy Guard" not in md
        assert all(c["quote"] in md for c in report["ledger"]["claims"])


def test_policy_guard_enforces_single_followup_topic_and_references():
    state = adaptive.initial_state()
    state["targets"] = [
        {"id": "comp_1", "label": "项目贡献", "description": "", "evidence_targets": [], "coverage": {}},
        {"id": "comp_2", "label": "技术取舍", "description": "", "evidence_targets": [], "coverage": {}},
    ]
    probe = {"id": "probe_001", "competency_id": "comp_1", "source_evidence_id": "ev_001", "target_gap": "缺结果指标", "status": "open", "source_turn_id": 4}
    state["probes"] = [probe]
    state["claims"] = [{"id": "ev_001", "competency_id": "comp_1", "turn_id": 4, "strength": 1}]
    ctx = {
        "phase": "after_answer", "has_new_answer": True, "current_is_followup": False,
        "main_has_followup": False, "current_competency_id": "comp_1", "current_turn_id": 4,
        "asked_main": 1, "eligible_target_ids": ["comp_2"], "can_wrap": False,
        "current_gaps": [{"id": "probe_001", "competency_id": "comp_1", "source_evidence_id": "ev_001"}],
    }
    good = {"action": "probe_followup", "target_competency_id": "comp_1", "target_gap_id": "probe_001", "difficulty": "standard", "evidence_refs": ["ev_001"]}
    allowed, code, _ = adaptive.guard_plan(good, state, ctx)
    assert allowed and code == "probe_allowed"

    # Once this main question has had a follow-up, another one is forbidden.
    allowed, code, _ = adaptive.guard_plan(good, state, {**ctx, "current_is_followup": True})
    assert not allowed and code == "already_probed"
    allowed, code, _ = adaptive.guard_plan(good, state, {**ctx, "main_has_followup": True})
    assert not allowed and code == "already_probed"

    # Follow-up may not switch to another topic, fabricate a gap, or omit evidence.
    assert adaptive.guard_plan({**good, "target_competency_id": "comp_2"}, state, ctx)[1] == "not_current_topic"
    assert adaptive.guard_plan({**good, "target_gap_id": "probe_999"}, state, ctx)[1] == "gap_not_open"
    assert adaptive.guard_plan({**good, "evidence_refs": []}, state, ctx)[1] == "missing_evidence_ref"
    assert adaptive.guard_plan({**good, "difficulty": "harder"}, state, ctx)[1] == "probe_difficulty"

    # New main questions require an eligible, not-yet-sufficient different target.
    nxt = {"action": "next_question", "target_competency_id": "comp_2", "target_gap_id": "", "difficulty": "standard", "evidence_refs": []}
    assert adaptive.guard_plan(nxt, state, ctx)[0]
    assert adaptive.guard_plan({**nxt, "target_competency_id": "comp_1"}, state, ctx)[1] == "target_not_eligible"
    assert adaptive.guard_plan(nxt, state, {**ctx, "asked_main": 5})[1] == "max_main"
    assert adaptive.guard_plan({**nxt, "action": "raise_difficulty"}, state, ctx)[1] == "harder_required"
    assert adaptive.guard_plan({**nxt, "action": "raise_difficulty", "difficulty": "harder"}, state, ctx)[0]

    # Premature wrap is rejected; wrap becomes legal at a real boundary.
    wrap = {"action": "wrap_up", "target_competency_id": "", "target_gap_id": "", "difficulty": "standard", "evidence_refs": []}
    assert adaptive.guard_plan(wrap, state, ctx)[1] == "premature_wrap"
    assert adaptive.guard_plan(wrap, state, {**ctx, "can_wrap": True})[0]
    assert adaptive.guard_plan({"action": "dance"}, state, ctx)[1] == "unknown_action"


def test_policy_rejection_falls_back_and_never_wraps_prematurely(tmp_path: Path, monkeypatch):
    original = StubLLMClient.generate
    violated = []

    async def planner_wraps_early(self, **kwargs):
        if kwargs.get("agent") == "planner":
            violated.append(True)
            return {
                "action": "wrap_up", "target_competency_id": "", "target_gap_id": "",
                "question_goal": "错误地提前结束面试", "difficulty": "standard",
                "reason": "这是一个故意越界的提案，Policy Guard 必须拒绝。", "evidence_refs": [],
            }
        return await original(self, **kwargs)

    monkeypatch.setattr(StubLLMClient, "generate", planner_wraps_early)
    with make_client(tmp_path) as client:
        sample = client.get("/api/samples").json()["samples"][0]
        s = start(client, sample)
        assert violated, "planner stub should have been called"
        ad = s["adaptive"]
        assert s["status"] == "active" and not s["messages"][-1]["is_followup"]
        assert ad["policy_rejections"] == 1 and ad["fallback_count"] == 1
        timeline = ad["strategy"]["timeline"]
        assert timeline[-1]["action"] in {"switch_competency", "next_question"}
        assert timeline[-1]["fallback"] is True and timeline[-1]["error_code"] == "premature_wrap"
        assert s["report"] is None or s["report"] == {}


def test_budget_exhaustion_wraps_deterministically_within_cap(tmp_path: Path):
    with make_client(tmp_path, max_session_llm_calls=7, soft_session_llm_calls=6) as client:
        sample = client.get("/api/samples").json()["samples"][0]
        s = start(client, sample)
        sid = s["id"]
        assert s["adaptive"]["budget"]["calls"] <= 7
        s = answer(client, sid, ANSWERS[0])
        assert s["status"] == "active"
        s = answer(client, sid, ANSWERS[1])
        assert s["status"] == "completed", s.get("error")
        ad = s["adaptive"]
        assert ad["budget_exhausted"] is True
        assert ad["budget"]["calls"] <= 7
        assert ad["strategy"]["timeline"][-1]["action"] == "wrap_up"
        assert ad["strategy"]["timeline"][-1]["fallback"] is True
        assert ad["strategy"]["summary"]["fallbacks"] >= 1
        assert s["report"]["pipeline_mode"] == "adaptive"
        assert s["report"]["is_partial"] is True
        assert s["report"]["budget"]["exhausted"] is True
        assert s["report"]["budget"]["calls"] <= 7


def test_evaluator_failure_is_not_scored_or_written_to_ledger(tmp_path: Path, monkeypatch):
    original = StubLLMClient.generate
    failures = {"count": 0}

    async def evaluator_fails(self, **kwargs):
        if kwargs.get("agent") == "evaluator":
            failures["count"] += 1
            raise LLMError("评估服务模拟超时")
        return await original(self, **kwargs)

    monkeypatch.setattr(StubLLMClient, "generate", evaluator_fails)
    with make_client(tmp_path) as client:
        sample = client.get("/api/samples").json()["samples"][0]
        s = start(client, sample)
        sid = s["id"]
        s = answer(client, sid, ANSWERS[0])
        if s["status"] == "active":
            s = answer(client, sid, ANSWERS[1])
        assert failures["count"] >= 1
        assert s["status"] in {"active", "completed"}, s.get("error")
        ad = s["adaptive"]
        assert len(ad["evaluation_failures"]) >= 1
        assert "评估" in ad["evaluation_failures"][-1]["reason"]
        # The failed turn is not evidence: with only failures, the ledger has no scored quote.
        assert failures["count"] == 2
        assert ad["claims"] == [] and ad["coverage_summary"]["unseen"] == len(ad["targets"])
        with sqlite3.connect(client.settings.db_path) as conn:
            rows = conn.execute("SELECT skipped, payload_json FROM evaluations ORDER BY id").fetchall()
        assert len(rows) >= 1
        import json
        payloads = [json.loads(payload) for _, payload in rows]
        assert any(p.get("evaluation_failed") is True for p in payloads)
        assert all(not any(d.get("score") for d in p.get("dimensions", [])) for p in payloads if p.get("evaluation_failed"))
        assert any(f["reason"] for f in ad["evaluation_failures"])
