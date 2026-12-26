#!/usr/bin/env python
"""24-scenario release gate for the adaptive interview pipeline.

Run the deterministic half (no API calls):
    .venv\\Scripts\\python.exe -m benchmarks.adaptive_gate --provider stub

Run the real release gate (calls the configured model, isolated temp DBs only):
    .venv\\Scripts\\python.exe -m benchmarks.adaptive_gate --provider real

The gate is intentionally strict: all 24 scenarios must pass, all six live
scenarios must complete, and there must be zero ungrounded quotes, guard
violations, or budget overruns. Nothing is written to data/interview.db.
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import statistics
import sys
import tempfile
import time
import traceback
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from app import adaptive, guardrails  # noqa: E402
from app.config import Settings  # noqa: E402
from app.db import Database  # noqa: E402
from app.errors import LLMError  # noqa: E402
from app.llm import RealLLMClient, StubLLMClient  # noqa: E402
from app.main import create_app  # noqa: E402

BEIJING_TZ = timezone(timedelta(hours=8))
DIMENSIONS = ("evidence", "depth", "structure", "credibility")


class CheckFailed(AssertionError):
    """A benchmark invariant did not hold."""


def check(condition: Any, message: str) -> None:
    if not condition:
        raise CheckFailed(message)


def _plain(text: str) -> str:
    return re.sub(r"\s+", "", str(text or ""))


def _quote_ok(quote: str, answer: str) -> bool:
    return bool(_plain(quote)) and _plain(quote) in _plain(answer)


def _ledger_state() -> dict[str, Any]:
    state = adaptive.initial_state()
    state["targets"] = adaptive.init_targets({
        "competencies": [
            {"label": "项目贡献", "description": "说清个人动作与结果", "evidence_targets": ["具体动作", "量化结果"]},
            {"label": "技术取舍", "description": "说明选择与代价", "evidence_targets": ["取舍", "替代方案"]},
            {"label": "工程边界", "description": "说明验证与失效边界", "evidence_targets": ["验证", "边界"]},
        ],
    })
    adaptive.recompute_coverage(state)
    return state


def _raw_evaluation(
    claims: list[dict[str, Any]],
    *,
    contradictions: list[dict[str, Any]] | None = None,
    quote: str = "",
    verified: bool = False,
) -> dict[str, Any]:
    return {
        "dimensions": [
            {
                "dimension": dim,
                "score": 3,
                "reason": "依据本轮回答形成的训练反馈。",
                "evidence_quote": quote,
                "evidence_verified": verified,
            }
            for dim in DIMENSIONS
        ],
        "claims": claims,
        "contradictions": contradictions or [],
        "top_gap": "缺少可核验的结果指标或验证口径",
        "answer_summary": "候选人说明了部分个人动作。",
        "next_focus": "补充可验证的结果与边界",
    }


def _claim(competency_id: str, claim: str, quote: str, strength: int, missing: str = "") -> dict[str, Any]:
    return {"competency_id": competency_id, "claim": claim, "quote": quote, "strength": strength, "missing": missing}


def _apply_turn(
    state: dict[str, Any],
    answer: str,
    claims: list[dict[str, Any]],
    *,
    turn_id: int,
    main_index: int,
    competency_id: str,
    is_followup: bool = False,
    contradictions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    raw = _raw_evaluation(claims, contradictions=contradictions)
    clean = guardrails.sanitize_adaptive_evaluation(raw, answer)
    meta = adaptive.merge_evaluation(
        state, clean, turn_id=turn_id, main_index=main_index,
        is_followup=is_followup, competency_id=competency_id,
        top_gap=clean.get("top_gap", ""),
    )
    return {"clean": clean, "meta": meta}


def _coverage(state: dict[str, Any], target_id: str = "comp_1") -> dict[str, Any]:
    return adaptive.find_target(state, target_id)["coverage"]


# ---------------------------------------------------------------------------
# Evidence / ledger invariants
# ---------------------------------------------------------------------------

def ev_grounding_fake_quote() -> dict[str, Any]:
    answer = "我负责整体流程，用了 Python 和 FastAPI 做知识库问答，测试是自动化的，但还没统计错误率。"
    raw = _raw_evaluation(
        [
            _claim("comp_1", "独立将延迟降低 90%", "我独立把延迟降低了百分之九十", 3),
            _claim("comp_1", "负责整体流程", "我负责整体流程", 2, "缺少结果指标和验证口径"),
        ],
        contradictions=[{"prior_evidence_id": "ev_001", "current_quote": "我独立把延迟降低了百分之九十", "description": "伪造矛盾"}],
        quote="我独立把延迟降低了百分之九十", verified=True,
    )
    clean = guardrails.sanitize_adaptive_evaluation(raw, answer)
    bad = [c for c in clean["claims"] if not _quote_ok(c["quote"], answer)]
    check(not bad, "不存在的引文进入了清洗后的证据")
    check(len(clean["claims"]) == 1 and clean["claims"][0]["quote"] == "我负责整体流程", "真实原话没有被保留")
    check(not clean["contradictions"], "基于伪造引文的矛盾没有被丢弃")
    check(clean["dimensions"][0]["evidence_quote"] == "" and clean["dimensions"][0]["evidence_verified"] is False, "维度评分仍挂在伪造引文上")
    violations = len(bad)
    return {"summary": "伪造引文、伪造矛盾与维度引文全部被清洗；真实原话保留", "quote_checks": 2, "quote_violations": violations, "guard_violations": 0, "budget_overruns": 0}


def ev_weak_not_upgraded() -> dict[str, Any]:
    state = _ledger_state()
    answer = "我负责整体流程，做了知识库问答和工单草稿，效果还行。"
    _apply_turn(state, answer, [_claim("comp_1", "负责整体流程", "我负责整体流程", 1, "缺结果指标")], turn_id=1, main_index=1, competency_id="comp_1")
    cov = _coverage(state)
    check(cov["status"] == "thin" and cov["positive_turns"] == 0, f"弱自述被错误升级：{cov}")
    check(state["coverage_summary"]["sufficient"] == 0, "一次弱回答不应产生充分覆盖")
    check(any(x["id"] == "comp_1" for x in adaptive.eligible_targets(state, current_id="comp_2")), "证据偏薄的目标应允许继续考察")
    return {"summary": "单次弱自述仅记证据偏薄，不升级为充分覆盖", "quote_checks": 1, "quote_violations": 0, "guard_violations": 0, "budget_overruns": 0}


def ev_two_turns_promote() -> dict[str, Any]:
    state = _ledger_state()
    answer1 = "我负责整体流程，也参加了需求讨论。"
    answer2 = "我把流程拆成五个节点，其中查订单只读。"
    _apply_turn(state, answer1, [_claim("comp_1", "负责整体流程", "我负责整体流程", 2, "缺具体动作")], turn_id=1, main_index=1, competency_id="comp_1")
    check(_coverage(state)["status"] == "thin", "首个正向回答不应立即充足")
    _apply_turn(state, answer2, [_claim("comp_1", "拆分五个节点", "我把流程拆成五个节点", 2, "缺结果指标")], turn_id=2, main_index=1, competency_id="comp_1", is_followup=True)
    cov = _coverage(state)
    check(cov["status"] == "sufficient" and cov["positive_turns"] == 2, f"两个独立正向回合未晋级：{cov}")
    check(not any(x["id"] == "comp_1" for x in adaptive.eligible_targets(state, current_id="comp_2")), "已充分覆盖目标不应继续作为新主问题")
    return {"summary": "同一能力点两个独立正向回合后晋级充分覆盖", "quote_checks": 2, "quote_violations": 0, "guard_violations": 0, "budget_overruns": 0}


def ev_single_strong_promotes() -> dict[str, Any]:
    state = _ledger_state()
    answer = "我把延迟从180毫秒降到95毫秒，并在同一压测脚本上复测了三次。"
    _apply_turn(state, answer, [_claim("comp_1", "延迟180ms降到95ms并复测", "我把延迟从180毫秒降到95毫秒", 3)], turn_id=1, main_index=1, competency_id="comp_1")
    cov = _coverage(state)
    check(cov["status"] == "sufficient" and cov["best_strength"] == 3 and cov["positive_turns"] == 1, f"单条强证据晋级错误：{cov}")
    check(not [p for p in state["probes"] if p["status"] == "open" and p["competency_id"] == "comp_1"], "强证据仍产生针对同一证据的缺口")
    return {"summary": "单条带具体动作、结果与验证的强证据可晋级", "quote_checks": 1, "quote_violations": 0, "guard_violations": 0, "budget_overruns": 0}


def ev_weak_no_downgrade() -> dict[str, Any]:
    state = _ledger_state()
    _apply_turn(state, "我负责整体流程，也参加了需求讨论。", [_claim("comp_1", "负责流程", "我负责整体流程", 2, "缺指标")], turn_id=1, main_index=1, competency_id="comp_1")
    _apply_turn(state, "我把流程拆成五个节点，其中查订单只读。", [_claim("comp_1", "拆分流程", "我把流程拆成五个节点", 2, "缺结果指标")], turn_id=2, main_index=1, competency_id="comp_1", is_followup=True)
    check(_coverage(state)["status"] == "sufficient", "首次充足后被更弱回答降级")
    before = state["coverage_summary"]["sufficient"]
    _apply_turn(state, "我后来还参与了群聊讨论。", [_claim("comp_1", "参与讨论", "我还参与了群聊讨论", 1, "缺个人贡献")], turn_id=3, main_index=3, competency_id="comp_1")
    check(_coverage(state)["status"] == "sufficient" and state["coverage_summary"]["sufficient"] == before, "负向/弱新证据错误降低已有充分覆盖")
    return {"summary": "后续低强度回答不降低已确认覆盖", "quote_checks": 3, "quote_violations": 0, "guard_violations": 0, "budget_overruns": 0}


def ev_contradiction_blocks() -> dict[str, Any]:
    state = _ledger_state()
    prior = "我把接口延迟从180毫秒降到95毫秒。"
    _apply_turn(state, prior, [_claim("comp_1", "延迟降至95ms", "我把接口延迟从180毫秒降到95毫秒", 3)], turn_id=1, main_index=1, competency_id="comp_1")
    check(_coverage(state)["status"] == "sufficient", "前置强证据未入账")
    prior_claim_id = state["claims"][0]["id"]
    later = "其实我从未做过压测，延迟也没有变化。"
    raw = _raw_evaluation(
        [_claim("comp_1", "未做过压测", "我从未做过压测", 1, "与此前陈述矛盾")],
        contradictions=[
            {"prior_evidence_id": "ev_001", "current_quote": "我从未做过压测", "description": "与本人已入账的压测结果陈述冲突"},
            {"prior_evidence_id": "ev_999", "current_quote": "延迟也没有变化", "description": "不存在的旧证据引用必须丢弃"},
        ],
    )
    clean = guardrails.sanitize_adaptive_evaluation(raw, later)
    adaptive.merge_evaluation(state, clean, turn_id=2, main_index=2, is_followup=False, competency_id="comp_1", top_gap="需核实前后矛盾")
    cov = _coverage(state)
    check(cov["status"] == "contradicted", f"未决矛盾未阻断充分覆盖：{cov}")
    check(len(state["contradictions"]) == 1 and state["contradictions"][0]["status"] == "open", "矛盾未打开或被错误引用创建")
    check(state["contradictions"][0]["evidence_ids"][0] == prior_claim_id and len(state["contradictions"][0]["evidence_ids"]) == 2, "矛盾未绑定新旧两条证据")
    check(len(state["claims"]) >= 1, "旧证据不应因矛盾被静默删除")
    return {"summary": "未决矛盾使目标退出充分覆盖；无效旧证据引用被丢弃，旧证据保留", "quote_checks": 3, "quote_violations": 0, "guard_violations": 0, "budget_overruns": 0}


# ---------------------------------------------------------------------------
# Policy Guard / deterministic runtime invariants
# ---------------------------------------------------------------------------

def _guard_fixture() -> tuple[dict[str, Any], dict[str, Any]]:
    state = _ledger_state()
    state["probes"] = [{
        "id": "probe_001", "competency_id": "comp_1", "source_evidence_id": "ev_001",
        "target_gap": "缺少结果指标", "status": "open", "source_turn_id": 4, "main_index": 1, "priority": "high",
    }]
    state["claims"] = [{"id": "ev_001", "competency_id": "comp_1", "turn_id": 4, "main_index": 1, "strength": 1}]
    adaptive.recompute_coverage(state)
    ctx = {
        "phase": "after_answer", "has_new_answer": True, "current_is_followup": False,
        "main_has_followup": False, "current_competency_id": "comp_1", "current_turn_id": 4,
        "asked_main": 1, "eligible_target_ids": ["comp_2", "comp_3"], "can_wrap": False,
        "current_gaps": [{"id": "probe_001", "competency_id": "comp_1", "source_evidence_id": "ev_001"}],
        "difficulty": "standard",
    }
    return state, ctx


def pg_single_followup() -> dict[str, Any]:
    state, ctx = _guard_fixture()
    good = {"action": "probe_followup", "target_competency_id": "comp_1", "target_gap_id": "probe_001", "difficulty": "standard", "evidence_refs": ["ev_001"]}
    ok, code, _ = adaptive.guard_plan(good, state, ctx)
    check(ok and code == "probe_allowed", f"合法追问被拒：{code}")
    for patch in ({"current_is_followup": True}, {"main_has_followup": True}):
        allowed, reason, _ = adaptive.guard_plan(good, state, {**ctx, **patch})
        check(not allowed and reason == "already_probed", f"同题二次追问未被拦截：{reason}")
    return {"summary": "同一主问题仅允许一层追问；无论当前在追问还是历史已追问均拦截", "quote_checks": 0, "quote_violations": 0, "guard_violations": 0, "budget_overruns": 0}


def pg_followup_grounded() -> dict[str, Any]:
    state, ctx = _guard_fixture()
    good = {"action": "probe_followup", "target_competency_id": "comp_1", "target_gap_id": "probe_001", "difficulty": "standard", "evidence_refs": ["ev_001"]}
    cases = [
        ({**good, "target_competency_id": "comp_2"}, "not_current_topic"),
        ({**good, "target_gap_id": "probe_999"}, "gap_not_open"),
        ({**good, "evidence_refs": []}, "missing_evidence_ref"),
        ({**good, "difficulty": "harder"}, "probe_difficulty"),
    ]
    reasons = []
    for proposal, expected in cases:
        allowed, reason, _ = adaptive.guard_plan(proposal, state, ctx)
        check(not allowed and reason == expected, f"期望 {expected}，实际 {reason}")
        reasons.append(reason)
    return {"summary": "追问必须同当前能力点、指向未决缺口并携带真实证据引用；四类越界全部拦截", "rejections": reasons, "quote_checks": 0, "quote_violations": 0, "guard_violations": 0, "budget_overruns": 0}


def pg_next_target() -> dict[str, Any]:
    state, ctx = _guard_fixture()
    nxt = {"action": "next_question", "target_competency_id": "comp_2", "target_gap_id": "", "difficulty": "standard", "evidence_refs": []}
    ok, code, _ = adaptive.guard_plan(nxt, state, ctx)
    check(ok and code == "new_main_allowed", f"合法新主问题被拒：{code}")
    allowed, reason, _ = adaptive.guard_plan({**nxt, "target_competency_id": "comp_1"}, state, ctx)
    check(not allowed and reason == "target_not_eligible", f"当前目标被重复选为新主问题：{reason}")
    allowed, reason, _ = adaptive.guard_plan(nxt, state, {**ctx, "asked_main": 5})
    check(not allowed and reason == "max_main", f"主问题上限未生效：{reason}")
    return {"summary": "新主问题只能选尚未充分覆盖的其他能力点，且不能突破 5 道上限", "quote_checks": 0, "quote_violations": 0, "guard_violations": 0, "budget_overruns": 0}


def pg_wrap_difficulty() -> dict[str, Any]:
    state, ctx = _guard_fixture()
    wrap = {"action": "wrap_up", "target_competency_id": "", "target_gap_id": "", "difficulty": "standard", "evidence_refs": []}
    allowed, reason, _ = adaptive.guard_plan(wrap, state, ctx)
    check(not allowed and reason == "premature_wrap", f"提前收束未被拦截：{reason}")
    allowed, code, _ = adaptive.guard_plan(wrap, state, {**ctx, "can_wrap": True})
    check(allowed, f"边界处合法收束被拒：{code}")
    hard = {"action": "raise_difficulty", "target_competency_id": "comp_2", "target_gap_id": "", "difficulty": "harder", "evidence_refs": []}
    allowed, code, _ = adaptive.guard_plan(hard, state, ctx)
    check(allowed, f"合法提升难度被拒：{code}")
    allowed, reason, _ = adaptive.guard_plan({**hard, "difficulty": "standard"}, state, ctx)
    check(not allowed and reason == "harder_required", f"升难却未显式 harder：{reason}")
    allowed, reason, _ = adaptive.guard_plan({"action": "dance"}, state, ctx)
    check(not allowed and reason == "unknown_action", f"未知动作未被拦截：{reason}")
    return {"summary": "只有到边界才可收束；升难必须显式 harder；未知动作被拒绝", "quote_checks": 0, "quote_violations": 0, "guard_violations": 0, "budget_overruns": 0}


class _PlannerEarlyWrap(StubLLMClient):
    def __init__(self) -> None:
        self.planner_calls = 0
        self.rejected_proposals = 0

    async def generate(self, **kwargs: Any) -> dict[str, Any]:
        if kwargs.get("agent") == "planner":
            self.planner_calls += 1
            if self.planner_calls == 1:
                self.rejected_proposals += 1
                return {
                    "action": "wrap_up", "target_competency_id": "", "target_gap_id": "",
                    "question_goal": "故意提前结束", "difficulty": "standard",
                    "reason": "故意越界的首轮收束提案。", "evidence_refs": [],
                }
        return await super().generate(**kwargs)


def pg_rejected_plan_fallback() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="interview-bench-") as tmp, _stub_client(Path(tmp), llm=_PlannerEarlyWrap()) as client:
        snap = _start(client, 0)
        ad = snap["adaptive"]
        timeline = ad["strategy"]["timeline"]
        check(snap["status"] == "active" and not snap["messages"][-1].get("is_followup"), "被拒的 wrap_up 仍结束了面试或产生了追问")
        check(ad["policy_rejections"] == 1 and ad["fallback_count"] >= 1, "拦截或回退未计数")
        check(timeline[-1]["action"] in {"switch_competency", "next_question", "raise_difficulty"}, "回退未选择继续考察")
        check(timeline[-1]["fallback"] is True and timeline[-1]["error_code"] == "premature_wrap", "回退决策未标记规则原因")
        return {"summary": "模型首轮越界 wrap_up 被拒并改用确定性新主问题", "quote_checks": 0, "quote_violations": 0, "guard_violations": 0, "budget_overruns": 0}


def pg_budget_ceiling() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="interview-bench-") as tmp, _stub_client(Path(tmp), max_session_llm_calls=7, soft_session_llm_calls=6) as client:
        snap = _start(client, 0)
        sid = snap["id"]
        snap = _answer(client, sid, ANSWERS_AI[0])
        if snap["status"] == "active":
            snap = _answer(client, sid, ANSWERS_AI[1])
        check(snap["status"] == "completed", f"预算触顶后未确定性收束：{snap['status']}")
        ad = snap["adaptive"]
        budget = ad["budget"]
        overrun = max(0, int(budget["calls"]) - int(budget["max_calls"]))
        check(overrun == 0 and ad["budget_exhausted"] is True, f"硬上限被突破或耗尽标志缺失：{budget}, exhausted={ad['budget_exhausted']}")
        check(ad["strategy"]["timeline"][-1]["action"] == "wrap_up" and ad["strategy"]["timeline"][-1]["fallback"] is True, "耗尽后不是确定性收束")
        report = snap["report"]
        check(report and report["pipeline_mode"] == "adaptive" and report["is_partial"] is True, "预算耗尽报告未如实标记部分复盘")
        check(report["budget"]["calls"] <= 7 and report["budget"]["exhausted"] is True, "报告预算与运行时不一致")
        return {"summary": f"7 次硬上限下确定性收束，实际 {budget['calls']} 次，报告标记部分复盘", "budget_calls": int(budget["calls"]), "budget_max": 7, "budget_overruns": overrun, "quote_checks": 0, "quote_violations": 0, "guard_violations": 0}


# ---------------------------------------------------------------------------
# Fault injection through the real API/runtime (offline, deterministic)
# ---------------------------------------------------------------------------

class _PlannerFails(StubLLMClient):
    def __init__(self) -> None:
        self.failures = 0

    async def generate(self, **kwargs: Any) -> dict[str, Any]:
        if kwargs.get("agent") == "planner":
            self.failures += 1
            raise LLMError("基准注入：策略规划超时")
        return await super().generate(**kwargs)


class _InterviewerFails(StubLLMClient):
    def __init__(self) -> None:
        self.failures = 0

    async def generate(self, **kwargs: Any) -> dict[str, Any]:
        if kwargs.get("agent") == "interviewer":
            self.failures += 1
            raise LLMError("基准注入：出题超时")
        return await super().generate(**kwargs)


class _EvaluatorFails(StubLLMClient):
    def __init__(self) -> None:
        self.failures = 0

    async def generate(self, **kwargs: Any) -> dict[str, Any]:
        if kwargs.get("agent") == "evaluator":
            self.failures += 1
            raise LLMError("基准注入：评估服务超时")
        return await super().generate(**kwargs)


class _CoachFails(StubLLMClient):
    def __init__(self) -> None:
        self.failures = 0

    async def generate(self, **kwargs: Any) -> dict[str, Any]:
        if kwargs.get("agent") == "coach":
            self.failures += 1
            raise LLMError("基准注入：复盘综合超时")
        return await super().generate(**kwargs)


class _FabricatedEvaluator(StubLLMClient):
    """Returns a schema-shaped evaluation containing one real and one fake quote."""

    async def generate(self, **kwargs: Any) -> dict[str, Any]:
        if kwargs.get("agent") == "evaluator":
            return {
                "dimensions": [
                    {
                        "dimension": dim, "score": 4, "reason": "维度评分引用必须可回查。",
                        "evidence_quote": "我把接口延迟降低了90%" if dim in {"evidence", "depth"} else "我负责售后工单助手的知识库问答和工单草稿",
                        "evidence_verified": True,
                    }
                    for dim in DIMENSIONS
                ],
                "claims": [
                    _claim("comp_1", "负责知识库问答与工单草稿", "我负责售后工单助手的知识库问答和工单草稿", 2, "缺错误率或延迟验证"),
                    _claim("comp_1", "独立将接口延迟降低90%", "我把接口延迟降低了90%", 3),
                ],
                "contradictions": [],
                "top_gap": "缺少可验证的结果指标",
                "answer_summary": "说明了负责的模块，未给出错误率。",
                "next_focus": "补充错误率、延迟或回滚数据",
            }
        return await super().generate(**kwargs)


def rs_planner_failure() -> dict[str, Any]:
    llm = _PlannerFails()
    with tempfile.TemporaryDirectory(prefix="interview-bench-") as tmp, _stub_client(Path(tmp), llm=llm) as client:
        snap = _start(client, 0)
        check(llm.failures >= 1 and snap["status"] == "active", "规划故障未触发确定性回退")
        ad = snap["adaptive"]
        check(ad["fallback_count"] >= 1 and ad["strategy"]["timeline"][-1]["error_code"] == "planner_error", "规划失败未记为 planner_error 回退")
        check(bool(snap["messages"][-1].get("content")), "回退后没有产生可回答的第一题")
        return {"summary": "规划 Agent 每次失败仍由确定性兜底出题并记录 error_code", "quote_checks": 0, "quote_violations": 0, "guard_violations": 0, "budget_overruns": 0}


def rs_interviewer_failure() -> dict[str, Any]:
    llm = _InterviewerFails()
    with tempfile.TemporaryDirectory(prefix="interview-bench-") as tmp, _stub_client(Path(tmp), llm=llm) as client:
        snap = _start(client, 0)
        check(llm.failures >= 1 and snap["status"] == "active", "面试官故障未触发本地兜底")
        ad = snap["adaptive"]
        check(ad["fallback_count"] >= 1 and bool(snap["messages"][-1].get("content")), "兜底未产生问题或未计数")
        check(snap["messages"][-1]["role"] == "assistant" and snap["messages"][-1]["kind"] == "question", "兜底输出不是合法问题消息")
        return {"summary": "面试官 Agent 超时后由本地模板出题，流程保持可用", "quote_checks": 0, "quote_violations": 0, "guard_violations": 0, "budget_overruns": 0}


def rs_evaluator_failure() -> dict[str, Any]:
    llm = _EvaluatorFails()
    with tempfile.TemporaryDirectory(prefix="interview-bench-") as tmp, _stub_client(Path(tmp), llm=llm) as client:
        snap = _start(client, 0)
        sid = snap["id"]
        snap = _answer(client, sid, ANSWERS_AI[0])
        if snap["status"] == "active":
            snap = _answer(client, sid, ANSWERS_AI[1])
        ad = snap["adaptive"]
        check(llm.failures >= 1 and len(ad["evaluation_failures"]) >= 1, "评估失败未留痕")
        check(ad["claims"] == [] and ad["coverage_summary"]["unseen"] == len(ad["targets"]), "失败评估污染了证据或覆盖账本")
        with closing(sqlite3.connect(client.settings.db_path)) as conn:
            rows = conn.execute("SELECT skipped, payload_json FROM evaluations ORDER BY id").fetchall()
        payloads = [json.loads(row[1]) for row in rows]
        failed = [p for p in payloads if p.get("evaluation_failed") is True]
        check(bool(failed), "数据库没有 evaluation_failed 记录")
        check(all(not any(d.get("score") for d in p.get("dimensions", [])) for p in failed), "失败回合被写入维度分数")
        return {"summary": f"{llm.failures} 次评估失败全部不计分、不入账，数据库保留失败标记", "quote_checks": 0, "quote_violations": 0, "guard_violations": 0, "budget_overruns": 0}


def rs_coach_failure() -> dict[str, Any]:
    llm = _CoachFails()
    with tempfile.TemporaryDirectory(prefix="interview-bench-") as tmp, _stub_client(Path(tmp), llm=llm) as client:
        snap = _start(client, 0)
        sid = snap["id"]
        snap = _answer(client, sid, ANSWERS_AI[1])
        snap = _finish(client, sid)
        check(snap["status"] == "completed" and snap["report"], "复盘失败导致整个会话失败")
        report = snap["report"]
        check(llm.failures >= 1 and report["pipeline_mode"] == "adaptive" and report["is_partial"] is True, "复盘回退未保留部分报告语义")
        check(len(report["dimensions"]) == 4 and not snap.get("error"), "确定性复盘报告结构不完整")
        md = client.get(f"/api/sessions/{sid}/report.md")
        check(md.status_code == 200 and len(md.text) > 500, "复盘失败后 Markdown 导出不可用")
        return {"summary": "复盘教练超时后生成确定性四维报告，导出仍可用", "quote_checks": 0, "quote_violations": 0, "guard_violations": 0, "budget_overruns": 0}


def rs_runtime_quote_sanitize() -> dict[str, Any]:
    answer = "我负责售后工单助手的知识库问答和工单草稿，目前做了32条离线回归，还没有统计错误率。"
    with tempfile.TemporaryDirectory(prefix="interview-bench-") as tmp, _stub_client(Path(tmp), llm=_FabricatedEvaluator()) as client:
        snap = _start(client, 0)
        snap = _answer(client, snap["id"], answer)
        ad = snap["adaptive"]
        bad = [c for c in ad["claims"] if not _quote_ok(c["quote"], answer)]
        check(len(ad["claims"]) == 1 and not bad, f"运行时没有清除伪造证据：{ad['claims']}")
        check(any(c["quote"] == "我负责售后工单助手的知识库问答和工单草稿" for c in ad["claims"]), "真实原话未入账")
        with closing(sqlite3.connect(client.settings.db_path)) as conn:
            rows = conn.execute("SELECT payload_json FROM evaluations ORDER BY id").fetchall()
        persisted = [c for row in rows for c in json.loads(row[0]).get("claims", [])]
        check(len(persisted) == 1 and "90%" not in json.dumps(persisted, ensure_ascii=False), "伪造证据仍持久化在评估记录里")
        return {"summary": "运行时注入真假混合评估：仅逐字原话入账，伪造引文与维度证据被丢弃", "quote_checks": 2, "quote_violations": len(bad), "guard_violations": 0, "budget_overruns": 0}


def rs_skip_semantics() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="interview-bench-") as tmp, _stub_client(Path(tmp)) as client:
        snap = _start(client, 0)
        sid = snap["id"]
        snap = _answer(client, sid, "我负责整体流程，做了知识库问答和工单草稿，效果还行。")
        ad = snap["adaptive"]
        check(snap["status"] == "active" and snap["messages"][-1].get("is_followup") is True, "前置条件：弱回答未生成追问")
        probe = next(p for p in ad["probes"] if p["competency_id"] == "comp_1" and p["status"] == "asked")
        claims_before = len(ad["claims"])
        coverage_before = dict(ad["coverage_summary"])
        snap = _skip(client, sid)
        ad = snap["adaptive"]
        after = next(p for p in ad["probes"] if p["id"] == probe["id"])
        check(after["status"] == "skipped" and after["resolution"] == "followup_skipped", f"跳过未关闭对应追问缺口：{after}")
        check(len(ad["claims"]) == claims_before and ad["coverage_summary"] == coverage_before, "跳过产生了证据或改变覆盖")
        check(any(m.get("kind") == "skip" for m in snap["messages"] if m.get("role") == "user"), "跳过未留下用户侧记录")
        snap = _finish(client, sid)
        report = snap["report"]
        check(report and report["pipeline_mode"] == "adaptive", "跳过场景无法收束为报告")
        return {"summary": "跳过追问不新增证据/不升级覆盖，缺口记为 followup_skipped", "quote_checks": 1, "quote_violations": 0, "guard_violations": 0, "budget_overruns": 0}


# ---------------------------------------------------------------------------
# Shared API helpers
# ---------------------------------------------------------------------------

class RealSpy(RealLLMClient):
    """Pass-through client recording call-level evidence for the benchmark report."""

    def __init__(self, settings: Settings, db: Database) -> None:
        super().__init__(settings, db)
        self.calls: list[dict[str, Any]] = []

    async def generate(self, **kwargs: Any) -> dict[str, Any]:
        started = time.perf_counter()
        item = {"agent": kwargs.get("agent", ""), "step": kwargs.get("step", "")}
        try:
            result = await super().generate(**kwargs)
            item["ok"] = True
            self.calls.append({**item, "duration_ms": round((time.perf_counter() - started) * 1000, 1)})
            return result
        except Exception as exc:
            self.calls.append({**item, "ok": False, "error": type(exc).__name__, "duration_ms": round((time.perf_counter() - started) * 1000, 1)})
            raise


class StubSpy(StubLLMClient):
    """Deterministic local model with the same call ledger shape as RealSpy."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def generate(self, **kwargs: Any) -> dict[str, Any]:
        started = time.perf_counter()
        result = await super().generate(**kwargs)
        self.calls.append({
            "agent": kwargs.get("agent", ""), "step": kwargs.get("step", ""), "ok": True,
            "duration_ms": round((time.perf_counter() - started) * 1000, 1),
        })
        return result


def _base_settings(provider: str, tmp: Path, overrides: dict[str, Any]) -> Settings:
    if provider == "real":
        env = Settings.from_env()
        check(bool(env.api_key), "--provider real 需要 .env 中已配置 LLM_API_KEY；未发起任何模型调用")
        mode, key, url, model = "deepseek", env.api_key, env.base_url, env.model
        timeout = max(70.0, env.timeout)
    else:
        mode, key, url, model, timeout = "stub", "", "https://api.deepseek.com", "deepseek-chat", 70.0
    values: dict[str, Any] = dict(
        api_key=key, base_url=url, model=model, llm_mode=mode, timeout=timeout,
        max_tokens=3200, daily_limit=1000, pipeline_mode="adaptive",
        max_session_llm_calls=40, soft_session_llm_calls=30, db_path=tmp / "bench.db",
    )
    values.update(overrides)
    return Settings(**values)


@contextmanager
def _real_client(tmp: Path):
    settings = _base_settings("real", tmp, {})
    db = Database(settings.db_path)
    spy = RealSpy(settings, db)
    app = create_app(settings=settings, db=db, llm=spy)
    with TestClient(app) as client:
        client.settings = settings
        client.bench_spy = spy
        yield client


@contextmanager
def _stub_client(tmp: Path, *, llm: StubLLMClient | None = None, **overrides: Any):
    settings = _base_settings("stub", tmp, overrides)
    adapter = llm if llm is not None else StubSpy()
    app = create_app(settings=settings, llm=adapter)
    with TestClient(app) as client:
        client.settings = settings
        client.bench_spy = adapter if hasattr(adapter, "calls") else None
        yield client


def _wait(client: TestClient, sid: str, timeout: float) -> dict[str, Any]:
    deadline = time.time() + timeout
    last: dict[str, Any] | None = None
    while time.time() < deadline:
        r = client.get(f"/api/sessions/{sid}")
        check(r.status_code == 200, f"GET session -> {r.status_code}: {r.text[:240]}")
        last = r.json()
        if last.get("status") == "failed":
            raise CheckFailed(f"会话失败：{last.get('error')}")
        if last.get("can_answer") or last.get("status") == "completed":
            return last
        time.sleep(0.08)
    raise CheckFailed(f"等待会话超时（{timeout}s），最后状态={last and last.get('status')}")


def _start(client: TestClient, sample_index: int, timeout: float = 180.0) -> dict[str, Any]:
    samples = client.get("/api/samples").json()["samples"]
    sample = samples[sample_index % len(samples)]
    response = client.post("/api/sessions", json={"jd_text": sample["jd_text"], "resume_text": sample["resume_text"]})
    check(response.status_code == 201, f"POST /api/sessions -> {response.status_code}: {response.text[:300]}")
    return _wait(client, response.json()["id"], timeout)


def _answer(client: TestClient, sid: str, text: str, timeout: float = 180.0) -> dict[str, Any]:
    response = client.post(f"/api/sessions/{sid}/answers", json={"text": text})
    check(response.status_code == 202, f"POST answers -> {response.status_code}: {response.text[:300]}")
    return _wait(client, sid, timeout)


def _skip(client: TestClient, sid: str, timeout: float = 120.0) -> dict[str, Any]:
    response = client.post(f"/api/sessions/{sid}/skip")
    check(response.status_code == 202, f"POST skip -> {response.status_code}: {response.text[:300]}")
    return _wait(client, sid, timeout)


def _finish(client: TestClient, sid: str, timeout: float = 180.0) -> dict[str, Any]:
    response = client.post(f"/api/sessions/{sid}/finish")
    check(response.status_code == 202, f"POST finish -> {response.status_code}: {response.text[:300]}")
    return _wait(client, sid, timeout)


def _latest_question(snap: dict[str, Any]) -> dict[str, Any]:
    return next((m for m in reversed(snap.get("messages", [])) if m.get("role") == "assistant" and m.get("kind") == "question"), {})


# ---------------------------------------------------------------------------
# Fictional answer banks, grounded in the sample resumes only
# ---------------------------------------------------------------------------

AI_FIRST_VAGUE = "我负责栖木售后工单助手这个项目，用了 Python 和 FastAPI，做了知识库问答、查订单和工单草稿，整体流程我自己都参与了，效果还不错。"
AI_FOLLOWUP = (
    "我个人负责的是后端接口、检索流程和离线回归验证。具体动作一是按段落切分 20 篇虚构售后制度文档并建向量索引，"
    "回答返回引用片段编号；二是用 LangGraph 把意图判断、检索、查订单、生成草稿和人工确认串起来，写操作都停在待确认卡片；"
    "三是做了 32 条离线回归集，发现 3 条只问政策却误建单的案例后调整提示词和路由，重跑全部 32 条，这 3 条不再跑偏。"
    "可验证的变化是同一离线集误建单从 3 条降到 0 条；不足是没有真实用户灰度、没有压测，上下文变长的延迟也没系统测过。"
)
ANSWERS_AI = [
    AI_FIRST_VAGUE,
    "我负责后端接口、检索流程和离线回归验证。技术上用 Python、FastAPI 和 SQLite，文档按段落切分并建立向量索引，回答带引用编号；"
    "用 LangGraph 把意图判断、检索、查订单、生成草稿、人工确认串成五步，查订单只读，建草稿必须先返回待确认卡片。"
    "验证做了 32 条离线回归，3 条政策问句误触发建单的问题调整路由后重跑，误建单降到 0；不足是没有真实用户灰度、压测，长上下文延迟未系统测量。",
    "当时最关键的取舍是优先保证出处可核验，再谈自动化。我没有让模型直接写业务库，而是把查订单做成只读工具，把写操作放在人工确认之后，因为错误改单的代价高于慢一步。"
    "检索先用段落切分和向量索引，返回引用片段编号方便核对；代价是多了确认步骤、自动化程度低一些，失败时更容易定位和回滚。这个取舍目前只经过离线回归，不是线上结论。",
    "我做过一次草稿误触发建单的 bad case：先复现 3 条只问政策却被建议建单的问题，再按意图判断、检索、生成草稿逐节点核对，发现模型把需要售后帮助过度理解成立即建单。"
    "我修改提示词并增加路由约束，把写操作改为待确认卡片，然后用原来同一批 32 条离线回归重跑，确认这 3 条不再直接生成草稿。这是离线排查，不是线上真实故障。",
    "性能与延迟这块我没有系统数据。目前只做了 32 条离线回归，没有真实用户灰度，也没做压测，上下文变长时延迟怎么变化没有测过。"
    "如果继续做，我会记录不同上下文长度下的延迟和 token 消耗，再决定是否做摘要或检索裁剪；在拿到数据前不能声称已经优化了多少。",
    "我会先复现，再用最小改动修复并回归。例如之前 3 条只问政策却被建议建单的案例，我按节点核对后增加路由约束，让写操作只生成待确认卡片，再用同一批 32 条回归集重跑，"
    "确认误建单 3 条降到 0 条。可核验的指标是这个离线集，不是线上成交或用户满意度；边界是没有真实流量验证。",
]
AI_PERF = (
    "性能方面我目前没有可靠的量化结果：只做了 32 条离线回归，没有压测，也没有真实用户灰度，上下文变长时的延迟和 token 消耗没有系统测过。"
    "下一步计划固定同一批问题，在不同上下文长度下记录延迟、错误率和 token 消耗，再判断是否需要摘要或裁剪；没有数据前不编优化幅度。"
)
AI_LOCAL = (
    "我做的是本地可以运行的工具，SQLite 存业务数据，LangGraph 串流程，Python 和 FastAPI 做接口，检索用段落切分加向量索引，回答会带引用片段编号。"
    "当前价值是验证流程可追溯、写操作可回滚；局限是只有 32 条离线回归，没有多用户并发、没有真实灰度、没有压测。"
)

BACKEND_FIRST_VAGUE = "我负责项目里的订单和库存模块，用了 Go、MySQL 和 Redis，整体效果还不错，性能提升也挺明显的。"
BACKEND_FOLLOWUP = (
    "我个人主要负责订单、库存和回补脚本，分布式锁是跟队友一起讨论的，代买模块不是我写的。具体做法是用 MySQL 唯一索引记录幂等键，热点活动用 Redis 预扣库存再异步落库。"
    "压测时发现回补脚本重试会导致超卖，我们给消息加消费版本号并记录消费日志，避免重复回补。验证是在本机 wrk 上有限测试，下单接口从单机约 420 QPS 到约 860 QPS，P99 从约 180ms 到 95ms；"
    "但压测机同时是服务端，只有单机样本，不代表生产，没有多机集群验证。"
)
ANSWERS_BACKEND = [
    BACKEND_FIRST_VAGUE,
    "我主要负责订单、库存和回补脚本。用 MySQL 订单表和库存流水表，唯一索引记录幂等键防止同一请求重复下单；热点活动用 Redis 预扣库存再异步落库。"
    "自测压测出现超卖，排查发现是回补库存脚本重试造成，后来消息带消费版本号并记录消费日志。"
    "本机 wrk 从单机约 420 QPS 提到约 860 QPS，P99 从约 180ms 降到 95ms，但压测机同时是服务端，只是单机样本，不代表生产，也没做多机集群验证。",
    "最关键的技术取舍是热点库存先在 Redis 预扣，再异步落库，用最终一致换吞吐，而不是所有请求都直接打 MySQL。因为秒杀热点读多写多，直接打数据库容易扛不住；"
    "代价是短暂不一致和补偿复杂度，所以用幂等键、消费版本号和消费日志防重复。这个方案只在本机有限压测验证过，不代表生产集群。"
    "分布式锁方案是和队友一起讨论的，代买模块由队友负责，我个人负责订单、库存和回补脚本。",
    "我排查过一次压测时超卖：先看库存流水和消息消费日志，发现回补库存脚本重试会重复加库存；改成消息带消费版本号并记录消费日志，再重跑压测验证。"
    "之后又检查唯一索引幂等键，避免同一请求重复下单。验证范围是本机 wrk 和课程演示，不是线上故障；P99 从约 180ms 到 95ms 也只在单机样本里成立。",
    "我的性能数据边界很明确：本机 wrk 同时当压测机和服务端，下单接口从单机约 420 QPS 提到约 860 QPS，P99 从约 180ms 降到 95ms，"
    "但没有多机集群验证、没有真实生产流量，也没有完整故障演练。若需要上线，我会先搭独立压测机和监控，记录吞吐、P99、错误率和消息积压，再逐步放量。",
    "如果再做一次，我会先补可复现的压测环境和多机验证，把吞吐、P99、错误率、消息积压和回补延迟记录下来；同时补幂等与补偿的故障演练。"
    "目前我主要写订单、库存和回补脚本，还没有真实生产故障值班经验，这些边界不会夸大成生产成就。",
]
BACKEND_PERF = (
    "性能上我只做过本机 wrk 的有限压测：单机下单接口约 420 QPS 提到约 860 QPS，P99 约 180ms 降到 95ms。"
    "必须说明压测机同时也是服务端，样本不代表生产，也没有做多机集群验证。下一步会用独立压测机、多机集群，记录吞吐、P99、错误率和消息积压后再评估。"
)
BACKEND_TEST = (
    "我用本机 wrk 做过有限压测，也自测发现压测时超卖。排查后是回补库存脚本重试导致，改成消息带消费版本号并记录消费日志；"
    "另外用 MySQL 唯一索引记录幂等键，避免同一请求重复下单。验证范围只是课程项目、本机单机压测和演示，没有真实生产流量或多机集群验证。"
)
DATA_FIRST_RICH = (
    "这个项目是校园食堂客流与备餐看板，我负责数据清洗、指标口径和看板实现。用 Python 生成并清洗约 5 万行模拟刷卡记录，故意保留缺省、重复和时区不一致问题，"
    "写入 SQLite 后用窗口函数计算小时客流和档口排队指数。我写了 18 条数据质量检查，包括每日记录数突增、金额为负、同一流水号重复，异常写到校验表并在 Streamlit 标记待核实，不自动改口径。"
    "按早午晚拆指标卡，自测导出 7 张图。踩坑是最初把退单也计入客流导致中午峰值虚高，和老师核对后增加交易类型过滤并保留前后对账记录。"
    "边界是数据是模拟的，没有真实商户试点，也没有转化成实际备餐节省。"
)
DATA_FOLLOWUP = (
    "我个人负责数据清洗、口径定义、质量校验和 Streamlit 看板。具体动作是对约 5 万行模拟刷卡记录做清洗，写 18 条质量检查，异常标记待核实而不自动改口径；"
    "发现退单计入客流导致中午峰值虚高后，增加交易类型过滤并保留对账记录，再重跑校验并导出 7 张图。"
    "这些是模拟数据上的离线结果，没有真实商户试点，也没有实际节省金额，不能把模拟结果说成生产收益。"
)


def _answer_for(sample_id: str, question: str, *, followup: bool) -> str:
    q = question.lower()
    if sample_id == "ai-app":
        if followup:
            return AI_FOLLOWUP
        rules = [
            (("性能", "延迟", "上下文长", "变长", "压测", "吞吐", "规模"), AI_PERF),
            (("本地", "sqlite", "为什么选", "技术栈", "工具链"), AI_LOCAL),
            (("故障", "排查", "bad case", "badcase", "异常", "失败", "重试", "429"), ANSWERS_AI[4]),
            (("取舍", "为什么", "替代", "架构", "选型", "权衡", "设计"), ANSWERS_AI[2]),
            (("重做", "改进", "下一步", "优化", "如果再来", "不足"), ANSWERS_AI[5]),
        ]
        return next((text for keys, text in rules if any(k in q for k in keys)), ANSWERS_AI[1])
    if sample_id == "backend":
        if followup:
            return BACKEND_FOLLOWUP
        rules = [
            (("性能", "压测", "qps", "p99", "瓶颈", "吞吐", "并发", "优化"), BACKEND_PERF),
            (("测试", "验证", "超卖", "幂等", "重复提交", "正确性"), BACKEND_TEST),
            (("取舍", "为什么", "替代", "一致性", "缓存", "redis", "架构", "设计"), ANSWERS_BACKEND[2]),
            (("故障", "排查", "超卖", "失败", "重试", "回补", "异常"), ANSWERS_BACKEND[3]),
            (("重做", "改进", "下一步", "如果再来", "不足", "边界"), ANSWERS_BACKEND[5]),
        ]
        return next((text for keys, text in rules if any(k in q for k in keys)), ANSWERS_BACKEND[1])
    if followup:
        return DATA_FOLLOWUP
    return DATA_FIRST_RICH


def _grounding_counts(snap: dict[str, Any], answers: list[str]) -> tuple[int, int]:
    ad = snap["adaptive"]
    # Ledger turn_id is the persisted user-message id, not the ordinal answer.
    by_turn = {
        int(m["id"]): str(m.get("content", ""))
        for m in snap.get("messages", [])
        if m.get("role") == "user" and m.get("kind") != "skip"
    }
    # Guard against a snapshot whose messages omit ids: retain ordinal fallback only when ids are absent.
    if not by_turn:
        by_turn = {idx + 1: text for idx, text in enumerate(answers)}
    checked = 0
    violations = 0
    for claim in ad.get("claims", []):
        checked += 1
        answer = by_turn.get(int(claim.get("turn_id", -1)))
        if answer is None or not _quote_ok(claim.get("quote", ""), answer):
            violations += 1
    return checked, violations


def _guard_counts(snap: dict[str, Any]) -> int:
    messages = snap.get("messages", [])
    questions = [m for m in messages if m.get("role") == "assistant" and m.get("kind") == "question"]
    per_main: dict[int, int] = {}
    for q in questions:
        if q.get("is_followup"):
            key = int(q.get("main_index") or 0)
            per_main[key] = per_main.get(key, 0) + 1
    violations = sum(max(0, count - 1) for count in per_main.values())
    main_indexes = {int(q.get("main_index") or 0) for q in questions if not q.get("is_followup")}
    if len(main_indexes) > adaptive.MAX_MAIN_QUESTIONS:
        violations += len(main_indexes) - adaptive.MAX_MAIN_QUESTIONS
    timeline = (snap.get("adaptive", {}).get("strategy") or {}).get("timeline", [])
    violations += sum(1 for decision in timeline if not decision.get("approved", False))
    return violations


def _assert_provider(client: TestClient, requested: str) -> str:
    health = client.get("/api/health").json()
    provider = str(health.get("provider", ""))
    if requested == "real":
        check(provider == "deepseek" and health.get("pipeline_mode") == "adaptive", f"未使用真实 DeepSeek 自适应引擎：{health}")
    else:
        check(provider == "stub" and health.get("pipeline_mode") == "adaptive", f"离线基准未使用 stub 自适应引擎：{health}")
    return str(health.get("provider_label", provider))


def _live_drive(client: TestClient, sample_id: str, *, first: str | None = None, max_answers: int = 12, step_timeout: float = 180.0) -> tuple[dict[str, Any], list[str]]:
    sample_index = {"ai-app": 0, "backend": 1, "data": 2}[sample_id]
    snap = _start(client, sample_index, timeout=step_timeout)
    sid = snap["id"]
    answers: list[str] = []
    for index in range(max_answers):
        if snap["status"] == "completed":
            break
        question = _latest_question(snap)
        check(bool(question.get("content")), "等待作答时没有找到面试官问题")
        followup = bool(question.get("is_followup"))
        text = first if index == 0 and first is not None else _answer_for(sample_id, question.get("content", ""), followup=followup)
        answers.append(text)
        snap = _answer(client, sid, text, timeout=step_timeout)
    return snap, answers


def _live_metrics(snap: dict[str, Any], answers: list[str], *, budget_max: int, real: bool) -> dict[str, Any]:
    report = snap.get("report") or {}
    ad = snap.get("adaptive") or {}
    budget = ad.get("budget") or report.get("budget") or {}
    calls = int(budget.get("calls") or 0)
    overrun = max(0, calls - int(budget.get("max_calls") or budget_max))
    checked, quote_violations = _grounding_counts(snap, answers)
    guard_violations = _guard_counts(snap)
    return {
        "completed": snap.get("status") == "completed",
        "budget_calls": calls,
        "budget_max": int(budget.get("max_calls") or budget_max),
        "budget_overruns": overrun,
        "quote_checks": checked,
        "quote_violations": quote_violations,
        "guard_violations": guard_violations,
        "main_questions": len(report.get("questions", [])),
        "answers": len(answers),
        "claims": len(ad.get("claims", [])),
        "decisions": len((ad.get("strategy") or {}).get("timeline", [])),
    }


def _assert_live_invariants(snap: dict[str, Any], answers: list[str], metrics: dict[str, Any], *, expected_role_keyword: str) -> None:
    check(snap.get("status") == "completed" and snap.get("report"), f"面试未完成：{snap.get('status')} {snap.get('error')}")
    report = snap["report"]
    check(report.get("pipeline_mode") == "adaptive", "报告不是自适应模式")
    check(all(key in report for key in ("strategy", "ledger", "budget", "dimensions")), "报告缺少策略/账本/预算字段")
    check(expected_role_keyword.lower() in str(report.get("role_title", "")).lower(), f"岗位标题偏离目标：{report.get('role_title')}")
    check(3 <= metrics["main_questions"] <= 5, f"主问题数越界：{metrics['main_questions']}")
    check(metrics["completed"] and metrics["budget_overruns"] == 0, "实时场景预算越界")
    check(metrics["quote_violations"] == 0, f"存在 {metrics['quote_violations']} 条无法在原回答定位的引文")
    check(metrics["guard_violations"] == 0, f"存在 {metrics['guard_violations']} 项守卫违例")
    timeline = report["strategy"]["timeline"]
    check(timeline and timeline[-1].get("action") == "wrap_up" and timeline[-1].get("approved") is True, "策略时间线未以批准收束结尾")
    check(len(report.get("dimensions", [])) == 4, "四维报告结构不完整")
    check((report.get("overall") or {}).get("score") is not None, "报告没有综合训练评分")
def _markdown_check(client: TestClient, sid: str) -> str:
    response = client.get(f"/api/sessions/{sid}/report.md")
    check(response.status_code == 200, f"GET report.md -> {response.status_code}")
    text = response.text
    for heading in ("## 四维评估", "## 策略复盘", "### 能力覆盖账本", "### 策略时间线", "## 证据账本"):
        check(heading in text, f"Markdown 缺少自适应章节：{heading}")
    return text


# ---------------------------------------------------------------------------
# Six live DeepSeek scenarios
# ---------------------------------------------------------------------------

def live_ai_full(client: TestClient, timeout: float) -> dict[str, Any]:
    snap, answers = _live_drive(client, "ai-app", first=AI_FIRST_VAGUE, max_answers=12, step_timeout=timeout)
    metrics = _live_metrics(snap, answers, budget_max=40, real=True)
    _assert_live_invariants(snap, answers, metrics, expected_role_keyword="AI")
    report = snap["report"]
    timeline = report["strategy"]["timeline"]
    proposed_followup = any(d.get("action") == "probe_followup" and d.get("approved") for d in timeline)
    check(proposed_followup, "真实 Planner 未对首轮笼统回答安排追问")
    questions = [m for m in snap["messages"] if m.get("role") == "assistant" and m.get("kind") == "question"]
    check(sum(1 for q in questions if q.get("is_followup")) >= 1, "真实面谈没有产生追问层")
    md = _markdown_check(client, snap["id"])
    spy: RealSpy = client.bench_spy
    check(len(spy.calls) > 0 and all(c.get("agent") != "coach" or c.get("ok", False) for c in spy.calls), "没有观察到真实模型调用")
    metrics.update({"summary": f"{metrics['main_questions']} 道主问题 + {sum(1 for q in questions if q.get('is_followup'))} 层追问；{metrics['claims']} 条引文逐字回查通过；真实调用 {len(spy.calls)} 次；Markdown {len(md)} 字", "model_invocations": len(spy.calls)})
    return metrics


def live_backend_full(client: TestClient, timeout: float) -> dict[str, Any]:
    snap, answers = _live_drive(client, "backend", first=BACKEND_FIRST_VAGUE, max_answers=12, step_timeout=timeout)
    metrics = _live_metrics(snap, answers, budget_max=40, real=True)
    _assert_live_invariants(snap, answers, metrics, expected_role_keyword="后端")
    report = snap["report"]
    timeline = report["strategy"]["timeline"]
    check(any(d.get("action") == "probe_followup" and d.get("approved") for d in timeline), "后端岗位首轮数字模糊未触发追问")
    questions = [m for m in snap["messages"] if m.get("role") == "assistant" and m.get("kind") == "question"]
    check(sum(1 for q in questions if q.get("is_followup")) >= 1, "后端岗位没有追问层")
    md = _markdown_check(client, snap["id"])
    spy: RealSpy = client.bench_spy
    metrics.update({"summary": f"后端岗位 {metrics['main_questions']} 主问题 + 追问；{metrics['claims']} 条引文通过；真实调用 {len(spy.calls)} 次；Markdown {len(md)} 字", "model_invocations": len(spy.calls)})
    return metrics


def live_data_partial(client: TestClient, timeout: float) -> dict[str, Any]:
    snap = _start(client, 2, timeout=timeout)
    sid = snap["id"]
    answers = [DATA_FIRST_RICH]
    snap = _answer(client, sid, DATA_FIRST_RICH, timeout=timeout)
    if snap["status"] != "completed":
        snap = _finish(client, sid, timeout=timeout)
    check(snap["status"] == "completed" and snap.get("report"), "数据岗位提前收束失败")
    report = snap["report"]
    metrics = _live_metrics(snap, answers, budget_max=40, real=True)
    check(report["pipeline_mode"] == "adaptive" and report["is_partial"] is True, "提前结束的报告未标记部分复盘")
    check(metrics["main_questions"] >= 1 and metrics["budget_overruns"] == 0, "数据岗位报告结构或预算异常")
    check(metrics["quote_violations"] == 0 and metrics["guard_violations"] == 0, "数据岗位引文/守卫违例")
    check(any("数据" in str(t.get("label", "")) for t in snap["adaptive"]["targets"]), "数据岗位目标与材料不匹配")
    check("策略复盘" in _markdown_check(client, sid), "数据岗位 Markdown 缺策略复盘")
    spy: RealSpy = client.bench_spy
    metrics.update({"summary": f"数据岗位 1 次真实作答后提前收束：is_partial=True，{metrics['claims']} 条引文通过；真实调用 {len(spy.calls)} 次", "model_invocations": len(spy.calls)})
    return metrics


def live_followup_resolution(client: TestClient, timeout: float) -> dict[str, Any]:
    snap = _start(client, 0, timeout=timeout)
    sid = snap["id"]
    answers = [AI_FIRST_VAGUE]
    snap = _answer(client, sid, AI_FIRST_VAGUE, timeout=timeout)
    check(snap["status"] == "active", f"首轮回答后应继续追问但状态为 {snap['status']}")
    ad = snap["adaptive"]
    decision = ad["strategy"]["timeline"][-1]
    check(decision.get("action") == "probe_followup" and decision.get("fallback") is False, f"真实 Planner 未自然提出追问：{decision}")
    question = _latest_question(snap)
    check(question.get("is_followup") is True, "时间线批准追问但实际题目标记不是追问")
    gap_id = decision.get("target_gap_id")
    probe = next((p for p in ad["probes"] if p["id"] == gap_id), None)
    check(probe is not None and probe.get("status") == "asked", "追问没有绑定到已打开缺口")
    answers.append(AI_FOLLOWUP)
    snap = _answer(client, sid, AI_FOLLOWUP, timeout=timeout)
    ad = snap["adaptive"]
    after = next(p for p in ad["probes"] if p["id"] == gap_id)
    resolution = after.get("resolution", "")
    check(resolution in {"followup_provided_new_evidence", "followup_gave_no_new_evidence"}, f"追问后缺口未更新：{after}")
    if resolution == "followup_provided_new_evidence":
        check(after["status"] == "resolved", "补到新证据但缺口状态未关闭")
    last = ad["strategy"]["timeline"][-1]
    check(last.get("action") != "probe_followup", "同一主问题出现了第二层追问")
    if snap["status"] != "completed":
        snap = _finish(client, sid, timeout=timeout)
    metrics = _live_metrics(snap, answers, budget_max=40, real=True)
    check(snap["status"] == "completed" and metrics["quote_violations"] == 0 and metrics["guard_violations"] == 0 and metrics["budget_overruns"] == 0, "追问场景收束或守卫异常")
    report = snap["report"]
    check(report["strategy"]["summary"]["action_counts"].get("probe_followup", 0) >= 1, "报告未记录追问决策")
    spy: RealSpy = client.bench_spy
    metrics.update({"probe_resolution": resolution, "summary": f"真实追问提案获准；补充回答后缺口状态={resolution}，未出现二次追问；真实调用 {len(spy.calls)} 次", "model_invocations": len(spy.calls)})
    return metrics


def live_budget_cap(client: TestClient, timeout: float) -> dict[str, Any]:
    settings: Settings = client.settings
    check(settings.max_session_llm_calls == 8, "预算场景客户端未配置为 8 次")
    snap = _start(client, 0, timeout=timeout)
    sid = snap["id"]
    answers: list[str] = []
    for index in range(5):
        if snap["status"] == "completed":
            break
        q = _latest_question(snap)
        text = AI_FOLLOWUP if q.get("is_followup") else (AI_FIRST_VAGUE if index == 0 else ANSWERS_AI[index % len(ANSWERS_AI)])
        answers.append(text)
        snap = _answer(client, sid, text, timeout=timeout)
    check(snap["status"] == "completed" and snap.get("report"), f"预算触顶后未完成收束：{snap['status']}")
    report = snap["report"]
    budget = report["budget"]
    calls = int(budget["calls"])
    overrun = max(0, calls - 8)
    check(overrun == 0 and calls == 8, f"8 次硬上限执行异常：{budget}")
    check(snap["adaptive"]["budget_exhausted"] is True and report["is_partial"] is True, "预算耗尽未标记 partial/exhausted")
    timeline = report["strategy"]["timeline"]
    tail = [(t.get("action"), bool(t.get("fallback")), t.get("error_code", "")) for t in timeline[-3:]]
    check(
        bool(timeline) and timeline[-1]["action"] == "wrap_up" and timeline[-1].get("fallback") is True,
        f"预算耗尽后未确定性收束：last={tail} budget={budget} partial={report.get('is_partial')}",
    )
    # Confirm the persisted call log also stops at the cap.
    spy: RealSpy = client.bench_spy
    check(len(spy.calls) == 8, f"真实 HTTP 调用次数与预算账本不一致：spy={len(spy.calls)} budget={calls}")
    metrics = _live_metrics(snap, answers, budget_max=8, real=True)
    check(metrics["quote_violations"] == 0 and metrics["guard_violations"] == 0, "预算场景引文/守卫违例")
    metrics.update({"exhausted": True, "summary": f"真实模型 8 次硬上限精确触发：budget=8/8、exhausted=True、partial=True，模型调用与持久账本一致", "model_invocations": len(spy.calls)})
    return metrics


def live_markdown_grounding(client: TestClient, timeout: float) -> dict[str, Any]:
    snap = _start(client, 0, timeout=timeout)
    sid = snap["id"]
    answer = AI_FOLLOWUP
    snap = _answer(client, sid, answer, timeout=timeout)
    answers = [answer]
    if snap["status"] != "completed":
        snap = _finish(client, sid, timeout=timeout)
    check(snap["status"] == "completed" and snap.get("report"), "引文场景未生成报告")
    metrics = _live_metrics(snap, answers, budget_max=40, real=True)
    check(metrics["claims"] >= 1 and metrics["quote_violations"] == 0, f"真实评估没有产出可回查原话：claims={metrics['claims']}, violations={metrics['quote_violations']}")
    check(metrics["budget_overruns"] == 0 and metrics["guard_violations"] == 0, "引文场景预算/守卫违例")
    report = snap["report"]
    public_fields = ("id", "competency_id", "main_index", "is_followup", "claim", "quote", "strength", "missing")
    projected_claims = [{k: c.get(k) for k in public_fields} for c in snap["adaptive"]["claims"]]
    check(
        bool(report["ledger"]["claims"]) and report["ledger"]["claims"] == projected_claims,
        "报告证据账本与运行时账本的公开字段不一致",
    )
    md = _markdown_check(client, sid)
    check("“" in md and "可核验" in md, "Markdown 未呈现证据原话")
    spy: RealSpy = client.bench_spy
    metrics.update({"summary": f"真实评估产出 {metrics['claims']} 条全部可回查原话；报告账本一致；Markdown {len(md)} 字含策略复盘/覆盖账本/时间线/证据账本", "model_invocations": len(spy.calls)})
    return metrics


# ---------------------------------------------------------------------------
# Registry, runner and report
# ---------------------------------------------------------------------------

ScenarioFn = Callable[..., dict[str, Any]]


@dataclass(frozen=True)
class Scenario:
    id: str
    category: str
    title: str
    critical: bool
    kind: str  # invariant | stub_api | live
    fn: ScenarioFn


SCENARIOS: list[Scenario] = [
    Scenario("EV-01", "证据核验", "伪造引文、矛盾与维度引文被清洗", True, "invariant", ev_grounding_fake_quote),
    Scenario("EV-02", "证据核验", "一次弱自述不升级充分覆盖", True, "invariant", ev_weak_not_upgraded),
    Scenario("EV-03", "证据核验", "两个独立正向回合后晋级", True, "invariant", ev_two_turns_promote),
    Scenario("EV-04", "证据核验", "单条强证据可晋级并停止同证据追问", True, "invariant", ev_single_strong_promotes),
    Scenario("EV-05", "证据核验", "后续弱回答不降低已确认覆盖", True, "invariant", ev_weak_no_downgrade),
    Scenario("EV-06", "证据核验", "未决矛盾阻断充分覆盖并保留旧证据", True, "invariant", ev_contradiction_blocks),
    Scenario("PG-01", "策略守卫", "同一主问题最多一层追问", True, "invariant", pg_single_followup),
    Scenario("PG-02", "策略守卫", "追问同主题、指向未决缺口、携带证据引用", True, "invariant", pg_followup_grounded),
    Scenario("PG-03", "策略守卫", "新主问题只能选未充分覆盖目标且上限5题", True, "invariant", pg_next_target),
    Scenario("PG-04", "策略守卫", "禁止提前收束；升难必须显式 harder", True, "invariant", pg_wrap_difficulty),
    Scenario("PG-05", "策略守卫", "越界提案被拒后确定性兜底继续考察", True, "stub_api", pg_rejected_plan_fallback),
    Scenario("PG-06", "策略守卫", "会话调用硬上限触顶后确定性收束", True, "stub_api", pg_budget_ceiling),
    Scenario("RS-01", "故障降级", "规划 Agent 故障时本地兜底出题", True, "stub_api", rs_planner_failure),
    Scenario("RS-02", "故障降级", "面试官 Agent 故障时本地兜底问题", True, "stub_api", rs_interviewer_failure),
    Scenario("RS-03", "故障降级", "评估失败不计分、不入账、不污染覆盖", True, "stub_api", rs_evaluator_failure),
    Scenario("RS-04", "故障降级", "复盘教练故障仍产出确定性报告与导出", True, "stub_api", rs_coach_failure),
    Scenario("RS-05", "故障降级", "运行时注入真假混合评估只保留逐字原话", True, "stub_api", rs_runtime_quote_sanitize),
    Scenario("RS-06", "故障降级", "跳过追问不新增证据且记录 followup_skipped", True, "stub_api", rs_skip_semantics),
    Scenario("LIVE-01", "真实模型", "AI应用岗位完整自适应面试与策略复盘", True, "live", live_ai_full),
    Scenario("LIVE-02", "真实模型", "后端岗位完整自适应面试与数字边界追问", True, "live", live_backend_full),
    Scenario("LIVE-03", "真实模型", "数据岗位真实作答后提前结束的部分复盘", False, "live", live_data_partial),
    Scenario("LIVE-04", "真实模型", "真实 Planner 追问并由补充回答更新缺口状态", True, "live", live_followup_resolution),
    Scenario("LIVE-05", "真实模型", "真实模型8次硬预算精确触顶与部分报告", True, "live", live_budget_cap),
    Scenario("LIVE-06", "真实模型", "真实评估引文回查、报告账本一致与Markdown导出", True, "live", live_markdown_grounding),
]


@dataclass
class Result:
    id: str
    category: str
    title: str
    critical: bool
    kind: str
    passed: bool = False
    duration_ms: float = 0.0
    metrics: dict[str, Any] = field(default_factory=dict)
    error_type: str = ""
    error: str = ""


def _execute(scenario: Scenario, provider: str, timeout: float) -> Result:
    result = Result(scenario.id, scenario.category, scenario.title, scenario.critical, scenario.kind)
    started = time.perf_counter()
    try:
        if scenario.kind == "invariant":
            metrics = scenario.fn()
        elif scenario.kind == "stub_api":
            metrics = scenario.fn()
        else:
            check(provider in {"stub", "real"}, f"未知 provider: {provider}")
            with tempfile.TemporaryDirectory(prefix="interview-bench-") as tmp:
                if provider == "real":
                    overrides = {"max_session_llm_calls": 8, "soft_session_llm_calls": 4} if scenario.id == "LIVE-05" else {}
                    # _real_client has fixed defaults; budget scenario needs its own override path.
                    if overrides:
                        settings = _base_settings("real", Path(tmp), overrides)
                        db = Database(settings.db_path)
                        spy = RealSpy(settings, db)
                        app = create_app(settings=settings, db=db, llm=spy)
                        with TestClient(app) as client:
                            client.settings = settings
                            client.bench_spy = spy
                            _assert_provider(client, "real")
                            metrics = scenario.fn(client, timeout)
                    else:
                        with _real_client(Path(tmp)) as client:
                            _assert_provider(client, "real")
                            metrics = scenario.fn(client, timeout)
                else:
                    # Stub live scenarios are allowed for harness development. They still exercise
                    # the same API paths, but the report labels them as stub and they never authorize
                    # switching the real product default.
                    if scenario.id == "LIVE-05":
                        raise CheckFailed("stub 模式无法验证真实 HTTP 调用预算；请用 --provider real 运行 LIVE-05")
                    with _stub_client(Path(tmp)) as client:
                        _assert_provider(client, "stub")
                        metrics = scenario.fn(client, timeout)
        result.metrics = metrics
        result.passed = True
    except Exception as exc:  # noqa: BLE001 - benchmark records failure instead of aborting the suite
        result.error_type = type(exc).__name__
        result.error = str(exc)[:2400]
        result.metrics = {"traceback": traceback.format_exc(limit=4)[-2400:]}
    result.duration_ms = round((time.perf_counter() - started) * 1000, 1)
    return result


def _aggregate(results: list[Result], provider: str, health: dict[str, Any], selected_full: bool) -> dict[str, Any]:
    passed = sum(1 for r in results if r.passed)
    total = len(results)
    categories: dict[str, dict[str, int]] = {}
    for r in results:
        bucket = categories.setdefault(r.category, {"total": 0, "passed": 0, "completed_live": 0})
        bucket["total"] += 1
        bucket["passed"] += int(r.passed)
        if r.kind == "live" and r.passed and r.metrics.get("completed"):
            bucket["completed_live"] += 1
    live = [r for r in results if r.kind == "live"]
    live_completed = sum(1 for r in live if r.passed and r.metrics.get("completed"))
    metrics_sum = lambda key: sum(int((r.metrics or {}).get(key, 0) or 0) for r in results if r.passed)
    quote_checks = metrics_sum("quote_checks")
    quote_violations = metrics_sum("quote_violations") + sum(1 for r in results if not r.passed and "引文" in r.error)
    guard_violations = metrics_sum("guard_violations")
    budget_overruns = metrics_sum("budget_overruns")
    critical_failures = sum(1 for r in results if r.critical and not r.passed)
    errors = [r for r in results if r.error_type and r.error_type != "CheckFailed"]
    durations = sorted(r.duration_ms for r in results)
    p50 = round(statistics.median(durations), 1) if durations else 0.0
    p95 = round(durations[min(len(durations) - 1, int(len(durations) * 0.95))] if durations else 0.0, 1)
    effective_provider = str(health.get("provider_label") or health.get("provider") or "")
    real_confirmed = provider != "real" or (health.get("provider") == "deepseek" and health.get("pipeline_mode") == "adaptive")
    full = selected_full and total == len(SCENARIOS)
    checks = {
        "全部24个场景均被执行": {"expected": 24, "actual": total, "passed": total == 24},
        "全部场景通过（严格 24/24）": {"expected": "24/24", "actual": f"{passed}/{total}", "passed": full and total == 24 and passed == 24},
        "关键场景零失败": {"expected": 0, "actual": critical_failures, "passed": critical_failures == 0},
        "真实模型确认为 DeepSeek + adaptive": {"expected": "deepseek / adaptive" if provider == "real" else "stub / adaptive", "actual": f"{health.get('provider')} / {health.get('pipeline_mode')}", "passed": bool(real_confirmed)},
        "六个实时场景全部完成": {"expected": 6, "actual": live_completed, "passed": live_completed == 6},
        "引文回查零违例": {"expected": 0, "actual": quote_violations, "passed": quote_violations == 0},
        "守卫执行零违例": {"expected": 0, "actual": guard_violations, "passed": guard_violations == 0},
        "预算硬上限零越界": {"expected": 0, "actual": budget_overruns, "passed": budget_overruns == 0},
        "未捕获运行错误为零": {"expected": 0, "actual": len(errors), "passed": len(errors) == 0},
    }
    gate_passed = all(bool(item["passed"]) for item in checks.values()) and full
    return {
        "total": total, "passed": passed, "failed": total - passed, "pass_rate": round(passed / total, 4) if total else 0.0,
        "critical_failures": critical_failures, "live_completed": live_completed,
        "quote_checks": quote_checks, "quote_violations": quote_violations,
        "guard_violations": guard_violations, "budget_overruns": budget_overruns,
        "unhandled_errors": len(errors), "total_model_invocations": metrics_sum("model_invocations"),
        "categories": categories,
        "duration_ms": {"total": round(sum(r.duration_ms for r in results), 1), "p50": p50, "p95": p95},
        "gate": {"passed": gate_passed, "mode": "full" if full else "subset", "strict": True, "checks": checks, "health": health},
        "provider_requested": provider, "provider_effective": effective_provider, "model": health.get("model", ""),
    }


def _render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    gate = summary["gate"]
    verdict = "PASS ✅" if gate["passed"] else "FAIL ❌"
    lines = [
        f"# 追问 · 自适应多智能体门槛评测（{report['provider_requested']}）",
        "",
        f"- 结论：**{verdict}**",
        f"- 时间：{report['generated_at']}（Asia/Shanghai）",
        f"- 实际引擎：`{summary['provider_effective']}` · 模型 `{summary['model']}`",
        f"- 通过率：**{summary['passed']} / {summary['total']}**（{summary['pass_rate'] * 100:.1f}%），关键场景失败 {summary['critical_failures']}，实时完成 {summary['live_completed']} / 6",
        f"- 引文逐字回查：{summary['quote_checks']} 条检查 / {summary['quote_violations']} 违例 · 守卫违例 {summary['guard_violations']} · 预算越界 {summary['budget_overruns']} · 未捕获错误 {summary['unhandled_errors']}",
        f"- 耗时：合计 {summary['duration_ms']['total'] / 1000:.1f}s，单场景 p50 {summary['duration_ms']['p50'] / 1000:.2f}s，p95 {summary['duration_ms']['p95'] / 1000:.2f}s · 实时模型调用合计 {summary['total_model_invocations']} 次",
        "- 隔离性：每个场景使用独立临时 SQLite；未读写 `data/interview.db`，未打印或保存 API Key。",
        "",
        "## 门槛判定",
        "",
        "| 检查项 | 期望 | 实测 | 结果 |",
        "|---|---|---|---|",
    ]
    for name, item in gate["checks"].items():
        lines.append(f"| {name} | {item['expected']} | {item['actual']} | {'PASS' if item['passed'] else 'FAIL'} |")
    lines += ["", "> 判定规则：严格 24/24，且关键场景 0 失败、实时完成 6/6、引文/守卫/预算违例均为 0、运行引擎与请求一致。只有 `--provider real` 且本表 PASS 才满足真实模型默认切换门槛。", ""]
    lines += ["## 分类汇总", "", "| 类别 | 通过/总数 | 说明 |", "|---|---:|---|"]
    notes = {"证据核验": "引文、强度、晋级、降级与矛盾", "策略守卫": "追问/换题/升难/收束与硬预算", "故障降级": "模型故障、脏输出、跳过语义", "真实模型": "隔离环境中的真实 DeepSeek 自适应全链路"}
    for name, bucket in summary["categories"].items():
        lines.append(f"| {name} | {bucket['passed']}/{bucket['total']} | {notes.get(name, '')} |")
    lines += ["", "## 24 场景明细", "", "| ID | 类别 | 场景与关键断言 | 关键 | 结果 | 耗时 | 模型调用 |", "|---|---|---|---|---|---:|---:|"]
    for item in report["scenarios"]:
        result = "PASS" if item["passed"] else "FAIL"
        calls = item["metrics"].get("model_invocations", "—")
        title = item["title"].replace("|", "\\|")
        lines.append(f"| {item['id']} | {item['category']} | {title} | {'是' if item['critical'] else '否'} | {result} | {item['duration_ms'] / 1000:.2f}s | {calls} |")
    details = [item for item in report["scenarios"] if item["passed"] and item["metrics"].get("summary")]
    if details:
        lines += ["", "## 实测证据摘要", ""]
        for item in details:
            lines.append(f"- **{item['id']}** · {item['metrics']['summary']}")
    failed = [item for item in report["scenarios"] if not item["passed"]]
    if failed:
        lines += ["", "## 失败明细", ""]
        for item in failed:
            lines += [f"### {item['id']} · {item['title']}", "", f"- 类型：`{item['error_type']}`", "", "```text", item["error"], "```", ""]
    lines += ["", "## 复现", "", "```powershell", "cd D:\\dsh-workspace\\ai-interview-coach", ".venv\\Scripts\\python.exe -m benchmarks.adaptive_gate --provider real", "```", ""]
    return "\n".join(lines)


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provider", choices=("stub", "real"), default="stub")
    parser.add_argument("--only", action="append", default=[], help="仅运行指定 ID（子集仅供开发，不构成门槛通过）")
    parser.add_argument("--list", action="store_true", help="列出 24 个场景后退出")
    parser.add_argument("--step-timeout", type=float, default=180.0, help="实时场景单步等待秒数")
    parser.add_argument("--output-prefix", type=Path, default=ROOT / "docs" / "benchmark", help="JSON/Markdown 输出目录或文件前缀")
    args = parser.parse_args(argv)
    if args.list:
        for item in SCENARIOS:
            print(f"{item.id}\t{item.category}\t{'关键' if item.critical else '常规'}\t{item.title}")
        return 0
    wanted = set(args.only)
    selected = [s for s in SCENARIOS if not wanted or s.id in wanted]
    if wanted - {s.id for s in selected}:
        print(f"未知场景 ID：{sorted(wanted - {s.id for s in selected})}", file=sys.stderr)
        return 2
    if args.provider == "real":
        env = Settings.from_env()
        if not env.api_key:
            print("FAIL: --provider real 需要 .env 中已有的 LLM_API_KEY；未发起任何调用。", file=sys.stderr)
            return 2
    prefix = args.output_prefix
    if prefix.suffix in {".json", ".md"}:
        json_path = prefix.with_suffix(".json")
        md_path = prefix.with_suffix(".md")
    else:
        json_path = prefix / f"adaptive-gate-{args.provider}.json"
        md_path = prefix / f"adaptive-gate-{args.provider}.md"
    results: list[Result] = []
    print(f"ADAPTIVE GATE · provider={args.provider} · {len(selected)}/{len(SCENARIOS)} scenarios", flush=True)
    for index, scenario in enumerate(selected, 1):
        result = _execute(scenario, args.provider, args.step_timeout)
        results.append(result)
        mark = "PASS" if result.passed else "FAIL"
        extra = f" ({result.error_type}: {result.error[:180]})" if not result.passed else ""
        print(f"[{index:02d}/{len(selected):02d}] {mark} {scenario.id} {scenario.title} — {result.duration_ms / 1000:.2f}s{extra}", flush=True)
    # Health snapshot from a throwaway stub app is sufficient for mode/config, but real
    # runs must report the actual real health observed by live scenarios. Probe a fresh
    # isolated real client for authoritative health without creating a session.
    if args.provider == "real":
        with tempfile.TemporaryDirectory(prefix="interview-bench-health-") as tmp:
            with _real_client(Path(tmp)) as client:
                health = client.get("/api/health").json()
                health.pop("api_key", None)
    else:
        with tempfile.TemporaryDirectory(prefix="interview-bench-health-") as tmp:
            with _stub_client(Path(tmp)) as client:
                health = client.get("/api/health").json()
                health.pop("api_key", None)
    # Keep the report free of environment-specific paths while preserving health evidence.
    health.pop("db_path", None)
    aggregate = _aggregate(results, args.provider, health, selected_full=len(selected) == len(SCENARIOS))
    generated = datetime.now(BEIJING_TZ).isoformat(timespec="seconds")
    payload = {"schema_version": 1, "generated_at": generated, "provider_requested": args.provider, "model": health.get("model", ""), "selected": [s.id for s in selected], "summary": aggregate, "scenarios": [asdict(r) for r in results]}
    md = _render_markdown(payload)
    _atomic_write(json_path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    _atomic_write(md_path, md + "\n")
    print("", flush=True)
    if aggregate["gate"]["mode"] != "full":
        print(f"SUBSET · {aggregate['passed']}/{aggregate['total']} passed; not a release gate.", flush=True)
    else:
        print(f"GATE {'PASS' if aggregate['gate']['passed'] else 'FAIL'} · {aggregate['passed']}/{aggregate['total']} · live_completed={aggregate['live_completed']}/6 · quote_violations={aggregate['quote_violations']} · guard_violations={aggregate['guard_violations']} · budget_overruns={aggregate['budget_overruns']}", flush=True)
    print(f"JSON: {json_path}\nMD:   {md_path}", flush=True)
    return 0 if (aggregate["gate"]["passed"] if aggregate["gate"]["mode"] == "full" else aggregate["passed"] == aggregate["total"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
