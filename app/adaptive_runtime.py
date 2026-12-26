"""Adaptive interview runtime: LangGraph nodes, budgeted calls and fallbacks.

The LLM proposes; deterministic domain code (adaptive.py) owns the ledger,
coverage, Policy Guard and fallbacks. This module only wires those pieces into
the existing InterviewOrchestrator persistence and SSE contract.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from . import adaptive, guardrails
from .config import utc_now
from .errors import BudgetExceeded, ConflictError, LLMError, NotFoundError
from .guardrails import EvaluationFormatError
from .llm import RealLLMClient, StubLLMClient
from .prompts import (
    adaptive_analyst_messages,
    adaptive_evaluator_messages,
    adaptive_interviewer_messages,
    coach_messages,
    planner_messages,
)
from .schemas import AdaptiveEvaluatorOutput, AdaptiveProfileAnalysis, CoachReportLLM, InterviewerOutput, PlannerDecision

log = logging.getLogger("interview.adaptive")


class AdaptiveGraphState(TypedDict, total=False):
    session_id: str
    action: str
    user_message_id: int
    adaptive_phase: str
    decision: dict[str, Any]
    force_wrap: bool


def _clip(text: str, limit: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


class AdaptiveRuntime:
    def __init__(self, host: Any):
        self.host = host
        self.db = host.db
        self.settings = host.settings
        self.graph = self._build_graph()

    # ---- graph ------------------------------------------------------------
    def _build_graph(self):
        graph = StateGraph(AdaptiveGraphState)
        graph.add_node("analyst", self._node_analyst)
        graph.add_node("planner", self._node_planner)
        graph.add_node("interviewer", self._node_interviewer)
        graph.add_node("evaluate", self._node_evaluate)
        graph.add_node("skip", self._node_skip)
        graph.add_node("coach", self._node_coach)
        graph.add_conditional_edges(
            START,
            self._entry_route,
            {"analyst": "analyst", "evaluate": "evaluate", "skip": "skip", "coach": "coach"},
        )
        graph.add_edge("analyst", "planner")
        graph.add_edge("skip", "planner")
        graph.add_conditional_edges("evaluate", self._after_eval_route, {"planner": "planner", "coach": "coach"})
        graph.add_conditional_edges("planner", self._after_plan_route, {"interviewer": "interviewer", "coach": "coach"})
        graph.add_edge("interviewer", END)
        graph.add_edge("coach", END)
        return graph.compile()

    @staticmethod
    def _entry_route(state: AdaptiveGraphState) -> str:
        return {"start": "analyst", "answer": "evaluate", "skip": "skip", "finish": "coach"}.get(
            state.get("action", "start"), "coach"
        )

    @staticmethod
    def _after_eval_route(state: AdaptiveGraphState) -> str:
        # 评估阶段耗尽预算时，仍交给策略层记录一条确定性的 wrap_up 决策，
        # 不在账本里留下一个“最后一问却没人负责收束”的活动会话。
        return "planner"

    @staticmethod
    def _after_plan_route(state: AdaptiveGraphState) -> str:
        return "coach" if (state.get("decision") or {}).get("action") == "wrap_up" else "interviewer"

    # ---- persistence + budget --------------------------------------------
    def _load(self, session_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        session = self.db.get_session(session_id)
        if not session:
            raise NotFoundError("面试会话不存在。")
        payload = session.get("adaptive") or {}
        internal = payload.get("state") if isinstance(payload, dict) else None
        if not isinstance(internal, dict):
            raise ConflictError("自适应面试状态尚未初始化，请重新开始一轮练习。")
        return session, internal

    @staticmethod
    def _sync_elapsed(state: dict[str, Any]) -> None:
        budget = state.get("budget") or {}
        started = budget.get("started_ms")
        if started:
            elapsed = max(0, int(time.time() * 1000) - int(started))
            budget["elapsed_ms"] = max(int(budget.get("elapsed_ms") or 0), elapsed)

    def _save(self, session_id: str, state: dict[str, Any], **fields: Any) -> None:
        self._sync_elapsed(state)
        self.db.update_session(
            session_id,
            adaptive_json=json.dumps({"state": state}, ensure_ascii=False),
            **fields,
        )

    def _emit_adaptive(self, session_id: str, state: dict[str, Any]) -> None:
        self._sync_elapsed(state)
        self.host._emit(session_id, "adaptive.updated", {"adaptive": adaptive.public_state(state)})

    def _record_fallback(self, state: dict[str, Any], phase: str, reason: str, code: str) -> None:
        state["fallback_count"] = int(state.get("fallback_count") or 0) + 1
        state.setdefault("fallbacks", []).append({
            "phase": phase, "reason": _clip(reason, 180), "code": code, "created_at": utc_now(),
        })

    async def _call(
        self,
        state: dict[str, Any],
        *,
        session_id: str,
        agent: str,
        step: str,
        messages: list[dict[str, str]],
        response_model: type,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        budget = state["budget"]
        budget.setdefault("logical_calls", {})
        is_real = isinstance(self.host.llm, RealLLMClient)
        attempts = 0

        def before_attempt() -> None:
            nonlocal attempts
            if int(budget.get("calls") or 0) >= int(budget.get("max_calls") or 0):
                state["budget_exhausted"] = True
                raise BudgetExceeded("本场模型调用预算已用尽，系统已转入确定性收束。")
            attempts += 1
            if attempts == 1:
                budget["logical_calls"][agent] = int(budget["logical_calls"].get(agent) or 0) + 1
            else:
                budget["retries"] = int(budget.get("retries") or 0) + 1
            budget["calls"] = int(budget.get("calls") or 0) + 1
            budget["agent_calls"][agent] = int(budget["agent_calls"].get(agent) or 0) + 1
            if budget["calls"] >= int(budget.get("soft_limit") or 0) and not budget.get("soft_warned"):
                budget["soft_warned"] = True
                self.host._emit(session_id, "budget.soft_limit", {
                    "calls": budget["calls"], "soft_limit": budget.get("soft_limit"),
                    "max_calls": budget.get("max_calls"),
                })

        call_context = dict(context or {})
        if is_real:
            call_context["_budget_hook"] = before_attempt
        started = time.perf_counter()
        try:
            if not is_real:
                before_attempt()
            raw = await self.host.llm.generate(
                session_id=session_id, agent=agent, step=step, messages=messages,
                response_model=response_model, temperature=temperature, max_tokens=max_tokens,
                context=call_context,
            )
            return raw
        except BudgetExceeded:
            state["budget_exhausted"] = True
            raise
        except LLMError:
            budget["failures"] = int(budget.get("failures") or 0) + 1
            raise
        except Exception as exc:
            budget["failures"] = int(budget.get("failures") or 0) + 1
            raise LLMError("模型返回的数据不符合约定格式，本次调用已中止。") from exc
        finally:
            if attempts:
                elapsed = int((time.perf_counter() - started) * 1000)
                budget["agent_ms"][agent] = int(budget["agent_ms"].get(agent) or 0) + elapsed
                self._sync_elapsed(state)

    # ---- analyst ----------------------------------------------------------
    async def _node_analyst(self, state: AdaptiveGraphState) -> AdaptiveGraphState:
        session_id = state["session_id"]
        session = self.db.get_session(session_id)
        if not session:
            raise NotFoundError("面试会话不存在。")
        self.host._status_event(session_id, "preparing")
        self.host._emit(session_id, "agent.started", {
            "agent": "job_analyst", "label": "岗位分析 Agent",
            "task": "阅读 JD 与项目材料，形成可验证的能力地图",
        })
        started = time.perf_counter()
        internal = adaptive.initial_state(
            max_calls=self.settings.max_session_llm_calls,
            soft_limit=self.settings.soft_session_llm_calls,
        )
        internal["fallbacks"] = []
        fallback_note = ""
        try:
            raw = await self._call(
                internal, session_id=session_id, agent="job_analyst", step="analyze_job_adaptive",
                messages=adaptive_analyst_messages(session["jd_text"], session["resume_text"]),
                response_model=AdaptiveProfileAnalysis, temperature=0.2, max_tokens=1400,
                context={"jd_text": session["jd_text"], "resume_text": session["resume_text"]},
            )
            analysis = AdaptiveProfileAnalysis.model_validate(raw).model_dump()
        except (LLMError, BudgetExceeded) as exc:
            reason = str(exc) or "模型服务暂时不可用"
            analysis = AdaptiveProfileAnalysis.model_validate(
                StubLLMClient._adaptive_analyst({"jd_text": session["jd_text"], "resume_text": session["resume_text"]})
            ).model_dump()
            fallback_note = "模型本轮不可用，已使用本地确定性岗位地图继续。"
            self._record_fallback(internal, "analysis", reason, "analysis_fallback")
        internal["targets"] = adaptive.init_targets(analysis)
        internal["focus"] = {}
        adaptive.recompute_coverage(internal)
        self._save(session_id, internal, analysis_json=json.dumps(analysis, ensure_ascii=False), status="preparing", error=None)
        duration = int((time.perf_counter() - started) * 1000)
        bullets = [
            f"聚焦：{' / '.join(analysis.get('focus_areas', []))}",
            f"项目锚点：{analysis['project_anchors'][0]}",
            f"待验证：{analysis['evidence_gaps'][0]}",
            f"能力地图：{' / '.join(t['label'] for t in internal['targets'])}",
        ]
        if fallback_note:
            bullets.append(fallback_note)
        summary = f"定位「{analysis['role_title']}」，建立 {len(internal['targets'])} 个能力考察点。"
        self.db.add_agent_run(session_id, "job_analyst", "analyze_job_adaptive", "岗位分析 Agent", summary, bullets, duration)
        self.host._emit(session_id, "agent.completed", {
            "agent": "job_analyst", "label": "岗位分析 Agent", "summary": summary, "bullets": bullets,
            "duration_ms": duration, "adaptive": True, "fallback": bool(fallback_note),
        })
        self._emit_adaptive(session_id, internal)
        return {"adaptive_phase": "initial"}

    # ---- planner / policy guard ------------------------------------------
    async def _node_planner(self, state: AdaptiveGraphState) -> AdaptiveGraphState:
        session_id = state["session_id"]
        session, internal = self._load(session_id)
        phase = state.get("adaptive_phase") or "after_answer"
        messages = self.db.get_messages(session_id)
        last_user = next((m for m in reversed(messages) if m["role"] == "user" and m["kind"] in {"answer", "skip"}), None)
        turn_id = int(last_user["id"]) if last_user else 0
        is_followup = bool(last_user.get("is_followup")) if last_user else False
        ctx = adaptive.build_policy_context(
            internal, messages, phase=phase, current_turn_id=turn_id, current_is_followup=is_followup,
        )
        force_wrap = bool(state.get("force_wrap")) or bool(internal.get("budget_exhausted"))
        if force_wrap:
            ctx["force_wrap"] = True
        asked_main = int(ctx.get("asked_main") or 0)
        current_id = str(ctx.get("current_competency_id") or "")
        projected = adaptive.projected_state(internal, asked_main=asked_main, current_competency_id=current_id)
        analysis = session.get("analysis") or {}
        self.host._emit(session_id, "agent.started", {
            "agent": "planner", "label": "策略规划 Agent",
            "task": "依据证据账本与 Policy Guard 决定：追问、切换能力点或收束",
        })
        started = time.perf_counter()
        decision: dict[str, Any] | None = None
        proposal: dict[str, Any] | None = None
        if force_wrap:
            reason = "本场模型调用预算已用尽" if internal.get("budget_exhausted") else "上游评估未完成"
            decision = adaptive.fallback_decision(internal, ctx, reason=reason, error_code="budget_exhausted" if internal.get("budget_exhausted") else "forced_wrap", force_wrap=True)
            self._record_fallback(internal, "planner", reason, decision.get("error_code", "forced_wrap"))
        else:
            try:
                raw = await self._call(
                    internal, session_id=session_id, agent="planner", step="plan_next",
                    messages=planner_messages(
                        projected=projected, transcript_text=self.host._transcript(messages),
                        policy_context=ctx, role_summary=analysis.get("role_summary", ""),
                    ),
                    response_model=PlannerDecision, temperature=0.1, max_tokens=650,
                    context={"projected": projected, "policy_context": ctx},
                )
                proposal = PlannerDecision.model_validate(raw).model_dump()
            except BudgetExceeded as exc:
                decision = adaptive.fallback_decision(internal, ctx, reason=str(exc), error_code="budget_exhausted", force_wrap=True)
                self._record_fallback(internal, "planner", str(exc), "budget_exhausted")
            except LLMError as exc:
                reason = str(exc) or "策略规划模型暂时不可用"
                decision = adaptive.fallback_decision(internal, ctx, reason=reason, error_code="planner_error", force_wrap=bool(internal.get("budget_exhausted")))
                self._record_fallback(internal, "planner", reason, "planner_error")
            if proposal is not None:
                allowed, code, why = adaptive.guard_plan(proposal, internal, ctx)
                if allowed:
                    decision = dict(proposal)
                    decision.update({"id": adaptive.next_decision_id(internal), "fallback": False, "approved": True})
                else:
                    rejected_id = adaptive.next_decision_id(internal)
                    internal.setdefault("policy_violations", []).append({
                        "id": rejected_id, "proposed_action": proposal.get("action"),
                        "target_competency_id": proposal.get("target_competency_id", ""),
                        "target_gap_id": proposal.get("target_gap_id", ""), "evidence_refs": proposal.get("evidence_refs", []),
                        "reason_code": code, "reason": why, "created_at": utc_now(), "phase": phase,
                    })
                    self.host._emit(session_id, "policy.violation", {
                        "id": rejected_id, "proposed_action": proposal.get("action"), "reason_code": code, "reason": why,
                    })
                    decision = adaptive.fallback_decision(internal, ctx, reason=f"策略提案被拒绝（{why}）", error_code=code, force_wrap=bool(internal.get("budget_exhausted")))
                    self._record_fallback(internal, "planner", why, code)
        assert decision is not None
        budget = internal.get("budget") or {}
        if decision.get("action") != "wrap_up" and int(budget.get("calls") or 0) >= int(budget.get("max_calls") or 0):
            # 本次规划已经用掉最后一个允许的模型调用。不能再让面试官发起
            # 一个下一轮必然无法评估的问题；把预算边界显式记成确定性收束。
            internal["budget_exhausted"] = True
            reason = "本场模型调用预算已用尽，不再发起下一问"
            decision = adaptive.fallback_decision(
                internal, ctx, reason=reason, error_code="budget_exhausted", force_wrap=True,
            )
            self._record_fallback(internal, "planner", reason, "budget_exhausted")
        if decision.get("action") == "wrap_up" and not internal.get("claims"):
            decision["reason"] = "这轮还没有聊出具体经历，先不重复追问；可以先看每题参考答案，准备好后再练一轮。"
        decision.setdefault("id", adaptive.next_decision_id(internal))
        decision["reason"] = adaptive.public_reason(decision.get("reason", ""), internal)
        decision["approved"] = True
        decision["phase"] = phase
        decision["created_at"] = utc_now()
        action = decision["action"]
        previous_focus = dict(internal.get("focus") or {})
        if action == "wrap_up":
            main_idx = asked_main
            internal["focus"] = {"action": "wrap_up", "competency_id": "", "gap_id": "", "main_index": main_idx, "phase": phase, "updated_at": utc_now()}
        elif action == "probe_followup":
            main_idx = int(previous_focus.get("main_index") or 0)
            gap = next((p for p in internal.get("probes", []) if p["id"] == decision.get("target_gap_id")), None)
            if not gap:
                raise ConflictError("已批准的追问缺少对应证据缺口，请重新开始本轮。")
            gap["status"] = "asked"
            gap["asked_turn_id"] = None
            internal["focus"] = {
                "action": action, "competency_id": decision["target_competency_id"], "gap_id": gap["id"],
                "main_index": main_idx, "difficulty": decision.get("difficulty", "standard"), "phase": phase, "updated_at": utc_now(),
            }
        else:
            main_idx = asked_main + 1
            internal["focus"] = {
                "action": action, "competency_id": decision["target_competency_id"], "gap_id": "",
                "main_index": main_idx, "difficulty": decision.get("difficulty", "standard"), "phase": phase, "updated_at": utc_now(),
            }
        decision["main_index"] = main_idx
        internal.setdefault("decisions", []).append(dict(decision))
        target = adaptive.find_target(internal, decision.get("target_competency_id", ""))
        duration = int((time.perf_counter() - started) * 1000)
        action_label = adaptive.ACTION_LABELS.get(action, action)
        summary = f"{action_label} · {target['label'] if target else '汇总证据并复盘'}"
        bullets = [f"依据：{decision.get('reason', '')}"]
        if proposal is not None and not decision.get("fallback"):
            bullets.append("策略提案通过 Policy Guard；只提议动作，不直接改账本或出题。")
        else:
            bullets.append("本地确定性回退：模型不可用或提案被拒时按账本与上限继续。")
        if decision.get("evidence_refs"):
            bullets.append(f"证据/缺口引用：{', '.join(decision['evidence_refs'][:4])}")
        self.db.add_agent_run(session_id, "planner", "plan_next", "策略规划 Agent", summary, bullets, duration)
        self.host._emit(session_id, "agent.completed", {
            "agent": "planner", "label": "策略规划 Agent", "summary": summary, "bullets": bullets,
            "duration_ms": duration, "adaptive": True, "fallback": bool(decision.get("fallback")),
        })
        self.host._emit(session_id, "strategy.decided", {
            "id": decision.get("id"), "action": action, "action_label": action_label,
            "target_competency_id": decision.get("target_competency_id", ""),
            "target_gap_id": decision.get("target_gap_id", ""), "difficulty": decision.get("difficulty", "standard"),
            "reason": decision.get("reason", ""), "main_index": main_idx,
            "fallback": bool(decision.get("fallback")), "approved": True,
        })
        self.host._emit(session_id, "graph.decision", {
            "from": "planner", "to": "coach" if action == "wrap_up" else "interviewer",
            "reason": decision.get("reason", ""), "main_index": main_idx, "adaptive": True,
        })
        self._save(session_id, internal)
        self._emit_adaptive(session_id, internal)
        return {"decision": decision, "force_wrap": False}

    # ---- interviewer ------------------------------------------------------
    async def _node_interviewer(self, state: AdaptiveGraphState) -> AdaptiveGraphState:
        session_id = state["session_id"]
        session, internal = self._load(session_id)
        decision = state["decision"]
        action = decision["action"]
        target = adaptive.find_target(internal, decision.get("target_competency_id", ""))
        gap = next((p for p in internal.get("probes", []) if p["id"] == decision.get("target_gap_id")), None) if decision.get("target_gap_id") else None
        focus = internal.get("focus") or {}
        main_index = int(focus.get("main_index") or 1)
        is_followup = action == "probe_followup"
        stage = "followup" if is_followup else ("initial" if main_index == 1 else "next")
        mode = "followup" if is_followup else ("initial" if main_index == 1 else "next")
        messages = self.db.get_messages(session_id)
        latest_q = next((m for m in reversed(messages) if m["role"] == "assistant" and m["kind"] == "question"), None)
        latest_user = next((m for m in reversed(messages) if m["role"] == "user"), None)
        label_suffix = " · 追问" if is_followup else ""
        self.host._emit(session_id, "agent.started", {
            "agent": "interviewer", "label": "面试官 Agent" + label_suffix,
            "task": "把已批准的追问缺口变成一个具体问题" if is_followup else f"把已批准的动作变成第 {main_index} 个主问题",
        })
        started = time.perf_counter()
        call_ctx = {
            "decision": decision, "target": target, "gap": gap, "mode": mode, "main_index": main_index,
            "current_question": latest_q["content"] if latest_q else "",
            "current_answer": latest_user["content"] if latest_user else "",
        }
        fallback_note = ""
        try:
            raw = await self._call(
                internal, session_id=session_id, agent="interviewer", step="interviewer_adaptive",
                messages=adaptive_interviewer_messages(
                    analysis=session.get("analysis") or {}, decision=decision, target=target, gap=gap,
                    transcript_text=self.host._transcript(messages), main_index=main_index, mode=mode,
                    current_question=latest_q["content"] if latest_q else "",
                    current_answer=latest_user["content"] if latest_user else "",
                ),
                response_model=InterviewerOutput, temperature=0.65, max_tokens=700, context=call_ctx,
            )
            out = InterviewerOutput.model_validate(raw).model_dump()
        except (LLMError, BudgetExceeded) as exc:
            reason = str(exc) or "面试官模型暂时不可用"
            out = InterviewerOutput.model_validate(StubLLMClient._adaptive_interviewer(call_ctx)).model_dump()
            fallback_note = "模型不可用，使用本地确定性提问模板继续。"
            self._record_fallback(internal, "interviewer", reason, "interviewer_fallback")
        question = out["question"].strip()
        meta = {
            "competency": out["competency"], "probe_reason": out["probe_reason"], "stage": stage,
            "adaptive": True, "action": action, "target_competency_id": decision.get("target_competency_id", ""),
            "target_gap_id": decision.get("target_gap_id", ""), "difficulty": decision.get("difficulty", "standard"),
            "decision_id": decision.get("id", ""),
        }
        msg = self.db.add_message(
            session_id, "assistant", question, kind="question", main_index=main_index,
            is_followup=is_followup, meta=meta,
        )
        if decision.get("target_competency_id"):
            adaptive.record_question(
                internal, competency_id=decision["target_competency_id"], is_followup=is_followup,
            )
        duration = int((time.perf_counter() - started) * 1000)
        label = "面试官 Agent" + label_suffix
        bullets = [f"考察：{out['competency']}", f"意图：{out['probe_reason']}"]
        if fallback_note:
            bullets.append(fallback_note)
        trace_summary = _clip(question, 110)
        self.db.add_agent_run(session_id, "interviewer", "interviewer_adaptive", label, trace_summary, bullets, duration)
        self._save(session_id, internal, status="active", error=None)
        self.host._emit(session_id, "message.created", {
            "message_id": msg["id"], "role": "assistant", "kind": "question", "main_index": main_index,
            "is_followup": is_followup, "adaptive": True, "action": action,
        })
        self.host._emit(session_id, "agent.completed", {
            "agent": "interviewer", "label": label, "summary": trace_summary, "bullets": bullets,
            "duration_ms": duration, "adaptive": True, "fallback": bool(fallback_note),
        })
        self._emit_adaptive(session_id, internal)
        self.host._status_event(session_id, "active")
        return {}

    # ---- evaluator + evidence ledger -------------------------------------
    async def _node_evaluate(self, state: AdaptiveGraphState) -> AdaptiveGraphState:
        session_id = state["session_id"]
        session, internal = self._load(session_id)
        messages = self.db.get_messages(session_id)
        user_msg = self.db.get_message(int(state.get("user_message_id") or 0)) if state.get("user_message_id") else None
        if not user_msg or user_msg["session_id"] != session_id:
            user_msg = next((m for m in reversed(messages) if m["role"] == "user"), None)
        if not user_msg:
            raise ConflictError("找不到待评估的回答。")
        main_index = int(user_msg["main_index"])
        is_followup = bool(user_msg["is_followup"])
        q_msg = next((
            m for m in reversed(messages)
            if m["role"] == "assistant" and m["kind"] == "question" and m["main_index"] == main_index
            and (m["is_followup"] == is_followup if is_followup else True)
        ), None)
        if not q_msg:
            q_msg = next(m for m in reversed(messages) if m["role"] == "assistant" and m["kind"] == "question")
        analysis = session.get("analysis") or {}
        focus = internal.get("focus") or {}
        competency_id = str(focus.get("competency_id") or "")
        target = adaptive.find_target(internal, competency_id)
        if not target:
            raise ConflictError("当前考察的能力点缺失，无法评估回答。")
        self.host._status_event(session_id, "evaluating")
        self.host._emit(session_id, "message.created", {
            "message_id": user_msg["id"], "role": "user", "kind": user_msg["kind"],
            "main_index": main_index, "is_followup": is_followup, "adaptive": True,
        })
        self.host._emit(session_id, "agent.started", {
            "agent": "evaluator", "label": "评估 Agent", "adaptive": True,
            "task": f"按四维评估能力点「{target['label']}」的回答，并只记录可逐字核验的证据",
        })
        started = time.perf_counter()
        answer_quality = guardrails.classify_answer(user_msg["content"])
        if answer_quality == "substantive":
            try:
                raw = await self._call(
                    internal, session_id=session_id, agent="evaluator", step="evaluate_answer_adaptive",
                    messages=adaptive_evaluator_messages(
                        analysis=analysis, ledger=adaptive.ledger_summary(internal), current_target=target,
                        question=q_msg["content"], answer=user_msg["content"], is_followup=is_followup,
                        main_index=main_index,
                        thread_context=self.host._thread_context(messages, user_msg["id"], main_index),
                    ),
                    response_model=AdaptiveEvaluatorOutput, temperature=0.1, max_tokens=1500,
                    context={"answer": user_msg["content"], "is_followup": is_followup, "main_index": main_index, "competency_id": competency_id},
                )
                sanitized = guardrails.sanitize_adaptive_evaluation(raw, user_msg["content"])
            except (BudgetExceeded, LLMError, EvaluationFormatError) as exc:
                if isinstance(exc, BudgetExceeded):
                    reason = "本场模型调用预算已用尽，本轮评估未完成。"
                elif isinstance(exc, LLMError):
                    reason = str(exc) or "模型服务暂时不可用，本轮未评分。"
                else:
                    reason = "评估返回结构不符合约定，本轮未评分。"
                payload = guardrails.failed_evaluation_payload(reason)
                self.db.add_evaluation(session_id, user_msg["id"], q_msg["id"], main_index, is_followup, False, payload, False)
                internal.setdefault("evaluation_failures", []).append({
                    "turn_id": int(user_msg["id"]), "main_index": main_index, "competency_id": competency_id,
                    "reason": reason, "created_at": utc_now(),
                })
                duration = int((time.perf_counter() - started) * 1000)
                summary = "本轮评估未完成，不写入证据账本、不计分。"
                bullets = [reason, "候选人回答已保留；不会把评估失败当作低分证据或虚构结论。"]
                self.db.add_agent_run(session_id, "evaluator", "evaluate_answer_adaptive", "评估 Agent · 未完成", summary, bullets, duration)
                forced = bool(internal.get("budget_exhausted"))
                self._save(session_id, internal)
                self.host._emit(session_id, "evaluation.failed", {"main_index": main_index, "is_followup": is_followup, "reason": reason, "adaptive": True})
                self.host._emit(session_id, "agent.completed", {
                    "agent": "evaluator", "label": "评估 Agent · 未完成", "summary": summary, "bullets": bullets,
                    "duration_ms": duration, "adaptive": True, "fallback": True,
                })
                self.host._emit(session_id, "graph.decision", {
                    "from": "evaluator", "to": "planner",
                    "reason": "预算用尽，交由策略层做确定性收束。" if forced else "评估失败，不写入证据；跳过本题证据并继续推进其他能力点。",
                    "main_index": main_index, "adaptive": True,
                })
                self._emit_adaptive(session_id, internal)
                return {"adaptive_phase": "after_failure", "force_wrap": forced}
        else:
            # Filler, "I don't know" and bare boundary statements are not evidence
            # and should not spend an evaluator call or receive a low score.
            sanitized = guardrails.non_substantive_evaluation_payload(
                user_msg["content"], boundary_only=answer_quality == "boundary",
            )
        if is_followup:
            for probe in internal.get("probes", []):
                if probe.get("status") == "asked" and probe.get("competency_id") == competency_id and probe.get("asked_turn_id") in {None, 0, int(user_msg["id"])}:
                    probe["asked_turn_id"] = int(user_msg["id"])
        merged = adaptive.merge_evaluation(
            internal, sanitized, turn_id=int(user_msg["id"]), main_index=main_index,
            is_followup=is_followup, competency_id=competency_id, top_gap=sanitized["top_gap"],
        )
        record = self.db.add_evaluation(
            session_id, user_msg["id"], q_msg["id"], main_index, is_followup, False, sanitized, False,
        )
        duration = int((time.perf_counter() - started) * 1000)
        accepted = merged.get("accepted_claims") or []
        new_probes = merged.get("new_probes") or []
        discarded = int(merged.get("discarded_claims") or 0)
        if sanitized.get("non_substantive"):
            summary = "这次回应还没有展开具体做法：不打低分、不当成短板，也不追加追问。"
        else:
            summary = f"写入 {len(accepted)} 条可核验证据，识别 {len(new_probes)} 个具体缺口。"
        bullets = [f"最需改进：{sanitized['top_gap']}"]
        if sanitized.get("non_substantive"):
            bullets.append("暂未展开具体做法：四维不计分，不生成可追问线索；先看通用参考答法。")
        if discarded:
            bullets.append(f"丢弃 {discarded} 条无法在本次回答中逐字核对的声明或引用。")
        if merged.get("new_contradictions"):
            bullets.append(f"标记 {len(merged['new_contradictions'])} 处待澄清矛盾。")
        coverage = internal.get("coverage_summary") or {}
        bullets.append(f"能力覆盖：相对充分 {coverage.get('sufficient', 0)} / 证据偏薄 {coverage.get('thin', 0)} / 未触及 {coverage.get('unseen', 0)}")
        self.db.add_agent_run(session_id, "evaluator", "evaluate_answer_adaptive", "评估 Agent", summary, bullets, duration)
        self._save(session_id, internal)
        self.host._emit(session_id, "evaluation.recorded", {
            "main_index": main_index, "is_followup": is_followup, "needs_followup": False, "followup_focus": "",
            "top_gap": sanitized["top_gap"], "missing_evidence": [],
            "answer_summary": sanitized.get("answer_summary", ""), "adaptive": True,
            "accepted_claims": len(accepted), "discarded_claims": discarded, "new_probes": len(new_probes),
            "coverage_summary": coverage,
        })
        self.host._emit(session_id, "agent.completed", {
            "agent": "evaluator", "label": "评估 Agent", "summary": summary, "bullets": bullets,
            "duration_ms": duration, "adaptive": True, "fallback": False,
        })
        self._emit_adaptive(session_id, internal)
        return {"adaptive_phase": "after_answer", "force_wrap": False}

    async def _node_skip(self, state: AdaptiveGraphState) -> AdaptiveGraphState:
        session_id = state["session_id"]
        session, internal = self._load(session_id)
        messages = self.db.get_messages(session_id)
        user_msg = next((m for m in reversed(messages) if m["role"] == "user"), None)
        if not user_msg:
            raise ConflictError("找不到跳过记录。")
        main_index = int(user_msg["main_index"])
        is_followup = bool(user_msg["is_followup"])
        focus = internal.get("focus") or {}
        if is_followup:
            for probe in internal.get("probes", []):
                if probe.get("status") == "asked" and probe.get("competency_id") == focus.get("competency_id"):
                    probe["status"] = "skipped"
                    probe["resolution"] = "followup_skipped"
        if focus.get("competency_id"):
            adaptive.record_skip(internal, competency_id=focus["competency_id"], is_followup=is_followup)
        payload = guardrails.skipped_evaluation_payload()
        self.db.add_evaluation(session_id, user_msg["id"], None, main_index, is_followup, True, payload, False)
        self.host._emit(session_id, "message.created", {
            "message_id": user_msg["id"], "role": "user", "kind": "skip", "main_index": main_index, "is_followup": is_followup, "adaptive": True,
        })
        self.host._emit(session_id, "evaluation.skipped", {"main_index": main_index, "is_followup": is_followup, "adaptive": True})
        self.host._emit(session_id, "graph.decision", {
            "from": "skip", "to": "planner", "reason": "候选人选择跳过本题；不生成证据，继续按策略推进其他能力点或收束。",
            "main_index": main_index, "adaptive": True,
        })
        self._save(session_id, internal, status="evaluating", error=None)
        self._emit_adaptive(session_id, internal)
        return {"adaptive_phase": "after_skip"}

    # ---- adaptive report --------------------------------------------------
    async def _node_coach(self, state: AdaptiveGraphState) -> AdaptiveGraphState:
        session_id = state["session_id"]
        session, internal = self._load(session_id)
        self._save(session_id, internal, status="synthesizing", error=None)
        self.host._status_event(session_id, "synthesizing")
        self.host._emit(session_id, "agent.started", {
            "agent": "coach", "label": "复盘教练 Agent", "adaptive": True,
            "task": "汇总逐题评分、能力覆盖账本与原文证据，生成可执行的改进报告",
        })
        started = time.perf_counter()
        messages = self.db.get_messages(session_id)
        all_evaluations = self.db.get_evaluations(session_id)
        valid_evaluations = [e for e in all_evaluations if not e["payload"].get("evaluation_failed")]
        analysis = session.get("analysis") or {}
        mains = self.host._group_mains(messages, valid_evaluations)
        evaluations_compact = [
            {
                "main_index": e["main_index"], "is_followup": e["is_followup"], "skipped": e["skipped"],
                "needs_followup": e["needs_followup"], "top_gap": e["payload"].get("top_gap", ""),
                "answer_summary": e["payload"].get("answer_summary", ""),
                "dimensions": e["payload"].get("dimensions", []),
                "non_substantive": bool(e["payload"].get("non_substantive")),
                "boundary_only": bool(e["payload"].get("boundary_only")),
                "evaluation_failed": bool(e["payload"].get("evaluation_failed")),
            }
            for e in valid_evaluations
        ]
        scored_turns = [
            e for e in valid_evaluations
            if not e["skipped"] and not e["payload"].get("non_substantive")
            and not e["payload"].get("evaluation_failed")
            and any(isinstance(d.get("score"), (int, float)) for d in e["payload"].get("dimensions", []))
        ]
        fallback_note = ""
        raw: dict[str, Any]
        if not scored_turns:
            raw = StubLLMClient._coach({"mains": mains})
            fallback_note = "本轮没有形成可评分回答，复盘只保留回答原话、必要的边界说明与通用参考答法。"
        elif internal.get("budget_exhausted"):
            raw = StubLLMClient._coach({"mains": mains})
            fallback_note = "模型预算已用尽，复盘使用本地确定性模板；证据、覆盖与上限仍来自账本。"
            self._record_fallback(internal, "report", "模型预算已用尽", "budget_exhausted")
        else:
            try:
                raw = await self._call(
                    internal, session_id=session_id, agent="coach", step="coach_report_adaptive",
                    messages=coach_messages(
                        analysis=analysis, transcript_text=self.host._transcript(messages),
                        evaluations_compact=evaluations_compact, is_partial=bool(session["early_end"]),
                    ),
                    response_model=CoachReportLLM, temperature=0.3, max_tokens=3200, context={"mains": mains},
                )
                raw = CoachReportLLM.model_validate(raw).model_dump()
            except (LLMError, BudgetExceeded) as exc:
                raw = StubLLMClient._coach({"mains": mains})
                fallback_note = "复盘模型不可用，报告使用本地确定性模板；评分只来自有效评估。"
                self._record_fallback(internal, "report", str(exc) or "复盘模型不可用", "coach_fallback")
        report = self.host._assemble_report(session, messages, valid_evaluations, raw, mains)
        self._sync_elapsed(internal)
        failures = internal.get("evaluation_failures") or []
        report["pipeline_mode"] = "adaptive"
        report["is_partial"] = bool(report.get("is_partial") or internal.get("budget_exhausted"))
        report["stats"]["evaluation_failures"] = len(failures)
        report["stats"]["fallback_count"] = int(internal.get("fallback_count") or 0)
        report["stats"]["policy_rejections"] = len(internal.get("policy_violations") or [])
        report["strategy"] = adaptive.strategy_review(internal)
        report["ledger"] = adaptive.ledger_summary(internal)
        report["budget"] = adaptive.budget_snapshot(internal)
        internal["completed"] = True
        self._save(
            session_id, internal, status="completed", error=None,
            report_json=json.dumps(report, ensure_ascii=False),
        )
        duration = int((time.perf_counter() - started) * 1000)
        bullets = [
            f"综合表现：{report['overall']['band_label']}",
            f"基于 {report['stats']['answered_turns']} 次有效作答与 {report['stats']['main_questions']} 道主问题",
            f"面试路径：完成 {len(internal.get('decisions', []))} 次提问安排；{len(failures)} 次回答暂未完成分析、未计入评分。",
            "表达建议只沿用回答里出现过的事实与数字，没有补写未提到的指标。",
        ]
        if fallback_note:
            bullets.append(fallback_note)
        summary = f"已生成复盘：{len(report['dimensions'])} 个维度、{len(report['questions'])} 道题；附提问路径与能力覆盖。"
        self.db.add_agent_run(session_id, "coach", "coach_report_adaptive", "复盘教练 Agent", summary, bullets, duration)
        self.host._emit(session_id, "agent.completed", {
            "agent": "coach", "label": "复盘教练 Agent", "summary": summary, "bullets": bullets,
            "duration_ms": duration, "adaptive": True, "fallback": bool(fallback_note),
        })
        self._emit_adaptive(session_id, internal)
        self.host._emit(session_id, "report.ready", {"session_id": session_id, "adaptive": True})
        self.host._status_event(session_id, "completed")
        return {}
