"""LangGraph multi-agent orchestrator, SSE event pump and report assembly."""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import Any, AsyncIterator, TypedDict

from langgraph.graph import END, START, StateGraph

from . import adaptive, guardrails, reference_answers
from .adaptive_runtime import AdaptiveRuntime
from .config import Settings, TERMINAL_STATUSES, utc_now
from .db import Database
from .errors import CoachError, ConflictError, LLMError, NotFoundError
from .llm import LLMClient, RealLLMClient, StubLLMClient
from .prompts import (
    analyst_messages,
    coach_messages,
    evaluator_messages,
    interviewer_messages,
)
from .schemas import (
    CoachReportLLM,
    DIMENSION_KEYS,
    DIMENSION_META,
    EvaluatorOutput,
    InterviewerOutput,
    ProfileAnalysis,
)

log = logging.getLogger("interview.orchestrator")
MAX_MAIN_QUESTIONS = 5

STATUS_LABELS = {
    "preparing": "分析岗位与材料",
    "active": "等待你的回答",
    "evaluating": "评估并准备下一问",
    "synthesizing": "整理复盘报告",
    "completed": "复盘已生成",
    "failed": "本轮中断",
}


class InterviewState(TypedDict, total=False):
    session_id: str
    action: str
    stage: str
    main_index: int
    next_main_index: int
    user_message_id: int
    assistant_message_id: int
    evaluation: dict[str, Any]
    analysis: dict[str, Any]


def _clip(text: str, limit: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _j(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


class InterviewOrchestrator:
    def __init__(self, settings: Settings, db: Database | None = None, llm: LLMClient | None = None):
        self.settings = settings
        self.db = db or Database(settings.db_path)
        if llm is not None:
            self.llm = llm
        elif settings.use_real:
            self.llm = RealLLMClient(settings, self.db)
        else:
            self.llm = StubLLMClient()
        self._listeners: dict[str, set[asyncio.Queue[str]]] = {}
        self.graph = self._build_graph()
        self.adaptive_graph = AdaptiveRuntime(self).graph

    @property
    def provider_name(self) -> str:
        return "deepseek" if isinstance(self.llm, RealLLMClient) else "stub"

    @property
    def provider_label(self) -> str:
        if isinstance(self.llm, RealLLMClient):
            return f"DeepSeek · {self.settings.model}"
        return "离线规则模型 · Stub"

    def _build_graph(self):
        """Compile the real LangGraph state machine used for every turn."""
        graph = StateGraph(InterviewState)
        graph.add_node("analyst", self._node_analyst)
        graph.add_node("interviewer", self._node_interviewer)
        graph.add_node("evaluate", self._node_evaluate)
        graph.add_node("skip", self._node_skip)
        graph.add_node("coach", self._node_coach)
        graph.add_conditional_edges(
            START,
            self._entry_route,
            {"analyst": "analyst", "evaluate": "evaluate", "skip": "skip", "coach": "coach"},
        )
        graph.add_edge("analyst", "interviewer")
        graph.add_conditional_edges(
            "evaluate",
            self._after_eval_route,
            {"followup": "interviewer", "next": "interviewer", "coach": "coach"},
        )
        graph.add_conditional_edges(
            "skip",
            self._after_eval_route,
            {"followup": "interviewer", "next": "interviewer", "coach": "coach"},
        )
        graph.add_edge("interviewer", END)
        graph.add_edge("coach", END)
        return graph.compile()

    @staticmethod
    def _entry_route(state: InterviewState) -> str:
        action = state.get("action", "start")
        return {"start": "analyst", "answer": "evaluate", "skip": "skip", "finish": "coach"}.get(action, "coach")

    @staticmethod
    def _after_eval_route(state: InterviewState) -> str:
        return state.get("stage", "coach")

    # ---- event fan-out ----------------------------------------------------
    def _emit(self, session_id: str, type_: str, payload: dict[str, Any]) -> None:
        event = self.db.add_event(session_id, type_, payload)
        for queue in list(self._listeners.get(session_id, ())):
            try:
                queue.put_nowait("wake")
            except asyncio.QueueFull:
                pass
        return event

    def _status_event(self, session_id: str, status: str, **extra: Any) -> None:
        self._emit(session_id, "session.status", {"status": status, "label": STATUS_LABELS.get(status, status), **extra})

    def recover_interrupted_sessions(self) -> list[str]:
        """Release sessions whose in-process background task died with the server.

        Their partial conversation is preserved and they become read-only/deletable,
        instead of showing a busy spinner forever. The app is single-process and
        single-DB by design, so any busy row at startup has no live worker.
        """
        message = "服务上次关闭或重启时，本轮处理尚未完成，已中断。已有对话已保留；请回到准备台重新开始一轮练习。"
        recovered = self.db.fail_busy_sessions(message)
        for session_id in recovered:
            log.warning("marked interrupted session %s as failed", session_id)
            self._status_event(session_id, "failed", error=message)
            self._emit(session_id, "session.failed", {"message": message})
        return recovered

    def subscribe(self, session_id: str) -> asyncio.Queue[str]:
        queue: asyncio.Queue[str] = asyncio.Queue(maxsize=50)
        self._listeners.setdefault(session_id, set()).add(queue)
        return queue

    def unsubscribe(self, session_id: str, queue: asyncio.Queue[str]) -> None:
        listeners = self._listeners.get(session_id)
        if listeners:
            listeners.discard(queue)
            if not listeners:
                self._listeners.pop(session_id, None)

    async def stream_events(
        self, session_id: str, last_id: int, is_disconnected: Any | None = None
    ) -> AsyncIterator[str]:
        session = self.db.get_session(session_id)
        if not session:
            raise NotFoundError("面试会话不存在。")
        queue = self.subscribe(session_id)
        try:
            while True:
                events = self.db.get_events_since(session_id, last_id)
                for event in events:
                    last_id = event["id"]
                    data = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
                    yield f"id: {last_id}\ndata: {data}\n\n"
                # A full page may be followed by more events (or the terminal one).
                # Drain it immediately instead of sleeping on a wake that may never come.
                if len(events) >= 200:
                    continue
                session = self.db.get_session(session_id)
                if not session:
                    break
                if session["status"] in TERMINAL_STATUSES and not self.db.get_events_since(session_id, last_id, 1):
                    break
                if is_disconnected is not None and await is_disconnected():
                    break
                try:
                    await asyncio.wait_for(queue.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            self.unsubscribe(session_id, queue)

    # ---- graph entry + failure boundary ----------------------------------
    async def run_graph(
        self, session_id: str, action: str, *, user_message_id: int | None = None
    ) -> None:
        try:
            session = self.db.get_session(session_id)
            active_graph = self.adaptive_graph if session and session.get("pipeline_mode") == "adaptive" else self.graph
            await active_graph.ainvoke({
                "session_id": session_id,
                "action": action,
                "user_message_id": user_message_id or 0,
            })
        except Exception as exc:  # every background failure must become a visible session state
            log.exception("interview graph failed for %s action=%s", session_id, action)
            message = str(exc) if isinstance(exc, CoachError) else "本轮处理出现内部错误，请重新开始一轮练习。"
            self._fail_session(session_id, message)

    def _fail_session(self, session_id: str, message: str) -> None:
        try:
            session = self.db.get_session(session_id)
            if not session:
                return
            self.db.update_session(session_id, status="failed", error=message)
            self._status_event(session_id, "failed", error=message)
            self._emit(session_id, "session.failed", {"message": message})
        except Exception:
            log.exception("failed to persist session failure")

    # ---- helpers ----------------------------------------------------------
    def _transcript(self, messages: list[dict[str, Any]]) -> str:
        lines = []
        for msg in messages:
            if msg["kind"] not in {"question", "answer", "skip"}:
                continue
            if msg["role"] == "assistant":
                prefix = f"[第{msg['main_index']}题{'·追问' if msg['is_followup'] else ''}] 面试官"
            else:
                prefix = "候选人"
            lines.append(f"{prefix}：{msg['content']}")
        return "\n".join(lines)

    def _thread_context(self, messages: list[dict[str, Any]], current_user_id: int, main_index: int) -> str:
        parts = []
        for msg in messages:
            if msg["id"] >= current_user_id:
                break
            if msg.get("main_index") == main_index and msg["kind"] in {"question", "answer", "skip"}:
                role = "面试官" if msg["role"] == "assistant" else "候选人"
                parts.append(f"{role}：{msg['content']}")
        return "\n".join(parts)

    def _public_evaluation(self, record: dict[str, Any]) -> dict[str, Any]:
        payload = record["payload"]
        return {
            "needs_followup": bool(record["needs_followup"]),
            "followup_focus": payload.get("followup_focus", ""),
            "top_gap": payload.get("top_gap", ""),
            "answer_summary": payload.get("answer_summary", ""),
            "next_focus": payload.get("next_focus", ""),
            "skipped": bool(record["skipped"]),
        }

    async def _call(
        self,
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
        return await self.llm.generate(
            session_id=session_id,
            agent=agent,
            step=step,
            messages=messages,
            response_model=response_model,
            temperature=temperature,
            max_tokens=max_tokens,
            context=context,
        )

    # ---- nodes ------------------------------------------------------------
    async def _node_analyst(self, state: InterviewState) -> InterviewState:
        session_id = state["session_id"]
        session = self.db.get_session(session_id)
        if not session:
            raise NotFoundError("面试会话不存在。")
        self._status_event(session_id, "preparing")
        self._emit(session_id, "agent.started", {
            "agent": "job_analyst", "label": "岗位分析 Agent", "task": "阅读 JD 与项目材料，建立能力地图与证据缺口",
        })
        started = time.perf_counter()
        raw = await self._call(
            session_id=session_id,
            agent="job_analyst",
            step="analyze_job",
            messages=analyst_messages(session["jd_text"], session["resume_text"]),
            response_model=ProfileAnalysis,
            temperature=0.2,
            max_tokens=1200,
            context={"jd_text": session["jd_text"], "resume_text": session["resume_text"]},
        )
        analysis = ProfileAnalysis.model_validate(raw).model_dump()
        self.db.update_session(session_id, analysis_json=_j(analysis), status="preparing", error=None)
        duration = int((time.perf_counter() - started) * 1000)
        bullets = [
            f"聚焦：{' / '.join(analysis['focus_areas'])}",
            f"项目锚点：{analysis['project_anchors'][0]}",
            f"待验证：{analysis['evidence_gaps'][0]}",
        ]
        summary = f"定位「{analysis['role_title']}」，提取 {len(analysis['focus_areas'])} 个本轮优先考察点。"
        self.db.add_agent_run(session_id, "job_analyst", "analyze_job", "岗位分析 Agent", summary, bullets, duration)
        self._emit(session_id, "agent.completed", {
            "agent": "job_analyst", "label": "岗位分析 Agent", "summary": summary, "bullets": bullets, "duration_ms": duration,
        })
        return {"analysis": analysis, "stage": "initial"}

    async def _node_interviewer(self, state: InterviewState) -> InterviewState:
        session_id = state["session_id"]
        stage = state.get("stage", "initial")
        session = self.db.get_session(session_id)
        if not session or not session.get("analysis"):
            raise CoachError("岗位分析尚未完成，无法生成问题。")
        analysis = session["analysis"]
        messages = self.db.get_messages(session_id)
        latest_q = next((m for m in reversed(messages) if m["role"] == "assistant" and m["kind"] == "question"), None)
        latest_user = next((m for m in reversed(messages) if m["role"] == "user"), None)
        if stage == "initial":
            main_index, mode, is_followup = 1, "initial", False
        elif stage == "followup":
            main_index, mode, is_followup = int(state.get("main_index") or latest_q["main_index"]), "followup", True
        else:
            main_index, mode, is_followup = int(state.get("next_main_index") or ((latest_q["main_index"] if latest_q else 0) + 1)), "next_main", False
            if main_index > MAX_MAIN_QUESTIONS:
                raise CoachError("主问题数量超出上限，应进入复盘。")
            stage = "next"
        label_suffix = " · 追问" if stage == "followup" else ""
        self._emit(session_id, "agent.started", {
            "agent": "interviewer", "label": "面试官 Agent" + label_suffix,
            "task": "针对评估指出的一个证据缺口追问" if stage == "followup" else f"准备第 {main_index} 个主问题",
        })
        started = time.perf_counter()
        evaluation = state.get("evaluation") if stage in {"followup", "next"} else None
        raw = await self._call(
            session_id=session_id,
            agent="interviewer",
            step={"initial": "interviewer_initial", "followup": "interviewer_followup", "next": "interviewer_next"}[stage],
            messages=interviewer_messages(
                analysis,
                self._transcript(messages),
                main_index=main_index,
                mode=mode,
                evaluation=evaluation,
                current_question=latest_q["content"] if latest_q else "",
                current_answer=latest_user["content"] if latest_user else "",
            ),
            response_model=InterviewerOutput,
            temperature=0.65,
            max_tokens=700,
            context={
                "main_index": main_index,
                "followup_focus": (evaluation or {}).get("followup_focus", ""),
            },
        )
        out = InterviewerOutput.model_validate(raw).model_dump()
        question = out["question"].strip()
        msg = self.db.add_message(
            session_id,
            "assistant",
            question,
            kind="question",
            main_index=main_index,
            is_followup=is_followup,
            meta={"competency": out["competency"], "probe_reason": out["probe_reason"], "stage": stage},
        )
        self.db.update_session(session_id, status="active", error=None)
        duration = int((time.perf_counter() - started) * 1000)
        label = "面试官 Agent" + label_suffix
        bullets = [f"考察：{out['competency']}", f"意图：{out['probe_reason']}"]
        trace_summary = _clip(question, 110)
        self.db.add_agent_run(session_id, "interviewer", "interviewer_" + stage, label, trace_summary, bullets, duration)
        self._emit(session_id, "message.created", {"message_id": msg["id"], "role": "assistant", "kind": "question", "main_index": main_index, "is_followup": is_followup})
        self._emit(session_id, "agent.completed", {"agent": "interviewer", "label": label, "summary": trace_summary, "bullets": bullets, "duration_ms": duration})
        self._status_event(session_id, "active")
        return {"stage": "done"}

    def _route_after(self, main_index: int, is_followup: bool, needs_followup: bool) -> tuple[str, int | None]:
        if needs_followup and not is_followup:
            return "followup", None
        if main_index < MAX_MAIN_QUESTIONS:
            return "next", main_index + 1
        return "coach", None

    async def _node_evaluate(self, state: InterviewState) -> InterviewState:
        session_id = state["session_id"]
        messages = self.db.get_messages(session_id)
        user_msg = self.db.get_message(int(state.get("user_message_id") or 0)) if state.get("user_message_id") else None
        if not user_msg or user_msg["session_id"] != session_id:
            user_msg = next((m for m in reversed(messages) if m["role"] == "user"), None)
        if not user_msg:
            raise ConflictError("找不到待评估的回答。")
        main_index = int(user_msg["main_index"])
        is_followup = bool(user_msg["is_followup"])
        q_msg = next(
            (
                m for m in reversed(messages)
                if m["role"] == "assistant" and m["kind"] == "question" and m["main_index"] == main_index
                and (m["is_followup"] == is_followup if is_followup else True)
            ),
            None,
        )
        if not q_msg:
            q_msg = next(m for m in reversed(messages) if m["role"] == "assistant" and m["kind"] == "question")
        session = self.db.get_session(session_id)
        if not session or not session.get("analysis"):
            raise CoachError("缺少岗位分析上下文。")
        self._status_event(session_id, "evaluating")
        self._emit(session_id, "message.created", {
            "message_id": user_msg["id"], "role": "user", "kind": user_msg["kind"], "main_index": main_index, "is_followup": is_followup,
        })
        self._emit(session_id, "agent.started", {
            "agent": "evaluator", "label": "评估 Agent", "task": f"按四维 Rubric 评估第 {main_index} 题的回答，并判断是否需要追问",
        })
        started = time.perf_counter()
        answer_quality = guardrails.classify_answer(user_msg["content"])
        if answer_quality == "substantive":
            raw = await self._call(
                session_id=session_id,
                agent="evaluator",
                step="evaluate_answer",
                messages=evaluator_messages(
                    analysis=session["analysis"],
                    question=q_msg["content"],
                    answer=user_msg["content"],
                    is_followup=is_followup,
                    main_index=main_index,
                    thread_context=self._thread_context(messages, user_msg["id"], main_index),
                ),
                response_model=EvaluatorOutput,
                temperature=0.1,
                max_tokens=1500,
                context={"answer": user_msg["content"], "is_followup": is_followup, "main_index": main_index},
            )
            sanitized = guardrails.sanitize_evaluator_output(raw, user_msg["content"])
        else:
            sanitized = guardrails.non_substantive_evaluation_payload(
                user_msg["content"], boundary_only=answer_quality == "boundary",
            )
        if is_followup:
            sanitized["needs_followup"] = False
            sanitized["followup_focus"] = ""
        needs = bool(sanitized["needs_followup"])
        record = self.db.add_evaluation(
            session_id, user_msg["id"], q_msg["id"], main_index, is_followup, False, sanitized, needs
        )
        duration = int((time.perf_counter() - started) * 1000)
        public = self._public_evaluation(record)
        stage, next_idx = self._route_after(main_index, is_followup, needs)
        missing = [DIMENSION_META[d["dimension"]]["short"] for d in sanitized["dimensions"] if not d.get("evidence_verified")]
        if stage == "followup":
            summary = f"建议追问：{sanitized['followup_focus'] or '继续验证证据'}"
            decision_reason = sanitized["followup_focus"] or sanitized["top_gap"]
        elif stage == "next":
            summary = "已记录本题评估，准备切换下一主问题。"
            decision_reason = "本题已获得回应，不需要继续追问。"
        else:
            summary = "关键维度已评估，准备生成复盘。"
            decision_reason = "主问题与追问额度已用完。"
        bullets = [f"最需改进：{sanitized['top_gap']}"]
        if missing:
            bullets.append(f"未提供可核对原话的维度：{' / '.join(missing)}")
        bullets.append("具体分数与证据在结束前隐藏，结束后写入复盘。")
        self.db.add_agent_run(session_id, "evaluator", "evaluate_answer", "评估 Agent", summary, bullets, duration)
        self._emit(session_id, "evaluation.recorded", {
            "main_index": main_index, "is_followup": is_followup, "needs_followup": needs,
            "followup_focus": sanitized["followup_focus"] if needs else "",
            "top_gap": sanitized["top_gap"], "missing_evidence": missing,
        })
        self._emit(session_id, "agent.completed", {
            "agent": "evaluator", "label": "评估 Agent", "summary": summary, "bullets": bullets, "duration_ms": duration,
        })
        self._emit(session_id, "graph.decision", {
            "from": "evaluator", "to": stage, "reason": decision_reason, "main_index": main_index,
        })
        return {
            "stage": stage,
            "main_index": main_index,
            "next_main_index": next_idx or 0,
            "evaluation": public,
        }

    async def _node_skip(self, state: InterviewState) -> InterviewState:
        session_id = state["session_id"]
        messages = self.db.get_messages(session_id)
        user_msg = next((m for m in reversed(messages) if m["role"] == "user"), None)
        if not user_msg:
            raise ConflictError("找不到跳过记录。")
        main_index = int(user_msg["main_index"])
        is_followup = bool(user_msg["is_followup"])
        payload = guardrails.skipped_evaluation_payload()
        record = self.db.add_evaluation(session_id, user_msg["id"], None, main_index, is_followup, True, payload, False)
        public = self._public_evaluation(record)
        stage, next_idx = self._route_after(main_index, is_followup, False)
        self._emit(session_id, "message.created", {
            "message_id": user_msg["id"], "role": "user", "kind": "skip", "main_index": main_index, "is_followup": is_followup,
        })
        self._emit(session_id, "evaluation.skipped", {"main_index": main_index, "is_followup": is_followup})
        self._emit(session_id, "graph.decision", {
            "from": "skip", "to": stage, "reason": "候选人选择跳过本题，不触发追问。", "main_index": main_index,
        })
        return {
            "stage": stage,
            "main_index": main_index,
            "next_main_index": next_idx or 0,
            "evaluation": public,
        }

    def _group_mains(self, messages: list[dict[str, Any]], evaluations: list[dict[str, Any]]) -> list[dict[str, Any]]:
        mains: list[dict[str, Any]] = []
        seen: set[int] = set()
        for msg in messages:
            if msg["role"] == "assistant" and msg["kind"] == "question" and not msg["is_followup"]:
                idx = int(msg["main_index"])
                if idx in seen:
                    continue
                seen.add(idx)
                answers = [
                    m["content"] for m in messages
                    if m["role"] == "user" and m["kind"] == "answer" and int(m["main_index"] or 0) == idx
                ]
                skipped = bool([
                    m for m in messages
                    if m["role"] == "user" and m["kind"] == "skip" and int(m["main_index"] or 0) == idx
                ]) and not answers
                mains.append({
                    "main_index": idx,
                    "question": msg["content"],
                    "answers": answers,
                    "skipped": skipped,
                })
        mains.sort(key=lambda m: m["main_index"])
        return mains

    def _assemble_report(
        self,
        session: dict[str, Any],
        messages: list[dict[str, Any]],
        evaluations: list[dict[str, Any]],
        coach_raw: dict[str, Any],
        mains: list[dict[str, Any]],
    ) -> dict[str, Any]:
        coach = CoachReportLLM.model_validate(coach_raw).model_dump()
        dims = guardrails.aggregate_dimensions(evaluations)
        overall, band_label, band_hint = guardrails.overall_from_dimensions(dims)
        role_title = (session.get("analysis") or {}).get("role_title", "技术岗模拟面试")
        all_candidate_text = "\n".join(m["content"] for m in messages if m["role"] == "user" and m["kind"] == "answer")

        def _is_scored_eval(record: dict[str, Any]) -> bool:
            payload = record.get("payload") or {}
            if record.get("skipped") or payload.get("skipped") or payload.get("non_substantive") or payload.get("evaluation_failed"):
                return False
            return any(
                isinstance(d.get("score"), (int, float)) and not isinstance(d.get("score"), bool)
                for d in payload.get("dimensions", [])
            )

        scored_turns = [e for e in evaluations if _is_scored_eval(e)]
        answered_turns = len(scored_turns)
        skipped_turns = sum(1 for e in evaluations if e["skipped"])
        non_substantive_turns = sum(1 for e in evaluations if (e.get("payload") or {}).get("non_substantive"))
        boundary_only_turns = sum(1 for e in evaluations if (e.get("payload") or {}).get("boundary_only"))
        failed_turns = sum(1 for e in evaluations if (e.get("payload") or {}).get("evaluation_failed"))
        meta_source = (
            all_candidate_text
            + f" {answered_turns} {len(mains)} {skipped_turns} {non_substantive_turns} {boundary_only_turns} {failed_turns} {MAX_MAIN_QUESTIONS}"
        )
        rejected_numbers: list[str] = []
        fallback_answers = 0

        def sanitize_narrative(text: str, source: str = meta_source) -> str:
            raw = str(text or "")
            for num in guardrails.contains_unbacked_number(raw, source):
                rejected_numbers.append(num)
            return guardrails.clean_public_narrative(raw, source)

        if not scored_turns:
            # No usable answers: never turn filler into a low score or a pile of
            # coaching advice. Keep only a brief honest note and one next step.
            if boundary_only_turns:
                overall_summary = (
                    f"本轮的 {len(evaluations)} 次回应中，有 {boundary_only_turns} 次只说明了边界，"
                    "其余还没有展开具体做法，所以先不打分，也不当成短板。诚实说明边界值得保留；"
                    "下一步先看每道题的通用参考答法，再挑一题换成自己真实做过的事来回答。"
                )
                strengths = ["在没把握的地方没有硬编经历，而是说明了边界。"]
            else:
                overall_summary = (
                    f"本轮的 {len(evaluations)} 次回应还没有展开具体做法，所以先不打分，"
                    "也不把这些回应当作短板或能力不足的证据。先看每道题的通用参考答法，"
                    "下一次挑一题，用自己真实做过的事重新回答。"
                )
                strengths = []
            improvements = []
            training_plan = ["先从参考答法里选一道最有把握的题，换成自己真实做过的一件事，按“情境、我的动作、取舍、实际结果”重答一次。"]
        else:
            overall_summary = sanitize_narrative(coach["overall_summary"])
            if not overall_summary:
                overall_summary = sanitize_narrative(band_hint)
            strengths = [s for s in (sanitize_narrative(x) for x in coach["strengths"]) if s][:3]
            improvements = []
            for item in coach["priority_improvements"]:
                why = sanitize_narrative(item["why"])
                nxt = sanitize_narrative(item["next_action"])
                if why or nxt:
                    title = guardrails.humanize_public_text(item["title"]) or "下一次练得更具体"
                    why = why or f"这一点关系到整段回答是否可信：没有把「{title}」讲清楚，面试官就很难判断你的真实做法和结论依据。"
                    nxt = nxt or "下一次回答时，先正面回应问题，再用一件真实做过的事说明具体动作、取舍和结果。"
                    improvements.append({"title": title, "why": why, "next_action": nxt})
            if not improvements:
                scored = [d for d in dims.values() if d.get("score") is not None]
                if scored:
                    low = min(scored, key=lambda d: d["score"])
                    improvements.append({
                        "title": f"把「{low['label']}」讲具体",
                        "why": "这部分目前最影响整场回答的可信度，结论需要具体动作和验证来支撑。",
                        "next_action": "选一段真实做过的经历，按当时的任务、我做的动作、取舍和结果各说一句。",
                    })
            training_plan = [sanitize_narrative(s) for s in coach["next_training_plan"]]
            training_plan = [s for s in training_plan if s][:3]
            if not training_plan:
                training_plan = ["每次回答先给一句结论，再补一个亲自做过的动作和一条可核对的结果。", "把还没验证的部分单独说明，不把打算写成已经发生的事实。"]
        by_review = {int(r["main_index"]): r for r in coach["question_reviews"]}
        question_reports = []
        used_fallback = 0

        for main in mains:
            idx = int(main["main_index"])
            main_evals = [e for e in evaluations if int(e["main_index"]) == idx]
            answered_evals = [e for e in main_evals if not e["skipped"]]
            scored_evals = [e for e in main_evals if _is_scored_eval(e)]
            nonsub_evals = [e for e in main_evals if (e.get("payload") or {}).get("non_substantive")]
            boundary_evals = [e for e in nonsub_evals if (e.get("payload") or {}).get("boundary_only")]
            failed_evals = [e for e in main_evals if (e.get("payload") or {}).get("evaluation_failed")]
            candidate_source = "\n".join(main["answers"])
            review_llm = by_review.get(idx)
            answer_fallback = False
            substantive_answers = [a for a in main["answers"] if guardrails.classify_answer(a) == "substantive"]
            substantive_chars = sum(len("".join(str(a).split())) for a in substantive_answers)
            reference_answer = reference_answers.reference_answer_for(main["question"], role_title)
            unscored = not scored_evals
            unscored_reason = ""
            if unscored and main["skipped"] and not answered_evals:
                unscored_reason = "skipped"
                headline = "这道题已跳过"
                main_gap = "这次没有作答，暂时看不出这方面的掌握情况。下一轮可以先说清边界，再用最接近的真实经历回应，不必勉强编一个答案。"
                better_answer = ""
            elif unscored and boundary_evals and len(boundary_evals) == len(answered_evals):
                unscored_reason = "boundary"
                headline = "你诚实说明了边界，本题暂不计分"
                boundary_text = next((a for a in reversed(main["answers"]) if guardrails.classify_answer(a) == "boundary"), "")
                clip = " ".join(boundary_text.split())[:42]
                main_gap = (
                    f"你提到「{clip}」——没有把没做过的事说成自己的，这比编造经历更好。"
                    "不过这道题还没有讲出你真实负责的部分，所以不按低分评判。可以先看参考答法，再换成自己的经历重答。"
                )
                better_answer = ""
            elif unscored and nonsub_evals:
                unscored_reason = "non_answer"
                headline = "这题暂时还没展开具体做法，先不计分"
                main_gap = "你这次的回应还没有展开成可评估的做法，所以先不打分，也不把它当成短板或写针对性批评。可以先看通用参考答法，下一次再换成自己的真实经历试一试。"
                better_answer = ""
            elif unscored and failed_evals:
                unscored_reason = "evaluation_failed"
                headline = "这道题的回答已保存，评估未完成"
                main_gap = "评估服务本次没有完成，所以不计分，也不据此推断你会不会。回答原话已经保留，可以先参考通用答法再练一次。"
                better_answer = ""
            elif review_llm:
                headline = sanitize_narrative(review_llm["headline"], candidate_source) or "回答已记录，还可以讲得更具体"
                main_gap = sanitize_narrative(review_llm["main_gap"], candidate_source)
                if not main_gap:
                    first_gap = answered_evals[-1]["payload"].get("top_gap", "") if answered_evals else ""
                    main_gap = sanitize_narrative(first_gap, candidate_source) or "这题已经作答，但还需要把具体做法、结果和验证方式讲清楚，让结论更有依据。"
                if substantive_chars < 32:
                    # One short slogan is not enough evidence for a model to expand
                    # into a personal story without inventing facts.
                    better_answer = guardrails.natural_better_answer(candidate_source)
                    answer_fallback = True
                    fallback_answers += 1
                else:
                    raw_better = review_llm["better_answer"].strip()
                    better_answer, _violations, answer_fallback = guardrails.grounded_better_answer(raw_better, candidate_source)
                    if answer_fallback:
                        fallback_answers += 1
            else:
                headline = "回答已记录，但还缺少可核验的细节"
                first_gap = answered_evals[0]["payload"].get("top_gap", "还需要把具体做法、结果和验证方式讲清楚。") if answered_evals else "这部分还没有形成可评估的回答。"
                main_gap = sanitize_narrative(first_gap, candidate_source)
                if not main_gap:
                    main_gap = "还需要把具体做法、结果和验证方式讲清楚。"
                better_answer = guardrails.natural_better_answer(candidate_source)
                answer_fallback = True
                fallback_answers += 1
            headline = sanitize_narrative(headline, candidate_source) or headline
            placeholders = guardrails.placeholder_count(better_answer)
            turns = []
            for e in sorted(main_evals, key=lambda r: r["id"]):
                payload = e["payload"]
                dim_out = []
                for d in payload.get("dimensions", []):
                    key = d.get("dimension")
                    if key not in DIMENSION_META:
                        continue
                    dim_out.append({
                        "key": key,
                        "label": DIMENSION_META[key]["label"],
                        "score": d.get("score"),
                        "reason": d.get("reason", ""),
                        "evidence_quote": d.get("evidence_quote", "") if d.get("evidence_verified") else "",
                        "evidence_verified": bool(d.get("evidence_verified")),
                    })
                turns.append({
                    "id": e["id"],
                    "message_id": e["user_message_id"],
                    "is_followup": bool(e["is_followup"]),
                    "skipped": bool(e["skipped"]),
                    "top_gap": payload.get("top_gap", ""),
                    "answer_summary": payload.get("answer_summary", ""),
                    "unscored": bool(e["skipped"] or payload.get("non_substantive") or payload.get("evaluation_failed")),
                    "boundary_only": bool(payload.get("boundary_only")),
                    "dimensions": dim_out,
                    "evidence_missing": [d["label"] for d in dim_out if not d["evidence_verified"] and d["score"] is not None],
                })
            main_dims = guardrails.aggregate_dimensions(main_evals)
            main_scores = {k: v["score"] for k, v in main_dims.items()}
            numeric = [v for v in main_scores.values() if v is not None]
            question_reports.append({
                "main_index": idx,
                "question": main["question"],
                "answers": main["answers"],
                "skipped": bool(main["skipped"] and not answered_evals),
                "unscored": bool(unscored),
                "unscored_reason": unscored_reason,
                "score_summary": main_scores,
                "average_score": round(sum(numeric) / len(numeric), 1) if numeric else None,
                "evidence": [
                    {
                        "dimension": k,
                        "label": DIMENSION_META[k]["label"],
                        "quote": q["quote"],
                        "is_followup": q["is_followup"],
                    }
                    for k in DIMENSION_KEYS for q in main_dims[k]["evidence"]
                ],
                "turns": turns,
                "headline": headline,
                "main_gap": main_gap,
                "better_answer": better_answer,
                "reference_answer": reference_answer,
                "better_answer_available": bool(better_answer),
                "grounding": {
                    "placeholders": placeholders,
                    "used_deterministic_fallback": answer_fallback,
                },
            })

        report = {
            "version": 1,
            "session_id": session["id"],
            "generated_at": utc_now(),
            "is_partial": bool(session["early_end"]),
            "role_title": role_title,
            "overall": {"score": overall, "band_label": band_label, "band_hint": band_hint, "summary": overall_summary},
            "dimensions": [dims[k] for k in DIMENSION_KEYS],
            "strengths": strengths,
            "priority_improvements": improvements,
            "next_training_plan": training_plan,
            "questions": question_reports,
            "stats": {
                "answered_turns": answered_turns,
                "skipped_turns": skipped_turns,
                "non_substantive_turns": non_substantive_turns,
                "boundary_only_turns": boundary_only_turns,
                "failed_turns": failed_turns,
                "main_questions": len(mains),
                "max_main_questions": MAX_MAIN_QUESTIONS,
                "provider": self.provider_name,
                "model": self.settings.model if self.provider_name == "deepseek" else "stub",
            },
            "grounding": {
                "policy": "已作答的题只按回答中的事实提建议；尚未形成有效回答的题不计分，只展示明确标注的通用参考答法。",
                "rejected_unbacked_numbers": sorted(set(rejected_numbers)),
                "deterministic_fallbacks": fallback_answers,
            },
        }
        return report

    async def _node_coach(self, state: InterviewState) -> InterviewState:
        session_id = state["session_id"]
        session = self.db.get_session(session_id)
        if not session:
            raise NotFoundError("面试会话不存在。")
        self.db.update_session(session_id, status="synthesizing", error=None)
        self._status_event(session_id, "synthesizing")
        self._emit(session_id, "agent.started", {
            "agent": "coach", "label": "复盘教练 Agent", "task": "汇总逐题评分与原文证据，生成可执行的改进报告",
        })
        started = time.perf_counter()
        messages = self.db.get_messages(session_id)
        evaluations = self.db.get_evaluations(session_id)
        analysis = session.get("analysis") or {}
        mains = self._group_mains(messages, evaluations)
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
            for e in evaluations
        ]
        has_scored = any(
            not e["skipped"] and not e["payload"].get("non_substantive") and not e["payload"].get("evaluation_failed")
            and any(isinstance(d.get("score"), (int, float)) for d in e["payload"].get("dimensions", []))
            for e in evaluations
        )
        if has_scored:
            raw = await self._call(
                session_id=session_id,
                agent="coach",
                step="coach_report",
                messages=coach_messages(
                    analysis=analysis,
                    transcript_text=self._transcript(messages),
                    evaluations_compact=evaluations_compact,
                    is_partial=bool(session["early_end"]),
                ),
                response_model=CoachReportLLM,
                temperature=0.3,
                max_tokens=3200,
                context={"mains": mains},
            )
        else:
            raw = StubLLMClient._coach({"mains": mains})
        report = self._assemble_report(session, messages, evaluations, raw, mains)
        self.db.update_session(session_id, status="completed", report_json=_j(report), error=None)
        duration = int((time.perf_counter() - started) * 1000)
        bullets = [
            f"综合表现：{report['overall']['band_label']}",
            f"基于 {report['stats']['answered_turns']} 次有效作答与 {report['stats']['main_questions']} 道主问题",
            "表达建议只重组回答中已有的事实与数字。",
        ]
        summary = f"已生成复盘：{len(report['dimensions'])} 个维度、{len(report['questions'])} 道题的证据与改进建议。"
        self.db.add_agent_run(session_id, "coach", "coach_report", "复盘教练 Agent", summary, bullets, duration)
        self._emit(session_id, "agent.completed", {
            "agent": "coach", "label": "复盘教练 Agent", "summary": summary, "bullets": bullets, "duration_ms": duration,
        })
        self._emit(session_id, "report.ready", {"session_id": session_id})
        self._status_event(session_id, "completed")
        return {"stage": "done"}

    # ---- read models ------------------------------------------------------
    def snapshot(self, session_id: str) -> dict[str, Any]:
        session = self.db.get_session(session_id)
        if not session:
            raise NotFoundError("面试会话不存在。")
        messages = self.db.get_messages(session_id)
        runs = self.db.get_agent_runs(session_id)
        evals = self.db.get_evaluations(session_id)
        status = session["status"]
        questions = [m for m in messages if m["role"] == "assistant" and m["kind"] == "question"]
        last_q = questions[-1] if questions else None
        completed_evals = [
            e for e in evals
            if not e["skipped"] and not (e.get("payload") or {}).get("non_substantive")
            and not (e.get("payload") or {}).get("evaluation_failed")
        ]
        answered_mains = sorted({int(e["main_index"]) for e in completed_evals})
        progress = {
            "current_main": int(last_q["main_index"]) if last_q else 1,
            "current_is_followup": bool(last_q["is_followup"]) if last_q else False,
            "asked_main": max([int(q["main_index"]) for q in questions], default=1),
            "answered_main": len(answered_mains),
            "answered_turns": len(completed_evals),
            "total_main": MAX_MAIN_QUESTIONS,
            "current_competency": (last_q.get("meta") or {}).get("competency", "") if last_q else "",
        }
        adaptive_public = None
        if session.get("pipeline_mode") == "adaptive":
            raw_adaptive = (session.get("adaptive") or {}).get("state")
            if isinstance(raw_adaptive, dict):
                adaptive_public = adaptive.public_state(raw_adaptive)
                adaptive_public["strategy"] = adaptive.strategy_review(raw_adaptive)
                adaptive_public["fallbacks"] = raw_adaptive.get("fallbacks", [])
                focus = raw_adaptive.get("focus") or {}
                progress["current_competency_id"] = focus.get("competency_id", "")
                progress["current_gap_id"] = focus.get("gap_id", "")
        return {
            "id": session["id"],
            "created_at": session["created_at"],
            "updated_at": session["updated_at"],
            "status": status,
            "status_label": STATUS_LABELS.get(status, status),
            "error": session.get("error"),
            "jd_text": session["jd_text"],
            "resume_text": session["resume_text"],
            "analysis": session.get("analysis") if status in {"active", "evaluating", "synthesizing", "completed"} or runs else None,
            "messages": messages,
            "trace": [
                {
                    "id": r["id"], "agent": r["agent"], "step": r["step"], "label": r["label"],
                    "summary": r["summary"], "bullets": r["bullets"], "duration_ms": r["duration_ms"],
                    "created_at": r["created_at"],
                }
                for r in runs
            ],
            "progress": progress,
            "report": session.get("report") if status == "completed" else None,
            "can_answer": status == "active",
            "can_skip": status == "active",
            "can_finish": status == "active" and len(completed_evals) > 0,
            "is_partial": bool(session["early_end"]),
            "pipeline_mode": session.get("pipeline_mode", "classic"),
            "adaptive": adaptive_public,
            "provider": self.provider_name,
            "model": self.settings.model if self.provider_name == "deepseek" else "stub",
        }

    def list_sessions(self, limit: int = 20, offset: int = 0) -> list[dict[str, Any]]:
        items = []
        for row in self.db.list_sessions(limit, offset):
            analysis = row.get("analysis") or {}
            report = row.get("report") or {}
            overall = report.get("overall") or {}
            messages = self.db.get_messages(row["id"])
            first_q = next((m["content"] for m in messages if m["role"] == "assistant"), "")
            items.append({
                "id": row["id"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "status": row["status"],
                "status_label": STATUS_LABELS.get(row["status"], row["status"]),
                "role_title": analysis.get("role_title") or _clip(row.get("jd_text", ""), 28),
                "first_question": first_q,
                "overall_score": overall.get("score"),
                "band_label": overall.get("band_label"),
                "is_partial": bool(row.get("early_end")),
            })
        return items
