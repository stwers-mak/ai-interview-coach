"""OpenAI-compatible DeepSeek client plus a deterministic offline stub.

All model outputs are validated against Pydantic schemas here or in the graph.
The real provider is optional: `LLM_MODE=stub` runs the whole product offline.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any, Type

import httpx
from pydantic import BaseModel, ValidationError

from .config import Settings, today_key
from .db import Database
from .errors import BudgetExceeded, LLMError, LLMQuotaError

CODE_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)


def parse_json_object(text: str) -> dict[str, Any]:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty model content")
    cleaned = CODE_FENCE.sub("", text.strip()).strip()
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("model content is not a JSON object")
        value = json.loads(cleaned[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("model JSON root must be an object")
    return value


def _clip(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text[:limit]


class LLMClient:
    async def generate(
        self,
        *,
        session_id: str,
        agent: str,
        step: str,
        messages: list[dict[str, str]],
        response_model: Type[BaseModel],
        temperature: float = 0.2,
        max_tokens: int | None = None,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError


class RealLLMClient(LLMClient):
    def __init__(self, settings: Settings, db: Database):
        if not settings.api_key:
            raise LLMError("未配置真实模型 API Key；请设置 LLM_API_KEY 或使用离线模式。")
        self.settings = settings
        self.db = db

    async def generate(
        self,
        *,
        session_id: str,
        agent: str,
        step: str,
        messages: list[dict[str, str]],
        response_model: Type[BaseModel],
        temperature: float = 0.2,
        max_tokens: int | None = None,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        last_error = "模型调用失败"
        url = f"{self.settings.base_url}/chat/completions"
        payload = {
            "model": self.settings.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": int(max_tokens or self.settings.max_tokens),
            "response_format": {"type": "json_object"},
            "stream": False,
        }
        for attempt in range(2):
            hook = (context or {}).get("_budget_hook")
            if callable(hook):
                # The hook enforces the per-session hard cap before every real HTTP attempt.
                # It may raise BudgetExceeded; no token may be spent after that point.
                hook()
            call_id = self.db.reserve_llm_call(
                today_key(), session_id, agent, step, self.model_label, self.settings.daily_limit
            )
            started = time.perf_counter()
            finished = False
            status, prompt_tokens, completion_tokens, error_note = "failed", 0, 0, ""
            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(self.settings.timeout, connect=15.0)) as client:
                    response = await client.post(
                        url,
                        headers={
                            "Authorization": f"Bearer {self.settings.api_key}",
                            "Content-Type": "application/json",
                        },
                        json=payload,
                    )
                latency = int((time.perf_counter() - started) * 1000)
                if response.status_code != 200:
                    error_note = _clip(response.text, 220)
                    if response.status_code in {401, 403}:
                        self.db.finish_llm_call(call_id, "auth_error", latency_ms=latency, error=error_note)
                        finished = True
                        raise LLMError(f"模型鉴权失败（HTTP {response.status_code}），请检查本机 .env。")
                    if response.status_code == 429 or response.status_code >= 500:
                        last_error = "模型服务繁忙，请稍后重试。"
                        self.db.finish_llm_call(
                            call_id,
                            "http_retryable" if attempt == 0 else "http_error",
                            latency_ms=latency,
                            error=error_note,
                        )
                        finished = True
                        if attempt == 0:
                            await asyncio.sleep(1.5)
                            continue
                        break
                    self.db.finish_llm_call(call_id, "http_error", latency_ms=latency, error=error_note)
                    finished = True
                    raise LLMError(f"模型服务返回异常（HTTP {response.status_code}）。")
                body = response.json()
                usage = body.get("usage") or {}
                prompt_tokens = int(usage.get("prompt_tokens") or 0)
                completion_tokens = int(usage.get("completion_tokens") or 0)
                try:
                    content = body["choices"][0]["message"]["content"]
                except (KeyError, IndexError, TypeError) as exc:
                    raise ValueError("missing choices[0].message.content") from exc
                raw = parse_json_object(content)
                parsed = response_model.model_validate(raw)
                self.db.finish_llm_call(
                    call_id, "ok", prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, latency_ms=latency
                )
                finished = True
                return parsed.model_dump()
            except (LLMQuotaError, BudgetExceeded):
                raise
            except LLMError as exc:
                if not finished:
                    latency = int((time.perf_counter() - started) * 1000)
                    self.db.finish_llm_call(call_id, "failed", latency_ms=latency, error=_clip(str(exc), 240))
                raise
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                latency = int((time.perf_counter() - started) * 1000)
                error_note = _clip(type(exc).__name__, 80)
                self.db.finish_llm_call(call_id, "network_error", latency_ms=latency, error=error_note)
                finished = True
                last_error = "模型服务响应超时或网络异常，请稍后重试。"
                if attempt == 0:
                    await asyncio.sleep(1.2)
                    continue
            except (ValueError, ValidationError, json.JSONDecodeError) as exc:
                latency = int((time.perf_counter() - started) * 1000)
                error_note = _clip(str(exc), 240)
                self.db.finish_llm_call(call_id, "invalid_output", latency_ms=latency, error=error_note)
                finished = True
                last_error = "模型返回的结构化结果不完整，请重试本轮。"
                if attempt == 0:
                    continue
            except Exception as exc:  # defensive boundary: never leak secrets or raw payloads
                latency = int((time.perf_counter() - started) * 1000)
                self.db.finish_llm_call(call_id, "failed", latency_ms=latency, error=_clip(type(exc).__name__, 80))
                finished = True
                last_error = "模型调用失败，请稍后重试。"
                if attempt == 0:
                    continue
        raise LLMError(last_error)

    @property
    def model_label(self) -> str:
        return self.settings.model


class StubLLMClient(LLMClient):
    """Deterministic local model used by tests and offline demos.

    It still passes through the same graph, persistence and guardrails, so the
    system can be exercised with zero network access and zero API spend.
    """

    async def generate(
        self,
        *,
        session_id: str,
        agent: str,
        step: str,
        messages: list[dict[str, str]],
        response_model: Type[BaseModel],
        temperature: float = 0.2,
        max_tokens: int | None = None,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ctx = context or {}
        if step == "analyze_job":
            jd = str(ctx.get("jd_text", ""))
            is_ai_app = any(term in jd for term in ("AI 应用", "AI应用", "大模型", "Agent", "智能体"))
            is_backend = ("后端" in jd or "服务端" in jd) and not is_ai_app
            if is_backend:
                raw = {
                    "role_title": "后端开发工程师（校招）",
                    "role_summary": "重点看服务端基础、数据一致性，以及用证据讲清性能取舍的能力。",
                    "must_have": ["服务端基础", "数据库与事务", "性能与稳定性", "问题定位"],
                    "candidate_highlights": ["有真实项目实践，并写到具体技术点", "愿意用指标描述结果"],
                    "project_anchors": ["核心后端项目", "高并发或数据一致性实践"],
                    "evidence_gaps": ["缺少压测口径与个人贡献边界", "结果指标是否可复现尚未说明"],
                    "focus_areas": ["项目个人贡献", "数据一致性取舍", "故障排查", "性能验证"],
                }
            else:
                raw = {
                    "role_title": "AI 应用开发工程师（校招）",
                    "role_summary": "重点看把大模型接进真实业务的能力，以及证据、边界与工程化意识。",
                    "must_have": ["大模型应用开发", "工具调用与编排", "检索与证据意识", "工程化落地"],
                    "candidate_highlights": ["有可讲的 AI 应用项目实践", "材料里体现了从原型到验证的过程"],
                    "project_anchors": ["对话或客服 Agent 项目", "个人 AI 应用实践"],
                    "evidence_gaps": ["缺少可核验的效果指标", "个人贡献与开源底座的边界需说清"],
                    "focus_areas": ["项目个人贡献", "关键取舍", "结果与验证", "技术边界"],
                }
        elif step in {"interviewer_initial", "interviewer_followup", "interviewer_next"}:
            raw = self._interviewer(step, ctx)
        elif step == "evaluate_answer":
            raw = self._evaluator(ctx)
        elif step == "coach_report":
            raw = self._coach(ctx)
        elif step == "analyze_job_adaptive":
            raw = self._adaptive_analyst(ctx)
        elif step == "plan_next":
            raw = self._adaptive_planner(ctx)
        elif step == "interviewer_adaptive":
            raw = self._adaptive_interviewer(ctx)
        elif step == "evaluate_answer_adaptive":
            raw = self._adaptive_evaluator(ctx)
        elif step == "coach_report_adaptive":
            raw = self._coach(ctx)
        else:
            raise LLMError(f"未知的 agent step: {step}")
        # Validating here mirrors the real provider boundary.
        return response_model.model_validate(raw).model_dump()

    @staticmethod
    def _interviewer(step: str, ctx: dict[str, Any]) -> dict[str, Any]:
        if step == "interviewer_initial":
            return {
                "question": "先请你用一分半钟，介绍一个与这个岗位最相关的项目：它解决什么问题，你具体负责哪一部分？",
                "competency": "项目自述",
                "probe_reason": "用真实项目开场，建立共同语境。",
            }
        if step == "interviewer_followup":
            focus = _clip(ctx.get("followup_focus") or "个人贡献与可量化结果", 32)
            return {
                "question": f"关于“{focus}”，能举一个你亲手做过的具体动作，并给出可验证的变化吗？",
                "competency": "证据追问",
                "probe_reason": "上一轮回答暴露了一个具体证据缺口。",
            }
        idx = int(ctx.get("main_index") or 2)
        bank = {
            2: ("在这个项目里，你当时最关键的技术选择是什么？还考虑过哪些方案，最后为什么这样选？", "技术取舍"),
            3: ("项目上线后遇到过最难定位的一次故障或性能问题是什么？你具体怎么查、最后怎么修？", "故障排查"),
            4: ("如果重做这个项目，你会优先改动哪一部分？请结合当时的取舍和限制说明。", "复盘与边界"),
            5: ("场景题：接口突然出现大量重复请求，数据库写入压力陡增。你会如何排查、设计幂等并验证效果？", "技术场景"),
        }
        q, comp = bank.get(idx, bank[5])
        return {"question": q, "competency": comp, "probe_reason": f"进入第 {idx} 个主问题，考察未覆盖的能力。"}

    @staticmethod
    def _adaptive_analyst(ctx: dict[str, Any]) -> dict[str, Any]:
        jd = str(ctx.get("jd_text", ""))
        is_data = any(term in jd for term in ("数据应用", "数据分析", "数据开发", "数据科学", "商业分析", "数据运营"))
        if is_data:
            return {
                "role_title": "数据应用开发工程师（校招）",
                "role_summary": "重点看数据清洗与口径、质量校验、分析表达和工程实现，强调结果边界。",
                "must_have": ["数据清洗与指标口径", "数据质量校验", "可视化与业务分析", "工程实现与边界"],
                "candidate_highlights": ["有从原始数据到看板结果的完整实践", "能区分模拟数据与真实业务收益"],
                "project_anchors": ["校园食堂客流与备餐看板", "数据清洗与指标口径"],
                "evidence_gaps": ["缺少真实商户试点与实际业务收益", "质量校验和口径变更的依据还可更具体"],
                "focus_areas": ["个人负责范围", "指标口径与质量校验", "分析结论边界", "工程实现与复盘"],
                "competencies": [
                    {"label": "项目背景与个人贡献", "description": "验证候选人能否讲清数据项目的目标、个人职责与交付结果。", "evidence_targets": ["项目目标、数据规模与交付物", "候选人独立负责的环节与边界"], "priority": "high"},
                    {"label": "数据清洗与口径取舍", "description": "验证候选人如何处理脏数据、定义指标口径并解释变更依据。", "evidence_targets": ["具体清洗动作与质量规则", "口径或方案的选择理由、替代方案与代价"], "priority": "high"},
                    {"label": "分析验证与业务边界", "description": "验证候选人能否用校验结果支撑结论，并说明模拟数据的适用边界。", "evidence_targets": ["数据质量或对账验证结果", "结论的适用范围与不夸大之处"], "priority": "normal"},
                    {"label": "工程实现与复盘", "description": "验证数据链路的实现方式、失败处理以及重做时会改进的工程点。", "evidence_targets": ["实现、异常标记或回退机制", "复盘与下一步验证计划"], "priority": "normal"},
                ],
            }
        is_ai_app = any(term in jd for term in ("AI 应用", "AI应用", "大模型", "Agent", "智能体"))
        is_backend = ("后端" in jd or "服务端" in jd) and not is_ai_app
        if is_backend:
            base = {
                "role_title": "后端开发工程师（校招）",
                "role_summary": "重点看服务端基础、数据一致性，以及用证据讲清性能取舍的能力。",
                "must_have": ["服务端基础", "数据库与事务", "性能与稳定性", "问题定位"],
                "candidate_highlights": ["有真实项目实践，并写到具体技术点", "愿意用指标描述结果"],
                "project_anchors": ["核心后端项目", "高并发或数据一致性实践"],
                "evidence_gaps": ["缺少压测口径与个人贡献边界", "结果指标是否可复现尚未说明"],
                "focus_areas": ["项目个人贡献", "数据一致性取舍", "故障排查", "性能验证"],
            }
            competencies = [
                {"label": "项目自述与个人贡献", "description": "验证候选人能否讲清项目问题、个人边界与真实结果。", "evidence_targets": ["项目解决的真实问题与使用场景", "候选人独立负责的模块与边界"], "priority": "high"},
                {"label": "数据一致性与技术取舍", "description": "验证数据一致性方案背后的选择理由、代价与边界。", "evidence_targets": ["关键事务或一致性方案及替代方案", "为什么这样取舍与适用边界"], "priority": "high"},
                {"label": "性能验证与排障", "description": "验证能否用指标、日志和实验定位并验证问题。", "evidence_targets": ["压测或监控指标的口径与基线", "亲自排查的故障及修复后的验证"], "priority": "normal"},
                {"label": "工程边界与复盘", "description": "验证是否理解失败处理、回退与方案限制。", "evidence_targets": ["失败或回滚案例", "重做时会修改的边界与验证"], "priority": "normal"},
            ]
        else:
            base = {
                "role_title": "AI 应用开发工程师（校招）",
                "role_summary": "重点看把大模型接进真实业务的能力，以及证据、边界与工程化意识。",
                "must_have": ["大模型应用开发", "工具调用与编排", "检索与证据意识", "工程化落地"],
                "candidate_highlights": ["有可讲的 AI 应用项目实践", "材料里体现了从原型到验证的过程"],
                "project_anchors": ["对话或客服 Agent 项目", "个人 AI 应用实践"],
                "evidence_gaps": ["缺少可核验的效果指标", "个人贡献与开源底座的边界需说清"],
                "focus_areas": ["项目个人贡献", "关键取舍", "结果与验证", "技术边界"],
            }
            competencies = [
                {"label": "项目自述与个人贡献", "description": "验证候选人能否讲清项目问题、个人边界与真实结果。", "evidence_targets": ["项目解决的真实问题与使用场景", "候选人独立负责的模块与边界"], "priority": "high"},
                {"label": "关键取舍与验证", "description": "验证技术方案的选择理由、替代方案以及效果如何被验证。", "evidence_targets": ["关键方案选择与替代方案", "可核验的结果指标或验证过程"], "priority": "high"},
                {"label": "工程化与边界", "description": "验证对幻觉、权限、失败处理与不确定性的工程约束。", "evidence_targets": ["失败、回退或越界处理", "如何验证输出可靠与适用边界"], "priority": "normal"},
                {"label": "故障排查与迭代", "description": "验证遇到具体问题时的定位、修复与复盘证据。", "evidence_targets": ["一个真实故障与定位过程", "修复后的验证数据或教训"], "priority": "normal"},
            ]
        base["competencies"] = competencies
        return base

    @staticmethod
    def _adaptive_planner(ctx: dict[str, Any]) -> dict[str, Any]:
        pctx = ctx.get("policy_context") or {}
        projected = ctx.get("projected") or {}
        targets = {t["id"]: t for t in projected.get("targets", [])}
        eligible = [targets[i] for i in pctx.get("eligible_target_ids", []) if i in targets]
        if pctx.get("can_wrap") or not eligible:
            no_evidence = not any(t.get("claims") for t in projected.get("targets", []))
            return {
                "action": "wrap_up", "target_competency_id": "", "target_gap_id": "",
                "question_goal": "收束本轮，基于账本给出复盘。", "difficulty": "standard",
                "reason": "这轮还没有聊出具体经历，先不重复追问；可以先看每题参考答案，准备好后再练一轮。" if no_evidence else "关键能力点已经聊得比较具体了，可以把刚才的回答汇总起来，做一次复盘。",
                "evidence_refs": [],
            }
        gaps = pctx.get("current_gaps") or []
        if (
            pctx.get("has_new_answer") and not pctx.get("current_is_followup")
            and not pctx.get("main_has_followup") and gaps
        ):
            gap = next((g for g in gaps if g.get("priority") == "high"), gaps[0])
            refs = [gap["id"]] + ([gap["source_evidence_id"]] if gap.get("source_evidence_id") else [])
            return {
                "action": "probe_followup", "target_competency_id": pctx["current_competency_id"],
                "target_gap_id": gap["id"], "question_goal": f"只追问一个具体缺口：{gap['target_gap']}",
                "difficulty": "standard", "reason": "刚才的回答还差一点具体细节，趁这道题再追问一次，把关键动作或验证说清楚。", "evidence_refs": refs,
            }
        unseen = [t for t in eligible if t.get("coverage", {}).get("status") == "unseen"]
        thin = [t for t in eligible if t.get("coverage", {}).get("status") == "thin"]
        target = (unseen or thin or eligible)[0]
        evidence = "；".join(target.get("evidence_targets", [])[:2])
        action = "switch_competency" if pctx.get("phase") == "initial" else "next_question"
        difficulty = "standard"
        suffix = ""
        if target in thin and int(pctx.get("asked_main") or 0) >= 2:
            action, difficulty = "raise_difficulty", "harder"
            suffix = "；再加入失败恢复或更高并发约束，说明边界与验证"
        return {
            "action": action, "target_competency_id": target["id"], "target_gap_id": "",
            "question_goal": f"{target['label']}：{evidence}{suffix}"[:160], "difficulty": difficulty,
            "reason": f"接下来聊聊「{target['label']}」，目前{target.get('coverage', {}).get('label', '还没聊到')}，从实际经历里再找些具体信息。",
            "evidence_refs": [],
        }

    @staticmethod
    def _adaptive_interviewer(ctx: dict[str, Any]) -> dict[str, Any]:
        decision = ctx.get("decision") or {}
        target = ctx.get("target") or {}
        gap = ctx.get("gap") or {}
        mode = ctx.get("mode", "next")
        action = decision.get("action", "next_question")
        label = str(target.get("label") or "项目证据")
        if action == "probe_followup":
            focus = _clip(gap.get("target_gap") or "个人贡献与验证口径", 32).rstrip("。；; ")
            return {
                "question": f"关于“{focus}”，能举一个你亲手做过的具体动作，并说明前后变化与验证口径吗？",
                "competency": label[:12], "probe_reason": _clip(decision.get("reason") or "回答仍有具体证据缺口。", 40),
            }
        if mode == "initial" or int(ctx.get("main_index") or 1) == 1:
            return {
                "question": "先请你用一分半钟，介绍一个与这个岗位最相关的项目：它解决什么问题，你具体负责哪一部分？",
                "competency": label[:12], "probe_reason": "用真实项目开场，建立共同语境。",
            }
        if action == "raise_difficulty":
            q = f"在“{label}”上如果把约束提高：并发翻倍且上游会超时重试，你会怎样调整方案、控制代价并验证效果？"
            return {"question": q[:118], "competency": label[:12], "probe_reason": "已有初步证据，提高约束验证边界。"}
        targets = "；".join(target.get("evidence_targets", [])[:2])
        if "取舍" in label or "验证" in label:
            q = "在这个项目里，你当时最关键的技术选择是什么？还考虑过哪些方案，最后为什么这样选、怎么验证？"
        elif "故障" in label or "排障" in label:
            q = "项目上线后遇到过最难定位的一次故障是什么？你具体怎么查、最后怎么修，修复后怎么验证？"
        elif "边界" in label or "工程化" in label:
            q = "当时有没有你明确不做的部分，或遇到失败、越界的情况？你是怎么发现并处理的？"
        else:
            q = f"围绕“{label}”，请用一个真实项目例子说明：{targets}。"
        return {
            "question": _clip(q, 118), "competency": label[:12],
            "probe_reason": _clip(decision.get("reason") or f"推进能力点「{label}」。", 40),
        }

    @staticmethod
    def _adaptive_evaluator(ctx: dict[str, Any]) -> dict[str, Any]:
        answer = str(ctx.get("answer") or "").strip()
        is_followup = bool(ctx.get("is_followup"))
        main_index = int(ctx.get("main_index") or 1)
        competency_id = str(ctx.get("competency_id") or "")
        classic = StubLLMClient._evaluator({"answer": answer, "is_followup": is_followup, "main_index": main_index})
        vague = len(answer) < 8 or answer in {"不知道", "不会", "没有", "跳过"}
        digits = re.findall(r"\d[\d,]*(?:\.\d+)?", answer)
        own_words = any(w in answer for w in ("我负责", "我设计", "我改", "我排查", "我选择", "我做了", "我补", "我先"))
        tradeoff_words = any(w in answer for w in ("因为", "权衡", "代价", "替代", "取舍", "回滚", "边界", "失败", "验证"))
        claims: list[dict[str, Any]] = []
        if not vague and competency_id and "[无引用]" not in answer:
            if len(answer) >= 45 and digits and own_words and tradeoff_words:
                strength = 3
            elif digits or own_words or tradeoff_words or len(answer) >= 25:
                strength = 2
            else:
                strength = 1
            if strength >= 3:
                missing = ""
            elif not digits:
                missing = "缺少可核验的结果指标或验证口径。"
            elif not tradeoff_words:
                missing = "缺少关键取舍、替代方案或适用边界。"
            else:
                missing = "个人贡献与验证过程还可更具体。"
            claims.append({
                "competency_id": competency_id,
                "claim": _clip(answer, 160),
                "quote": answer if len(answer) <= 240 else answer[:240].rstrip(),
                "strength": strength,
                "missing": missing,
            })
        top_gap = (claims[0]["missing"] if claims and claims[0]["missing"] else classic["top_gap"])
        return {
            "dimensions": classic["dimensions"],
            "claims": claims,
            "contradictions": [],
            "top_gap": _clip(top_gap, 120),
            "answer_summary": _clip(answer, 80) or "未形成有效回答。",
            "next_focus": _clip(classic.get("next_focus", ""), 80),
        }

    @staticmethod
    def _evaluator(ctx: dict[str, Any]) -> dict[str, Any]:
        answer = str(ctx.get("answer") or "").strip()
        is_followup = bool(ctx.get("is_followup"))
        main_index = int(ctx.get("main_index") or 1)
        digits = re.findall(r"\d[\d,]*(?:\.\d+)?", answer)
        own_words = any(w in answer for w in ("我负责", "我设计", "我改", "我排查", "我选择", "我做了", "我补", "我先"))
        tradeoff_words = any(w in answer for w in ("因为", "权衡", "代价", "替代", "取舍", "回滚", "边界", "失败"))
        vague = len(answer) < 8 or answer in {"不知道", "不会", "没有", "跳过"}
        if vague:
            scores = {"evidence": 1, "depth": 1, "structure": 2, "credibility": 2}
        else:
            scores = {
                "evidence": 4 if digits and len(answer) >= 35 else 3,
                "depth": 4 if tradeoff_words and len(answer) >= 45 else 3,
                "structure": 4 if len(answer) >= 60 else 3,
                "credibility": 4 if own_words else 3,
            }
        reasons = {
            "evidence": "给出了具体数字和结果。" if scores["evidence"] >= 4 else ("回答过于空泛，缺少可评估信息。" if vague else "有行动描述，但可核验结果或个人数据还不够。"),
            "depth": "能解释背后的取舍或失败处理。" if scores["depth"] >= 4 else ("未展示技术判断。" if vague else "讲了做法，但原理、替代方案或边界偏少。"),
            "structure": "层次较完整，主线能跟上。" if scores["structure"] >= 4 else ("信息零散，主线不清。" if vague else "基本能听懂，但结论和支撑的层次可以更清楚。"),
            "credibility": "明确了个人动作，表达较克制。" if scores["credibility"] >= 4 else ("没有形成可判断的回答。" if vague else "个人贡献与适用条件还需要说得更明确。"),
        }
        quote = "" if "[无引用]" in answer else (answer if len(answer) <= 160 else answer[:160].rstrip())
        if len(quote.strip()) < 4:
            quote = ""
        needs = (not is_followup) and (not vague) and (len(answer) < 75 or not digits)
        focus = "个人贡献与可量化结果" if not own_words else "关键取舍与验证数据"
        dims = [
            {"dimension": key, "score": scores[key], "reason": reasons[key], "evidence_quote": quote}
            for key in ("evidence", "depth", "structure", "credibility")
        ]
        next_focus = ["", "技术取舍与替代方案", "线上故障与排查证据", "复盘反思与边界", "场景设计的系统性", "继续用证据说明你的判断"][main_index]
        return {
            "dimensions": dims,
            "needs_followup": needs,
            "followup_focus": focus if needs else "",
            "top_gap": ("回答信息不足，需要先补充真实做法。" if vague else ("个人贡献和结果数字需要更具体。" if needs else "整体完整，可继续补充取舍的验证方式。")),
            "answer_summary": _clip(answer, 60) or "未形成有效回答。",
            "next_focus": next_focus,
        }

    @staticmethod
    def _coach(ctx: dict[str, Any]) -> dict[str, Any]:
        from .guardrails import natural_better_answer
        mains = ctx.get("mains", [])
        answered = [m for m in mains if not m.get("skipped")]
        summary = (
            f"你完成了 {len(answered)} 道主问题的作答。接下来先把每个回答的结论说清，"
            "再讲一件自己亲自做过的事、当时的取舍和可核验的结果，少用“效果不错”这类笼统评价。"
        )
        reviews = []
        for m in answered:
            answer_text = " ".join(m.get("answers", [])).strip()
            idx = int(m.get("main_index", 1))
            better = natural_better_answer(answer_text)
            reviews.append({
                "main_index": idx,
                "headline": "方向有了，证据还可以更具体",
                "main_gap": "你讲了做了什么，但个人贡献、取舍理由或结果验证还不够具体，面试官很难判断这件事到底是不是你做的。",
                "better_answer": better,
            })
        if not reviews:
            reviews.append({
                "main_index": 1,
                "headline": "这次先跳过，下一轮再开口练",
                "main_gap": "本轮还没有形成完整回答，先选一件真实做过的小事，把经过讲清楚就好。",
                "better_answer": natural_better_answer(""),
            })
        return {
            "overall_summary": summary,
            "strengths": ["你愿意用自己的真实经历来讨论，而不是背一段与岗位无关的模板答案。"],
            "priority_improvements": [
                {"title": "把个人贡献说具体", "why": "如果只用“我们做了”带过，面试官很难判断你到底负责了哪一部分。", "next_action": "每讲一个动作，都补上“我负责哪一步、当时遇到什么阻力、最后怎么验证”。"},
                {"title": "讲清取舍与验证", "why": "只说做了什么还不够，还要说明为什么选这个方案，以及结果是怎么核实的。", "next_action": "准备一个你亲自做过的关键选择，说清备选方案、放弃理由和实际结果。"},
            ],
            "question_reviews": reviews[:5],
            "next_training_plan": ["围绕一个最熟悉的项目，用一分钟练清三件事：解决什么问题、你亲自做了什么、结果怎样验证。", "每个关键结论后面接一句“我凭什么这么说”；没有数据时，就如实说明还没验证，以及准备怎么补测。"],
        }
