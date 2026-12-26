"""Deterministic adaptive-interview domain logic.

The planner proposes *one* action per turn; this module owns the evidence
ledger, coverage state, Policy Guard, safe fallbacks and public observability.
LLM agents never mutate these structures directly.
"""
from __future__ import annotations

import copy
import re
import time
from typing import Any

from .config import utc_now

MAX_MAIN_QUESTIONS = 5
ACTION_LABELS = {
    "probe_followup": "追问细节",
    "next_question": "了解新的能力点",
    "switch_competency": "换个方向考察",
    "raise_difficulty": "加深一些难度",
    "wrap_up": "收束，进入复盘",
}
COVERAGE_LABELS = {
    "unseen": "还没聊到",
    "thin": "有一些具体信息",
    "sufficient": "有较具体的证据",
    "contradicted": "说法需要核对",
}
ATTEMPT_FIELDS = ("main_asked", "main_answered", "followups_asked", "followups_answered", "skipped_turns", "non_substantive_answers", "boundary_only_answers")


def _now_ms() -> int:
    return int(time.time() * 1000)


def _norm(text: str) -> str:
    return "".join(str(text or "").split()).strip("，。；;：:")


def initial_budget(max_calls: int, soft_limit: int) -> dict[str, Any]:
    soft = max(1, min(int(soft_limit), int(max_calls) - 1))
    return {
        "max_calls": int(max_calls),
        "soft_limit": soft,
        "calls": 0,
        "agent_calls": {},
        "agent_ms": {},
        "failures": 0,
        "retries": 0,
        "soft_warned": False,
        "started_ms": _now_ms(),
        "elapsed_ms": 0,
    }


def initial_state(max_calls: int = 40, soft_limit: int = 30) -> dict[str, Any]:
    return {
        "version": 2,
        "targets": [],
        "claims": [],
        "probes": [],
        "contradictions": [],
        "coverage_summary": {k: 0 for k in COVERAGE_LABELS},
        "focus": {},
        "decisions": [],
        "policy_violations": [],
        "evaluation_failures": [],
        "fallback_count": 0,
        "budget": initial_budget(max_calls, soft_limit),
        "counters": {"_claim": 0, "_probe": 0, "_contradiction": 0, "_decision": 0},
        "budget_exhausted": False,
    }


def init_targets(analysis: dict[str, Any]) -> list[dict[str, Any]]:
    raw = analysis.get("competencies") or []
    if not raw:
        raw = [
            {"label": f, "description": f"围绕{f}给出真实、可核验的证据。", "evidence_targets": [f"{f}的具体做法", "验证或边界"], "priority": "normal"}
            for f in (analysis.get("focus_areas") or ["项目与贡献", "技术取舍", "结果验证"])
        ]
    targets: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx, item in enumerate(raw[:5], 1):
        label = str(item.get("label", "")).strip()[:30]
        if len(label) < 2 or label in seen:
            continue
        seen.add(label)
        targets.append({
            "id": f"comp_{idx}",
            "label": label,
            "description": str(item.get("description", "")).strip()[:140],
            "evidence_targets": [str(x).strip()[:80] for x in item.get("evidence_targets", []) if str(x).strip()][:4],
            "priority": "high" if item.get("priority") == "high" else "normal",
            "coverage": {
                "status": "unseen", "label": COVERAGE_LABELS["unseen"], "best_strength": 0,
                "positive_turns": 0, "evidence_ids": [], **{k: 0 for k in ATTEMPT_FIELDS},
            },
        })
    if not targets:
        raise ValueError("岗位分析没有产生可用的能力考察点")
    return targets


def find_target(state: dict[str, Any], target_id: str) -> dict[str, Any] | None:
    return next((t for t in state.get("targets", []) if t["id"] == target_id), None)


def recompute_coverage(state: dict[str, Any]) -> None:
    claims = state.get("claims", [])
    contradictions = state.get("contradictions", [])
    counts = {k: 0 for k in COVERAGE_LABELS}
    for target in state.get("targets", []):
        cid = target["id"]
        previous = target.get("coverage") or {}
        attempts = {k: int(previous.get(k) or 0) for k in ATTEMPT_FIELDS}
        own = [c for c in claims if c["competency_id"] == cid]
        open_contradictions = [c for c in contradictions if c["competency_id"] == cid and c.get("status") == "open"]
        best = max((int(c["strength"]) for c in own), default=0)
        positive_turns = len({c["turn_id"] for c in own if int(c["strength"]) >= 2})
        if open_contradictions:
            status = "contradicted"
        elif best >= 3 or positive_turns >= 2:
            status = "sufficient"
        elif best >= 1:
            status = "thin"
        else:
            status = "unseen"
        # "尚无证据" is not the same as "没问过"：只有确实没有提问/作答/跳过记录时
        # 才能把能力点叫作“未触及”。证据状态仍用于 Policy Guard 的推进资格。
        label = COVERAGE_LABELS[status]
        if status == "unseen":
            if attempts["boundary_only_answers"]:
                label = "只说明了边界，还没展开做法"
            elif attempts["non_substantive_answers"]:
                label = "回应过，暂时还没展开具体做法"
            elif attempts["main_answered"] or attempts["followups_answered"]:
                label = "回答过，具体内容还不够"
            elif attempts["skipped_turns"]:
                label = "这题先跳过了"
            elif attempts["main_asked"] or attempts["followups_asked"]:
                label = "等待作答"
        target["coverage"] = {
            "status": status,
            "label": label,
            "best_strength": best,
            "positive_turns": positive_turns,
            "evidence_ids": [c["id"] for c in own if int(c["strength"]) > 0],
            "open_contradictions": [c["id"] for c in open_contradictions],
            **attempts,
        }
        counts[status] += 1
    state["coverage_summary"] = counts


def _bump_attempt(state: dict[str, Any], competency_id: str, field: str) -> None:
    target = find_target(state, competency_id)
    if not target:
        return
    coverage = target.setdefault("coverage", {})
    coverage[field] = int(coverage.get(field) or 0) + 1


def record_question(state: dict[str, Any], *, competency_id: str, is_followup: bool) -> None:
    """Track that a question was actually sent, independently of evidence strength."""
    _bump_attempt(state, competency_id, "followups_asked" if is_followup else "main_asked")
    recompute_coverage(state)


def record_skip(state: dict[str, Any], *, competency_id: str, is_followup: bool) -> None:
    _bump_attempt(state, competency_id, "skipped_turns")
    recompute_coverage(state)


def eligible_targets(state: dict[str, Any], current_id: str | None = None) -> list[dict[str, Any]]:
    eligible = []
    for target in state.get("targets", []):
        if target["id"] == current_id:
            continue
        coverage = target.get("coverage", {})
        if coverage.get("status") == "sufficient":
            continue
        # A main question that produced only "不知道／不会／不是我做的" is
        # still unscored (status=unseen), but asking the same empty topic again
        # is not progress. Move on to a fresh competency; only answers with
        # at least some real information (status=thin) are worth revisiting.
        if coverage.get("status") == "unseen" and int(coverage.get("main_asked") or 0) > 0:
            continue
        eligible.append(target)
    return eligible


def _next_id(state: dict[str, Any], key: str, prefix: str) -> str:
    counters = state.setdefault("counters", {"_claim": 0, "_probe": 0, "_contradiction": 0, "_decision": 0})
    counters.setdefault(key, 0)
    counters[key] += 1
    return f"{prefix}_{counters[key]:03d}"


def _add_probe(
    state: dict[str, Any], *, competency_id: str, source_evidence_id: str | None,
    source_turn_id: int, main_index: int, target_gap: str, priority: str,
) -> dict[str, Any] | None:
    gap = " ".join(str(target_gap or "").split()).strip()
    if not gap:
        return None
    norm = _norm(gap)
    for p in state.get("probes", []):
        if p["competency_id"] == competency_id and p.get("status") in {"open", "asked"} and _norm(p.get("target_gap", "")) == norm:
            return None
    probe = {
        "id": _next_id(state, "_probe", "probe"),
        "competency_id": competency_id,
        "source_evidence_id": source_evidence_id,
        "source_turn_id": int(source_turn_id),
        "main_index": int(main_index),
        "target_gap": gap[:160],
        "priority": priority,
        "status": "open",
        "created_at": utc_now(),
        "asked_turn_id": None,
        "resolution": "",
    }
    state["probes"].append(probe)
    return probe


def merge_evaluation(
    state: dict[str, Any], sanitized: dict[str, Any], *, turn_id: int, main_index: int,
    is_followup: bool, competency_id: str, top_gap: str = "",
) -> dict[str, Any]:
    """Deterministically merge a sanitized evaluation into the shared ledger.

    Returns metadata about accepted/discarded claims for traces and tests.
    """
    target = find_target(state, competency_id)
    if not target:
        return {"accepted_claims": [], "discarded_claims": len(sanitized.get("claims", [])), "new_probes": [], "new_contradictions": []}
    non_substantive = bool(sanitized.get("non_substantive"))
    prior_claims = list(state.get("claims", []))
    before_best = max((int(c["strength"]) for c in prior_claims if c["competency_id"] == competency_id), default=0)
    accepted: list[dict[str, Any]] = []
    discarded = 0
    for raw in sanitized.get("claims", []):
        if non_substantive or raw.get("competency_id") != competency_id:
            discarded += 1
            continue
        claim = {
            "id": _next_id(state, "_claim", "ev"),
            "competency_id": competency_id,
            "turn_id": int(turn_id),
            "main_index": int(main_index),
            "is_followup": bool(is_followup),
            "claim": str(raw["claim"]).strip(),
            "quote": str(raw["quote"]).strip(),
            "strength": int(raw["strength"]),
            "missing": str(raw.get("missing", "")).strip(),
            "status": "active",
            "created_at": utc_now(),
        }
        state["claims"].append(claim)
        accepted.append(claim)
    _bump_attempt(state, competency_id, "followups_answered" if is_followup else "main_answered")
    if non_substantive:
        _bump_attempt(state, competency_id, "non_substantive_answers")
        if sanitized.get("boundary_only"):
            _bump_attempt(state, competency_id, "boundary_only_answers")
    after_best = max((int(c["strength"]) for c in state["claims"] if c["competency_id"] == competency_id), default=0)
    # A thin clue (strength 1), including an honest "not mine", does not close a
    # concrete probe. Only new, sufficiently concrete evidence resolves it.
    boosted = any(int(c["strength"]) >= 2 for c in accepted) and after_best >= 2
    for probe in state.get("probes", []):
        if (
            is_followup and probe["competency_id"] == competency_id and probe["status"] == "asked"
            and probe.get("asked_turn_id") == int(turn_id)
        ):
            if boosted:
                probe["status"] = "resolved"
                probe["resolution"] = "followup_provided_new_evidence"
            else:
                probe["status"] = "unresolved"
                probe["resolution"] = "followup_non_answer" if non_substantive else "followup_gave_no_new_evidence"
    new_probes: list[dict[str, Any]] = []
    # 每道主问题只有一层追问。追问后的回答即使仍不完整，也只记录为
    # “追问后仍未讲清”，不再制造第二条可追问线索或重复的缺口。
    for claim in ([] if is_followup else accepted):
        if int(claim["strength"]) < 3 and claim.get("missing"):
            probe = _add_probe(
                state, competency_id=competency_id, source_evidence_id=claim["id"],
                source_turn_id=turn_id, main_index=main_index, target_gap=claim["missing"],
                priority="high" if int(claim["strength"]) <= 1 else "normal",
            )
            if probe:
                new_probes.append(probe)
    if not is_followup and not accepted and top_gap and not non_substantive:
        probe = _add_probe(
            state, competency_id=competency_id, source_evidence_id=None,
            source_turn_id=turn_id, main_index=main_index, target_gap=top_gap,
            priority="high",
        )
        if probe:
            new_probes.append(probe)
    new_contradictions: list[dict[str, Any]] = []
    prior_by_id = {c["id"]: c for c in prior_claims}
    for raw in sanitized.get("contradictions", []):
        prior = prior_by_id.get(raw.get("prior_evidence_id", ""))
        current = next((c for c in accepted if _norm(c["quote"]) == _norm(raw.get("current_quote", ""))), None)
        if not prior or not current or prior["id"] == current["id"]:
            continue
        contradiction = {
            "id": _next_id(state, "_contradiction", "con"),
            "competency_id": competency_id,
            "evidence_ids": [prior["id"], current["id"]],
            "description": str(raw["description"]).strip(),
            "status": "open",
            "created_at": utc_now(),
        }
        state["contradictions"].append(contradiction)
        new_contradictions.append(contradiction)
    recompute_coverage(state)
    return {"accepted_claims": accepted, "discarded_claims": discarded, "new_probes": new_probes, "new_contradictions": new_contradictions}


def budget_snapshot(state: dict[str, Any]) -> dict[str, Any]:
    b = state.get("budget") or {}
    calls = int(b.get("calls", 0))
    max_calls = int(b.get("max_calls", 40))
    elapsed = int(b.get("elapsed_ms", 0))
    started = b.get("started_ms")
    if started and calls:
        elapsed = max(elapsed, _now_ms() - int(started))
    return {
        "max_calls": max_calls,
        "soft_limit": int(b.get("soft_limit", 30)),
        "calls": calls,
        "remaining": max(0, max_calls - calls),
        "soft_warned": bool(b.get("soft_warned")),
        "failures": int(b.get("failures", 0)),
        "retries": int(b.get("retries", 0)),
        "agent_calls": dict(b.get("agent_calls") or {}),
        "agent_ms": dict(b.get("agent_ms") or {}),
        "elapsed_ms": elapsed,
        "exhausted": bool(state.get("budget_exhausted")),
    }


def projected_state(state: dict[str, Any], *, asked_main: int = 0, current_competency_id: str | None = None) -> dict[str, Any]:
    targets = []
    for t in state.get("targets", []):
        own_claims = [c for c in state.get("claims", []) if c["competency_id"] == t["id"]]
        targets.append({
            "id": t["id"], "label": t["label"], "description": t.get("description", ""),
            "evidence_targets": t.get("evidence_targets", []), "priority": t.get("priority", "normal"),
            "coverage": t.get("coverage", {}),
            "claims": [
                {"id": c["id"], "claim": c["claim"], "quote": c["quote"][:180], "strength": c["strength"], "missing": c.get("missing", ""), "is_followup": c["is_followup"]}
                for c in own_claims[-4:]
            ],
        })
    return {
        "asked_main": asked_main,
        "max_main_questions": MAX_MAIN_QUESTIONS,
        "current_competency_id": current_competency_id or "",
        "targets": targets,
        "open_probes": [
            {"id": p["id"], "competency_id": p["competency_id"], "source_evidence_id": p.get("source_evidence_id"), "target_gap": p["target_gap"], "priority": p["priority"], "status": p["status"], "source_turn_id": p["source_turn_id"]}
            for p in state.get("probes", []) if p.get("status") in {"open", "asked"}
        ],
        "contradictions": [
            {"id": c["id"], "competency_id": c["competency_id"], "evidence_ids": c["evidence_ids"], "description": c["description"], "status": c["status"]}
            for c in state.get("contradictions", []) if c.get("status") == "open"
        ],
        "coverage_summary": state.get("coverage_summary", {}),
    }


def build_policy_context(
    state: dict[str, Any], messages: list[dict[str, Any]], *, phase: str,
    current_turn_id: int = 0, current_is_followup: bool = False,
) -> dict[str, Any]:
    main_questions = [m for m in messages if m["role"] == "assistant" and m["kind"] == "question" and not m["is_followup"]]
    asked_main = max((int(m["main_index"]) for m in main_questions), default=0)
    focus = state.get("focus") or {}
    current_id = focus.get("competency_id") if focus else None
    main_has_followup = any(
        m["role"] == "assistant" and m["kind"] == "question" and m["is_followup"]
        and int(m.get("main_index") or 0) == int(focus.get("main_index") or 0)
        and int(m["id"]) != int(current_turn_id)
        for m in messages
    )
    gaps = []
    if current_turn_id:
        gaps = [
            p for p in state.get("probes", [])
            if p.get("status") == "open" and p["competency_id"] == current_id
            and int(p.get("source_turn_id") or 0) == int(current_turn_id)
        ]
    eligible = eligible_targets(state, current_id)
    has_new_answer = phase == "after_answer"
    budget = budget_snapshot(state)
    return {
        "phase": phase,
        "has_new_answer": has_new_answer,
        "main_has_followup": main_has_followup,
        "current_turn_id": int(current_turn_id),
        "current_is_followup": bool(current_is_followup),
        "current_competency_id": current_id or "",
        "asked_main": asked_main,
        "max_main_questions": MAX_MAIN_QUESTIONS,
        "eligible_target_ids": [t["id"] for t in eligible],
        "current_gaps": [
            {"id": p["id"], "competency_id": p["competency_id"], "source_evidence_id": p.get("source_evidence_id"), "target_gap": p["target_gap"], "source_turn_id": p["source_turn_id"]}
            for p in gaps
        ],
        "has_sufficient_evidence": all(t.get("coverage", {}).get("status") == "sufficient" for t in state.get("targets", [])),
        "can_wrap": asked_main >= MAX_MAIN_QUESTIONS or not eligible,
        "budget": budget,
    }


def _fallback_target(state: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any] | None:
    eligible_ids = set(ctx.get("eligible_target_ids", []))
    eligible = [t for t in state.get("targets", []) if t["id"] in eligible_ids]
    unseen = [t for t in eligible if t.get("coverage", {}).get("status") == "unseen"]
    return (unseen or eligible or [None])[0]


def fallback_decision(state: dict[str, Any], ctx: dict[str, Any], *, reason: str, error_code: str = "", force_wrap: bool = False) -> dict[str, Any]:
    if force_wrap or ctx.get("can_wrap"):
        return {
            "action": "wrap_up", "target_competency_id": "", "target_gap_id": "",
            "question_goal": "收束本轮，汇总已核实的证据与尚未验证的缺口。",
            "difficulty": "standard", "reason": "本轮已收集到足够信息，先汇总已有证据，并保留仍需补强的部分。",
            "evidence_refs": [], "fallback": True, "fallback_reason": reason, "error_code": error_code,
        }
    target = _fallback_target(state, ctx)
    if not target:
        no_evidence = not state.get("claims")
        return {
            "action": "wrap_up", "target_competency_id": "", "target_gap_id": "",
            "question_goal": "收束本轮，汇总已核实的证据与尚未验证的缺口。",
            "difficulty": "standard",
            "reason": "这轮还没有聊出具体经历，先不重复追问；可以先看每题参考答案，准备好后再练一轮。" if no_evidence else "当前没有新的能力点需要继续考察，先进入复盘。",
            "evidence_refs": [], "fallback": True, "fallback_reason": reason, "error_code": error_code,
        }
    action = "switch_competency" if ctx.get("phase") == "initial" else "next_question"
    targets = target.get("evidence_targets") or [target.get("description") or target["label"]]
    goal = " / ".join(targets[:2])[:150]
    return {
        "action": action, "target_competency_id": target["id"], "target_gap_id": "",
        "question_goal": f"{target['label']}：{goal}",
        "difficulty": "standard",
        "reason": f"接下来聊聊「{target['label']}」：目前{target.get('coverage', {}).get('label', '还没聊到')}，换一个角度了解实际经验。",
        "evidence_refs": [], "fallback": True, "fallback_reason": reason, "error_code": error_code,
    }


def public_reason(reason: str, state: dict[str, Any]) -> str:
    """Keep stored decision reasons readable and factually consistent."""
    text = " ".join(str(reason or "").split())
    # 同一主问题最多一次追问，策略理由里不可能出现“已追问两次”。
    text = re.sub(r"(?:已经?|已)?追问(?:了)?[两二2](?:次|遍)", "已完成一次追问", text)
    text = re.sub(r"(?:已经?)?问(?:了)?[两二2](?:次|遍)", "已问过一次", text)
    for target in sorted(state.get("targets", []), key=lambda x: len(x["id"]), reverse=True):
        text = text.replace(target["id"], f"「{target['label']}」")
    for probe in state.get("probes", []):
        text = text.replace(probe["id"], f"「{str(probe.get('target_gap', ''))[:22]}」")
    for claim in state.get("claims", []):
        text = text.replace(claim["id"], "相关回答")
    for item in state.get("contradictions", []):
        text = text.replace(item["id"], "待澄清点")
    for item in state.get("decisions", []):
        text = text.replace(item.get("id", ""), "上一项安排")
    text = re.sub(r"\b(?:comp|probe|ev|con|dec)_\d+\b", "相关项", text)
    text = text.replace("Policy Guard", "规则校验").replace("策略守卫", "规则校验")
    text = re.sub(r"\bcan_wrap\s*=\s*\w+", "当前可以收束", text)
    # Readability pass: stored planner reasons can stay structured for audit, while the UI reads naturally.
    text = re.sub(r"推进尚未充分覆盖的能力点[「『\"]([^」』\"]+)[」』\"]（([^）]+)）", r"接下来聊聊「\1」，目前\2", text)
    for old, new in (
        ("当前回答仍有可验证缺口，且本主问题尚未追问，优先核实。", "刚才的回答还差一点具体细节，趁这道题再追问一次。"),
        ("当前回答仍有可验证缺口，且本主问题尚未追问，优先核实", "刚才的回答还差一点具体细节，趁这道题再追问一次"),
        ("当前回答仍有可验证缺口，且本道题尚未追问，优先核实。", "刚才的回答还差一点具体细节，趁这道题再追问一次。"),
        ("主问题达到上限或没有未充分覆盖的可推进目标，按规则收束。", "关键能力点已经聊得比较具体了，接下来把刚才的回答汇总起来做复盘。"),
        ("没有未充分覆盖的可推进目标", "关键能力点都已经聊到了"),
        ("主问题达到上限", "问题已经问得比较充分"),
        ("按规则收束", "可以进入复盘"),
        ("已追问但仍未有效回答", "追问后还没有讲具体"),
        ("尚未追问", "还没追问"),
    ):
        text = text.replace(old, new)
    text = re.sub(r"（尚未触及）", "（还没聊到）", text)
    text = re.sub(r"（相对充分）", "（已经有较具体的例子）", text)
    text = re.sub(r"（证据偏薄）", "（还可以再具体一些）", text)
    return text[:220]


def guard_plan(decision: dict[str, Any], state: dict[str, Any], ctx: dict[str, Any]) -> tuple[bool, str, str]:
    """Policy Guard: return (allowed, reason_code, human-readable reason)."""
    action = decision.get("action")
    target_id = decision.get("target_competency_id", "")
    if action == "wrap_up":
        if ctx.get("can_wrap") or ctx.get("force_wrap"):
            return True, "wrap_allowed", "已完成足够覆盖或达到主问题/预算边界，可以收束。"
        return False, "premature_wrap", "仍有未充分覆盖且可继续考察的能力点，不能提前收束。"
    if action == "probe_followup":
        if not ctx.get("has_new_answer"):
            return False, "no_new_answer", "没有新的回答，不能追问。"
        if ctx.get("current_is_followup") or ctx.get("main_has_followup"):
            return False, "already_probed", "当前主问题已经追问过，不能再次追问。"
        if not ctx.get("current_competency_id") or target_id != ctx["current_competency_id"]:
            return False, "not_current_topic", "追问必须围绕当前主问题对应的能力点，不能另起新话题。"
        gap = next((g for g in ctx.get("current_gaps", []) if g["id"] == decision.get("target_gap_id")), None)
        if not gap or gap["competency_id"] != target_id:
            return False, "gap_not_open", "追问目标不是本轮新产生且仍开放的证据缺口。"
        if decision.get("difficulty") != "standard":
            return False, "probe_difficulty", "针对同一证据缺口的追问不能伪装成加难新题。"
        allowed_refs = {gap["id"]}
        if gap.get("source_evidence_id"):
            allowed_refs.add(gap["source_evidence_id"])
        allowed_refs.update(
            c["id"] for c in state.get("claims", [])
            if c["competency_id"] == target_id and int(c["turn_id"]) == int(ctx.get("current_turn_id") or 0)
        )
        if not (set(decision.get("evidence_refs") or []) & allowed_refs):
            return False, "missing_evidence_ref", "追问没有引用当前主题的证据或缺口。"
        return True, "probe_allowed", "同一主题、尚未追问，且引用了当前回答的证据缺口。"
    if action in {"next_question", "switch_competency", "raise_difficulty"}:
        if int(ctx.get("asked_main", 0)) >= MAX_MAIN_QUESTIONS:
            return False, "max_main", "主问题已达 5 个上限，只能收束复盘。"
        if target_id not in ctx.get("eligible_target_ids", []):
            return False, "target_not_eligible", "新主问题必须推进尚未充分覆盖、且不同于当前主题的能力点。"
        if action == "raise_difficulty" and decision.get("difficulty") != "harder":
            return False, "harder_required", "raise_difficulty 必须显式设置 harder。"
        return True, "new_main_allowed", "目标是尚未充分覆盖的新能力点，且未超过主问题上限。"
    return False, "unknown_action", "未知的 Planner 动作。"


def next_decision_id(state: dict[str, Any]) -> str:
    return _next_id(state, "_decision", "dec")


def _now_ms_since(started_ms: Any) -> int:
    return max(0, _now_ms() - int(started_ms)) if started_ms else 0


def public_state(state: dict[str, Any], *, elapsed_ms: int | None = None) -> dict[str, Any]:
    targets = []
    for t in state.get("targets", []):
        targets.append({
            "id": t["id"], "label": t["label"], "description": t.get("description", ""),
            "evidence_targets": t.get("evidence_targets", []), "priority": t.get("priority", "normal"),
            "coverage": t.get("coverage", {}),
        })
    budget = budget_snapshot(state)
    if elapsed_ms is not None:
        budget["elapsed_ms"] = int(elapsed_ms)
    return {
        "version": state.get("version", 2),
        "targets": targets,
        "claims": state.get("claims", []),
        "probes": state.get("probes", []),
        "contradictions": state.get("contradictions", []),
        "coverage_summary": state.get("coverage_summary", {}),
        "coverage_labels": COVERAGE_LABELS,
        "focus": state.get("focus", {}),
        "evaluation_failures": state.get("evaluation_failures", []),
        "fallback_count": int(state.get("fallback_count", 0)),
        "policy_rejections": len(state.get("policy_violations", [])),
        "budget": budget,
        "budget_exhausted": bool(state.get("budget_exhausted")),
    }


def strategy_review(state: dict[str, Any]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for item in state.get("decisions", []):
        action = item.get("action", "")
        counts[action] = counts.get(action, 0) + 1
    timeline = [copy.deepcopy(item) for item in state.get("decisions", [])]
    return {
        "summary": {
            "total_decisions": len(timeline),
            "action_counts": counts,
            "action_labels": {k: v for k, v in ACTION_LABELS.items() if k in counts},
            "policy_rejections": len(state.get("policy_violations", [])),
            "fallbacks": int(state.get("fallback_count", 0)),
            "evaluation_failures": len(state.get("evaluation_failures", [])),
            "coverage": state.get("coverage_summary", {}),
        },
        "timeline": timeline,
        "coverage": [
            {"id": t["id"], "competency_label": t["label"], **t.get("coverage", {})}
            for t in state.get("targets", [])
        ],
        "policy_violations": state.get("policy_violations", []),
    }


def ledger_summary(state: dict[str, Any]) -> dict[str, Any]:
    probes: list[dict[str, Any]] = []
    seen_gaps: set[tuple[str, str]] = set()
    for p in state.get("probes", []):
        if p.get("status") == "resolved":
            continue
        key = (p["competency_id"], _norm(p.get("target_gap", "")))
        if key in seen_gaps:
            continue
        seen_gaps.add(key)
        probes.append({
            "id": p["id"], "competency_id": p["competency_id"], "target_gap": p["target_gap"],
            "priority": p["priority"], "status": p["status"], "resolution": p.get("resolution", ""),
        })
    return {
        "coverage": [
            {"id": t["id"], "competency_label": t["label"], **t.get("coverage", {})}
            for t in state.get("targets", [])
        ],
        "claims": [
            {"id": c["id"], "competency_id": c["competency_id"], "main_index": c["main_index"], "is_followup": c["is_followup"], "claim": c["claim"], "quote": c["quote"], "strength": c["strength"], "missing": c.get("missing", "")}
            for c in state.get("claims", [])
        ],
        "open_probes": probes,
        "contradictions": state.get("contradictions", []),
        "evaluation_failures": state.get("evaluation_failures", []),
    }
