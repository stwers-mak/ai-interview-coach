"""Deterministic evidence and grounding checks around model output.

The LLM supplies judgement and wording; it does not get the last word on facts.
"""
from __future__ import annotations

import re
from typing import Any

from pydantic import ValidationError

from .schemas import AdaptiveEvaluatorOutput, DIMENSION_KEYS, DIMENSION_META, EvaluatorOutput

PLACEHOLDER = "[请补真实数据]"
META_TERMS = (
    "请补真实数据", "占位符", "placeholder", "Policy Guard", "策略守卫",
    "证据账本", "候选人的原话", "候选人原话", "本题考生", "该样本",
    "系统提示", "JSON", "训练免责声明",
)


class EvaluationFormatError(ValueError):
    pass


_ANSWER_PUNCT = re.compile(r"[\s。！？.!?，,、；;：:…\-—_~·\"'“”‘’（）()\[\]【】]+")
_LEADING_FILLER = re.compile(r"^(?:我|其实|这个|那个|就是|反正|嗯|呃|啊|哦|额|唔|唉|诶|噢|喔|可能|应该|大概|也|还|真的|确实|暂时|目前)+")
_NON_ANSWER_CORE = re.compile(
    r"^(?:(?:不知道|不太清楚|不太了解|不清楚|不了解|不懂|不会做?|不会答|不会写|没做过|没有做过|没接触过|没有接触过|"
    r"没准备|没想好|没想过|不记得|忘记了?|记不清了?|说不出来|说不上来|答不上来|没有经验|没经验|没学过|"
    r"没了解过|不太懂|不想回答|不想说|不太想说|不方便说|拒绝回答|不回答|无可奉告|随便|都行|没有|没|还没有做(?:过)?|还没学(?:过)?|还没准备|跳过|略|无)"
    r"(?:呀|啊|哈|呢|吧|吖|哇|哦|的|啦|了)?)+$"
)
_NON_ANSWER_WORDS = {
    "哪几类", "哪些", "什么", "怎么", "为什么", "为啥", "啥", "然后呢", "还有呢", "哪些方面",
    "idk", "dunno", "idontknow", "donotknow", "noidea", "none", "nothing", "skip", "pass", "na", "unknown",
}


def is_substantive_answer(text: str) -> bool:
    """Return whether an interview reply contains an actual attempt to answer.

    Punctuation, keyboard-mash digits, filler interjections, "I don't know" and
    simply echoing a question fragment are not evidence about the competency.
    This is deliberately conservative: an honest boundary such as "这部分不是我写的"
    or "我只负责写查询接口" is still a substantive reply that can be evaluated.
    """
    raw = str(text or "").strip()
    compact = _ANSWER_PUNCT.sub("", raw).lower()
    if not compact or compact.isdigit():
        return False
    if all(ch in "嗯啊哦呃额唔哈嘿唉诶噢喔" for ch in compact):
        return False
    core = compact
    while core:
        reduced = _LEADING_FILLER.sub("", core)
        if reduced == core:
            break
        core = reduced
    if not core or len(core) <= 1:
        return False
    if core in _NON_ANSWER_WORDS:
        return False
    check = core.replace("我", "")
    if _NON_ANSWER_CORE.fullmatch(check):
        return False
    return True


_BOUNDARY_SCOPE = r"(?:(?:这些|那些|这|那|该)(?:部分|一块|块|个项目|个方面|方面|块业务|件事|个问题|道题|题)?|其中|项目里|里面)?"
_BOUNDARY_FILLER = r"(?:其实|确实|也|都|完全|主要|确实也|其实也|真的)*"
_BOUNDARY_CLAUSES = [
    re.compile(
        _BOUNDARY_SCOPE + _BOUNDARY_FILLER +
        r"(?:我)?(?:自己)?(?:不是|并非|并不是)(?:我)?(?:自己)?"
        r"(?:写|做|负责|开发|实现|完成|产出|弄|独立完成)的?"
        r"(?:内容|部分|项目|工作|功能|那一部分)?$"
    ),
    re.compile(
        _BOUNDARY_SCOPE + _BOUNDARY_FILLER +
        r"(?:我)?(?:并|也|都|完全|确实)?(?:没|没有|未曾|并未)"
        r"(?:亲自)?(?:参与|做过|写过|负责过|接触过|开发过|实现过|碰过|弄过)"
        r"(?:过)?(?:(?:这个|这些|这块|这一块|该部分|这方面|相关的?|类似的?)(?:项目|内容|工作|功能|东西)?|东西|部分)?$"
    ),
    re.compile(
        _BOUNDARY_SCOPE + _BOUNDARY_FILLER +
        r"(?:仅仅?|只有|只)(?:是)?(?:负责)?(?:配合|打杂|挂名|旁听|帮忙|协助)(?:而已|一下)?$"
    ),
    re.compile(
        _BOUNDARY_SCOPE + _BOUNDARY_FILLER +
        r"(?:主要)?(?:是|由)(?:别人|其他人|队友|同事|同学|其他成员|外包)(?:帮忙)?(?:写|做|负责|完成|开发|实现)的?$"
    ),
]


def _is_boundary_clause(clause: str) -> bool:
    compact = _ANSWER_PUNCT.sub("", clause).lower()
    if not compact:
        return True
    core = compact
    while core:
        reduced = _LEADING_FILLER.sub("", core)
        if reduced == core:
            break
        core = reduced
    return any(pattern.fullmatch(core) for pattern in _BOUNDARY_CLAUSES)


def _is_non_answer_clause(clause: str) -> bool:
    compact = _ANSWER_PUNCT.sub("", str(clause or "")).lower()
    if not compact:
        return True
    core = compact
    while core:
        reduced = _LEADING_FILLER.sub("", core)
        if reduced == core:
            break
        core = reduced
    if not core or core in _NON_ANSWER_WORDS:
        return True
    return bool(_NON_ANSWER_CORE.fullmatch(core.replace("我", "")))


def classify_answer(text: str) -> str:
    """Classify a reply as ``substantive``, ``boundary`` or ``non_answer``.

    ``boundary`` is an honest scope statement such as "这部分不是我写的".
    It is worth acknowledging, but it gives no evidence of a technical action
    and therefore must not be turned into a low score or an invented story.
    """
    raw = str(text or "").strip()
    clauses = [c.strip() for c in re.split(r"[，,。；;！!？?\n]+", raw) if c.strip()]
    boundary_flags = [_is_boundary_clause(c) for c in clauses]
    non_answer_flags = [_is_non_answer_clause(c) for c in clauses]
    if clauses and all(b or n for b, n in zip(boundary_flags, non_answer_flags)):
        return "boundary" if any(boundary_flags) else "non_answer"
    if not is_substantive_answer(raw):
        return "non_answer"
    return "substantive"


def clean_quote(raw: Any) -> str:
    if raw is None:
        return ""
    quote = str(raw).strip()
    pairs = [("“", "”"), ('"', '"'), ("‘", "’"), ("「", "」"), ("『", "』")]
    for left, right in pairs:
        if len(quote) >= 2 and quote.startswith(left) and quote.endswith(right):
            quote = quote[1:-1].strip()
    return quote.strip(" \t\r\n，。；;：")


def verify_evidence_quote(quote: str, answer_text: str) -> bool:
    """A quote counts as evidence only if it is in this candidate answer.

    Whitespace/newlines are normalized; wording and numbers may not be rewritten.
    """
    q = clean_quote(quote)
    if len(q) < 2:
        return False
    if q in answer_text:
        return True
    q_compact = re.sub(r"\s+", "", q)
    a_compact = re.sub(r"\s+", "", answer_text)
    return len(q_compact) >= 2 and q_compact in a_compact


def sanitize_evaluator_output(raw: dict[str, Any], answer_text: str) -> dict[str, Any]:
    """Validate structure and strip any evidence quote not present in the answer."""
    data = dict(raw)
    dims = data.get("dimensions")
    if isinstance(dims, dict):
        data["dimensions"] = [
            ({**v, "dimension": k} if isinstance(v, dict) else {"dimension": k, "detail": v})
            for k, v in dims.items()
        ]
    try:
        parsed = EvaluatorOutput.model_validate(data)
    except ValidationError as exc:
        raise EvaluationFormatError(str(exc)) from exc
    output = parsed.model_dump()
    if classify_answer(answer_text) != "substantive":
        return non_substantive_evaluation_payload(answer_text, boundary_only=classify_answer(answer_text) == "boundary")
    for dim in output["dimensions"]:
        quote = clean_quote(dim.get("evidence_quote", ""))
        if verify_evidence_quote(quote, answer_text):
            dim["evidence_quote"] = quote
            dim["evidence_verified"] = True
        else:
            dim["evidence_quote"] = ""
            dim["evidence_verified"] = False
        dim["reason"] = dim["reason"].strip()
    return output


def sanitize_adaptive_evaluation(raw: dict[str, Any], answer_text: str) -> dict[str, Any]:
    """Validate adaptive evaluation and drop every claim/contradiction quote
    that cannot be located verbatim in the current answer."""
    data = dict(raw)
    dims = data.get("dimensions")
    if isinstance(dims, dict):
        data["dimensions"] = [
            ({**v, "dimension": k} if isinstance(v, dict) else {"dimension": k, "detail": v})
            for k, v in dims.items()
        ]
    try:
        parsed = AdaptiveEvaluatorOutput.model_validate(data)
    except ValidationError as exc:
        raise EvaluationFormatError(str(exc)) from exc
    output = parsed.model_dump()
    if classify_answer(answer_text) != "substantive":
        return non_substantive_evaluation_payload(answer_text, boundary_only=classify_answer(answer_text) == "boundary")
    for dim in output["dimensions"]:
        quote = clean_quote(dim.get("evidence_quote", ""))
        if verify_evidence_quote(quote, answer_text):
            dim["evidence_quote"] = quote
            dim["evidence_verified"] = True
        else:
            dim["evidence_quote"] = ""
            dim["evidence_verified"] = False
        dim["reason"] = dim["reason"].strip()
    verified_claims: list[dict[str, Any]] = []
    for claim in output.get("claims", []):
        quote = clean_quote(claim.get("quote", ""))
        if not verify_evidence_quote(quote, answer_text):
            continue
        claim["quote"] = quote
        claim["claim"] = claim["claim"].strip()
        claim["missing"] = claim.get("missing", "").strip()
        verified_claims.append(claim)
    output["claims"] = verified_claims
    verified_quotes = {norm_ws(c["quote"]) for c in verified_claims}
    contradictions = []
    for item in output.get("contradictions", []):
        q = clean_quote(item.get("current_quote", ""))
        if not verify_evidence_quote(q, answer_text) or norm_ws(q) not in verified_quotes:
            continue
        item["current_quote"] = q
        contradictions.append(item)
    output["contradictions"] = contradictions
    return output


def failed_evaluation_payload(reason: str = "模型服务暂时不可用，本轮未评分。") -> dict[str, Any]:
    payload = skipped_evaluation_payload()
    payload.update({
        "skipped": False,
        "evaluation_failed": True,
        "top_gap": "本轮评估未完成；不计入四维均分与能力覆盖，也不生成虚假结论。",
        "answer_summary": "回答已保存，评估服务在两次尝试后仍失败。",
        "failure_reason": reason,
    })
    return payload


def skipped_evaluation_payload() -> dict[str, Any]:
    return {
        "dimensions": [
            {
                "dimension": key,
                "score": None,
                "reason": "本题选择跳过，未提供可评估的回答。",
                "evidence_quote": "",
                "evidence_verified": False,
            }
            for key in DIMENSION_KEYS
        ],
        "needs_followup": False,
        "followup_focus": "",
        "top_gap": "本题未作答，缺少可评估的证据；面试中可以先说明边界，再给最接近的真实经验。",
        "answer_summary": "选择跳过本题。",
        "next_focus": "",
        "skipped": True,
    }


def non_substantive_evaluation_payload(answer_text: str = "", *, boundary_only: bool = False) -> dict[str, Any]:
    """A filler/non-answer (or boundary-only reply) is saved but not scored."""
    clip = " ".join(str(answer_text or "").split())[:24] or "（空）"
    if boundary_only:
        reason = "这次只说明了边界，还没有展开自己具体做过的部分；先不计分，也不当成能力短板。"
        top_gap = "你诚实说明了这部分不是自己负责的，这比编造经历更好。这道题先不计分，也不把它当成短板；可以先看通用参考答法，再换成自己真实负责的部分重答。"
        summary = f"只说明了边界「{clip}」，还没有展开自己实际做过的事。"
    else:
        reason = "这次回应还没有展开具体做法，先不计分，也不当成短板或计入低分。"
        top_gap = "这几次回应还没有说明具体做法或事实，先不打分，也不因此推断你的能力。可以先看通用参考答法，下一次再按真实经历重答。"
        summary = f"回应过「{clip}」，暂时还没有展开具体做法。"
    return {
        "dimensions": [
            {
                "dimension": key,
                "score": None,
                "reason": reason,
                "evidence_quote": "",
                "evidence_verified": False,
            }
            for key in DIMENSION_KEYS
        ],
        "claims": [],
        "contradictions": [],
        "needs_followup": False,
        "followup_focus": "",
        "top_gap": top_gap,
        "answer_summary": summary,
        "next_focus": "",
        "skipped": False,
        "non_substantive": True,
        "boundary_only": boundary_only,
    }


def aggregate_dimensions(evaluations: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[int]] = {k: [] for k in DIMENSION_KEYS}
    quotes: dict[str, list[dict[str, Any]]] = {k: [] for k in DIMENSION_KEYS}
    missing: dict[str, int] = {k: 0 for k in DIMENSION_KEYS}
    for record in evaluations:
        payload = record.get("payload", record)
        if record.get("skipped") or payload.get("skipped") or payload.get("evaluation_failed") or payload.get("non_substantive"):
            continue
        for dim in payload.get("dimensions", []):
            key = dim.get("dimension")
            if key not in buckets:
                continue
            score = dim.get("score")
            if isinstance(score, (int, float)) and not isinstance(score, bool):
                buckets[key].append(int(score))
            quote = dim.get("evidence_quote", "")
            if dim.get("evidence_verified") and quote:
                if not any(q["quote"] == quote for q in quotes[key]):
                    quotes[key].append({
                        "quote": quote,
                        "main_index": record.get("main_index"),
                        "is_followup": bool(record.get("is_followup")),
                    })
            else:
                missing[key] += 1
    result: dict[str, dict[str, Any]] = {}
    for key in DIMENSION_KEYS:
        scores = buckets[key]
        result[key] = {
            "key": key,
            "label": DIMENSION_META[key]["label"],
            "short": DIMENSION_META[key]["short"],
            "question": DIMENSION_META[key]["question"],
            "score": round(sum(scores) / len(scores), 1) if scores else None,
            "samples": len(scores),
            "missing_evidence_count": missing[key],
            "evidence": quotes[key][:4],
        }
    return result


def overall_from_dimensions(dimensions: dict[str, dict[str, Any]]) -> tuple[float | None, str, str]:
    values = [float(v["score"]) for v in dimensions.values() if v["score"] is not None]
    if not values:
        return None, "本轮未评分", "这些回应还没有展开具体做法，所以先不打分，也不当成短板。可以先看参考答法，下一次再换成自己的真实经历试一试。"
    avg = round(sum(values) / len(values), 1)
    if avg >= 4.2:
        return avg, "表达扎实", "回答有证据也有取舍，下一步重点练压力追问下的稳定性。"
    if avg >= 3.2:
        return avg, "基础具备 · 证据待补强", "方向基本正确，补齐关键指标与个人贡献后会更有说服力。"
    if avg >= 2.2:
        return avg, "框架初显 · 深度不足", "能讲到做法，但取舍、结果或边界还经不起连续追问。"
    return avg, "需要系统重练", "先把真实项目事实和一条清晰主线梳理出来，再练表达。"


def sanitize_better_answer(text: str, candidate_source: str) -> tuple[str, list[str]]:
    """Replace any Arabic number absent from candidate materials with a placeholder."""
    allowed = {m.group(0).replace(",", "") for m in re.finditer(r"\d[\d,]*(?:\.\d+)?", candidate_source)}
    replaced: list[str] = []

    def _sub(match: re.Match[str]) -> str:
        token = match.group(0)
        normalized = token.replace(",", "")
        if normalized in allowed:
            return token
        replaced.append(token)
        return PLACEHOLDER

    sanitized = re.sub(r"\d[\d,]*(?:\.\d+)?", _sub, text)
    sanitized = re.sub(
        r"(\[请补真实数据\])(?:\s*(?:-|~|～|至|到|/)\s*\1)+", r"\1", sanitized
    )
    return sanitized, replaced


def placeholder_count(text: str) -> int:
    return text.count(PLACEHOLDER)


def list_placeholder_markers(text: str) -> list[str]:
    return [PLACEHOLDER] if PLACEHOLDER in text else []


def contains_unbacked_number(text: str, candidate_source: str) -> list[str]:
    allowed = {m.group(0).replace(",", "") for m in re.finditer(r"\d[\d,]*(?:\.\d+)?", candidate_source)}
    return [
        m.group(0) for m in re.finditer(r"\d[\d,]*(?:\.\d+)?", text)
        if m.group(0).replace(",", "") not in allowed
    ]


def humanize_public_text(text: str) -> str:
    """Remove internal jargon and speak to the learner directly."""
    out = str(text or "").strip()
    out = re.sub(r"^[#>*\-\s]+|[*_`]{1,3}", "", out)
    for old, new in (
        ("该候选人", "你"), ("候选人", "你"), ("求职者", "你"), ("该考生", "你"),
        ("考生", "你"), ("该学员", "你"), ("学员", "你"),
        ("本题", "这道题"), ("该题", "这道题"),
        ("AI 生成", "辅助整理"), ("AI生成", "辅助整理"),
        ("不能透露", "不必说明"), ("不得透露", "不必说明"),
    ):
        out = out.replace(old, new)
    out = re.sub(r"\s*\[请补真实数据\]\s*", "", out)
    out = out.replace("[](#)", "").strip(" \t\r\n")
    return out


def _sentences(text: str) -> list[str]:
    return [p for p in re.split(r"(?<=[。！？!?])|\n+", text) if p is not None]


def clean_public_narrative(text: str, candidate_source: str = "") -> str:
    """Drop any sentence that leaks a template marker, internal term or invented performance metric.

    Unlike the legacy `sanitize_better_answer`, this never emits a fill-in box.
    Plain counts such as question numbers or derived cohort sizes stay readable;
    unsupported percentages/timings remain guarded. Suggested answers use the
    stricter ``grounded_better_answer`` path.
    """
    cleaned = humanize_public_text(text)
    if not cleaned:
        return ""
    kept: list[str] = []
    for sentence in _sentences(cleaned):
        piece = sentence.strip()
        if not piece:
            continue
        if any(term.lower() in piece.lower() for term in META_TERMS):
            continue
        if candidate_source:
            # Narrative feedback often mentions question numbers or derived counts
            # (“32 条里剩下 29 条”). Only block invented performance metrics here;
            # suggested answers still go through the stricter grounded_better_answer path.
            allowed = {m.group(0).replace(",", "") for m in re.finditer(r"\d[\d,]*(?:\.\d+)?", candidate_source)}
            for metric in re.finditer(r"\d[\d,]*(?:\.\d+)?\s*(?:%|％|ms\b|毫秒|秒|分钟|小时|倍)", piece, flags=re.IGNORECASE):
                raw_num = re.match(r"\d[\d,]*(?:\.\d+)?", metric.group(0)).group(0)
                if raw_num.replace(",", "") not in allowed:
                    break
            else:
                kept.append(piece)
            continue
        kept.append(piece)
    out = "".join(kept).strip()
    out = out.replace("  ", " ")
    return out


def natural_better_answer(candidate_source: str) -> str:
    """Deterministic, first-person example that never invents facts or fill-in boxes."""
    compact = " ".join(str(candidate_source or "").split())
    if not compact or len(compact) < 16:
        return (
            "这道题我目前还没有能展开讲的真实经历，先如实说明自己不太了解，"
            "不勉强编答案；后面遇到过相近的任务，再按实际做过的事来回答。"
        )
    if len(compact) < 80 or re.search(r"不太?会|没(有)?做过|不了解|不清楚|不记得|没有经验|几乎没", compact):
        return (
            "这部分我接触得还比较浅，暂时没有太多能展开的真实经历。"
            "面试里如果被问到，我会先坦白目前了解多少，再用一段自己真正参与过的相近经历，"
            "讲清当时的任务、我亲自做了什么，以及最后实际做到哪一步。"
        )
    if len(compact) <= 220:
        return compact
    # Keep complete sentences from the candidate's own wording. No filler wrapper or invented facts.
    kept: list[str] = []
    size = 0
    for sentence in _sentences(compact):
        piece = sentence.strip()
        if not piece:
            continue
        if kept and size + len(piece) > 200:
            break
        if not kept and len(piece) > 200:
            piece = piece[:190].rstrip("，、；;：: ") + "。"
        kept.append(piece)
        size += len(piece)
    return "".join(kept).strip() or compact


def grounded_better_answer(raw: str, candidate_source: str) -> tuple[str, list[str], bool]:
    """Return a clean spoken answer; reject template markers and unsupported numbers.

    Returns (text, violations_removed, used_fallback).
    """
    raw = str(raw or "").strip()
    violations = contains_unbacked_number(raw, candidate_source)
    if PLACEHOLDER in raw or any(t in raw for t in ("请补真实数据", "[", "]", "___")):
        violations = violations or ["fill_in_marker"]
    if violations or len(raw) < 16:
        return natural_better_answer(candidate_source), violations or ["empty_or_short"], True
    cleaned = humanize_public_text(raw)
    # Keep only sentences without internal terms; unsupported numbers already rejected.
    kept = "".join(s for s in _sentences(cleaned) if s.strip() and not any(t.lower() in s.lower() for t in META_TERMS)).strip()
    if len(kept) < 16:
        return natural_better_answer(candidate_source), ["internal_meta_terms"], True
    return kept, [], False


def norm_ws(text: str) -> str:
    return re.sub(r"\s+", "", text or "")
