"""Render a completed interview report as portable Markdown."""
from __future__ import annotations

from typing import Any

from .schemas import DIMENSION_KEYS


def _fmt_score(value: Any) -> str:
    return "—" if value is None else f"{float(value):.1f}"


def report_to_markdown(snapshot: dict[str, Any]) -> str:
    report = snapshot.get("report")
    if not report:
        return ""
    role = report.get("role_title", "技术岗模拟面试")
    overall = report.get("overall", {})
    stats = report.get("stats", {})
    lines: list[str] = [
        f"# 追问 · 面试复盘｜{role}",
        "",
        f"- 生成时间：{report.get('generated_at', '')}",
        f"- 复盘范围：{'提前结束（部分复盘）' if report.get('is_partial') else '完整一轮'}",
        f"- 有效作答：{stats.get('answered_turns', 0)} 次｜主问题：{stats.get('main_questions', 0)} 道"
        + (f"｜未计分说明：{stats.get('non_substantive_turns', 0)} 次" if stats.get("non_substantive_turns") else ""),
        "",
        "## 综合表现",
        "",
        f"**{_fmt_score(overall.get('score'))} / 5 · {overall.get('band_label', '')}**",
        "",
        overall.get("summary", ""),
        "",
        "## 四个维度",
        "",
        "| 维度 | 平均分（1–5） | 考察的问题 | 回答里的原话 |",
        "|---|---:|---|---|",
    ]
    for dim in report.get("dimensions", []):
        quotes = dim.get("evidence", [])
        evidence_text = "；".join(f"“{q['quote']}”" for q in quotes[:2]) if quotes else "暂无可引用的回答"
        evidence_text = evidence_text.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {dim.get('label', '')} | {_fmt_score(dim.get('score'))} | {dim.get('question', '')} | {evidence_text} |")
    lines += ["", "## 做得好的地方", ""]
    lines += [f"- {s}" for s in report.get("strengths", [])] or ["- 暂无"]
    lines += ["", "## 优先改进", ""]
    improvements = report.get("priority_improvements", [])
    if improvements:
        for idx, item in enumerate(improvements, 1):
            lines += [f"### {idx}. {item.get('title', '')}", "", f"- 为什么：{item.get('why', '')}", f"- 下次怎么做：{item.get('next_action', '')}", ""]
    else:
        lines += ["- 本轮还没有形成可评分的回答，不针对未答出来的内容写批评；先看下方逐题参考答法。", ""]
    strategy = report.get("strategy") or {}
    if strategy:
        s_summary = strategy.get("summary") or {}
        coverage = strategy.get("coverage") or []
        label_by_id = {c.get("id"): c.get("competency_label", "") for c in coverage}
        action_labels = s_summary.get("action_labels") or {}
        counts = s_summary.get("action_counts") or {}
        action_text = "、".join(f"{action_labels.get(k, k)} {v} 次" for k, v in counts.items() if v)
        lines += [
            "## 这场面试怎样推进",
            "",
            "> 不是照固定模板问到底：每次先看你上一轮拿出的证据，再决定追问、换一个能力点，或收束进入复盘。",
            "",
            f"- 本轮这样安排：{action_text or '根据你的回答逐步推进'}。",
            f"- 每道主问题最多追问一层；这次有 {len([x for x in strategy.get('timeline') or [] if x.get('action') == 'probe_followup'])} 次追问用来补充关键细节。",
            "",
            "### 能力点聊到了哪一步",
            "",
            "| 能力点 | 当前情况 | 说明 |",
            "|---|---|---|",
        ]
        for item in coverage:
            asked = int(item.get("main_asked", 0) or 0) + int(item.get("followups_asked", 0) or 0)
            answered = int(item.get("main_answered", 0) or 0) + int(item.get("followups_answered", 0) or 0)
            if asked == 0:
                note = "这次没有问到这一项。"
            elif answered == 0:
                note = f"已提问 {asked} 次，还没有形成具体回答。"
            else:
                note = f"已作答 {answered} 次，其中 {int(item.get('positive_turns', 0) or 0)} 次讲出了具体做法或结果。"
            lines.append(f"| {item.get('competency_label', '')} | {item.get('label', '')} | {note} |")
        lines += ["", "### 为什么这样问", "", "| 次序 | 安排 | 能力点 | 考虑 |", "|---:|---|---|---|"]
        for idx, item in enumerate(strategy.get("timeline") or [], 1):
            target_label = label_by_id.get(item.get("target_competency_id"), "汇总证据并复盘")
            action_label = action_labels.get(item.get("action"), item.get("action", ""))
            reason = str(item.get("reason", "")).replace("|", "\\|").replace("\n", " ")
            lines.append(f"| {idx} | {action_label} | {target_label} | {reason} |")
        lines.append("")
    ledger = report.get("ledger") or {}
    if ledger:
        coverage = ledger.get("coverage") or []
        label_by_id = {c.get("id"): c.get("competency_label", "") for c in coverage}
        lines += [
            "## 回答里的依据",
            "",
            "这里只引用你回答中确实说过的话；说得多，不等于每一处都讲清楚了。",
            "",
            "### 可以回查的原话",
            "",
        ]
        claims = ledger.get("claims") or []
        if claims:
            lines += ["| 能力点 | 来自哪次回答 | 原话 | 还可以补什么 |", "|---|---|---|---|"]
            for item in claims:
                quote = str(item.get("quote", "")).replace("|", "\\|").replace("\n", " ")
                missing = str(item.get("missing", "") or "—").replace("|", "\\|").replace("\n", " ")
                claim_label = label_by_id.get(item.get("competency_id"), "")
                lines.append(f"| {claim_label} | {'追问回答' if item.get('is_followup') else '首次回答'} | “{quote}” | {missing} |")
        else:
            lines.append("- 暂时没有找到可以回查的具体事实。")
        lines += ["", "### 还没讲清的地方", ""]
        probes = ledger.get("open_probes") or []
        if probes:
            for item in probes:
                status = {"open": "待追问", "asked": "已追问", "unresolved": "已追问但仍未讲清", "skipped": "已跳过"}.get(item.get("status"), item.get("status", ""))
                target = label_by_id.get(item.get("competency_id"), item.get("competency_id", ""))
                lines.append(f"- {target}：{item.get('target_gap', '')}（{status}）")
        else:
            lines.append("- 暂无。")
        contradictions = ledger.get("contradictions") or []
        if contradictions:
            lines += ["", "### 待核实的前后矛盾", ""]
            for item in contradictions:
                lines.append(f"- {label_by_id.get(item.get('competency_id'), '')}：{item.get('description', '')}（状态：{item.get('status', '')}）")
        failures = ledger.get("evaluation_failures") or []
        if failures:
            lines += ["", "### 未计分的失败回合", ""]
            for item in failures:
                lines.append(f"- 第 {item.get('turn_id', '?')} 次作答：{item.get('reason', '这次回答未能完成分析')}；这次回答不计入分数。")
        lines.append("")
    lines += ["## 逐题拆解", ""]
    label_by_key = {d.get("key"): d.get("label", "") for d in report.get("dimensions", [])}
    for q in report.get("questions", []):
        lines += [f"### 第 {q.get('main_index')} 题｜{q.get('question', '')}", ""]
        unscored = bool(q.get("unscored")) or bool(q.get("skipped"))
        if q.get("skipped"):
            lines += ["- **作答情况**：这题先跳过了，没有作答。", ""]
        elif unscored:
            reason_text = {
                "boundary": "你诚实说明了没做过或不确定，这次不计分，也不会把它当成能力短板。",
                "non_answer": "这次回应还没有展开具体做法，先不计分，也不当成短板或写针对性批评。",
                "evaluation_failed": "评估服务这次没有完成，所以暂不计分；你的回应已经保留。",
            }.get(q.get("unscored_reason"), "这次回应还没有展开具体做法，先不计分。")
            lines += [f"- **作答情况**：{reason_text}", ""]
            if q.get("answers"):
                lines += ["**你的回应（不计分）**", ""]
                for a in q["answers"]:
                    lines += [f"> {a.replace(chr(10), ' ')}", ""]
        else:
            scores = " / ".join(f"{label_by_key.get(k, k)} {_fmt_score(q.get('score_summary', {}).get(k))}" for k in DIMENSION_KEYS)
            lines += [f"- **本题均值**：{_fmt_score(q.get('average_score'))} / 5（{scores}）", ""]
            if q.get("answers"):
                lines += ["**你的回答**", ""]
                for a in q["answers"]:
                    lines += [f"> {a.replace(chr(10), ' ')}", ""]
            if q.get("evidence"):
                lines += ["**回答里的原话**", ""]
                for e in q["evidence"]:
                    lines += [f"- {e.get('label', '')}：“{e.get('quote', '')}”"]
                lines.append("")
        lines += [f"**一句话结论**：{q.get('headline', '')}", "", f"**下一步怎么练**：{q.get('main_gap', '')}", ""]
        if unscored:
            reference = q.get("reference_answer", "")
            if reference:
                lines += ["**参考答法（通用示例，不是你的经历）**", "", reference, ""]
        elif q.get("better_answer"):
            lines += ["**换一种更清楚的说法（只重组你说过的事实）**", "", q.get("better_answer", ""), ""]
    lines += ["## 下一步训练清单", ""]
    lines += [f"- [ ] {item}" for item in report.get("next_training_plan", [])] or ["- [ ] 暂无"]
    return "\n".join(lines)
