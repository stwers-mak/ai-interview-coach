from __future__ import annotations

import tempfile
from pathlib import Path

from app import guardrails
from app.reference_answers import reference_answer_for
from tests.conftest import answer, start
from tests.test_adaptive import ANSWERS, make_client


def test_answer_classifier_keeps_honest_boundaries_unscored():
    for text in ("我不会。", "不知道", "没做过", "这部分不是我做的。", "这不是我负责的。", "我不知道，这部分不是我做的。"):
        assert guardrails.classify_answer(text) in {"non_answer", "boundary"}, text
    assert guardrails.classify_answer("我不会，这部分不是我写的。") == "boundary"
    # A real contribution alongside a limited boundary remains a substantive attempt.
    for text in (
        "我只做了前端，后端不是我写的。",
        "我没做过这个，但我负责接口联调和压测，发现了超时问题。",
        "我负责接口层，把它从2秒优化到500毫秒。",
    ):
        assert guardrails.classify_answer(text) == "substantive", text


def test_reference_answers_cover_common_unanswered_questions():
    tradeoff = reference_answer_for("在这个项目里，你当时最关键的技术选择是什么？还考虑过哪些方案，最后为什么这样选、怎么验证？", "AI 应用开发工程师（校招）")
    assert "以工单助手的意图与工具选择为例" in tradeoff and "备选方案" in tradeoff and "通用" in tradeoff
    boundary = reference_answer_for("当时有没有你明确不做的部分，或遇到失败、越界的情况？你是怎么发现并处理的？", "AI 应用开发工程师（校招）")
    assert "待确认卡片" in boundary and "转人工" in boundary and "通" in boundary
    debugging = reference_answer_for("项目上线后遇到过最难定位的一次故障是什么？你具体怎么查、最后怎么修，修复后怎么验证？", "AI 应用开发工程师（校招）")
    assert "429" in debugging and "指数退避" in debugging and "通用" in debugging


def test_all_non_substantive_answers_are_unscored_not_pushed_or_criticized():
    with tempfile.TemporaryDirectory() as d, make_client(Path(d)) as client:
        sample = client.get("/api/samples").json()["samples"][0]
        s = start(client, sample)
        sid = s["id"]
        asked_targets = [s["messages"][-1]["meta"]["target_competency_id"]]
        replies = ["我不会，这部分不是我写的。", "不知道", "嗯……", "1"]
        for i, text in enumerate(replies):
            s = answer(client, sid, text)
            assert not s["adaptive"]["claims"]
            assert not s["adaptive"]["probes"]
            if i < len(replies) - 1:
                assert s["status"] == "active"
                q = s["messages"][-1]
                assert q["kind"] == "question" and not q["is_followup"]
                assert q["meta"]["action"] != "probe_followup" and q["meta"]["target_gap_id"] == ""
                asked_targets.append(q["meta"]["target_competency_id"])
            else:
                assert s["status"] == "completed"
        assert len(set(asked_targets)) == 4  # no empty topic is asked a second time

        report = s["report"]
        assert report["overall"]["score"] is None and report["overall"]["band_label"] == "本轮未评分"
        assert report["stats"]["answered_turns"] == 0
        assert report["stats"]["non_substantive_turns"] == 4
        assert report["stats"]["boundary_only_turns"] == 1
        assert report["priority_improvements"] == [] and report["strengths"]
        assert len(report["questions"]) == 4
        assert all(q["unscored"] and q["average_score"] is None and q["better_answer"] == "" for q in report["questions"])
        assert all(len(q["reference_answer"]) > 120 for q in report["questions"])
        counts = report["strategy"]["summary"]["action_counts"]
        assert counts.get("probe_followup", 0) == 0 and counts.get("wrap_up") == 1
        last = report["strategy"]["timeline"][-1]
        assert last["action"] == "wrap_up" and "没有聊出具体经历" in last["reason"]
        assert "聊得比较具体" not in last["reason"]

        md = client.get(f"/api/sessions/{sid}/report.md").text
        assert "**— / 5 · 本轮未评分**" in md and "**参考答法（通用示例，不是你的经历）**" in md
        assert "聊得比较具体" not in md and "[]" not in md and "占位" not in md
        assert "## 优先改进\n\n- 本轮还没有形成可评分的回答" in md


def test_one_honest_followup_does_not_add_a_low_score_or_another_probe():
    with tempfile.TemporaryDirectory() as d, make_client(Path(d)) as client:
        s = start(client, client.get("/api/samples").json()["samples"][0])
        sid = s["id"]
        s = answer(client, sid, ANSWERS[0])
        assert s["messages"][-1]["is_followup"] is True
        claims_before = len(s["adaptive"]["claims"])
        probes_before = [p["id"] for p in s["adaptive"]["probes"] if p["status"] in {"open", "asked"}]
        assert probes_before
        s = answer(client, sid, "这部分确实不是我做的，我不会。")
        assert s["adaptive"]["claims"] and len(s["adaptive"]["claims"]) == claims_before
        assert not [p for p in s["adaptive"]["probes"] if p["status"] in {"open", "asked"}]
        assert len(s["adaptive"]["probes"]) == len(probes_before)
        last = s["adaptive"]["strategy"]["timeline"][-1]
        assert last["action"] != "probe_followup"
        assert s["status"] == "completed" or (s["messages"][-1]["kind"] == "question" and not s["messages"][-1]["is_followup"])
