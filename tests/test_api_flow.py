from __future__ import annotations

from conftest import answer, start, wait_session


def test_static_app_and_health_and_samples(client):
    index = client.get("/")
    assert index.status_code == 200
    assert "追问" in index.text and "/static/app.js" in index.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/favicon.svg").status_code == 200
    health = client.get("/api/health").json()
    assert health["ok"] is True
    assert health["provider"] == "stub"
    assert health["max_main_questions"] == 5
    assert health["model"] == "stub"
    samples = client.get("/api/samples").json()["samples"]
    assert len(samples) == 3
    assert all(s["title"] and len(s["jd_text"]) > 100 and len(s["resume_text"]) > 100 for s in samples)
    # Demo material is clearly labeled as an example without sounding like a disclaimer.
    assert "示例" in samples[0]["jd_text"] and "示例" in samples[0]["resume_text"]
    assert all("虚构" not in s["jd_text"] and "虚构" not in s["resume_text"] for s in samples)


def test_validation_errors_are_human_readable(client, sample):
    short = client.post("/api/sessions", json={"jd_text": "太短了", "resume_text": sample["resume_text"]})
    assert short.status_code == 422
    assert "内容太短" in short.json()["detail"]
    blank = client.post("/api/sessions", json={"jd_text": " " * 40, "resume_text": sample["resume_text"]})
    assert blank.status_code == 422
    missing = client.post("/api/sessions", json={"jd_text": sample["jd_text"]})
    assert missing.status_code == 422
    assert client.delete("/api/sessions/itv_does_not_exist").status_code == 404
    assert client.get("/api/sessions/itv_does_not_exist").json()["detail"] == "面试会话不存在。"
    assert client.get("/api/sessions/itv_does_not_exist/events").status_code == 404


def test_full_flow_with_followup_report_and_markdown(client, sample):
    first = start(client, sample)
    sid = first["id"]
    assert first["status"] == "active" and first["can_answer"] is True
    assert first["analysis"]["role_title"] == "AI 应用开发工程师（校招）"
    assert len(first["messages"]) == 1 and first["progress"]["total_main"] == 5
    assert {t["agent"] for t in first["trace"]} >= {"job_analyst", "interviewer"}

    # Empty / oversized answers are rejected before touching the live turn.
    empty = client.post(f"/api/sessions/{sid}/answers", json={"text": "   "})
    assert empty.status_code == 422
    too_long = client.post(f"/api/sessions/{sid}/answers", json={"text": "字" * 4001})
    assert too_long.status_code == 422

    thin = "我负责售后工单助手项目，用了 Python 和 FastAPI，做了知识库问答和工具调用，整体效果还不错，但具体数据还需要整理。"
    snap = answer(client, sid, thin)
    assert snap["progress"]["current_is_followup"] is True
    followup_q = snap["messages"][-1]
    assert followup_q["is_followup"] is True and followup_q["meta"]["probe_reason"]

    followup = (
        "我负责把流程拆成意图判断、检索、查订单、生成草稿和人工确认五个节点。我先跑了 32 条离线回归集，发现 3 条只问政策却误触发建单的 bad case；"
        "因为写操作风险更高，我调整提示词和路由，把查订单与建草稿都改成先返回待确认卡片，之后重跑同一批 32 条用例。边界是目前只做了离线验证，没有真实用户灰度和压测。"
    )
    snap = answer(client, sid, followup)
    assert snap["progress"]["current_is_followup"] is False
    assert snap["progress"]["current_main"] == 2
    assert snap["progress"]["answered_main"] == 1

    remaining = [
        "最关键取舍是先用段落切分、20 篇虚构制度和向量索引并把引用片段编号返回，而不是直接自动建单。因为制度问答首先要可核验出处，写操作代价更大，所以把它放在人工确认之后。代价是多一步确认，但换来可追溯和可回滚；我用 32 条离线回归集验证。",
        "我排查过草稿误触发建单的问题：先复现 3 条只问政策却建单的案例，再按意图、检索、草稿逐节点核对，发现模型把需要帮助理解成立即建单。我改提示词并加路由约束，把写操作改为待确认卡片，然后重跑同一批 32 条确认不再直接生成草稿；这不是线上故障，范围只到离线集。",
        "重做时我会优先补上下文变长时的延迟测试和真实用户灰度，因为目前只有 32 条离线回归、没有压测。取舍上继续保留人工确认，不直接全自动建单，因为涉及真实写操作，需要可追溯和可回滚。验证上我会记录修改前后的回归结果和失败案例，而不是只看演示。",
        "我会先给请求加幂等键，并在数据库层对业务键建唯一约束，重复请求只写入一次，后续返回第一次处理结果。排查时看入口请求量、唯一键冲突和写入延迟，区分客户端重试、重复提交和重复消费；上线前用同一业务键做并发回放，验证只写入 1 条记录，再逐步放量并保留限流和回滚开关。这个方案目前还是设计推演，没有真实大流量验证。",
    ]
    for text in remaining:
        assert snap["status"] == "active"
        snap = answer(client, sid, text)
    assert snap["status"] == "completed", snap.get("error")
    assert snap["report"] and snap["error"] is None

    report = snap["report"]
    assert report["role_title"] == "AI 应用开发工程师（校招）"
    assert len(report["dimensions"]) == 4
    assert report["stats"]["main_questions"] == 5
    assert report["stats"]["answered_turns"] == 6
    assert report["is_partial"] is False
    assert {d["key"] for d in report["dimensions"]} == {"evidence", "depth", "structure", "credibility"}
    assert all(d["score"] is not None and d["samples"] == 6 for d in report["dimensions"])
    # Every displayed evidence quote must be an actual substring of what the user wrote.
    candidate_text = "\n".join([thin, followup, *remaining])
    for dim in report["dimensions"]:
        for ev in dim["evidence"]:
            assert ev["quote"] and ev["quote"] in candidate_text
    assert len(report["questions"]) == 5
    for q in report["questions"]:
        assert q["question"] and q["headline"] and q["main_gap"] and q["better_answer"]
    # Source numbers survive; an unbacked number from a rewrite is rejected and the wording is regenerated naturally.
    assert any("32" in q["better_answer"] for q in report["questions"])
    combined_better = "\n".join(q["better_answer"] for q in report["questions"])
    assert "[请补真实数据]" not in combined_better and "请补真实数据" not in combined_better
    assert "placeholder" not in report["grounding"]
    assert "占位符" not in combined_better and "不生成虚构经历示范" not in combined_better
    assert "本题考生" not in combined_better and "候选人" not in combined_better

    md = client.get(f"/api/sessions/{sid}/report.md")
    assert md.status_code == 200
    assert md.headers["content-type"].startswith("text/markdown")
    assert "attachment" in md.headers["content-disposition"]
    assert "# 追问 · 面试复盘" in md.text
    assert "## 四个维度" in md.text and "## 逐题拆解" in md.text
    assert "32" in md.text and "[请补真实数据]" not in md.text and "事实边界" not in md.text

    # Completed sessions are read-only at the answer endpoint.
    again = client.post(f"/api/sessions/{sid}/answers", json={"text": "再答一次"})
    assert again.status_code == 409
    # History list keeps compact status and report summary.
    listed = client.get("/api/sessions?limit=12").json()["sessions"]
    assert listed[0]["id"] == sid and listed[0]["status"] == "completed"
    assert listed[0]["overall_score"] is not None
    assert client.delete(f"/api/sessions/{sid}").json() == {"deleted": True}
    assert client.get(f"/api/sessions/{sid}").status_code == 404


def test_skip_keeps_zero_weight_and_finish_early_gives_partial_report(client, sample):
    first = start(client, sample)
    sid = first["id"]
    r = client.post(f"/api/sessions/{sid}/skip")
    assert r.status_code == 202
    snap = wait_session(client, sid)
    assert snap["status"] == "active" and snap["progress"]["current_main"] == 2
    assert any(m["role"] == "user" and m["kind"] == "skip" for m in snap["messages"])
    assert snap["messages"][-1]["role"] == "assistant" and snap["messages"][-2]["kind"] == "skip"

    # One valid answer, then finish early: only answered material gets a real score.
    snap = answer(client, sid, "我负责接口层，把原来的同步流程改成异步队列，并把超时从 30 秒缩短到 5 秒，重试 2 次；上线前用 10 个并发请求压测，确认失败不会丢单。")
    assert snap["status"] == "active"
    r = client.post(f"/api/sessions/{sid}/finish")
    assert r.status_code == 202
    snap = wait_session(client, sid)
    assert snap["status"] == "completed"
    report = snap["report"]
    assert report["is_partial"] is True
    assert report["stats"]["answered_turns"] == 1
    assert report["overall"]["score"] is not None
    q1 = report["questions"][0]
    assert q1.get("skipped") is True
    assert q1.get("average_score") is None
    assert q1.get("unscored") is True
    # Skipped questions get no fabricated personal rewrite; they show a general example instead.
    assert q1.get("better_answer", "") == ""
    assert "企业知识库问答与工单助手" in q1.get("reference_answer", "")
    # Skipped question contributes no evidence or score; one effective answer is scored.
    assert all(d["samples"] == 1 for d in report["dimensions"])
    assert report["questions"][1]["answers"]
    # Partial report covers only the questions actually asked; no padding with future questions.
    assert len(report["questions"]) == 2
    assert report["stats"]["main_questions"] == 2
    assert report["stats"]["skipped_turns"] == 1
    md = client.get(f"/api/sessions/{sid}/report.md").text
    assert "提前结束（部分复盘）" in md
    assert "这题先跳过了" in md
    assert "参考答法（通用示例，不是你的经历）" in md


def test_all_skipped_report_is_not_scored_as_zero_or_fabricated(client, sample):
    first = start(client, sample)
    sid = first["id"]
    for _ in range(5):
        r = client.post(f"/api/sessions/{sid}/skip")
        if r.status_code == 409:
            break
        assert r.status_code == 202
        snap = wait_session(client, sid)
        if snap["status"] == "completed":
            break
    else:
        snap = wait_session(client, sid)
    assert snap["status"] == "completed"
    report = snap["report"]
    assert report["stats"]["answered_turns"] == 0
    assert report["overall"]["score"] is None
    assert all(d["score"] is None and d["samples"] == 0 for d in report["dimensions"])
    assert all(q.get("skipped") for q in report["questions"])
    assert report["is_partial"] is False
    # Markdown should show an em dash, never 0.0, for missing score.
    md = client.get(f"/api/sessions/{sid}/report.md").text
    assert "**— / 5" in md
