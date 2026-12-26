#!/usr/bin/env python
"""Drive one full interview through the HTTP API and print a compact quality check.

Usage (against a running server):
    .venv\\Scripts\\python.exe scripts\\real_smoke.py --base-url http://127.0.0.1:8012

By default this uses the fictional sample candidate from /api/samples. It performs a real
full-flow smoke (5 main questions, with optional follow-up) and consumes real model calls
when the server is in DeepSeek mode. No API key is read or printed by this script.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any


def call(base: str, method: str, path: str, payload: dict[str, Any] | None = None, timeout: float = 30.0):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        base + path, data=body, method=method,
        headers={"Content-Type": "application/json", "Accept": "application/json,text/markdown"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            raw = res.read().decode("utf-8")
            ctype = res.headers.get("content-type", "")
            return json.loads(raw) if "json" in ctype else raw
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        raise RuntimeError(f"{method} {path} -> HTTP {exc.code}: {detail[:500]}") from exc


# The candidate is fictional (林舟, 栖木售后工单助手). Numbers used here are from the
# sample resume, not invented for the smoke.
RICH_ANSWERS = [
    "我负责栖木售后工单助手，用 Python 和 FastAPI 做了知识库问答、查订单和工单草稿。我把流程拆成意图判断、检索、查订单、生成草稿、人工确认几个节点；查订单和建草稿都先返回待确认卡片，不让模型直接写业务库。目前做了 32 条离线回归集，其中 3 条只问政策却想建单的案例，我调整了提示词和路由后重跑同一批 32 条确认没有再跑偏。不足是没有做真实用户灰度和压测，上下文变长后的延迟也没有系统测过。",
    "最关键的技术取舍是先用段落切分、20 篇虚构售后制度文档和向量索引，把引用片段编号返回，而不是直接上自动建单。因为制度问答首先要可核验出处，写操作错了比慢一点代价大，所以我把查订单和建草稿都放在人工确认之后。代价是多了确认步骤、自动化程度低一些，但换来了每个结论能回到原文，失败时也容易回滚和定位。",
    "我排查过一次草稿误触发建单的 bad case：先复现那 3 条只问政策却被建议建单的问题，再按意图判断、检索、生成草稿逐节点核对，发现模型把“需要售后帮助”过度理解成“立即建单”。我改了提示词并增加路由约束，把写操作改成先返回待确认卡片；然后用原来同一批 32 条回归集重跑，确认这 3 条不再直接生成草稿。这个排查是离线复现，不是线上真实故障，数据规模也只有 32 条，边界我会如实说明。",
    "如果重做，我会优先补两件事：上下文变长时的延迟测试，以及真实用户灰度，因为目前只有 32 条离线回归，规模很小。另一个取舍是继续保留人工确认，不直接做全自动建单，原因是工单涉及真实业务改动，需要可追溯、可回滚。验证上我会记录每次改动前后的回归结果和失败案例，而不是只看演示效果。",
    "我会先给请求加幂等键，并在数据库层对业务键建唯一约束，重复或并发请求只落一条记录，后续返回第一次处理的结果。排查时先看入口请求量、唯一键冲突和写入延迟，区分重复提交、客户端重试和消息重复消费；验证时用同一条业务键做小规模并发回放，确认只写入 1 条记录再逐步放量，同时保留限流和回滚开关。这个方案目前还是设计推演，没有真实大流量验证。",
]
FOLLOWUP = (
    "我负责的是后端接口、检索流程和离线回归验证。具体动作一是按段落切分 20 篇虚构制度文档并建向量索引，回答返回引用片段编号；"
    "二是用 LangGraph 把意图判断、检索、查订单、生成草稿和人工确认串起来，写操作全部停在待确认卡片；"
    "三是做了 32 条离线回归集，发现 3 条只问政策却误建单的案例后调整提示词和路由，重跑全部 32 条，这 3 条不再跑偏。"
    "可验证的变化是误建单从 3 条降到 0 条（同一离线集），但还没有真实用户灰度和压测，上下文变长的延迟也未系统测量。"
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8012")
    parser.add_argument("--timeout", type=float, default=180.0, help="seconds per model step")
    parser.add_argument("--no-followup", action="store_true", help="skip the first thin answer")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    health = call(base, "GET", "/api/health")
    print("health:", {k: health.get(k) for k in ("provider", "provider_label", "model", "daily_used", "daily_limit")})
    sample = call(base, "GET", "/api/samples")["samples"][0]
    created = call(base, "POST", "/api/sessions", {"jd_text": sample["jd_text"], "resume_text": sample["resume_text"]})
    sid = created["id"]
    print("created:", sid, created["status"])

    def wait_snapshot(after_statuses: set[str] | None = None) -> dict[str, Any]:
        deadline = time.time() + args.timeout
        last = None
        while time.time() < deadline:
            snap = call(base, "GET", f"/api/sessions/{sid}")
            sig = (snap.get("status"), snap.get("can_answer"), bool(snap.get("report")))
            if sig != last and snap.get("status") != last:
                print("  state:", snap.get("status"), snap.get("status_label"))
                last = snap.get("status")
            if snap.get("status") == "failed":
                raise RuntimeError("session failed: " + str(snap.get("error")))
            if snap.get("can_answer") or snap.get("status") == "completed":
                return snap
            time.sleep(0.5)
        raise TimeoutError("timed out waiting for session step")

    snap = wait_snapshot()
    rich_index = 0
    for turn in range(1, 13):
        if snap.get("status") == "completed":
            break
        p = snap.get("progress") or {}
        q = next((m for m in reversed(snap.get("messages", [])) if m.get("role") == "assistant" and m.get("kind") == "question"), {})
        print(f"turn {turn}: main={p.get('current_main')} followup={p.get('current_is_followup')} Q={str(q.get('content', ''))[:78]}")
        if turn == 1 and not args.no_followup:
            text = "我负责栖木售后工单助手，用了 Python 和 FastAPI，做了知识库问答和工单草稿，整体跑通了主流程，效果还不错，但具体数据还需要整理。"
        elif p.get("current_is_followup"):
            text = FOLLOWUP
        else:
            text = RICH_ANSWERS[min(rich_index, len(RICH_ANSWERS) - 1)]
            rich_index += 1
        call(base, "POST", f"/api/sessions/{sid}/answers", {"text": text}, timeout=45)
        snap = wait_snapshot()

    if snap.get("status") != "completed":
        raise RuntimeError(f"not completed after 12 turns; status={snap.get('status')}")
    report = snap["report"]
    dims = {d["label"]: d["score"] for d in report.get("dimensions", [])}
    questions = report.get("questions", [])
    grounding = report.get("grounding", {})
    print("report:", {
        "role": report.get("role_title"),
        "overall": (report.get("overall") or {}).get("score"),
        "band": (report.get("overall") or {}).get("band_label"),
        "dimensions": dims,
        "main_questions": len(questions),
        "effective_answers": (report.get("stats") or {}).get("answered_turns"),
        "followup_answers": sum(max(0, len(q.get("answers", [])) - 1) for q in questions),
        "placeholders": grounding.get("placeholders_in_better_answers"),
        "replaced_numbers": grounding.get("replaced_unbacked_numbers"),
    })
    md = call(base, "GET", f"/api/sessions/{sid}/report.md", timeout=45)
    print("markdown_chars:", len(md), "has_four_dimensions:", all(label in md for label in dims))
    # Checks that guardrails kept evidence and placeholders intact.
    assert len(report.get("dimensions", [])) == 4
    assert len(questions) == 5
    assert all(q.get("headline") and q.get("main_gap") for q in questions)
    assert len(md) > 1000
    assert not snap.get("error")
    print("REAL SMOKE OK")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print("REAL SMOKE FAILED:", type(exc).__name__, str(exc)[:1500], file=sys.stderr)
        raise SystemExit(1)
