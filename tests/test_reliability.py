from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from app.config import Settings
from app.db import Database
from app.errors import LLMError
from app.llm import RealLLMClient
from app.main import create_app
from app.orchestrator import InterviewOrchestrator


def _settings(db_path: Path, **overrides) -> Settings:
    values = dict(api_key="", llm_mode="stub", db_path=db_path, daily_limit=50)
    values.update(overrides)
    return Settings(**values)


def test_startup_releases_only_sessions_orphaned_while_busy(tmp_path: Path):
    db = Database(tmp_path / "recover.db")
    busy_ids = []
    for status in ("preparing", "evaluating", "synthesizing"):
        sid = f"itv_busy_{status}"
        busy_ids.append(sid)
        db.create_session(sid, "岗位要求：" + "真实业务与工程能力。" * 8, "经历：" + "我负责真实项目并验证结果。" * 6)
        db.update_session(sid, status=status)
    db.reserve_llm_call("2026-12-26", busy_ids[0], "analyst", "analyze_job", "deepseek-chat", 50)
    untouched = {}
    for status in ("active", "completed", "failed"):
        sid = f"itv_ok_{status}"
        untouched[status] = sid
        db.create_session(sid, "岗位要求：" + "真实业务与工程能力。" * 8, "经历：" + "我负责真实项目并验证结果。" * 6)
        db.update_session(sid, status=status, error="已有错误" if status == "failed" else None)

    app = create_app(settings=_settings(tmp_path / "recover.db"), db=db)
    # Importing/creating the app is side-effect free; recovery belongs to server startup.
    assert db.get_session(busy_ids[0])["status"] == "preparing"

    with TestClient(app) as client:
        assert [c["status"] for c in db.usage_for_session(busy_ids[0])] == ["interrupted"]
        for sid in busy_ids:
            snap = client.get(f"/api/sessions/{sid}").json()
            assert snap["status"] == "failed"
            assert snap["can_answer"] is False and snap["can_skip"] is False and snap["can_finish"] is False
            assert "中断" in snap["error"] and "重新开始" in snap["error"]
            events = db.get_events_since(sid)
            assert any(e["type"] == "session.status" and e["payload"]["status"] == "failed" for e in events)
            assert any(e["type"] == "session.failed" for e in events)
            # The user can now remove the interrupted record instead of being locked out.
            assert client.delete(f"/api/sessions/{sid}").status_code == 200
            assert client.get(f"/api/sessions/{sid}").status_code == 404

        for status, sid in untouched.items():
            snap = db.get_session(sid)
            assert snap["status"] == status
            assert snap["error"] == ("已有错误" if status == "failed" else None)


def test_sse_replays_more_than_one_page_without_waiting_for_a_new_wake(tmp_path: Path):
    db = Database(tmp_path / "sse.db")
    db.create_session("itv_sse", "岗位要求：" + "真实业务与工程能力。" * 8, "经历：" + "我负责真实项目并验证结果。" * 6)
    db.update_session("itv_sse", status="completed")
    for i in range(205):
        db.add_event("itv_sse", "agent.completed", {"i": i})
    orch = InterviewOrchestrator(_settings(tmp_path / "sse.db"), db=db)

    async def collect():
        return [chunk async for chunk in orch.stream_events("itv_sse", 0)]

    started = time.monotonic()
    chunks = asyncio.run(asyncio.wait_for(collect(), timeout=1.5))
    assert len(chunks) == 205
    assert '"i":204' in chunks[-1]
    assert time.monotonic() - started < 1.5


class _TinyOutput(BaseModel):
    ok: bool


class _FakeResponse:
    def __init__(self, status_code: int, body: dict | None = None):
        self.status_code = status_code
        self.text = '{"error":{"message":"simulated provider failure"}}'
        self._body = body or {}

    def json(self):
        return self._body


def _patch_provider(monkeypatch, response: _FakeResponse):
    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            return response

    monkeypatch.setattr("app.llm.httpx.AsyncClient", FakeAsyncClient)


def _run_generate(llm: RealLLMClient):
    return asyncio.run(
        llm.generate(
            session_id="itv_ledger",
            agent="analyst",
            step="analyze_job",
            messages=[{"role": "user", "content": "return json"}],
            response_model=_TinyOutput,
        )
    )


@pytest.mark.parametrize(
    ("http_status", "expected_status"),
    [(401, "auth_error"), (403, "auth_error"), (400, "http_error")],
)
def test_real_llm_finalizes_ledger_on_auth_and_nonretryable_http_errors(
    tmp_path: Path, monkeypatch, http_status: int, expected_status: str
):
    settings = _settings(tmp_path / "ledger.db", api_key="test-key", llm_mode="real", daily_limit=10)
    db = Database(settings.db_path)
    llm = RealLLMClient(settings, db)
    _patch_provider(monkeypatch, _FakeResponse(http_status))

    with pytest.raises(LLMError) as exc_info:
        _run_generate(llm)
    assert exc_info.value.__class__ is LLMError
    calls = db.usage_for_session("itv_ledger")
    assert len(calls) == 1
    assert calls[0]["status"] == expected_status
    assert calls[0]["status"] != "started"


@pytest.mark.parametrize("http_status", [429, 500, 503])
def test_real_llm_retryable_http_errors_finish_both_attempts(tmp_path: Path, monkeypatch, http_status: int):
    settings = _settings(tmp_path / "ledger-retry.db", api_key="test-key", llm_mode="real", daily_limit=10)
    db = Database(settings.db_path)
    llm = RealLLMClient(settings, db)
    _patch_provider(monkeypatch, _FakeResponse(http_status))

    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr("app.llm.asyncio.sleep", no_sleep)
    with pytest.raises(LLMError, match="稍后重试"):
        _run_generate(llm)
    calls = db.usage_for_session("itv_ledger")
    assert [c["status"] for c in calls] == ["http_retryable", "http_error"]


def test_real_llm_success_still_records_usage_and_parses(tmp_path: Path, monkeypatch):
    settings = _settings(tmp_path / "ledger-ok.db", api_key="test-key", llm_mode="real", daily_limit=10)
    db = Database(settings.db_path)
    body = {
        "choices": [{"message": {"content": '{"ok": true}'}}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 3},
    }
    _patch_provider(monkeypatch, _FakeResponse(200, body))
    result = _run_generate(RealLLMClient(settings, db))
    assert result == {"ok": True}
    calls = db.usage_for_session("itv_ledger")
    assert len(calls) == 1 and calls[0]["status"] == "ok"
    assert calls[0]["prompt_tokens"] == 12 and calls[0]["completion_tokens"] == 3


def test_session_history_pages_reach_records_beyond_the_first_twelve(tmp_path: Path):
    settings = _settings(tmp_path / "history.db")
    db = Database(settings.db_path)
    jd = "岗位要求：" + "真实业务与工程能力。" * 8
    resume = "经历：" + "我负责真实项目并验证结果。" * 6
    ids = [f"itv_history_{i:02d}" for i in range(30)]
    for sid in ids:
        db.create_session(sid, jd, resume)
        db.update_session(sid, status="completed")
    app = create_app(settings=settings, db=db)
    with TestClient(app) as client:
        first = client.get("/api/sessions?limit=12").json()["sessions"]
        second = client.get("/api/sessions?limit=12&offset=12").json()["sessions"]
        tail = client.get("/api/sessions?limit=12&offset=24").json()["sessions"]
        beyond = client.get("/api/sessions?limit=12&offset=36").json()["sessions"]
        assert [len(first), len(second), len(tail), len(beyond)] == [12, 12, 6, 0]
        seen = [item["id"] for item in first + second + tail]
        assert len(set(seen)) == 30 and set(seen) == set(ids)
        assert client.get("/api/sessions?limit=51").status_code == 422
        assert client.get("/api/sessions?offset=-1").status_code == 422
