from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture()
def client(tmp_path: Path):
    settings = Settings(api_key="", llm_mode="stub", db_path=tmp_path / "interview-test.db", daily_limit=50)
    app = create_app(settings=settings)
    with TestClient(app) as c:
        c.settings = settings
        yield c


def wait_session(client: TestClient, sid: str, *, until=lambda s: bool(s.get("can_answer")) or s.get("status") == "completed", timeout=15.0):
    deadline = time.time() + timeout
    snap = None
    while time.time() < deadline:
        r = client.get(f"/api/sessions/{sid}")
        assert r.status_code == 200, r.text
        snap = r.json()
        if snap["status"] == "failed":
            raise AssertionError(f"session failed: {snap.get('error')}")
        if until(snap):
            return snap
        time.sleep(0.03)
    raise AssertionError(f"timeout waiting for session {sid}: {snap and snap.get('status')}")


@pytest.fixture()
def sample(client: TestClient):
    data = client.get("/api/samples").json()["samples"][0]
    return data


def start(client: TestClient, sample) -> dict:
    r = client.post("/api/sessions", json={"jd_text": sample["jd_text"], "resume_text": sample["resume_text"]})
    assert r.status_code == 201, r.text
    return wait_session(client, r.json()["id"])


def answer(client: TestClient, sid: str, text: str) -> dict:
    r = client.post(f"/api/sessions/{sid}/answers", json={"text": text})
    assert r.status_code == 202, r.text
    return wait_session(client, sid)
