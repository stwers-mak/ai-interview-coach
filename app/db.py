"""SQLite persistence for sessions, turns, evaluations, events and LLM calls.

No ORM: every statement is visible, WAL + short transactions keep concurrent
SSE readers cheap, and tests can point at an isolated temporary database.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .config import BUSY_STATUSES, utc_now
from .errors import ConflictError, LLMQuotaError, NotFoundError


SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
  id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  status TEXT NOT NULL,
  jd_text TEXT NOT NULL,
  resume_text TEXT NOT NULL,
  analysis_json TEXT,
  report_json TEXT,
  early_end INTEGER NOT NULL DEFAULT 0,
  error TEXT,
  pipeline_mode TEXT NOT NULL DEFAULT 'classic',
  adaptive_json TEXT
);
CREATE TABLE IF NOT EXISTS messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT NOT NULL,
  role TEXT NOT NULL,
  content TEXT NOT NULL,
  kind TEXT NOT NULL DEFAULT 'text',
  main_index INTEGER,
  is_followup INTEGER NOT NULL DEFAULT 0,
  meta_json TEXT,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
CREATE TABLE IF NOT EXISTS evaluations (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT NOT NULL,
  user_message_id INTEGER NOT NULL,
  assistant_message_id INTEGER,
  main_index INTEGER NOT NULL,
  is_followup INTEGER NOT NULL DEFAULT 0,
  skipped INTEGER NOT NULL DEFAULT 0,
  payload_json TEXT NOT NULL,
  needs_followup INTEGER NOT NULL DEFAULT 0,
  top_gap TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_eval_session ON evaluations(session_id, id);
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT NOT NULL,
  type TEXT NOT NULL,
  payload_json TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id, id);
CREATE TABLE IF NOT EXISTS agent_runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT NOT NULL,
  agent TEXT NOT NULL,
  step TEXT NOT NULL,
  label TEXT NOT NULL,
  summary TEXT NOT NULL,
  bullets_json TEXT NOT NULL DEFAULT '[]',
  duration_ms INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_agent_runs_session ON agent_runs(session_id, id);
CREATE TABLE IF NOT EXISTS llm_calls (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  day TEXT NOT NULL,
  session_id TEXT,
  agent TEXT NOT NULL,
  step TEXT NOT NULL,
  model TEXT NOT NULL,
  status TEXT NOT NULL,
  prompt_tokens INTEGER NOT NULL DEFAULT 0,
  completion_tokens INTEGER NOT NULL DEFAULT 0,
  latency_ms INTEGER NOT NULL DEFAULT 0,
  error TEXT,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_llm_calls_day ON llm_calls(day);
"""


def _j(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _parse(value: str | None, default: Any = None) -> Any:
    if value is None or value == "":
        return default
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return default


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.path), timeout=20)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA busy_timeout=8000")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(sessions)").fetchall()}
            if "pipeline_mode" not in columns:
                conn.execute("ALTER TABLE sessions ADD COLUMN pipeline_mode TEXT NOT NULL DEFAULT 'classic'")
            if "adaptive_json" not in columns:
                conn.execute("ALTER TABLE sessions ADD COLUMN adaptive_json TEXT")

    # ---- sessions ---------------------------------------------------------
    def create_session(self, session_id: str, jd_text: str, resume_text: str, *, pipeline_mode: str = "classic") -> None:
        now = utc_now()
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO sessions(id,created_at,updated_at,status,jd_text,resume_text,early_end,pipeline_mode) VALUES(?,?,?,?,?,?,0,?)",
                (session_id, now, now, "preparing", jd_text, resume_text, pipeline_mode),
            )

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        if not row:
            return None
        item = dict(row)
        item["analysis"] = _parse(item.pop("analysis_json"))
        item["report"] = _parse(item.pop("report_json"))
        item["adaptive"] = _parse(item.pop("adaptive_json", None))
        item["early_end"] = bool(item["early_end"])
        item["pipeline_mode"] = item.get("pipeline_mode") or "classic"
        return item

    def list_sessions(self, limit: int = 20, offset: int = 0) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT id,created_at,updated_at,status,jd_text,analysis_json,report_json,early_end,pipeline_mode,adaptive_json FROM sessions ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["analysis"] = _parse(item.pop("analysis_json"))
            item["report"] = _parse(item.pop("report_json"))
            item["adaptive"] = _parse(item.pop("adaptive_json", None))
            item["early_end"] = bool(item["early_end"])
            item["pipeline_mode"] = item.get("pipeline_mode") or "classic"
            result.append(item)
        return result

    def fail_busy_sessions(self, error: str) -> list[str]:
        """Mark sessions orphaned by a process restart as failed, never as completed."""
        now = utc_now()
        marks = ",".join("?" for _ in BUSY_STATUSES)
        with self.connect() as conn:
            rows = conn.execute(
                f"SELECT id FROM sessions WHERE status IN ({marks}) ORDER BY created_at, id",
                tuple(sorted(BUSY_STATUSES)),
            ).fetchall()
            if rows:
                conn.execute(
                    f"UPDATE sessions SET status='failed', error=?, updated_at=? WHERE status IN ({marks})",
                    (error, now, *sorted(BUSY_STATUSES)),
                )
            conn.execute(
                "UPDATE llm_calls SET status='interrupted', error=COALESCE(error, ?) WHERE status='started'",
                ("服务重启，调用记录未正常结束。",),
            )
        return [row["id"] for row in rows]

    def update_session(self, session_id: str, **fields: Any) -> None:
        allowed = {
            "status", "analysis_json", "report_json", "early_end", "error", "adaptive_json", "updated_at",
        }
        data: dict[str, Any] = {}
        for key, value in fields.items():
            if key not in allowed:
                raise ValueError(f"unsupported session field: {key}")
            data[key] = value
        data["updated_at"] = utc_now()
        sets = ", ".join(f"{k}=?" for k in data)
        with self.connect() as conn:
            cur = conn.execute(f"UPDATE sessions SET {sets} WHERE id=?", [*data.values(), session_id])
            if cur.rowcount == 0:
                raise NotFoundError("面试会话不存在。")

    def delete_session(self, session_id: str) -> None:
        with self.connect() as conn:
            with conn:
                conn.execute("DELETE FROM evaluations WHERE session_id=?", (session_id,))
                conn.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
                conn.execute("DELETE FROM events WHERE session_id=?", (session_id,))
                conn.execute("DELETE FROM agent_runs WHERE session_id=?", (session_id,))
                cur = conn.execute("DELETE FROM sessions WHERE id=?", (session_id,))
                if cur.rowcount == 0:
                    raise NotFoundError("面试会话不存在。")

    # ---- messages ---------------------------------------------------------
    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        kind: str = "text",
        main_index: int | None = None,
        is_followup: bool = False,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = utc_now()
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT INTO messages(session_id,role,content,kind,main_index,is_followup,meta_json,created_at) VALUES(?,?,?,?,?,?,?,?)",
                (session_id, role, content, kind, main_index, int(is_followup), _j(meta or {}), now),
            )
            msg = dict(conn.execute("SELECT * FROM messages WHERE id=?", (cur.lastrowid,)).fetchone())
        msg["is_followup"] = bool(msg["is_followup"])
        msg["meta"] = _parse(msg.pop("meta_json"), {})
        return msg

    def get_messages(self, session_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM messages WHERE session_id=? ORDER BY id", (session_id,)).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["is_followup"] = bool(item["is_followup"])
            item["meta"] = _parse(item.pop("meta_json"), {})
            result.append(item)
        return result

    def get_message(self, message_id: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM messages WHERE id=?", (message_id,)).fetchone()
        if not row:
            return None
        item = dict(row)
        item["is_followup"] = bool(item["is_followup"])
        item["meta"] = _parse(item.pop("meta_json"), {})
        return item

    def _claim(self, session_id: str, action: str, text: str = "") -> dict[str, Any]:
        """Atomically move active -> evaluating/synthesizing and append the user turn."""
        now = utc_now()
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
                if not row:
                    raise NotFoundError("面试会话不存在。")
                if row["status"] != "active":
                    raise ConflictError("本轮当前不可提交，请等待面试官或评估完成。")
                if action == "finish":
                    done = conn.execute(
                        "SELECT COUNT(*) FROM evaluations WHERE session_id=? AND skipped=0", (session_id,)
                    ).fetchone()[0]
                    if done == 0:
                        raise ConflictError("至少完成一道题的作答，才能生成复盘。")
                    conn.execute(
                        "UPDATE sessions SET status='synthesizing', early_end=1, updated_at=? WHERE id=?",
                        (now, session_id),
                    )
                    conn.commit()
                    return {"status": "synthesizing"}
                q = conn.execute(
                    "SELECT * FROM messages WHERE session_id=? AND role='assistant' AND kind='question' ORDER BY id DESC LIMIT 1",
                    (session_id,),
                ).fetchone()
                if not q:
                    raise ConflictError("当前没有可回答的问题。")
                if action == "skip":
                    content = "（本题跳过）"
                    kind = "skip"
                else:
                    content = text.strip()
                    kind = "answer"
                cur = conn.execute(
                    "INSERT INTO messages(session_id,role,content,kind,main_index,is_followup,meta_json,created_at) VALUES(?,?,?,?,?,?,?,?)",
                    (session_id, "user", content, kind, q["main_index"], q["is_followup"], "{}", now),
                )
                conn.execute("UPDATE sessions SET status='evaluating', updated_at=? WHERE id=?", (now, session_id))
                msg_id = cur.lastrowid
                conn.commit()
            except Exception:
                conn.rollback()
                raise
        return {
            "status": "evaluating",
            "user_message_id": msg_id,
            "main_index": q["main_index"],
            "is_followup": bool(q["is_followup"]),
            "assistant_message_id": q["id"],
            "kind": kind,
        }

    def claim_answer(self, session_id: str, text: str) -> dict[str, Any]:
        return self._claim(session_id, "answer", text)

    def claim_skip(self, session_id: str) -> dict[str, Any]:
        return self._claim(session_id, "skip")

    def claim_finish(self, session_id: str) -> dict[str, Any]:
        return self._claim(session_id, "finish")

    # ---- evaluations ------------------------------------------------------
    def add_evaluation(
        self,
        session_id: str,
        user_message_id: int,
        assistant_message_id: int | None,
        main_index: int,
        is_followup: bool,
        skipped: bool,
        payload: dict[str, Any],
        needs_followup: bool,
    ) -> dict[str, Any]:
        now = utc_now()
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT INTO evaluations(session_id,user_message_id,assistant_message_id,main_index,is_followup,skipped,payload_json,needs_followup,top_gap,created_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    session_id, user_message_id, assistant_message_id, main_index, int(is_followup),
                    int(skipped), _j(payload), int(needs_followup), str(payload.get("top_gap", "")), now,
                ),
            )
            row = conn.execute("SELECT * FROM evaluations WHERE id=?", (cur.lastrowid,)).fetchone()
        item = dict(row)
        item["payload"] = _parse(item.pop("payload_json"), {})
        item["is_followup"] = bool(item["is_followup"])
        item["skipped"] = bool(item["skipped"])
        item["needs_followup"] = bool(item["needs_followup"])
        return item

    def get_evaluations(self, session_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM evaluations WHERE session_id=? ORDER BY id", (session_id,)).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["payload"] = _parse(item.pop("payload_json"), {})
            item["is_followup"] = bool(item["is_followup"])
            item["skipped"] = bool(item["skipped"])
            item["needs_followup"] = bool(item["needs_followup"])
            result.append(item)
        return result

    # ---- agent traces -----------------------------------------------------
    def add_agent_run(
        self,
        session_id: str,
        agent: str,
        step: str,
        label: str,
        summary: str,
        bullets: list[str],
        duration_ms: int,
    ) -> dict[str, Any]:
        now = utc_now()
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT INTO agent_runs(session_id,agent,step,label,summary,bullets_json,duration_ms,created_at) VALUES(?,?,?,?,?,?,?,?)",
                (session_id, agent, step, label, summary, _j(bullets[:6]), duration_ms, now),
            )
            row = conn.execute("SELECT * FROM agent_runs WHERE id=?", (cur.lastrowid,)).fetchone()
        item = dict(row)
        item["bullets"] = _parse(item.pop("bullets_json"), [])
        return item

    def get_agent_runs(self, session_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM agent_runs WHERE session_id=? ORDER BY id", (session_id,)).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["bullets"] = _parse(item.pop("bullets_json"), [])
            result.append(item)
        return result

    # ---- events (SSE replay + live wake) ----------------------------------
    def add_event(self, session_id: str, type_: str, payload: dict[str, Any]) -> dict[str, Any]:
        now = utc_now()
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT INTO events(session_id,type,payload_json,created_at) VALUES(?,?,?,?)",
                (session_id, type_, _j(payload), now),
            )
            event_id = cur.lastrowid
        return {"id": event_id, "session_id": session_id, "type": type_, "payload": payload, "created_at": now}

    def get_events_since(self, session_id: str, last_id: int = 0, limit: int = 200) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM events WHERE session_id=? AND id>? ORDER BY id LIMIT ?",
                (session_id, last_id, limit),
            ).fetchall()
        out = []
        for row in rows:
            out.append({
                "id": row["id"],
                "session_id": row["session_id"],
                "type": row["type"],
                "payload": _parse(row["payload_json"], {}),
                "created_at": row["created_at"],
            })
        return out

    # ---- real model call ledger / daily cap -------------------------------
    def reserve_llm_call(self, day: str, session_id: str, agent: str, step: str, model: str, limit: int) -> int:
        now = utc_now()
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                used = conn.execute("SELECT COUNT(*) FROM llm_calls WHERE day=?", (day,)).fetchone()[0]
                if used >= limit:
                    raise LLMQuotaError(f"今日真实模型调用已达上限（{limit} 次），明天再练或调高 DAILY_LLM_LIMIT。")
                cur = conn.execute(
                    "INSERT INTO llm_calls(day,session_id,agent,step,model,status,created_at) VALUES(?,?,?,?,?,?,?)",
                    (day, session_id, agent, step, model, "started", now),
                )
                conn.commit()
                return int(cur.lastrowid)
            except Exception:
                conn.rollback()
                raise

    def finish_llm_call(
        self,
        call_id: int,
        status: str,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        latency_ms: int = 0,
        error: str | None = None,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE llm_calls SET status=?, prompt_tokens=?, completion_tokens=?, latency_ms=?, error=? WHERE id=?",
                (status, prompt_tokens, completion_tokens, latency_ms, error, call_id),
            )

    def usage_today(self, day: str) -> int:
        with self.connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM llm_calls WHERE day=?", (day,)).fetchone()[0])

    def usage_for_session(self, session_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT agent, step, model, status, prompt_tokens, completion_tokens, latency_ms FROM llm_calls WHERE session_id=? ORDER BY id",
                (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]
