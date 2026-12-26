"""FastAPI entry point for 追问 · AI 面试训练室."""
from __future__ import annotations

import importlib.metadata
import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .config import BASE_DIR, BUSY_STATUSES, Settings, today_key
from .db import Database
from .errors import CoachError, ConflictError, LLMError, NotFoundError
from .llm import LLMClient
from .orchestrator import InterviewOrchestrator
from .report_md import report_to_markdown
from .samples import SAMPLES
from .schemas import AnswerRequest, StartSessionRequest

WEB_DIR = BASE_DIR / "web"


def create_app(
    settings: Settings | None = None,
    db: Database | None = None,
    llm: LLMClient | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    db = db or Database(settings.db_path)
    orchestrator = InterviewOrchestrator(settings, db=db, llm=llm)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        # Runs when the actual server starts, not when this module is imported.
        orchestrator.recover_interrupted_sessions()
        yield

    app = FastAPI(
        title="追问 · AI 面试训练室", version="0.1.0", docs_url="/api/docs", redoc_url=None, lifespan=lifespan
    )
    app.state.orchestrator = orchestrator
    app.state.settings = settings

    @app.exception_handler(NotFoundError)
    async def _not_found(_: Request, exc: NotFoundError):
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(ConflictError)
    async def _conflict(_: Request, exc: ConflictError):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(LLMError)
    async def _llm_error(_: Request, exc: LLMError):
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(CoachError)
    async def _coach_error(_: Request, exc: CoachError):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError):
        messages = []
        for err in exc.errors():
            msg = str(err.get("msg", "输入不合法"))
            msg = msg.replace("Value error, ", "").replace("String should have at least ", "内容太短，至少需要 ")
            messages.append(msg)
        return JSONResponse(status_code=422, content={"detail": "；".join(messages) or "输入不合法，请检查后重试。"})

    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html", media_type="text/html; charset=utf-8", headers={"Cache-Control": "no-cache"})

    @app.get("/favicon.svg", include_in_schema=False)
    async def favicon() -> FileResponse:
        return FileResponse(WEB_DIR / "favicon.svg", media_type="image/svg+xml")

    @app.get("/api/health")
    async def health() -> dict:
        return {
            "ok": True,
            "name": "追问 · AI 面试训练室",
            "version": "0.1.0",
            "provider": orchestrator.provider_name,
            "provider_label": orchestrator.provider_label,
            "model": settings.model if orchestrator.provider_name == "deepseek" else "stub",
            "daily_limit": settings.daily_limit,
            "daily_used": db.usage_today(today_key()),
            "langgraph": importlib.metadata.version("langgraph"),
            "max_main_questions": 5,
            "pipeline_mode": settings.pipeline_mode,
        }

    @app.get("/api/samples")
    async def samples() -> dict:
        return {"samples": SAMPLES}

    @app.get("/api/sessions")
    async def list_sessions(
        limit: int = Query(default=12, ge=1, le=50),
        offset: int = Query(default=0, ge=0),
    ) -> dict:
        return {"sessions": orchestrator.list_sessions(limit, offset)}

    @app.post("/api/sessions", status_code=201)
    async def create_session(payload: StartSessionRequest, background: BackgroundTasks) -> JSONResponse:
        session_id = "itv_" + uuid.uuid4().hex[:12]
        db.create_session(session_id, payload.jd_text, payload.resume_text, pipeline_mode=settings.pipeline_mode)
        orchestrator._emit(session_id, "session.created", {"session_id": session_id})
        background.add_task(orchestrator.run_graph, session_id, "start")
        return JSONResponse(status_code=201, content=orchestrator.snapshot(session_id))

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: str) -> dict:
        return orchestrator.snapshot(session_id)

    @app.delete("/api/sessions/{session_id}")
    async def delete_session(session_id: str) -> dict:
        session = db.get_session(session_id)
        if not session:
            raise NotFoundError("面试会话不存在。")
        if session["status"] in BUSY_STATUSES:
            raise ConflictError("进行中的练习不能删除；请先提前结束并生成复盘。")
        db.delete_session(session_id)
        return {"deleted": True}

    @app.post("/api/sessions/{session_id}/answers", status_code=202)
    async def submit_answer(session_id: str, payload: AnswerRequest, background: BackgroundTasks) -> JSONResponse:
        claim = db.claim_answer(session_id, payload.text)
        background.add_task(orchestrator.run_graph, session_id, "answer", user_message_id=claim["user_message_id"])
        return JSONResponse(status_code=202, content=orchestrator.snapshot(session_id))

    @app.post("/api/sessions/{session_id}/skip", status_code=202)
    async def skip_question(session_id: str, background: BackgroundTasks) -> JSONResponse:
        claim = db.claim_skip(session_id)
        background.add_task(orchestrator.run_graph, session_id, "skip", user_message_id=claim["user_message_id"])
        return JSONResponse(status_code=202, content=orchestrator.snapshot(session_id))

    @app.post("/api/sessions/{session_id}/finish", status_code=202)
    async def finish_early(session_id: str, background: BackgroundTasks) -> JSONResponse:
        db.claim_finish(session_id)
        background.add_task(orchestrator.run_graph, session_id, "finish")
        return JSONResponse(status_code=202, content=orchestrator.snapshot(session_id))

    @app.get("/api/sessions/{session_id}/events")
    async def events(
        session_id: str,
        request: Request,
        last_event_id: int = Query(default=0, ge=0, alias="lastEventId"),
    ) -> StreamingResponse:
        if not db.get_session(session_id):
            raise NotFoundError("面试会话不存在。")
        header_last = request.headers.get("last-event-id")
        if header_last and header_last.isdigit():
            last_event_id = max(last_event_id, int(header_last))

        async def stream():
            async for chunk in orchestrator.stream_events(session_id, last_event_id, request.is_disconnected):
                yield chunk

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/sessions/{session_id}/report.md")
    async def export_report(session_id: str) -> PlainTextResponse:
        snapshot = orchestrator.snapshot(session_id)
        if snapshot["status"] != "completed" or not snapshot.get("report"):
            raise ConflictError("复盘报告还没有生成完成。")
        markdown = report_to_markdown(snapshot)
        return PlainTextResponse(
            markdown,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="interview-report-{session_id}.md"'},
        )

    return app


app = create_app()
