"""
The FastAPI application: HTTP endpoints only, no business logic.

Single responsibility: translating HTTP requests into ChatService calls and
ChatService results/errors into HTTP responses. create_app() receives the
ChatService from outside, so tests can pass one built around a fake model.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from greenfield import booking, config
from greenfield.agent.chat_service import ChatService
from greenfield.agent.llm import GeminiUnavailable
from greenfield.api.schemas import ChatRequest, ChatResponse
from greenfield.config import Settings

log = logging.getLogger("greenfield")


def create_app(chat_service: ChatService | None = None, settings: Settings | None = None) -> FastAPI:
    """Build the FastAPI app around a ChatService (built from .env if not given)."""
    settings = settings or config.load_settings()
    if chat_service is None:
        # Imported here so that importing this module never builds anything by itself.
        from greenfield.container import build_chat_service
        chat_service = build_chat_service(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        """Runs once when the server starts (code before `yield`)."""
        booking.ensure_data_files()            # create data/ from starter_data/ if needed
        fixed = booking.reconcile_storage()    # repair slots.json after a crash, if needed
        if fixed:
            log.warning("Reconciled slots after an interrupted booking: %s", fixed)
        if not settings.gemini_configured:
            log.warning("GEMINI_API_KEY is not set; chat requests will return an error message.")
        chat_service.warm_up()                 # load/build the FAISS index
        yield   # the server runs while we are "inside" this yield

    app = FastAPI(title="Greenfield Motors Service Booking Assistant", lifespan=lifespan)
    # Serve style.css and script.js at /static/...
    app.mount("/static", StaticFiles(directory=config.STATIC_DIR), name="static")

    @app.get("/")
    def index() -> FileResponse:
        """The chat page."""
        return FileResponse(config.STATIC_DIR / "index.html")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        """Quick check that the server is up, and how it is configured (never the key itself)."""
        return {"status": "ok", "gemini_configured": settings.gemini_configured, **chat_service.describe()}

    @app.post("/api/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> ChatResponse:
        """Sync endpoint: FastAPI runs it in a worker thread, so blocking calls are fine."""
        message = request.message.strip()
        if not message:   # e.g. only spaces
            raise HTTPException(status_code=422, detail="Please type a message.")
        try:
            return ChatResponse(**chat_service.handle(request.session_id, message))
        except GeminiUnavailable as err:
            # script.js shows `detail` to the customer as a friendly error.
            raise HTTPException(status_code=err.status_code, detail=err.message) from err

    return app
