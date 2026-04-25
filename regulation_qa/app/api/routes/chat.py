"""Chat endpoints — Q&A ask, SSE streaming, session history, and session management."""

import asyncio
import json
import uuid
from typing import AsyncIterator

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.agents.graph import run_query, stream_query
from app.core.logging import get_logger
from app.db.database import delete_session, get_recent_sessions, get_session_history, save_answer

logger = get_logger(__name__)

router = APIRouter()


class AskRequest(BaseModel):
    """Request body for the /ask endpoint."""

    question: str = Field(..., min_length=1, description="Natural language question about banking regulations")
    session_id: str | None = Field(None, description="Session ID to attach this Q&A to; generated if omitted")


class StreamRequest(BaseModel):
    """Request body for the /stream endpoint."""

    question: str = Field(..., min_length=1, description="Natural language question about banking regulations")
    session_id: str | None = Field(None, description="Session ID; generated if omitted")


@router.post("/ask")
async def ask(request: AskRequest) -> dict:
    """Run the full 4-agent pipeline and return a cited answer synchronously."""
    if not request.question.strip():
        raise HTTPException(status_code=422, detail="question must not be blank")

    session_id = request.session_id or str(uuid.uuid4())

    try:
        final_state = await run_query(question=request.question, session_id=session_id)
    except Exception as exc:
        logger.error("run_query failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Pipeline error: {exc}") from exc

    # Persist the answer
    parts_fetched = [
        f"{s.get('title')} CFR Part {s.get('part')}"
        for s in final_state.get("fetched_sections", [])
    ]
    try:
        await save_answer(
            session_id=session_id,
            question=request.question,
            answer=final_state.get("answer", ""),
            citations=final_state.get("citations", []),
            parts_fetched=parts_fetched,
            agent_trace=final_state.get("agent_trace", []),
            confidence=final_state.get("confidence", "low"),
        )
    except Exception as exc:
        logger.warning("Failed to save answer to DB: %s", exc)

    return {
        "answer": final_state.get("answer", ""),
        "citations": final_state.get("citations", []),
        "related_regulations": final_state.get("related_regulations", []),
        "confidence": final_state.get("confidence", "low"),
        "session_id": session_id,
        "run_id": str(uuid.uuid4()),
        "agent_trace": final_state.get("agent_trace", []),
        "errors": final_state.get("errors", []),
    }


async def _sse_generator(question: str, session_id: str) -> AsyncIterator[str]:
    """Yield SSE-formatted strings from the streaming pipeline."""
    full_answer = ""
    full_trace: list[dict] = []

    try:
        async for event in stream_query(question=question, session_id=session_id):
            if event.get("event") == "agent_done" and event.get("agent") == "synthesis_agent":
                full_answer = event.get("content", "")
            if event.get("event") != "complete":
                full_trace.append(event)

            payload = json.dumps(event)
            yield f"data: {payload}\n\n"
    except Exception as exc:
        logger.error("Stream error: %s", exc)
        yield f"data: {json.dumps({'event': 'error', 'content': str(exc)})}\n\n"

    yield "data: [DONE]\n\n"

    # Persist after streaming completes
    try:
        await save_answer(
            session_id=session_id,
            question=question,
            answer=full_answer,
            citations=[],
            parts_fetched=[],
            agent_trace=full_trace,
            confidence="low",
        )
    except Exception as exc:
        logger.warning("Failed to save streamed answer to DB: %s", exc)


@router.post("/stream")
async def stream(request: StreamRequest) -> StreamingResponse:
    """Stream agent events via Server-Sent Events as the pipeline runs."""
    if not request.question.strip():
        raise HTTPException(status_code=422, detail="question must not be blank")

    session_id = request.session_id or str(uuid.uuid4())

    return StreamingResponse(
        _sse_generator(question=request.question, session_id=session_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/history/{session_id}")
async def get_history(session_id: str) -> list[dict]:
    """Return all Q&A records for a given session, oldest first."""
    try:
        return await get_session_history(session_id)
    except Exception as exc:
        logger.error("get_history failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/sessions")
async def list_sessions() -> list[dict]:
    """Return recent sessions with question count and last activity timestamp."""
    try:
        return await get_recent_sessions()
    except Exception as exc:
        logger.error("list_sessions failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.delete("/session/{session_id}")
async def remove_session(session_id: str) -> dict:
    """Delete all Q&A records and the session itself."""
    try:
        deleted = await delete_session(session_id)
        return {"deleted_records": deleted, "session_id": session_id}
    except Exception as exc:
        logger.error("remove_session failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
