"""Tests for the FastAPI endpoints — health, ask validation, and session history."""

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from unittest.mock import AsyncMock, patch


@pytest.fixture()
def app():
    """Return the FastAPI app with startup/shutdown events skipped."""
    from app.main import app as fastapi_app
    return fastapi_app


@pytest.mark.asyncio
async def test_health_endpoint_returns_200(app):
    """GET /health should return HTTP 200 with a status field."""
    with patch("app.main.get_neo4j_client") as mock_neo4j:
        mock_neo4j.return_value.is_connected = AsyncMock(return_value=False)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/health")

    assert resp.status_code == 200
    data = resp.json()
    assert "status" in data
    assert data["status"] == "ok"
    assert "llm_provider" in data


@pytest.mark.asyncio
async def test_ask_endpoint_validates_empty_question(app):
    """POST /chat/ask with an empty question should return HTTP 422."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/chat/ask", json={"question": ""})

    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_history_endpoint_returns_empty_for_unknown_session(app):
    """GET /chat/history/{session_id} for an unknown session should return an empty list."""
    with patch("app.api.routes.chat.get_session_history", new=AsyncMock(return_value=[])):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/chat/history/nonexistent-session-xyz")

    assert resp.status_code == 200
    assert resp.json() == []
