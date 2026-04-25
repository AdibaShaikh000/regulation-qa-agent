"""FastAPI application entrypoint for RegQ — startup, routing, and health check."""

import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.chat import router as chat_router
from app.api.routes.regulations import router as regulations_router
from app.core.config import get_settings
from app.core.logging import get_logger, setup_logging
from app.db.database import init_db
from app.ecfr.client import close_client, get_ecfr_client
from app.graph.neo4j_client import get_neo4j_client
from app.rag.chroma_store import get_chroma_store

setup_logging()
logger = get_logger(__name__)

settings = get_settings()

app = FastAPI(
    title="RegQ",
    version="0.1.0",
    description="Multi-agent regulatory Q&A system for US banking regulations (CFR Title 12).",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if settings.app_env == "development" else [],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router, prefix="/chat", tags=["chat"])
app.include_router(regulations_router, prefix="/regulations", tags=["regulations"])


@app.on_event("startup")
async def on_startup() -> None:
    """Initialise database tables, ensure data directories exist, and warm singletons."""
    os.makedirs("data/chroma", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    await init_db()

    # Wire the eCFR client with the ChromaDB store for section caching
    ecfr = get_ecfr_client()
    ecfr.set_chroma_store(get_chroma_store())

    logger.info("RegQ startup complete — LLM provider: %s", settings.llm_provider)


@app.on_event("shutdown")
async def on_shutdown() -> None:
    """Clean up open connections on application shutdown."""
    await close_client()
    neo4j = get_neo4j_client()
    await neo4j.close()
    logger.info("RegQ shutdown complete")


@app.get("/", tags=["meta"])
async def root() -> dict:
    """Return project info and a list of available endpoints."""
    return {
        "project": "RegQ",
        "version": "0.1.0",
        "description": "Multi-agent regulatory Q&A for US banking regulations",
        "endpoints": {
            "ask": "POST /chat/ask",
            "stream": "POST /chat/stream",
            "history": "GET /chat/history/{session_id}",
            "sessions": "GET /chat/sessions",
            "titles": "GET /regulations/titles",
            "structure": "GET /regulations/structure/{title}/{part}",
            "section": "GET /regulations/section/{title}/{part}/{section}",
            "search": "GET /regulations/search?q=...",
            "graph": "GET /regulations/graph/{title}/{part}",
            "health": "GET /health",
        },
    }


@app.get("/health", tags=["meta"])
async def health() -> dict:
    """Return service health status including LLM provider and Neo4j connectivity."""
    neo4j_ok = False
    try:
        neo4j_ok = await get_neo4j_client().is_connected()
    except Exception as exc:
        logger.warning("Neo4j health check failed: %s", exc)

    return {
        "status": "ok",
        "llm_provider": settings.llm_provider,
        "neo4j_connected": neo4j_ok,
    }
