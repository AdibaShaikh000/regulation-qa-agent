"""Regulation browsing endpoints — CFR titles, parts, sections, search, and citation graph."""

from fastapi import APIRouter, HTTPException, Query

from app.core.logging import get_logger
from app.ecfr.client import get_ecfr_client
from app.graph.neo4j_client import get_neo4j_client
from app.rag.chroma_store import get_chroma_store

logger = get_logger(__name__)

router = APIRouter()


@router.get("/titles")
async def list_titles() -> list[dict]:
    """Return all CFR titles from the eCFR API."""
    try:
        return await get_ecfr_client().get_titles()
    except Exception as exc:
        logger.error("list_titles error: %s", exc)
        raise HTTPException(status_code=502, detail=f"eCFR API error: {exc}") from exc


@router.get("/parts/{title}")
async def list_parts(title: str) -> list[dict]:
    """Return all parts for a CFR title — tries Neo4j first, falls back to eCFR API."""
    try:
        parts = await get_neo4j_client().get_all_parts_for_title(title)
        if parts:
            return parts
        # Fall back: fetch top-level structure from eCFR (titles endpoint has no per-title parts)
        titles = await get_ecfr_client().get_titles()
        matched = [t for t in titles if str(t.get("number", "")) == title]
        return matched
    except Exception as exc:
        logger.error("list_parts error for title %s: %s", title, exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.get("/structure/{title}/{part}")
async def get_structure(title: str, part: str) -> dict:
    """Return the table of contents (all sections/subparts) for a CFR part."""
    try:
        return await get_ecfr_client().get_structure(title=title, part=part)
    except Exception as exc:
        logger.error("get_structure error %s/%s: %s", title, part, exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.get("/section/{title}/{part}/{section}")
async def get_section(title: str, part: str, section: str) -> dict:
    """Return the full text of a CFR section, checking the semantic cache first."""
    try:
        client = get_ecfr_client()
        client.set_chroma_store(get_chroma_store())
        return await client.get_section(title=title, part=part, section=section)
    except Exception as exc:
        logger.error("get_section error %s/%s/%s: %s", title, part, section, exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.get("/changes/{title}")
async def get_changes(
    title: str,
    days: int = Query(default=90, ge=1, le=365, description="Look-back window in days"),
) -> list[dict]:
    """Return recently amended CFR parts for a title within the specified look-back window."""
    try:
        return await get_ecfr_client().get_versions(title=title)
    except Exception as exc:
        logger.error("get_changes error for title %s: %s", title, exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.get("/graph/{title}/{part}")
async def get_citation_graph(title: str, part: str) -> dict:
    """Return the citation subgraph for a CFR part — nodes and edges for visualisation."""
    try:
        return await get_neo4j_client().get_citation_subgraph(title=title, part=part)
    except Exception as exc:
        logger.error("get_citation_graph error %s/%s: %s", title, part, exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.get("/search")
async def search_regulations(
    q: str = Query(..., min_length=1, description="Full-text search query"),
    title: str = Query(default="12", description="CFR title number to search within"),
    per_page: int = Query(default=10, ge=1, le=50, description="Number of results"),
) -> list[dict]:
    """Full-text search across eCFR for a given query string."""
    try:
        return await get_ecfr_client().search(query=q, title=title, per_page=per_page)
    except Exception as exc:
        logger.error("search_regulations error: %s", exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
