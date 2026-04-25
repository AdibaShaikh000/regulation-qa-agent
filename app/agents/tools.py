"""LangChain tool definitions wrapping the eCFR, Neo4j, and ChromaDB clients."""

import asyncio
import json
from typing import Optional

from langchain_core.tools import tool

from app.core.logging import get_logger
from app.ecfr.client import get_ecfr_client
from app.graph.neo4j_client import get_neo4j_client
from app.rag.chroma_store import get_chroma_store

logger = get_logger(__name__)


def _run_async(coro) -> any:
    """Run an async coroutine from a sync context, reusing any running loop."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                future = pool.submit(asyncio.run, coro)
                return future.result()
        else:
            return loop.run_until_complete(coro)
    except RuntimeError:
        return asyncio.run(coro)


@tool
def search_regulations(query: str, title: str = "12") -> str:
    """Search eCFR full-text for regulations matching a query.
    Use this when you don't know the exact part/section number.
    Input: natural language query, optional CFR title number."""
    try:
        client = get_ecfr_client()
        results = _run_async(client.search(query=query, title=title))
        return json.dumps(results, indent=2)
    except Exception as exc:
        logger.error("search_regulations error: %s", exc)
        return json.dumps({"error": str(exc)})


@tool
def get_cfr_section(title: str, part: str, section: str) -> str:
    """Fetch the full text of a specific CFR section.
    Use this when you know the exact section number.
    Example: title='12', part='1026', section='19'"""
    try:
        client = get_ecfr_client()
        # Wire up chroma store for caching
        client.set_chroma_store(get_chroma_store())
        result = _run_async(client.get_section(title=title, part=part, section=section))

        # Upsert to Neo4j citation graph
        try:
            neo4j = get_neo4j_client()
            _run_async(neo4j.upsert_section(result))
        except Exception as graph_exc:
            logger.warning("Neo4j upsert failed for %s-%s-%s: %s", title, part, section, graph_exc)

        return json.dumps(result, indent=2)
    except Exception as exc:
        logger.error("get_cfr_section error %s/%s/%s: %s", title, part, section, exc)
        return json.dumps({"error": str(exc)})


@tool
def get_cfr_part_structure(title: str, part: str) -> str:
    """Get the table of contents for a CFR part — all sections and subparts.
    Use this to understand a regulation's structure before fetching sections.
    Example: title='12', part='1026' returns all sections of Reg Z."""
    try:
        client = get_ecfr_client()
        result = _run_async(client.get_structure(title=title, part=part))
        return json.dumps(result, indent=2)
    except Exception as exc:
        logger.error("get_cfr_part_structure error %s/%s: %s", title, part, exc)
        return json.dumps({"error": str(exc)})


@tool
def get_cfr_part_text(title: str, part: str) -> str:
    """Fetch the full text of an entire CFR part (truncated to 12000 chars).
    Use for broad questions about an entire regulation.
    Example: title='12', part='226' for Reg Z."""
    try:
        client = get_ecfr_client()
        result = _run_async(client.get_part(title=title, part=part))
        return json.dumps(result, indent=2)
    except Exception as exc:
        logger.error("get_cfr_part_text error %s/%s: %s", title, part, exc)
        return json.dumps({"error": str(exc)})


@tool
def get_section_cross_references(title: str, part: str, section: str) -> str:
    """Get all CFR sections that a given section references or is referenced by.
    Queries the Neo4j citation graph. Returns related sections.
    Use this for 'what other regulations relate to X' questions."""
    try:
        neo4j = get_neo4j_client()
        refs = _run_async(neo4j.get_references(title=title, part=part, section=section))
        refs_by = _run_async(neo4j.get_referenced_by(title=title, part=part, section=section))
        return json.dumps({"references": refs, "referenced_by": refs_by}, indent=2)
    except Exception as exc:
        logger.error("get_section_cross_references error: %s", exc)
        return json.dumps({"error": str(exc)})


@tool
def get_recent_changes(title: str = "12", days: int = 90) -> str:
    """Check which CFR parts in a title have been amended recently.
    Returns parts with their amendment dates, sorted most recent first.
    Use for 'what changed recently' or 'is this regulation current' questions."""
    try:
        client = get_ecfr_client()
        results = _run_async(client.get_versions(title=title))
        return json.dumps(results, indent=2)
    except Exception as exc:
        logger.error("get_recent_changes error: %s", exc)
        return json.dumps({"error": str(exc)})


@tool
def search_cached_regulations(query: str, part: Optional[str] = None) -> str:
    """Semantic search over previously fetched regulation text in ChromaDB.
    Faster than API calls. Use this before get_cfr_section for common queries.
    Optionally filter by CFR part number."""
    try:
        store = get_chroma_store()
        results = _run_async(store.search(query=query, top_k=5, filter_part=part))
        out = [{"content": doc.page_content, "metadata": doc.metadata} for doc in results]
        return json.dumps(out, indent=2)
    except Exception as exc:
        logger.error("search_cached_regulations error: %s", exc)
        return json.dumps({"error": str(exc)})


# Tool registries
QUERY_AGENT_TOOLS = [search_regulations, get_recent_changes]

RETRIEVAL_AGENT_TOOLS = [
    get_cfr_section,
    get_cfr_part_structure,
    get_cfr_part_text,
    search_cached_regulations,
]

RESOLVER_AGENT_TOOLS = [get_section_cross_references, get_cfr_section]

# Deduplicated union of all tools
_all_seen: set[str] = set()
ALL_TOOLS = []
for _t in QUERY_AGENT_TOOLS + RETRIEVAL_AGENT_TOOLS + RESOLVER_AGENT_TOOLS:
    if _t.name not in _all_seen:
        _all_seen.add(_t.name)
        ALL_TOOLS.append(_t)
