"""FastMCP server exposing RegQ's regulation tools, resources, and prompt templates."""

import json
from typing import Optional

from fastmcp import FastMCP

from app.core.config import get_settings
from app.core.logging import get_logger
from app.ecfr.client import get_ecfr_client
from app.graph.neo4j_client import get_neo4j_client
from app.rag.chroma_store import get_chroma_store

logger = get_logger(__name__)

mcp = FastMCP("RegQ")


# ---------------------------------------------------------------------------
# MCP Tools — mirror of app/agents/tools.py for external MCP consumers
# ---------------------------------------------------------------------------


@mcp.tool()
async def search_regulations(query: str, title: str = "12") -> str:
    """Search eCFR full-text for regulations matching a query.
    Use this when you don't know the exact part/section number.
    Input: natural language query, optional CFR title number."""
    try:
        client = get_ecfr_client()
        results = await client.search(query=query, title=title)
        return json.dumps(results, indent=2)
    except Exception as exc:
        return json.dumps({"error": str(exc)})


@mcp.tool()
async def get_cfr_section(title: str, part: str, section: str) -> str:
    """Fetch the full text of a specific CFR section.
    Use this when you know the exact section number.
    Example: title='12', part='1026', section='19'"""
    try:
        client = get_ecfr_client()
        client.set_chroma_store(get_chroma_store())
        result = await client.get_section(title=title, part=part, section=section)
        return json.dumps(result, indent=2)
    except Exception as exc:
        return json.dumps({"error": str(exc)})


@mcp.tool()
async def get_cfr_part_structure(title: str, part: str) -> str:
    """Get the table of contents for a CFR part — all sections and subparts.
    Use this to understand a regulation's structure before fetching sections.
    Example: title='12', part='1026' returns all sections of Reg Z."""
    try:
        client = get_ecfr_client()
        result = await client.get_structure(title=title, part=part)
        return json.dumps(result, indent=2)
    except Exception as exc:
        return json.dumps({"error": str(exc)})


@mcp.tool()
async def get_cfr_part_text(title: str, part: str) -> str:
    """Fetch the full text of an entire CFR part (truncated to 12000 chars).
    Use for broad questions about an entire regulation.
    Example: title='12', part='226' for Reg Z."""
    try:
        client = get_ecfr_client()
        result = await client.get_part(title=title, part=part)
        return json.dumps(result, indent=2)
    except Exception as exc:
        return json.dumps({"error": str(exc)})


@mcp.tool()
async def get_section_cross_references(title: str, part: str, section: str) -> str:
    """Get all CFR sections that a given section references or is referenced by.
    Queries the Neo4j citation graph. Returns related sections.
    Use this for 'what other regulations relate to X' questions."""
    try:
        neo4j = get_neo4j_client()
        refs = await neo4j.get_references(title=title, part=part, section=section)
        refs_by = await neo4j.get_referenced_by(title=title, part=part, section=section)
        return json.dumps({"references": refs, "referenced_by": refs_by}, indent=2)
    except Exception as exc:
        return json.dumps({"error": str(exc)})


@mcp.tool()
async def get_recent_changes(title: str = "12", days: int = 90) -> str:
    """Check which CFR parts in a title have been amended recently.
    Returns parts with their amendment dates, sorted most recent first.
    Use for 'what changed recently' or 'is this regulation current' questions."""
    try:
        client = get_ecfr_client()
        results = await client.get_versions(title=title)
        return json.dumps(results, indent=2)
    except Exception as exc:
        return json.dumps({"error": str(exc)})


@mcp.tool()
async def search_cached_regulations(query: str, part: Optional[str] = None) -> str:
    """Semantic search over previously fetched regulation text in ChromaDB.
    Faster than API calls. Use this before get_cfr_section for common queries.
    Optionally filter by CFR part number."""
    try:
        store = get_chroma_store()
        results = await store.search(query=query, top_k=5, filter_part=part)
        out = [{"content": doc.page_content, "metadata": doc.metadata} for doc in results]
        return json.dumps(out, indent=2)
    except Exception as exc:
        return json.dumps({"error": str(exc)})


# ---------------------------------------------------------------------------
# MCP Resource
# ---------------------------------------------------------------------------


@mcp.resource("regq://banking-parts")
async def banking_parts_reference() -> str:
    """Quick-reference guide to key Title 12 CFR parts for US banking regulations."""
    return (
        "Key Title 12 CFR Parts — US Banking Regulations\n"
        "=================================================\n"
        "Part 202 / 1002  — Regulation B: Equal Credit Opportunity Act (ECOA)\n"
        "Part 204          — Regulation D: Reserve Requirements\n"
        "Part 205 / 1005  — Regulation E: Electronic Fund Transfers (EFT Act)\n"
        "Part 206          — Regulation F: Limitations on Interbank Liabilities\n"
        "Part 207          — Regulation G: Mortgage Disclosure Improvement Act\n"
        "Part 208          — Regulation H: Membership of State Banking Institutions\n"
        "Part 209          — Regulation I: Issue and Cancellation of Federal Reserve Bank Capital Stock\n"
        "Part 211          — Regulation K: International Banking Operations\n"
        "Part 213          — Regulation M: Consumer Leasing (CCPA)\n"
        "Part 217          — Regulation Q: Capital Adequacy Standards (Basel III)\n"
        "Part 218          — Regulation R: Exceptions for Banks from the Definition of Broker\n"
        "Part 222          — Regulation V: Fair Credit Reporting (FCRA)\n"
        "Part 224          — Regulation X: Borrowing of Eurocurrency Deposits\n"
        "Part 226 / 1026  — Regulation Z: Truth in Lending Act (TILA)\n"
        "Part 330          — FDIC Deposit Insurance Coverage\n"
        "Part 1003         — Regulation C: Home Mortgage Disclosure Act (HMDA)\n"
        "Part 1024         — Regulation X: Real Estate Settlement Procedures Act (RESPA)\n"
    )


# ---------------------------------------------------------------------------
# MCP Prompt
# ---------------------------------------------------------------------------


@mcp.prompt("analyze-regulation")
async def analyze_regulation_prompt(regulation_citation: str) -> str:
    """Prompt template to analyse a specific CFR regulation."""
    return (
        f"Analyze the following CFR regulation and explain its key obligations, "
        f"who it applies to, and what compliance requires: {regulation_citation}"
    )


def get_mcp_server() -> FastMCP:
    """Return the configured FastMCP server instance."""
    return mcp
