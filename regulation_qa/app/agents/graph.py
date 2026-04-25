"""LangGraph 4-agent pipeline: query understanding → retrieval → resolver → synthesis."""

import json
import re
from datetime import datetime, timezone
from functools import lru_cache
from typing import AsyncIterator

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.agents.prompts import (
    CROSS_REFERENCE_PROMPT,
    QUERY_UNDERSTANDING_PROMPT,
    RETRIEVAL_PROMPT,
    SYNTHESIS_PROMPT,
)
from app.agents.state import RegQState
from app.agents.tools import (
    ALL_TOOLS,
    QUERY_AGENT_TOOLS,
    RESOLVER_AGENT_TOOLS,
    RETRIEVAL_AGENT_TOOLS,
)
from app.core.llm import get_llm
from app.core.logging import get_logger

logger = get_logger(__name__)

_MAX_TOOL_ITERATIONS = 6


def _now_iso() -> str:
    """Return current UTC time as ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _trace_entry(agent: str, action: str, result_summary: str) -> dict:
    """Build a standardised agent trace entry."""
    return {
        "agent": agent,
        "action": action,
        "result_summary": result_summary,
        "timestamp": _now_iso(),
    }


def _execute_tool_call(tool_call: dict) -> ToolMessage:
    """Execute a single tool call and return the ToolMessage result."""
    tool_name = tool_call.get("name", "")
    tool_args = tool_call.get("args", {})
    tool_id = tool_call.get("id", tool_name)

    tool_map = {t.name: t for t in ALL_TOOLS}
    tool_fn = tool_map.get(tool_name)

    if tool_fn is None:
        content = json.dumps({"error": f"Unknown tool: {tool_name}"})
    else:
        try:
            content = tool_fn.invoke(tool_args)
            if not isinstance(content, str):
                content = json.dumps(content)
        except Exception as exc:
            logger.error("Tool %s raised: %s", tool_name, exc)
            content = json.dumps({"error": str(exc)})

    return ToolMessage(content=content, tool_call_id=tool_id)


def _run_react_loop(
    agent_name: str,
    system_prompt: str,
    task_message: str,
    tools: list,
    max_iterations: int = _MAX_TOOL_ITERATIONS,
) -> tuple[list, list[dict]]:
    """Run a ReAct (reason + act) loop for one agent. Returns (messages, trace_entries)."""
    llm = get_llm()
    bound_llm = llm.bind_tools(tools) if tools else llm

    messages = [SystemMessage(content=system_prompt), HumanMessage(content=task_message)]
    trace: list[dict] = []

    for iteration in range(max_iterations):
        try:
            response = bound_llm.invoke(messages)
        except Exception as exc:
            logger.error("%s LLM call failed (iteration %d): %s", agent_name, iteration, exc)
            trace.append(_trace_entry(agent_name, "llm_error", str(exc)))
            break

        messages.append(response)

        tool_calls = getattr(response, "tool_calls", None) or []
        if not tool_calls:
            trace.append(_trace_entry(agent_name, "finished", response.content[:200]))
            break

        for tc in tool_calls:
            logger.debug("%s calling tool: %s(%s)", agent_name, tc.get("name"), tc.get("args"))
            result_msg = _execute_tool_call(tc)
            messages.append(result_msg)
            trace.append(
                _trace_entry(
                    agent_name,
                    f"tool:{tc.get('name')}",
                    result_msg.content[:200],
                )
            )

    return messages, trace


def _parse_json_from_text(text: str) -> dict:
    """Extract and parse the first JSON object found in a text response."""
    # Try fenced code block first
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass
    # Try bare JSON object
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return {}


def _extract_tool_results(messages: list) -> list[dict]:
    """Collect and parse all ToolMessage JSON results from a message list."""
    results: list[dict] = []
    for msg in messages:
        if isinstance(msg, ToolMessage):
            try:
                data = json.loads(msg.content)
                if isinstance(data, list):
                    results.extend(data)
                elif isinstance(data, dict) and "error" not in data:
                    results.append(data)
            except (json.JSONDecodeError, TypeError):
                pass
    return results


# ---------------------------------------------------------------------------
# Agent nodes
# ---------------------------------------------------------------------------


def query_agent_node(state: RegQState) -> dict:
    """Analyse the question and identify relevant CFR parts, question type, and sub-questions."""
    question = state.get("question", "")
    errors: list[str] = list(state.get("errors", []))
    trace: list[dict] = list(state.get("agent_trace", []))

    try:
        task = f"Analyze this question and identify relevant CFR parts: {question}"
        messages, agent_trace = _run_react_loop(
            agent_name="query_agent",
            system_prompt=QUERY_UNDERSTANDING_PROMPT,
            task_message=task,
            tools=QUERY_AGENT_TOOLS,
        )
        trace.extend(agent_trace)

        # Parse structured output from the final AI message
        final_ai = next(
            (m for m in reversed(messages) if isinstance(m, AIMessage)), None
        )
        parsed = _parse_json_from_text(final_ai.content if final_ai else "")

        identified_parts = parsed.get("identified_parts", [])
        question_type = parsed.get("question_type", "definition")
        sub_questions = parsed.get("sub_questions", [question])
        needs_comparison = bool(parsed.get("needs_comparison", False))

        if not identified_parts:
            identified_parts = [{"title": "12", "part": "1026", "section": "", "reason": "default"}]
            errors.append("Query agent returned no identified_parts; defaulting to 12 CFR Part 1026")

    except Exception as exc:
        logger.error("query_agent_node failed: %s", exc)
        errors.append(f"query_agent error: {exc}")
        identified_parts = [{"title": "12", "part": "1026", "section": "", "reason": "fallback"}]
        question_type = "definition"
        sub_questions = [question]
        needs_comparison = False
        messages = []

    return {
        "identified_parts": identified_parts,
        "question_type": question_type,
        "sub_questions": sub_questions,
        "needs_comparison": needs_comparison,
        "messages": messages,
        "agent_trace": trace,
        "errors": errors,
    }


def retrieval_agent_node(state: RegQState) -> dict:
    """Fetch the CFR text needed to answer the question using tools."""
    question = state.get("question", "")
    identified_parts = state.get("identified_parts", [])
    sub_questions = state.get("sub_questions", [question])
    errors: list[str] = list(state.get("errors", []))
    trace: list[dict] = list(state.get("agent_trace", []))

    system_prompt = RETRIEVAL_PROMPT.format(
        identified_parts=json.dumps(identified_parts),
        sub_questions=json.dumps(sub_questions),
    )

    try:
        task = f"Fetch the CFR text needed to answer: {question}"
        messages, agent_trace = _run_react_loop(
            agent_name="retrieval_agent",
            system_prompt=system_prompt,
            task_message=task,
            tools=RETRIEVAL_AGENT_TOOLS,
        )
        trace.extend(agent_trace)

        fetched_sections = _extract_tool_results(messages)
        # Normalise: ensure each section has required keys
        clean_sections = []
        for s in fetched_sections:
            if "text" in s or "excerpt" in s:
                clean_sections.append(
                    {
                        "title": s.get("title", ""),
                        "part": s.get("part", ""),
                        "section": s.get("section", ""),
                        "text": s.get("text", s.get("excerpt", "")),
                        "url": s.get("url", ""),
                        "source": s.get("source", "api"),
                    }
                )

    except Exception as exc:
        logger.error("retrieval_agent_node failed: %s", exc)
        errors.append(f"retrieval_agent error: {exc}")
        clean_sections = []
        messages = []

    return {
        "fetched_sections": clean_sections,
        "search_results": [],
        "messages": messages,
        "agent_trace": trace,
        "errors": errors,
    }


def resolver_agent_node(state: RegQState) -> dict:
    """Resolve CFR cross-references found in the fetched text and update the citation graph."""
    fetched_sections = state.get("fetched_sections", [])
    question = state.get("question", "")
    errors: list[str] = list(state.get("errors", []))
    trace: list[dict] = list(state.get("agent_trace", []))

    if not fetched_sections:
        trace.append(_trace_entry("resolver_agent", "skip", "No fetched sections to resolve"))
        return {
            "resolved_references": [],
            "citation_graph_updated": False,
            "agent_trace": trace,
            "errors": errors,
        }

    fetched_ids = [
        f"{s.get('title')}-{s.get('part')}-{s.get('section')}" for s in fetched_sections
    ]
    system_prompt = CROSS_REFERENCE_PROMPT.format(
        fetched_section_ids=json.dumps(fetched_ids),
        question=question,
    )

    try:
        task = f"Resolve cross-references for: {question}"
        messages, agent_trace = _run_react_loop(
            agent_name="resolver_agent",
            system_prompt=system_prompt,
            task_message=task,
            tools=RESOLVER_AGENT_TOOLS,
        )
        trace.extend(agent_trace)

        new_sections = _extract_tool_results(messages)
        additional: list[dict] = []
        existing_ids = set(fetched_ids)
        for s in new_sections:
            sid = f"{s.get('title')}-{s.get('part')}-{s.get('section')}"
            if sid not in existing_ids and "text" in s:
                additional.append(s)
                existing_ids.add(sid)

        resolved_refs = [
            {"from_section": fetched_ids[0] if fetched_ids else "", "to_section": s.get("section", ""), "reference_text": "", "resolved_text": s.get("text", "")[:300]}
            for s in additional
        ]
        citation_graph_updated = len(additional) > 0
        merged_sections = fetched_sections + additional

    except Exception as exc:
        logger.error("resolver_agent_node failed: %s", exc)
        errors.append(f"resolver_agent error: {exc}")
        resolved_refs = []
        citation_graph_updated = False
        merged_sections = fetched_sections
        messages = []

    return {
        "resolved_references": resolved_refs,
        "fetched_sections": merged_sections,
        "citation_graph_updated": citation_graph_updated,
        "messages": messages,
        "agent_trace": trace,
        "errors": errors,
    }


def synthesis_agent_node(state: RegQState) -> dict:
    """Write the final cited answer using all fetched and resolved regulation text."""
    question = state.get("question", "")
    fetched_sections = state.get("fetched_sections", [])
    resolved_refs = state.get("resolved_references", [])
    question_type = state.get("question_type", "definition")
    errors: list[str] = list(state.get("errors", []))
    trace: list[dict] = list(state.get("agent_trace", []))

    # Build full context block for the LLM
    context_parts = [f"Question type: {question_type}\n"]
    for sec in fetched_sections:
        label = f"[{sec.get('title')} CFR Part {sec.get('part')} § {sec.get('section')}]"
        context_parts.append(f"{label}\n{sec.get('text', '')[:3000]}\n")
    for ref in resolved_refs:
        context_parts.append(
            f"[Cross-reference resolved] {ref.get('to_section')}: {ref.get('resolved_text', '')}\n"
        )

    context_block = "\n---\n".join(context_parts)
    system_prompt = SYNTHESIS_PROMPT.format(question=question)
    full_system = f"{system_prompt}\n\n=== REGULATORY CONTEXT ===\n{context_block}"

    try:
        llm = get_llm()
        messages = [SystemMessage(content=full_system), HumanMessage(content=question)]
        response = llm.invoke(messages)
        answer_text = response.content if isinstance(response.content, str) else str(response.content)
        messages.append(response)
        trace.append(_trace_entry("synthesis_agent", "answer_generated", answer_text[:200]))

        # Extract citations from answer text (CFR references in square brackets)
        citation_pattern = re.compile(r"\[(\d+\s+CFR[^\]]+)\]")
        raw_citations = citation_pattern.findall(answer_text)
        citations = [
            {"section_id": "", "cfr_ref": c, "text_snippet": "", "relevance": "cited"}
            for c in raw_citations
        ]

        # Extract related regulations section
        related: list[str] = []
        match = re.search(r"Related Regulations[:\s]*(.*?)(?:\n\n|\Z)", answer_text, re.DOTALL | re.IGNORECASE)
        if match:
            related_text = match.group(1)
            related = [line.strip("- •").strip() for line in related_text.strip().splitlines() if line.strip()]

        # Determine confidence
        confidence = "low"
        if fetched_sections:
            confidence = "high" if len(fetched_sections) >= 2 else "medium"

    except Exception as exc:
        logger.error("synthesis_agent_node failed: %s", exc)
        errors.append(f"synthesis_agent error: {exc}")
        answer_text = "Unable to generate answer due to an internal error."
        citations = []
        related = []
        confidence = "low"
        messages = []

    return {
        "answer": answer_text,
        "citations": citations,
        "related_regulations": related,
        "confidence": confidence,
        "messages": messages,
        "agent_trace": trace,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def build_graph():
    """Compile the LangGraph pipeline once and return the cached compiled graph."""
    from langgraph.graph import END, START, StateGraph

    builder = StateGraph(RegQState)

    builder.add_node("query_agent", query_agent_node)
    builder.add_node("retrieval_agent", retrieval_agent_node)
    builder.add_node("resolver_agent", resolver_agent_node)
    builder.add_node("synthesis_agent", synthesis_agent_node)

    builder.add_edge(START, "query_agent")
    builder.add_edge("query_agent", "retrieval_agent")
    builder.add_edge("retrieval_agent", "resolver_agent")
    builder.add_edge("resolver_agent", "synthesis_agent")
    builder.add_edge("synthesis_agent", END)

    return builder.compile()


async def run_query(question: str, session_id: str) -> dict:
    """Execute the full 4-agent pipeline and return the final state as a dict."""
    import uuid

    graph = build_graph()
    initial_state: RegQState = {
        "session_id": session_id or str(uuid.uuid4()),
        "question": question,
        "identified_parts": [],
        "question_type": "definition",
        "sub_questions": [],
        "needs_comparison": False,
        "fetched_sections": [],
        "search_results": [],
        "resolved_references": [],
        "citation_graph_updated": False,
        "answer": "",
        "citations": [],
        "related_regulations": [],
        "confidence": "low",
        "messages": [],
        "errors": [],
        "agent_trace": [],
    }

    final_state = await graph.ainvoke(initial_state)
    return dict(final_state)


async def stream_query(question: str, session_id: str) -> AsyncIterator[dict]:
    """Stream agent completion events through the pipeline."""
    import uuid

    graph = build_graph()
    initial_state: RegQState = {
        "session_id": session_id or str(uuid.uuid4()),
        "question": question,
        "identified_parts": [],
        "question_type": "definition",
        "sub_questions": [],
        "needs_comparison": False,
        "fetched_sections": [],
        "search_results": [],
        "resolved_references": [],
        "citation_graph_updated": False,
        "answer": "",
        "citations": [],
        "related_regulations": [],
        "confidence": "low",
        "messages": [],
        "errors": [],
        "agent_trace": [],
    }

    agent_order = ["query_agent", "retrieval_agent", "resolver_agent", "synthesis_agent"]

    async for chunk in graph.astream(initial_state, stream_mode="updates"):
        for node_name, node_state in chunk.items():
            if node_name in agent_order:
                yield {
                    "event": "agent_done",
                    "agent": node_name,
                    "content": node_state.get("answer", "")
                    or f"Agent {node_name} completed",
                    "timestamp": _now_iso(),
                }

    yield {"event": "complete", "agent": "pipeline", "content": "[DONE]", "timestamp": _now_iso()}
