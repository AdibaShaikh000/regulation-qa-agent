"""LangGraph state schema shared across all four RegQ agents."""

from typing import Annotated

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class RegQState(TypedDict):
    """Mutable state passed between every agent node in the RegQ pipeline."""

    # Input
    session_id: str
    question: str

    # Agent 1 — Query Understanding
    identified_parts: list[dict]
    # Each dict: {title, part, section (optional), reason}
    question_type: str          # "definition"|"procedural"|"comparison"|"historical"|"relational"
    sub_questions: list[str]
    needs_comparison: bool

    # Agent 2 — CFR Retrieval
    fetched_sections: list[dict]
    # Each dict: {title, part, section, text, url, source}
    search_results: list[dict]

    # Agent 3 — Cross Reference Resolver
    resolved_references: list[dict]
    # Each dict: {from_section, to_section, reference_text, resolved_text}
    citation_graph_updated: bool

    # Agent 4 — Answer Synthesis
    answer: str
    citations: list[dict]
    # Each dict: {section_id, cfr_ref, text_snippet, relevance}
    related_regulations: list[str]
    confidence: str             # "high"|"medium"|"low"

    # Shared
    messages: Annotated[list[BaseMessage], add_messages]
    errors: list[str]
    agent_trace: list[dict]
    # Each dict: {agent, action, result_summary, timestamp}
