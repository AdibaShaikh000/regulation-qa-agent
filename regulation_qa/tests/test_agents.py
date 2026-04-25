"""Tests for the LangGraph agent pipeline — structure and state validation."""

import json
import pytest
from unittest.mock import MagicMock, patch

from app.agents.state import RegQState
from app.agents.prompts import RETRIEVAL_PROMPT, SYNTHESIS_PROMPT


def _make_state(**overrides) -> RegQState:
    """Build a minimal valid RegQState for testing."""
    base: RegQState = {
        "session_id": "test-session",
        "question": "What disclosures are required under Reg Z?",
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
    base.update(overrides)
    return base


def test_state_schema_accepts_valid_input():
    """RegQState TypedDict should accept a fully populated state dict without raising."""
    state = _make_state(
        identified_parts=[{"title": "12", "part": "1026", "section": "19", "reason": "Reg Z"}],
        question_type="procedural",
        sub_questions=["What forms are required?"],
        needs_comparison=False,
    )
    assert state["question_type"] == "procedural"
    assert len(state["identified_parts"]) == 1
    assert state["identified_parts"][0]["part"] == "1026"


def test_synthesis_prompt_formatting():
    """SYNTHESIS_PROMPT should format with the question without raising a KeyError."""
    question = "What is the APR disclosure requirement under Reg Z?"
    formatted = SYNTHESIS_PROMPT.format(question=question)
    assert question in formatted
    assert "CFR" in formatted


def test_retrieval_prompt_formatting():
    """RETRIEVAL_PROMPT should accept identified_parts and sub_questions substitutions."""
    parts = json.dumps([{"title": "12", "part": "1026"}])
    subs = json.dumps(["What is the disclosure deadline?"])
    formatted = RETRIEVAL_PROMPT.format(identified_parts=parts, sub_questions=subs)
    assert "1026" in formatted
    assert "disclosure deadline" in formatted


@patch("app.agents.graph.get_llm")
def test_query_agent_identifies_correct_parts(mock_get_llm):
    """query_agent_node() should parse LLM JSON output into state fields."""
    from langchain_core.messages import AIMessage
    from app.agents.graph import query_agent_node

    llm_response = AIMessage(
        content=json.dumps({
            "identified_parts": [{"title": "12", "part": "1026", "section": "19", "reason": "Reg Z mortgage disclosures"}],
            "question_type": "procedural",
            "sub_questions": ["What are the timing requirements?"],
            "needs_comparison": False,
        })
    )

    mock_llm = MagicMock()
    mock_llm.bind_tools.return_value = mock_llm
    mock_llm.invoke.return_value = llm_response
    mock_get_llm.return_value = mock_llm

    state = _make_state(question="What disclosures must a creditor provide before closing a mortgage under Reg Z?")
    result = query_agent_node(state)

    assert "identified_parts" in result
    assert len(result["identified_parts"]) >= 1
    assert result["question_type"] == "procedural"
    assert result["needs_comparison"] is False
