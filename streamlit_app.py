"""Streamlit UI for RegQ — chat interface, CFR browser, citation graph, and session history."""

import json
import uuid
from typing import Iterator

import os

import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

API_BASE = os.environ.get("API_BASE", "http://localhost:8000")

st.set_page_config(
    page_title="RegQ — Regulatory Q&A",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Session state defaults
# ---------------------------------------------------------------------------

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {role, content, citations, confidence, trace}
if "api_base" not in st.session_state:
    st.session_state.api_base = API_BASE

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def api(path: str, method: str = "GET", **kwargs) -> dict | list | None:
    """Make a request to the RegQ API and return parsed JSON, or None on error."""
    url = f"{st.session_state.api_base}{path}"
    try:
        resp = requests.request(method, url, timeout=120, **kwargs)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot reach RegQ API. Is `docker compose up` running?")
        return None
    except Exception as exc:
        st.error(f"API error: {exc}")
        return None


def stream_ask(question: str) -> Iterator[str]:
    """Yield SSE event strings from the /chat/stream endpoint."""
    url = f"{st.session_state.api_base}/chat/stream"
    payload = {"question": question, "session_id": st.session_state.session_id}
    with requests.post(url, json=payload, stream=True, timeout=180) as resp:
        for line in resp.iter_lines():
            if line:
                decoded = line.decode("utf-8")
                if decoded.startswith("data: "):
                    yield decoded[6:]


def render_citations(citations: list[dict]) -> None:
    """Render a list of citation dicts as styled badges."""
    if not citations:
        return
    st.markdown("**Citations**")
    cols = st.columns(min(len(citations), 4))
    for i, cite in enumerate(citations):
        with cols[i % 4]:
            ref = cite.get("cfr_ref", cite.get("section_id", ""))
            st.markdown(
                f'<span style="background:#e8f4f8;border:1px solid #b0d4e8;'
                f'border-radius:4px;padding:2px 8px;font-size:0.8em;">'
                f"📋 {ref}</span>",
                unsafe_allow_html=True,
            )


def confidence_badge(confidence: str) -> str:
    """Return a coloured HTML badge for confidence level."""
    colours = {"high": "#2e7d32", "medium": "#f57c00", "low": "#c62828"}
    colour = colours.get(confidence, "#666")
    return (
        f'<span style="background:{colour};color:white;border-radius:4px;'
        f'padding:2px 10px;font-size:0.8em;font-weight:bold;">'
        f"{confidence.upper()}</span>"
    )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("⚖️ RegQ")
    st.caption("Multi-Agent Regulatory Q&A")

    st.divider()

    # API url override
    st.session_state.api_base = st.text_input(
        "API URL", value=st.session_state.api_base, help="RegQ FastAPI base URL"
    )

    # Health check
    if st.button("Check API Health", use_container_width=True):
        health = api("/health")
        if health:
            neo4j_ok = health.get("neo4j_connected", False)
            st.success(f"API online — LLM: **{health.get('llm_provider')}**")
            st.info(f"Neo4j: {'✅ connected' if neo4j_ok else '⚠️ not connected'}")

    st.divider()

    # Session management
    st.markdown("**Session**")
    st.code(st.session_state.session_id[:18] + "...", language=None)
    col1, col2 = st.columns(2)
    with col1:
        if st.button("New session", use_container_width=True):
            st.session_state.session_id = str(uuid.uuid4())
            st.session_state.messages = []
            st.rerun()
    with col2:
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    st.divider()

    # Quick-reference CFR parts
    st.markdown("**Key Title 12 Parts**")
    parts_ref = {
        "Reg Z (TILA)": "1026",
        "Reg B (ECOA)": "1002",
        "Reg E (EFT)": "1005",
        "RESPA": "1024",
        "HMDA": "1003",
        "Basel III": "217",
        "FDIC Insurance": "330",
    }
    for name, part in parts_ref.items():
        st.markdown(f"- **{name}** — Part {part}")

# ---------------------------------------------------------------------------
# Main tabs
# ---------------------------------------------------------------------------

tab_chat, tab_browse, tab_graph, tab_history = st.tabs(
    ["💬 Chat", "📖 Browse CFR", "🔗 Citation Graph", "🕑 History"]
)

# ============================================================
# TAB 1 — CHAT
# ============================================================
with tab_chat:
    st.header("Ask a Regulation Question")

    # Replay existing messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_citations(msg.get("citations", []))
                if msg.get("confidence"):
                    st.markdown(
                        confidence_badge(msg["confidence"]), unsafe_allow_html=True
                    )
                if msg.get("related"):
                    with st.expander("Related Regulations"):
                        for r in msg["related"]:
                            st.markdown(f"- {r}")
                if msg.get("trace"):
                    with st.expander("Agent Trace", expanded=False):
                        for step in msg["trace"]:
                            st.markdown(
                                f"`{step.get('agent')}` → **{step.get('action')}**  \n"
                                f"{step.get('result_summary', '')[:120]}"
                            )

    # Suggested questions
    if not st.session_state.messages:
        st.markdown("**Try asking:**")
        suggestions = [
            "What disclosures must a creditor provide before closing a mortgage under Reg Z?",
            "What is the difference between Reg B and Reg Z on credit discrimination?",
            "What are the HMDA reporting requirements for mortgage lenders?",
            "Which CFR parts govern electronic fund transfers?",
        ]
        cols = st.columns(2)
        for i, q in enumerate(suggestions):
            if cols[i % 2].button(q, use_container_width=True, key=f"sug_{i}"):
                st.session_state._prefill = q
                st.rerun()

    # Prefill from suggestion click
    prefill = st.session_state.pop("_prefill", "")

    question = st.chat_input("Ask about US banking regulations…")
    if prefill:
        question = prefill

    if question:
        # Add user message
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        # Stream the answer
        with st.chat_message("assistant"):
            answer_placeholder = st.empty()
            agent_status = st.empty()
            full_answer = ""
            agent_events: list[dict] = []

            try:
                for raw in stream_ask(question):
                    if raw == "[DONE]":
                        break
                    try:
                        event = json.loads(raw)
                    except json.JSONDecodeError:
                        continue

                    event_type = event.get("event", "")
                    agent = event.get("agent", "")

                    if event_type == "agent_done":
                        agent_events.append(event)
                        labels = {
                            "query_agent": "🔍 Identifying CFR parts…",
                            "retrieval_agent": "📥 Fetching regulation text…",
                            "resolver_agent": "🔗 Resolving cross-references…",
                            "synthesis_agent": "✍️ Writing cited answer…",
                        }
                        agent_status.info(labels.get(agent, f"Agent {agent} done"))
                        if agent == "synthesis_agent":
                            full_answer = event.get("content", "")
                            answer_placeholder.markdown(full_answer)

                    elif event_type == "complete":
                        agent_status.empty()

            except Exception as exc:
                # Fall back to synchronous ask
                agent_status.info("Streaming unavailable — fetching answer…")
                result = api(
                    "/chat/ask",
                    method="POST",
                    json={"question": question, "session_id": st.session_state.session_id},
                )
                if result:
                    full_answer = result.get("answer", "")
                    answer_placeholder.markdown(full_answer)
                    citations = result.get("citations", [])
                    confidence = result.get("confidence", "low")
                    related = result.get("related_regulations", [])
                    trace = result.get("agent_trace", [])
                    render_citations(citations)
                    st.markdown(confidence_badge(confidence), unsafe_allow_html=True)
                    agent_status.empty()
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": full_answer,
                            "citations": citations,
                            "confidence": confidence,
                            "related": related,
                            "trace": trace,
                        }
                    )
                    st.rerun()

            # Fetch full result for metadata after streaming
            if full_answer:
                result = api(
                    "/chat/ask",
                    method="POST",
                    json={"question": question, "session_id": st.session_state.session_id},
                )
                citations = result.get("citations", []) if result else []
                confidence = result.get("confidence", "low") if result else "low"
                related = result.get("related_regulations", []) if result else []
                trace = result.get("agent_trace", []) if result else agent_events

                render_citations(citations)
                st.markdown(confidence_badge(confidence), unsafe_allow_html=True)
                if related:
                    with st.expander("Related Regulations"):
                        for r in related:
                            st.markdown(f"- {r}")
                if trace:
                    with st.expander("Agent Trace", expanded=False):
                        for step in trace:
                            st.markdown(
                                f"`{step.get('agent')}` → **{step.get('action')}**  \n"
                                f"{step.get('result_summary', '')[:120]}"
                            )

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": full_answer,
                        "citations": citations,
                        "confidence": confidence,
                        "related": related,
                        "trace": trace,
                    }
                )

# ============================================================
# TAB 2 — BROWSE CFR
# ============================================================
with tab_browse:
    st.header("Browse CFR Regulations")

    col_left, col_right = st.columns([1, 2])

    with col_left:
        st.subheader("Title & Part")

        title = st.selectbox(
            "CFR Title",
            options=["12", "11", "13", "15", "17"],
            index=0,
            help="Title 12 = Banks and Banking",
        )

        part = st.text_input("Part number", value="1026", placeholder="e.g. 1026")
        section = st.text_input("Section (optional)", placeholder="e.g. 19")

        fetch_structure = st.button("Get Structure", use_container_width=True)
        fetch_section = st.button("Get Section Text", use_container_width=True, disabled=not section)
        fetch_changes = st.button("Recent Changes (90 days)", use_container_width=True)

    with col_right:
        if fetch_structure and part:
            with st.spinner("Fetching table of contents…"):
                data = api(f"/regulations/structure/{title}/{part}")
            if data:
                st.subheader(f"Structure — {title} CFR Part {part}")
                st.json(data, expanded=2)

        if fetch_section and part and section:
            with st.spinner(f"Fetching § {part}.{section}…"):
                data = api(f"/regulations/section/{title}/{part}/{section}")
            if data:
                st.subheader(f"[{title} CFR § {part}.{section}]")
                source = data.get("source", "api")
                st.caption(
                    f"Source: {'📦 ChromaDB cache' if source == 'chroma_cache' else '🌐 Live eCFR API'} "
                    f"| Fetched: {data.get('fetched_at', '')[:19]}"
                )
                st.markdown(data.get("text", "No text returned."))
                st.markdown(f"[View on eCFR ↗]({data.get('url', '')})")

        if fetch_changes:
            with st.spinner("Checking recent amendments…"):
                data = api(f"/regulations/changes/{title}")
            if data:
                st.subheader(f"Recently Amended Parts — Title {title}")
                if data:
                    for item in data:
                        st.markdown(
                            f"**Part {item.get('part')}** — amended {item.get('amendment_date', '')[:10]}"
                        )
                else:
                    st.info("No amendments found in the last 90 days.")

        # Search box
        st.divider()
        st.subheader("Full-Text Search")
        search_q = st.text_input("Search query", placeholder="e.g. mortgage disclosure timing")
        if st.button("Search eCFR", use_container_width=True) and search_q:
            with st.spinner("Searching…"):
                results = api(f"/regulations/search?q={search_q}&title={title}&per_page=10")
            if results:
                for r in results:
                    with st.expander(
                        f"[{r.get('title')} CFR Part {r.get('part')} § {r.get('section')}] {r.get('label', '')}"
                    ):
                        st.markdown(r.get("excerpt", ""))
                        if r.get("url"):
                            st.markdown(f"[View on eCFR ↗]({r.get('url')})")

# ============================================================
# TAB 3 — CITATION GRAPH
# ============================================================
with tab_graph:
    st.header("Citation Graph")
    st.caption("Shows which CFR sections reference each other. Populates as you ask questions.")

    gcol1, gcol2 = st.columns([1, 3])
    with gcol1:
        g_title = st.text_input("Title", value="12", key="g_title")
        g_part = st.text_input("Part", value="1026", key="g_part")
        load_graph = st.button("Load Graph", use_container_width=True)

    with gcol2:
        if load_graph:
            with st.spinner("Loading citation graph from Neo4j…"):
                graph_data = api(f"/regulations/graph/{g_title}/{g_part}")

            if graph_data:
                nodes = graph_data.get("nodes", [])
                edges = graph_data.get("edges", [])

                if not nodes:
                    st.info(
                        "No nodes yet for this part. Ask a question about it first to populate the graph."
                    )
                else:
                    st.success(f"{len(nodes)} sections, {len(edges)} citation edges")

                    # Render as an interactive table-based graph summary
                    st.markdown("**Sections in graph:**")
                    for node in nodes:
                        sid = node.get("id", "")
                        snippet = node.get("text_snippet", "")[:120]
                        st.markdown(
                            f"- `{sid}` — {snippet}{'…' if len(node.get('text_snippet','')) > 120 else ''}"
                        )

                    if edges:
                        st.markdown("**Citation edges (A → B means A references B):**")
                        for edge in edges:
                            st.markdown(f"- `{edge.get('from')}` → `{edge.get('to')}`")

                    # Try to render visual graph with pyvis if available
                    try:
                        from pyvis.network import Network
                        import streamlit.components.v1 as components

                        net = Network(height="500px", width="100%", directed=True, bgcolor="#0e1117", font_color="white")
                        net.barnes_hut()

                        added_nodes = set()
                        for node in nodes:
                            nid = node.get("id", "")
                            if nid not in added_nodes:
                                net.add_node(nid, label=nid, title=node.get("text_snippet", "")[:200], color="#4fc3f7")
                                added_nodes.add(nid)

                        for edge in edges:
                            frm = edge.get("from", "")
                            to = edge.get("to", "")
                            if frm not in added_nodes:
                                net.add_node(frm, label=frm, color="#ef5350")
                                added_nodes.add(frm)
                            if to not in added_nodes:
                                net.add_node(to, label=to, color="#ef5350")
                                added_nodes.add(to)
                            net.add_edge(frm, to, color="#90a4ae")

                        net.save_graph("/tmp/regq_graph.html")
                        with open("/tmp/regq_graph.html") as f:
                            html = f.read()
                        components.html(html, height=520)

                    except ImportError:
                        st.info("Install `pyvis` for an interactive visual graph: `pip install pyvis`")

# ============================================================
# TAB 4 — HISTORY
# ============================================================
with tab_history:
    st.header("Session History")

    col_h1, col_h2 = st.columns([1, 2])

    with col_h1:
        st.subheader("Recent Sessions")
        if st.button("Refresh", use_container_width=True):
            st.rerun()

        sessions = api("/chat/sessions") or []
        if not sessions:
            st.info("No sessions yet.")
        else:
            for s in sessions:
                sid = s.get("session_id", "")
                count = s.get("question_count", 0)
                last = s.get("last_activity", "")[:19]
                active = sid == st.session_state.session_id
                label = f"{'▶ ' if active else ''}{sid[:16]}… ({count}Q)"
                if st.button(label, key=f"sess_{sid}", use_container_width=True):
                    st.session_state._view_session = sid

    with col_h2:
        view_sid = st.session_state.get("_view_session", st.session_state.session_id)
        st.subheader(f"Q&A — `{view_sid[:20]}…`")

        history = api(f"/chat/history/{view_sid}") or []
        if not history:
            st.info("No questions in this session yet.")
        else:
            for item in history:
                with st.expander(f"Q: {item.get('question', '')[:80]}"):
                    st.markdown(f"**Confidence:** {item.get('confidence', 'low').upper()}")
                    st.markdown(item.get("answer", ""))
                    citations = item.get("citations", [])
                    if citations:
                        render_citations(citations)
                    st.caption(f"Asked: {item.get('created_at', '')[:19]}")

        if view_sid and st.button("🗑️ Delete this session", type="secondary"):
            result = api(f"/chat/session/{view_sid}", method="DELETE")
            if result:
                st.success(f"Deleted {result.get('deleted_records', 0)} records.")
                if "_view_session" in st.session_state:
                    del st.session_state["_view_session"]
                st.rerun()
