# RegulationQA — Agentic AI System for US Banking Regulations

> A multi-agent AI system that answers natural language questions about US banking regulations with **verifiable citations**, **live regulatory data**, and **graph-based cross-reference resolution** — built entirely on open-source tooling with no paid API dependencies.

![Architecture](images/architecture.png)

---

## Why This Project Is Different

Most RAG chatbots pre-index documents into a vector store and retrieve the closest chunks. That approach has three failure modes for regulatory use: stale data, missing cross-references, and uncited answers.

RegulationQA solves all three:

| Problem | Standard RAG | RegulationQA |
|---|---|---|
| Regulation text changes | Stale index until reindexed | Live fetch from ecfr.gov at query time |
| "What does § 1026.19 reference?" | Not answerable with vector search | Graph traversal in Neo4j |
| Hallucinated citations | Common | Every claim tied to a fetched CFR section |
| Single agent loses context on complex questions | Yes | 4 specialised agents with bounded responsibility |

---

## Key Technical Highlights

### Multi-Agent Orchestration with LangGraph
The pipeline is a **directed acyclic graph** of 4 specialised agents, each with its own system prompt, tool set, and bounded responsibility. State flows forward through a typed `RegQState` schema. No agent can invoke another's tools — this prevents the context collapse that plagues monolithic agents on complex multi-step questions.

```
Query Understanding → CFR Retrieval → Cross-Reference Resolver → Answer Synthesis
```

Each node runs a **ReAct loop** (Reason + Act): the LLM reasons about which tool to call, executes it, observes the result, and repeats — up to 6 iterations per agent before forcing completion.

### Agentic Tool Use
7 LangChain tools are distributed across agents based on responsibility:
- `search_regulations` — full-text eCFR search
- `get_cfr_section` — fetch + cache a specific regulation section
- `get_cfr_part_structure` — table of contents for a CFR part
- `get_section_cross_references` — query Neo4j citation graph
- `search_cached_regulations` — semantic search over ChromaDB
- `get_recent_changes` — amendment history from eCFR versioning API
- `get_cfr_part_text` — full part text for broad questions

### Graph RAG via Neo4j
CFR regulations are a **citation network**, not a flat document set. RegulationQA models this directly: each fetched section becomes a `CfrSection` node; every cross-reference (`§ 1026.18`, `12 CFR Part 1024`) becomes a `REFERENCES` edge. Cypher path traversal answers relational questions that vector similarity search fundamentally cannot — e.g. *"which regulations reference Part 1026?"* or *"trace the citation chain from § 1026.19 up to 3 hops"*.

### Hybrid Retrieval: Live API + Semantic Cache
Retrieval is a two-layer system:
1. **ChromaDB semantic cache** — checked first; stores 800-char overlapping text chunks with `all-MiniLM-L6-v2` local embeddings (no API key). Invalidated when eCFR signals a version hash change.
2. **Live eCFR API** — fetched on cache miss via async httpx with tenacity retry (3 attempts, exponential backoff). Results are immediately written back to ChromaDB and upserted to Neo4j.

This means the first query for a section hits the live API; every subsequent query is sub-second from the semantic cache.

### Streaming Agent Events via SSE
The `/chat/stream` endpoint yields **Server-Sent Events** as each agent completes — users see which agent is running in real time. The Streamlit UI renders agent progress live with status labels before the final answer appears.

### Model Context Protocol (MCP) Server
All 7 tools are also exposed as an **MCP server** via FastMCP, making the entire regulatory tool suite available to any MCP-compatible client (Claude Desktop, Cursor, etc.) without any additional integration code.

### LLM-Agnostic Design
The LLM factory (`app/core/llm.py`) is the single source of truth — swap between Ollama (local, no cost, no data leaving your machine) and Groq (free cloud API, faster) by changing one env var. No agent instantiates an LLM directly.

---


## Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| Agent orchestration | **LangGraph ≥ 0.2** | Stateful multi-agent DAG with typed state |
| Agent tooling | **LangChain ≥ 0.3** | Tool definitions, ReAct loop, message passing |
| Primary LLM | **Ollama + llama3.1:8b** | Local inference, zero cost, data stays on-device |
| Cloud LLM fallback | **Groq** (free tier) | llama-3.1-8b-instant, faster than local |
| MCP server | **FastMCP ≥ 2.0** | Exposes all tools to MCP-compatible clients |
| Citation graph | **Neo4j 5** | Graph DB for CFR cross-reference traversal (Cypher) |
| Semantic cache | **ChromaDB ≥ 0.5** | Vector store for cached regulation chunks |
| Embeddings | **sentence-transformers** | all-MiniLM-L6-v2, runs locally, no API key |
| Data source | **eCFR REST API** | Live regulation text from ecfr.gov |
| API layer | **FastAPI + uvicorn** | Async REST API + SSE streaming |
| UI | **Streamlit** | Chat, CFR browser, citation graph viewer |
| Database | **SQLAlchemy async + aiosqlite** | Q&A session history |
| Config | **pydantic-settings** | Type-safe env-based configuration |
| Containerisation | **Docker Compose** | Neo4j + API + Streamlit in one command |

---

## Quickstart

```bash
# 1. Clone the repo
git clone <repo> && cd regq

# 2. Set up environment (Groq is free and needs no GPU)
cp .env.example .env
# Add: LLM_PROVIDER=groq and GROQ_API_KEY=<your_key>
# Free key at https://console.groq.com

# 3. Start everything
docker compose up --build

# API  → http://localhost:8000
# UI   → http://localhost:8501
# Neo4j → http://localhost:7474  (user: neo4j / pass: regqpassword)
```

**Ask a question via API:**
```bash
curl -X POST http://localhost:8000/chat/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What disclosures must a creditor provide before closing a mortgage under Reg Z?"}'
```

**Stream agent events in real time:**
```bash
curl -N -X POST http://localhost:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the difference between Reg B and Reg Z on credit discrimination?"}'
```

---

## Example Answer

**Question:** *What disclosures must a creditor provide before closing a mortgage under Reg Z?*

**Answer:**

Under Regulation Z (Truth in Lending Act), a creditor must provide the following disclosures before closing a mortgage loan:

**1. Loan Estimate** *(3 business days after application)*
The creditor must deliver or mail a Loan Estimate no later than three business days after receiving the consumer's application **[12 CFR § 1026.19(a)(1)(i)]**. It must include the loan terms, projected payments, and closing cost estimates.

**2. Closing Disclosure** *(3 business days before consummation)*
The creditor must provide the Closing Disclosure no later than three business days before consummation **[12 CFR § 1026.19(f)(1)(ii)]**. This document reflects the actual loan terms and closing costs.

**3. Right of Rescission Notice** *(refinances only)*
For non-purchase transactions secured by the consumer's principal dwelling, the creditor must provide a Notice of Right to Rescind **[12 CFR § 1026.23(b)]**. The consumer has three business days to rescind.

**Related Regulations:** 12 CFR Part 1024 (RESPA), 12 CFR § 1026.23

*Confidence: **HIGH** — answer fully supported by fetched regulatory text*

---

## Architecture Decision Records

### ADR-001 — Live eCFR API over a pre-indexed vector store

**Problem:** Regulation text is amended regularly. A stale vector index produces stale — and potentially legally incorrect — answers.

**Decision:** Fetch regulation text live from ecfr.gov at query time. ChromaDB is used exclusively as a semantic cache keyed on the eCFR version hash. When the versioning API signals an amendment, cached chunks are invalidated and the next query re-fetches live.

**Outcome:** Answers always reflect current regulatory text. Cold queries pay a single network round-trip; warm queries return from the semantic cache in milliseconds.

---

### ADR-002 — Neo4j citation graph over flat metadata

**Problem:** CFR cross-references form a dense citation network. "Which regulations reference Part 1026?" or "trace the citation chain from § 1026.19" are graph traversal questions — they cannot be expressed as a similarity search over flat metadata.

**Decision:** Every fetched section is upserted as a `CfrSection` node. Every detected cross-reference becomes a `REFERENCES` edge. Cypher `MATCH path = ... -[:REFERENCES*1..3]->` traversals answer relational questions in milliseconds and grow the graph incrementally with each query.

**Outcome:** The system can answer structural questions about how regulations relate to each other — a capability that is architecturally impossible in a pure vector-search system.

---

### ADR-003 — 4 specialised agents over a single monolithic agent

**Problem:** A single agent with all tools and a complex regulation question reliably fails — it either skips retrieval steps, loses track of citation sources mid-answer, or exhausts its context window before synthesising.

**Decision:** Split into four agents with single responsibilities and bounded tool sets. State is passed forward via LangGraph's typed `RegQState`. The synthesis agent receives only clean, pre-fetched regulatory text and focuses entirely on writing a cited answer — it has no retrieval tools and cannot be distracted.

**Outcome:** Each agent stage is independently testable. Failures are diagnosable per-agent without re-running the full pipeline. Agent traces are stored and visible in the Streamlit UI.

---

## API Reference

```bash
# Chat
POST /chat/ask           # Synchronous Q&A with citations
POST /chat/stream        # SSE streaming — agent events in real time
GET  /chat/history/{id}  # Q&A history for a session
GET  /chat/sessions      # All recent sessions
DELETE /chat/session/{id}

# CFR browsing
GET /regulations/titles
GET /regulations/structure/{title}/{part}
GET /regulations/section/{title}/{part}/{section}
GET /regulations/changes/{title}?days=90
GET /regulations/graph/{title}/{part}    # Citation subgraph (nodes + edges)
GET /regulations/search?q=...&title=12

# Meta
GET /health
GET /docs                # Interactive Swagger UI
```

---

## Running Tests

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

---

## Project Structure

```
regq/
├── app/
│   ├── core/           # Config (pydantic-settings), logging (Rich), LLM factory
│   ├── db/             # SQLAlchemy async models — Q&A history, version cache
│   ├── ecfr/           # Async eCFR API client — live fetch, XML parsing, xref extraction
│   ├── graph/          # Neo4j async driver — citation graph CRUD + Cypher helpers
│   ├── rag/            # ChromaDB semantic cache — chunking, embeddings, invalidation
│   ├── agents/
│   │   ├── state.py    # RegQState TypedDict — shared pipeline state schema
│   │   ├── prompts.py  # System prompts for all 4 agents
│   │   ├── tools.py    # 7 LangChain @tool functions + tool registries per agent
│   │   └── graph.py    # LangGraph DAG — ReAct loops, run_query(), stream_query()
│   ├── mcp/            # FastMCP server — all tools exposed as MCP resources
│   └── api/routes/     # FastAPI — /chat (ask, stream, history) + /regulations
├── streamlit_app.py    # Streamlit UI — chat, CFR browser, citation graph, history
├── tests/              # pytest-asyncio test suite
├── docker-compose.yml  # Neo4j + API + Streamlit in one command
├── Dockerfile
└── pyproject.toml
```
