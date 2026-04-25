# RegulationQA — Multi-Agent Regulatory Q&A

RegulationQA answers natural language questions about US banking regulations with **exact CFR citations** sourced live from ecfr.gov. Unlike a static RAG chatbot, RegQ fetches regulation text at query time, auto-resolves cross-references through a Neo4j citation graph, and ties every sentence in its answer to a verifiable CFR section.

---

## Architecture

```
![Architecture](regulation_qa/images)

---

## Tech Stack

| Component       | Technology                                    |
|-----------------|-----------------------------------------------|
| API layer       | FastAPI + uvicorn + sse-starlette             |
| Agent pipeline  | LangGraph ≥ 0.2 + LangChain ≥ 0.3            |
| Primary LLM     | Ollama llama3.1:8b (local, free)             |
| Cloud LLM       | Groq llama-3.1-8b-instant (free fallback)    |
| MCP server      | FastMCP ≥ 2.0                                 |
| Citation graph  | Neo4j 5 (community)                           |
| Semantic cache  | ChromaDB ≥ 0.5 + sentence-transformers        |
| Embeddings      | all-MiniLM-L6-v2 (local, no API key)         |
| HTTP client     | httpx + tenacity (retry)                      |
| Database        | SQLAlchemy async + aiosqlite (SQLite)         |
| Config          | pydantic-settings                             |
| Logging         | Rich                                          |

---

## Quickstart

### Option A — Docker Compose (recommended)

```bash
# 1. Clone and enter the project
git clone <repo> && cd regq

# 2. Copy and configure environment
cp .env.example .env
# Edit .env: set LLM_PROVIDER=groq and add your GROQ_API_KEY
# (free at https://console.groq.com — no GPU required)
# OR keep LLM_PROVIDER=ollama if you have Ollama running locally

# 3. Start Neo4j + RegQ API
docker compose up --build

# 4. Ask a question
curl -X POST http://localhost:8000/chat/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What disclosures must a creditor provide before closing a mortgage under Reg Z?"}'
```

### Option B — Local development

```bash
# Prerequisites: Python 3.11+, Neo4j running locally, Ollama or Groq key

pip install -e ".[dev]"
cp .env.example .env   # edit as needed

# Start the API
uvicorn app.main:app --reload --port 8000
```

---

## Example Q&A

**Question:**
> What disclosures must a creditor provide before closing a mortgage under Reg Z?

**Answer (abridged):**

Under Regulation Z (Truth in Lending Act), a creditor must provide the following disclosures before closing a mortgage loan:

**1. Loan Estimate (3 business days after application)**
The creditor must deliver or mail a Loan Estimate no later than three business days after receiving the consumer's application [12 CFR § 1026.19(a)(1)(i)]. The Loan Estimate must include the loan terms, projected payments, and closing cost estimates.

**2. Closing Disclosure (3 business days before consummation)**
The creditor must provide the Closing Disclosure no later than three business days before consummation of the transaction [12 CFR § 1026.19(f)(1)(ii)]. This document reflects the actual loan terms and closing costs.

**3. Right of Rescission Notice (refinances only)**
For non-purchase transactions secured by the consumer's principal dwelling, the creditor must provide a Notice of Right to Rescind [12 CFR § 1026.23(b)]. The consumer has three business days to rescind.

**Related Regulations:**
- 12 CFR Part 1024 (RESPA — Real Estate Settlement Procedures)
- 12 CFR § 1026.23 (Right of rescission)

*Confidence: high*

---

## API Reference

### Chat endpoints

```bash
# Synchronous Q&A
curl -X POST http://localhost:8000/chat/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Regulation B?", "session_id": "my-session"}'

# Streaming Q&A (SSE)
curl -N -X POST http://localhost:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the difference between Reg B and Reg Z on credit discrimination?"}'

# Session history
curl http://localhost:8000/chat/history/my-session

# Recent sessions
curl http://localhost:8000/chat/sessions

# Delete session
curl -X DELETE http://localhost:8000/chat/session/my-session
```

### Regulation browsing endpoints

```bash
# List all CFR titles
curl http://localhost:8000/regulations/titles

# List parts for Title 12 (from Neo4j or eCFR)
curl http://localhost:8000/regulations/parts/12

# Table of contents for Part 1026 (Reg Z)
curl http://localhost:8000/regulations/structure/12/1026

# Fetch a specific section
curl http://localhost:8000/regulations/section/12/1026/19

# Recently amended parts
curl "http://localhost:8000/regulations/changes/12?days=90"

# Citation graph for Part 1026
curl http://localhost:8000/regulations/graph/12/1026

# Full-text search
curl "http://localhost:8000/regulations/search?q=mortgage+disclosure&title=12"
```

---

## Architecture Decision Records

### ADR-001: Live eCFR API over pre-indexed vector store

**Context:** Regulation text is amended regularly by federal agencies.

**Decision:** RegQ fetches regulation text live from ecfr.gov at query time rather than from a pre-built index. ChromaDB is used only as a semantic cache keyed on version hash — it is invalidated when the eCFR version endpoint signals an amendment.

**Consequence:** Answers always reflect current regulatory text. Cache warm-up is lazy; cold queries are slightly slower but always accurate.

---

### ADR-002: Neo4j for cross-reference graph over flat metadata

**Context:** CFR regulations are densely cross-referenced. "Which regulations reference Part 1026?" is a graph traversal question, not a similarity search.

**Decision:** Each fetched section is upserted as a `CfrSection` node in Neo4j. When the cross-reference resolver agent identifies a `§ X.Y` reference in text, it creates a `REFERENCES` edge. Cypher path queries answer relational questions that vector search cannot express.

**Consequence:** The graph grows incrementally with each query. Multi-hop citation chains can be traversed in milliseconds via Cypher, enabling relational Q&A that would require many round-trips with a flat store.

---

### ADR-003: 4 specialised agents over a single monolithic agent

**Context:** A single agent given all tools and a complex regulation question reliably fails — it either skips retrieval, loses track of citations mid-answer, or exhausts its context window before synthesising.

**Decision:** The pipeline is split into four agents with bounded responsibilities: (1) query understanding, (2) text retrieval, (3) cross-reference resolution, (4) answer synthesis. Each agent has a focused system prompt and only the tools it needs. State is passed forward via LangGraph.

**Consequence:** Each stage is independently testable and its failure mode is diagnosable without re-running the full pipeline. The synthesis agent receives clean, pre-fetched context and focuses entirely on writing a cited answer.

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
│   ├── core/           # Config, logging, LLM factory
│   ├── db/             # SQLAlchemy models (Q&A history, version cache)
│   ├── ecfr/           # eCFR API async client
│   ├── graph/          # Neo4j citation graph client
│   ├── rag/            # ChromaDB semantic cache
│   ├── agents/         # LangGraph pipeline (state, prompts, tools, graph)
│   ├── mcp/            # FastMCP server
│   └── api/routes/     # FastAPI endpoints (chat + regulations)
├── tests/              # pytest test suite
├── data/               # Runtime data (gitignored)
├── docker-compose.yml
├── Dockerfile
└── pyproject.toml
```

Each layer depends only on the layers below it — tools depend on clients, agents depend on tools, API depends on agents. Configuration flows exclusively through `app/core/config.py` via `get_settings()`.
