# Configurable RAG Assistant with Skills and MCP

A document question-answering assistant that answers **only from your own documents**, cites every claim as `[file, p. N]`, and says *"Not found in the documents."* when the answer is not there.

It can be used in three ways:

1. **Chat UI** (Next.js): streaming answers, clickable citations, formatted equations, upload and delete of documents, collection and skill pickers, thumbs up/down.
2. **HTTP API** (FastAPI): `/chat`, `/chat/stream`, `/ingest`, `/documents`, `/feedback`, ...
3. **MCP server**: lets any MCP client (Claude Desktop, Cursor, MCP Inspector, ...) call `search_documents`, `ask`, `list_collections`, `list_skills`, and use skills as MCP prompts.

An optional **semantic cache** can reuse the answer to a near-identical question.

Behaviour is changed without code, with **Skills**: folders containing a `SKILL.md` that are hot-reloaded.

---

## Contents

1. [Architecture](#1-architecture)
2. [Ingestion pipeline](#2-ingestion-pipeline)
3. [Query pipeline](#3-query-pipeline)
4. [Retrieval in detail](#4-retrieval-in-detail)
5. [Skills system](#5-skills-system)
6. [MCP server](#6-mcp-server)
7. [Chat UI, upload and feedback](#7-chat-ui-upload-and-feedback)
8. [Quick start (Docker)](#8-quick-start-docker)
9. [Local development](#9-local-development)
10. [Configuration reference](#10-configuration-reference)
11. [HTTP API reference](#11-http-api-reference)
12. [MCP client configuration](#12-mcp-client-configuration)
13. [Testing and evaluation](#13-testing-and-evaluation)
14. [Observability](#14-observability)
15. [Known limits](#15-known-limits)
16. [Repository layout](#16-repository-layout)
17. [Design decisions](#17-design-decisions)

---

## 1. Architecture

The complete pipeline in one picture: [docs/rag-pipeline-architecture.svg](docs/rag-pipeline-architecture.svg).

![Complete RAG pipeline](docs/rag-pipeline-architecture.svg)

Component view:

```mermaid
flowchart LR
    subgraph Clients
        UI["Chat UI<br/>Next.js :3000"]
        MC["MCP clients<br/>Claude Desktop, Cursor,<br/>MCP Inspector"]
        CLI["CLI<br/>app.ingest, app.generate,<br/>eval.*"]
    end

    subgraph Backend["Python backend (one image, three entry points)"]
        API["FastAPI :8000<br/>app.api"]
        MCPS["MCP server :8765<br/>app.mcp_server"]
        CORE["Shared core<br/>retrieval, rerank, context,<br/>generate, skills, rewrite"]
        JOBS["Ingest job queue<br/>app.ingest_jobs<br/>1 worker thread"]
    end

    subgraph Models["Local models (CPU)"]
        EMB["BAAI/bge-m3<br/>embeddings 1024-d"]
        RR["BAAI/bge-reranker-base<br/>cross-encoder"]
        DOC["Docling<br/>PDF/DOCX parser"]
    end

    DB[("PostgreSQL 16<br/>+ pgvector<br/>documents, chunks,<br/>feedback, answer_cache")]
    SK[["skills/*/SKILL.md<br/>hot reloaded"]]
    LLM{{"LLM provider<br/>Gemini  |  Ollama"}}

    UI -- "HTTP + SSE" --> API
    MC -- "stdio / Streamable HTTP" --> MCPS
    CLI --> CORE
    API --> CORE
    MCPS --> CORE
    API --> JOBS
    JOBS --> DOC
    JOBS --> EMB
    CORE --> EMB
    CORE --> RR
    CORE --> DB
    JOBS --> DB
    CORE --> SK
    CORE --> LLM
```

The API and the MCP server are thin front doors over the **same core**, so a question gets the same retrieval, the same skills and the same refusal rules whichever way it arrives.

---

## 2. Ingestion pipeline

```mermaid
flowchart LR
    F["File<br/>PDF / DOCX / ..."] --> P["Parse<br/>Docling<br/>(formula enrichment on)"]
    P --> B["Blocks<br/>text, tables, headings<br/>with page numbers"]
    B --> C["Semantic chunking<br/>split where adjacent-sentence<br/>similarity drops<br/>300-600 tokens"]
    C --> E["Embed<br/>bge-m3, batches of 32"]
    E --> S[("Save<br/>documents + chunks<br/>HNSW + tsvector indexes")]
```

- **Skip-unchanged**: each file has a `content_hash`. Re-ingesting an unchanged file does nothing; a changed file replaces its old chunks.
- **Delete**: `python -m app.ingest --delete FILE_NAME --collection NAME` removes a document and its chunks (`ON DELETE CASCADE`).
- **Collections**: every chunk belongs to a collection (`^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$`). Queries target one collection or all (`"*"`).
- **Progress**: `ingest_file(..., progress=callback)` reports the stages `reading`, `parsing`, `chunking`, `embedding`, `saving` with a 0-1 fraction; the UI shows it as a progress bar.

### Upload flow (UI → backend)

```mermaid
sequenceDiagram
    participant U as Browser
    participant A as FastAPI
    participant Q as Job queue (1 worker)
    participant D as Docling + bge-m3
    participant P as PostgreSQL

    U->>A: POST /ingest (multipart: file, collection)
    A->>A: check token, size limit, collection name
    A->>Q: submit job
    A-->>U: 202 {job_id}
    Q->>D: parse, chunk, embed
    D->>P: save chunks
    loop every ~1 s
        U->>A: GET /ingest/{job_id}
        A-->>U: {stage, progress, status}
    end
    Q-->>A: status = done (chunks added)
    U->>A: GET /collections (refresh selector)
```

---

## 3. Query pipeline

```mermaid
flowchart TD
    Q["Question + chat history<br/>+ collection + skill"] --> SK{"skill = ?"}
    SK -- "none" --> C
    SK -- "a name" --> L["Load skill<br/>(top_k, filters,<br/>output format, instructions)"]
    SK -- "auto" --> M["Match question to skill<br/>descriptions by embedding<br/>similarity"]
    L --> C
    M --> C
    C{"semantic cache hit?<br/>(optional, first turn only)"}
    C -- "yes" --> OUT
    C -- "no" --> RW["Rewrite follow-up into a<br/>standalone query<br/>(app.rewrite)"]
    RW --> R["Retrieve<br/>dense + BM25 -> RRF -> rerank"] --> G{"best rerank score<br/>< REFUSAL_THRESHOLD ?"}
    G -- "yes" --> N["Answer:<br/>Not found in the documents."]
    G -- "no" --> X["Expand context with<br/>neighbouring chunks"]
    X --> GEN["Generate with the LLM<br/>grounded, cited,<br/>streamed token by token"]
    GEN --> V["Verify citations<br/>against the retrieved chunks"]
    V --> OUT["Answer + citations<br/>+ request_id + trace"]
    N --> OUT
```

Key behaviours:

- **Refusal is decided twice**: by a relevance gate *before* the LLM (cheap, deterministic) and by the grounded prompt, which instructs the model to reply with the exact refusal sentence when the sources do not contain the answer.
- **Citations are checked**: a citation in the answer that does not match a retrieved chunk is reported as `unverified_citations` instead of being trusted.
- **Multi-turn**: follow-ups like *"and the cost?"* are rewritten into standalone queries using the last `REWRITE_HISTORY_TURNS` turns, so retrieval does not depend on pronouns.

---

## 4. Retrieval in detail

```mermaid
flowchart LR
    Q["Query"] --> QE["Embed query<br/>bge-m3"]
    QE --> D["Dense search<br/>pgvector HNSW<br/>cosine"]
    Q --> S["Sparse search<br/>Postgres tsvector<br/>Okapi BM25 computed in SQL"]
    D --> RRF["Reciprocal Rank Fusion<br/>score = sum 1/(k + rank)"]
    S --> RRF
    RRF --> CAND["CANDIDATE_K<br/>candidates (10)"]
    CAND --> RR["Cross-encoder rerank<br/>bge-reranker-base"]
    RR --> TOP["TOP_K<br/>chunks (5)"]
    TOP --> EXP["Neighbour expansion<br/>budget 350 tokens,<br/>top 3 chunks"]
    EXP --> CTX["Context blocks<br/>labelled [file, p. N]"]
```

`RETRIEVAL_MODE` selects how far down this pipeline a query goes, which is also what the evaluation ablation compares:

| Mode | What runs |
|---|---|
| `dense` | vector search only |
| `sparse` | full-text search only |
| `hybrid` | dense + sparse fused with RRF |
| `rerank` | hybrid, then the cross-encoder re-orders the candidates (recommended) |

RRF is used because dense cosine scores and full-text ranks are on different scales; fusing **ranks** needs no score normalisation.

### Metadata filters

| Filter | How to set it |
|---|---|
| Collection | `collection` in the API and MCP tools, or the skill's own |
| Source file | `filters.source` in MCP `search_documents`, or a skill's `filters` |
| Ingest date | `ingested_after` (`YYYY-MM-DD`) in `POST /chat` and `/chat/stream`, or `filters.ingested_after` in MCP `search_documents` |

### Semantic answer cache (optional)

Off by default. With `SEMANTIC_CACHE=1`, a **first-turn** question that is almost identical to an earlier one (cosine similarity at least `SEMANTIC_CACHE_THRESHOLD`) returns the stored answer without retrieval or a model call. The response has `cached: true` and `cache_similarity`, and the chat UI shows a **Cached answer** badge.

- A match needs the same collection, filters, skill prompt, model and retrieval settings.
- Follow-ups are never cached, and neither are answers with unverified citations.
- Entries expire after `SEMANTIC_CACHE_TTL_HOURS`; adding, updating or deleting a document removes the affected entries.
- Clear it by hand: `docker compose exec db psql -U rag -d rag -c "DELETE FROM answer_cache;"`

---

## 5. Skills system

A skill is a folder:

```text
skills/
  executive-summary/
    SKILL.md            # frontmatter + instructions
    references/         # optional extra files the skill can point at
  precise-answer/
  technical-explainer/
```

```markdown
---
name: executive-summary
description: Short, decision-oriented summaries for non-technical readers.
top_k: 8                       # optional retrieval size
output_format: Five bullets at most, conclusion first.   # optional
---
Write for a busy executive. Lead with the conclusion, then the supporting points...
```

```mermaid
flowchart LR
    REQ["skill field in request"] --> Q{"value"}
    Q -- "omitted" --> NONE["No skill:<br/>default grounded prompt"]
    Q -- "explicit name" --> USE["Use that skill"]
    Q -- "auto" --> EMBQ["Embed question"]
    EMBQ --> COS["Cosine similarity vs.<br/>every skill description"]
    COS --> T{"best >= 0.35 and<br/>lead over 2nd >= 0.05 ?"}
    T -- "yes" --> USE
    T -- "no" --> NONE
    USE --> APPLY["Apply: add instructions to the prompt,<br/>override top_k / filters,<br/>set output format"]
```

- **Hot reload**: the skills folder is re-scanned whenever a file's modification time or size changes. Edit a `SKILL.md`, ask again, and the new behaviour is used with no restart.
- **Auto-selection** is conservative: both the similarity threshold (`SKILL_MATCH_THRESHOLD`) and the margin over the runner-up (`SKILL_MATCH_MARGIN`) must pass, otherwise no skill is applied.
- **Three shipped skills** that visibly change the answer for the same question: `technical-explainer` (step-by-step with the reasoning), `executive-summary` (short, bulleted), `precise-answer` (one exact fact, no padding).
- **Companion skill for external agents**: `companion-skill/rag-documents/SKILL.md` teaches an *outside* agent (Claude, Cursor, ...) how to use this server's MCP tools: pick a collection, choose `ask` vs `search_documents`, cite exactly, and what to do on `refused: true`.

---

## 6. MCP server

```mermaid
flowchart LR
    subgraph Clients
        A["Claude Desktop<br/>(stdio)"]
        B["Cursor / Inspector<br/>(stdio)"]
        C["Remote client<br/>(Streamable HTTP)"]
    end
    A -- "spawns process" --> STDIO["python -m app.mcp_server"]
    B -- "spawns process" --> STDIO
    C -- "POST /mcp<br/>Authorization: Bearer token" --> HTTP["python -m app.mcp_server<br/>--transport http"]
    STDIO --> CORE["app.mcp_tools<br/>(validation, error messages)"]
    HTTP --> AUTH{"token ok?"}
    AUTH -- "no" --> R401["401"]
    AUTH -- "yes" --> CORE
    CORE --> PIPE["Same retrieval / generation core as the API"]
```

**Tools**

| Tool | Purpose | Main arguments |
|---|---|---|
| `search_documents` | Return the ranked source chunks (for the client's own LLM to reason over) | `query`, `collection`, `top_k`, `filters` (`source`, `ingested_after`) |
| `ask` | Return a finished, cited answer (or `refused: true`) | `question`, `collection`, `skill`, `top_k` |
| `list_collections` | Collections and chunk counts | none |
| `list_skills` | Available skills with descriptions | none |

**Prompts**: every skill folder is also exposed as an MCP prompt (name = skill name, arguments `question`, optional `collection`). The list is rebuilt on every request, so a new or edited skill appears immediately.

**Transports**

- `stdio` (default): the client launches the process.
- Streamable HTTP: `python -m app.mcp_server --transport http` listens on `MCP_HOST:MCP_PORT` (default `127.0.0.1:8765`), path `/mcp`. `MCP_HTTP_TOKEN` is **required** for this transport: the server refuses to start without it. Requests must send `Authorization: Bearer <token>`; a missing or wrong token gets `401`.

**Filters** for `search_documents`: `{"source": "handbook.pdf"}` limits the search to one file, and `{"ingested_after": "2026-12-01"}` to documents added on or after that date. Any other key returns an error that names the supported filters.

Error messages say what to change (unknown collection, bad `top_k`, database unavailable) so an agent can fix its call and retry.

---

## 7. Chat UI, upload and feedback

Features (Next.js 16, React 19, App Router, plain CSS):

- Streaming answers over SSE.
- Clickable `[file, p. N]` citations linked to their sources.
- A **Cached answer** badge on replies served from the semantic cache.
- Collection selector and skill selector (`none`, `auto`, or a named skill).
- Document upload with a live stage and progress bar.
- **Manage documents**: pick a collection, see its files (chunk count, date) and delete one after a confirmation. Deleting the last file removes the collection.
- **Equations**: formulas are written by the model as LaTeX and rendered with KaTeX (including chemical equations), so `2H₂ + O₂ → 2H₂O` shows as a proper equation instead of raw backslashes. Invalid LaTeX falls back to plain text.
- Optional sidebar switches to start and stop the MCP server and the MCP Inspector from the UI. They appear only when `PROCESS_CONTROL=1` (see [Configuration](#10-configuration-reference)) and are meant for runs on the host; keep it `0` with Docker, whose image has no Node.js for the Inspector.
- Thumbs up / down on every answer; thumbs-down opens an optional comment box; a "Comment sent" toast confirms.

### Feedback flow

```mermaid
sequenceDiagram
    participant U as Browser
    participant A as FastAPI
    participant P as PostgreSQL

    U->>A: POST /chat/stream
    A-->>U: tokens ... final event with request_id
    U->>A: POST /feedback {request_id, rating, comment?, question, answer, collection, skill}
    A->>P: INSERT ... ON CONFLICT (request_id) DO UPDATE
    A-->>U: 200
    Note over U,P: One row per answer. Changing your mind updates the row.
```

Read the stored feedback:

```bash
curl "http://localhost:8000/feedback?limit=20&rating=down"   # rating: up|down. Add -H "Authorization: Bearer $API_TOKEN" if API_TOKEN is set
```

or in SQL: `SELECT created_at, rating, comment, question FROM feedback ORDER BY created_at DESC;`

---

## 8. Quick start (Docker)

Requirements: Docker Desktop (Compose v2), about 10 GB free disk, a Gemini API key (free tier works) or a local Ollama.

```bash
git clone https://github.com/ROAHN-B/Configurable-RAG-Assistant-with-Skills-and-MCP.git
cd Configurable-RAG-Assistant-with-Skills-and-MCP

cp .env.example .env          # Windows PowerShell: Copy-Item .env.example .env
# edit .env and set GEMINI_API_KEY=...

docker compose --profile mcp up --build
```

That one command starts everything: `db`, `api`, `seed`, `ui` and `mcp`. Add `-d` to run in the background. (`mcp` sits behind a compose profile so that a plain `docker compose up` does not need `MCP_HTTP_TOKEN`; if you want it always on, delete the `profiles: ["mcp"]` line of the `mcp` service.)

What happens:

```mermaid
flowchart LR
    DB["db<br/>pgvector/pg16"] -->|healthy| API["api :8000<br/>models are baked into the image"]
    API -->|healthy| SEED["seed (runs once, exits 0)<br/>ingests corpus/tutorials<br/>into demo-semantic"]
    API --> UI["ui :3000 (UI_PORT)"]
    API -.->|"--profile mcp"| MCP["mcp :8765"]
```

- The first build downloads CPU PyTorch and the models (a few GB) and bakes them into the image. A clean build took about 12 minutes (742 s) on the development machine; later builds reuse the cached layers, so code edits are much faster and do not download the models again.
- Open **http://localhost:3000** (or the port set in `UI_PORT`). When `seed` has finished, the collection `demo-semantic` appears in the selector. `docker compose ps` should show `db`, `api` and `ui` healthy, `mcp` running, and `seed` exited with code 0.
- API docs: http://localhost:8000/docs
- MCP over HTTP: `http://127.0.0.1:8765/mcp`. It needs `MCP_HTTP_TOKEN` in `.env`; without it the `mcp` container exits at start-up. A request without the token gets `401`.
- Stop: `docker compose --profile mcp down` (keep data) or `docker compose --profile mcp down -v` (delete database and caches).

Useful options (put them in `.env`):

| Setting | Effect |
|---|---|
| `PREFETCH_MODELS=0` | Skip baking models into the image (faster build; models download on first use, or mount your own cache) |
| `DB_PORT=5433` | Change the published Postgres port if 5432 is taken |
| `UI_PORT=4000` | Change the published UI port if 3000 is taken (add the new origin to `CORS_ORIGINS`) |
| `LLM_PROVIDER=ollama` | Use a local Ollama instead of Gemini |

> The `.env` file holds secrets and is git-ignored. Never commit it.

---

## 9. Local development

```bash
python -m venv .venv
.venv\Scripts\activate                  # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

docker compose up -d db                 # just the database
cp .env.example .env                    # set DATABASE_URL host to localhost, set GEMINI_API_KEY

python -m app.ingest corpus/tutorials --collection demo-semantic
uvicorn app.api:app --reload --port 8000

cd ui
npm install
npm run dev                             # http://localhost:3000
```

Command-line tools:

```bash
python -m app.generate "What is X?" --collection demo-semantic --trace --show-context
python -m app.generate "Summarise chapter 2" --skill executive-summary
python -m app.skills                    # list skills found
python -m app.retrieval "query" --mode hybrid
python -m app.ingest --delete FILE.pdf --collection demo-semantic
```

Run the API either with Docker or with `uvicorn`, not both: both publish port 8000, and the older one can answer requests.

---

## 10. Configuration reference

All configuration is environment variables (or a `.env` file). Values below are the ones in `.env.example`, which is the recommended setup.

| Variable | Default in `.env.example` | Meaning |
|---|---|---|
| `DATABASE_URL` | local Postgres | Connection string |
| `POSTGRES_PASSWORD` | `rag` | Used by the `db` container |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | Embedding model |
| `EMBEDDING_DIM` | `1024` | Must match `vector(1024)` in `db/schema.sql` |
| `LLM_PROVIDER` | `gemini` | `gemini` or `ollama` (swappable) |
| `GEMINI_API_KEY` | *(empty)* | **Secret.** Set in `.env` only |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | |
| `OLLAMA_BASE_URL` / `OLLAMA_MODEL` | local Ollama | Used when `LLM_PROVIDER=ollama` |
| `RETRIEVAL_MODE` | `rerank` | `dense`, `sparse`, `hybrid`, `rerank` |
| `CANDIDATE_K` | `10` | Candidates passed to the reranker |
| `TOP_K` | `5` | Chunks given to the LLM |
| `RERANKER_MODEL` | `BAAI/bge-reranker-base` | Cross-encoder |
| `REFUSAL_THRESHOLD` | `0.2` | Below this best rerank score, answer "Not found" without calling the LLM |
| `REWRITE_QUERIES` | `true` | Rewrite follow-ups into standalone queries |
| `REWRITE_HISTORY_TURNS` | `3` | Turns of history used for rewriting |
| `CHUNK_MIN_TOKENS` / `CHUNK_MAX_TOKENS` | `300` / `600` | Chunk size bounds |
| `BREAKPOINT_PERCENTILE` | `90` | Semantic chunking: split where similarity drop is in this percentile |
| `PRICE_INPUT_PER_M` / `PRICE_OUTPUT_PER_M` | `0.3` / `2.5` | USD per million tokens, for cost-per-query reporting |
| `DEFAULT_COLLECTION` | `demo-semantic` | Used when a request names none |
| `SKILLS_DIR` | `skills` | Where skill folders live |
| `SKILL_MATCH_THRESHOLD` / `SKILL_MATCH_MARGIN` | `0.35` / `0.05` | Auto-select skill rules |
| `MAX_UPLOAD_MB` | `50` | Upload size limit |
| `API_TOKEN` | *(empty)* | If set, `/ingest*`, `/documents`, `/services*` and `GET /feedback` need `Authorization: Bearer <token>`. Empty = open (local use) |
| `MCP_HTTP_TOKEN` | *(empty)* | Bearer token for the MCP HTTP transport (required to start it; not needed for stdio) |
| `MCP_HOST` / `MCP_PORT` | `127.0.0.1` / `8765` | MCP HTTP bind address |
| `CORS_ORIGINS` | `http://localhost:3000` | Allowed browser origins |
| `PROCESS_CONTROL` | `0` | Set to `1` (host runs only, never Docker) to let the UI start and stop the MCP server and the Inspector. Needs `API_TOKEN` if the API is reachable by others |
| `NEXT_PUBLIC_API_TOKEN` | *(empty)* | UI build setting: the token the browser sends to the guarded endpoints (see Known limits) |
| `TRACE_FILE` | *(empty)* | Also append JSON traces to this file |
| `TRACE_CONTENT` | `true` | `false` records only text lengths in traces |
| `SEMANTIC_CACHE` | `0` | `1` reuses answers to near-identical first-turn questions |
| `SEMANTIC_CACHE_THRESHOLD` | `0.95` | Similarity needed to reuse an answer |
| `SEMANTIC_CACHE_TTL_HOURS` | `24` | Older answers are ignored |
| `SEMANTIC_CACHE_MAX_ENTRIES` | `500` | Oldest rows are deleted beyond this |
| `PUBLIC_API_URL` | `http://localhost:8000` | API URL used by the UI |

Switching LLM provider needs no code change: set `LLM_PROVIDER=ollama` and restart.

---

## 11. HTTP API reference

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness and database check |
| POST | `/chat` | Full answer as JSON |
| POST | `/chat/stream` | Answer as Server-Sent Events (tokens, then citations and `request_id`) |
| GET | `/collections` | Collections with chunk counts |
| GET | `/skills` | Skills with descriptions |
| POST | `/feedback` | Save a thumbs up/down (+ comment) for a `request_id` |
| GET | `/feedback` | List stored feedback (token-guarded) |
| POST | `/ingest` | Upload a file; returns `202` and a job (token-guarded) |
| GET | `/ingest/{job_id}` | Job stage, progress, result (token-guarded) |
| GET | `/ingest` | Recent jobs (token-guarded) |
| GET | `/documents?collection=` | Documents stored in a collection with chunk counts (token-guarded) |
| DELETE | `/documents?collection=&source=` | Remove one document and its chunks; `404` if it does not exist (token-guarded) |
| GET | `/services`, POST `/services/{name}/{start\|stop}` | Start or stop the MCP server and Inspector. Only when `PROCESS_CONTROL=1` (token-guarded) |

Chat request:

```json
{
  "question": "How is gradient descent used here?",
  "collection": "demo-semantic",
  "skill": "auto",
  "top_k": 5,
  "ingested_after": "2026-12-01",
  "history": [{ "role": "user", "content": "..." }, { "role": "assistant", "content": "..." }]
}
```

`ingested_after` is optional. When the cache is on, responses also carry `cached` and `cache_similarity`.

`skill`: omit for none, `"auto"` to let the server choose, or a skill name. `collection: "*"` searches all collections. When no collection is given (in `/chat` and `/chat/stream`), the skill's collection or `DEFAULT_COLLECTION` is used.

---

## 12. MCP client configuration

Replace the paths with your own. The server reads its settings from `.env` in the project folder.

### Claude Desktop (stdio)

`claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "rag-documents": {
      "command": "C:\\path\\to\\project\\.venv\\Scripts\\python.exe",
      "args": ["-m", "app.mcp_server"],
      "cwd": "C:\\path\\to\\project"
    }
  }
}
```

On Linux/macOS use `/path/to/project/.venv/bin/python`. The database must be running (`docker compose up -d db`).

### Streamable HTTP (any client that supports it)

```bash
# server
$env:MCP_HTTP_TOKEN="choose-a-long-random-token"      # PowerShell; bash: export MCP_HTTP_TOKEN=...
python -m app.mcp_server --transport http --port 8765
```

```json
{
  "mcpServers": {
    "rag-documents": {
      "url": "http://127.0.0.1:8765/mcp",
      "headers": { "Authorization": "Bearer choose-a-long-random-token" }
    }
  }
}
```

With Docker: `docker compose --profile mcp up` exposes the same endpoint on port 8765.

### MCP Inspector (quick check)

```bash
npx @modelcontextprotocol/inspector python -m app.mcp_server
```

Open the printed URL, then try **Tools → list_collections**, **ask**, and **Prompts → executive-summary**.

> **Inspector and HTTP:** for the Streamable HTTP transport, the client must send `Authorization: Bearer <token>`. In the classic Inspector (`npx @modelcontextprotocol/inspector@0.16`) add it under *Custom Headers*.
>
> Verification: unit tests cover the tools and the server. The server was also checked in two real clients, MCP Inspector and Claude Desktop; screenshots are in [docs/mcp-verification](docs/mcp-verification).

### Using the companion skill

Copy `companion-skill/rag-documents/` into the external agent's skills folder so it knows when and how to call these tools.

---

## 13. Testing and evaluation

### Unit and API tests

```bash
pytest -q                      # backend (DB-dependent tests skip when no database is reachable)
                               # tests run with the semantic cache off, whatever .env says
cd ui && npm test              # vitest
cd ui && npm run lint && npx tsc --noEmit
```

### Evaluation harness (`eval/`)

```mermaid
flowchart LR
    QS["eval/questions.jsonl<br/>answerable + unanswerable<br/>with expected source and page"] --> RUN["python -m eval.run<br/>retrieval metrics"]
    QS --> ANS["python -m eval.answers<br/>answer metrics"]
    FU["eval/followups.jsonl"] --> FUR["python -m eval.followups<br/>follow-up rewriting"]
    RUN --> RES[("eval/results/*.json")]
    ANS --> RES
    FUR --> RES
```

```bash
# Retrieval: recall@k, MRR, refusal-threshold analysis (no LLM calls)
python -m eval.run --collection demo-semantic --mode dense   --out eval/results/dense.json
python -m eval.run --collection demo-semantic --mode hybrid  --out eval/results/hybrid.json
python -m eval.run --collection demo-semantic --mode rerank  --out eval/results/rerank.json --failures

# Answers: correctness, faithfulness, citation precision/recall, refusals, latency, cost
python -m eval.answers --collection demo-semantic --out eval/results/answers.json
python -m eval.answers --resume eval/results/answers.json --out eval/results/answers.json   # re-run only failures

# Follow-up question rewriting
python -m eval.followups --collection demo-semantic

# Everything in one command (ablation + answers), written to eval/results/combined-result/
python -m eval.all --collection demo-semantic
```

Keep `SEMANTIC_CACHE=0` while evaluating, so that answers and latency are measured, not replayed.

### Results

Collection `demo-semantic` (4 tutorial PDFs), 26 answerable and 5 unanswerable questions, `gemini-3.5-flash-lite`, final pipeline. Full detail in [the Testing and Evaluation Report](<docs/Documents(version-3)/Testing and Evaluation Report(version-3).pdf>).

Retrieval ablation (same semantic chunks, `--top-k 10`):

| Setup | recall@1 | recall@3 | recall@5 | recall@10 | MRR | Retrieval p50 |
|---|---|---|---|---|---|---|
| Dense only | 0.46 | 0.77 | 0.77 | 0.92 | 0.667 | 120 ms |
| Sparse only | 0.42 | 0.69 | 0.88 | 1.00 | 0.678 | 81 ms |
| Hybrid (RRF) | 0.50 | 0.81 | 0.81 | 1.00 | 0.730 | 127 ms |
| **Hybrid + rerank** | 0.46 | 0.85 | **0.96** | 1.00 | 0.731 | 1230 ms |

Answers: refusal of unanswerable 100%, false refusals 0%, correctness 100%, faithfulness 100%, citation precision 97% and recall 98%. Full-answer latency p50 3.2 s, p95 5.8 s. First token about 2.3 s warm (target 2 s, not reliably met). Cost about $0.0006 per query.

> The corpus is small (31 questions, one question is 3 points) and answers are judged by an LLM, so treat the numbers as indicative.

### Scale test (1,332 pages)

The PostgreSQL 8.0 manual (1,332 pages) was ingested on CPU with the same pipeline, giving 3,324 chunks.

| Measure | Result |
|---|---|
| Ingest speed | about 13 pages per minute (measured on a 100-page slice; full run estimated at 85 to 100 minutes) |
| Retrieval done (`sources` event) | median 2.1 s (9.3 s for the first request after start-up) |
| First token (warm) | median 3.8 s, above the 2 s target |
| Total time | p50 4.2 s; warm range 3.4 to 8.1 s; p95 12.4 s including the cold request |
| Out-of-scope questions refused | 2 of 2 |

Retrieval scales well: a corpus about 30 times larger adds roughly 0.5 to 1 s. Table extraction drops cells in some complex tables, so facts that appear only there can be missed. Reproduce with `python scripts/scale_check.py <collection>`.

---

## 14. Observability

- Every request gets a `request_id` (header `X-Request-ID`, also returned to the UI and stored with feedback).
- Each request produces one JSON **trace** line (stdout, optionally `TRACE_FILE`) made of nested, timed spans for the pipeline stages (retrieval, rerank, generation, ...).
- `python -m app.generate "..." --trace` prints the same breakdown for one question.

When an answer is wrong, the trace plus `--show-context` (the exact sources given to the model) tell you whether retrieval, the refusal gate or generation is at fault.

- Traces record each retrieved chunk with its scores, the prompt sent to the model and token counts. The prompt contains document text; set `TRACE_CONTENT=false` to record only lengths.

---

## 15. Known limits

- **First token is above the 2 s target** on the large corpus (median 3.8 s warm); on the small corpus the warm median is about 2.3 s.
- **Docling parsing is slow on CPU** (about 1.5 minutes for a short tutorial PDF). Large documents take correspondingly long; a GPU or a lighter parser would help.
- **Ingest jobs are in memory and handled by one worker**: they are lost if the API restarts, and uploads are processed one at a time. For the same reason the API runs a single worker process.
- **Filters** are collection, source file and ingest date. The `ask` MCP tool, skills and the chat UI have no date filter.
- **The semantic cache** can treat two questions that differ only in a number or name as the same. It is off by default.
- **Deleting a document is permanent.** The UI asks for confirmation; the file can be uploaded again.
- **`API_TOKEN` is open when empty.** Do not expose the API publicly without setting it. `NEXT_PUBLIC_API_TOKEN` is compiled into the browser bundle, so anyone who can open the UI can read it: this is acceptable for a local demo only. A server-side proxy would be needed for a public deployment.
- **Refusal threshold is tuned on a small question set** and may need re-tuning for other corpora (`python -m eval.run` prints the threshold analysis).
- **Formulas depend on the model.** The prompt asks for LaTeX between `$...$`, but an occasional equation may still come out as plain text.
- Answers from the free Gemini tier are subject to rate limits (the evaluation paces its calls).
- Retrieval is English-tuned (`english` full-text configuration); bge-m3 itself is multilingual.

---

## 16. Repository layout

```text
app/
  api.py              FastAPI app, endpoints, middleware, token guard
  mcp_server.py       MCP server (stdio + Streamable HTTP, skills as prompts)
  mcp_tools.py        MCP tool functions and input validation
  parsing.py          Docling parsing into blocks
  chunking.py         Semantic chunking
  embeddings.py       bge-m3 embedding wrapper
  ingest.py           Ingestion pipeline and CLI
  ingest_jobs.py      Background upload jobs with progress
  db.py               Connection pool, collection and document listing
  retrieval.py        dense, sparse, hybrid (RRF)
  rerank.py           Cross-encoder reranking
  context.py          Neighbour expansion and context blocks
  rewrite.py          Follow-up query rewriting
  skills.py           Skill loading and hot reload
  skill_select.py     Auto-selection of a skill
  llm.py              Gemini and Ollama providers
  generate.py         Grounded generation, refusal, citations
  feedback.py         Thumbs up/down storage
  semantic_cache.py   Optional cache of answers to near-identical questions
  services.py         Optional start/stop of the MCP server and Inspector (PROCESS_CONTROL)
  tracing.py          JSON traces
  config.py           Settings from environment
skills/               The three shipped skills
companion-skill/      SKILL.md package for external agents
db/schema.sql         Tables and indexes
eval/                 Evaluation harness, question sets, results
scripts/              prefetch_models.py (Docker build), show_parsed.py, first_token.py, scale_check.py
corpus/tutorials/     Sample documents used by the seed job
tests/                Backend unit and API tests
ui/                   Next.js chat UI (Chat, Upload, Documents, Message with KaTeX)
Dockerfile, docker-compose.yml
```

---

## 17. Design decisions

| Decision | Why |
|---|---|
| PostgreSQL + pgvector (not a separate vector DB) | One database for vectors, full-text search, metadata and feedback; simple Docker setup |
| Hybrid search with RRF | Dense retrieval finds paraphrases, full-text finds exact terms and symbols; rank fusion needs no score calibration |
| Cross-encoder rerank on a small candidate set | Biggest single quality gain in the ablation (recall@5 0.81 → 0.96) at modest latency |
| Semantic chunking | Keeps an explanation or worked example together instead of cutting at a fixed size |
| Refusal gate before the LLM | Unanswerable questions are refused deterministically and cheaply; the prompt is a second line of defence |
| Verified citations | A citation that does not match a retrieved chunk is flagged, not trusted |
| Skills as folders with hot reload | Behaviour changes are plain-text edits with no redeploy; the same files are exposed to MCP clients as prompts |
| One core, two front doors (API and MCP) | The same answer and the same rules regardless of how the question arrives |
| Models baked into the Docker image | One-command start without waiting for model downloads at runtime |
| Local embedding and rerank models, swappable LLM | No document text leaves the machine except the retrieved chunks sent to the chosen LLM; Ollama keeps even that local |

---

## Required documents

The project documents are in `docs/Documents(version-3)/` (the final versions; earlier drafts are in the version-1 and version-2 folders):

- `Design Document Configurable RAG Assistant with Skills and MCP(version-3).pdf`: Solution Architecture and Technical Design
- `AI Tools Utilization and Justification Report(version-3).pdf`: where AI tools were used and why
- `Testing and Evaluation Report(version-3).pdf`: test strategy, evaluation method and results
- `API and MCP Documentation(version-3).pdf`: every endpoint and MCP tool, with examples and error responses
- `mcp-verification/`: screenshots of the MCP server working in two clients