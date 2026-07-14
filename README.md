# AI-Job-Finder-Multi-Agent-System — Architecture

TypeScript-native learning project. Builds a small job-matching assistant that
searches the web for postings, stores them with embeddings, retrieves the most
relevant ones via hybrid search, and uses a local LLM to rank and explain matches —
orchestrated by a multi-agent LangGraph.js graph with human-in-the-loop approval and
multi-turn conversation memory. CLI-first, no frontend.

The point of this project is the concepts, not the product: chunking, embeddings,
pgvector, hybrid search RAG, multi-agent orchestration with conditional routing, MCP,
human-in-the-loop, and context management, all in a small, inspectable codebase.

## Stack

| Layer              | Choice                                                          |
|--------------------|------------------------------------------------------------------|
| Runtime            | Node.js 24 (tested on Node 22, fully compatible)                |
| Language           | TypeScript, run directly via `tsx` (no build step)              |
| Orchestration      | `@langchain/langgraph` (LangGraph.js)                           |
| LLM framework      | `langchain` + `@langchain/core`, `@langchain/ollama`            |
| Local LLM          | Ollama, `llama3:8b-instruct-q4_0` — CPU-only inference          |
| Embeddings         | Ollama, `nomic-embed-text` (768-dim)                            |
| Vector store       | PostgreSQL 16 + `pgvector`, accessed via raw `pg` (no ORM)      |
| Web search         | Tavily (`@langchain/community`'s `TavilySearchResults`)         |
| Schema/validation  | `zod` (env validation; LangGraph state uses `Annotation.Root` instead — see below) |
| Config             | `dotenv`                                                        |
| Protocol demo      | `@modelcontextprotocol/sdk` (v1, stable line — not the v2 beta) |

Hardware target: CPU-only laptop (Dell Inspiron 13 5310, i5-11320H, no discrete GPU).
Every LLM call in this project is designed around that constraint — no `llama3-70b`,
generous MCP timeouts, etc.

## Two deliberate deviations from the original plan

**1. Tavily.**
Tavily
(`TAVILY_API_KEY`, free tier 1,000 searches/month).

**2. Zod → `Annotation.Root` for LangGraph state.**
Zod validates *shape*; LangGraph.js state needs explicit **reducers** describing how
a node's returned partial state *merges* with what's already there between graph
steps. Zod still validates `env.ts`; `Annotation.Root` owns graph state.

## Project structure

```
job-finder/
├── package.json
├── tsconfig.json
├── .env.example
├── .gitignore
├── architecture.md
└── src/
    ├── index.ts                  # Day 0 scaffold sanity check only — not part of
    │                             # the app's execution path. Prints resolved env
    │                             # config to confirm tsx/env loading work. No
    │                             # other file imports this.
    ├── config/
    │   └── env.ts                # zod-validated env loader, resolveDatabaseUrl(),
    │                             # hard guardrail refusing to start on a 70B model
    ├── db/
    │   ├── pool.ts                # shared pg.Pool, checkDbConnection(), closePool()
    │   ├── schema.sql             # job_chunks table, vector(768) column
    │   └── migrations/
    │       └── 002_add_tsvector.sql   # generated tsvector column + GIN index
    ├── rag/
    │   ├── chunk.ts               # RecursiveCharacterTextSplitter, 1600/150 chunking
    │   ├── embed.ts               # embedText/embedTexts via OllamaEmbeddings
    │   ├── ingest.ts              # chunk → embed → insert pipeline (core; used by
    │   │                          # both searchAgent.ts and the MCP server)
    │   ├── search.ts              # hybridSearch — vector + keyword via RRF
    │   ├── rag.ts                 # answerQuery() — retrieval + generation
    │   ├── extractInfo.ts         # LLM classifier: real posting vs. aggregator page
    │   └── contextManager.ts      # trimAndSummarize, formatHistoryForPrompt
    ├── tools/
    │   ├── tavilySearch.ts        # Tavily search wrapper
    │   └── mcpSearchClient.ts     # spawns searchIngestServer.ts, calls it over MCP
    ├── mcp/
    │   └── searchIngestServer.ts  # standalone MCP server exposing search_and_ingest
    ├── agents/
    │   ├── searchAgent.ts         # direct-import search+filter+ingest node
    │   ├── searchAgentMcp.ts      # MCP-mediated equivalent — wired into graph.ts;
    │   │                          # searchAgent.ts kept for side-by-side comparison
    │   ├── matcherAgent.ts        # RAG-based ranking + rationale, conversation-aware
    │   ├── supervisor.ts          # retry/routing logic based on ingestedCount
    │   └── humanApproval.ts       # interrupt()-based HITL pause node
    └── graph/
        ├── state.ts               # Annotation.Root — all shared graph state + reducers
        ├── graph.ts               # compiled StateGraph + MemorySaver checkpointer
        ├── runGraph.ts            # single-query CLI entry point, interactive HITL
        └── runConversation.ts     # 3-turn CLI test harness, auto-approves HITL
```

## How data flows end to end

1. **Search** (`searchAgentMcp` → `searchIngestServer.ts` over MCP) — Tavily search,
   fetch + `cheerio` extraction per result, LLM classification (`extractInfo.ts`)
   to reject aggregator/listing pages, dedupe by URL, ingest survivors
   (`ingest.ts`: chunk → embed → insert into `job_chunks`).
2. **Supervise** (`supervisor.ts`) — if too few chunks got ingested, rewrite the
   query and loop back to step 1 (capped retries); otherwise proceed.
3. **Match** (`matcherAgent.ts`) — `hybridSearch` (vector + keyword, merged via
   Reciprocal Rank Fusion) retrieves relevant chunks; the candidate profile, this
   turn's actual text, and trimmed conversation history are folded into a prompt;
   the local LLM returns ranked jobs with rationale.
4. **Pause** (`humanApproval.ts`) — `interrupt()` freezes graph execution via the
   `MemorySaver` checkpointer, surfacing the shortlist for human review.
5. **Resume** — a `Command({ resume: ... })` call continues the graph from exactly
   where it paused and records the human's feedback.

## Key design points worth understanding, not just using

- **Hybrid search, not just vector search.** Vector similarity alone misses exact
  terms (company names, specific tech); keyword search alone misses paraphrases.
  Reciprocal Rank Fusion rewards chunks that rank well in *both*.
- **Reducers are the crux of LangGraph.js state.** Every channel in `state.ts`
  needs an explicit merge rule. Most are replace-style (last write wins);
  getting this wrong caused two real bugs (see below).
- **One field, one owner.** `state.query` is mutated by `supervisor.ts` for retry
  broadening; it is *not* safe to read as "what the user said," which is why a
  separate `originalTurnQuery` field exists, set once per turn and never touched
  by anything else.
- **MCP is a real process boundary.** `searchAgentMcp` doesn't call a function —
  it spawns `searchIngestServer.ts` as a child process and talks to it over
  stdio/JSON-RPC. This is what surfaces real protocol-level constraints (request
  timeouts, process lifecycle) that a direct import never would.

## Known limitations (flagged, not silently fixed)

- **`ivfflat` index dropped, not recreated.** At low row counts it returned
  incomplete approximate results; sequential scan is currently exact and fine.
  Recreate `ivfflat` (or consider `hnsw`) once `job_chunks` has hundreds+ rows.
- **`searchAgentMcp`'s `state.searchResults` is always `[]`.** The MCP tool only
  returns summary counts, not raw Tavily hits. Nothing downstream currently reads
  this field, so it's harmless today — worth knowing if that changes.
- **`trimAndSummarize`'s summarization branch is unexercised.** Verified to
  compile and not break anything at the tested conversation length (3 turns);
  the actual collapse-older-turns logic has not been observed firing.
- **MCP + Windows: orphaned child processes on close.** Documented upstream SDK
  issues (`typescript-sdk#579`, `#2023`) — `StdioClientTransport` doesn't always
  kill the process tree cleanly when spawned via a wrapper like `npx` on Windows.
  Not fixable from this codebase; check Task Manager for stray `node`/`tsx`
  processes after heavy MCP testing.
- **Leftover junk rows in `job_chunks`** from before `extractInfo.ts` existed
  (`company = 'Unknown'`) may still be present locally — not tracked by git, but
  worth a `DELETE FROM job_chunks WHERE company = 'Unknown';` before any demo.

## Real bugs found and fixed along the way

Documenting these deliberately — they're a better demonstration of understanding
the system than a changelog of features would be.

1. **`ivfflat` silently returning incomplete vector search results** at small row
   counts — a pgvector/Postgres characteristic (approximate nearest-neighbor,
   too few rows per index "list"), not an application bug. Fixed by dropping the
   index; Postgres's own NOTICE during index creation had already warned about it.
2. **Embedding/text count mismatch risk in `ingest.ts`** — `noUncheckedIndexedAccess`
   caught that `vectors[i]` was never guaranteed to exist; added an explicit
   length check plus a per-iteration guard instead of asserting past the compiler.
3. **Infinite retry loop in the supervisor graph.** `routeAfterSupervisor` (the
   conditional edge function) independently re-derived the same retry condition
   `supervisor` (the node) had already decided, and the two could disagree once
   `retryCount` hit its cap — looping forever until `GraphRecursionError`. Fixed
   by having the node write an explicit `supervisorDecision` field and the edge
   function only read it. Lesson: don't let two places independently compute the
   same decision.
4. **`.invoke()` not surfacing `__interrupt__`** for human-in-the-loop — a known
   upstream LangGraph.js issue. Fixed by switching to `.stream()`.
5. **Default `.stream()` mode returning per-node partial chunks**, not full merged
   state — had to explicitly pass `streamMode: "values"`.
6. **Accumulate-style reducer silently discarding summarization.**
   `conversationHistory` originally used an accumulate (`concat`) reducer, which
   meant `trimAndSummarize`'s collapsed output never actually replaced what was
   stored — only affected what got sent to the current prompt. Fixed by moving to
   a replace-style reducer, with `matcherAgent.ts` (the only writer) computing the
   full next array itself.
7. **`retryCount` never resetting between conversation turns** — persisted via the
   checkpointer across the same `thread_id`, so turn 2+ silently skipped retrying
   even with a low `ingestedCount`. Fixed by explicitly passing `retryCount: 0` at
   the start of each top-level turn.
8. **`state.query` polluting conversational refinement text.** `supervisor.ts`
   legitimately rewrites `query` for retry broadening (appending "jobs hiring
   now"); `matcherAgent.ts` was reading that same field to fold "what the user
   said" into its prompt, so refinements arrived polluted with search-broadening
   suffixes. Fixed by adding `originalTurnQuery`, set once per turn, untouched by
   `supervisor.ts`.
9. **MCP's 60-second default request timeout** was too short for a tool doing up
   to 5 rounds of fetch + LLM extraction on CPU-only inference. Fixed by passing
   an explicit `{ timeout: 300_000 }` to `callTool`.
10. **`callTool`'s actual TypeScript overload didn't match the shape shown in the
    SDK's own docs example.** The installed version expects
    `callTool(params, resultSchema, options)`, not `callTool(params, options)`;
    resolved by passing `undefined` explicitly for the schema slot.

## Running it

```bash
# one-time setup
ollama pull llama3:8b-instruct-q4_0
ollama pull nomic-embed-text
npm install --legacy-peer-deps
cp .env.example .env   # fill in real DATABASE_URL / TAVILY_API_KEY

# single query, interactive HITL approval
npx tsx src/graph/runGraph.ts "backend engineer remote"

# 3-turn conversation test, auto-approves HITL each turn
npx tsx src/graph/runConversation.ts
```