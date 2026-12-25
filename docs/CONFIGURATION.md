# Configuration and operations

StudyLoop is configured through a repository-local `.env` copied from
`.env.example`. The file may contain credentials and is intentionally ignored by
Git.

## Minimum configuration

`.env.example` has well over a hundred settings, but only five need a value to
run the default Docker Compose setup. They sit together in a marked block at
the top of the file:

| Variable | What to put there |
| --- | --- |
| `LLM_API_KEY` | Your provider key |
| `LLM_BASE_URL` | The provider's OpenAI-compatible base URL |
| `LLM_MODEL` | A chat model that supports tool calling |
| `LLM_EMBEDDING_MODEL` | An embedding model on the same provider |
| `POSTGRES_PASSWORD` | Any non-empty password (Compose only) |

Structured output and embeddings reuse the chat key and base URL until you
override them, and every other setting has a working default.

You do not have to find a mistake by trial and error. While the document
library is empty, the Documents page asks `/health/providers` once and lists
every value that is still missing, a placeholder or malformed, naming the exact
`.env` variable to edit. The check only lists the provider's models, so it
spends no tokens. The same page can load the bundled sample material, so a new
setup can reach a first quiz without hunting for a file.

## Model providers

The complete product flow requires OpenAI-compatible Chat, Structured Output,
and Embeddings APIs.

| Capability | Environment variables |
| --- | --- |
| Chat and Tool Calling | `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` |
| Structured Output | `STRUCTURED_API_KEY`, `STRUCTURED_BASE_URL`, `STRUCTURED_MODEL` |
| Embeddings | `EMBEDDING_API_KEY`, `EMBEDDING_BASE_URL`, `LLM_EMBEDDING_MODEL` |

The Structured Output and Embeddings key/address pairs must be configured as a
complete group. Only when a complete group is left empty does it fall back to
the corresponding `LLM_*` provider.

When connecting a provider for the first time:

1. Copy `.env.example` to `.env`.
2. Replace the `LLM_*` values with the real Chat endpoint, key, and model.
3. Configure `STRUCTURED_*` separately if the Chat provider does not support the
   required structured-output behavior.
4. Set `LLM_EMBEDDING_MODEL` explicitly. It has no fallback, and leaving it
   empty fails document ingestion with `provider_not_configured`. Configure
   `EMBEDDING_*` separately only if embeddings are not available from the Chat
   provider.

Run the explicit capability probe after configuration:

```bash
python scripts/check_provider_capabilities.py
```

This command sends a small number of real requests and may incur a small cost.
It checks normal Chat, JSON mode, production tool choice, Structured Output, and
Embeddings. It never prints the API key, provider address, response body, or raw
exception. It is not a public HTTP endpoint or a default CI step.

## Optional integrations

- Local Cross-Encoder reranking requires `requirements-reranker.txt` and
  `RERANKER_ENABLED=true`.
- Query rewriting, HyDE, multi-query retrieval, and reranking are feature
  flagged and disabled in `.env.example` for a lightweight first run.
- `HYBRID_DENSE_WEIGHT` and `HYBRID_BM25_WEIGHT` weight the two rankings in the
  document retrieval's reciprocal-rank fusion. The default 1:1 is plain RRF and
  keeps the previous behaviour exactly; `0` turns a retriever off, and an invalid,
  negative or all-zero setting falls back to 1:1 with a warning. Weights are read
  on every query.
- The Agent has two read-only document tools next to `search_document`
  (`DOCUMENT_NAVIGATION_TOOLS_ENABLED`, on by default; `false` turns them off): `read_document_context` returns a chunk with up
  to two neighbours on each side, and `find_in_document` returns the chunks that
  contain every one of 1-3 literal keywords (NFKC, whitespace- and case-insensitive,
  at most five, in document order). Both return the same citable payload as
  `search_document`, so Autonomous citations and page numbers work unchanged. The
  flag is read at startup; toggling it, including upgrading to a version where it
  is on by default, changes the tool registry fingerprint, so paused Autonomous
  sessions from before the change cannot resume.

  Measured on private Chinese course slides (12 decks, three runs per question,
  `deepseek-v4-flash`):
  - On 48 single-fact questions, end-to-end success went from 0.875 to 0.951
    (+7.6 points, 95% CI [0, +16.0]), concentrated on questions whose answer page
    lacks the topic words (0.667 to 1.000).
  - On 18 held-out harder questions (whole-section, cross-section and structure),
    point coverage went from 0.783 to 0.882 (+0.099, CI [+0.027, +0.183]).

  Each question costs more model calls and prompt tokens: about +0.4 calls and
  +4k tokens on the first set, and +0.7 calls and +11k tokens on the second.
  Set the flag to `false` where that cost matters more than answer coverage.
- `DOCUMENT_OUTLINE_TOOL_ENABLED=true` adds `get_document_outline` to the
  navigation tools (off by default; it has no effect when the navigation tools are
  off). The outline is derived on demand from the indexed chunks, with no model
  call and no re-upload: for PDFs, the first line of each page is its title
  candidate and consecutive pages with the same title form a section; documents
  without pages contribute Markdown `#` headings and `第N章` lines. Each entry is
  `title｜pages｜chunk_index`, and `read_document_context` then also accepts a
  `chunk_index`. Titles are heuristic and never citable: a grounded answer still
  has to cite chunks it read. On the 18 held-out harder questions above, point
  coverage went from 0.882 with the navigation tools to 0.937 with the outline
  added (+0.055, CI [-0.016, +0.120]). That misses the outline's pre-registered
  bar, so it stays off by default. The share of answers that covered every point
  rose by 0.20 (CI [+0.02, +0.39]), and the original 48 questions did not regress.
  The outline heuristic was developed on these decks; other slide layouts are
  unmeasured.
- `AGENT_WEB_SEARCH_ENABLED=true` lets the Autonomous agent add web search as a
  third retrieval route of `search_document` (off by default; it also needs
  `MCP_LIVE_ENABLED=true`, otherwise it logs a warning and stays off). The tool
  then declares an optional `include_web` boolean, and the model decides per call
  whether to set it: the prompt asks for it only when the documents look
  insufficient, the question is about recent events, or the user asks to search
  the web.
  - When it is offered: only to the Autonomous agent, only in rounds where the
    DuckDuckGo MCP search actually registered at startup, never when the request
    sets `grounding_required`, and at most once per run. Any `include_web` attempt
    uses up the run's chance, whatever it returned (results, nothing, a timeout
    or an error); the marker survives a pause and resume. Chat, the assistant
    graph and the legacy `TOOL_DEFINITIONS` snapshot never see the option, and
    the registry refuses `include_web=true` from any caller that did not offer it
    that round, without a run, in a tainted run, or a second time in a run.
  - With `include_web=true`, document retrieval and one web search run in
    parallel. The search goes through `services.knowledge_web.search_web`, which
    returns result rows only (URL validated, title and snippet length-capped,
    response at most 256 KB); no page is fetched, and the raw MCP tools stay out
    of the main registry. The web route waits at most
    `AGENT_WEB_SEARCH_TIMEOUT_SECONDS` (default 8, capped at 15, below the tool's
    20 s timeout); on a timeout or any search error the call answers from the
    documents alone and reports `web_search` as `timeout`, `unavailable` or
    `failed`. Such a call is not retried as a whole (that would repeat the web
    search); only the document retrieval retries.
  - Results are fused with the document ranking by weighted reciprocal rank
    (k=60; `AGENT_WEB_SEARCH_WEIGHT`, default 1, is the web route's weight) into
    at most five chunks, of which at least two stay documents when the document
    retrieval found any. Web chunks have ids `web:<16 hex>` and their first line
    is `来源：<URL>`, with the host in IDNA (punycode) form and the path and query
    percent-encoded, truncated to 150 characters. They enter the run's evidence
    registry and can be cited, and the Web page labels them 网页证据. With
    `grounding_required`, an answer whose only citations are web chunks
    abstains.
  - Web text is untrusted. Results whose title, snippet or decoded URL match the
    injection patterns are dropped and flag the run; any web result that reaches
    the model taints the run, so later non-idempotent writes (profile updates)
    are refused, exactly as for a flagged document chunk. Results that fusion
    leaves out never reach the model and do not taint.
  - Privacy: the query is written by the model and may contain text from the
    selected document; it is sent to DuckDuckGo through the MCP server.
  - The flag is read at startup. Off, `search_document`'s schema, its security
    contract, the registry fingerprint, every tool schema list and the prompts
    are byte-identical to before, and pause snapshots keep their format. One
    observable difference: a model that passes `include_web` anyway used to get
    an invalid-arguments error and now gets the document results with
    `web_search: "disabled"`. On, the fingerprint changes, so paused Autonomous
    sessions from before the change cannot resume (the same rule as the
    navigation tools).
  - Not evaluated: there is no measurement of answer quality, latency or cost
    with the web route.
- LangSmith, Langfuse, tracing, and live MCP integrations are opt-in and disabled
  by default.

## Durable Web workflows

The Web client attaches idempotency keys to Autonomous starts/resumes, Learning
Path creation, Quiz starts/answers, and Adaptive starts/submissions. While an
operation is uncertain, the browser keeps the exact request and key read-only so
that a refresh or response loss replays the same intent instead of creating a
second mutation.

Server-side state includes:

- immutable Learning Path resources and stage progress;
- complete private Quiz and Adaptive session aggregates;
- Autonomous HITL pause snapshots and canonical terminal outcomes;
- learner profiles, mastery, weak points, and learning events;
- persistent idempotency receipts.

With `DATABASE_URL`, these stores use PostgreSQL. Local development falls back
to the SQLite paths documented in `.env.example`; learner memory additionally
has a local JSON snapshot fallback. Default retention is one hour for
Autonomous and Adaptive sessions and 24 hours for Web Quiz sessions.

Quiz question indexes, Adaptive turn numbers, and stored revisions reject stale
updates. A clean abandoned lease may be taken over safely. Once execution has
crossed an unprovable side-effect boundary, StudyLoop fails closed instead of
blindly rerunning the operation. The exact failure and recovery boundaries are
documented in [`SECURITY.md`](../SECURITY.md).

### Tutor tasks and learning evidence

The tutor can open a graded quiz, adaptive session or read-only material search.
`TUTOR_ADAPTIVE_ENABLED` and `TUTOR_RESEARCH_ENABLED` default to `true`. Set
either to `false` to disable new starts of that kind through the tutor. Existing
receipts, task recovery and the original standalone routes remain available.
Restart the backend after changing these settings.

`TUTOR_LEARNING_TOOLS_ENABLED` defaults to `true`. Set it to `false` to hide
the three learning record shortcuts and disable the Web tutor's read-only
tool selection. This leaves ordinary tutor memory, chat history and formal
quiz grading in place. A lookup requires an accessible document and enabled
learning memory. Exam and interview modes skip these lookups. A shortcut
uses no planning model call. Other matching questions can add one planning
call before the normal streamed reply. No additional API key is required.

The task index keeps an executor reference and limited progress. The original
executor owns the answers, grading and expiry. `TUTOR_TASK_LEASE_SECONDS`
defaults to 30. `TUTOR_TASK_RECONCILE_SECONDS` defaults to 86400 and does not
extend an executor's lifetime. A task with an uncertain start must be checked
against the stored executor before opening another session.

With `DATABASE_URL`, the task and evidence stores create their tables on first
use. For SQLite, `TUTOR_TASK_DB_PATH` defaults to `IDEMPOTENCY_DB_PATH` or
`./.idempotency.sqlite3`. `LEARNING_EVIDENCE_DB_PATH` defaults to
`QUIZ_SESSION_DB_PATH` or `./.learning_evidence.sqlite3`. Back up these files
alongside the session and learner memory stores. They contain private learning
records. The task list can also contain search answers and source excerpts.

## Supported storage topology

The shipped Docker/Compose topology supports one backend worker and one backend
replica. It uses an embedded Chroma `PersistentClient`; multiple processes must
not write the same Chroma directory.

`DATABASE_URL` coordinates receipts, learning sessions, paths, and learner
memory across processes, but it does not make embedded Chroma multi-process
safe. A future multi-worker deployment must move Chroma behind a service using
`HttpClient`, retain PostgreSQL for application state, and replace the
in-process BM25 cache invalidation and ingest coordination with cross-process
protocols. See [`ARCHITECTURE.md`](ARCHITECTURE.md).

All Chroma calls in the supported process pass through one serialized daemon
channel. The relevant budgets are:

| Setting | Purpose |
| --- | --- |
| `CHROMA_IO_MAX_PENDING` | admission limit |
| `CHROMA_IO_QUEUE_WAIT_SECONDS` | queue wait budget |
| `CHROMA_IO_OPERATION_TIMEOUT_SECONDS` | public operation wait budget |
| `CHROMA_IO_CANCEL_DRAIN_SECONDS` | cancellation cleanup budget |
| `CHROMA_IO_SHUTDOWN_DRAIN_SECONDS` | graceful shutdown drain budget |

A request timeout or disconnect does not abandon an already-started staging or
tombstone transaction. The work continues toward a bounded cleanup. These
settings are not multi-worker support and do not turn non-idempotent writes into
automatic retries. Forced process termination can still interrupt an unfinished
local Chroma write.

PostgreSQL-backed state components expose additional bounded connection, lock,
statement, queue, and cancellation-cleanup settings in `.env.example`, including
`MEMORY_STORE_SETUP_LOCK_TIMEOUT_SECONDS` and
`QUIZ_SESSION_PG_LOCK_TIMEOUT_MS`. They protect individual components; they do
not change the supported application topology.

When `DATABASE_URL` is configured, application startup initializes the required
PostgreSQL business tables once during FastAPI lifespan — covering idempotency
receipts (`studyloop_idempotency_receipts`), learning paths and stage
completions (`studyloop_learning_paths`,
`studyloop_learning_paths_stage_completions`), quiz, adaptive, and autonomous
sessions (`studyloop_quiz_sessions`, `studyloop_adaptive_sessions`,
`studyloop_autonomous_sessions`), and durable plain-chat history
(`studyloop_chat_conversations`, `studyloop_chat_turns`,
`studyloop_chat_turn_anchors`, `studyloop_chat_turn_receipts`,
`studyloop_chat_summary_checkpoints`) — alongside the learner-memory
`PostgresStore` setup. The database role must have DDL permission to initialize
those tables at startup and runtime `USAGE` plus the required table privileges
(`SELECT`/`INSERT`, plus `UPDATE`/`DELETE` where the store mutates or locks
rows). If startup schema initialization fails (for example due to missing DDL
privileges), the backend refuses to start without logging connection strings or
raw database details.

For isolated PostgreSQL verification in tests, `tests/test_storage_readiness.py`
provides an opt-in check gated on `STUDYLOOP_TEMP_POSTGRES_URL` pointing to an
empty disposable temporary database. The test creates and drops tables and,
when permitted, a temporary role. Use a fresh database dedicated to this test.
The test refuses to run if it finds existing StudyLoop business tables.

## Health and capability endpoints

After starting the backend:

```bash
curl -i http://localhost:8001/health/live
curl -i http://localhost:8001/health/ready
curl -i http://localhost:8001/health/providers
```

- `/health/live` checks only that the process is alive.
- `/health/ready` checks the Chroma collection catalog and the state stores used
  by the current process. With PostgreSQL it stays strictly read-only (never
  runs DDL or writes), keeps bounded connect/statement/probe timeouts and
  single-flight concurrency caps, and verifies `SELECT 1`, the presence,
  required columns, and runtime privileges of all required business tables, and
  the application's live learner-memory Store. Missing tables, missing columns,
  or insufficient privileges return `503` (`postgres_unavailable`) without
  exposing connection strings or database internals. Without PostgreSQL it
  checks the selected SQLite files and local memory snapshot directory.
- `/health/providers` calls the provider's model-list endpoint and caches the
  result for 30 seconds. It does not run Chat, Structured Output, Tool Calling,
  or Embeddings requests. A misconfigured capability also carries `fix_env`,
  which pairs each issue with the variable to edit (names only, never values);
  a field inherited from the chat pair points at the `LLM_*` variable.

## Model usage

`GET /usage` (behind the access-token gate) reports the tokens providers
returned, grouped by the feature that triggered them — quiz practice, learning
paths, the Autonomous Agent, document ingestion and so on. The Dashboard shows
it in a collapsed card. Read it with these limits in mind:

- Counts are tokens only. Prices vary by provider and are not returned, so no
  currency amount is estimated.
- Chat and embedding tokens are reported separately, since their prices differ
  by orders of magnitude.
- A response without usage data (streaming, or a provider that omits it) is
  counted as a call with unknown tokens, not as zero.
- Counts cover the backend process since it started and reset on restart. The
  separate knowledge-base service makes its own model calls and is not
  included.

A readiness success proves that the required storage is currently accessible;
it is not a complete upload or generation test. Restart the backend after a
PostgreSQL restart so that long-running learner-memory connections are rebuilt.
From the Web container, use
`http://localhost:4001/api/health/ready`; `/health/ready` without `/api` is a
frontend route.

## Fragment practice

The Today page and the practice player (`/practice/*`) serve short sessions of
pre-generated question cards. See [`MOBILE.md`](MOBILE.md) for using them from a
phone.

- Cards are generated in the background, three chunks at a time in document
  order, when a document is uploaded from the Web UI, when "生成题卡" is pressed,
  and when a started deck is about to run out of unseen cards. A document whose
  deck was never started is not generated for on its own.
- Taking a session returns immediately and never waits for a model; it only
  remembers which document new cards came from and, for a started deck that is
  running low, starts the next background batch. Each answer is committed on
  its own, so an interrupted session loses nothing. A `503` from
  `POST /practice/reviews` means the answer was not fully stored; resending the
  same `review_id` completes it without counting twice.
- A chunk window the model cannot turn into cards (provider content filter,
  refusal, malformed output) is skipped. A window that fails because the
  provider is unavailable stops the batch and is retried; after three
  consecutive failures on the same window it is skipped too, so one passage
  cannot block the rest of a document.
- Deleting a document hides its cards at once and refuses answers for them.
  The schedule is kept for 30 days in case the document reappears unchanged,
  then removed. Re-uploading a document under the same name retires its old
  cards immediately.
- `PRACTICE_DAILY_GOAL` (default `10`, range 1–200) sets the daily target shown
  on the Today page.
- "Today" follows the learner's local date sent by the client when it is within
  one day of the server date; otherwise the server date is used. An answer that
  was given offline and delivered later is counted on the day it was given, up
  to 30 days back, and never rewinds a card that has been reviewed since.
- Generation runs in the backend process. A restart stops an in-flight batch;
  cards already written are kept and the next request resumes from the same
  position.

## Provider deadlines and public errors

The shared Chat, Structured Output, and Embeddings retry chains each have a
60-second end-to-end budget by default, including backoff. Configure it with
`PROVIDER_REQUEST_DEADLINE_SECONDS`.

The HTTP boundary returns stable provider errors:

| Condition | Code | HTTP status |
| --- | --- | ---: |
| Rate limited | `provider_rate_limited` | 429 |
| Deadline exceeded | `provider_timeout` | 504 |
| Other upstream failure | `provider_unavailable` | 503 |
| Provider not configured | `provider_not_configured` | 503 |
| Local context budget exceeded | `context_budget_exceeded` | 413 |
| Context policy unconfigured in `enforce` mode | `context_policy_unconfigured` | 503 |
| Provider context overflow after shrink retry | `provider_context_overflow` | 503 |
| Model output reached token limit | `model_output_truncated` | 503 |
| Plain-chat Idempotency-Key payload mismatch | `idempotency_conflict` | 409 |
| Plain-chat duplicate in-flight key | `request_in_progress` | 409 |
| Plain-chat concurrent request on same conversation | `conversation_busy` | 409 |

## Durable plain-chat history (`/chat/history`)

`/chat/history` stores committed raw turns, request receipts, and rebuildable rolling
summary checkpoints separately from learner profiles and agent pause snapshots:

- Local SQLite path: `CHAT_HISTORY_DB_PATH` (default `./.chat_history.sqlite3`); uses
  PostgreSQL automatically when `DATABASE_URL` is configured.
- Request validation limits: `ChatRequest.message` and `HistoryRequest.message` accept
  1–16000 characters; `HistoryRequest.conversation_id` accepts 1–128 characters without
  ASCII control characters. Character limits are input hygiene only, not token guarantees.
- Optional `Idempotency-Key` header follows the shared 8–128 character contract (invalid
  keys return `400/invalid_idempotency_key`). Completed replays return the exact stored
  string response.
- Rolling summaries use the `structured` route budget (capped at 1024 output tokens,
  summary ≤ 800 chars, ≤ 5 key points each ≤ 160 chars), are presented as labeled `user`
  background messages (never `system`), and are saved via independent CAS without ever
  rolling back committed raw turns.

## Web memory and quiz request compatibility

For `PUT /user/{user_id}/memory/controls`, a clear operation requires an
`Idempotency-Key`, `expected_revision` from the control state, and
`expected_preference_revision` from the preference view. Missing guards
return 400. Stale revisions return 409 on first execution. On network errors
and 5xx responses, retry the original body with the same key. An interrupted
clear retains its original revision boundary. Send only changed preferences
to preserve expiry times on untouched keys.

Weak-point rows include `point_id`, `document_id`, and `action_ref`. Use the
latter unchanged in the ignore or restore list, including an explicit null
document for global rules. Treat unavailable sources in the overview as
unknown until a successful reload. Their counts can be null.

For `POST /session/start`, set `difficulty_explicit` and `type_explicit` to
false when sending untouched UI defaults. True indicates a deliberate choice.
Clients omitting a flag get the legacy rule based on the presence of the
associated field. New receipts distinguish the two intents. Existing receipts
created without flags retain the earlier hash for replay. That hash cannot
distinguish omitted fields from explicit default values retrospectively.

## Learner memory recovery and chat ownership

Online local saves wait up to `MEMORY_SNAPSHOT_WAIT_TIMEOUT_SECONDS`
(default 5 seconds) for other commits to finish updating the Store. Zero
disables that wait. This setting does not limit the operating system's
file-write time.

The local learner store waits up to `MEMORY_COMMIT_SHUTDOWN_DRAIN_TIMEOUT_SECONDS`
(default 15 seconds) for active commits on shutdown. A timeout reports failure
and preserves the previous snapshot. Recoverable unfinished learning and grading
operations are recorded in `<MEMORY_SNAPSHOT_PATH>.pending.json`. Keep this
file private alongside the snapshot. Startup replays pending operations and
removes the recovery file after persistence succeeds. This mechanism covers
orderly shutdown. Abrupt process termination can still lose unsaved work.

For plain chat, `CHAT_HISTORY_LEASE_SECONDS` defaults to 120 seconds. The
request renews its lease during slow calls and before generation. Empty,
filtered and truncated model responses do not create successful chat turns.
Completion
checks ownership and the expiration time after taking the conversation lock.
An expired owner cannot commit, even if nobody has taken over. A completed
request remains replayable with its original idempotency key.

## Context budget control

Context budget control is opt-in and defaults to `CONTEXT_CONTROL_MODE=off` so
existing `.env` setups keep running without interruption. Supported modes:

- `off`: legacy pass-through (no local budget rejection).
- `shadow`: estimates request tokens, records shadow calibration metrics, and
  never rejects or modifies outgoing requests.
- `enforce`: enforces explicit context-window budgets before provider calls,
  projects a bounded model view without mutating canonical history, performs at
  most one stricter shrink retry on recognizable provider context-overflow
  errors, and classifies output truncation (`finish_reason="length"` /
  `LengthFinishReasonError`) as `model_output_truncated`.

When `CONTEXT_CONTROL_MODE=enforce`, StudyLoop never guesses context window
sizes from model names and refuses startup if active capabilities lack explicit
positive capacities:

- `LLM_CONTEXT_WINDOW_TOKENS` (and optional `LLM_MAX_OUTPUT_TOKENS`,
  `LLM_OUTPUT_PARAMETER=auto|max_tokens|max_completion_tokens`,
  `LLM_REASONING_POLICY=default|disabled|explicit`).
- `STRUCTURED_CONTEXT_WINDOW_TOKENS` (inherited from `LLM_CONTEXT_WINDOW_TOKENS`
  only when `STRUCTURED_*` shares the exact same `base_url` and `model` as
  `LLM_*`).
- `KNOWLEDGE_QA_CONTEXT_WINDOW_TOKENS` (required when `KNOWLEDGE_BASES_ENABLED=true`
  and `CONTEXT_CONTROL_MODE=enforce`).

Every response carries a generated or strictly validated `X-Request-ID` so the
Web UI can correlate a safe public message with protected server logs. Raw
provider responses, storage paths, and original exception messages are not
returned to the browser.

## Browser and network boundary

The default browser-origin allowlist covers the local Web, Vite development
server, and API documentation origins on ports 4001, 5173, and 8001. A custom
domain or HTTPS reverse proxy must declare its exact scheme, host, and port in
`STUDYLOOP_TRUSTED_ORIGINS` (comma-separated; no wildcards or paths) and restart
the backend. The value is normalised to the form browsers send (lower-case
host, default port omitted); a malformed entry stops the process at startup.
Declaring an origin that is not loopback also requires `STUDYLOOP_AUTH_TOKEN`:
without it the process refuses to start.

This origin check is not authentication. Any shared or remote deployment must
add authentication, TLS, and trusted-proxy/Host enforcement before exposing the
application. Full details are in [`SECURITY.md`](../SECURITY.md).



## Autonomous execution details

Set `STUDYLOOP_EXECUTION_TRACE_ENABLED=true` and configure
`STUDYLOOP_AUTH_TOKEN` before starting the API. This feature is off by default.
The Autonomous page loads request timing, model usage and tool status only
when the developer panel is expanded. The API returns an opaque
`X-StudyLoop-Trace-ID` on start and continuation requests. The matching
authenticated subject can fetch `GET /audit/execution/{trace_id}`.
Clients sharing one token share the same identity.

Each process keeps up to 128 records for ten minutes. Restarts, eviction
or switching workers can make a record unavailable. Tool and model lists
are each capped at 64 entries. Concurrent calls can overlap. Missing token
counts are unknown. The panel omits prompts, document text, answers,
tool arguments and raw exceptions.
