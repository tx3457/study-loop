# Architecture and execution boundaries

StudyLoop has several execution styles. They share services, but they are not
all Agents.

The simplified showcase diagram is maintained as
[`diagrams/architecture.mmd`](diagrams/architecture.mmd) and exported to
[`assets/architecture.svg`](assets/architecture.svg). The sections below are the
source of truth for the detailed execution and deployment boundaries.

## Main learning loop

```text
upload material
      |
      v
parse -> chunk -> Chroma vector index + BM25 corpus
      |
      v
retrieve -> generate exercise -> answer -> grade
                                      |
                                      v
                             update learner memory
                                      |
                                      v
                         choose the next learning action
```

The learner's grade and profile are observations for the next adaptive
decision. The action executor is still code-defined, so this is an agentic
workflow rather than an unconstrained tool Agent.

## Execution-style matrix

| Surface | Actual control flow | State and stop condition | Accurate label |
| --- | --- | --- | --- |
| `/agent/autonomous` | The model chooses a registered business tool, `ask_user`, or `finalize`; tool output returns as an observation before the next decision | PostgreSQL/SQLite pause snapshots with guarded resume; at most 8 rounds | Tool-using Agent |
| `/chat/tools` | The same tool loop without a session: the model chooses a registered business tool and answers from the observations | No server session; at most 3 rounds | Bounded tool-using endpoint |
| `/agent/tutor/assist` (Lab) | The embedded assistant uses the same tool loop; `ask_user` pauses through LangGraph `interrupt` | SQLite checkpointer + `thread_id`; at most 8 assistant rounds | Experimental tool-using Agent with HITL |
| `/agent/adaptive/*` | The model selects a structured teaching action; application code executes a known branch | Adaptive session state, mastery/round stop rules | Agentic workflow |
| `/agent/tutor/start` and `/agent/tutor/submit` | A supervisor node reasons over the full observation and dispatches the next worker with `Command(goto=...)`; workers flow back to it for the next decision | SQLite checkpointer + `thread_id`; `interrupt` per answer turn, at most 8 handoffs | Supervisor-based Multi-Agent with HITL |
| `/agent/run`, `/agent/stream` and quiz/critic/reviser graphs | Node order and retry routes are encoded by the developer | Graph state and bounded revision counts | Predefined LangGraph workflow |
| `/tutor/stream` | Read controlled learning signals and optional single-document excerpts, then stream one reply in the selected teaching mode | SQLite or PostgreSQL. Commit the transcript and a separate source snapshot together after a nonempty completed stream | Web personal tutor |
| `/chat/stream` | No decision loop: a single model call streamed back to the caller | No server session; ends when the stream closes | Streaming chat completion |
| `/chat/history` | No decision loop; earlier turns are persisted durably and paired with a rebuildable rolling summary checkpoint under structured budget | SQLite (`CHAT_HISTORY_DB_PATH`) or PostgreSQL (`DATABASE_URL`) with fenced turn leases, idempotency receipts, and CAS summary checkpoints | Durable multi-turn chat completion |
| `/generate/quiz/native` | No decision loop: one structured generation outside the learning path | No server session; ends with the returned quiz | Structured generation |
| `/practice/*` | No decision loop: cards are generated ahead of time from consecutive chunks; sessions are selected by a fixed rule (due reviews first, then unseen cards in document order) and answers are checked by index | Learner-memory Store: immutable card records plus one schedule/state record per user; SM-2 per card; no model call when taking or answering | Pre-generated cards with spaced repetition |
| document retrieval and learner memory | No autonomous decision loop | Chroma/BM25 and Store-compatible memory | RAG / application memory |

The optional supervisor graph is experimental: it has no Web surface and is not
registered in FastAPI unless `MAS_SUPERVISOR_ENABLED=true` at process startup.
The `/agent/tutor/*` routes are a Lab surface for architecture experiments, not
part of the product surface.

`/chat/*`, `/generate/quiz/native`, `/agent/run` and `/agent/stream` are
registered by default and sit behind the authentication gate, but none of them
has a Web surface; they are called directly. `/eval/ab` is the same kind of
operator entry point and spends real model credits on every call, so it is
documented separately in [Evaluation](EVALUATION.md).

## Web personal tutor

The Web tutor uses `/tutor/threads`, `/tutor/threads/{id}` and `/tutor/stream`. The experimental supervisor under `/agent/tutor/*` remains independent. A conversation is scoped by authenticated subject and an immutable optional document. New turns verify document access. The server reserves the `tutor:` prefix and binds the request key to the exact question, mode, document and memory flag. Only the terminal `done` event confirms a durable turn. Retries use the original key.

The Web client keeps the pending message, request key, teaching mode, document and memory flag in tab-scoped session storage when available. On reload it checks committed turns for the original key and message. It never automatically resends the request. A manual retry reuses the original settings. A separately edited draft is preserved.

The tutor requests `GET /tutor/threads?include_tasks=true` to find conversations
that have an exercise or search but no chat turns. Each page includes two
independently paginated lists, `items` and `task_threads`. The client coalesces
them by thread ID and keeps the chat title. The task index returns one summary
per visible thread without reading executor state or returning a query,
answer or transcript. Opening a thread loads its own tasks.

Adding `include_tools=true` to the thread list returns the enabled learning
shortcuts. These prefill a draft. When sent unchanged, they dispatch directly
to `get_learning_evidence`, `get_review_focus` or `compare_attempts`. Other
eligible history questions get at most one selection round and two distinct
read-only calls. The selector sees up to 1,600 characters of the current
question and eligible schemas. The server binds learner and document in a
request-local registry. A concept filter must occur in the question. The
lookup has a ten-second budget and no retries. Results share a 2,130-character,
4,600-byte budget. The tutor rechecks memory and knowledge revisions before
using the results. A `learning_tools` stream event exposes names and statuses
only. The answer remains part of the transcript. A failed lookup cannot
fall back to an unrestricted profile read.

These views use current-material, verified quiz observations. Errors are
joined by session, question index and concept. Disputed attributions,
missing evidence and ignored concepts do not supply a positive claim.
Comparison requires two different sessions on the same concept. The general
Agent and the tutor share the single-attempt decision rule. Only the tutor
can use verified scope history to establish eligibility for a transfer task.

`GET /tutor/next-step` requires a thread ID and document ID. The optional
`use_memory` flag defaults to false. The server checks material access,
thread binding and the latest visible task before resolving an action. A
completed tutor quiz must have an eligible observation for that task and
session. A current goal uses the evidence for its full scope version. The
rules favor explaining a mistake, checking an assisted answer with another
question, or asking the learner to recall a newly learned idea. Only a fully
verified scope can lead to an application exercise. A missing or disputed
observation cannot earn credit. No model runs to select an action.

Guide, diagnosis and teach-back prompts receive a bounded action, concept and
reason when eligible. The server recomputes them from current permissions and
evidence. The UI can append an editable question or open the single-question
quiz preview. A separate confirmation starts the quiz. Tutor quiz hints use
three deterministic levels. The session stores the last level and replays
the original receipt on a retry. Requesting help preserves the score and
excludes that attempt from independent verification.

A variant request binds the completed source task and question index. The
server resolves the target from verified evidence, rechecks it after generation
and rejects missing source support, close rewrites of the original or a
fingerprint already seen in another session for that material version.
The ledger checks novelty again at grading time. This cannot guarantee
semantic novelty. Switching to a regular exercise is an explicit choice.

For adaptive tutoring, a proposed early finish after a score below 50% or
two mistakes attributed to the same gap can trigger a short remedial round.
The guard respects the turn cap, a prior remediation, paused personalization
and an explicit switch to a learning path. These thresholds are product
defaults. Offline checks establish the control flow but cannot measure
learning outcomes.

The model receives up to 12 recent exchanges and a rolling summary within a 24,000-character history budget, plus the current message. The plain-chat checkpoint mechanism validates the covered prefix and revisions. If summarization fails, recent history is bounded locally, including an excerpt of an oversized latest turn. The original transcript remains intact. Optional learning memory is added as background data. Free-text goals and notes enter through an editable user handoff. Up to three retrieved excerpts (1,200 characters each) are shown separately and saved with the answer for history and replay. They are not automatically included as prior turns. Text written in a chat does not update the graded record.

Today combines the existing card summary and an optional next-step plan. The preference revision guards the goal and its optional `goal_plan` together. A replacement goal starts with fresh metadata. A missed deadline or self-reported completion removes the goal from active tasks until rescheduled or reopened. The browser selects work within its time budget, shortens a return after three missed days and prioritizes a feasible goal in the seven days before its deadline. Completed tutor exchanges count toward the last activity date. Only graded evidence changes the review schedule.

Confirmed notes and course groups stay in browser storage until the learner exports them or explicitly uploads a snapshot. `GET /learning-backup` returns the latest revision and optional snapshot. PUT and DELETE compare `expected_revision` and reject conflicting changes with HTTP 409. The server stores one v1 snapshot per authenticated subject, up to 3.5 MiB of compact UTF-8 JSON. The default deployment has one shared subject. The snapshot is excluded from model context. Local merge preserves existing IDs.

Standard quiz generation can propose a concept per question. Only claims grounded in a retrieved excerpt and checked against the question, answer and explanation enter server-side provenance. A targeted review can request `variant: true` with a due target and an idempotency key. Generating the question uses a model. The stored quiz is authoritative on replay. A new question must pass source, lexical and near-duplicate checks. These checks cannot establish semantic equivalence or guarantee that a learner worked unaided. The review ledger records variant attempts separately and leaves the original error intact. The progress projection deduplicates observations by session and confirmed concept, counts seven calendar days of checks, and shows at most 100 rows with the latest five observations per row.

### Delayed retest evaluation

Run `python scripts/evaluate_retention.py attempts.json --cutoff 2026-12-25` with a local JSON array of de-identified attempts. Use stable pseudonyms for learners and question forms. Scope each concept identifier to its material. Each row needs a calendar date and two explicit booleans.

```json
[
  {"learner":"u1","concept":"doc1/c1","day":"2026-12-01","form":"f1","correct":false,"hinted":true},
  {"learner":"u1","concept":"doc1/c1","day":"2026-12-08","form":"f2","correct":true,"hinted":false}
]
```

The first recorded attempt starts the clock for a learner and concept. Only pairs with a complete nine-day follow-up window are eligible. The cutoff defaults to the latest input date. Coverage divides pairs tested on days 7–9 by eligible pairs. Accuracy divides passes by tested pairs. A zero denominator yields `null`. The first day with an unseen, unhinted form counts once. Forms seen earlier or hinted that day are excluded. All qualifying answers on that day must be correct because the input has no within-day order. This is an observational metric. The script prints aggregates only and never infers hint usage from chat or quiz history.

## Tool loop

```text
user task + current state
          |
          v
    model tool choice
          |
          v
JSON parse -> allowlist -> timeout/retry -> real handler
          |                                  |
          +---------- tool observation <-----+
          |
          +---- next model decision / ask_user / finalize
```

`services/tool_registry.py` owns registered handlers, JSON schemas exposed to
the model, per-tool timeout/retry settings, and local audit records.
`services/tool_loop.py` parses tool calls, executes allowed tools, and appends
their results as tool messages. The current schema is not a complete server-side
authorization or Pydantic-validation boundary; see `SECURITY.md`.

`/chat/tools` is the smallest entry point into this loop: one request, no server
session, at most three rounds. `/agent/autonomous` runs the same
`run_tool_round` and adds the control tools, the pause snapshot, and the
eight-round budget on top of it.

## Persistence boundaries

- `services/checkpoint.py` persists per-thread graph execution state for
  interrupt/resume.
- `services/memory.py` stores learner profiles, mastery, weak points, preferences,
  and session events across conversations.
  Quiz and Agent quiz generation select weak points within the current document
  (plus unscoped legacy points). Returning context uses document-local history;
  its `session_count` is the global lifetime count and `document_session_count`
  counts document records whose original detail is still available.
  `services/memory_archive.py` selects an ordered batch, identifies leftovers
  from an interrupted archive, and computes the aggregate and its stable key.
  The memory service owns locking, source retention and persistence.
  New briefs are first retained immutably in `session_sources`; the bounded
  `session_briefs` view can aggregate older records while retaining source IDs.
  Raw briefs from earlier versions are preserved before their next archive pass.
  Old aggregates whose source briefs were already deleted cannot recover those
  details, so their per-document counts remain unknown.
  Weak points retain first/last observation, frequency and source sessions;
  report replay does not refresh them. Correct source-error practice removes a
  point from active recall only when no other unresolved error for that document
  and point remains. New wrong evidence reactivates it; an old resolution replay
  cannot hide the newer evidence. Point matching uses trimmed text unless the
  learner has confirmed a document-specific alias. Recall and review scheduling
  group confirmed aliases while retaining the original observations for undo.
  A retained report digest rejects conflicting reuse of a session identity before
  deriving learning state. New mastery observations replay in source timestamp
  order over the existing legacy baseline; question-type EMA is rebuilt from
  ordered retained briefs. Late retries therefore preserve chronological EMA
  semantics. Source-only crash windows are included in compatibility profile and
  history reads even before the working brief projection is repaired.
  The common learning-memory commit also derives optional document-local
  `preferences.learning_signals`: recommended difficulty, strongest observed
  question type and a reversible explanation recommendation, with source IDs
  and a rule version. These are inferences, not declared preferences; they never
  overwrite existing `preferred_*` records. Legacy records retain their original
  values and are labeled as provenance unknown. Source history is used for the
  recent evidence window; standalone legacy callers without source briefs can
  still supply history, without acquiring invented source references. Replay
  bookkeeping is separate from resolvable source references. A replay still
  attempts to repair a missing cached profile card. Recommendation failures
  do not discard core learning results, and the local snapshot remains the
  completion barrier. Source retention and replay ledgers grow with learning
  history; this design targets a personal learner rather than bounded-size
  storage for unlimited events.
  Hot read paths (`get_user_session_count`, `get_user_profile`, `build_returning_context`,
  and `consolidate_session_extras`) consult bounded rebuildable global and per-document
  summaries (`services/memory_summaries.py`). Migration has its own completion
  marker. A write invalidates dependent summaries before it changes the sources.
  Readers check the source generation and rebuild stale summaries. Local JSON
  snapshots still serialize the full `InMemoryStore` on write.
  `services/memory_snapshot_coordinator.py` groups concurrent requests that are
  covered by the same dump. A request arriving after the dump starts waits for
  a later write. A busy Store defers the dump until its active changes settle.
  I/O errors propagate to callers that require durable confirmation. Snapshot
  and pending files use a same-directory temporary file, file sync, replacement,
  and directory sync where supported. These checks cannot guarantee durability
  on storage that ignores sync requests.
- `services/memory_weak_points.py` groups observations by source document and
  confirmed concept. For each row the Dashboard displays a bounded label and
  submits the server's `action_ref`. A global ignore remains global when
  restored from a document view. The stored observations keep their original
  names, counts, and timestamps.
- `frontend/src/state/memoryMutations.js` retains the key and original revisions
  for unconfirmed Web mutations in session storage, with a page-local fallback.
  A terminal conflict invalidates the key. A later response can only remove
  the entry matching its own key.
- `services/context_control.py` and `services/provider_config.py` provide bounded
  profile projection (`profile_projection_v2`, ≤ 8192 UTF-8 bytes) and opt-in
  context budget control (`CONTEXT_CONTROL_MODE=off|shadow|enforce`) with independent
  model-view projection, seen-evidence citation gating, single strict overflow shrink
  retry, and output truncation classification (`model_output_truncated`).
- `services/chat_history.py` and `services/compression.py` separate committed raw
  `/chat/history` turns from rebuildable rolling summary checkpoints (labeled as
  untrusted `user` background context, never `system`).
  A renewable turn lease covers generation and any pre-model summary. The
  Store still checks ownership and expiration under lock at commit. Empty
  or truncated responses leave no successful receipt. When the structured
  budget is off or in shadow mode the summary input is formatted once.
  For new conversations the store saves a prefix digest with each turn.
  A verified checkpoint allows the next request to read just the uncovered
  turns. Older conversations without these records can require full reads.
- `services/learner_preferences.py` stores explicit declared preferences
  (`declared_preferences` bank) and stop-using / ignore controls (`memory_controls`
  bank) with revision CAS, idempotency receipts, deterministic draft parsing
  (confirmation required), centralized fail-closed control enforcement, and raw
  learning history retention (`learning_data_retained=true`).
- `services/concept_identity.py` provides per-subject, per-document stable concept
  identities with reversible merge/split and observation-ID deduplicated recomputation
  (no automatic cross-document merge).
- `services/learning_strategy.py` builds an observational replay from recorded
  decisions and subsequent results. A recommendation hit requires a verified
  question concept. Missing evidence is shown as unknown. Skipping a suggestion
  on the Dashboard leaves its actual review schedule unchanged.
- `GET /user/{user_id}/reviews/due` returns a `target_id` for each scheduled item.
  Passing it as `due_target_id` in the JSON body of
  `POST /wrong-questions/{document_id}/practice` requests a targeted retest.
  The server verifies ownership, due status and memory controls, and selects
  an original question, including a resolved one. A bodyless request still
  uses the unresolved question bank. The target participates in start replay
  identity. An item without a recoverable source cannot be graded as reviewed.
- `services/memory_persist.py` is a local JSON snapshot fallback when PostgreSQL
  is not configured. Startup validates snapshots strictly in an isolated
  `InMemoryStore` and fails closed without overwriting a corrupt file on shutdown.
  This fallback is intentionally single-worker; multi-worker memory storage must
  configure PostgreSQL rather than share one snapshot file.
  That removes only the learner-memory fallback constraint, not the application
  topology limits described below.
- `services/quiz_sessions.py` persists stable Web Quiz and wrong-question
  practice sessions. SQLite supports local restart recovery; PostgreSQL adds
  cross-worker claims and fencing.
- `services/adaptive_sessions.py` persists the complete private Adaptive
  aggregate, including partial grades, memory-write markers, decisions, and
  replay artifacts. Its browser projection excludes answers, explanations, and
  source chunks. A terminal `switch_to_plan` artifact acts as a durable outbox:
  only after that terminal aggregate is committed is its immutable plan
  idempotently published to the Learning Path store, and start/submit replay or
  snapshot reads repair a lost publication acknowledgement. SQLite supports
  local restart recovery and PostgreSQL adds cross-worker claims, revision CAS,
  and fencing.
- `services/practice.py` keeps fragment-practice cards in the learner-memory
  Store: one immutable record per card and one small per-user record holding
  the per-card SM-2 schedule, daily counts, and deck build progress. Every
  answer is one atomic update of that record, made idempotent by a
  client-generated `review_id`; there is no server-side practice session. Card
  answers and explanations are sent to the browser with the card so that
  feedback does not wait for the network — this surface is self-study, not
  assessment. Deck generation is an in-process background task and inherits the
  single-worker topology below. A first wrong answer is also appended to the
  shared error log (the wrong-question bank) and resolved by a later correct
  one; mastery, weak points, and session briefs are not written by practice.
  When a correct review closes a mistake, the schedule records the original
  error ID, card and correlation marker until the error log confirms resolution.
  Replaying that review completes the pending work without advancing the
  schedule twice or clearing a newer mistake. Pending work survives restart
  once the state has reached disk. The limit is 500 pending resolutions per
  learner. At capacity a new resolution returns a retryable failure.
  The schedule record is rewritten as a whole on every answer and grows by
  roughly 200 bytes per card, which suits one learner with a few thousand
  cards; it is not partitioned per document.
- Tutor remains an opt-in experimental Lab with its own narrower workflow-state
  boundary; it must not inherit Quiz or Adaptive durability claims by analogy.

Checkpoint state and learner memory solve different problems and should not be
described as one generic “memory” feature.

## Deployment topology

The bundled Docker/Compose topology intentionally runs one backend worker and
one backend replica. Document retrieval uses an embedded Chroma
`PersistentClient` over a local volume; that data plane must not be shared by
multiple backend processes. The image pins `--workers 1`, and Compose overrides
`WEB_CONCURRENCY` to `1` even if a local `.env` contains another value.

PostgreSQL makes receipts, durable sessions, Learning Paths, and learner memory
capable of cross-process coordination. It does **not** make the embedded Chroma
client multi-process safe. A future multi-worker/replica deployment must first
move Chroma behind a separate server and use `HttpClient`, then keep PostgreSQL
for the application state stores. Those changes are necessary but not
sufficient: the in-process BM25 cache invalidation and document-ingest staging
coordination would also need cross-process protocols. That externalized
topology is not shipped by this repository today.

## Optional integrations

The optional knowledge-base service adds a separate LightRAG data plane, described in
[LIGHTRAG.md](LIGHTRAG.md). It owns source versions, canonical entity/edge identities,
correction replay and a PostgreSQL-backed write queue. The existing document-centric
learning path, Quiz and Adaptive routes retain their original scope.

When Autonomous selects `knowledge_base_id`, it uses a request-local read-only tool registry
and source citations. Its snapshot pins the knowledge-base revision/epoch and permitted web
policy. Legacy request serialization and global tool fingerprints remain compatible. Both
citation systems validate observed source identity and scope; neither proves semantic
entailment for every generated statement.

- Query rewriting, HyDE, multi-query retrieval, and cross-encoder reranking are
  feature-flagged and disabled in `.env.example` for a lightweight first run.
- LangSmith, Langfuse, and live MCP integrations are opt-in and disabled by
  default.
- The Docker backend includes Poppler and Tesseract OCR dependencies. OCR
  quality still depends on input quality and installed language packs.

## Framework references

The terminology and persistence boundaries in this document follow the
official LangGraph documentation:

- [Workflows and agents](https://docs.langchain.com/oss/python/langgraph/workflows-agents)
- [Interrupts and resume](https://docs.langchain.com/oss/python/langgraph/interrupts)
- [Persistence and checkpointers](https://docs.langchain.com/oss/python/langgraph/persistence)
- [Long-term memory stores](https://docs.langchain.com/oss/python/langgraph/add-memory)
