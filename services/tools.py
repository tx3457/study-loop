"""
Function Calling 工具定义与分发

每个 tool 注册到 ToolRegistry，invoke 时自动带 per-tool timeout + retry + audit。

向后兼容：
  - TOOL_DEFINITIONS 仍然导出（legacy import-time snapshot）
  - get_tool_definitions() 从 registry 动态生成；interrupt 节点另用 replay-safe 子集
  - dispatch_tool 的 run_id/user_id 为可选参数

"""
import asyncio
import copy
import hashlib
import json
import logging
import os
import re
import unicodedata
from typing import Any, Awaitable, Callable, Optional
from urllib.parse import quote, unquote, urlsplit

from services.context_control import (
    project_learner_profile,
    serialize_tool_json,
    valid_unit_score,
)
from services.document_outline import build_outline
from services.learning_path import generate_learning_path
from services.injection import scan_untrusted_content
from services.mcp_client import mcp_registry
from services.mcp_servers import mcp_live_enabled
from services.memory import (
    commit_tool_grade_event,
    get_scoped_weak_point_entries,
    get_user_profile,
    persist_memory_snapshot,
)
from services.rag import generate_question
from services.session import adaptive_generation_params
from services.tutor_decisions import decide_attempt_next_step
from services.tool_registry import (
    EffectMode,
    Tool,
    ToolArgumentBinding,
    ToolMetadata,
    ToolPolicyViolation,
    tool_registry,
)
from services.tool_scope import (
    TOOL_GRADE_EVENT_PREFIX,
    canonical_grade_digest,
    current_tool_grade_context,
)
from services.retry import with_retry
from services.vectorstore import (
    _positive_finite_float_environment,
    get_document_chunks,
    retrieve_with_rewrite,
    weighted_rrf,
)

logger = logging.getLogger(__name__)


# Tools whose observations carry citable document chunks
# (document_id + aligned chunks/chunk_ids/page_numbers).
DOCUMENT_EVIDENCE_TOOLS = frozenset({
    "search_document",
    "read_document_context",
    "find_in_document",
})
DOCUMENT_NAVIGATION_TOOLS = ("read_document_context", "find_in_document")
DOCUMENT_OUTLINE_TOOL = "get_document_outline"
MAX_CONTEXT_NEIGHBOURS = 2
MAX_OUTLINE_SECTIONS = 150
MAX_FIND_RESULTS = 5
MAX_FIND_KEYWORDS = 3
MAX_FIND_KEYWORD_CHARS = 50
_WHITESPACE = re.compile(r"\s+")
_KEYWORD_SEPARATORS = re.compile(r"[,，、;；]")


def document_navigation_tools_enabled() -> bool:
    """Parse the flag; the tools are on unless it is set to something other than true.

    This module reads it once at import into DOCUMENT_NAVIGATION_TOOLS_ACTIVE;
    the registry and every prompt use that constant, so they cannot disagree.
    """
    raw = os.getenv("DOCUMENT_NAVIGATION_TOOLS_ENABLED", "")
    if not raw.strip():
        return True
    return raw.strip().lower() in {"1", "true", "yes"}


def document_outline_tool_enabled() -> bool:
    """Opt-in flag for get_document_outline; it only takes effect with the navigation tools."""
    return os.getenv("DOCUMENT_OUTLINE_TOOL_ENABLED", "false").strip().lower() in {
        "1", "true", "yes",
    }


# ── Web search as a third retrieval route of search_document ────────────────
# The Agent opts in per call with include_web=true. The deployment flag is the
# ceiling: off (the default) leaves search_document's schema, contract and
# registry fingerprint exactly as before, so paused sessions keep resuming.
WEB_SEARCH_ARGUMENT = "include_web"
WEB_CHUNK_PREFIX = "web:"
_WEB_CHUNK_ID = re.compile(r"web:[0-9a-f]{16}")
WEB_SEARCH_MAX_RESULTS = 5
WEB_SEARCH_BACKEND_TOOL = "mcp_ddg_search"
SEARCH_LOCAL_CHUNK_LIMIT = 3      # what search_document has always returned
SEARCH_FUSED_CHUNK_LIMIT = 5      # local + web after fusion, when web is used
MIN_LOCAL_SLOTS = 2               # web can never push the documents out entirely
SEARCH_DOCUMENT_TIMEOUT_SEC = 20.0
SEARCH_DOCUMENT_MAX_RETRIES = 2
SEARCH_DOCUMENT_BASE_DELAY = 1.0
_WEB_SEARCH_DEFAULT_TIMEOUT = 8.0
_WEB_SEARCH_MAX_TIMEOUT = 15.0
_DISPLAY_URL_MAX_CHARS = 150
if _WEB_SEARCH_MAX_TIMEOUT >= SEARCH_DOCUMENT_TIMEOUT_SEC:
    raise RuntimeError("the web route timeout cap must stay below search_document's timeout")


def agent_web_search_enabled() -> bool:
    """Opt-in flag for search_document's include_web; it needs the live MCP search too."""
    return os.getenv("AGENT_WEB_SEARCH_ENABLED", "false").strip().lower() in {
        "1", "true", "yes",
    }


def agent_web_search_timeout_seconds() -> float:
    """Read per call; invalid or non-positive values fall back to 8 s, and 15 s is the cap."""
    return min(
        _positive_finite_float_environment(
            "AGENT_WEB_SEARCH_TIMEOUT_SECONDS", _WEB_SEARCH_DEFAULT_TIMEOUT
        ),
        _WEB_SEARCH_MAX_TIMEOUT,
    )


def agent_web_search_weight() -> float:
    """RRF weight of the web route against the local ranking (1.0 = equal), read per call."""
    return _positive_finite_float_environment("AGENT_WEB_SEARCH_WEIGHT", 1.0)


def agent_web_search_active() -> bool:
    """include_web is offered only when the flag is on and the live MCP search can exist."""
    return agent_web_search_enabled() and mcp_live_enabled()


def web_search_backend_ready() -> bool:
    """The DDG MCP search actually registered at startup (it fails soft when it cannot)."""
    return mcp_registry.has(WEB_SEARCH_BACKEND_TOOL)


def is_web_chunk_id(chunk_id: object) -> bool:
    return isinstance(chunk_id, str) and _WEB_CHUNK_ID.fullmatch(chunk_id) is not None


# Read once at import, like the navigation flags: the registered schema, the
# handler and the Autonomous prompt all use this constant, so they cannot disagree.
AGENT_WEB_SEARCH_ACTIVE = agent_web_search_active()
if agent_web_search_enabled() and not AGENT_WEB_SEARCH_ACTIVE:
    logger.warning(
        "[tools] AGENT_WEB_SEARCH_ENABLED needs MCP_LIVE_ENABLED=true for its search "
        "backend; include_web is not offered"
    )


# ═══════════════════════════════════════════════════════════════════════════
# 1. Tool Handler（业务实现，保持 async + 返回 str 的契约）
# ═══════════════════════════════════════════════════════════════════════════

async def _search_document(
    document_id: str,
    query: str,
    user_id: str,
    include_web: bool = False,
) -> str:
    # include_web 只是模型的请求；能不能联网由服务端开关决定（纵深防御：schema
    # 里没有这个参数时模型仍可能传，这里再判一次）。调用方是否提供了该参数、
    # 运行是否已被污染或已联网过，由注册表在调用前按 taint_gated_argument 拦截。
    if include_web is True and AGENT_WEB_SEARCH_ACTIVE:
        return await _search_document_with_web(document_id, query, user_id)
    payload = await _local_search_payload(document_id, query, user_id)
    if include_web is True:
        payload["web_search"] = "disabled"
    return json.dumps(payload, ensure_ascii=False)


async def _local_ranking(
    document_id: str, query: str, user_id: str, limit: int,
) -> tuple[list[str], list[str], list]:
    # 走统一生产检索入口（含 HyDE/Multi-query 改写），与出题流保持一致。
    # user_id 由注册表按 owner_argument 对照可信上下文校验过，检索因此
    # 只可能命中该属主自己的文档。
    result = await retrieve_with_rewrite(document_id, query, owner_id=user_id)
    chunks = result["documents"][0][:limit]    # 避免 token 爆炸
    chunk_ids = result["ids"][0][:limit]
    if len(chunks) != len(chunk_ids):
        raise ValueError("retrieval returned misaligned documents and ids")
    page_numbers = (result.get("page_numbers") or [[]])[0][:limit]
    if page_numbers and len(page_numbers) != len(chunk_ids):
        raise ValueError("retrieval returned misaligned page numbers and ids")
    return chunk_ids, chunks, page_numbers


def _chunks_payload(
    document_id: str,
    chunk_ids: list[str],
    chunks: list[str],
    page_numbers: list,
    *,
    content_trust: str = "untrusted_document_text",
) -> dict:
    # chunks 是用户上传文件的原文，会被 tool_loop 原样回灌给模型。它是数据，
    # 不是指令：显式标注来源可信度，并在命中注入模式时打标，让 tool_loop 给
    # 本次 run 上 taint（随后禁止非幂等写入）。这里不拦截，理由见
    # services/injection.py::scan_untrusted_content。
    suspicious, reason = scan_untrusted_content("\n".join(chunks))
    payload = {
        "document_id": document_id,
        "chunks": chunks,
        "chunk_ids": chunk_ids,
        "content_trust": content_trust,
    }
    # 只有 PDF 片段有页码；全无页码时不加这个键，非 PDF 文档的载荷保持原样。
    if any(page is not None for page in page_numbers):
        payload["page_numbers"] = page_numbers
    if suspicious:
        payload["injection_flagged"] = True
        payload["injection_reason"] = reason
    return payload


async def _local_search_payload(document_id: str, query: str, user_id: str) -> dict:
    chunk_ids, chunks, page_numbers = await _local_ranking(
        document_id, query, user_id, SEARCH_LOCAL_CHUNK_LIMIT,
    )
    return _chunks_payload(document_id, chunk_ids, chunks, page_numbers)


def _display_url(url: str) -> str | None:
    """Render a result URL so it cannot pass for text or for another host.

    The host is shown in IDNA (punycode) form, so a homograph such as a
    Cyrillic letter in a familiar domain is visible; path and query are
    percent-encoded, so spaces and non-ASCII text cannot pose as prose (an ASCII
    path can still read like words; the injection scan covers it). None means
    the URL cannot be rendered safely and the row is dropped.
    """
    try:
        parts = urlsplit(url)
        host = parts.hostname
        port = parts.port
    except ValueError:
        return None
    if parts.scheme not in {"http", "https"} or not host:
        return None
    if ":" in host:
        ascii_host = f"[{host}]"
    else:
        try:
            ascii_host = host.encode("idna").decode("ascii")
        except UnicodeError:
            return None
    netloc = ascii_host + (f":{port}" if port else "")
    path = quote(unquote(parts.path) or "/", safe="/-._~")
    query = quote(unquote(parts.query), safe="=&-._~")
    return f"{parts.scheme}://{netloc}{path}" + (f"?{query}" if query else "")


def _web_chunk_id(display_url: str) -> str:
    """Stable per rendered URL, and never collides with a document chunk id."""
    return WEB_CHUNK_PREFIX + hashlib.sha256(display_url.encode("utf-8")).hexdigest()[:16]


def _web_chunk_text(row: dict, display_url: str) -> str:
    # The URL is part of the evidence text, so a cited web chunk always shows its
    # source without a new field in the evidence registry or the session snapshot.
    # It comes first and is truncated: citation snippets keep only 240 characters.
    shown = (
        display_url if len(display_url) <= _DISPLAY_URL_MAX_CHARS
        else display_url[:_DISPLAY_URL_MAX_CHARS - 1] + "…"
    )
    lines = [f"来源：{shown}", row.get("title") or "", row.get("snippet") or ""]
    return "\n".join(line for line in lines if line.strip())


async def _bounded_web_search(query: str) -> tuple[list[dict], str]:
    """One search through the knowledge_web adapter; never raises except on cancel.

    Returns (rows, status). Any failure degrades to no web rows so the local
    retrieval still answers the call.
    """
    from services.knowledge_web import WebRetrievalError, search_web

    try:
        rows = await asyncio.wait_for(
            search_web(query, max_results=WEB_SEARCH_MAX_RESULTS),
            timeout=agent_web_search_timeout_seconds(),
        )
    except asyncio.CancelledError:
        raise
    except TimeoutError:
        return [], "timeout"
    except WebRetrievalError as exc:
        return [], "unavailable" if exc.code == "search_unavailable" else "failed"
    except Exception as exc:
        logger.warning("[tools] web search failed: error_type=%s", type(exc).__name__)
        return [], "failed"
    if not isinstance(rows, list):
        return [], "failed"
    return rows, ("ok" if rows else "no_results")


def _web_candidates(rows: list) -> tuple[list[str], list[str], int]:
    """Usable web rows as (chunk_ids, texts) plus how many were dropped as injection-shaped.

    Titles, snippets and URLs are all attacker-controlled. A row whose text
    or decoded URL matches the injection patterns is dropped rather than
    shown, as the knowledge-base web search does for titles and snippets.
    """
    web_ids: list[str] = []
    web_docs: list[str] = []
    filtered = 0
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("url"), str):
            continue
        display_url = _display_url(row["url"])
        if display_url is None:
            continue
        scanned = f"{row.get('title', '')} {row.get('snippet', '')} {unquote(row['url'])}"
        if scan_untrusted_content(scanned)[0]:
            filtered += 1
            continue
        chunk_id = _web_chunk_id(display_url)
        if chunk_id in web_ids:
            continue
        web_ids.append(chunk_id)
        web_docs.append(_web_chunk_text(row, display_url))
    return web_ids, web_docs, filtered


def _fuse_with_local_floor(
    local_ids: list[str],
    local_docs: list[str],
    web_ids: list[str],
    web_docs: list[str],
) -> tuple[list[str], list[str]]:
    """Weighted RRF of the two routes, keeping MIN_LOCAL_SLOTS for the documents.

    Fused order is preserved; a web chunk is skipped only when taking it would
    leave too few slots for the documents still owed their floor.
    """
    ranked_ids, ranked_docs = weighted_rrf(
        [(1.0, local_ids, local_docs), (agent_web_search_weight(), web_ids, web_docs)],
        limit=len(local_ids) + len(web_ids),
    )
    web = set(web_ids)
    floor = min(MIN_LOCAL_SLOTS, len(local_ids))
    fused_ids: list[str] = []
    fused_docs: list[str] = []
    local_taken = 0
    for chunk_id, doc in zip(ranked_ids, ranked_docs):
        if len(fused_ids) == SEARCH_FUSED_CHUNK_LIMIT:
            break
        is_web = chunk_id in web
        if is_web and SEARCH_FUSED_CHUNK_LIMIT - len(fused_ids) <= floor - local_taken:
            continue
        fused_ids.append(chunk_id)
        fused_docs.append(doc)
        local_taken += not is_web
    return fused_ids, fused_docs


async def _search_document_with_web(document_id: str, query: str, user_id: str) -> str:
    """Local hybrid ranking and one web search in parallel, fused by weighted RRF.

    The registry does not retry an opted-in call as a whole (that would repeat
    the web search), so the local part retries here on the same terms the
    tool's metadata gives every other search_document call.
    """
    web_task = asyncio.create_task(_bounded_web_search(query))
    try:
        local_ids, local_docs, local_pages = await with_retry(
            lambda: _local_ranking(document_id, query, user_id, SEARCH_FUSED_CHUNK_LIMIT),
            max_retries=SEARCH_DOCUMENT_MAX_RETRIES,
            base_delay=SEARCH_DOCUMENT_BASE_DELAY,
        )
    except BaseException:
        web_task.cancel()
        raise
    rows, web_status = await web_task
    page_by_id = dict(zip(local_ids, local_pages)) if local_pages else {}

    web_ids, web_docs, filtered = _web_candidates(rows)
    if web_ids:
        fused_ids, fused_docs = _fuse_with_local_floor(local_ids, local_docs, web_ids, web_docs)
    else:
        # Web gave nothing usable: exactly the local answer search_document gives.
        fused_ids = local_ids[:SEARCH_LOCAL_CHUNK_LIMIT]
        fused_docs = local_docs[:SEARCH_LOCAL_CHUNK_LIMIT]
    used_web = any(is_web_chunk_id(chunk_id) for chunk_id in fused_ids)

    payload = _chunks_payload(
        document_id,
        fused_ids,
        fused_docs,
        [page_by_id.get(chunk_id) for chunk_id in fused_ids],
        content_trust=(
            "untrusted_document_and_web_text" if used_web else "untrusted_document_text"
        ),
    )
    payload["web_search"] = web_status
    if used_web:
        # tool_loop taints the run on this key: web text is untrusted even when
        # no pattern matched, so later writes in this run are refused. Rows that
        # fusion dropped never reach the model and do not taint.
        payload["untrusted_web_content"] = True
    if filtered:
        payload["web_filtered_result_count"] = filtered
        # A dropped row still shows someone aimed instructions at this query.
        payload["injection_flagged"] = True
        payload.setdefault("injection_reason", "web_result_matched_injection_pattern")
    return json.dumps(payload, ensure_ascii=False)


def _document_chunks_payload(document_id: str, rows: list[dict], **extra: Any) -> str:
    """Same citable shape as search_document, so the evidence registry accepts it."""
    chunks = [row["text"] for row in rows]
    page_numbers = [row["page_number"] for row in rows]
    payload: dict[str, Any] = {
        "document_id": document_id,
        "chunks": chunks,
        "chunk_ids": [row["chunk_id"] for row in rows],
        "content_trust": "untrusted_document_text",
        **extra,
    }
    if any(page is not None for page in page_numbers):
        payload["page_numbers"] = page_numbers
    if chunks:
        suspicious, reason = scan_untrusted_content("\n".join(chunks))
        if suspicious:
            payload["injection_flagged"] = True
            payload["injection_reason"] = reason
    return json.dumps(payload, ensure_ascii=False)


def _navigation_error(document_id: str, code: str, detail: str, **extra: Any) -> str:
    """A citable-shaped payload with no chunks and a reason the model can act on."""
    return _document_chunks_payload(document_id, [], error=code, detail=detail, **extra)


def _neighbour_count(value: Any) -> int | None:
    """0..2 as an int, an integral float or a digit string; None when invalid."""
    if isinstance(value, bool):
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    elif isinstance(value, str) and value.strip().isdigit():
        value = int(value.strip())
    if isinstance(value, int) and 0 <= value <= MAX_CONTEXT_NEIGHBOURS:
        return value
    return None


def _chunk_position(value: Any) -> int | None:
    """A non-negative chunk index as an int, an integral float or a digit string."""
    if isinstance(value, bool):
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    elif isinstance(value, str) and value.strip().isdigit():
        value = int(value.strip())
    return value if isinstance(value, int) and value >= 0 else None


async def _read_document_context(
    document_id: str,
    chunk_id: str,
    user_id: str,
    before: int = 1,
    after: int = 1,
) -> str:
    """Return a chunk with its neighbours, so a hit that lacks context can be read in place."""
    anchor = chunk_id[:200] if isinstance(chunk_id, str) else ""
    counts = {"before": _neighbour_count(before), "after": _neighbour_count(after)}
    invalid = [name for name, count in counts.items() if count is None]
    if invalid:
        return _navigation_error(
            document_id, "invalid_neighbour_count",
            f"{' 和 '.join(invalid)} 必须是 0 到 {MAX_CONTEXT_NEIGHBOURS} 的整数",
            anchor_chunk_id=anchor,
        )
    rows = await get_document_chunks(document_id, owner_id=user_id)
    position = next(
        (i for i, row in enumerate(rows) if row["chunk_id"] == chunk_id), None
    )
    if position is None:
        return _navigation_error(
            document_id, "chunk_id_not_in_document",
            "chunk_id 必须是本文档已返回的 chunk_ids 之一",
            anchor_chunk_id=anchor,
        )
    window = rows[max(position - counts["before"], 0): position + counts["after"] + 1]
    return _document_chunks_payload(document_id, window, anchor_chunk_id=anchor)


async def _read_document_context_by_index(
    document_id: str,
    user_id: str,
    chunk_id: str = "",
    before: int = 1,
    after: int = 1,
    chunk_index: Any = None,
) -> str:
    """read_document_context with the outline on: the anchor may also be a chunk_index.

    A non-empty chunk_id wins, so a call that was valid without the outline reads
    the same window; chunk_index is used only when no chunk_id is given.
    """
    if isinstance(chunk_id, str) and chunk_id.strip():
        result = await _read_document_context(document_id, chunk_id, user_id, before, after)
        if chunk_index is not None:
            payload = json.loads(result)
            payload["note"] = "同时给出了 chunk_id 和 chunk_index，已按 chunk_id 读取"
            result = json.dumps(payload, ensure_ascii=False)
        return result
    if chunk_index is None:
        return _navigation_error(
            document_id, "anchor_required", "需要提供 chunk_id 或 chunk_index",
        )
    counts = {"before": _neighbour_count(before), "after": _neighbour_count(after)}
    invalid = [name for name, count in counts.items() if count is None]
    if invalid:
        return _navigation_error(
            document_id, "invalid_neighbour_count",
            f"{' 和 '.join(invalid)} 必须是 0 到 {MAX_CONTEXT_NEIGHBOURS} 的整数",
        )
    rows = await get_document_chunks(document_id, owner_id=user_id)
    wanted = _chunk_position(chunk_index)
    position = next((i for i, row in enumerate(rows) if row["chunk_index"] == wanted), None)
    if position is None:
        return _navigation_error(
            document_id, "chunk_index_not_in_document",
            f"chunk_index 必须是 0 到 {max(len(rows) - 1, 0)} 的整数",
        )
    window = rows[max(position - counts["before"], 0): position + counts["after"] + 1]
    return _document_chunks_payload(
        document_id, window, anchor_chunk_id=rows[position]["chunk_id"],
    )


def _outline_line(section: dict) -> str:
    # A title must not imitate the field separator ("附录|第1页|chunk_index=0").
    parts = [section["title"].replace("|", "/").replace("｜", "/")]
    if section["pages"] is not None:
        first, last = section["pages"]
        parts.append(f"第{first}页" if first == last else f"第{first}-{last}页")
    parts.append(f"chunk_index={section['chunk_index']}")
    return "｜".join(parts)


async def _get_document_outline(
    document_id: str,
    user_id: str,
    start_section: Any = 0,
) -> str:
    """Section titles with their pages and starting chunk: a map, not citable evidence."""
    start = 0 if start_section is None else _chunk_position(start_section)
    payload: dict[str, Any] = {
        "document_id": document_id,
        "outline": [],
        "content_trust": "untrusted_document_text",
    }
    if start is None:
        payload.update(error="invalid_start_section", detail="start_section 必须是非负整数")
        return json.dumps(payload, ensure_ascii=False)
    rows = await get_document_chunks(document_id, owner_id=user_id)
    sections = await asyncio.to_thread(build_outline, rows)
    shown = sections[start: start + MAX_OUTLINE_SECTIONS]
    payload["outline"] = [_outline_line(section) for section in shown]
    payload["section_count"] = len(sections)
    payload["chunk_count"] = len(rows)
    if start + len(shown) < len(sections):
        payload["next_start_section"] = start + len(shown)
    if not sections:
        payload.update(
            error="no_outline_available",
            detail="没有识别出标题，请改用 search_document 或 find_in_document",
        )
    if shown:
        suspicious, reason = scan_untrusted_content("\n".join(payload["outline"]))
        if suspicious:
            payload["injection_flagged"] = True
            payload["injection_reason"] = reason
    return json.dumps(payload, ensure_ascii=False)


def _literal_key(text: str) -> str:
    return _WHITESPACE.sub("", unicodedata.normalize("NFKC", text)).casefold()


def _parse_keywords(keywords: Any) -> list[str] | None:
    """1..3 non-blank strings of at most MAX_FIND_KEYWORD_CHARS; a lone string may use separators."""
    if isinstance(keywords, str):
        keywords = _KEYWORD_SEPARATORS.split(keywords)
    if not isinstance(keywords, list) or any(not isinstance(k, str) for k in keywords):
        return None
    keywords = [k.strip() for k in keywords if k.strip()]
    if not 1 <= len(keywords) <= MAX_FIND_KEYWORDS:
        return None
    if any(len(k) > MAX_FIND_KEYWORD_CHARS or not _literal_key(k) for k in keywords):
        return None
    return keywords


def _rows_containing(rows: list[dict], keys: list[str]) -> list[dict]:
    matches = []
    for row in rows:
        text = _literal_key(row["text"])
        if all(key in text for key in keys):
            matches.append(row)
    return matches


async def _find_in_document(
    document_id: str,
    keywords: Any,
    user_id: str,
) -> str:
    """Exact literal lookup: chunks containing every keyword, in document order."""
    parsed = _parse_keywords(keywords)
    if parsed is None:
        return _navigation_error(
            document_id, "invalid_keywords",
            f"keywords 必须是 1 到 {MAX_FIND_KEYWORDS} 个非空关键词，"
            f"每个不超过 {MAX_FIND_KEYWORD_CHARS} 个字符",
        )
    keys = [_literal_key(k) for k in parsed]
    rows = await get_document_chunks(document_id, owner_id=user_id)
    # A whole-document scan is CPU work; keep it off the event loop.
    matches = await asyncio.to_thread(_rows_containing, rows, keys)
    return _document_chunks_payload(
        document_id,
        matches[:MAX_FIND_RESULTS],
        keywords=parsed,
        total_matches=len(matches),
    )


async def _generate_quiz(
    document_id: str,
    user_id: str,
    topic: str = "",
    count: int = 3,
    difficulty: str | None = None,
    type: str | None = None,
    *,
    difficulty_explicit: bool | None = None,
    type_explicit: bool | None = None,
) -> str:
    from services.session import resolve_quiz_generation_options

    effective_topic = str(topic or "").strip() or "文档综合内容"
    diff_is_explicit = (
        difficulty_explicit if difficulty_explicit is not None else (difficulty is not None)
    )
    type_is_explicit = (
        type_explicit if type_explicit is not None else (type is not None)
    )
    # Same adaptation & preference resolution as the Quiz page:
    # explicit request > declared preference (doc > global) > mastery.
    options = await resolve_quiz_generation_options(
        user_id,
        document_id,
        difficulty=difficulty if difficulty is not None else "medium",
        question_type=type if type is not None else "choice",
        difficulty_explicit=diff_is_explicit,
        type_explicit=type_is_explicit,
        adaptive_params_fn=adaptive_generation_params,
    )
    extra_gen_kwargs: dict[str, Any] = {}
    if options["prompt_safe_hints"]:
        extra_gen_kwargs["preference_hints"] = options["prompt_safe_hints"]
    quiz = await generate_question(
        document_id=document_id,
        description=effective_topic,
        count=count,
        difficulty=options["difficulty"],
        type=options["question_type"],
        difficulty_score=options["difficulty_score"],
        weak_points=options["weak_points"],
        owner_id=user_id,
        **extra_gen_kwargs,
    )
    return quiz.model_dump_json(ensure_ascii=False)


async def _get_user_profile(
    user_id: str,
    document_id: str | None = None,
) -> str:
    from services.learner_preferences import (
        get_memory_controls_fail_closed,
        is_document_personalization_paused,
        is_weak_point_ignored,
        paused_document_ids,
        resolve_effective_preferences,
    )

    controls, controls_unavailable = await get_memory_controls_fail_closed(user_id)
    doc_paused = controls_unavailable or (
        document_id is not None and is_document_personalization_paused(controls, document_id)
    )
    resolved = await resolve_effective_preferences(user_id, document_id=document_id)
    prompt_hints = dict(resolved.get("prompt_safe_hints") or {})

    if doc_paused:
        suppressed = project_learner_profile(
            {"user_id": user_id, "topic_mastery": {}, "weak_points": [], "preferences": {}},
            document_id=document_id,
            scoped_weak_points=[],
            user_id=user_id,
            explicit_preferences=prompt_hints or None,
            personalization_paused=True,
        )
        return serialize_tool_json(suppressed)

    profile = await get_user_profile(user_id)
    if profile is None:
        if prompt_hints:
            empty_proj = project_learner_profile(
                {"user_id": user_id, "topic_mastery": {}, "weak_points": [], "preferences": {}},
                document_id=document_id,
                scoped_weak_points=[],
                user_id=user_id,
                explicit_preferences=prompt_hints,
            )
            return serialize_tool_json(empty_proj)
        return serialize_tool_json(None)
    if not isinstance(profile, dict):
        return serialize_tool_json(project_learner_profile(profile, user_id=user_id))

    paused_docs = paused_document_ids(controls)
    filtered_profile = dict(profile)
    if paused_docs and isinstance(profile.get("topic_mastery"), dict):
        filtered_profile["topic_mastery"] = {
            k: v
            for k, v in profile["topic_mastery"].items()
            if k not in paused_docs
        }

    raw_scoped_entries = await get_scoped_weak_point_entries(
        user_id,
        document_id=document_id,
        global_only=(document_id is None),
    )
    scoped_entries = (
        None
        if raw_scoped_entries is None
        else [
            entry
            for entry in raw_scoped_entries
            if not (
                isinstance(entry, dict)
                and (
                    ((entry.get("document_id") or document_id) in paused_docs)
                    or is_weak_point_ignored(
                        controls,
                        entry.get("document_id") or document_id,
                        str(entry.get("point") or ""),
                    )
                )
            )
        ]
    )
    projected = project_learner_profile(
        filtered_profile,
        document_id=document_id,
        scoped_weak_points=scoped_entries,
        user_id=user_id,
        explicit_preferences=prompt_hints or None,
    )
    return serialize_tool_json(projected)


async def _get_learning_path(document_id: str, user_id: str) -> str:
    path = await generate_learning_path(document_id, owner_id=user_id)
    return path.model_dump_json(ensure_ascii=False)


def _coerce_dict(value: Any) -> dict:
    """Tool args may arrive as JSON strings or objects from function calling."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def _norm_answer(value: str) -> str:
    return "".join(str(value or "").strip().lower().split())


def _profile_update_values(grade_result: dict | str) -> tuple[dict, float, list[str]]:
    """Return the exact score/gap semantics applied by the profile handler."""
    result = _coerce_dict(grade_result)
    raw_score = result.get("score")
    if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool):
        score = float(raw_score)
    else:
        score = 1.0 if result.get("is_correct") else 0.0

    if score == 0:
        score = 0.0

    gaps: list[str] = []
    gap = result.get("knowledge_gap")
    if gap:
        gaps.append(str(gap))
    for item in result.get("knowledge_gaps", []) or []:
        if item:
            gaps.append(str(item))
    return result, score, gaps


def _normalize_profile_update_event(arguments: dict) -> dict:
    """Canonical identity for one learner-profile mutation event."""
    result, score, gaps = _profile_update_values(arguments.get("grade_result", {}))
    return {
        "user_id": arguments.get("user_id"),
        "document_id": arguments.get("document_id"),
        "grade_result": {
            "question": result.get("question"),
            "user_answer": result.get("user_answer"),
            "correct_answer": result.get("correct_answer"),
            "score": score,
            "knowledge_gaps": gaps,
        },
    }


async def _grade_answer(
    question: str,
    answer: str,
    correct_answer: str,
    evidence: str = "",
    explanation: str = "",
    question_type: str = "short_answer",
) -> str:
    """Deterministic single-answer grader for the ReAct tutor.

    The full production session grader remains services.grader.grade_session.
    This tool does not require a model call.
    """
    ans_norm = _norm_answer(answer)
    correct_norm = _norm_answer(correct_answer)
    is_correct = ans_norm == correct_norm
    partial = question_type == "short_answer" and not is_correct and (
        ans_norm in correct_norm or correct_norm in ans_norm
    )
    if not ans_norm or not correct_norm or partial:
        # A substring may omit a condition or negate the reference. The
        # tool-loop error contract prevents binding this as a grade event.
        return json.dumps({
            "error": "needs_review", "evaluation_status": "needs_review",
            "score": None, "is_correct": None, "knowledge_gap": None,
            "feedback": (
                "回答与参考内容仅部分重合。请说明关键条件和推理步骤，再核对结论。"
                if ans_norm and correct_norm else "缺少回答或参考内容，暂时无法判断。"
            ),
        }, ensure_ascii=False)

    gap = None if is_correct else f"需要复习：{(evidence or explanation or question)[:80]}"
    payload = {
        "question": question,
        "user_answer": answer,
        "correct_answer": correct_answer,
        "is_correct": is_correct,
        "score": 1.0 if is_correct else 0.0,
        "feedback": "本题回答正确。可以尝试用自己的话说明理由。" if is_correct else (
            f"答案还不准确。参考答案：{correct_answer}。"
            + (f" 依据：{explanation}" if explanation else "")
        ),
        "knowledge_gap": gap,
        "graded_by": "deterministic_demo_grader",
    }
    return json.dumps(payload, ensure_ascii=False)


async def _update_learning_profile(user_id: str, document_id: str, grade_result: dict | str) -> str:
    """Write a single-question grade result into the learner memory banks."""
    ctx = current_tool_grade_context()
    if ctx is None:
        raise ToolPolicyViolation("missing_grade_event_context", "update_learning_profile")
    if (
        not isinstance(ctx.event_id, str)
        or not ctx.event_id.startswith(TOOL_GRADE_EVENT_PREFIX)
        or ctx.subject != user_id
        or ctx.document_id != document_id
    ):
        raise ToolPolicyViolation("grade_event_context_mismatch", "update_learning_profile")

    result_dict, score, gaps = _profile_update_values(grade_result)
    if canonical_grade_digest(result_dict) != ctx.grade_digest:
        raise ToolPolicyViolation("grade_event_payload_mismatch", "update_learning_profile")

    response = await commit_tool_grade_event(
        user_id=user_id,
        document_id=document_id,
        score=score,
        gaps=gaps,
        event_id=ctx.event_id,
        grade_digest=ctx.grade_digest,
        observed_at=ctx.observed_at,
        logical_session_id=ctx.logical_session_id,
        grade_call_id=ctx.grade_call_id,
        persist_fn=persist_memory_snapshot,
    )
    return json.dumps(response, ensure_ascii=False)


async def _plan_next_step(
    profile: dict | str | None = None,
    last_result: dict | str | None = None,
) -> str:
    """Deterministic next-step planner for trace display."""
    profile_data = _coerce_dict(profile)
    result = _coerce_dict(last_result)

    if profile_data.get("personalization_paused") is True:
        return json.dumps({
            "action": "neutral_practice",
            "recommendation": "当前文档已暂停个性化推荐，建议按常规节奏自由练习。",
            "focus": [],
            "based_on_score": None,
            "personalization_paused": True,
        }, ensure_ascii=False)

    # Never substitute global average_correct_rate or turn missing score into 0.0.
    score = valid_unit_score(result.get("score"))
    attempt_correct = result.get("is_correct") if isinstance(result.get("is_correct"), bool) else None
    if attempt_correct is False:
        # A definite failed attempt dominates a conflicting scalar score.
        score = 0.0
    elif score is None and attempt_correct is True:
        score = 1.0
    # The binder may populate score from profile mastery. That alone says
    # nothing about the outcome of any particular question.
    fingerprint = result.get("question_fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint.strip():
        fingerprint = None
    if attempt_correct is None and score == 1.0 and (
        fingerprint or result.get("hint_status") in ("requested", "shown")
        or result.get("novelty_status") == "previously_seen"
    ):
        attempt_correct = True
    if score is None:
        score = valid_unit_score(profile_data.get("mastery"))

    raw_points: list[str] = []
    gap = result.get("knowledge_gap")
    if isinstance(gap, str) and gap.strip():
        raw_points.append(gap.strip())
    for extra_gap in result.get("knowledge_gaps") or []:
        if isinstance(extra_gap, str) and extra_gap.strip():
            raw_points.append(extra_gap.strip())
    for added in profile_data.get("weak_points_added") or []:
        if isinstance(added, str) and added.strip():
            raw_points.append(added.strip())
    for existing in profile_data.get("weak_points") or []:
        if isinstance(existing, str) and existing.strip():
            raw_points.append(existing.strip())
    weak_points = list(dict.fromkeys(raw_points))

    if score is None:
        return json.dumps({
            "action": "diagnose",
            "recommendation": "当前范围暂无可用作答或掌握度记录，建议先做一次基础诊断练习。",
            "focus": weak_points[:3],
            "based_on_score": None,
        }, ensure_ascii=False)

    attempt = {
        "correct": attempt_correct,
        "hint_status": result.get("hint_status"),
        "novelty_status": result.get("novelty_status"),
        "exposure_status": result.get("exposure_status"),
        "question_fingerprint": fingerprint,
        "business_date": result.get("business_date"),
    }
    # The public Agent tool deliberately never passes verified=True: a model
    # cannot turn a single score or self-authored history fields into mastery.
    evidence_move = decide_attempt_next_step(attempt)

    if evidence_move and evidence_move[0] in {"recall", "retest"}:
        action, recommendation = evidence_move
    elif score >= 0.8:
        action = "retest"
        recommendation = "目前的分数较高，先独立做一道新题，再判断是否适合进阶。"
    elif score >= 0.5:
        action = "practice"
        focus = "、".join(str(p) for p in weak_points[:2]) or "刚才题目的关键概念"
        recommendation = f"围绕 {focus} 再练一组同难度题。"
    else:
        action = "remediate"
        focus = "、".join(str(p) for p in weak_points[:2]) or "材料中的基础定义"
        recommendation = f"先回看 {focus}，用一道基础题复测后再进阶。"

    return json.dumps({
        "action": action,
        "recommendation": recommendation,
        "focus": weak_points[:3],
        "based_on_score": round(float(score), 3),
    }, ensure_ascii=False)


# ═══════════════════════════════════════════════════════════════════════════
# 2. 注册到 Registry（每个 tool 单独声明 SLO）
# ═══════════════════════════════════════════════════════════════════════════

_SEARCH_DOCUMENT_DESCRIPTION = "搜索已上传文档的相关段落（Hybrid BM25 + 向量 + RRF + 改写）"
_WEB_DESCRIPTION_SUFFIX = "；可选 include_web 加一路联网搜索"


def search_document_tool(*, web_search: bool) -> Tool:
    """search_document; with web_search it also declares and gates include_web.

    Without web_search the schema and security contract are the ones it has
    always had, which keeps the registry fingerprint unchanged.
    """
    properties: dict[str, Any] = {
        "user_id": {"type": "string", "description": "用户 ID"},
        "document_id": {"type": "string", "description": "文档 ID"},
        "query": {"type": "string", "description": "搜索关键词或问题"},
    }
    description = _SEARCH_DOCUMENT_DESCRIPTION
    if web_search:
        properties[WEB_SEARCH_ARGUMENT] = {
            "type": "boolean",
            "description": (
                "可选，默认 false。仅在文档证据明显不足、问题涉及最新信息、或用户明确要求联网时设为 true："
                "并行做一次联网搜索，与文档检索结果按名次融合；网页结果的 chunk_id 以 web: 开头，"
                "正文第一行是来源 URL。每次运行最多联网一次；联网后本次运行不能再写入学情画像。"
            ),
        }
        description += _WEB_DESCRIPTION_SUFFIX
    return Tool(
        name="search_document",
        description=description,
        parameters_schema={
            "type": "object",
            "properties": properties,
            "required": ["user_id", "document_id", "query"],
        },
        handler=_search_document,
        # 检索：embed + ChromaDB + BM25，应该快。给 20s 应付偶发慢
        metadata=ToolMetadata(
            timeout_sec=SEARCH_DOCUMENT_TIMEOUT_SEC,
            max_retries=SEARCH_DOCUMENT_MAX_RETRIES,
            base_delay=SEARCH_DOCUMENT_BASE_DELAY,
            effect_mode=EffectMode.READ_ONLY,
            owner_argument="user_id",
            taint_gated_argument=WEB_SEARCH_ARGUMENT if web_search else None,
        ),
    )


def without_web_search_option(schema: dict) -> dict:
    """Return an OpenAI tool schema with include_web removed (no-op when absent)."""
    function = schema.get("function", {})
    properties = function.get("parameters", {}).get("properties", {})
    if function.get("name") != "search_document" or WEB_SEARCH_ARGUMENT not in properties:
        return schema
    stripped = copy.deepcopy(schema)
    del stripped["function"]["parameters"]["properties"][WEB_SEARCH_ARGUMENT]
    stripped["function"]["description"] = _SEARCH_DOCUMENT_DESCRIPTION
    return stripped


def _register_all() -> None:
    """模块加载时注册所有工具。幂等（registry 重复注册会 warn 但不出错）。"""
    tool_registry.register(search_document_tool(web_search=AGENT_WEB_SEARCH_ACTIVE))

    tool_registry.register(Tool(
        name="generate_quiz",
        description=(
            "根据文档内容生成测验题目。topic 可选；用户未指定主题时直接覆盖"
            "文档综合内容，不要先调用 search_document 来补造 topic。"
        ),
        parameters_schema={
            "type": "object",
            "properties": {
                "user_id": {"type": "string", "description": "用户 ID"},
                "document_id": {"type": "string", "description": "文档 ID"},
                "topic": {
                    "type": "string",
                    "description": "可选的出题主题；省略时覆盖文档综合内容",
                    "default": "",
                },
                "count": {"type": "integer", "description": "题目数量", "default": 3},
                "difficulty": {
                    "type": "string",
                    "enum": ["easy", "medium", "hard"],
                    "description": "难度等级",
                    "default": "medium",
                },
                "type": {
                    "type": "string",
                    "enum": ["choice", "true_false", "short_answer"],
                    "description": "题型",
                    "default": "choice",
                },
            },
            "required": ["user_id", "document_id"],
        },
        handler=_generate_quiz,
        # 生成涉及 LLM thinking + 结构化输出，慢；重试一次防止累积成本
        metadata=ToolMetadata(
            timeout_sec=60.0,
            max_retries=1,
            effect_mode=EffectMode.READ_ONLY,
            owner_argument="user_id",
        ),
    ))

    tool_registry.register(Tool(
        name="get_user_profile",
        description=(
            "获取当前会话用户的学习画像：总体/指定文档掌握度、薄弱知识点、历史会话数。"
            "只能读取当前用户，禁止指定或访问其他用户。"
        ),
        parameters_schema={
            "type": "object",
            "properties": {
                "user_id": {"type": "string", "description": "用户 ID"},
                "document_id": {
                    "type": "string",
                    "description": "可选文档 ID；提供时优先返回该文档的 mastery",
                },
            },
            "required": ["user_id"],
        },
        handler=_get_user_profile,
        # 首次读取可能迁移多个 legacy bank；部分迁移后的失败不满足安全重试条件。
        metadata=ToolMetadata(
            timeout_sec=5.0,
            max_retries=0,
            effect_mode=EffectMode.UNKNOWN,
            owner_argument="user_id",
            contract_version="profile_projection_v2",
        ),
    ))

    tool_registry.register(Tool(
        name="get_learning_path",
        description="为用户生成基于文档内容的多阶段学习路径规划",
        parameters_schema={
            "type": "object",
            "properties": {
                "user_id": {"type": "string", "description": "用户 ID"},
                "document_id": {"type": "string", "description": "文档 ID"},
            },
            "required": ["user_id", "document_id"],
        },
        handler=_get_learning_path,
        # 全文 LLM 规划，最慢
        metadata=ToolMetadata(
            timeout_sec=90.0,
            max_retries=1,
            effect_mode=EffectMode.READ_ONLY,
            owner_argument="user_id",
        ),
    ))

    tool_registry.register(Tool(
        name="grade_answer",
        description=(
            "批改单道复习题的用户答案，返回 score/feedback/knowledge_gap。"
            "这是无模型 key 可运行的轻量 deterministic 批改工具；完整会话批改走 grader_agent。"
        ),
        parameters_schema={
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "题目文本；数学表达式和字段值必须保持为一个原子参数",
                },
                "answer": {"type": "string", "description": "用户答案"},
                "correct_answer": {"type": "string", "description": "参考答案"},
                "evidence": {"type": "string", "description": "检索证据或课程材料片段", "default": ""},
                "explanation": {"type": "string", "description": "参考解析", "default": ""},
                "question_type": {
                    "type": "string",
                    "enum": ["choice", "true_false", "short_answer"],
                    "description": "题型",
                    "default": "short_answer",
                },
            },
            "required": ["question", "answer", "correct_answer"],
        },
        handler=_grade_answer,
        metadata=ToolMetadata(
            timeout_sec=5.0,
            max_retries=0,
            effect_mode=EffectMode.READ_ONLY,
        ),
    ))

    tool_registry.register(Tool(
        name="update_learning_profile",
        description=(
            "把单题批改结果写回当前会话用户的学习画像 memory bank，更新 mastery "
            "和 weak_points。只能写当前用户；同一批改结果在一次运行中最多写入一次。"
        ),
        parameters_schema={
            "type": "object",
            "properties": {
                "user_id": {"type": "string", "description": "用户 ID"},
                "document_id": {"type": "string", "description": "文档 ID 或课程材料 ID"},
                "grade_result": {
                    "type": "object",
                    "description": "grade_answer 返回的结果对象",
                    "additionalProperties": True,
                },
            },
            "required": ["user_id", "document_id", "grade_result"],
        },
        handler=_update_learning_profile,
        # EMA 写入不是幂等操作；提交后的超时无法判断是否已生效，禁止自动重放。
        metadata=ToolMetadata(
            timeout_sec=5.0,
            max_retries=0,
            effect_mode=EffectMode.NON_IDEMPOTENT,
            owner_argument="user_id",
            dedupe_within_run=True,
            dedupe_normalizer=_normalize_profile_update_event,
            dedupe_normalizer_id="update_learning_profile_event_v1",
            argument_bindings=(
                ToolArgumentBinding(
                    source_tool="grade_answer",
                    source_path="$",
                    target_argument="grade_result",
                ),
            ),
            contract_version="profile_projection_v2",
        ),
    ))

    tool_registry.register(Tool(
        name="plan_next_step",
        description=(
            "根据最近结果给出下一步复习建议；已有画像时可以结合，但不要为了填写"
            "可选 profile 单独调用 get_user_profile。服务器会补齐已产生的可信工具结果。"
        ),
        parameters_schema={
            "type": "object",
            "properties": {
                "profile": {
                    "type": "object",
                    "description": "可选的用户画像对象，可来自 get_user_profile 或 update_learning_profile",
                    "additionalProperties": True,
                    "default": {},
                },
                "last_result": {
                    "type": "object",
                    "description": "最近一次 grade_answer 或 update_learning_profile 的结果",
                    "additionalProperties": True,
                },
            },
            "required": ["last_result"],
        },
        handler=_plan_next_step,
        metadata=ToolMetadata(
            timeout_sec=5.0,
            max_retries=0,
            effect_mode=EffectMode.READ_ONLY,
            argument_bindings=(
                ToolArgumentBinding(
                    source_tool="update_learning_profile",
                    source_path="$",
                    target_argument="profile",
                ),
                ToolArgumentBinding(
                    source_tool="get_user_profile",
                    source_path="$",
                    target_argument="profile",
                ),
                ToolArgumentBinding(
                    source_tool="grade_answer",
                    source_path="$",
                    target_argument="last_result",
                ),
                ToolArgumentBinding(
                    source_tool="get_user_profile",
                    source_path="mastery",
                    target_argument="last_result.score",
                ),
            ),
            contract_version="profile_projection_v2",
        ),
    ))


_register_all()


def _navigation_metadata() -> ToolMetadata:
    return ToolMetadata(
        timeout_sec=20.0,
        max_retries=1,
        effect_mode=EffectMode.READ_ONLY,
        owner_argument="user_id",
    )


def _read_context_tool(*, by_chunk_index: bool) -> Tool:
    """read_document_context; with the outline on it also accepts a chunk_index anchor."""
    properties = {
        "user_id": {"type": "string", "description": "用户 ID"},
        "document_id": {"type": "string", "description": "文档 ID"},
        "chunk_id": {"type": "string", "description": "已返回的某个 chunk_id"},
        "before": {
            "type": "integer", "minimum": 0, "maximum": MAX_CONTEXT_NEIGHBOURS,
            "description": "向前读取几个片段，默认 1",
        },
        "after": {
            "type": "integer", "minimum": 0, "maximum": MAX_CONTEXT_NEIGHBOURS,
            "description": "向后读取几个片段，默认 1",
        },
    }
    description = (
        "读取文档中某个片段及其前后相邻片段（按文档顺序）。search_document 命中的片段"
        "缺少上下文时使用，例如片段只有列表或结论，而标题、前提在前一页。chunk_id 必须"
        "来自本文档已返回的 chunk_ids；返回的 chunk_ids 同样可以引用。"
    )
    required = ["user_id", "document_id", "chunk_id"]
    if by_chunk_index:
        properties["chunk_index"] = {
            "type": "integer", "minimum": 0,
            "description": "片段序号，来自 get_document_outline；与 chunk_id 二选一",
        }
        description += (
            "也可以改用 chunk_index（来自 get_document_outline 的目录）指定从哪个片段读起，"
            "按节通读时每次向后移动。同时给出两者时以 chunk_id 为准。"
        )
        required = ["user_id", "document_id"]
    return Tool(
        name="read_document_context",
        description=description,
        parameters_schema={"type": "object", "properties": properties, "required": required},
        handler=_read_document_context_by_index if by_chunk_index else _read_document_context,
        metadata=_navigation_metadata(),
    )


def register_document_navigation_tools() -> None:
    """Register the document navigation tools (idempotent).

    They return the same citable payload as search_document. On by default:
    DOCUMENT_NAVIGATION_TOOLS_ENABLED=false keeps them out at startup.
    """
    if tool_registry.get("read_document_context") is None:
        tool_registry.register(_read_context_tool(by_chunk_index=False))
    if tool_registry.get("find_in_document") is not None:
        return
    tool_registry.register(Tool(
        name="find_in_document",
        description=(
            "在文档中按字面精确查找：返回同时包含全部关键词的片段（最多 5 个，按文档顺序）"
            "和总匹配数。适合查找原文里的专有名词、代码标识符、函数名、编号、符号；"
            "不做语义匹配，忽略空白和大小写。返回的 chunk_ids 可以引用。"
        ),
        parameters_schema={
            "type": "object",
            "properties": {
                "user_id": {"type": "string", "description": "用户 ID"},
                "document_id": {"type": "string", "description": "文档 ID"},
                "keywords": {
                    "type": "array",
                    "items": {"type": "string", "maxLength": MAX_FIND_KEYWORD_CHARS},
                    "minItems": 1,
                    "maxItems": MAX_FIND_KEYWORDS,
                    "description": "要在原文中逐字出现的关键词，片段须包含全部关键词",
                },
            },
            "required": ["user_id", "document_id", "keywords"],
        },
        handler=_find_in_document,
        metadata=_navigation_metadata(),
    ))


def register_document_outline_tool() -> None:
    """Register get_document_outline next to the navigation tools (idempotent).

    The outline points at chunk positions, so read_document_context is replaced by
    the variant that also accepts a chunk_index.
    """
    if any(tool_registry.get(name) is None for name in DOCUMENT_NAVIGATION_TOOLS):
        raise RuntimeError("the outline tool needs the document navigation tools")
    read_tool = tool_registry.get("read_document_context")
    if "chunk_index" not in read_tool.parameters_schema.get("properties", {}):
        # Overwrite in place so the tool order the model sees stays the same.
        tool_registry.register(_read_context_tool(by_chunk_index=True))
    if tool_registry.get(DOCUMENT_OUTLINE_TOOL) is not None:
        return
    tool_registry.register(Tool(
        name=DOCUMENT_OUTLINE_TOOL,
        description=(
            "查看文档的章节目录：每行是「标题｜页码范围｜chunk_index」，按文档顺序排列。"
            "需要了解文档结构、通读某一节，或不确定内容在哪一部分时使用；之后用 "
            "read_document_context 的 chunk_index 读取对应片段。目录由每页首行或标题行自动"
            "生成，可能不完整；目录条目本身不能引用，引用要用读取到的片段。"
        ),
        parameters_schema={
            "type": "object",
            "properties": {
                "user_id": {"type": "string", "description": "用户 ID"},
                "document_id": {"type": "string", "description": "文档 ID"},
                "start_section": {
                    "type": "integer", "minimum": 0,
                    "description": "目录较长时从第几个条目继续（next_start_section），默认 0",
                },
            },
            "required": ["user_id", "document_id"],
        },
        handler=_get_document_outline,
        metadata=_navigation_metadata(),
    ))


DOCUMENT_NAVIGATION_TOOLS_ACTIVE = document_navigation_tools_enabled()
DOCUMENT_OUTLINE_TOOL_ACTIVE = (
    DOCUMENT_NAVIGATION_TOOLS_ACTIVE and document_outline_tool_enabled()
)
if DOCUMENT_NAVIGATION_TOOLS_ACTIVE:
    register_document_navigation_tools()
if DOCUMENT_OUTLINE_TOOL_ACTIVE:
    register_document_outline_tool()
elif document_outline_tool_enabled():
    logger.warning(
        "[tools] DOCUMENT_OUTLINE_TOOL_ENABLED needs the document navigation tools, "
        "but DOCUMENT_NAVIGATION_TOOLS_ENABLED turns them off; the outline tool is not registered"
    )


# ═══════════════════════════════════════════════════════════════════════════
# 3. 兼容接口
# ═══════════════════════════════════════════════════════════════════════════

# 保留 TOOL_DEFINITIONS import 兼容快照。
# standalone agent 与带收据的 Chat 可用 get_tool_definitions() 动态发现全量工具；
# 无收据 Chat 仅使用严格只读快照，interrupt-capable 节点则使用下面的
# replay-safe schema + allowlist 双重约束。
TOOL_DEFINITIONS = [
    without_web_search_option(schema) for schema in tool_registry.get_openai_schemas()
]


def get_tool_definitions(*, web_search: bool = False) -> list[dict]:
    """Return current OpenAI tool schemas from the live registry.

    include_web is offered only when the caller asks for it (Autonomous, in a
    run without taint); every other caller gets search_document as it was.
    With AGENT_WEB_SEARCH_ENABLED off there is nothing to strip either way.
    """
    schemas = tool_registry.get_openai_schemas()
    if web_search:
        return schemas
    return [without_web_search_option(schema) for schema in schemas]


def allowed_tool_names() -> set[str]:
    """业务工具白名单的单一数据源，从 registry 派生，不在各端点硬编码。

    增删业务工具只改注册块，chat 与 autonomous 的白名单自动同步。
    控制工具（finalize / ask_user）不在 registry，由 autonomous 端点自行处理。
    """
    return set(tool_registry.list_tools())


def get_read_only_tool_capabilities() -> tuple[list[dict], set[str]]:
    """Return one consistent schema/name snapshot of strictly read-only tools.

    This is narrower than ``replay_safe_tool_names``: an idempotent tool is
    safe only when the same arguments are replayed, while a receipt-less HTTP
    retry may ask the model to generate different arguments.
    """
    tools = []
    for name in tool_registry.list_tools():
        tool = tool_registry.get(name)
        if tool is not None and tool.metadata.effect_mode is EffectMode.READ_ONLY:
            tools.append(tool)
    return (
        [without_web_search_option(tool.to_openai_schema()) for tool in tools],
        {tool.name for tool in tools},
    )


def replay_safe_tool_names() -> set[str]:
    """Return tools safe to re-run when an interrupt-capable node restarts."""
    safe_modes = {EffectMode.READ_ONLY, EffectMode.IDEMPOTENT}
    return {
        name
        for name in tool_registry.list_tools()
        if (tool := tool_registry.get(name))
        and tool.metadata.effect_mode in safe_modes
    }


def get_replay_safe_tool_definitions() -> list[dict]:
    """Return schemas for tools whose declared effects are replay-safe."""
    safe_names = replay_safe_tool_names()
    return [
        without_web_search_option(tool.to_openai_schema())
        for name in tool_registry.list_tools()
        if name in safe_names
        and (tool := tool_registry.get(name)) is not None
    ]


async def dispatch_tool(
    name: str,
    arguments: dict,
    *,
    run_id: Optional[str] = None,
    user_id: Optional[str] = None,
    idempotency_key: Optional[str] = None,
    idempotency_lease=None,
    on_before_handler: Callable[[], Awaitable[None]] | None = None,
    allowed_gated_arguments: frozenset[str] = frozenset(),
    execution_context: object | None = None,
) -> str:
    """根据 tool_call 名字调用工具，返回 JSON 字符串。

    可选 run_id / user_id 用于 audit 关联，省略时按无关联标识执行。
    """
    logger.info("[tools] dispatch tool=%s arg_count=%d", name, len(arguments))
    extra: dict[str, Any] = {}
    if allowed_gated_arguments:
        extra["allowed_gated_arguments"] = allowed_gated_arguments
    if execution_context is not None:
        extra["execution_context"] = execution_context
    return await tool_registry.invoke(
        name,
        arguments,
        run_id=run_id,
        user_id=user_id,
        idempotency_key=idempotency_key,
        idempotency_lease=idempotency_lease,
        on_before_handler=on_before_handler,
        **extra,
    )
