"""碎片练习：把一份材料预先做成题卡，再按间隔重复安排每次要做的几题。

为什么单独做一条链路，而不是复用 /session：

  - /session 在"开始"那一刻才调用模型出题，要等十几秒，碎片时间等不起。这里把出题
    挪到后台提前做，取题时不调用模型。
  - 手机网络不稳，随时会被打断。每一次作答单独落盘，没有"做完一组才提交"这一步，
    做两题就放下手机也不丢进度。
  - 复习调度落在题卡上：同一道题答错了，明天再出现。它和 services/srs.py 里按知识点
    名称的调度互不干扰，算法复用同一个 sm2_update。

存储沿用学习记忆的 bank：题卡正文一题一条（practice_cards，写入后不再修改）；调度、
每日统计和备题进度放在一个小的状态块里（practice_state），每次作答只改写这一块。

题卡按材料的片段顺序生成，所以一副题卡从头到尾覆盖整份材料，而不是只围绕某个
检索词。材料被删除后题卡不再出现；同名材料重新上传会得到一副新的题卡。
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import uuid
import weakref
from datetime import date, datetime, timedelta, timezone

from openai import APIConnectionError, APIStatusError

from models.quiz import Question
from services import memory as learner_memory
from services.memory import (
    append_bank_event,
    append_error,
    delete_bank_events,
    get_bank_events,
    mutate_bank_state,
    persist_memory_snapshot,
    read_bank_state,
    resolve_error,
)
from services.provider_config import ProviderConfigurationError
from services.rag import generate_question_from_chunks
from services.retry import RetryExhausted
from services.session import answers_match
from services.srs import sm2_update
from services.vectorstore import get_all_document, get_document_chunks

logger = logging.getLogger(__name__)

STATE_BANK = "practice_state"
CARD_BANK = "practice_cards"
_ERROR_BANK = "error_log"

# 每次出题读几个连续片段、出几道题。两个片段约 1000 字，出三道题：密度再低，一节
# 内容里的要点会漏掉大半；再高，题目开始互相重复。
WINDOW_CHUNKS = 2
QUESTIONS_PER_WINDOW = 3
# 一次后台生成处理几个窗口，这几个窗口并发出题。小批量让第一批题半分钟左右就能用，
# 也不会一次烧掉整份材料。
BUILD_BATCH_WINDOWS = 3
# 一副题卡一张都还没有时，最多再往后多试几个窗口（开头可能是封面、目录等出不了题的内容）。
MAX_EMPTY_WINDOWS = 12
# 窗口文字太少（例如只有页眉）就跳过，不调用模型。
MIN_WINDOW_CHARS = 80
# 同一个窗口因为模型服务的问题连续失败这么多次后就跳过它，不让一段内容卡死整份材料。
MAX_WINDOW_FAILURES = 3
# 材料从列表里消失后，它的题卡和复习进度先保留这么多天再清理：存储卷挂错之类的
# 事故不应该立刻抹掉学习记录。同名材料重新上传（内容换了）则立即作废。
RETIRED_GRACE_DAYS = 30
# 某份材料的新题少于这个数，取题时顺手在后台续出下一批。
TOPUP_THRESHOLD = 8
# 复习间隔达到这个天数算"已掌握"，只用于展示。
MASTERED_INTERVAL_DAYS = 21

MAX_QUESTION_CHARS = 600
MAX_OPTION_CHARS = 240
MAX_EXPLANATION_CHARS = 1200
MAX_SOURCE_CHARS = 800
_MAX_APPLIED_REVIEWS = 500
# 最近生效的"答错"作答。重发时据此判断要不要把错题本补齐。
_MAX_WRONG_REVIEWS = 200
# 待补偿的"答对解决错题"记录上限，与 applied 保持同一量级。
_MAX_PENDING_RESOLVES = _MAX_APPLIED_REVIEWS
# 离线作答最晚隔多少天送达仍算在作答当天；更早的按送达当天算。
MAX_LATE_REVIEW_DAYS = 30
_MAX_DAYS_KEPT = 120
_DEFAULT_EF = 2.5
_QUALITY_CORRECT = 4
_QUALITY_WRONG = 2

BUILD_FAILED_MESSAGE = "题卡生成失败，请稍后重试"
NO_CARDS_MESSAGE = "这份材料没有生成出可用的题目，可以重试"
NO_CARDS_YET_MESSAGE = "材料前面这部分没有出成题，点重试会接着往后出"

_TRUE_WORDS = frozenset({"正确", "对", "是", "true", "t", "yes", "√"})
_FALSE_WORDS = frozenset({"错误", "错", "否", "false", "f", "no", "×"})
_TRUE_FALSE_OPTIONS = ["正确", "错误"]


class PracticeDocumentNotFoundError(LookupError):
    """请求的材料不存在（或已删除）。"""


class PracticeCardNotFoundError(LookupError):
    """作答指向的题卡不存在，或它所属的题卡已经作废。"""


class PracticeInvalidChoiceError(ValueError):
    """作答选的不是这张题卡上的任何一个选项。"""


class PracticeStorageError(RuntimeError):
    """作答没有完整落盘。客户端应当用同一个 review_id 重发。"""


def _daily_goal() -> int:
    raw = os.getenv("PRACTICE_DAILY_GOAL", "").strip()
    try:
        value = int(raw)
    except ValueError:
        return 10
    return value if 1 <= value <= 200 else 10


# ── 日期 ────────────────────────────────────────────────────────────────────
def resolve_today(local_date: str | None, *, allow_past_days: int = 1) -> date:
    """学习者所在地的"今天"。

    到期和连续天数应该按学习者的日期算，而服务器（容器里通常是 UTC）的日期在
    北京时间早上八点才翻页。客户端报上来的日期最多只能比服务器早 allow_past_days
    天、晚一天，手机时钟错乱不会把复习安排推到很远的将来。

    作答上报允许更早的日期：离线时答的题可能隔几天才送达，应该算在作答的那一天。
    过去的日期只会让卡片更早到期，不会让它消失。
    """
    server_today = date.today()
    if not local_date:
        return server_today
    try:
        claimed = date.fromisoformat(local_date)
    except ValueError:
        return server_today
    offset = (claimed - server_today).days
    if offset > 1 or offset < -max(1, allow_past_days):
        return server_today
    return claimed


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ── 状态块 ──────────────────────────────────────────────────────────────────
def _normalize_state(state: dict | None) -> dict:
    """补齐状态块的各个字段；类型不对的字段按空值重建，不让一处损坏拖垮整页。"""
    normalized = dict(state) if isinstance(state, dict) else {}
    for key, empty in (
        ("cards", dict),
        ("decks", dict),
        ("days", dict),
        ("applied", list),
        ("wrong_applied", list),
        ("wrong_review_cards", dict),
        ("pending_resolves", dict),
    ):
        if not isinstance(normalized.get(key), empty):
            normalized[key] = empty()
    normalized.setdefault("version", 1)
    if not isinstance(normalized.get("last_document_id"), str):
        normalized["last_document_id"] = None
    return normalized


async def _read_state(user_id: str) -> dict:
    return _normalize_state(await read_bank_state(user_id, STATE_BANK))


def _new_entry(document_id: str, order: int, question_hash: str) -> dict:
    return {
        "doc": document_id,
        "order": order,
        "hash": question_hash,
        "n": 0,
        "ef": _DEFAULT_EF,
        "interval": 0,
        "due": None,
        "last": None,
        "seen": 0,
        "lapses": 0,
        "open_error": None,
    }


def _is_due(entry: dict, today: date) -> bool:
    due = entry.get("due")
    return bool(entry.get("seen")) and isinstance(due, str) and due <= today.isoformat()


def _is_new(entry: dict) -> bool:
    return not entry.get("seen")


def _deck_is_stale(state: dict, document_id: str, documents: dict[str, str]) -> bool:
    """同名材料被删除后重新上传：旧题卡对应的是旧内容，不能再出现。"""
    built_from = (state["decks"].get(document_id) or {}).get("collection")
    current = documents.get(document_id)
    return bool(built_from) and bool(current) and built_from != current


def _live_cards(state: dict, documents: dict[str, str]) -> dict[str, dict]:
    """当前仍然有效的题卡：材料还在，且题卡不是从旧版本材料生成的。"""
    stale = {doc for doc in documents if _deck_is_stale(state, doc, documents)}
    return {
        card_id: entry
        for card_id, entry in state["cards"].items()
        if isinstance(entry, dict)
        and entry.get("doc") in documents
        and entry.get("doc") not in stale
    }


def _practised(days: dict, day: date) -> bool:
    record = days.get(day.isoformat())
    return isinstance(record, dict) and int(record.get("answered") or 0) > 0


def _streak_days(days: dict, today: date) -> int:
    """连续学习天数。今天还没学时从昨天往前数，这样早上打开不会看到 0。"""
    cursor = today if _practised(days, today) else today - timedelta(days=1)
    streak = 0
    while _practised(days, cursor):
        streak += 1
        cursor -= timedelta(days=1)
    return streak


def _prune_days(days: dict, today: date) -> None:
    """丢掉太久以前的每日记录，但不动当前这段连续学习：否则连续天数会被截断。"""
    if len(days) <= _MAX_DAYS_KEPT:
        return
    run_start = today - timedelta(days=_streak_days(days, today))
    horizon = today - timedelta(days=_MAX_DAYS_KEPT)
    keep_from = min(run_start, horizon).isoformat()
    for day in [key for key in days if key < keep_from]:
        del days[day]


def _today_progress(state: dict, today: date) -> dict:
    record = state["days"].get(today.isoformat())
    record = record if isinstance(record, dict) else {}
    return {
        "answered": int(record.get("answered") or 0),
        "correct": int(record.get("correct") or 0),
        "daily_goal": _daily_goal(),
        "streak_days": _streak_days(state["days"], today),
    }


# ── 材料列表 ────────────────────────────────────────────────────────────────
async def list_documents(user_id: str) -> dict[str, str]:
    """当前可见的材料：{document_id: 版本标记}，顺序与文档页一致。

    版本标记是底层 collection 的 id，每次入库都会换一个，用来识别"同名重新上传"。
    """
    collections = await get_all_document(owner_id=user_id)
    documents: dict[str, str] = {}
    for collection in collections:
        metadata = collection.metadata if isinstance(collection.metadata, dict) else {}
        document_id = (
            metadata.get("source_document_id")
            or metadata.get("source_filename")
            or collection.name
        )
        documents[str(document_id)] = str(getattr(collection, "id", "") or "")
    return documents


# ── 作废题卡的清理 ──────────────────────────────────────────────────────────
def _retirement_changes(state: dict, documents: dict[str, str], server_today: date) -> dict:
    """对照当前材料列表，算出状态块里要清理什么；没有要做的返回空 dict。

    - 同名材料换了版本：旧题卡对应旧内容，立即清掉。
    - 材料不见了：先记下消失的日期，过了保留期才清；期间它的题卡不出现、不接受作答，
      材料原样回来（例如存储卷重新挂好）则一切照旧。
    """
    purge = {doc for doc in documents if _deck_is_stale(state, doc, documents)}
    mark: set[str] = set()
    clear: set[str] = set()
    cutoff = (server_today - timedelta(days=RETIRED_GRACE_DAYS)).isoformat()
    referenced = set(state["decks"])
    malformed = False
    for entry in state["cards"].values():
        if isinstance(entry, dict) and isinstance(entry.get("doc"), str):
            referenced.add(entry["doc"])
        else:
            malformed = True
    for doc in referenced:
        deck = state["decks"].get(doc)
        missing_since = deck.get("missing_since") if isinstance(deck, dict) else None
        if doc in documents:
            if missing_since:
                clear.add(doc)
        elif not isinstance(missing_since, str):
            mark.add(doc)
        elif missing_since <= cutoff:
            purge.add(doc)
    if not (purge or mark or clear or malformed):
        return {}
    return {"purge": purge, "mark": mark, "clear": clear}


async def _reconcile(user_id: str, documents: dict[str, str]) -> dict:
    """读出状态块，顺手清理已作废的题卡。绝大多数时候只是一次读取。"""
    state = await _read_state(user_id)
    server_today = date.today()
    if not _retirement_changes(state, documents, server_today):
        return state

    def mutator(current: dict | None) -> tuple[dict, list[str]]:
        updated = _normalize_state(current)
        changes = _retirement_changes(updated, documents, server_today)
        if not changes:
            return updated, []
        purge = changes["purge"]
        gone = [
            card_id
            for card_id, entry in updated["cards"].items()
            if not isinstance(entry, dict)
            or not isinstance(entry.get("doc"), str)
            or entry["doc"] in purge
        ]
        for card_id in gone:
            del updated["cards"][card_id]
        if gone:
            gone_set = set(gone)
            for rev_id in [
                key
                for key, item in updated["pending_resolves"].items()
                if not isinstance(item, dict) or item.get("card_id") in gone_set
            ]:
                updated["pending_resolves"].pop(rev_id, None)
        for doc in purge:
            if doc in documents:
                # 这份材料练过，只是换了版本：留一个空记号，取题时据此自动为新版本备题。
                updated["decks"][doc] = {
                    "collection": documents[doc],
                    "next_chunk": 0,
                    "total_chunks": 0,
                    "updated_at": _now_iso(),
                }
            else:
                updated["decks"].pop(doc, None)
        for doc in changes["mark"]:
            deck = updated["decks"].get(doc)
            if not isinstance(deck, dict):
                deck = updated["decks"][doc] = {}
            deck["missing_since"] = server_today.isoformat()
        for doc in changes["clear"]:
            deck = updated["decks"].get(doc)
            if isinstance(deck, dict):
                deck.pop("missing_since", None)
        return updated, gone

    gone = await mutate_bank_state(user_id, STATE_BANK, mutator)
    if gone:
        try:
            await delete_bank_events(user_id, CARD_BANK, gone)
        except Exception as exc:
            # 调度已经清掉，留下的只是没人引用的正文，不影响使用。
            logger.warning(
                "retired practice cards were not deleted: error_type=%s",
                type(exc).__name__,
            )
    await persist_memory_snapshot()
    return await _read_state(user_id)


# ── 视图 ────────────────────────────────────────────────────────────────────
def _deck_view(
    user_id: str,
    state: dict,
    document_id: str,
    documents: dict[str, str],
    today: date,
) -> dict:
    stale = _deck_is_stale(state, document_id, documents)
    entries = (
        []
        if stale
        else [
            entry
            for entry in state["cards"].values()
            if isinstance(entry, dict) and entry.get("doc") == document_id
        ]
    )
    deck = {} if stale else (state["decks"].get(document_id) or {})
    stored_status = deck.get("status")
    if _is_building(user_id, document_id):
        status = "building"
    elif stored_status in ("ready", "complete", "failed"):
        status = stored_status
    else:
        status = "ready" if entries else "not_started"
    total_chunks = max(0, int(deck.get("total_chunks") or 0))
    covered = min(max(0, int(deck.get("next_chunk") or 0)), total_chunks)
    return {
        "document_id": document_id,
        "total": len(entries),
        "new": sum(1 for entry in entries if _is_new(entry)),
        "due": sum(1 for entry in entries if _is_due(entry, today)),
        "mastered": sum(
            1
            for entry in entries
            if entry.get("seen") and int(entry.get("interval") or 0) >= MASTERED_INTERVAL_DAYS
        ),
        "build": {
            "status": status,
            "covered_chunks": covered,
            "total_chunks": total_chunks,
            "error": (deck.get("error") or BUILD_FAILED_MESSAGE) if status == "failed" else None,
        },
    }


def _suggest_document(
    state: dict,
    live: dict[str, dict],
    documents: dict[str, str],
    today: date,
) -> str | None:
    """下一组新题从哪份材料出：优先上次练的那份，其次按文档页顺序找有新题的。"""
    with_new = {entry["doc"] for entry in live.values() if _is_new(entry)}
    last = state.get("last_document_id")
    if last in with_new:
        return last
    for document_id in documents:
        if document_id in with_new:
            return document_id
    with_due = {entry["doc"] for entry in live.values() if _is_due(entry, today)}
    if last in documents and (last in with_due or not with_due):
        return last
    for document_id in documents:
        if document_id in with_due:
            return document_id
    return next(iter(documents), None)


async def today_summary(user_id: str, local_date: str | None = None) -> dict:
    today = resolve_today(local_date)
    documents = await list_documents(user_id)
    state = await _reconcile(user_id, documents)
    live = _live_cards(state, documents)
    progress = _today_progress(state, today)
    return {
        "date": today.isoformat(),
        "due_count": sum(1 for entry in live.values() if _is_due(entry, today)),
        "new_count": sum(1 for entry in live.values() if _is_new(entry)),
        "answered_today": progress["answered"],
        "correct_today": progress["correct"],
        "daily_goal": progress["daily_goal"],
        "streak_days": progress["streak_days"],
        "last_practice": max(
            (day for day, entry in state["days"].items()
             if isinstance(day, str) and isinstance(entry, dict) and entry.get("answered")),
            default="",
        ),
        "suggested_document_id": _suggest_document(state, live, documents, today),
        "decks": [
            _deck_view(user_id, state, document_id, documents, today)
            for document_id in documents
        ],
    }


# ── 题卡生成 ────────────────────────────────────────────────────────────────
_build_tasks: dict[tuple[str, str], asyncio.Task] = {}


def _is_building(user_id: str, document_id: str) -> bool:
    task = _build_tasks.get((user_id, document_id))
    return task is not None and not task.done()


def _forget_build(key: tuple[str, str], task: asyncio.Task) -> None:
    if _build_tasks.get(key) is task:
        del _build_tasks[key]


def schedule_build(user_id: str, document_id: str, version: str) -> bool:
    """在后台生成下一批题卡。同一份材料同时只跑一个任务；已在跑则返回 False。"""
    key = (user_id, document_id)
    if _is_building(user_id, document_id):
        return False
    task = asyncio.create_task(
        _run_build(user_id, document_id, version),
        name="practice-deck-build",
    )
    _build_tasks[key] = task
    task.add_done_callback(lambda finished: _forget_build(key, finished))
    return True


async def cancel_practice_builds() -> None:
    """进程退出前取消还在跑的生成任务。已经落盘的题卡不受影响，下次会接着出。"""
    tasks = [task for task in _build_tasks.values() if not task.done()]
    for task in tasks:
        task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
    _build_tasks.clear()


async def _run_build(user_id: str, document_id: str, version: str) -> None:
    try:
        await build_deck_batch(user_id, document_id, version)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        # 后台任务没有请求可以回错，失败原因写进题卡状态，由界面显示并允许重试。
        logger.warning(
            "practice deck build failed: error_type=%s",
            type(exc).__name__,
        )
        try:
            await _mark_build_failed(
                user_id, document_id, BUILD_FAILED_MESSAGE, count_window=True
            )
        except Exception as mark_error:
            logger.error(
                "practice deck failure state was not recorded: error_type=%s",
                type(mark_error).__name__,
            )


async def _mark_build_failed(
    user_id: str,
    document_id: str,
    message: str,
    *,
    count_window: bool = False,
    persist: bool = True,
) -> None:
    """把失败写进题卡状态。count_window：这次是在 next_chunk 那个窗口上被中止的。"""

    def mutator(current: dict | None) -> tuple[dict, None]:
        state = _normalize_state(current)
        deck = state["decks"].setdefault(document_id, {})
        deck.update(status="failed", error=message, updated_at=_now_iso())
        if count_window:
            # 已经落盘的进度就是失败窗口的起点：它前面的窗口都提交过了。
            failed_at = int(deck.get("next_chunk") or 0)
            repeated = deck.get("fail_at") == failed_at
            deck["fail_count"] = int(deck.get("fail_count") or 0) + 1 if repeated else 1
            deck["fail_at"] = failed_at
        return state, None

    await mutate_bank_state(user_id, STATE_BANK, mutator)
    if persist:
        await persist_memory_snapshot()


def _question_hash(text: str) -> str:
    normalized = "".join(text.split()).casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def _true_false_index(answer: str) -> int | None:
    normalized = "".join(str(answer).split()).casefold().rstrip("。.")
    if normalized in _TRUE_WORDS:
        return 0
    if normalized in _FALSE_WORDS:
        return 1
    return None


_OPTION_LABEL = re.compile(r"^[(（]?([A-Za-z])[)）.．、:：]\s*(.+)$", re.DOTALL)


def _strip_option_labels(options: list[str]) -> list[str]:
    """去掉模型自带的 "A." "B、" 前缀，界面按位置统一标 A/B/C/D。

    只有每一项都带着与位置一致的字母时才去，顺序不变，所以解析里说的"选项 C"
    仍然指同一项。去掉后出现空项或重复项就保持原样。
    """
    bodies = []
    for index, option in enumerate(options):
        match = _OPTION_LABEL.match(option)
        if match is None or match.group(1).upper() != chr(ord("A") + index):
            return options
        bodies.append(match.group(2).strip())
    if any(not body for body in bodies) or len(set(bodies)) != len(bodies):
        return options
    return bodies


def _choice_answer_index(text: str, options: list[str], answer: str) -> int | None:
    """答案对应第几个选项。复用答题链路的判定，恰好匹配一个选项才算数。"""
    probe = Question(
        question=text,
        options=options,
        answer=answer,
        explanation="",
        source="",
        type="choice",
    )
    matches = [index for index, option in enumerate(options) if answers_match(probe, option)]
    return matches[0] if len(matches) == 1 else None


def card_from_question(
    question: Question,
    question_type: str,
    document_id: str,
    *,
    order: int,
    page_number: int | None,
) -> dict | None:
    """把模型出的一道题变成题卡；格式不合格（答案对不上选项等）返回 None。

    题卡要在手机上一屏显示、点一下判对错，所以这里比答题链路更严格：不合格的题
    直接丢掉，而不是让整批失败。
    """
    text = (question.question or "").strip()
    answer = (question.answer or "").strip()
    if not text or not answer or len(text) > MAX_QUESTION_CHARS:
        return None

    if question_type == "true_false":
        options = list(_TRUE_FALSE_OPTIONS)
        answer_index = _true_false_index(answer)
    else:
        options = [str(option).strip() for option in (question.options or [])]
        options = [option for option in options if option]
        if not 2 <= len(options) <= 6 or len(set(options)) != len(options):
            return None
        if any(len(option) > MAX_OPTION_CHARS for option in options):
            return None
        answer_index = _choice_answer_index(text, options, answer)
        options = _strip_option_labels(options)
    if answer_index is None:
        return None

    return {
        "card_id": f"pc_{uuid.uuid4().hex[:24]}",
        "document_id": document_id,
        "type": "true_false" if question_type == "true_false" else "choice",
        "question": text,
        "options": options,
        "answer_index": answer_index,
        "explanation": (question.explanation or "").strip()[:MAX_EXPLANATION_CHARS],
        "source": (question.source or "").strip()[:MAX_SOURCE_CHARS],
        "page_number": page_number,
        "order": order,
        "hash": _question_hash(text),
        "created_at": _now_iso(),
    }


_generation_gates: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _generation_gate() -> asyncio.Semaphore:
    """所有材料的出题请求共用一个并发上限：连着给几份材料备题，也不会一下子撞上
    模型服务的限流。按事件循环各建一个，测试里每个用例有自己的循环。"""
    loop = asyncio.get_running_loop()
    gate = _generation_gates.get(loop)
    if gate is None:
        gate = _generation_gates[loop] = asyncio.Semaphore(BUILD_BATCH_WINDOWS)
    return gate


def _should_retry_generation(error: Exception) -> bool:
    """这次出题失败是模型服务的问题（稍后重试可能成功），还是这段内容本身出不了题。

    服务不可用、超时、限流、鉴权或配置不对：中止这一批，保留进度等重试。
    其余的——内容被服务商拦下、模型拒答、输出不成格式——换个时间再试也一样，
    调用方会跳过这个窗口继续往后。
    """
    if isinstance(
        error,
        (RetryExhausted, TimeoutError, ProviderConfigurationError, APIConnectionError),
    ):
        return True
    if isinstance(error, APIStatusError):
        return error.status_code in (401, 403, 404, 408, 409, 429) or error.status_code >= 500
    return False


def _window_question_type(window_number: int) -> str:
    # 每三个窗口出一组判断题，其余是选择题：以选择题为主，判断题调剂节奏。
    return "true_false" if window_number % 3 == 2 else "choice"


async def _generate_window_cards(
    document_id: str,
    window: list[dict],
    window_number: int,
) -> list[dict] | None:
    """为一个窗口出题。返回 None 表示这段内容出不了题、已跳过。"""
    texts = [
        row["text"]
        for row in window
        if isinstance(row.get("text"), str) and row["text"].strip()
    ]
    if sum(len(text) for text in texts) < MIN_WINDOW_CHARS:
        return []
    question_type = _window_question_type(window_number)
    try:
        async with _generation_gate():
            quiz = await generate_question_from_chunks(
                texts,
                QUESTIONS_PER_WINDOW,
                "medium",
                question_type,
            )
    except Exception as error:
        if _should_retry_generation(error):
            raise
        logger.warning(
            "practice window skipped, its content cannot be turned into cards: error_type=%s",
            type(error).__name__,
        )
        return None
    questions = getattr(quiz, "questions", None)
    if not isinstance(questions, list):
        return []
    page_number = next(
        (row["page_number"] for row in window if isinstance(row.get("page_number"), int)),
        None,
    )
    first_chunk = int(window[0]["chunk_index"])
    cards = []
    for position, question in enumerate(questions):
        if not isinstance(question, Question):
            continue
        card = card_from_question(
            question,
            question_type,
            document_id,
            order=first_chunk * 100 + position,
            page_number=page_number,
        )
        if card is not None:
            cards.append(card)
    return cards


async def _reset_stale_deck(user_id: str, document_id: str, version: str) -> int:
    """材料换了版本就丢掉旧题卡；返回接下来要处理的片段位置。"""

    def mutator(current: dict | None) -> tuple[dict, int]:
        state = _normalize_state(current)
        deck = state["decks"].get(document_id) or {}
        built_from = deck.get("collection")
        if built_from and version and built_from != version:
            removed_cards = {
                card_id
                for card_id, entry in state["cards"].items()
                if isinstance(entry, dict) and entry.get("doc") == document_id
            }
            state["cards"] = {
                card_id: entry
                for card_id, entry in state["cards"].items()
                if card_id not in removed_cards
            }
            if removed_cards:
                for rev_id in [
                    key
                    for key, item in state["pending_resolves"].items()
                    if not isinstance(item, dict) or item.get("card_id") in removed_cards
                ]:
                    state["pending_resolves"].pop(rev_id, None)
            state["decks"].pop(document_id, None)
            return state, 0
        return state, max(0, int(deck.get("next_chunk") or 0))

    return await mutate_bank_state(user_id, STATE_BANK, mutator)


async def _commit_window(
    user_id: str,
    document_id: str,
    version: str,
    cards: list[dict] | None,
    next_chunk: int,
    total_chunks: int,
) -> tuple[int, int]:
    """写入一个窗口的题卡并推进进度；返回（本次新增数，这份材料的题卡总数）。

    cards 为 None 表示这个窗口被跳过了（内容出不了题，或反复失败）。
    """
    skipped = cards is None
    state = await _read_state(user_id)
    known = {
        entry.get("hash")
        for entry in state["cards"].values()
        if isinstance(entry, dict) and entry.get("doc") == document_id
    }
    fresh = []
    for card in cards or []:
        if card["hash"] in known:
            continue
        known.add(card["hash"])
        fresh.append(card)

    # 先写题卡正文，再登记调度：中途失败只会留下没被引用的正文，不会出现
    # "调度里有、正文读不到"的题卡。
    for card in fresh:
        await append_bank_event(user_id, CARD_BANK, card["card_id"], card)

    def mutator(current: dict | None) -> tuple[dict, tuple[int, int]]:
        state = _normalize_state(current)
        for card in fresh:
            state["cards"][card["card_id"]] = _new_entry(
                document_id, card["order"], card["hash"]
            )
        deck = state["decks"].setdefault(document_id, {})
        deck.update(
            status="complete" if next_chunk >= total_chunks else "ready",
            next_chunk=next_chunk,
            total_chunks=total_chunks,
            collection=version,
            error=None,
            updated_at=_now_iso(),
        )
        # 进度往前走了，之前记下的"卡在哪个窗口"不再适用。
        deck.pop("fail_at", None)
        deck.pop("fail_count", None)
        if skipped:
            deck["skipped_windows"] = int(deck.get("skipped_windows") or 0) + 1
        deck_total = sum(
            1
            for entry in state["cards"].values()
            if isinstance(entry, dict) and entry.get("doc") == document_id
        )
        return state, (len(fresh), deck_total)

    return await mutate_bank_state(user_id, STATE_BANK, mutator)


async def build_deck_batch(
    user_id: str,
    document_id: str,
    version: str = "",
    *,
    windows: int = BUILD_BATCH_WINDOWS,
) -> int:
    """从上次停下的位置往后生成一批题卡，返回新增题卡数。

    一批里的几个窗口并发出题，再按材料顺序逐个落盘。某个窗口因为模型服务的问题
    失败时，它前面的窗口已经落盘，下次从失败的那个窗口重试；同一个窗口连续失败
    MAX_WINDOW_FAILURES 次后跳过它，后面的内容照常出题。
    """
    chunks = await get_document_chunks(document_id, owner_id=user_id)
    total_chunks = len(chunks)
    next_chunk = min(await _reset_stale_deck(user_id, document_id, version), total_chunks)

    created = 0
    deck_total = 0
    processed = 0
    committed = False
    if next_chunk < total_chunks and await _window_is_stuck(user_id, document_id, next_chunk):
        next_chunk = min(next_chunk + WINDOW_CHUNKS, total_chunks)
        _, deck_total = await _commit_window(
            user_id, document_id, version, None, next_chunk, total_chunks
        )
        committed = True
    while next_chunk < total_chunks:
        if processed >= windows and (deck_total > 0 or processed >= MAX_EMPTY_WINDOWS):
            break
        starts = list(range(next_chunk, total_chunks, WINDOW_CHUNKS))[:max(1, windows)]
        batch = [chunks[start:start + WINDOW_CHUNKS] for start in starts]
        results = await asyncio.gather(
            *(
                _generate_window_cards(document_id, window, start // WINDOW_CHUNKS)
                for start, window in zip(starts, batch)
            ),
            return_exceptions=True,
        )
        for window, result in zip(batch, results):
            if isinstance(result, BaseException):
                # 包括窗口自己被取消的情况：照原样抛出，不当成出题结果去落盘。
                raise result
            next_chunk += len(window)
            added, deck_total = await _commit_window(
                user_id, document_id, version, result, next_chunk, total_chunks
            )
            committed = True
            created += added
            processed += 1

    if not committed:
        # 没有可处理的片段（空材料，或已经全部出完）：只同步一次进度。
        _, deck_total = await _commit_window(
            user_id, document_id, version, [], next_chunk, total_chunks
        )
    if deck_total == 0:
        await _mark_build_failed(
            user_id,
            document_id,
            NO_CARDS_MESSAGE if next_chunk >= total_chunks else NO_CARDS_YET_MESSAGE,
            persist=False,
        )
    await persist_memory_snapshot()
    return created


async def _window_is_stuck(user_id: str, document_id: str, next_chunk: int) -> bool:
    deck = (await _read_state(user_id))["decks"].get(document_id) or {}
    return (
        deck.get("fail_at") == next_chunk
        and int(deck.get("fail_count") or 0) >= MAX_WINDOW_FAILURES
    )


async def request_build(user_id: str, document_id: str, local_date: str | None = None) -> dict:
    """界面上的"生成题卡 / 重试"：启动后台生成并返回这份材料当前的题卡状态。"""
    today = resolve_today(local_date)
    documents = await list_documents(user_id)
    if document_id not in documents:
        raise PracticeDocumentNotFoundError(document_id)

    def mutator(current: dict | None) -> tuple[dict, bool]:
        state = _normalize_state(current)
        deck = state["decks"].get(document_id) or {}
        has_cards = any(
            isinstance(entry, dict) and entry.get("doc") == document_id
            for entry in state["cards"].values()
        )
        exhausted = int(deck.get("next_chunk") or 0) >= int(deck.get("total_chunks") or 0) > 0
        if not has_cards and exhausted:
            # 整份材料走过一遍却一张卡都没有：重试要从头再来，否则无事可做。
            deck.update(next_chunk=0, status="ready", error=None, updated_at=_now_iso())
            deck.pop("fail_at", None)
            deck.pop("fail_count", None)
            state["decks"][document_id] = deck
        finished = deck.get("status") == "complete" and has_cards
        return state, finished

    await _reconcile(user_id, documents)
    finished = await mutate_bank_state(user_id, STATE_BANK, mutator)
    if not finished:
        schedule_build(user_id, document_id, documents[document_id])
    state = await _read_state(user_id)
    return _deck_view(user_id, state, document_id, documents, today)


# ── 取题 ────────────────────────────────────────────────────────────────────
def _card_view(card: dict, entry: dict, kind: str) -> dict | None:
    options = card.get("options")
    answer_index = card.get("answer_index")
    if (
        not isinstance(options, list)
        or not isinstance(answer_index, int)
        or not 0 <= answer_index < len(options)
        or not isinstance(card.get("question"), str)
    ):
        return None
    return {
        "card_id": card["card_id"],
        "document_id": card["document_id"],
        "type": "true_false" if card.get("type") == "true_false" else "choice",
        "question": card["question"],
        "options": [str(option) for option in options],
        "answer_index": answer_index,
        "explanation": str(card.get("explanation") or ""),
        "source": str(card.get("source") or ""),
        "page_number": card.get("page_number") if isinstance(card.get("page_number"), int) else None,
        "kind": kind,
        "streak": max(0, int(entry.get("n") or 0)),
    }


async def start_session(
    user_id: str,
    *,
    count: int = 5,
    document_id: str | None = None,
    local_date: str | None = None,
) -> dict:
    """取一组题卡：到期复习在前，不够再补新题。不等模型，立即返回。

    取题本身不改变任何复习安排，所以可以随便预取、重复取；只有作答才落盘。
    它会做的两件事都不影响排期：记住新题来自哪份材料；某份已经在练的材料新题
    快用完时，在后台续出下一批（这一步会调用模型）。
    """
    today = resolve_today(local_date)
    documents = await list_documents(user_id)
    if document_id is not None and document_id not in documents:
        raise PracticeDocumentNotFoundError(document_id)

    state = await _reconcile(user_id, documents)
    live = _live_cards(state, documents)
    scoped = {
        card_id: entry
        for card_id, entry in live.items()
        if document_id is None or entry.get("doc") == document_id
    }

    def order_key(card_id: str) -> tuple:
        return (int(scoped[card_id].get("order") or 0), card_id)

    due = sorted(
        (card_id for card_id, entry in scoped.items() if _is_due(entry, today)),
        key=lambda card_id: (scoped[card_id]["due"], *order_key(card_id)),
    )
    new_document = document_id or _suggest_document(state, live, documents, today)
    new = sorted(
        (
            card_id
            for card_id, entry in scoped.items()
            if _is_new(entry) and entry.get("doc") == new_document
        ),
        key=order_key,
    )

    # 复习优先。但积压很多时如果一道新题都不给，学习者永远学不到后面的内容，
    # 所以一组不少于 5 题时留一题给新内容。
    reserve_new = 1 if (count >= 5 and new and len(due) >= count) else 0
    picked_due = due[:count - reserve_new]
    picked_new = new[:count - len(picked_due)]
    picked = [(card_id, "review") for card_id in picked_due] + [
        (card_id, "new") for card_id in picked_new
    ]

    contents = await get_bank_events(user_id, CARD_BANK, [card_id for card_id, _ in picked])
    cards = []
    for card_id, kind in picked:
        card = contents.get(card_id)
        view = _card_view(card, scoped[card_id], kind) if isinstance(card, dict) else None
        if view is not None:
            cards.append(view)

    all_new = sum(1 for entry in scoped.values() if _is_new(entry))

    # 新题快用完就在后台续出下一批。只续已经开始练的材料：从没生成过题卡的材料要由
    # 学习者自己点"生成题卡"（或上传时触发），不在取题时悄悄花模型费用。
    deck = (state["decks"].get(new_document) or {}) if new_document is not None else {}
    if deck and not _is_building(user_id, new_document):
        new_left = len(new) - len(picked_new)
        if deck.get("status") not in ("complete", "failed") and new_left < TOPUP_THRESHOLD:
            schedule_build(user_id, new_document, documents[new_document])

    if new_document is not None and picked_new and state.get("last_document_id") != new_document:
        def remember(current: dict | None) -> tuple[dict, None]:
            updated = _normalize_state(current)
            updated["last_document_id"] = new_document
            return updated, None

        await mutate_bank_state(user_id, STATE_BANK, remember)

    return {
        "session_id": f"ps_{uuid.uuid4().hex[:16]}",
        "date": today.isoformat(),
        "cards": cards,
        "remaining_due": len(due) - len(picked_due),
        "remaining_new": all_new - len(picked_new),
        "deck": (
            _deck_view(user_id, state, new_document, documents, today)
            if new_document is not None
            else None
        ),
    }


# ── 作答 ────────────────────────────────────────────────────────────────────
def _apply_review(entry: dict, correct: bool, today: date) -> None:
    updated = sm2_update(entry, _QUALITY_CORRECT if correct else _QUALITY_WRONG)
    entry.update(updated)
    entry["due"] = (today + timedelta(days=updated["interval"])).isoformat()
    entry["last"] = today.isoformat()


def _pending_resolve_for_review(
    state: dict,
    review_id: str,
    card_id: str,
) -> dict | None:
    item = state["pending_resolves"].get(review_id)
    if not isinstance(item, dict) or item.get("card_id") != card_id:
        return None
    error_id = item.get("error_id")
    if not isinstance(error_id, str) or not error_id:
        return None
    marker = item.get("marker")
    return {
        "review_id": review_id,
        "card_id": card_id,
        "error_id": error_id,
        "marker": marker if isinstance(marker, str) and marker else review_id,
    }


def _card_pending_resolve_error_ids(state: dict, card_id: str) -> set[str]:
    return {
        item["error_id"]
        for item in state["pending_resolves"].values()
        if isinstance(item, dict)
        and item.get("card_id") == card_id
        and isinstance(item.get("error_id"), str)
        and item["error_id"]
    }


async def record_review(
    user_id: str,
    *,
    review_id: str,
    card_id: str,
    selected_index: int,
    session_id: str | None = None,
    retry: bool = False,
    local_date: str | None = None,
) -> dict:
    """记录一次作答并更新这张卡的复习安排。

    同一个 review_id 重发不会重复计分。只有新题和已到期的题才推进排期：还没到期
    又做到同一张卡时，答对不会把间隔继续拉长（否则它会提前"毕业"），答错则重置。
    迟到的作答（离线时答的、之后才送达）算在作答当天；如果这张卡在那之后已经又
    复习过，迟到的这次不再改动它的安排。

    没有完整落盘时抛 PracticeStorageError：客户端用同一个 review_id 重发即可，
    已经落盘的部分不会重复计。
    """
    today = resolve_today(local_date, allow_past_days=MAX_LATE_REVIEW_DAYS)
    today_iso = today.isoformat()
    documents = await list_documents(user_id)
    await _reconcile(user_id, documents)
    card = (await get_bank_events(user_id, CARD_BANK, [card_id])).get(card_id)
    if not isinstance(card, dict) or not isinstance(card.get("answer_index"), int):
        raise PracticeCardNotFoundError(card_id)
    options = card.get("options") if isinstance(card.get("options"), list) else []
    if not 0 <= selected_index < len(options):
        raise PracticeInvalidChoiceError(card_id)
    answer_index = card["answer_index"]
    correct = selected_index == answer_index
    marker = session_id or review_id

    def mutator(current: dict | None) -> tuple[dict, dict | None]:
        state = _normalize_state(current)
        entry = state["cards"].get(card_id)
        if not isinstance(entry, dict) or entry.get("doc") not in documents:
            # 这张卡已经作废：材料被删除，或换了版本后旧题卡被清掉。
            return state, None

        replay = review_id in state["applied"] or review_id in state["pending_resolves"]
        if review_id not in state["applied"]:
            state["applied"].append(review_id)
            del state["applied"][:-_MAX_APPLIED_REVIEWS]

        applied = False
        last = entry.get("last") if isinstance(entry.get("last"), str) else ""
        superseded = last > today_iso
        if not replay and not retry and not superseded:
            if _is_new(entry) or _is_due(entry, today):
                _apply_review(entry, correct, today)
                entry["seen"] = int(entry.get("seen") or 0) + 1
                record = state["days"].setdefault(today_iso, {"answered": 0, "correct": 0})
                record["answered"] = int(record.get("answered") or 0) + 1
                record["correct"] = int(record.get("correct") or 0) + (1 if correct else 0)
                _prune_days(state["days"], today)
                applied = True
            elif not correct and int(entry.get("n") or 0) > 0:
                # 还没到期又做到这张卡，这次答错了：说明没记住，明天再来。
                # 不重复计入已答数——这张卡这一轮已经计过了。
                _apply_review(entry, False, today)
                applied = True
            if applied and not correct:
                entry["lapses"] = int(entry.get("lapses") or 0) + 1
                # 指针和排期一起落盘：之后错题本没写成，重发时凭它补写。
                # 若旧 open_error 已关联待解决补偿，为新错题分配独立错误 ID，
                # 防止旧重试关闭后来产生的错题。
                current_open = entry.get("open_error") or None
                if (
                    not current_open
                    or current_open in _card_pending_resolve_error_ids(state, card_id)
                ):
                    entry["open_error"] = f"practice:{card_id}:{entry['lapses']}"
                state["wrong_applied"].append(review_id)
                del state["wrong_applied"][:-_MAX_WRONG_REVIEWS]
                state["wrong_review_cards"][review_id] = card_id
                kept_wrong = set(state["wrong_applied"])
                state["wrong_review_cards"] = {
                    key: value
                    for key, value in state["wrong_review_cards"].items()
                    if key in kept_wrong
                }
            elif applied and correct and entry.get("open_error"):
                # 待解决的错误 ID、卡片与原操作关联信息随排期一起原子落盘，
                # resolve_error 失败后同 review_id 重发（含重启后）可精确补做且不串卡。
                if len(state["pending_resolves"]) >= _MAX_PENDING_RESOLVES:
                    raise PracticeStorageError("unresolved review backlog is full")
                state["pending_resolves"][review_id] = {
                    "review_id": review_id,
                    "card_id": card_id,
                    "document_id": card.get("document_id"),
                    "error_id": entry["open_error"],
                    "marker": marker,
                    "recorded_at": _now_iso(),
                }

        wrong_card = state["wrong_review_cards"].get(review_id)
        wrong_matches_card = wrong_card is None or wrong_card == card_id
        pending_resolve = (
            _pending_resolve_for_review(state, review_id, card_id)
            if correct and not retry
            else None
        )

        return state, {
            "applied": applied,
            "wrong_counted": (
                not correct
                and not retry
                and review_id in state["wrong_applied"]
                and wrong_matches_card
            ),
            "pending_resolve": pending_resolve,
            "lapses": int(entry.get("lapses") or 0),
            "open_error": entry.get("open_error") or None,
            "next_due": entry.get("due"),
            "interval_days": int(entry.get("interval") or 0) if entry.get("due") else None,
            "today": _today_progress(state, today),
        }

    outcome = await mutate_bank_state(user_id, STATE_BANK, mutator)
    if outcome is None:
        raise PracticeCardNotFoundError(card_id)

    if not retry:
        try:
            await _sync_error_log(
                user_id,
                card,
                outcome,
                correct=correct,
                selected_index=selected_index,
                marker=marker,
            )
        except Exception as exc:
            # 排期和待补偿记录已写入状态块，只差错题本同步。本地模式下尽力刷新快照，
            # 让客户端重启后用同一个 review_id 重发时也能补齐且不重复计分。
            if not learner_memory.DATABASE_URL:
                try:
                    await persist_memory_snapshot()
                except Exception:
                    pass
            logger.warning(
                "practice review could not update the wrong-question log: error_type=%s",
                type(exc).__name__,
            )
            raise PracticeStorageError("wrong-question log was not updated") from exc

    if not learner_memory.DATABASE_URL and not await persist_memory_snapshot():
        # 没有 PostgreSQL 时快照文件就是唯一的持久化；写不进去就不能告诉客户端"记下了"。
        raise PracticeStorageError("practice state was not persisted")

    return {
        "review_id": review_id,
        "card_id": card_id,
        "correct": correct,
        "answer_index": answer_index,
        "applied": outcome["applied"],
        "next_due": outcome["next_due"],
        "interval_days": outcome["interval_days"],
        "today": outcome["today"],
    }


async def _set_open_error(user_id: str, card_id: str, expected: str | None, value: str | None) -> None:
    """改写这张卡"当前未解决的错题记录"指针；期间被别的作答改过就不动。"""

    def mutator(current: dict | None) -> tuple[dict, None]:
        state = _normalize_state(current)
        entry = state["cards"].get(card_id)
        if isinstance(entry, dict) and (entry.get("open_error") or None) == expected:
            entry["open_error"] = value
        return state, None

    await mutate_bank_state(user_id, STATE_BANK, mutator)


async def _complete_pending_resolve(
    user_id: str,
    *,
    review_id: str,
    card_id: str,
    error_id: str,
) -> None:
    """按原错误 ID 条件清理题卡指针，并移除已完成的待解决补偿项。"""

    def mutator(current: dict | None) -> tuple[dict, None]:
        state = _normalize_state(current)
        entry = state["cards"].get(card_id)
        if isinstance(entry, dict) and (entry.get("open_error") or None) == error_id:
            entry["open_error"] = None
        pending = state["pending_resolves"].get(review_id)
        if (
            isinstance(pending, dict)
            and pending.get("card_id") == card_id
            and pending.get("error_id") == error_id
        ):
            state["pending_resolves"].pop(review_id, None)
        return state, None

    await mutate_bank_state(user_id, STATE_BANK, mutator)


async def _sync_error_log(
    user_id: str,
    card: dict,
    outcome: dict,
    *,
    correct: bool,
    selected_index: int,
    marker: str,
) -> None:
    """让共享的错题记录和这次作答一致。

    题卡上只存一个指针（open_error），以错题记录本身为准：
      - 答对且存在与本次 review_id/card_id 绑定的待解决补偿项：把原错误 ID 标为
        已解决，成功后按原错误 ID 条件清指针并移除待解决项；失败则重发同 review_id
        即可补做，且绝不会关闭后来产生的新错题。
      - 答错且生效（或这次生效的答错被重发）：指针指向的那条如果还不存在就写入
        （第一次写，或上次没写成）；如果已经解决——例如在错题本里重练答对过——这是
        新的一次答错，另记一条并把指针移过去；仍未解决则不重复记。
    """
    card_id = card["card_id"]
    open_id = outcome["open_error"]

    if correct:
        pending = outcome.get("pending_resolve")
        if isinstance(pending, dict):
            target_error_id = pending["error_id"]
            target_marker = pending["marker"]
            if not await resolve_error(user_id, target_error_id, target_marker):
                raise PracticeStorageError("original error resolution was not confirmed")
            await _complete_pending_resolve(
                user_id,
                review_id=pending["review_id"],
                card_id=card_id,
                error_id=target_error_id,
            )
        return
    if not outcome["wrong_counted"] or not open_id:
        return

    options = card.get("options") or []
    answer_index = card["answer_index"]
    payload = {
        "session_id": marker,
        "question_index": 0,
        "document_id": card.get("document_id"),
        "question": card.get("question", ""),
        "options": options,
        "question_type": card.get("type", "choice"),
        "user_answer": str(options[selected_index]),
        "correct_answer": str(options[answer_index]) if answer_index < len(options) else "",
        "explanation": card.get("explanation", ""),
        "knowledge_gap": str(card.get("question", ""))[:40],
        "source_error_id": None,
    }

    record = (await get_bank_events(user_id, _ERROR_BANK, [open_id])).get(open_id)
    if record is None:
        await append_error(user_id, {**payload, "error_id": open_id})
        return
    if not record.get("resolved_at"):
        return
    next_id = f"practice:{card_id}:{outcome['lapses']}"
    if next_id == open_id:
        # 这次答错对应的那条之后已经被解决了，重发不应该把它重新打开。
        return
    await append_error(user_id, {**payload, "error_id": next_id})
    await _set_open_error(user_id, card_id, open_id, next_id)
