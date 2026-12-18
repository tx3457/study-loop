"""Regression tests for Memory v2 Remediation Batch R7 (Issue 14: Read/Scan Cost)."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import uuid
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from langgraph.store.memory import InMemoryStore

import routers.chat as chat_router
import services.compression as comp
import services.memory as memory
import services.memory_persist as memory_persist
from services.chat_history import (
    PREFIX_CHAIN_DIGEST_PREFIX,
    ChatHistoryConflictError,
    ChatHistoryStore,
    ChatSummaryCheckpoint,
    advance_prefix_chain_digest,
    chat_request_digest,
    compute_raw_prefix_digest,
)


class _ManualClock:
    def __init__(self, start: float = 1_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _TurnReadStats:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.turn_queries = 0
        self.turn_rows = 0
        self.turn_bytes = 0


class _CountingCursor:
    def __init__(self, inner: sqlite3.Cursor, stats: _TurnReadStats, track_turns: bool) -> None:
        self._inner = inner
        self._stats = stats
        self._track_turns = track_turns

    def _record_row(self, row) -> None:
        if not self._track_turns or row is None:
            return
        self._stats.turn_rows += 1
        for col in row:
            if isinstance(col, str):
                self._stats.turn_bytes += len(col.encode("utf-8"))

    def fetchone(self):
        row = self._inner.fetchone()
        self._record_row(row)
        return row

    def fetchall(self):
        rows = self._inner.fetchall()
        for row in rows:
            self._record_row(row)
        return rows

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


class _CountingSQLiteConn:
    def __init__(self, inner: sqlite3.Connection, stats: _TurnReadStats) -> None:
        self._inner = inner
        self._stats = stats

    def execute(self, sql: str, parameters=()):
        sql_lower = sql.lower()
        track_turns = (
            "from studyloop_chat_turns" in sql_lower
            and "select count(" not in sql_lower
        )
        if track_turns:
            self._stats.turn_queries += 1
        cur = self._inner.execute(sql, parameters) if parameters else self._inner.execute(sql)
        return _CountingCursor(cur, self._stats, track_turns)

    def close(self) -> None:
        self._inner.close()

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


def _attach_turn_counter(store: ChatHistoryStore) -> _TurnReadStats:
    stats = _TurnReadStats()
    orig_connect = store._connect

    def counting_connect():
        return _CountingSQLiteConn(orig_connect(), stats)

    store._connect = counting_connect  # type: ignore[method-assign]
    return stats


def _parsed_summary_response(summary: str, key_points: list[str]):
    parsed = comp.CompressionResult(summary=summary, key_points=key_points)
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(parsed=parsed),
            )
        ],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=40, total_tokens=140),
    )


async def _commit_turns(
    store: ChatHistoryStore,
    subject: str,
    conversation_id: str,
    count: int,
    *,
    payload_repeat: int = 1,
) -> None:
    for idx in range(1, count + 1):
        user_msg = f"U{idx}:" + ("问题正文" * payload_repeat)
        asst_msg = f"A{idx}:" + ("回答正文" * payload_repeat)
        digest = chat_request_digest(subject, conversation_id, user_msg)
        dec = await store.claim_turn(subject, conversation_id, f"req-{idx:04d}", digest)
        assert dec.claim is not None
        await store.complete_turn(dec.claim, user_msg, asst_msg)


class _ToolEventCountingStoreProxy:
    def __init__(self, inner: InMemoryStore) -> None:
        self._inner = inner
        self.reset_counters()

    def reset_counters(self) -> None:
        self.tool_event_searches: list[dict | None] = []
        self.tool_event_rows_returned = 0
        self.tool_event_bytes_returned = 0

    def get(self, namespace, key, *args, **kwargs):
        return self._inner.get(namespace, key, *args, **kwargs)

    def put(self, namespace, key, value, *args, **kwargs):
        return self._inner.put(namespace, key, value, *args, **kwargs)

    def delete(self, namespace, key, *args, **kwargs):
        return self._inner.delete(namespace, key, *args, **kwargs)

    def search(self, namespace, *args, **kwargs):
        rows = self._inner.search(namespace, *args, **kwargs)
        if len(namespace) >= 3 and namespace[2] == memory.TOOL_GRADE_EVENTS_BANK:
            self.tool_event_searches.append(kwargs.get("filter"))
            self.tool_event_rows_returned += len(rows)
            for item in rows:
                self.tool_event_bytes_returned += len(
                    json.dumps(item.value, ensure_ascii=False).encode("utf-8")
                )
        return rows

    def list_namespaces(self, *args, **kwargs):
        return self._inner.list_namespaces(*args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


# ── Chat History: Tail-only reads & O(1) anchored checkpoint CAS ──


def test_chat_model_view_reads_only_uncovered_tail_rows_and_bytes_after_checkpoint(tmp_path):
    async def scenario():
        clock = _ManualClock()
        store = ChatHistoryStore(
            sqlite_path=str(tmp_path / "chat_tail.sqlite3"),
            lease_seconds=30.0,
            clock=clock,
        )
        await _commit_turns(store, "alice", "conv-tail", 20, payload_repeat=25)
        raw = await store.read_raw("alice", "conv-tail", after_turn=0, limit=200)
        assert len(raw.turns) == 20
        total_turn_bytes = sum(
            len(t.user_message.encode("utf-8")) + len(t.assistant_message.encode("utf-8"))
            for t in raw.turns
        )

        chain_digest_17 = advance_prefix_chain_digest(None, raw.turns[:17])
        assert chain_digest_17.startswith(PREFIX_CHAIN_DIGEST_PREFIX)

        stats = _attach_turn_counter(store)

        # Saving a chain-anchored checkpoint validates against the anchor table (0 turn rows read).
        saved = await store.put_summary_checkpoint(
            subject="alice",
            conversation_id="conv-tail",
            expected_raw_revision=20,
            expected_checkpoint_revision=0,
            covered_through_turn=17,
            raw_prefix_digest=chain_digest_17,
            checkpoint=ChatSummaryCheckpoint(
                checkpoint_revision=1,
                raw_revision=20,
                covered_through_turn=17,
                raw_prefix_digest=chain_digest_17,
                summary="前17轮摘要",
                key_points=("要点A",),
                rule_version=comp.COMPRESSION_RULE_VERSION,
                model_id="m-struct",
            ),
        )
        assert saved is True
        assert stats.turn_rows == 0
        assert stats.turn_bytes == 0

        # Hot read_model_view MUST read ONLY the 3 uncovered tail turns (18..20), NOT all 20!
        stats.reset()
        view = await store.read_model_view("alice", "conv-tail")
        assert view.corrupt_checkpoint_ignored is False
        assert view.covered_through_turn == 17
        assert [t.turn_index for t in view.uncovered_turns] == [18, 19, 20]
        assert view.messages[0]["role"] == "user"
        assert "前17轮摘要" in view.messages[0]["content"]
        assert stats.turn_rows == 3
        assert stats.turn_bytes < total_turn_bytes // 3

        # CAS and raw-evidence checks remain strictly enforced.
        chain_digest_19 = advance_prefix_chain_digest(chain_digest_17, raw.turns[17:19])
        bad_raw_rev = await store.put_summary_checkpoint(
            subject="alice",
            conversation_id="conv-tail",
            expected_raw_revision=99,
            expected_checkpoint_revision=1,
            covered_through_turn=19,
            raw_prefix_digest=chain_digest_19,
            checkpoint=ChatSummaryCheckpoint(
                checkpoint_revision=2,
                raw_revision=20,
                covered_through_turn=19,
                raw_prefix_digest=chain_digest_19,
                summary="错版本摘要",
                key_points=(),
                rule_version=comp.COMPRESSION_RULE_VERSION,
            ),
        )
        assert bad_raw_rev is False

        tampered = await store.put_summary_checkpoint(
            subject="alice",
            conversation_id="conv-tail",
            expected_raw_revision=20,
            expected_checkpoint_revision=1,
            covered_through_turn=19,
            raw_prefix_digest=f"{PREFIX_CHAIN_DIGEST_PREFIX}{'0' * 64}",
            checkpoint=ChatSummaryCheckpoint(
                checkpoint_revision=2,
                raw_revision=20,
                covered_through_turn=19,
                raw_prefix_digest=f"{PREFIX_CHAIN_DIGEST_PREFIX}{'0' * 64}",
                summary="伪造摘要",
                key_points=(),
                rule_version=comp.COMPRESSION_RULE_VERSION,
            ),
        )
        assert tampered is False

    asyncio.run(scenario())


def test_chat_corrupt_checkpoint_and_legacy_db_safely_fallback_to_raw_turns(tmp_path):
    async def scenario():
        db_path = str(tmp_path / "chat_fallback.sqlite3")
        store = ChatHistoryStore(sqlite_path=db_path, lease_seconds=30.0, clock=_ManualClock())
        await _commit_turns(store, "alice", "conv-corrupt", 6)
        raw = await store.read_raw("alice", "conv-corrupt")
        digest_4 = advance_prefix_chain_digest(None, raw.turns[:4])

        ok = await store.put_summary_checkpoint(
            subject="alice",
            conversation_id="conv-corrupt",
            expected_raw_revision=6,
            expected_checkpoint_revision=0,
            covered_through_turn=4,
            raw_prefix_digest=digest_4,
            checkpoint=ChatSummaryCheckpoint(
                checkpoint_revision=1,
                raw_revision=6,
                covered_through_turn=4,
                raw_prefix_digest=digest_4,
                summary="前四轮摘要",
                key_points=("要点1",),
                rule_version=comp.COMPRESSION_RULE_VERSION,
            ),
        )
        assert ok is True

        # 1. Corrupt checkpoint digest -> safely ignores checkpoint and falls back to all raw turns.
        conn = sqlite3.connect(db_path)
        try:
            conn.execute(
                "UPDATE studyloop_chat_summary_checkpoints "
                "SET raw_prefix_digest = 'chain_v1:deadbeef' "
                "WHERE subject = 'alice' AND conversation_id = 'conv-corrupt'"
            )
            conn.commit()
        finally:
            conn.close()

        corrupt_view = await store.read_model_view("alice", "conv-corrupt")
        assert corrupt_view.corrupt_checkpoint_ignored is True
        assert corrupt_view.checkpoint is None
        assert corrupt_view.covered_through_turn == 0
        assert [t.turn_index for t in corrupt_view.uncovered_turns] == [1, 2, 3, 4, 5, 6]
        assert len(corrupt_view.messages) == 12

        # 2. Simulate pre-R7 legacy DB: no anchor rows, legacy JSON-array raw_prefix_digest.
        legacy_digest_4 = compute_raw_prefix_digest(raw.turns[:4])
        conn = sqlite3.connect(db_path)
        try:
            conn.execute(
                "DELETE FROM studyloop_chat_turn_anchors "
                "WHERE subject = 'alice' AND conversation_id = 'conv-corrupt'"
            )
            conn.execute(
                "UPDATE studyloop_chat_summary_checkpoints "
                "SET raw_prefix_digest = ? "
                "WHERE subject = 'alice' AND conversation_id = 'conv-corrupt'",
                (legacy_digest_4,),
            )
            conn.commit()
        finally:
            conn.close()

        legacy_valid_view = await store.read_model_view("alice", "conv-corrupt")
        assert legacy_valid_view.corrupt_checkpoint_ignored is False
        assert legacy_valid_view.covered_through_turn == 4
        assert [t.turn_index for t in legacy_valid_view.uncovered_turns] == [5, 6]

        # Corrupt legacy checkpoint without anchors -> also falls back to full raw turns.
        conn = sqlite3.connect(db_path)
        try:
            conn.execute(
                "UPDATE studyloop_chat_summary_checkpoints "
                "SET raw_prefix_digest = 'corrupted-legacy' "
                "WHERE subject = 'alice' AND conversation_id = 'conv-corrupt'"
            )
            conn.commit()
        finally:
            conn.close()

        legacy_corrupt_view = await store.read_model_view("alice", "conv-corrupt")
        assert legacy_corrupt_view.corrupt_checkpoint_ignored is True
        assert legacy_corrupt_view.covered_through_turn == 0
        assert len(legacy_corrupt_view.uncovered_turns) == 6

    asyncio.run(scenario())


def test_rolling_summary_router_reads_only_delta_turns_and_merges_verified_prior(tmp_path):
    async def scenario():
        store = ChatHistoryStore(
            sqlite_path=str(tmp_path / "chat_rolling.sqlite3"),
            lease_seconds=30.0,
            clock=_ManualClock(),
        )
        await _commit_turns(store, "alice", "conv-roll", 14, payload_repeat=10)
        raw = await store.read_raw("alice", "conv-roll")
        digest_6 = advance_prefix_chain_digest(None, raw.turns[:6])
        prior_cp = ChatSummaryCheckpoint(
            checkpoint_revision=1,
            raw_revision=14,
            covered_through_turn=6,
            raw_prefix_digest=digest_6,
            summary="已校验的前六轮摘要",
            key_points=("前六轮要点",),
            rule_version=comp.COMPRESSION_RULE_VERSION,
            model_id="m-struct",
        )
        assert await store.put_summary_checkpoint(
            subject="alice",
            conversation_id="conv-roll",
            expected_raw_revision=14,
            expected_checkpoint_revision=0,
            covered_through_turn=6,
            raw_prefix_digest=digest_6,
            checkpoint=prior_cp,
        )

        stats = _attach_turn_counter(store)
        captured_prompts: list[str] = []

        async def fake_parse(messages, response_format, **kwargs):
            captured_prompts.append(messages[1]["content"])
            return _parsed_summary_response("合并至第11轮的滚动摘要", ["新要点1"])

        with (
            patch.object(chat_router, "chat_history_store", store),
            patch.object(comp, "llm_parse", side_effect=fake_parse),
        ):
            saved = await chat_router._maintain_summary_checkpoint(
                subject="alice",
                conversation_id="conv-roll",
                expected_raw_revision=14,
                expected_checkpoint_revision=1,
                prior_checkpoint=prior_cp,
                keep_recent_turns=3,
            )

        assert saved is True
        # Standalone maintenance read ONLY delta turns 7..11 (5 rows), NOT turns 1..6 or 12..14!
        assert stats.turn_rows == 5
        assert len(captured_prompts) == 1
        prompt = captured_prompts[0]
        assert "已校验的前六轮摘要" in prompt
        assert "U7:" in prompt
        assert "U11:" in prompt
        assert "U1:" not in prompt
        assert "U6:" not in prompt
        assert "U12:" not in prompt

        # Subsequent model view reads ONLY the 3 remaining tail turns (12..14).
        stats.reset()
        view = await store.read_model_view("alice", "conv-roll")
        assert view.corrupt_checkpoint_ignored is False
        assert view.covered_through_turn == 11
        assert view.raw_prefix_digest == advance_prefix_chain_digest(digest_6, raw.turns[6:11])
        assert [t.turn_index for t in view.uncovered_turns] == [12, 13, 14]
        assert stats.turn_rows == 3

    asyncio.run(scenario())


def test_expired_lease_rejection_writes_no_turn_or_anchor(tmp_path):
    async def scenario():
        db_path = str(tmp_path / "chat_r4_reuse.sqlite3")
        clock = _ManualClock(100.0)
        store = ChatHistoryStore(sqlite_path=db_path, lease_seconds=30.0, clock=clock)
        digest = chat_request_digest("alice", "conv-exp", "hello")
        dec = await store.claim_turn("alice", "conv-exp", "req-exp-r7", digest)
        assert dec.claim is not None

        clock.advance(30.0)
        with pytest.raises(ChatHistoryConflictError) as exc_info:
            await store.complete_turn(dec.claim, "hello", "late reply")
        assert exc_info.value.code == "lease_expired"

        conn = sqlite3.connect(db_path)
        try:
            turn_count = conn.execute("SELECT COUNT(*) FROM studyloop_chat_turns").fetchone()[0]
            anchor_count = conn.execute(
                "SELECT COUNT(*) FROM studyloop_chat_turn_anchors"
            ).fetchone()[0]
        finally:
            conn.close()
        assert turn_count == 0
        assert anchor_count == 0

    asyncio.run(scenario())


# ── Memory: Tool Grade Event pending repair uses storage-level filter ──


def test_tool_grade_event_repair_uses_pending_filter_and_preserves_legacy_records(tmp_path):
    async def scenario():
        uid = f"r7_tge_{uuid.uuid4().hex[:8]}"
        doc_id = "calc.pdf"
        inner = InMemoryStore()
        proxy = _ToolEventCountingStoreProxy(inner)
        snap_path = str(tmp_path / "memory_snapshot.json")

        async def persist_snapshot_separately():
            # Measure the repair query separately from a local whole-store checkpoint.
            with patch.object(memory, "store", inner):
                return await memory_persist.persist_snapshot(snap_path)

        ns = memory._bank_ns(uid, memory.TOOL_GRADE_EVENTS_BANK)
        # Seed 39 completed v2 events + 1 legacy v1 completed event (without payload_digest_version).
        for idx in range(39):
            eid = f"tge_done_{idx:03d}"
            inner.put(
                ns,
                eid,
                {
                    "event_id": eid,
                    "user_id": uid,
                    "document_id": doc_id,
                    "logical_session_id": f"s_{idx}",
                    "grade_call_id": f"c_{idx}",
                    "score": 0.8,
                    "gaps": [],
                    "grade_digest": "a" * 64,
                    "payload_digest_version": 2,
                    "payload_digest": "b" * 64,
                    "observed_at": f"2026-12-01T00:{idx:02d}:00",
                    "status": "complete",
                    "response": {"event_id": eid, "score": 0.8},
                },
            )
        legacy_done_id = "tge_legacy_done"
        legacy_done_record = {
            "event_id": legacy_done_id,
            "user_id": uid,
            "document_id": doc_id,
            "score": 0.9,
            "gaps": [],
            "grade_digest": "c" * 64,
            "payload_digest": "d" * 64,
            "observed_at": "2026-11-01T00:00:00",
            "status": "complete",
            "response": {"event_id": legacy_done_id, "score": 0.9},
        }
        inner.put(ns, legacy_done_id, dict(legacy_done_record))

        # Seed 1 pending event to be repaired.
        pending_id = "tge_pending_001"
        inner.put(
            ns,
            pending_id,
            {
                "event_id": pending_id,
                "user_id": uid,
                "document_id": doc_id,
                "logical_session_id": "s_pending",
                "grade_call_id": "c_pending",
                "score": 0.4,
                "gaps": ["链式法则"],
                "grade_digest": "e" * 64,
                "payload_digest_version": 2,
                "payload_digest": "f" * 64,
                "observed_at": "2026-12-10T10:00:00",
                "status": "pending",
                "response": None,
            },
        )

        with (
            patch.object(memory, "store", proxy),
            patch.object(memory_persist, "snapshot_path", return_value=snap_path),
        ):
            proxy.reset_counters()
            await memory.commit_tool_grade_event(
                user_id=uid,
                document_id=doc_id,
                score=1.0,
                gaps=[],
                event_id="tge_new_001",
                grade_digest="1" * 64,
                observed_at="2026-12-18T10:00:00",
                logical_session_id="s_new_1",
                grade_call_id="c_new_1",
                persist_fn=persist_snapshot_separately,
            )
            assert proxy.tool_event_searches == [{"status": "pending"}]
            assert proxy.tool_event_rows_returned == 1

            # Pending event was repaired and its gap recorded.
            repaired_item = inner.get(ns, pending_id)
            assert repaired_item is not None
            assert repaired_item.value["status"] == "complete"
            weak_points = await memory.get_weak_points(uid, doc_id)
            assert "链式法则" in weak_points
            assert await memory.get_mastery(uid, doc_id) > 0.0

            # Subsequent commit with 0 pending events scans 0 rows and 0 bytes!
            proxy.reset_counters()
            await memory.commit_tool_grade_event(
                user_id=uid,
                document_id=doc_id,
                score=0.9,
                gaps=[],
                event_id="tge_new_002",
                grade_digest="2" * 64,
                observed_at="2026-12-18T10:05:00",
                logical_session_id="s_new_2",
                grade_call_id="c_new_2",
                persist_fn=persist_snapshot_separately,
            )
            assert proxy.tool_event_searches == [{"status": "pending"}]
            assert proxy.tool_event_rows_returned == 0
            assert proxy.tool_event_bytes_returned == 0

            # Legacy completed record remains intact.
            legacy_after = inner.get(ns, legacy_done_id)
            assert legacy_after is not None
            assert legacy_after.value == legacy_done_record
            assert (tmp_path / "memory_snapshot.json").is_file()

    asyncio.run(scenario())
