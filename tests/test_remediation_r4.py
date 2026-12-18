"""Regression tests for Memory v2 Remediation Batch R4 (Issues 10, 11, 13)."""

from __future__ import annotations

import asyncio
import json
import uuid
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from services import context_control as cc
from services import learner_preferences as lp
from services import memory as m
from services import tools
from services.chat_history import (
    ChatHistoryConflictError,
    ChatHistoryStore,
    chat_request_digest,
)
from services.llm import llm_chat


# ── Issue 10: Final serialized tool profile payload stays within 8192 UTF-8 bytes ──


def test_profile_tool_enforces_8192_byte_budget_with_explicit_preferences():
    async def scenario():
        user_id = f"r4_size_{uuid.uuid4().hex[:8]}"
        pts = [f"{i}" + "😊" * 159 for i in range(10)]
        rows = [{"point": p, "document_id": "tmp"} for p in pts]
        prefs = {
            "language": "bilingual",
            "example_language": "typescript",
            "explanation_style": "step_by_step",
        }
        chosen_doc = None
        for i in range(2, 230):
            doc_id = "📗" * i + ".pdf"
            for row in rows:
                row["document_id"] = doc_id
            view = cc.project_learner_profile(
                {"user_id": user_id, "topic_mastery": {doc_id: 0.3}},
                user_id=user_id,
                document_id=doc_id,
                scoped_weak_points=rows,
            )
            base_size = cc.utf8_byte_len(cc.serialize_tool_json(view))
            if 8130 < base_size <= cc.PROFILE_MAX_UTF8_BYTES:
                chosen_doc = doc_id
                break

        assert chosen_doc is not None
        await m.update_mastery(user_id, chosen_doc, 0.3)
        await m.append_weak_points(user_id, pts, chosen_doc)
        await lp.update_declared_preferences(
            user_id,
            scope="global",
            document_id=None,
            expected_revision=0,
            set_preferences=prefs,
        )

        raw = await tools._get_user_profile(user_id, chosen_doc)
        assert cc.utf8_byte_len(raw) <= cc.PROFILE_MAX_UTF8_BYTES

        parsed = json.loads(raw)
        assert cc.is_valid_projected_profile_payload(parsed)
        assert parsed["truncated"] is True
        assert parsed["omitted_counts"].get("weak_points", 0) >= 1
        assert parsed["explicit_preferences"] == prefs

    asyncio.run(scenario())


def test_profile_projection_respects_budget_when_paused_and_explicit_prefs_large():
    explicit_prefs = {
        "language": "bilingual",
        "example_language": "typescript",
        "explanation_style": "step_by_step",
    }
    snapshot = dict(explicit_prefs)
    projected = cc.project_learner_profile(
        {"user_id": "r4_paused", "topic_mastery": {}, "weak_points": [], "preferences": {}},
        document_id="doc_a.pdf",
        scoped_weak_points=[],
        user_id="r4_paused",
        max_bytes=350,
        explicit_preferences=explicit_prefs,
        personalization_paused=True,
    )
    serialized = cc.serialize_tool_json(projected)
    assert cc.utf8_byte_len(serialized) <= 350
    assert explicit_prefs == snapshot
    assert projected.get("personalization_paused") is True or "error" in projected


# ── Issue 11: Overflow retry preserves latest necessary tool result & protected calls ──


def test_aggressive_context_preserves_protected_latest_tool_result_and_fails_controlled():
    policy = cc.ContextPolicy.create(
        capability="chat",
        provider_identity="local",
        model="test",
        context_window_tokens=8192,
        mode="enforce",
    )
    grade_payload = {
        "score": 0,
        "knowledge_gap": "chain rule",
        "feedback": "d" * 2000,
    }
    messages = [
        {"role": "user", "content": "review"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "grade_answer", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c1",
            "content": json.dumps(grade_payload, ensure_ascii=False),
        },
    ]
    protected = frozenset(["c1"])
    v1 = cc.prepare_model_context(messages, policy=policy, protected_call_ids=protected)
    shrink_target = max(1, v1.estimated_input_tokens - max(256, v1.estimated_input_tokens // 4))
    v2 = cc.prepare_model_context(
        messages,
        policy=policy,
        protected_call_ids=protected,
        aggressive=True,
        target_budget=shrink_target,
    )

    assert v2.messages[-1]["content"] == v1.messages[-1]["content"]
    parsed = json.loads(v2.messages[-1]["content"])
    assert parsed["score"] == 0
    assert parsed["knowledge_gap"] == "chain rule"
    assert "omitted_for_budget" not in parsed
    assert v2.estimated_input_tokens == v1.estimated_input_tokens
    assert v2.view_utf8_bytes == v1.view_utf8_bytes

    # Verify end-to-end overflow recovery in llm_chat fails cleanly without retrying a stub.
    class FakeOverflowError(RuntimeError):
        status_code = 400
        code = "context_length_exceeded"

    calls: list[list] = []

    async def fake_create(*, messages: list, **_kwargs):
        calls.append(messages)
        raise FakeOverflowError("maximum context length exceeded")

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )

    async def run_overflow():
        await llm_chat(
            messages,
            client=fake_client,
            max_retries=0,
            context_policy=policy,
            prepared_context=v1,
            context_rebuilder=lambda target: cc.prepare_model_context(
                messages,
                policy=policy,
                protected_call_ids=protected,
                aggressive=True,
                target_budget=target,
            ),
        )

    with pytest.raises(cc.ProviderContextOverflow):
        asyncio.run(run_overflow())
    assert len(calls) == 1


def test_aggressive_context_preserves_latest_evidence_and_older_protected_while_shrinking_unprotected():
    policy = cc.ContextPolicy.create(
        capability="chat",
        provider_identity="local",
        model="test",
        context_window_tokens=8192,
        mode="enforce",
    )
    messages = [
        {"role": "system", "content": "You are a tutor."},
        {"role": "user", "content": "start"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c0",
                    "type": "function",
                    "function": {"name": "get_learning_path", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c0",
            "content": json.dumps({"steps": ["step " + "x" * 1200]}),
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "grade_answer", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c1",
            "content": json.dumps({"score": 0, "knowledge_gap": "chain rule", "feedback": "f" * 600}),
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "search_document", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c2",
            "content": json.dumps(
                {
                    "document_id": "calc.pdf",
                    "chunk_ids": ["chunk_1"],
                    "chunks": ["Chain rule definition " + "y" * 600],
                }
            ),
        },
    ]
    protected = frozenset(["c1"])
    v1 = cc.prepare_model_context(messages, policy=policy, protected_call_ids=protected)
    v2 = cc.prepare_model_context(
        messages,
        policy=policy,
        protected_call_ids=protected,
        aggressive=True,
        target_budget=100,
    )

    assert v2.estimated_input_tokens < v1.estimated_input_tokens
    tool_by_id = {
        msg["tool_call_id"]: json.loads(msg["content"])
        for msg in v2.messages
        if msg.get("role") == "tool"
    }
    assert "c1" in tool_by_id
    assert tool_by_id["c1"]["score"] == 0
    assert tool_by_id["c1"]["knowledge_gap"] == "chain rule"
    assert "omitted_for_budget" not in tool_by_id["c1"]

    assert "c2" in tool_by_id
    assert tool_by_id["c2"]["chunk_ids"] == ["chunk_1"]
    assert len(tool_by_id["c2"]["chunks"]) == 1
    assert "omitted_for_budget" not in tool_by_id["c2"]


# ── Issue 13: Strict chat history lease expiry (in-lock clock), renewal, and replay ──


def test_expired_chat_lease_cannot_commit_without_takeover_or_at_boundary(tmp_path):
    async def scenario():
        clock = [100.0]
        store = ChatHistoryStore(
            sqlite_path=str(tmp_path / "chat_expiry.sqlite3"),
            lease_seconds=30.0,
            clock=lambda: clock[0],
        )
        digest = chat_request_digest("u1", "conv1", "test")
        decision = await store.claim_turn("u1", "conv1", "req-exp-1", digest)
        assert decision.replayed is False
        assert decision.claim is not None
        assert decision.claim.expires_at == 130.0

        # Exact expiry boundary must already be rejected.
        clock[0] = 130.0
        with pytest.raises(ChatHistoryConflictError) as exc_boundary:
            await store.complete_turn(decision.claim, "test", "ok")
        assert exc_boundary.value.code == "lease_expired"

        # Well past expiry with no takeover must still be rejected for both commit and renew.
        clock[0] = 199.0
        with pytest.raises(ChatHistoryConflictError) as exc_commit:
            await store.complete_turn(decision.claim, "test", "ok")
        assert exc_commit.value.code == "lease_expired"

        with pytest.raises(ChatHistoryConflictError) as exc_renew:
            await store.renew_turn(decision.claim)
        assert exc_renew.value.code == "lease_expired"

        raw = await store.read_raw("u1", "conv1")
        assert raw.raw_revision == 0
        assert raw.total_turns == 0
        assert raw.turns == ()

    asyncio.run(scenario())


def test_chat_lease_renewal_allows_slow_turn_and_preserves_replay(tmp_path):
    async def scenario():
        clock = [100.0]
        store = ChatHistoryStore(
            sqlite_path=str(tmp_path / "chat_renew.sqlite3"),
            lease_seconds=30.0,
            clock=lambda: clock[0],
        )
        digest = chat_request_digest("u1", "conv1", "slow question")
        decision = await store.claim_turn("u1", "conv1", "req-slow-1", digest)
        assert decision.claim is not None
        assert decision.claim.expires_at == 130.0

        clock[0] = 120.0
        renewed = await store.renew_turn(decision.claim)
        assert renewed.owner_token == decision.claim.owner_token
        assert renewed.expires_at == 150.0

        # Past original 130.0 expiry, but within renewed 150.0 window.
        clock[0] = 140.0
        rev = await store.complete_turn(renewed, "slow question", "slow answer")
        assert rev == 1

        # Completed request still replays identically even long after.
        clock[0] = 500.0
        replay = await store.claim_turn("u1", "conv1", "req-slow-1", digest)
        assert replay.replayed is True
        assert replay.response == "slow answer"

    asyncio.run(scenario())


def test_chat_lease_expiry_reads_clock_inside_transaction_lock(tmp_path):
    async def scenario():
        clock = [100.0]
        in_lock = [False]
        clock_read_in_lock: list[bool] = []

        def tracked_clock() -> float:
            clock_read_in_lock.append(in_lock[0])
            return clock[0]

        store = ChatHistoryStore(
            sqlite_path=str(tmp_path / "chat_lock_clock.sqlite3"),
            lease_seconds=30.0,
            clock=tracked_clock,
        )
        orig_tx = store._transaction
        advance_on_next_lock = [False]

        @contextmanager
        def wrapped_tx(*, write: bool = True):
            with orig_tx(write=write) as conn:
                in_lock[0] = True
                if advance_on_next_lock[0]:
                    clock[0] = 135.0
                    advance_on_next_lock[0] = False
                try:
                    yield conn
                finally:
                    in_lock[0] = False

        store._transaction = wrapped_tx  # type: ignore[method-assign]

        digest = chat_request_digest("u1", "conv1", "lock check")
        decision = await store.claim_turn("u1", "conv1", "req-lock-1", digest)
        assert decision.claim is not None
        assert clock_read_in_lock == [True]

        # Clock is still 120.0 before acquiring the lock, then jumps to 135.0 once locked.
        clock[0] = 120.0
        advance_on_next_lock[0] = True
        clock_read_in_lock.clear()
        with pytest.raises(ChatHistoryConflictError) as exc_info:
            await store.complete_turn(decision.claim, "lock check", "late reply")
        assert exc_info.value.code == "lease_expired"
        assert clock_read_in_lock == [True]

    asyncio.run(scenario())


def test_chat_lease_old_owner_cannot_commit_after_takeover(tmp_path):
    async def scenario():
        clock = [100.0]
        store = ChatHistoryStore(
            sqlite_path=str(tmp_path / "chat_takeover.sqlite3"),
            lease_seconds=30.0,
            clock=lambda: clock[0],
        )
        d1 = chat_request_digest("u1", "conv1", "first")
        claim1 = (await store.claim_turn("u1", "conv1", "req-1", d1)).claim
        assert claim1 is not None

        clock[0] = 135.0
        d2 = chat_request_digest("u1", "conv1", "second")
        claim2 = (await store.claim_turn("u1", "conv1", "req-2", d2)).claim
        assert claim2 is not None

        with pytest.raises(ChatHistoryConflictError) as exc_old:
            await store.complete_turn(claim1, "first", "stale")
        assert exc_old.value.code == "conversation_busy"

        clock[0] = 140.0
        rev = await store.complete_turn(claim2, "second", "fresh")
        assert rev == 1

        raw = await store.read_raw("u1", "conv1")
        assert raw.raw_revision == 1
        assert len(raw.turns) == 1
        assert raw.turns[0].assistant_message == "fresh"

    asyncio.run(scenario())
