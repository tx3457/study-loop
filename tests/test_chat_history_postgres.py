"""Live PostgreSQL contract tests for ChatHistoryStore.

Set TEST_DATABASE_URL to run these tests against a disposable PostgreSQL database.
When unset, tests are skipped cleanly so local SQLite development needs no PG server.
"""

from __future__ import annotations

import asyncio
import os
import unittest
import uuid

from services.chat_history import (
    ChatHistoryConflictError,
    ChatHistoryStore,
    ChatSummaryCheckpoint,
    chat_request_digest,
    compute_raw_prefix_digest,
)

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL")


@unittest.skipUnless(TEST_DATABASE_URL, "TEST_DATABASE_URL is not configured")
class TestPostgresChatHistoryStore(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.store = ChatHistoryStore(database_url=TEST_DATABASE_URL)
        self.subject = f"pg-user-{uuid.uuid4().hex[:12]}"
        self.conv_id = f"pg-conv-{uuid.uuid4().hex[:12]}"

    async def test_turn_commits_replays_and_cas_checkpoint_across_connections(self):
        d1 = chat_request_digest(self.subject, self.conv_id, "PG turn 1")
        key1 = f"pg-key-{uuid.uuid4().hex[:16]}"
        dec = await self.store.claim_turn(self.subject, self.conv_id, key1, d1)
        self.assertFalse(dec.replayed)
        assert dec.claim is not None
        rev = await self.store.complete_turn(dec.claim, "PG turn 1", "PG reply 1")
        self.assertEqual(rev, 1)

        reopened = ChatHistoryStore(database_url=TEST_DATABASE_URL)
        replay = await reopened.claim_turn(self.subject, self.conv_id, key1, d1)
        self.assertTrue(replay.replayed)
        self.assertEqual(replay.response, "PG reply 1")

        raw = await reopened.read_raw(self.subject, self.conv_id)
        digest = compute_raw_prefix_digest(raw.turns)
        saved = await reopened.put_summary_checkpoint(
            subject=self.subject,
            conversation_id=self.conv_id,
            expected_raw_revision=1,
            expected_checkpoint_revision=0,
            covered_through_turn=1,
            raw_prefix_digest=digest,
            checkpoint=ChatSummaryCheckpoint(
                checkpoint_revision=1,
                raw_revision=1,
                covered_through_turn=1,
                raw_prefix_digest=digest,
                summary="PG 摘要",
                key_points=("要点1",),
                rule_version="summary_v2",
            ),
        )
        self.assertTrue(saved)

    async def test_concurrent_connections_enforce_single_conversation_owner(self):
        peer = ChatHistoryStore(database_url=TEST_DATABASE_URL)

        async def try_claim(store: ChatHistoryStore, idx: int):
            d = chat_request_digest(self.subject, self.conv_id, f"race-{idx}")
            try:
                return await store.claim_turn(
                    self.subject, self.conv_id, f"pg-race-{uuid.uuid4().hex[:12]}", d
                )
            except ChatHistoryConflictError as exc:
                return exc.code

        results = await asyncio.gather(try_claim(self.store, 1), try_claim(peer, 2))
        winners = [r for r in results if not isinstance(r, str)]
        conflicts = [r for r in results if isinstance(r, str)]
        self.assertEqual(len(winners), 1)
        self.assertEqual(conflicts, ["conversation_busy"])
        if winners and winners[0].claim is not None:
            await self.store.fail_turn(winners[0].claim)


if __name__ == "__main__":
    unittest.main()
