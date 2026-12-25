import asyncio
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException

from models.quiz import Question
from models.session import (
    QuestionProvenanceEntry,
    QuestionProvenanceSidecar,
    QuizSession,
    QuizSessionAggregate,
)
from routers import wrong_questions as router
from services.idempotency import IdempotencyConflictError, IdempotencyStore
from services.quiz_sessions import QuizSessionStore
from services.wrong_questions import VariantReviewGenerationError


_DUE_TARGET = "due_" + "a" * 32


def _generated_result(user_id: str, session_id: str | None = None):
    question = Question(
        question="新情境中，RRF 会融合词法与向量排名吗？",
        options=["不会", "会"],
        answer="会",
        explanation="RRF 融合多路排名。",
        source="RRF 融合多路排名。",
        type="choice",
    )
    session = QuizSession(
        session_id=session_id or f"variant-{uuid.uuid4().hex}",
        document_id="notes.md",
        user_id=user_id,
        questions=[question],
        user_answers=[],
        status="active",
    )
    provenance = QuestionProvenanceSidecar.build(
        subject=user_id,
        document_id="notes.md",
        origin="wrong_question",
        entries=[
            QuestionProvenanceEntry(
                question_index=0,
                kind="variant_review",
                source_error_id="source:0",
                target_point="RRF 排名融合",
            )
        ],
    )
    return session, provenance


class TestVariantGenerationIdempotency(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        root = Path(self.tempdir.name)
        self.quiz_store = QuizSessionStore(sqlite_path=str(root / "quiz.sqlite3"))
        self.receipt_store = IdempotencyStore(
            sqlite_path=str(root / "receipts.sqlite3"),
            lease_seconds=30,
        )
        self.user_id = f"variant-user-{uuid.uuid4().hex}"
        self.request = router.RepracticeRequest(
            due_target_id=_DUE_TARGET,
            variant=True,
        )

    async def asyncTearDown(self):
        self.tempdir.cleanup()

    async def _call(self, key: str):
        return await router.repractice(
            "notes.md",
            self.request,
            user_id=self.user_id,
            idempotency_key=key,
        )

    async def test_concurrent_same_key_calls_model_once(self):
        entered_generation = asyncio.Event()
        release_generation = asyncio.Event()
        calls = 0

        async def generate(*args, **kwargs):
            nonlocal calls
            calls += 1
            entered_generation.set()
            await release_generation.wait()
            return _generated_result(self.user_id)

        key = "variant-concurrent-key"
        with (
            patch.object(router, "quiz_sessions", self.quiz_store),
            patch.object(router, "request_idempotency", self.receipt_store),
            patch.object(router, "prepare_repractice_with_provenance", generate),
        ):
            first = asyncio.create_task(self._call(key))
            await asyncio.wait_for(entered_generation.wait(), timeout=2)
            try:
                with self.assertRaises(IdempotencyConflictError) as caught:
                    await self._call(key)
                self.assertEqual(caught.exception.reason, "in_progress")
            finally:
                release_generation.set()
            created = await asyncio.wait_for(first, timeout=2)

        self.assertEqual(calls, 1)
        self.assertEqual(created.total, 1)

    async def test_heartbeat_keeps_short_claim_from_starting_second_generation(self):
        short_store = IdempotencyStore(
            sqlite_path=str(Path(self.tempdir.name) / "short-receipts.sqlite3"),
            lease_seconds=0.09,
        )
        entered_generation = asyncio.Event()
        release_generation = asyncio.Event()
        calls = 0

        async def generate(*args, **kwargs):
            nonlocal calls
            calls += 1
            entered_generation.set()
            await release_generation.wait()
            return _generated_result(self.user_id)

        key = "variant-short-lease-key"
        with (
            patch.object(router, "quiz_sessions", self.quiz_store),
            patch.object(router, "request_idempotency", short_store),
            patch.object(router, "prepare_repractice_with_provenance", generate),
        ):
            first = asyncio.create_task(self._call(key))
            await asyncio.wait_for(entered_generation.wait(), timeout=2)
            await asyncio.sleep(0.15)
            with self.assertRaises(IdempotencyConflictError) as caught:
                await asyncio.wait_for(self._call(key), timeout=2)
            release_generation.set()
            created = await asyncio.wait_for(first, timeout=2)

        self.assertEqual(caught.exception.reason, "in_progress")
        self.assertEqual(calls, 1)
        self.assertEqual(created.total, 1)

    async def test_heartbeat_ownership_loss_cancels_generation_without_commit(self):
        short_store = IdempotencyStore(
            sqlite_path=str(Path(self.tempdir.name) / "lost-receipts.sqlite3"),
            lease_seconds=0.09,
        )
        entered_generation = asyncio.Event()
        generation_cancelled = asyncio.Event()

        async def generate(*args, **kwargs):
            entered_generation.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                generation_cancelled.set()
                raise

        create = AsyncMock(side_effect=AssertionError("stale owner must not commit"))
        with (
            patch.object(router, "quiz_sessions", self.quiz_store),
            patch.object(router, "request_idempotency", short_store),
            patch.object(short_store, "renew", AsyncMock(return_value=None)),
            patch.object(router, "prepare_repractice_with_provenance", generate),
            patch.object(self.quiz_store, "create", create),
        ):
            call = asyncio.create_task(self._call("variant-lost-owner-key"))
            await asyncio.wait_for(entered_generation.wait(), timeout=2)
            with self.assertRaises(IdempotencyConflictError) as caught:
                await asyncio.wait_for(call, timeout=2)

        self.assertEqual(caught.exception.reason, "in_progress")
        self.assertTrue(generation_cancelled.is_set())
        create.assert_not_awaited()

    async def test_precommit_ownership_check_fences_stale_result(self):
        prepare = AsyncMock(return_value=_generated_result(self.user_id))
        renew = AsyncMock(return_value=None)
        create = AsyncMock(side_effect=AssertionError("stale owner must not commit"))
        with (
            patch.object(router, "quiz_sessions", self.quiz_store),
            patch.object(router, "request_idempotency", self.receipt_store),
            patch.object(self.receipt_store, "renew", renew),
            patch.object(router, "prepare_repractice_with_provenance", prepare),
            patch.object(self.quiz_store, "create", create),
        ):
            with self.assertRaises(IdempotencyConflictError) as caught:
                await self._call("variant-precommit-fence-key")

        self.assertEqual(caught.exception.reason, "in_progress")
        renew.assert_awaited()
        create.assert_not_awaited()

    async def test_heartbeat_error_cancels_generation_and_releases_for_retry(self):
        short_store = IdempotencyStore(
            sqlite_path=str(Path(self.tempdir.name) / "renew-error-receipts.sqlite3"),
            lease_seconds=0.09,
        )
        entered_generation = asyncio.Event()
        generation_cancelled = asyncio.Event()

        async def blocked_generation(*args, **kwargs):
            entered_generation.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                generation_cancelled.set()
                raise

        key = "variant-renew-error-key"
        with (
            patch.object(router, "quiz_sessions", self.quiz_store),
            patch.object(router, "request_idempotency", short_store),
        ):
            with (
                patch.object(short_store, "renew", AsyncMock(side_effect=RuntimeError("db down"))),
                patch.object(
                    router,
                    "prepare_repractice_with_provenance",
                    blocked_generation,
                ),
            ):
                call = asyncio.create_task(self._call(key))
                await asyncio.wait_for(entered_generation.wait(), timeout=2)
                with self.assertRaises(router.QuizSessionApiError) as caught:
                    await asyncio.wait_for(call, timeout=2)

            with patch.object(
                router,
                "prepare_repractice_with_provenance",
                AsyncMock(return_value=_generated_result(self.user_id)),
            ):
                retried = await asyncio.wait_for(self._call(key), timeout=2)

        self.assertEqual(caught.exception.code, "quiz_session_store_unavailable")
        self.assertTrue(generation_cancelled.is_set())
        self.assertEqual(retried.total, 1)

    async def test_external_cancellation_releases_claim_and_heartbeat_task(self):
        short_store = IdempotencyStore(
            sqlite_path=str(Path(self.tempdir.name) / "cancel-receipts.sqlite3"),
            lease_seconds=0.09,
        )
        entered_generation = asyncio.Event()
        release_generation = asyncio.Event()
        before_tasks = set(asyncio.all_tasks())

        async def generate(*args, **kwargs):
            entered_generation.set()
            await release_generation.wait()
            return _generated_result(self.user_id)

        key = "variant-cancel-cleanup-key"
        with (
            patch.object(router, "quiz_sessions", self.quiz_store),
            patch.object(router, "request_idempotency", short_store),
            patch.object(router, "prepare_repractice_with_provenance", generate),
        ):
            call = asyncio.create_task(self._call(key))
            await asyncio.wait_for(entered_generation.wait(), timeout=2)
            call.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(call, timeout=2)

            release_generation.set()
            retried = await asyncio.wait_for(self._call(key), timeout=2)

        self.assertEqual(retried.total, 1)
        self.assertEqual(set(asyncio.all_tasks()), before_tasks)

    async def test_variant_requires_idempotency_key(self):
        prepare = AsyncMock(side_effect=AssertionError("model must not be called"))
        with patch.object(router, "prepare_repractice_with_provenance", prepare):
            with self.assertRaises(HTTPException) as caught:
                await router.repractice(
                    "notes.md",
                    self.request,
                    user_id=self.user_id,
                    idempotency_key=None,
                )

        self.assertEqual(caught.exception.status_code, 400)
        prepare.assert_not_awaited()

    async def test_replay_uses_authoritative_quiz_session_without_regeneration(self):
        prepare = AsyncMock(return_value=_generated_result(self.user_id))
        key = "variant-authoritative-replay"
        with (
            patch.object(router, "quiz_sessions", self.quiz_store),
            patch.object(router, "request_idempotency", self.receipt_store),
            patch.object(router, "prepare_repractice_with_provenance", prepare),
        ):
            first = await self._call(key)
            replay = await self._call(key)

        self.assertEqual(replay.model_dump(), first.model_dump())
        self.assertEqual(prepare.await_count, 1)

    async def test_generation_failure_releases_claim_for_retry(self):
        prepare = AsyncMock(
            side_effect=[
                VariantReviewGenerationError("模型暂时不可用"),
                _generated_result(self.user_id),
            ]
        )
        key = "variant-failure-retry-key"
        with (
            patch.object(router, "quiz_sessions", self.quiz_store),
            patch.object(router, "request_idempotency", self.receipt_store),
            patch.object(router, "prepare_repractice_with_provenance", prepare),
        ):
            with self.assertRaises(HTTPException) as caught:
                await self._call(key)
            retried = await self._call(key)

        self.assertEqual(caught.exception.status_code, 503)
        self.assertEqual(retried.total, 1)
        self.assertEqual(prepare.await_count, 2)

    async def test_post_claim_lookup_failure_releases_claim_for_retry(self):
        prepare = AsyncMock(return_value=_generated_result(self.user_id))
        original_find = self.quiz_store.find_start
        lookups = 0

        async def flaky_find(key, request_payload):
            nonlocal lookups
            lookups += 1
            if lookups == 2:
                raise RuntimeError("temporary lookup failure")
            return await original_find(key, request_payload)

        key = "variant-lookup-retry-key"
        with (
            patch.object(router, "quiz_sessions", self.quiz_store),
            patch.object(router, "request_idempotency", self.receipt_store),
            patch.object(self.quiz_store, "find_start", flaky_find),
            patch.object(router, "prepare_repractice_with_provenance", prepare),
        ):
            with self.assertRaises(router.QuizSessionApiError):
                await self._call(key)
            retried = await self._call(key)

        self.assertEqual(retried.total, 1)
        self.assertEqual(prepare.await_count, 1)

    async def test_retry_recovers_session_stored_before_response_failure(self):
        prepare = AsyncMock(return_value=_generated_result(self.user_id))
        original_create = self.quiz_store.create
        failed_after_store = False

        async def create_then_fail(*args, **kwargs):
            nonlocal failed_after_store
            decision = await original_create(*args, **kwargs)
            if not failed_after_store:
                failed_after_store = True
                raise RuntimeError("response path failed after durable create")
            return decision

        key = "variant-stored-recovery-key"
        with (
            patch.object(router, "quiz_sessions", self.quiz_store),
            patch.object(router, "request_idempotency", self.receipt_store),
            patch.object(self.quiz_store, "create", create_then_fail),
            patch.object(router, "prepare_repractice_with_provenance", prepare),
        ):
            with self.assertRaises(router.QuizSessionApiError):
                await self._call(key)
            recovered = await self._call(key)

        self.assertEqual(recovered.total, 1)
        self.assertEqual(prepare.await_count, 1)

    async def test_existing_session_wins_even_if_receipt_claim_is_unavailable(self):
        key = "variant-existing-session"
        request_payload = {
            "origin": "wrong_question",
            "document_id": "notes.md",
            "user_id": self.user_id,
            "due_target_id": _DUE_TARGET,
            "variant": True,
        }
        session, provenance = _generated_result(self.user_id)
        await self.quiz_store.create(
            QuizSessionAggregate(
                origin="wrong_question",
                session=session,
                question_provenance=provenance,
            ),
            start_key=key,
            start_request=request_payload,
        )
        begin = AsyncMock(side_effect=AssertionError("receipt must not be consulted"))
        prepare = AsyncMock(side_effect=AssertionError("model must not be called"))
        with (
            patch.object(router, "quiz_sessions", self.quiz_store),
            patch.object(router.request_idempotency, "begin", begin),
            patch.object(router, "prepare_repractice_with_provenance", prepare),
        ):
            recovered = await self._call(key)

        self.assertEqual(recovered.session_id, session.session_id)
        begin.assert_not_awaited()
        prepare.assert_not_awaited()

    async def test_original_question_path_does_not_use_generation_receipt(self):
        request = router.RepracticeRequest(
            due_target_id=_DUE_TARGET,
            variant=False,
        )
        prepare = AsyncMock(return_value=_generated_result(self.user_id))
        begin = AsyncMock(side_effect=AssertionError("receipt must not be claimed"))
        with (
            patch.object(router, "quiz_sessions", self.quiz_store),
            patch.object(router.request_idempotency, "begin", begin),
            patch.object(router, "prepare_repractice_with_provenance", prepare),
        ):
            response = await router.repractice(
                "notes.md",
                request,
                user_id=self.user_id,
                idempotency_key="original-question-key",
            )

        self.assertEqual(response.total, 1)
        begin.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
