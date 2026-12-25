"""Formal Tutor variant source validation and one-shot generation."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException
from pydantic import ValidationError

from models.quiz import Question, QuizResponse
from models.session import (
    AnswerResult,
    QuestionProvenanceEntry,
    QuestionProvenanceSidecar,
    QuizSession,
    QuizSessionAggregate,
    SessionStartRequest,
    compute_learning_question_fingerprint,
)
from routers.tutor_tasks import TutorTaskCreateRequest, _request_payload
import routers.tutor_tasks as tutor_task_router
import routers.session as session_router
from services.learning_evidence import build_learning_evidence
from services.learning_knowledge import learning_knowledge_service
from services.quiz_concepts import prepared_provenance
from services.quiz_sessions import StoredQuizSession
from services.tutor_variants import (
    TutorVariantConflictError,
    TutorVariantGenerationError,
    TutorVariantSource,
    prepare_tutor_variant,
    resolve_variant_source,
)


def _intent(**overrides):
    value = {
        "thread_id": "thread_variant_01",
        "kind": "quiz",
        "document_id": "notes.md",
        "knowledge_base_id": None,
        "goal": "复测循环不变量",
        "count": 1,
        "context_memory_allowed": True,
        "learning_write_policy": "graded_evidence_only",
        "web_enabled": False,
        "goal_id": "goal-1",
        "scope_version": 3,
        "variant_of_task_id": "tt_source",
        "variant_question_index": 0,
    }
    value.update(overrides)
    return value


def _source_record(*, expired: bool = False) -> StoredQuizSession:
    question = Question(
        question="Original secret stem about the loop invariant?",
        options=["Preserved", "Broken", "Unknown", "Skipped"],
        answer="Preserved",
        explanation="The invariant remains true.",
        source="A loop invariant remains true before and after each iteration.",
        type="choice",
    )
    session = QuizSession(
        session_id="quiz-source",
        document_id="notes.md",
        user_id="alice",
        questions=[question],
        user_answers=["Preserved"],
        status="completed",
        profile_written=True,
    )
    evidence = build_learning_evidence(
        session,
        {
            "task_id": "tt_source",
            "subject": "alice",
            "kind": "quiz",
            "engine_ref": "quiz-source",
            "document_id": "notes.md",
            "document_version": "version-1",
            "goal_id": "goal-1",
            "scope_version": 3,
        },
    )
    provenance = QuestionProvenanceSidecar.build(
        subject="alice",
        document_id="notes.md",
        origin="standard",
        entries=[
            QuestionProvenanceEntry(
                question_index=0,
                kind="concept_target",
                target_point="loop invariant",
            )
        ],
    )
    aggregate = QuizSessionAggregate(
        session=session,
        last_answer_index=0,
        last_answer_result=AnswerResult(
            correct=True,
            correct_answer="Preserved",
            explanation="The invariant remains true.",
            is_last=True,
        ),
        learning_evidence=evidence,
        question_provenance=provenance,
    )
    return StoredQuizSession(
        aggregate=aggregate,
        revision=2,
        created_at=1.0,
        updated_at=2.0,
        expires_at=3_000_000_000.0,
        busy=False,
        expired=expired,
    )


def _source_task(**overrides):
    value = {
        "task_id": "tt_source",
        "thread_id": "thread_variant_01",
        "kind": "quiz",
        "document_id": "notes.md",
        "knowledge_base_id": None,
        "context_memory_allowed": True,
        "goal_id": "goal-1",
        "scope_version": 3,
        "state": "completed",
        "engine_ref": "quiz-source",
    }
    value.update(overrides)
    return value


class TutorVariantRequestTests(unittest.TestCase):
    def test_variant_fields_are_paired_and_force_one_formal_quiz_question(self):
        TutorTaskCreateRequest.model_validate(_intent())
        invalid = [
            _intent(variant_question_index=None),
            _intent(variant_of_task_id=None),
            _intent(count=2),
            _intent(kind="adaptive"),
            _intent(variant_question_index=True),
        ]
        for body in invalid:
            with self.subTest(body=body), self.assertRaises(ValidationError):
                TutorTaskCreateRequest.model_validate(body)

    def test_ordinary_request_keeps_legacy_idempotency_payload_shape(self):
        ordinary = TutorTaskCreateRequest.model_validate({
            **_intent(),
            "count": 3,
            "variant_of_task_id": None,
            "variant_question_index": None,
        })
        payload = _request_payload(ordinary)
        self.assertNotIn("variant_of_task_id", payload)
        self.assertNotIn("variant_question_index", payload)
        variant = _request_payload(TutorTaskCreateRequest.model_validate(_intent()))
        self.assertEqual(variant["variant_of_task_id"], "tt_source")
        self.assertEqual(variant["variant_question_index"], 0)


class TutorVariantControlTests(unittest.IsolatedAsyncioTestCase):
    async def test_current_or_historical_memory_denial_rejects_the_variant(self):
        request = TutorTaskCreateRequest.model_validate(_intent())
        with (
            patch.object(tutor_task_router, "ensure_document_available", new=AsyncMock()),
            patch.object(tutor_task_router.tutor_tasks, "get_thread_scope", new=AsyncMock(return_value=None)),
            patch.object(
                tutor_task_router.chat_history_store,
                "bind_tutor_thread",
                new=AsyncMock(),
            ),
            patch.object(
                tutor_task_router,
                "get_memory_controls_fail_closed",
                new=AsyncMock(return_value=({"revision": 1, "paused_documents": {}}, False)),
            ),
            patch(
                "services.tutor_variants.validate_variant_reference",
                new=AsyncMock(side_effect=TutorVariantConflictError("source denied")),
            ),
            self.assertRaises(HTTPException) as historical,
        ):
            await tutor_task_router._validate_scope("alice", request)
        self.assertEqual(historical.exception.status_code, 409)

        with (
            patch.object(tutor_task_router, "ensure_document_available", new=AsyncMock()),
            patch.object(tutor_task_router.tutor_tasks, "get_thread_scope", new=AsyncMock(return_value=None)),
            patch.object(
                tutor_task_router.chat_history_store,
                "bind_tutor_thread",
                new=AsyncMock(),
            ),
            patch.object(
                tutor_task_router,
                "get_memory_controls_fail_closed",
                new=AsyncMock(return_value=({}, True)),
            ),
            patch(
                "services.tutor_variants.validate_variant_reference",
                new=AsyncMock(return_value=True),
            ),
            self.assertRaises(HTTPException) as current,
        ):
            await tutor_task_router._validate_scope("alice", request)
        self.assertEqual(current.exception.status_code, 409)

    async def test_rejected_reference_does_not_bind_a_new_chat_thread(self):
        request = TutorTaskCreateRequest.model_validate(_intent())
        bind = AsyncMock()
        with (
            patch.object(tutor_task_router, "ensure_document_available", new=AsyncMock()),
            patch.object(tutor_task_router.tutor_tasks, "get_thread_scope", new=AsyncMock(return_value=None)),
            patch.object(tutor_task_router.chat_history_store, "bind_tutor_thread", bind),
            patch(
                "services.tutor_variants.validate_variant_reference",
                new=AsyncMock(side_effect=TutorVariantConflictError("invalid source")),
            ),
            self.assertRaises(HTTPException) as raised,
        ):
            await tutor_task_router._validate_scope("alice", request)
        self.assertEqual(raised.exception.status_code, 409)
        bind.assert_not_awaited()


class TutorVariantSourceTests(unittest.IsolatedAsyncioTestCase):
    async def test_current_request_opt_out_rejects_before_source_lookup(self):
        get_task = AsyncMock()
        with (
            patch("services.tutor_tasks.tutor_tasks", SimpleNamespace(get_task=get_task)),
            self.assertRaises(TutorVariantConflictError),
        ):
            await resolve_variant_source(
                "alice", _intent(context_memory_allowed=False)
            )
        get_task.assert_not_awaited()

    async def test_requires_exact_task_session_version_and_verified_evidence_binding(self):
        record = _source_record()
        fingerprint = compute_learning_question_fingerprint(
            "notes.md", record.aggregate.session.questions[0], document_version="version-1"
        )
        task_store = SimpleNamespace(get_task=AsyncMock(return_value=_source_task()))
        quiz_store = SimpleNamespace(inspect=AsyncMock(return_value=record))
        rows = [{
            "evidence_id": "ev-source",
            "task_id": "tt_source",
            "session_id": "quiz-source",
            "question_index": 0,
            "question_fingerprint": fingerprint,
            "attribution_status": "verified",
            "concept_target": {
                "label": "loop invariant",
                "document_version": "version-1",
            },
        }]
        with (
            patch("services.tutor_tasks.tutor_tasks", task_store),
            patch("services.quiz_sessions.quiz_sessions", quiz_store),
            patch(
                "services.learner_preferences.get_memory_controls_fail_closed",
                new=AsyncMock(return_value=({"revision": 7}, False)),
            ),
            patch(
                "services.learner_preferences.is_weak_point_ignored",
                return_value=False,
            ),
            patch.object(
                learning_knowledge_service,
                "_state",
                new=AsyncMock(return_value={"revision": 4, "evidence_attribution_overrides": {}}),
            ),
            patch("services.learning_knowledge._default_evidence_loader", new=AsyncMock(return_value=rows)),
            patch("services.tutor_variants.current_material_version", new=AsyncMock(return_value="version-1")),
        ):
            source = await resolve_variant_source("alice", _intent())
        self.assertEqual(source.target_point, "loop invariant")
        self.assertTrue(source.context_memory_allowed)
        self.assertEqual(source.control_revision, 7)
        self.assertEqual(source.attribution_revision, 4)

        rejected = [
            (_source_task(thread_id="other_thread"), record, rows, "version-1"),
            (_source_task(state="active"), record, rows, "version-1"),
            (_source_task(), _source_record(expired=True), rows, "version-1"),
            (_source_task(), record, [], "version-1"),
            (_source_task(), record, rows, "version-2"),
            (_source_task(context_memory_allowed=False), record, rows, "version-1"),
        ]
        for task, candidate_record, candidate_rows, version in rejected:
            with (
                self.subTest(task=task, version=version),
                patch("services.tutor_tasks.tutor_tasks", SimpleNamespace(get_task=AsyncMock(return_value=task))),
                patch("services.quiz_sessions.quiz_sessions", SimpleNamespace(inspect=AsyncMock(return_value=candidate_record))),
                patch(
                    "services.learner_preferences.get_memory_controls_fail_closed",
                    new=AsyncMock(return_value=({"revision": 7}, False)),
                ),
                patch("services.learner_preferences.is_weak_point_ignored", return_value=False),
                patch.object(
                    learning_knowledge_service,
                    "_state",
                    new=AsyncMock(return_value={"revision": 4, "evidence_attribution_overrides": {}}),
                ),
                patch("services.learning_knowledge._default_evidence_loader", new=AsyncMock(return_value=candidate_rows)),
                patch("services.tutor_variants.current_material_version", new=AsyncMock(return_value=version)),
                self.assertRaises(TutorVariantConflictError),
            ):
                await resolve_variant_source("alice", _intent())

    async def test_current_pause_ignore_or_dispute_revokes_the_source(self):
        record = _source_record()
        fingerprint = compute_learning_question_fingerprint(
            "notes.md", record.aggregate.session.questions[0], document_version="version-1"
        )
        rows = [{
            "evidence_id": "ev-source",
            "task_id": "tt_source",
            "session_id": "quiz-source",
            "question_index": 0,
            "question_fingerprint": fingerprint,
            "attribution_status": "verified",
            "concept_target": {"label": "loop invariant", "document_version": "version-1"},
        }]
        cases = [
            (({"revision": 8, "paused_documents": {"notes.md": {"paused": True}}}, False), False, {}),
            (({"revision": 8}, False), True, {}),
            (({"revision": 8}, False), False, {
                "ev-source": {"document_id": "notes.md", "disputed": True}
            }),
            (({"revision": 8}, True), False, {}),
        ]
        for controls_result, ignored, overrides in cases:
            with (
                self.subTest(controls=controls_result, ignored=ignored, overrides=overrides),
                patch("services.tutor_tasks.tutor_tasks", SimpleNamespace(get_task=AsyncMock(return_value=_source_task()))),
                patch("services.quiz_sessions.quiz_sessions", SimpleNamespace(inspect=AsyncMock(return_value=record))),
                patch(
                    "services.learner_preferences.get_memory_controls_fail_closed",
                    new=AsyncMock(return_value=controls_result),
                ),
                patch("services.learner_preferences.is_weak_point_ignored", return_value=ignored),
                patch.object(
                    learning_knowledge_service,
                    "_state",
                    new=AsyncMock(return_value={
                        "revision": 5,
                        "evidence_attribution_overrides": overrides,
                    }),
                ),
                patch("services.learning_knowledge._default_evidence_loader", new=AsyncMock(return_value=rows)),
                patch("services.tutor_variants.current_material_version", new=AsyncMock(return_value="version-1")),
                self.assertRaises(TutorVariantConflictError),
            ):
                await resolve_variant_source("alice", _intent())


class TutorVariantGenerationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.source = TutorVariantSource(
            task_id="tt_source",
            session_id="quiz-source",
            document_id="notes.md",
            document_version="version-1",
            question_index=0,
            target_point="loop invariant",
            original_question="Original secret stem about the loop invariant?",
            question_type="choice",
            context_memory_allowed=True,
        )
        self.request = SessionStartRequest(
            document_id="notes.md",
            description="复测循环不变量",
            count=1,
            user_id="alice",
            type="choice",
            type_explicit=True,
        )
        self.task = _intent(context_memory_allowed=True)
        self.chunk = "A loop invariant remains true before and after each iteration."

    async def test_generates_once_without_old_stem_or_answer_and_binds_verified_target(self):
        generated = QuizResponse(questions=[Question(
            question="Which property remains true across every loop iteration?",
            options=["loop invariant", "termination", "mutation", "allocation"],
            answer="loop invariant",
            explanation="The loop invariant remains true across iterations.",
            source=self.chunk,
            type="choice",
        )])
        generate = AsyncMock(return_value=generated)
        personalized_options = AsyncMock(return_value={
            "difficulty": "medium",
            "difficulty_score": 0.5,
            "prompt_safe_hints": {},
        })
        with (
            patch("services.tutor_variants.resolve_variant_source", new=AsyncMock(return_value=self.source)),
            patch("services.vectorstore.retrieve_with_rewrite", new=AsyncMock(return_value={"documents": [[self.chunk]]})),
            patch("services.rag.generate_question_from_chunks", new=generate),
            patch(
                "services.session.resolve_quiz_generation_options",
                new=personalized_options,
            ),
            patch(
                "services.learning_evidence.learning_evidence_store.was_seen_in_other_session",
                new=AsyncMock(return_value=False),
            ),
            patch("services.tutor_variants.current_material_version", new=AsyncMock(return_value="version-1")),
        ):
            session = await prepare_tutor_variant(self.request, self.task)

        generate.assert_awaited_once()
        personalized_options.assert_awaited_once()
        kwargs = generate.await_args.kwargs
        self.assertNotIn(self.source.original_question, kwargs["reflected_message"])
        self.assertNotIn("Preserved", kwargs["reflected_message"])
        self.assertEqual(kwargs["weak_points"], ["loop invariant"])
        provenance = prepared_provenance(session)
        self.assertIsNotNone(provenance)
        self.assertEqual(provenance.entries[0].target_point, "loop invariant")
        self.assertEqual(session.questions[0].question, generated.questions[0].question)

    async def test_unsafe_generation_is_a_definite_409_before_quiz_persistence(self):
        create = AsyncMock()
        with (
            patch.object(session_router, "_find_started_quiz", new=AsyncMock(return_value=None)),
            patch.object(session_router, "_bind_learning_path_start", new=AsyncMock(return_value=self.request)),
            patch.object(session_router.quiz_sessions, "create", create),
            patch("services.quiz_concepts.current_material_version", new=AsyncMock(return_value="version-1")),
            patch(
                "services.tutor_variants.prepare_tutor_variant",
                new=AsyncMock(side_effect=TutorVariantGenerationError("未形成安全新题")),
            ),
            self.assertRaises(HTTPException) as raised,
        ):
            await session_router.start_quiz(
                self.request,
                "variant-engine-start-key",
                "alice",
                task={**self.task, "task_id": "tt_new", "subject": "alice"},
            )
        self.assertEqual(raised.exception.status_code, 409)
        self.assertIn("可改做普通练习", str(raised.exception.detail))
        create.assert_not_awaited()

    async def test_near_duplicate_fails_after_one_attempt_and_never_creates_a_session(self):
        generated = QuizResponse(questions=[Question(
            question=self.source.original_question,
            options=["loop invariant", "termination", "mutation", "allocation"],
            answer="loop invariant",
            explanation="The loop invariant remains true across iterations.",
            source=self.chunk,
            type="choice",
        )])
        generate = AsyncMock(return_value=generated)
        with (
            patch("services.tutor_variants.resolve_variant_source", new=AsyncMock(return_value=self.source)),
            patch("services.vectorstore.retrieve_with_rewrite", new=AsyncMock(return_value={"documents": [[self.chunk]]})),
            patch("services.rag.generate_question_from_chunks", new=generate),
            patch(
                "services.session.resolve_quiz_generation_options",
                new=AsyncMock(return_value={
                    "difficulty": "medium",
                    "difficulty_score": 0.5,
                    "prompt_safe_hints": {},
                }),
            ),
            self.assertRaises(TutorVariantGenerationError),
        ):
            await prepare_tutor_variant(self.request, self.task)
        generate.assert_awaited_once()

    async def test_revocation_after_generation_discards_the_candidate(self):
        generated = QuizResponse(questions=[Question(
            question="Which property remains true across every loop iteration?",
            options=["loop invariant", "termination", "mutation", "allocation"],
            answer="loop invariant",
            explanation="The loop invariant remains true across iterations.",
            source=self.chunk,
            type="choice",
        )])
        resolve = AsyncMock(side_effect=[
            self.source,
            TutorVariantConflictError("authorization revoked"),
        ])
        generate = AsyncMock(return_value=generated)
        with (
            patch("services.tutor_variants.resolve_variant_source", new=resolve),
            patch("services.vectorstore.retrieve_with_rewrite", new=AsyncMock(return_value={"documents": [[self.chunk]]})),
            patch("services.rag.generate_question_from_chunks", new=generate),
            patch(
                "services.session.resolve_quiz_generation_options",
                new=AsyncMock(return_value={
                    "difficulty": "medium",
                    "difficulty_score": 0.5,
                    "prompt_safe_hints": {},
                }),
            ),
            self.assertRaises(TutorVariantConflictError),
        ):
            await prepare_tutor_variant(self.request, self.task)
        generate.assert_awaited_once()
        self.assertEqual(resolve.await_count, 2)

    async def test_variant_seen_in_another_session_is_rejected_without_retry(self):
        question = Question(
            question="Which property remains true across every loop iteration?",
            options=["loop invariant", "termination", "mutation", "allocation"],
            answer="loop invariant",
            explanation="The loop invariant remains true across iterations.",
            source=self.chunk,
            type="choice",
        )
        generate = AsyncMock(return_value=QuizResponse(questions=[question]))
        seen = AsyncMock(return_value=True)
        with (
            patch("services.tutor_variants.resolve_variant_source", new=AsyncMock(return_value=self.source)),
            patch("services.vectorstore.retrieve_with_rewrite", new=AsyncMock(return_value={"documents": [[self.chunk]]})),
            patch("services.rag.generate_question_from_chunks", new=generate),
            patch(
                "services.session.resolve_quiz_generation_options",
                new=AsyncMock(return_value={
                    "difficulty": "medium",
                    "difficulty_score": 0.5,
                    "prompt_safe_hints": {},
                }),
            ),
            patch(
                "services.learning_evidence.learning_evidence_store.was_seen_in_other_session",
                new=seen,
            ),
            self.assertRaises(TutorVariantGenerationError),
        ):
            await prepare_tutor_variant(self.request, self.task)
        generate.assert_awaited_once()
        seen.assert_awaited_once()
        self.assertEqual(
            seen.await_args.kwargs["question_fingerprint"],
            compute_learning_question_fingerprint(
                "notes.md", question, document_version="version-1"
            ),
        )

    async def test_unavailable_cross_session_history_fails_closed_without_retry(self):
        question = Question(
            question="Which property remains true across every loop iteration?",
            options=["loop invariant", "termination", "mutation", "allocation"],
            answer="loop invariant",
            explanation="The loop invariant remains true across iterations.",
            source=self.chunk,
            type="choice",
        )
        generate = AsyncMock(return_value=QuizResponse(questions=[question]))
        with (
            patch("services.tutor_variants.resolve_variant_source", new=AsyncMock(return_value=self.source)),
            patch("services.vectorstore.retrieve_with_rewrite", new=AsyncMock(return_value={"documents": [[self.chunk]]})),
            patch("services.rag.generate_question_from_chunks", new=generate),
            patch(
                "services.session.resolve_quiz_generation_options",
                new=AsyncMock(return_value={
                    "difficulty": "medium",
                    "difficulty_score": 0.5,
                    "prompt_safe_hints": {},
                }),
            ),
            patch(
                "services.learning_evidence.learning_evidence_store.was_seen_in_other_session",
                new=AsyncMock(side_effect=OSError("history unavailable")),
            ),
            self.assertRaises(TutorVariantGenerationError),
        ):
            await prepare_tutor_variant(self.request, self.task)
        generate.assert_awaited_once()

    async def test_revocation_at_commit_boundary_prevents_quiz_create(self):
        candidate = QuizSession(
            session_id="candidate",
            document_id="notes.md",
            user_id="alice",
            questions=[Question(
                question="Which property remains true across every loop iteration?",
                options=["loop invariant", "termination", "mutation", "allocation"],
                answer="loop invariant",
                explanation="The loop invariant remains true across iterations.",
                source=self.chunk,
                type="choice",
            )],
            user_answers=[],
            status="active",
        )
        create = AsyncMock()
        with (
            patch.object(session_router, "_find_started_quiz", new=AsyncMock(return_value=None)),
            patch.object(session_router, "_bind_learning_path_start", new=AsyncMock(return_value=self.request)),
            patch.object(session_router.quiz_sessions, "create", create),
            patch("services.quiz_concepts.current_material_version", new=AsyncMock(return_value="version-1")),
            patch("services.tutor_variants.prepare_tutor_variant", new=AsyncMock(return_value=candidate)),
            patch(
                "services.tutor_variants.validate_variant_reference",
                new=AsyncMock(side_effect=TutorVariantConflictError("authorization revoked")),
            ),
            self.assertRaises(HTTPException) as raised,
        ):
            await session_router.start_quiz(
                self.request,
                "variant-commit-boundary-key",
                "alice",
                task={**self.task, "task_id": "tt_new", "subject": "alice"},
            )
        self.assertEqual(raised.exception.status_code, 409)
        create.assert_not_awaited()
