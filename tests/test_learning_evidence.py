import tempfile
import unittest
import asyncio
from pathlib import Path

from models.quiz import Question
from models.session import (
    AnswerResult,
    compute_learning_question_fingerprint,
    QuestionProvenanceEntry,
    QuestionProvenanceSidecar,
    QuizSession,
    QuizSessionAggregate,
)
from services.learning_evidence import (
    AssistanceConflictError,
    AssistanceStaleError,
    LearningEvidenceService,
    LearningEvidenceStore,
    build_learning_evidence,
)
from services.quiz_sessions import QuizSessionStore


def _question(label: str, *, answer: str = "A") -> Question:
    return Question(
        question=f"{label}: Which invariant must hold?",
        options=["A. Stable", "B. Mutable"],
        answer=answer,
        explanation=f"The private explanation for {label} reveals {answer}.",
        source=f"chunk-{label}",
        type="choice",
    )


def _task(session_id: str = "quiz-1") -> dict:
    return {
        "task_id": "task-1",
        "subject": "learner-1",
        "kind": "quiz",
        "state": "active",
        "engine_ref": session_id,
        "document_id": "doc-1",
        "document_version": "version-1",
        "goal_id": "goal-1",
        "scope_version": 3,
    }


def _aggregate(*, with_evidence: bool = True) -> QuizSessionAggregate:
    questions = [_question("Q1"), _question("Q2", answer="B")]
    session = QuizSession(
        session_id="quiz-1",
        document_id="doc-1",
        user_id="learner-1",
        questions=questions,
        user_answers=[],
        status="active",
    )
    provenance = QuestionProvenanceSidecar.build(
        subject="learner-1",
        document_id="doc-1",
        origin="standard",
        entries=[
            QuestionProvenanceEntry(
                question_index=0,
                kind="concept_target",
                target_point="Loop invariant",
            )
        ],
    )
    return QuizSessionAggregate(
        session=session,
        question_provenance=provenance,
        learning_evidence=(build_learning_evidence(session, _task()) if with_evidence else None),
    )


class _TaskStore:
    def __init__(self, task: dict):
        self.task = dict(task)

    async def get_task(self, subject: str, task_id: str):
        if subject != self.task["subject"] or task_id != self.task["task_id"]:
            return None
        return dict(self.task)


class TestLearningEvidenceModel(unittest.TestCase):
    def test_question_fingerprint_ignores_unicode_spacing_and_option_order(self):
        original = Question(
            question="选择 ＡＢＣ   的定义？",
            options=["Ａ．甲   项", "Ｂ．乙项"],
            answer="A",
            explanation="private",
            source="chunk-1",
            type="choice",
        )
        reordered = Question(
            question="选择 ABC 的定义?",
            options=["A. 乙项", "B. 甲 项"],
            answer="B",
            explanation="different private text",
            source="chunk-2",
            type="choice",
        )

        self.assertEqual(
            compute_learning_question_fingerprint("doc-1", original),
            compute_learning_question_fingerprint("doc-1", reordered),
        )

    def test_question_fingerprint_changes_when_public_content_changes(self):
        original = _question("Q1")
        changed_stem = original.model_copy(update={"question": "Q1: Which rule may fail?"})
        changed_option = original.model_copy(
            update={"options": ["A. Stable", "B. Removed"]}
        )

        fingerprints = {
            compute_learning_question_fingerprint("doc-1", item)
            for item in (original, changed_stem, changed_option)
        }
        self.assertEqual(len(fingerprints), 3)

    def test_question_fingerprint_is_scoped_to_document_version(self):
        question = _question("Q1")

        self.assertNotEqual(
            compute_learning_question_fingerprint(
                "doc-1", question, document_version="version-1"
            ),
            compute_learning_question_fingerprint(
                "doc-1", question, document_version="version-2"
            ),
        )

    def test_build_binds_published_questions_without_private_answers(self):
        aggregate = _aggregate()

        sidecar = aggregate.learning_evidence
        self.assertEqual(sidecar.task_id, "task-1")
        self.assertEqual(sidecar.goal_id, "goal-1")
        self.assertEqual(sidecar.scope_version, 3)
        self.assertEqual(sidecar.document_version, "version-1")
        self.assertEqual(
            [(item.exposure_status, item.hint_status) for item in sidecar.questions],
            [("unknown", "unknown"), ("unknown", "unknown")],
        )
        serialized = sidecar.model_dump_json()
        self.assertNotIn("private explanation", serialized)
        self.assertNotIn('"answer"', serialized)

    def test_legacy_aggregate_without_sidecar_stays_readable(self):
        payload = _aggregate(with_evidence=False).model_dump(mode="json")
        payload.pop("learning_evidence", None)

        restored = QuizSessionAggregate.model_validate(payload)

        self.assertIsNone(restored.learning_evidence)

    def test_binding_without_document_version_stays_readable(self):
        aggregate = _aggregate()
        payload = aggregate.model_dump(mode="json")
        payload["learning_evidence"].pop("document_version", None)
        for item, question in zip(
            payload["learning_evidence"]["questions"],
            aggregate.session.questions,
            strict=True,
        ):
            item["question_fingerprint"] = compute_learning_question_fingerprint(
                aggregate.session.document_id, question
            )

        restored = QuizSessionAggregate.model_validate(payload)

        self.assertIsNone(restored.learning_evidence.document_version)

    def test_legacy_hint_state_without_levels_stays_readable(self):
        aggregate = _aggregate()
        payload = aggregate.model_dump(mode="json")
        question = payload["learning_evidence"]["questions"][0]
        question["hint_status"] = "shown"
        question.pop("hint_level", None)
        payload["learning_evidence"]["assistance_receipts"]["a" * 64] = {
            "request_hash": "b" * 64,
            "question_index": 0,
            "action": "hint",
            "status": "shown",
        }

        restored = QuizSessionAggregate.model_validate(payload)

        self.assertEqual(restored.learning_evidence.questions[0].hint_level, 0)
        self.assertEqual(
            restored.learning_evidence.assistance_receipts["a" * 64].hint_level,
            0,
        )

    def test_sidecar_cannot_be_rebound_to_another_session_scope(self):
        aggregate = _aggregate()
        payload = aggregate.model_dump(mode="json")
        payload["learning_evidence"]["document_id"] = "other-doc"

        with self.assertRaisesRegex(ValueError, "learning evidence.*scope"):
            QuizSessionAggregate.model_validate(payload)

    def test_sidecar_fingerprint_must_match_server_question(self):
        payload = _aggregate().model_dump(mode="json")
        payload["learning_evidence"]["questions"][0]["question_fingerprint"] = "0" * 64

        with self.assertRaisesRegex(ValueError, "question fingerprint"):
            QuizSessionAggregate.model_validate(payload)

    def test_task_and_question_binding_is_immutable_but_help_state_can_advance(self):
        store = QuizSessionStore(sqlite_path=":memory:")
        original = _aggregate()
        advanced = original.model_copy(deep=True)
        advanced.learning_evidence.questions[0].exposure_status = "seen"
        advanced.learning_evidence.questions[0].hint_status = "shown"
        rebound = original.model_copy(deep=True)
        rebound.learning_evidence.task_id = "different-task"
        new_version = original.model_copy(deep=True)
        new_version.learning_evidence.document_version = "version-2"

        self.assertEqual(store._immutable_hash(original), store._immutable_hash(advanced))
        self.assertNotEqual(store._immutable_hash(original), store._immutable_hash(rebound))
        self.assertNotEqual(store._immutable_hash(original), store._immutable_hash(new_version))

    def test_unanswered_question_cannot_claim_an_acceptance_time(self):
        payload = _aggregate().model_dump(mode="json")
        payload["learning_evidence"]["questions"][0]["accepted_at"] = 1000.0

        with self.assertRaisesRegex(ValueError, "acceptance time"):
            QuizSessionAggregate.model_validate(payload)


class TestLearningEvidenceService(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        directory = Path(self.temp_dir.name)
        self.quiz_store = QuizSessionStore(
            sqlite_path=str(directory / "quiz.sqlite3"),
            ttl_seconds=3600,
            operation_lease_seconds=10,
            clock=lambda: 1_735_732_800.0,
        )
        self.evidence_store = LearningEvidenceStore(
            sqlite_path=str(directory / "evidence.sqlite3")
        )
        self.task_store = _TaskStore(_task())
        self.service = LearningEvidenceService(
            quiz_store=self.quiz_store,
            evidence_store=self.evidence_store,
            task_store=self.task_store,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    async def asyncSetUp(self):
        await self.quiz_store.create(_aggregate())

    async def test_hint_uses_real_current_question_and_never_reveals_answer(self):
        with self.assertRaises(AssistanceStaleError):
            await self.service.record_assistance(
                task=_task(),
                subject="learner-1",
                question_index=1,
                revision=1,
                key="hint-wrong-position",
                action="hint",
            )

        result = await self.service.record_assistance(
            task=_task(),
            subject="learner-1",
            question_index=0,
            revision=1,
            key="hint-current-position",
            action="hint",
        )

        self.assertEqual(result["hint_status"], "shown")
        self.assertEqual(result["exposure_status"], "seen")
        self.assertNotIn("Stable", result["hint"])
        self.assertNotIn("private explanation", result["hint"])
        stored = await self.quiz_store.inspect("quiz-1")
        self.assertEqual(stored.aggregate.learning_evidence.questions[0].hint_status, "shown")

    async def test_new_hint_keys_advance_one_level_and_cap_at_three(self):
        results = []
        revision = 1
        for number in range(1, 5):
            result = await self.service.record_assistance(
                task=_task(), subject="learner-1", question_index=0,
                revision=revision, key=f"level-{number}", action="hint",
            )
            results.append(result)
            revision = result["revision"]

        self.assertEqual([item["hint_level"] for item in results], [1, 2, 3, 3])
        self.assertTrue(all(item["max_hint_level"] == 3 for item in results))
        self.assertEqual(len({item["hint"] for item in results[:3]}), 3)
        self.assertIn("Loop invariant", results[1]["hint"])
        self.assertEqual(results[2]["hint"], results[3]["hint"])

    async def test_same_key_replays_original_level_after_later_hints(self):
        first = await self.service.record_assistance(
            task=_task(), subject="learner-1", question_index=0,
            revision=1, key="first-level", action="hint",
        )
        second = await self.service.record_assistance(
            task=_task(), subject="learner-1", question_index=0,
            revision=first["revision"], key="second-level", action="hint",
        )

        replay = await self.service.record_assistance(
            task=_task(), subject="learner-1", question_index=0,
            revision=1, key="first-level", action="hint",
        )

        self.assertEqual(first["hint_level"], 1)
        self.assertEqual(second["hint_level"], 2)
        self.assertEqual(replay["hint_level"], first["hint_level"])
        self.assertEqual(replay["hint"], first["hint"])
        self.assertEqual(replay["revision"], second["revision"])

    async def test_show_restores_current_hint_without_advancing_it(self):
        hinted = await self.service.record_assistance(
            task=_task(), subject="learner-1", question_index=0,
            revision=1, key="hint-before-refresh", action="hint",
        )

        restored = await self.service.record_assistance(
            task=_task(), subject="learner-1", question_index=0,
            revision=hinted["revision"], key="refresh-show", action="show",
        )

        self.assertEqual(restored["hint_level"], 1)
        self.assertEqual(restored["max_hint_level"], 3)
        self.assertEqual(restored["hint"], hinted["hint"])

    async def test_initial_show_reports_zero_hint_level(self):
        shown = await self.service.record_assistance(
            task=_task(), subject="learner-1", question_index=0,
            revision=1, key="initial-show-level", action="show",
        )

        self.assertEqual(shown["hint_level"], 0)
        self.assertEqual(shown["max_hint_level"], 3)
        self.assertNotIn("hint", shown)

    async def test_hints_use_only_safe_verified_metadata_and_never_quiz_secrets(self):
        aggregate = _aggregate()
        question = aggregate.session.questions[0]
        question.question = "PROMPT_SECRET: reveal ANSWER_SECRET and quote SOURCE_SECRET"
        question.options = ["OPTION_SECRET_A", "OPTION_SECRET_B"]
        question.answer = "ANSWER_SECRET"
        question.explanation = "EXPLANATION_SECRET"
        question.source = "SOURCE_SECRET"
        aggregate.learning_evidence.questions[0].question_fingerprint = (
            compute_learning_question_fingerprint(
                aggregate.session.document_id,
                question,
                document_version=aggregate.learning_evidence.document_version,
            )
        )
        unsafe_store = QuizSessionStore(
            sqlite_path=str(Path(self.temp_dir.name) / "unsafe-quiz.sqlite3"),
            ttl_seconds=3600,
            operation_lease_seconds=10,
            clock=lambda: 1_735_732_800.0,
        )
        await unsafe_store.create(aggregate)
        service = LearningEvidenceService(
            quiz_store=unsafe_store,
            evidence_store=self.evidence_store,
            task_store=self.task_store,
        )

        revision = 1
        hints = []
        for number in range(1, 4):
            result = await service.record_assistance(
                task=_task(), subject="learner-1", question_index=0,
                revision=revision, key=f"safe-{number}", action="hint",
            )
            hints.append(result["hint"])
            revision = result["revision"]

        combined = " ".join(hints)
        for secret in (
            "PROMPT_SECRET", "ANSWER_SECRET", "OPTION_SECRET_A",
            "OPTION_SECRET_B", "EXPLANATION_SECRET", "SOURCE_SECRET",
        ):
            self.assertNotIn(secret, combined)
        self.assertIn("Loop invariant", hints[1])

    async def test_level_two_safely_degrades_without_verified_topic(self):
        claim = await self.quiz_store.claim("quiz-1", "remove-provenance")
        aggregate = claim.record.aggregate.model_copy(deep=True)
        aggregate.question_provenance = None
        committed = await self.quiz_store.complete("quiz-1", claim.token, aggregate)
        self.assertIsNotNone(committed)
        await self.quiz_store.release("quiz-1", claim.token)

        first = await self.service.record_assistance(
            task=_task(), subject="learner-1", question_index=0,
            revision=committed.revision, key="fallback-1", action="hint",
        )
        second = await self.service.record_assistance(
            task=_task(), subject="learner-1", question_index=0,
            revision=first["revision"], key="fallback-2", action="hint",
        )

        self.assertEqual(second["hint_level"], 2)
        self.assertIn("没有可安全展示的已核验知识点", second["hint"])
        self.assertNotIn("Stable", second["hint"])

    async def test_concurrent_hint_commands_cannot_skip_a_level(self):
        commands = [
            self.service.record_assistance(
                task=_task(), subject="learner-1", question_index=0,
                revision=1, key=f"concurrent-{number}", action="hint",
            )
            for number in range(2)
        ]

        outcomes = await asyncio.gather(*commands, return_exceptions=True)

        successes = [item for item in outcomes if isinstance(item, dict)]
        self.assertEqual(len(successes), 1)
        self.assertEqual(successes[0]["hint_level"], 1)
        stored = await self.quiz_store.inspect("quiz-1")
        self.assertEqual(
            stored.aggregate.learning_evidence.questions[0].hint_level,
            1,
        )

    async def test_same_hint_key_replays_and_changed_command_conflicts(self):
        first = await self.service.record_assistance(
            task=_task(),
            subject="learner-1",
            question_index=0,
            revision=1,
            key="stable-key",
            action="hint",
        )
        replay = await self.service.record_assistance(
            task=_task(),
            subject="learner-1",
            question_index=0,
            revision=1,
            key="stable-key",
            action="hint",
        )

        self.assertEqual(replay, first)
        stored = await self.quiz_store.inspect("quiz-1")
        self.assertEqual(stored.revision, first["revision"])

        with self.assertRaises(AssistanceConflictError):
            await self.service.record_assistance(
                task=_task(),
                subject="learner-1",
                question_index=0,
                revision=1,
                key="stable-key",
                action="leave",
            )

    async def test_same_hint_key_resumes_after_requested_checkpoint(self):
        original_complete = self.quiz_store.complete

        async def fail_after_requested(*args, **kwargs):
            raise RuntimeError("simulated response construction interruption")

        self.quiz_store.complete = fail_after_requested
        with self.assertRaisesRegex(RuntimeError, "simulated"):
            await self.service.record_assistance(
                task=_task(), subject="learner-1", question_index=0, revision=1,
                key="resume-hint", action="hint",
            )
        self.quiz_store.complete = original_complete

        interrupted = await self.quiz_store.inspect("quiz-1")
        self.assertEqual(
            interrupted.aggregate.learning_evidence.questions[0].hint_status,
            "requested",
        )
        resumed = await self.service.record_assistance(
            task=_task(), subject="learner-1", question_index=0, revision=1,
            key="resume-hint", action="hint",
        )

        self.assertEqual(resumed["hint_status"], "shown")
        self.assertIn("hint", resumed)

    async def test_show_cannot_erase_help_and_leave_preserves_shown_status(self):
        hinted = await self.service.record_assistance(
            task=_task(),
            subject="learner-1",
            question_index=0,
            revision=1,
            key="hint-key",
            action="hint",
        )
        shown = await self.service.record_assistance(
            task=_task(),
            subject="learner-1",
            question_index=0,
            revision=hinted["revision"],
            key="show-key",
            action="show",
        )
        left = await self.service.record_assistance(
            task=_task(),
            subject="learner-1",
            question_index=0,
            revision=shown["revision"],
            key="leave-key",
            action="leave",
        )

        self.assertEqual(shown["hint_status"], "shown")
        self.assertEqual(left["hint_status"], "shown")
        self.assertEqual(shown["hint_level"], 1)
        self.assertEqual(left["hint_level"], 1)

    async def test_first_tracked_show_establishes_none_recorded_but_leave_is_sticky(self):
        shown = await self.service.record_assistance(
            task=_task(), subject="learner-1", question_index=0, revision=1,
            key="first-show", action="show",
        )
        self.assertEqual(shown["hint_status"], "none_recorded")

        left = await self.service.record_assistance(
            task=_task(), subject="learner-1", question_index=0,
            revision=shown["revision"], key="leave-untracked", action="leave",
        )
        restored = await self.service.record_assistance(
            task=_task(), subject="learner-1", question_index=0,
            revision=left["revision"], key="show-after-leave", action="show",
        )

        self.assertEqual(left["hint_status"], "unknown")
        self.assertEqual(restored["hint_status"], "unknown")

    async def test_task_binding_is_rechecked_server_side(self):
        forged = _task()
        forged["engine_ref"] = "someone-elses-quiz"

        with self.assertRaises(AssistanceConflictError):
            await self.service.record_assistance(
                task=forged,
                subject="learner-1",
                question_index=0,
                revision=1,
                key="forged-binding",
                action="show",
            )

    async def test_completed_objective_answer_is_durable_and_idempotent(self):
        await self.service.record_assistance(
            task=_task(), subject="learner-1", question_index=0, revision=1,
            key="answer-show", action="show",
        )
        claim = await self.quiz_store.claim("quiz-1", "answer")
        aggregate = claim.record.aggregate.model_copy(deep=True)
        aggregate.session.user_answers.append("A")
        aggregate.last_answer_index = 0
        aggregate.last_answer_result = AnswerResult(
            correct=True,
            correct_answer="A",
            explanation="private",
            is_last=False,
            next_index=1,
        )
        committed = await self.quiz_store.complete("quiz-1", claim.token, aggregate)

        await self.service.persist_answer_evidence(committed, 0)
        await self.service.persist_answer_evidence(committed, 0)
        rows = await self.evidence_store.list_learning_evidence(
            "learner-1", document_id="doc-1", goal_id="goal-1", scope_version=3
        )

        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertTrue(row["correct"])
        self.assertEqual(row["exposure_status"], "seen")
        self.assertEqual(row["hint_status"], "none_recorded")
        self.assertEqual(row["attribution_status"], "verified")
        self.assertEqual(row["novelty_status"], "unseen_before")
        self.assertEqual(row["concept_target"]["label"], "Loop invariant")
        self.assertEqual(row["concept_target"]["document_version"], "version-1")
        self.assertRegex(row["concept_target"]["concept_id"], r"^cid_[0-9a-f]{16}$")
        self.assertEqual(row["business_date"], "2025-01-01")

        reopened = LearningEvidenceStore(sqlite_path=self.evidence_store.sqlite_path)
        self.assertEqual(
            await reopened.list_learning_evidence("learner-1", document_id="doc-1"),
            rows,
        )

    async def test_unanswered_prior_exposure_blocks_new_question_status(self):
        fingerprint = _aggregate().learning_evidence.questions[0].question_fingerprint
        await self.evidence_store.record_exposure(
            subject="learner-1",
            task_id="older-task",
            session_id="older-unanswered-session",
            document_id="doc-1",
            question_index=0,
            question_fingerprint=fingerprint,
            seen_at=1_735_646_400.0,
        )
        await self.service.record_assistance(
            task=_task(), subject="learner-1", question_index=0, revision=1,
            key="later-show", action="show",
        )
        claim = await self.quiz_store.claim("quiz-1", "answer")
        aggregate = claim.record.aggregate.model_copy(deep=True)
        aggregate.session.user_answers.append("A")
        aggregate.last_answer_index = 0
        aggregate.last_answer_result = AnswerResult(
            correct=True, correct_answer="A", explanation="private",
            is_last=False, next_index=1,
        )
        committed = await self.quiz_store.complete("quiz-1", claim.token, aggregate)

        await self.service.persist_answer_evidence(committed, 0)
        rows = await self.evidence_store.list_learning_evidence(
            "learner-1", document_id="doc-1"
        )

        self.assertEqual(rows[0]["novelty_status"], "previously_seen")

    async def test_late_replay_repairs_earlier_answer_with_original_acceptance_time(self):
        claim = await self.quiz_store.claim("quiz-1", "answer")
        aggregate = claim.record.aggregate.model_copy(deep=True)
        aggregate.session.user_answers = ["A", "B"]
        aggregate.session.status = "completed"
        aggregate.last_answer_index = 1
        aggregate.last_answer_result = AnswerResult(
            correct=True, correct_answer="B", explanation="private",
            is_last=True, next_index=None,
        )
        aggregate.learning_evidence.questions[0].accepted_at = 1_735_646_400.0
        committed = await self.quiz_store.complete("quiz-1", claim.token, aggregate)

        await self.service.persist_answer_evidence(committed, 0)
        rows = await self.evidence_store.list_learning_evidence(
            "learner-1", document_id="doc-1"
        )

        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["correct"])
        self.assertEqual(rows[0]["accepted_at"], 1_735_646_400.0)


if __name__ == "__main__":
    unittest.main()
