import asyncio
import unittest
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from main import app
from models.grader import GradingReport, QuestionGrade
from models.quiz import Question, QuizResponse
from models.session import QuestionProvenanceEntry, QuestionProvenanceSidecar
from services.auth import require_user_id
from services.srs import build_session_review_observations


def _question(text: str, *, source: str = "RRF 融合多路排名。") -> Question:
    return Question(
        question=text,
        options=["错误", "正确"],
        answer="正确",
        explanation="原文说明该结论成立。",
        source=source,
        type="choice",
    )


class TestVariantReviewService(unittest.IsolatedAsyncioTestCase):
    async def test_variant_generation_binds_verified_source_and_target(self):
        from models.wrong_questions import WrongEntry
        from services.wrong_questions import prepare_repractice_with_provenance

        entry = WrongEntry(
            entry_id="source-session:0",
            document_id="notes.md",
            question="原题：RRF 是否只保留向量检索结果？",
            options=["错误", "正确"],
            question_type="choice",
            correct_answer="错误",
            explanation="RRF 融合多路排名。",
            user_answer="正确",
            knowledge_gap="RRF 排名融合",
            session_id="source-session",
        )
        generated = QuizResponse(
            questions=[_question("在词法与向量结果顺序不同时，RRF 会融合两份排名吗？")]
        )
        with (
            patch(
                "services.wrong_questions.resolve_due_review_target",
                AsyncMock(
                    return_value={
                        "point": "RRF 排名融合",
                        "source_error_id": entry.entry_id,
                    }
                ),
            ),
            patch(
                "services.wrong_questions._entries_for_due_target",
                AsyncMock(return_value=[entry]),
            ),
            patch(
                "services.vectorstore.retrieve_with_rewrite",
                AsyncMock(return_value={"documents": [["RRF 融合多路排名。"]]}),
            ) as retrieve,
            patch(
                "services.rag.generate_question_from_chunks",
                AsyncMock(return_value=generated),
            ) as call,
        ):
            session, provenance = await prepare_repractice_with_provenance(
                "notes.md",
                user_id="learner",
                due_target_id="due_" + "a" * 32,
                variant=True,
            )

        self.assertNotEqual(session.questions[0].question, entry.question)
        self.assertEqual(session.questions[0].source, "RRF 融合多路排名。")
        self.assertEqual(provenance.entries[0].kind, "variant_review")
        self.assertEqual(provenance.entries[0].source_error_id, entry.entry_id)
        self.assertEqual(provenance.entries[0].target_point, "RRF 排名融合")
        self.assertEqual(retrieve.await_args.kwargs["owner_id"], "learner")
        kwargs = call.await_args.kwargs
        self.assertEqual(kwargs["weak_points"], ["RRF 排名融合"])

    async def test_provider_reusing_original_question_is_rejected(self):
        from models.wrong_questions import WrongEntry
        from services.wrong_questions import (
            VariantReviewGenerationError,
            _build_variant_session,
        )

        original = "RRF 的作用是什么？"
        entry = WrongEntry(
            entry_id="source:0",
            document_id="notes.md",
            question=original,
            question_type="short_answer",
            correct_answer="融合排名",
            explanation="原文依据",
            user_answer="排序",
            knowledge_gap="RRF",
            session_id="source",
        )
        generated = QuizResponse(questions=[_question(original)])
        with (
            patch(
                "services.vectorstore.retrieve_with_rewrite",
                AsyncMock(return_value={"documents": [["RRF 融合排名。"]]}),
            ),
            patch(
                "services.rag.generate_question_from_chunks",
                AsyncMock(return_value=generated),
            ),
        ):
            with self.assertRaises(VariantReviewGenerationError):
                await _build_variant_session("notes.md", "learner", entry, "RRF")

    async def test_cosmetic_and_high_overlap_rewrites_are_rejected(self):
        from models.wrong_questions import WrongEntry
        from services.wrong_questions import (
            VariantReviewGenerationError,
            _build_variant_session,
        )

        entry = WrongEntry(
            entry_id="source:0",
            document_id="notes.md",
            question="RRF 如何融合词法检索与向量检索的排名？",
            question_type="short_answer",
            correct_answer="按名次倒数加权",
            explanation="原文依据",
            user_answer="只选向量结果",
            knowledge_gap="RRF 排名融合",
            session_id="source",
        )
        near_duplicates = [
            "请回答：RRF 如何融合词法检索与向量检索的排名？！",
            "RRF 如何融合词法检索和向量检索的排名，并说明原因？",
        ]
        for candidate in near_duplicates:
            generated = QuizResponse(questions=[_question(candidate)])
            with (
                patch(
                    "services.vectorstore.retrieve_with_rewrite",
                    AsyncMock(return_value={"documents": [["RRF 融合多路排名。"]]}),
                ),
                patch(
                    "services.rag.generate_question_from_chunks",
                    AsyncMock(return_value=generated),
                ),
            ):
                with self.subTest(candidate=candidate):
                    with self.assertRaises(VariantReviewGenerationError):
                        await _build_variant_session(
                            "notes.md", "learner", entry, "RRF 排名融合"
                        )

    async def test_question_must_share_content_with_target_or_retrieved_text(self):
        from models.wrong_questions import WrongEntry
        from services.wrong_questions import (
            VariantReviewGenerationError,
            _build_variant_session,
        )

        entry = WrongEntry(
            entry_id="source:0",
            document_id="notes.md",
            question="RRF 的用途是什么？",
            question_type="choice",
            options=["融合排名", "保存向量"],
            correct_answer="融合排名",
            explanation="原文依据",
            user_answer="保存向量",
            knowledge_gap="RRF 排名融合",
            session_id="source",
        )
        unrelated = _question("法国的首都是巴黎吗？", source="RRF 融合多路排名。")
        unrelated.options = ["巴黎", "伦敦"]
        unrelated.answer = "巴黎"
        generated = QuizResponse(questions=[unrelated])
        with (
            patch(
                "services.vectorstore.retrieve_with_rewrite",
                AsyncMock(return_value={"documents": [["RRF 融合多路排名。"]]}),
            ),
            patch(
                "services.rag.generate_question_from_chunks",
                AsyncMock(return_value=generated),
            ),
        ):
            with self.assertRaises(VariantReviewGenerationError):
                await _build_variant_session(
                    "notes.md", "learner", entry, "RRF 排名融合"
                )

        boilerplate = _question("根据材料，以下哪个选项正确？", source="RRF 融合多路排名。")
        boilerplate.options = ["选项甲", "选项乙"]
        boilerplate.answer = "选项甲"
        with (
            patch(
                "services.vectorstore.retrieve_with_rewrite",
                AsyncMock(return_value={"documents": [["RRF 融合多路排名。"]]}),
            ),
            patch(
                "services.rag.generate_question_from_chunks",
                AsyncMock(return_value=QuizResponse(questions=[boilerplate])),
            ),
        ):
            with self.assertRaises(VariantReviewGenerationError):
                await _build_variant_session(
                    "notes.md", "learner", entry, "RRF 排名融合"
                )

    async def test_variant_requires_retrieved_source_evidence(self):
        from models.wrong_questions import WrongEntry
        from services.wrong_questions import (
            VariantReviewGenerationError,
            _build_variant_session,
        )

        entry = WrongEntry(
            entry_id="source:0",
            document_id="notes.md",
            question="原题",
            question_type="short_answer",
            correct_answer="答案",
            explanation="原文依据",
            user_answer="错误",
            knowledge_gap="目标概念",
            session_id="source",
        )
        generate = AsyncMock()
        with (
            patch(
                "services.vectorstore.retrieve_with_rewrite",
                AsyncMock(return_value={"documents": [[]]}),
            ),
            patch("services.rag.generate_question_from_chunks", generate),
        ):
            with self.assertRaises(VariantReviewGenerationError):
                await _build_variant_session(
                    "notes.md", "learner", entry, "目标概念"
                )
        generate.assert_not_awaited()

    async def test_short_question_stem_is_not_accepted_as_concept_target(self):
        from models.wrong_questions import WrongEntry
        from services.wrong_questions import (
            VariantReviewGenerationError,
            _build_variant_session,
        )

        entry = WrongEntry(
            entry_id="source:0",
            document_id="notes.md",
            question="RRF 的作用是什么？",
            question_type="short_answer",
            correct_answer="融合排名",
            explanation="原文依据",
            user_answer="排序",
            knowledge_gap="RRF 的作用是什么？",
            session_id="source",
        )
        retrieve = AsyncMock()
        with patch("services.vectorstore.retrieve_with_rewrite", retrieve):
            with self.assertRaises(VariantReviewGenerationError):
                await _build_variant_session(
                    "notes.md", "learner", entry, "RRF 的作用是什么？"
                )
        retrieve.assert_not_awaited()

    async def test_mark_variant_availability_batches_sources_and_documents(self):
        from services.wrong_questions import mark_variant_availability

        def raw(document_id, question, gap):
            return {
                "document_id": document_id,
                "question": question,
                "options": ["A", "B"],
                "question_type": "choice",
                "correct_answer": "A",
                "explanation": "依据",
                "user_answer": "B",
                "knowledge_gap": gap,
                "session_id": "source",
            }

        error_rows = [
            SimpleNamespace(
                key="source-a", value=raw("a.md", "RRF 如何融合排名？", "RRF 排名融合")
            ),
            SimpleNamespace(
                key="source-b", value=raw("b.md", "TCP 窗口是什么？", "TCP 窗口是什么？")
            ),
            SimpleNamespace(
                key="source-deleted",
                value=raw("deleted.md", "链式法则如何传播梯度？", "链式法则"),
            ),
        ]
        rows = [
            {
                "document_id": "a.md",
                "point": "RRF 排名融合",
                "source_error_id": "source-a",
            },
            {"document_id": "a.md", "point": "RRF 排名融合"},
            {
                "document_id": "b.md",
                "point": "TCP 窗口是什么？",
                "source_error_id": "source-b",
            },
            {"document_id": "missing.md", "point": "不存在的知识点"},
            {
                "document_id": "deleted.md",
                "point": "链式法则",
                "source_error_id": "source-deleted",
            },
        ]
        store_read = AsyncMock(return_value=error_rows)
        checked_documents: list[str] = []

        async def ensure(document_id, *, owner_id):
            self.assertEqual(owner_id, "learner")
            checked_documents.append(document_id)
            if document_id == "deleted.md":
                raise RuntimeError("deleted")

        with (
            patch("services.wrong_questions.memory_service._run_store_io", store_read),
            patch(
                "services.wrong_questions.get_concept_identity_state",
                AsyncMock(return_value={}),
            ),
            patch("services.vectorstore.ensure_document_available", ensure),
        ):
            await mark_variant_availability("learner", rows)

        self.assertEqual(
            [row["variant_available"] for row in rows],
            [True, True, False, False, False],
        )
        store_read.assert_awaited_once()
        self.assertEqual(
            sorted(checked_documents),
            ["a.md", "b.md", "deleted.md", "missing.md"],
        )

    async def test_variant_advances_evidence_without_resolving_original_error(self):
        from services.memory import get_bank_events, write_episodic_memory

        user_id = f"variant-user-{uuid.uuid4()}"
        document_id = "notes.md"
        original = _question("RRF 的作用是什么？")
        wrong = GradingReport(
            session_id="original-session",
            total=1,
            correct=0,
            score=0.0,
            grades=[
                QuestionGrade(
                    index=0,
                    question=original.question,
                    user_answer="错误",
                    correct_answer="正确",
                    is_correct=False,
                    knowledge_gap="RRF 排名融合",
                )
            ],
        )
        await write_episodic_memory(
            user_id, wrong, document_id, questions=[original]
        )

        variant = _question("词法和向量检索冲突时，RRF 是否融合两份排名？")
        correct = GradingReport(
            session_id="variant-session",
            total=1,
            correct=1,
            score=1.0,
            grades=[
                QuestionGrade(
                    index=0,
                    question=variant.question,
                    user_answer="正确",
                    correct_answer="正确",
                    is_correct=True,
                )
            ],
        )
        provenance = QuestionProvenanceSidecar.build(
            subject=user_id,
            document_id=document_id,
            origin="wrong_question",
            entries=[
                QuestionProvenanceEntry(
                    question_index=0,
                    kind="variant_review",
                    source_error_id="original-session:0",
                    target_point="RRF 排名融合",
                )
            ],
        )
        await write_episodic_memory(
            user_id,
            correct,
            document_id,
            questions=[variant],
            session_origin="wrong_question",
            question_provenance=provenance,
        )

        errors = await get_bank_events(
            user_id, "error_log", ["original-session:0"]
        )
        self.assertNotIn("resolved_at", errors["original-session:0"])
        sources = await get_bank_events(
            user_id, "session_sources", ["variant-session"]
        )
        observation = sources["variant-session"]["review_observations"][0]
        self.assertEqual(observation["evidence_kind"], "variant")
        self.assertTrue(observation["passed"])


class TestVariantReviewEvidence(unittest.TestCase):
    def test_variant_produces_concept_evidence_without_original_resolution_id(self):
        question = _question("新情境题")
        report = GradingReport(
            session_id="variant-session",
            total=1,
            correct=1,
            score=1.0,
            grades=[
                QuestionGrade(
                    index=0,
                    question=question.question,
                    user_answer="正确",
                    correct_answer="正确",
                    is_correct=True,
                )
            ],
        )
        provenance = QuestionProvenanceSidecar.build(
            subject="learner",
            document_id="notes.md",
            origin="wrong_question",
            entries=[
                QuestionProvenanceEntry(
                    question_index=0,
                    kind="variant_review",
                    source_error_id="original:0",
                    target_point="RRF 排名融合",
                )
            ],
        )
        observations, unprovable = build_session_review_observations(
            user_id="learner",
            document_id="notes.md",
            session_origin="wrong_question",
            report=report,
            questions=[question],
            question_provenance=provenance,
            verified_errors_by_id={
                "original:0": {
                    "document_id": "notes.md",
                    "question": "原题",
                    "knowledge_gap": "RRF 排名融合",
                }
            },
            observed_at="2026-12-25T00:00:00+00:00",
            review_date="2026-12-25",
        )

        self.assertEqual(unprovable, 0)
        self.assertEqual(len(observations), 1)
        self.assertEqual(observations[0]["point"], "RRF 排名融合")
        self.assertEqual(observations[0]["evidence_kind"], "variant")
        self.assertIsNone(observations[0]["source_error_id"])


class TestVariantReviewHttp(unittest.TestCase):
    def setUp(self):
        self.user_id = f"variant-http-{uuid.uuid4()}"
        app.dependency_overrides[require_user_id] = lambda: self.user_id
        self.client = TestClient(app, raise_server_exceptions=False)

    def tearDown(self):
        self.client.close()
        app.dependency_overrides.pop(require_user_id, None)

    def test_variant_requires_due_target(self):
        response = self.client.post(
            "/wrong-questions/notes.md/practice",
            json={"variant": True},
        )
        self.assertEqual(response.status_code, 422, response.text)

    def test_variant_flag_is_forwarded_and_participates_in_start_identity(self):
        from models.session import QuizSession
        import routers.wrong_questions as router
        from services.quiz_sessions import QuizSessionStore
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tempdir:
            store = QuizSessionStore(sqlite_path=str(Path(tempdir) / "quiz.sqlite3"))
            session = QuizSession(
                session_id=f"variant-{uuid.uuid4()}",
                document_id="notes.md",
                user_id=self.user_id,
                questions=[_question("变式题")],
                user_answers=[],
                status="active",
            )
            provenance = QuestionProvenanceSidecar.build(
                subject=self.user_id,
                document_id="notes.md",
                origin="wrong_question",
                entries=[
                    QuestionProvenanceEntry(
                        question_index=0,
                        kind="variant_review",
                        source_error_id="source:0",
                        target_point="RRF",
                    )
                ],
            )
            prepare = AsyncMock(return_value=(session, provenance))
            payload = {"due_target_id": "due_" + "b" * 32, "variant": True}
            headers = {"Idempotency-Key": "variant-start-key"}
            with (
                patch.object(router, "quiz_sessions", store),
                patch.object(router, "prepare_repractice_with_provenance", prepare),
            ):
                first = self.client.post(
                    "/wrong-questions/notes.md/practice", json=payload, headers=headers
                )
                replay = self.client.post(
                    "/wrong-questions/notes.md/practice", json=payload, headers=headers
                )
                mismatch = self.client.post(
                    "/wrong-questions/notes.md/practice",
                    json={**payload, "variant": False},
                    headers=headers,
                )

        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(replay.json(), first.json())
        self.assertEqual(mismatch.status_code, 409, mismatch.text)
        self.assertTrue(prepare.await_args.kwargs["variant"])

    def test_submit_and_replay_persist_one_variant_evidence_without_resolving_source(self):
        import routers.session as session_router
        import routers.wrong_questions as wrong_router
        from services.memory import get_bank_events, write_episodic_memory
        from services.quiz_sessions import QuizSessionStore
        from pathlib import Path
        import tempfile

        document_id = "integration-notes.md"
        original = _question("RRF 是否只使用一路检索？")
        wrong = GradingReport(
            session_id="integration-source",
            total=1,
            correct=0,
            score=0.0,
            grades=[
                QuestionGrade(
                    index=0,
                    question=original.question,
                    user_answer="正确",
                    correct_answer="正确",
                    is_correct=False,
                    knowledge_gap="RRF 排名融合",
                )
            ],
        )
        asyncio.run(
            write_episodic_memory(
                self.user_id, wrong, document_id, questions=[original]
            )
        )

        variant = _question("两路检索排名冲突时，RRF 会融合结果吗？")
        from models.session import QuizSession

        session = QuizSession(
            session_id=f"variant-integration-{uuid.uuid4()}",
            document_id=document_id,
            user_id=self.user_id,
            questions=[variant],
            user_answers=[],
            status="active",
        )
        provenance = QuestionProvenanceSidecar.build(
            subject=self.user_id,
            document_id=document_id,
            origin="wrong_question",
            entries=[
                QuestionProvenanceEntry(
                    question_index=0,
                    kind="variant_review",
                    source_error_id="integration-source:0",
                    target_point="RRF 排名融合",
                )
            ],
        )
        prepare = AsyncMock(return_value=(session, provenance))
        payload = {"due_target_id": "due_" + "c" * 32, "variant": True}
        with tempfile.TemporaryDirectory() as tempdir:
            store = QuizSessionStore(sqlite_path=str(Path(tempdir) / "quiz.sqlite3"))
            with (
                patch.object(wrong_router, "quiz_sessions", store),
                patch.object(session_router, "quiz_sessions", store),
                patch.object(
                    wrong_router, "prepare_repractice_with_provenance", prepare
                ),
            ):
                started = self.client.post(
                    f"/wrong-questions/{document_id}/practice",
                    json=payload,
                    headers={"Idempotency-Key": "integration-variant-start"},
                )
                self.assertEqual(started.status_code, 200, started.text)
                session_id = started.json()["session_id"]
                answer_path = f"/session/{session_id}/answer"
                headers = {"Idempotency-Key": "integration-variant-answer"}
                submitted = self.client.post(
                    answer_path,
                    json={"answer": "正确", "question_index": 0},
                    headers=headers,
                )
                replay = self.client.post(
                    answer_path,
                    json={"answer": "正确", "question_index": 0},
                    headers=headers,
                )
                result = self.client.get(f"/session/{session_id}/result")

        self.assertEqual(submitted.status_code, 200, submitted.text)
        self.assertEqual(replay.json(), submitted.json())
        self.assertEqual(result.status_code, 200, result.text)
        source = asyncio.run(
            get_bank_events(self.user_id, "session_sources", [session_id])
        )[session_id]
        self.assertEqual(len(source["review_observations"]), 1)
        self.assertEqual(
            source["review_observations"][0]["evidence_kind"], "variant"
        )
        errors = asyncio.run(
            get_bank_events(
                self.user_id, "error_log", ["integration-source:0"]
            )
        )
        self.assertNotIn("resolved_at", errors["integration-source:0"])


if __name__ == "__main__":
    unittest.main()
