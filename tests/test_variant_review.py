import asyncio
import json
import unittest
import uuid
from datetime import date
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from main import app
from models.grader import GradingReport, QuestionGrade
from models.quiz import Question, QuizResponse
from models.session import (
    QuestionProvenanceEntry,
    QuestionProvenanceSidecar,
    compute_variant_evidence_sha256,
    compute_variant_question_sha256,
)
from services.auth import require_user_id
from services.srs import (
    apply_session_review_observations,
    build_session_review_observations,
    encode_schedule_key,
    get_due_review_items,
)


def _question(text: str, *, source: str = "RRF 融合多路排名。") -> Question:
    return Question(
        question=text,
        options=["错误", "正确"],
        answer="正确",
        explanation="RRF 融合多路排名，因此该结论成立。",
        source=source,
        type="choice",
    )


def _attested_variant_entry(
    question: Question,
    *,
    source_error_id: str,
    target_point: str,
) -> QuestionProvenanceEntry:
    return QuestionProvenanceEntry(
        question_index=0,
        kind="variant_review",
        source_error_id=source_error_id,
        target_point=target_point,
        variant_question_sha256=compute_variant_question_sha256(question),
        variant_evidence_sha256=compute_variant_evidence_sha256(
            target_point=target_point,
            question=question,
            source_excerpt=question.source,
        ),
        variant_source_excerpt=question.source,
    )


class TestVariantReviewService(unittest.IsolatedAsyncioTestCase):
    async def test_distractor_overlap_cannot_make_unrelated_stem_trustworthy(self):
        """Removing stem-only grounding would admit a database question as RRF evidence."""
        from models.wrong_questions import WrongEntry
        from services.wrong_questions import (
            VariantReviewGenerationError,
            _build_variant_session,
        )

        entry = WrongEntry(
            entry_id="source:0",
            document_id="notes.md",
            question="RRF 如何融合多路检索排名？",
            options=["按名次倒数加权", "只保留向量结果"],
            question_type="choice",
            correct_answer="按名次倒数加权",
            explanation="RRF 对多路排名进行融合。",
            user_answer="只保留向量结果",
            knowledge_gap="RRF 排名融合",
            session_id="source",
        )
        unrelated = Question(
            question="下列哪项是关系数据库？",
            options=["MySQL", "RRF"],
            answer="MySQL",
            explanation="MySQL 是关系数据库。",
            source="RRF 融合多路排名，并按名次倒数加权。",
            type="choice",
        )
        with (
            patch(
                "services.vectorstore.retrieve_with_rewrite",
                AsyncMock(return_value={"documents": [[unrelated.source]]}),
            ),
            patch(
                "services.rag.generate_question_from_chunks",
                AsyncMock(return_value=QuizResponse(questions=[unrelated])),
            ),
        ):
            with self.assertRaisesRegex(VariantReviewGenerationError, "题干"):
                await _build_variant_session(
                    "notes.md", "learner", entry, "RRF 排名融合"
                )

    async def test_answer_and_explanation_must_be_grounded_in_selected_excerpt(self):
        """A grounded stem alone must not attest an invented answer or explanation."""
        from models.wrong_questions import WrongEntry
        from services.wrong_questions import (
            VariantReviewGenerationError,
            _build_variant_session,
        )

        entry = WrongEntry(
            entry_id="source:0",
            document_id="notes.md",
            question="RRF 如何融合排名？",
            options=["倒数加权", "随机抽取"],
            question_type="choice",
            correct_answer="倒数加权",
            explanation="RRF 按名次倒数加权。",
            user_answer="随机抽取",
            knowledge_gap="RRF 排名融合",
            session_id="source",
        )
        excerpt = "RRF 将多路检索结果按名次倒数加权后求和。"
        invented = Question(
            question="RRF 对多路检索结果采用哪种融合方式？",
            options=["按语义相似度相乘", "按名次倒数加权"],
            answer="按语义相似度相乘",
            explanation="RRF 会把语义相似度相乘，因此选择第一项。",
            source=excerpt,
            type="choice",
        )
        with (
            patch(
                "services.vectorstore.retrieve_with_rewrite",
                AsyncMock(return_value={"documents": [[excerpt]]}),
            ),
            patch(
                "services.rag.generate_question_from_chunks",
                AsyncMock(return_value=QuizResponse(questions=[invented])),
            ),
        ):
            with self.assertRaisesRegex(VariantReviewGenerationError, "答案|解析"):
                await _build_variant_session(
                    "notes.md", "learner", entry, "RRF 排名融合"
                )

    async def test_grounding_accepts_concise_math_objective_evidence(self):
        from models.wrong_questions import WrongEntry
        from services.wrong_questions import _build_variant_session

        entry = WrongEntry(
            entry_id="math-source:0",
            document_id="math.md",
            question="解方程 x + 1 = 4。",
            options=["x = 3", "x = 4"],
            question_type="choice",
            correct_answer="x = 3",
            explanation="移项可得 x = 3。",
            user_answer="x = 4",
            knowledge_gap="一元一次方程求解",
            session_id="math-source",
        )
        excerpt = "一元一次方程 x + 2 = 5 的解为 x = 3。"
        generated = Question(
            question="若 x + 2 = 5，则 x 等于多少？",
            options=["3", "5"],
            answer="3",
            explanation="移项后得到 x = 3。",
            source=excerpt,
            type="choice",
        )
        with (
            patch(
                "services.vectorstore.retrieve_with_rewrite",
                AsyncMock(return_value={"documents": [[excerpt]]}),
            ),
            patch(
                "services.rag.generate_question_from_chunks",
                AsyncMock(return_value=QuizResponse(questions=[generated])),
            ),
            patch(
                "services.wrong_questions.get_variant_review_history",
                AsyncMock(return_value=[]),
            ),
        ):
            session, provenance = await _build_variant_session(
                "math.md", "learner", entry, "一元一次方程求解"
            )

        self.assertEqual(session.questions[0].answer, "3")
        self.assertTrue(provenance.entries[0].variant_evidence_sha256)

    async def test_confirmed_alias_history_rejects_repeated_variant_after_restart(self):
        from models.wrong_questions import WrongEntry
        from services.wrong_questions import (
            VariantReviewGenerationError,
            _build_variant_session,
        )

        user_id = f"variant-history-{uuid.uuid4()}"
        document_id = "notes.md"
        previous_stem = "当两路检索排名冲突时，RRF 如何融合结果？"
        history_key = encode_schedule_key(document_id, "Reciprocal Rank Fusion")
        await apply_session_review_observations(
            user_id,
            "historical-variant",
            [
                {
                    "schedule_key": history_key,
                    "kind": "concept",
                    "point": "Reciprocal Rank Fusion",
                    "document_id": document_id,
                    "source_error_id": None,
                    "variant_source_error_id": "older-source:0",
                    "variant_question_key": "当两路检索排名冲突时rrf如何融合结果",
                    "variant_evidence_id": "historical-evidence",
                    "session_id": "historical-variant",
                    "rule_version": 1,
                    "observed_at": "2026-12-20T00:00:00+00:00",
                    "review_date": "2026-12-20",
                    "min_question_index": 0,
                    "passed": True,
                    "quality": 5,
                    "evidence_kind": "variant",
                }
            ],
        )
        cid = "cid_rrf"
        concepts = {
            "concepts": {
                cid: {
                    "document_id": document_id,
                    "canonical_name": "RRF 排名融合",
                    "aliases": ["Reciprocal Rank Fusion"],
                }
            },
            "alias_index": {
                json.dumps([document_id, name], ensure_ascii=False, separators=(",", ":")): cid
                for name in ("RRF 排名融合", "Reciprocal Rank Fusion")
            },
        }
        entry = WrongEntry(
            entry_id="new-source:0",
            document_id=document_id,
            question="RRF 的排名分数怎样计算？",
            options=["倒数加权", "随机抽取"],
            question_type="choice",
            correct_answer="倒数加权",
            explanation="RRF 按名次倒数加权。",
            user_answer="随机抽取",
            knowledge_gap="RRF 排名融合",
            session_id="new-source",
        )
        excerpt = "RRF 将多路检索结果按名次倒数加权后求和。"
        repeated = Question(
            question=previous_stem,
            options=["按名次倒数加权", "随机选择一路"],
            answer="按名次倒数加权",
            explanation="RRF 按名次倒数加权多路排名。",
            source=excerpt,
            type="choice",
        )
        with (
            patch(
                "services.vectorstore.retrieve_with_rewrite",
                AsyncMock(return_value={"documents": [[excerpt]]}),
            ),
            patch(
                "services.rag.generate_question_from_chunks",
                AsyncMock(return_value=QuizResponse(questions=[repeated])),
            ),
            patch(
                "services.wrong_questions.get_concept_identity_state",
                AsyncMock(return_value=concepts),
            ),
        ):
            with self.assertRaisesRegex(VariantReviewGenerationError, "历史变式"):
                await _build_variant_session(
                    document_id, user_id, entry, "RRF 排名融合"
                )

    async def test_persisted_unanswered_variant_is_part_of_duplicate_history(self):
        import tempfile
        from pathlib import Path

        from models.session import QuizSession, QuizSessionAggregate
        from models.wrong_questions import WrongEntry
        from services.quiz_sessions import QuizSessionStore
        from services.wrong_questions import (
            VariantReviewGenerationError,
            _build_variant_session,
        )

        user_id = f"variant-unanswered-{uuid.uuid4()}"
        document_id = "notes.md"
        excerpt = "RRF 将多路检索结果按名次倒数加权后求和。"
        repeated = Question(
            question="当两路检索排名冲突时，RRF 如何融合结果？",
            options=["按名次倒数加权", "随机选择一路"],
            answer="按名次倒数加权",
            explanation="RRF 按名次倒数加权多路排名。",
            source=excerpt,
            type="choice",
        )
        old_session = QuizSession(
            session_id=f"old-{uuid.uuid4()}",
            document_id=document_id,
            user_id=user_id,
            questions=[repeated],
            user_answers=[],
            status="active",
        )
        old_provenance = QuestionProvenanceSidecar.build(
            subject=user_id,
            document_id=document_id,
            origin="wrong_question",
            entries=[
                _attested_variant_entry(
                    repeated,
                    source_error_id="old-source:0",
                    target_point="RRF 排名融合",
                )
            ],
        )
        entry = WrongEntry(
            entry_id="new-source:0",
            document_id=document_id,
            question="RRF 的排名分数怎样计算？",
            options=["倒数加权", "随机抽取"],
            question_type="choice",
            correct_answer="倒数加权",
            explanation="RRF 按名次倒数加权。",
            user_answer="随机抽取",
            knowledge_gap="RRF 排名融合",
            session_id="new-source",
        )
        with tempfile.TemporaryDirectory() as tempdir:
            store = QuizSessionStore(sqlite_path=str(Path(tempdir) / "quiz.sqlite3"))
            await store.create(
                QuizSessionAggregate(
                    origin="wrong_question",
                    session=old_session,
                    question_provenance=old_provenance,
                )
            )
            with (
                patch(
                    "services.vectorstore.retrieve_with_rewrite",
                    AsyncMock(return_value={"documents": [[excerpt]]}),
                ),
                patch(
                    "services.rag.generate_question_from_chunks",
                    AsyncMock(return_value=QuizResponse(questions=[repeated])),
                ),
                patch("services.quiz_sessions.quiz_sessions", store),
            ):
                with self.assertRaisesRegex(VariantReviewGenerationError, "历史变式"):
                    await _build_variant_session(
                        document_id, user_id, entry, "RRF 排名融合"
                    )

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
        source_read = AsyncMock(
            return_value={
                "source-a": error_rows[0].value,
                "source-b": error_rows[1].value,
                "source-deleted": error_rows[2].value,
            }
        )
        checked_documents: list[str] = []

        async def ensure(document_id, *, owner_id):
            self.assertEqual(owner_id, "learner")
            checked_documents.append(document_id)
            if document_id == "deleted.md":
                raise RuntimeError("deleted")

        with (
            patch("services.wrong_questions.memory_service._run_store_io", store_read),
            patch(
                "services.wrong_questions.memory_service.get_bank_events",
                source_read,
            ),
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
        self.assertEqual(
            [row["original_available"] for row in rows],
            [True, True, True, False, True],
        )
        self.assertEqual(store_read.await_count, 2)
        source_read.assert_awaited_once()
        self.assertEqual(
            sorted(checked_documents),
            ["a.md", "deleted.md"],
        )

    async def test_due_items_filter_eligible_documents_before_limit(self):
        uid = f"eligible-docs-{uuid.uuid4()}"
        for index, document_id in enumerate(("hidden.md", "shown.md")):
            await apply_session_review_observations(
                uid,
                f"seed-{index}",
                [
                    {
                        "schedule_key": encode_schedule_key(document_id, f"point-{index}"),
                        "kind": "concept",
                        "point": f"point-{index}",
                        "document_id": document_id,
                        "source_error_id": None,
                        "session_id": f"seed-{index}",
                        "rule_version": 1,
                        "observed_at": f"2026-12-0{index + 1}T00:00:00+00:00",
                        "review_date": f"2026-12-0{index + 1}",
                        "min_question_index": 0,
                        "passed": False,
                        "quality": 2,
                        "evidence_kind": "original",
                    }
                ],
            )

        rows = await get_due_review_items(
            uid,
            today=date(2026, 12, 10),
            limit=1,
            eligible_documents={"shown.md"},
        )
        self.assertEqual([row["document_id"] for row in rows], ["shown.md"])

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
                _attested_variant_entry(
                    variant,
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
    def test_legacy_sidecar_digest_remains_loadable_but_unattested(self):
        sidecar = QuestionProvenanceSidecar.model_validate(
            {
                "version": 1,
                "subject": "learner",
                "document_id": "notes.md",
                "origin": "wrong_question",
                "entries": [
                    {
                        "question_index": 0,
                        "kind": "variant_review",
                        "source_error_id": "original:0",
                        "target_point": "RRF 排名融合",
                    }
                ],
                "provenance_sha256": (
                    "e66c1efc30b3cf3d3fb0556757c2cc9311d066d391b220d9ac5761a7787de7db"
                ),
            }
        )

        self.assertIsNone(sidecar.entries[0].variant_evidence_sha256)

    def test_unattested_variant_is_not_strong_review_evidence(self):
        """Removing the attestation gate would let any server-side sidecar advance SRS."""
        question = _question("RRF 在新情境中如何融合排名？")
        report = GradingReport(
            session_id="unattested-variant",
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

        self.assertEqual(observations, [])
        self.assertEqual(unprovable, 1)


class TestVariantReviewReplay(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def _variant_observation(
        *,
        schedule_key: str,
        session_id: str,
        point: str,
        source_error_id: str,
        question_key: str,
        evidence_id: str,
        day: int,
    ) -> dict:
        return {
            "schedule_key": schedule_key,
            "kind": "concept",
            "point": point,
            "document_id": "notes.md",
            "source_error_id": None,
            "variant_source_error_id": source_error_id,
            "variant_question_key": question_key,
            "variant_evidence_id": evidence_id,
            "session_id": session_id,
            "rule_version": 1,
            "observed_at": f"2026-12-{day:02d}T00:00:00+00:00",
            "review_date": f"2026-12-{day:02d}",
            "min_question_index": 0,
            "passed": True,
            "quality": 5,
            "evidence_kind": "variant",
        }

    async def test_same_stem_for_different_concepts_and_sources_is_not_dropped(self):
        uid = f"variant-distinct-scope-{uuid.uuid4()}"
        key_a = encode_schedule_key("notes.md", "数据库分类")
        key_b = encode_schedule_key("notes.md", "RRF 排名融合")
        shared_stem = "以下哪项描述正确"

        await apply_session_review_observations(
            uid,
            "variant-a",
            [
                self._variant_observation(
                    schedule_key=key_a,
                    session_id="variant-a",
                    point="数据库分类",
                    source_error_id="database:0",
                    question_key=shared_stem,
                    evidence_id="same-question-fingerprint",
                    day=1,
                )
            ],
        )
        await apply_session_review_observations(
            uid,
            "variant-b",
            [
                self._variant_observation(
                    schedule_key=key_b,
                    session_id="variant-b",
                    point="RRF 排名融合",
                    source_error_id="rrf:0",
                    question_key=shared_stem,
                    evidence_id="same-question-fingerprint",
                    day=2,
                )
            ],
        )

        from services.memory import read_bank_state

        state = await read_bank_state(uid, "review_schedule")
        self.assertEqual(state["items"][key_a]["n"], 1)
        self.assertEqual(state["items"][key_b]["n"], 1)

    async def test_near_duplicate_same_concept_across_different_keys_advances_once(self):
        uid = f"variant-near-race-{uuid.uuid4()}"
        key_a = encode_schedule_key("notes.md", "RRF 排名融合")
        key_b = json.dumps(
            ["srs", 2, "concept", "notes.md", "RRF 排名融合", "concurrent"],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        first = self._variant_observation(
            schedule_key=key_a,
            session_id="variant-a",
            point="RRF 排名融合",
            source_error_id="rrf-a:0",
            question_key="两路排名冲突时RRF如何融合结果",
            evidence_id="evidence-a",
            day=1,
        )
        second = self._variant_observation(
            schedule_key=key_b,
            session_id="variant-b",
            point="RRF 排名融合",
            source_error_id="rrf-b:0",
            question_key="请说明两路排名冲突时RRF如何融合结果",
            evidence_id="evidence-b",
            day=2,
        )

        await apply_session_review_observations(uid, "variant-a", [first])
        await apply_session_review_observations(uid, "variant-b", [second])

        from services.memory import read_bank_state

        state = await read_bank_state(uid, "review_schedule")
        self.assertEqual(state["items"][key_a]["n"], 1)
        self.assertNotIn(key_b, state["items"])
        self.assertEqual(
            sum(len(items) for items in state["_observations"].values()),
            1,
        )

    async def test_same_variant_evidence_across_sessions_counts_once(self):
        uid = f"variant-replay-{uuid.uuid4()}"
        schedule_key = encode_schedule_key("notes.md", "RRF 排名融合")

        def observation(session_id: str, day: int) -> dict:
            return {
                "schedule_key": schedule_key,
                "kind": "concept",
                "point": "RRF 排名融合",
                "document_id": "notes.md",
                "source_error_id": None,
                "variant_source_error_id": "original:0",
                "variant_question_key": "rrf在冲突时如何融合两路排名",
                "variant_evidence_id": "variant-evidence-1",
                "session_id": session_id,
                "rule_version": 1,
                "observed_at": f"2026-12-{day:02d}T00:00:00+00:00",
                "review_date": f"2026-12-{day:02d}",
                "min_question_index": 0,
                "passed": True,
                "quality": 5,
                "evidence_kind": "variant",
            }

        await apply_session_review_observations(uid, "variant-1", [observation("variant-1", 1)])
        await apply_session_review_observations(uid, "variant-2", [observation("variant-2", 2)])

        from services.memory import read_bank_state

        state = await read_bank_state(uid, "review_schedule")
        self.assertEqual(state["items"][schedule_key]["n"], 1)
        self.assertEqual(len(state["_observations"][schedule_key]), 1)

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
                _attested_variant_entry(
                    question,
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
        self.assertEqual(observations[0]["variant_source_error_id"], "original:0")
        self.assertEqual(observations[0]["variant_question_key"], "新情境题")
        self.assertRegex(observations[0]["variant_evidence_id"], r"^[0-9a-f]{64}$")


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
                _attested_variant_entry(
                    variant,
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
        with patch("services.practice.list_documents", AsyncMock(return_value={document_id: "v1"})):
            today = self.client.get("/practice/today").json()["learning_plan"]
        self.assertIsNotNone(today)
        self.assertNotIn("RRF 排名融合", [item["target"] for item in today["items"]])


if __name__ == "__main__":
    unittest.main()
