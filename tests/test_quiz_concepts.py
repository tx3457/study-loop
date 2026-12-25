from __future__ import annotations

import asyncio
import tempfile
from datetime import date
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langgraph.store.memory import InMemoryStore

import routers.session as session_router
import services.memory as memory
import services.memory_persist as memory_persist
import services.rag as rag
import services.session as session_service
import services.srs as srs
from models.quiz import Question, QuizConceptTarget, QuizResponse
from models.session import QuizSession
from services.auth import require_user_id
from services.quiz_concepts import (
    bind_prepared_provenance,
    build_standard_quiz_provenance,
    prepared_provenance,
    verify_quiz_concept_targets,
)
from services.quiz_sessions import QuizSessionStore


def _question(*, source: str, stem: str = "动态规划适合解决哪类问题？") -> Question:
    return Question(
        question=stem,
        options=["重叠子问题", "随机问题"],
        answer="重叠子问题",
        explanation="原文说明动态规划用于具有重叠子问题的场景。",
        source=source,
        type="choice",
    )


def _quiz(*, source: str, target: str = "动态规划") -> QuizResponse:
    return QuizResponse(
        questions=[_question(source=source)],
        concept_targets=[QuizConceptTarget(question_index=0, target_point=target)],
    )


class _ParsedResponse:
    def __init__(self, quiz: QuizResponse):
        message = type("Message", (), {"parsed": quiz})()
        choice = type("Choice", (), {"message": message})()
        self.choices = [choice]


def test_rag_keeps_only_targets_verified_against_the_retrieved_chunk() -> None:
    chunk = "动态规划通过保存子问题结果，适合解决具有重叠子问题的场景。"

    async def generate(quiz: QuizResponse) -> QuizResponse:
        with patch.object(rag, "llm_parse", AsyncMock(return_value=_ParsedResponse(quiz))):
            return await rag.generate_question_from_chunks(
                [chunk], 1, "medium", "choice"
            )

    verified_source = chunk
    verified = asyncio.run(generate(_quiz(source=verified_source)))
    assert [(item.question_index, item.target_point) for item in verified.concept_targets] == [
        (0, "动态规划")
    ]
    assert "concept_targets" not in verified.model_dump(mode="json")

    invented_source = asyncio.run(generate(_quiz(source="模型虚构的引用片段")))
    assert invented_source.concept_targets == []

    invented_target = asyncio.run(
        generate(_quiz(source=verified_source, target="图神经网络"))
    )
    assert invented_target.concept_targets == []


def test_unrelated_stem_answer_only_and_distractor_only_cannot_authorize_target() -> None:
    source = "RRF 融合多路检索排名并按名次倒数加权；MySQL 是关系数据库。"

    unrelated_stem = Question(
        question="下列哪项是关系数据库？",
        options=["MySQL", "PostgreSQL"],
        answer="MySQL",
        explanation="MySQL 是关系数据库。",
        source="RRF 融合多路检索排名并按名次倒数加权。",
        type="choice",
    )
    answer_is_target = Question(
        question="下列哪项是关系数据库？",
        options=["RRF", "PostgreSQL"],
        answer="RRF",
        explanation="RRF 融合多路检索排名。",
        source="RRF 融合多路检索排名并按名次倒数加权。",
        type="choice",
    )
    target_only_distractor = Question(
        question="MySQL 属于哪类数据库？",
        options=["关系数据库", "RRF"],
        answer="关系数据库",
        explanation="MySQL 是关系数据库。",
        source=source,
        type="choice",
    )

    multiple_topics = answer_is_target.model_copy(update={"source": source})
    for question in (unrelated_stem, answer_is_target, target_only_distractor, multiple_topics):
        quiz = QuizResponse(
            questions=[question],
            concept_targets=[
                QuizConceptTarget(question_index=0, target_point="RRF")
            ],
        )
        verify_quiz_concept_targets(quiz, [source])
        assert quiz.concept_targets == []


def test_prepared_provenance_cannot_be_reused_for_another_session() -> None:
    source = "动态规划通过保存子问题结果，适合解决重叠子问题"
    quiz = verify_quiz_concept_targets(
        _quiz(source=source),
        [source],
    )
    original = QuizSession(
        session_id="original-session",
        document_id="owned-doc",
        user_id="concept-user",
        questions=quiz.questions,
        user_answers=[],
        status="active",
    )
    provenance = build_standard_quiz_provenance(session=original, quiz=quiz)
    bind_prepared_provenance(original, provenance)
    assert prepared_provenance(original) == provenance

    copied = original.model_copy(deep=True, update={"session_id": "other-session"})
    assert prepared_provenance(copied) is None


class TestWebQuizConceptAttribution:
    def setup_method(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        root = Path(self.tempdir.name)
        self.quiz_store = QuizSessionStore(sqlite_path=str(root / "quiz.sqlite3"))
        self.original_store = memory.store
        memory.store = InMemoryStore()
        self.snapshot_patch = patch.object(
            memory_persist, "snapshot_path", return_value=str(root / "memory.json")
        )
        self.snapshot_patch.start()
        self.store_patch = patch.object(session_router, "quiz_sessions", self.quiz_store)
        self.store_patch.start()

        app = FastAPI()
        app.include_router(session_router.router)
        app.dependency_overrides[require_user_id] = lambda: "concept-user"
        self.client = TestClient(app)

    def teardown_method(self) -> None:
        self.store_patch.stop()
        self.snapshot_patch.stop()
        memory.store = self.original_store
        self.tempdir.cleanup()

    def _start(self, key: str, quiz: QuizResponse):
        verify_quiz_concept_targets(
            quiz,
            [quiz.questions[0].source] if quiz.concept_targets else [],
        )
        with (
            patch.object(session_service, "_ensure_document_available", AsyncMock()),
            patch.object(session_service, "generate_question", AsyncMock(return_value=quiz)),
            patch.object(
                session_service,
                "resolve_quiz_generation_options",
                AsyncMock(
                    return_value={
                        "difficulty": "medium",
                        "question_type": "choice",
                        "difficulty_score": 0.5,
                        "weak_points": [],
                        "prompt_safe_hints": {},
                    }
                ),
            ),
        ):
            return self.client.post(
                "/session/start",
                headers={"Idempotency-Key": key},
                json={
                    "document_id": "owned-doc",
                    "description": "复习动态规划",
                    "count": 1,
                    "difficulty": "medium",
                    "type": "choice",
                },
            )

    def test_verified_target_is_session_bound_hidden_and_drives_wrong_then_correct(self) -> None:
        source = "动态规划通过保存子问题结果，适合解决重叠子问题"
        first_quiz = _quiz(source=source)
        first = self._start("concept-start-wrong", first_quiz)
        assert first.status_code == 200, first.text
        assert set(first.json()["questions"][0]) == {"index", "question", "options", "type"}

        first_id = first.json()["session_id"]
        stored = asyncio.run(self.quiz_store.inspect(first_id))
        assert stored is not None
        provenance = stored.aggregate.question_provenance
        assert provenance is not None
        assert provenance.subject == "concept-user"
        assert provenance.document_id == "owned-doc"
        assert provenance.origin == "standard"
        assert provenance.entries[0].target_point == "动态规划"

        with patch.object(memory, "_now_iso", return_value="2026-12-01T09:00:00"):
            wrong = self.client.post(
                f"/session/{first_id}/answer",
                headers={"Idempotency-Key": "concept-answer-wrong"},
                json={"question_index": 0, "answer": "随机问题"},
            )
        assert wrong.status_code == 200, wrong.text
        errors = asyncio.run(memory.list_errors("concept-user", "owned-doc"))
        assert [item["knowledge_gap"] for item in errors] == ["动态规划"]

        second = self._start("concept-start-correct", _quiz(source=source))
        assert second.status_code == 200, second.text
        second_id = second.json()["session_id"]
        with patch.object(memory, "_now_iso", return_value="2026-12-02T09:00:00"):
            correct = self.client.post(
                f"/session/{second_id}/answer",
                headers={"Idempotency-Key": "concept-answer-correct"},
                json={"question_index": 0, "answer": "重叠子问题"},
            )
        assert correct.status_code == 200, correct.text

        due = asyncio.run(
            srs.get_due_review_items(
                "concept-user", "owned-doc", today=date(2026, 12, 3)
            )
        )
        assert len(due) == 1
        assert due[0]["point"] == "动态规划"
        assert due[0]["streak"] == 1

    def test_unverified_target_keeps_existing_stem_fallback(self) -> None:
        quiz = _quiz(source="无法在检索材料中核验的来源")
        quiz.concept_targets = []
        started = self._start("concept-start-fallback", quiz)
        assert started.status_code == 200, started.text
        session_id = started.json()["session_id"]
        stored = asyncio.run(self.quiz_store.inspect(session_id))
        assert stored is not None
        assert stored.aggregate.question_provenance is None

        with patch.object(memory, "_now_iso", return_value="2026-12-01T09:00:00"):
            response = self.client.post(
                f"/session/{session_id}/answer",
                headers={"Idempotency-Key": "concept-answer-fallback"},
                json={"question_index": 0, "answer": "随机问题"},
            )
        assert response.status_code == 200, response.text
        errors = asyncio.run(memory.list_errors("concept-user", "owned-doc"))
        assert errors[0]["knowledge_gap"] == quiz.questions[0].question[:40]


def test_single_character_topic_is_supported_without_accepting_mixed_claims():
    entropy = "熵衡量系统的无序程度。"
    valid = Question(
        question="熵用来衡量系统的哪种特征？", type="choice", answer="无序程度",
        options=["无序程度", "温度"], source=entropy, explanation="熵越大，系统越无序。",
    )
    mixed = "RRF 融合排名，MySQL 是关系数据库。"
    unrelated = Question(
        question="介绍 RRF 的材料中，MySQL 属于哪类数据库？", type="choice",
        answer="关系数据库", options=["关系数据库", "非关系型数据库"],
        source=mixed, explanation="MySQL 是关系数据库。",
    )
    quiz = QuizResponse(questions=[valid, unrelated], concept_targets=[
        QuizConceptTarget(question_index=0, target_point="熵"),
        QuizConceptTarget(question_index=1, target_point="RRF"),
    ])
    verify_quiz_concept_targets(quiz, [entropy, mixed])
    assert [target.target_point for target in quiz.concept_targets] == ["熵"]
