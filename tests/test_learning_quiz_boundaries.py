"""Regression coverage for document-grounded quiz and session boundaries."""

import asyncio
import tempfile
import unittest
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

from chromadb.errors import InternalError, NotFoundError
from fastapi.testclient import TestClient
from langgraph.store.memory import InMemoryStore
from pydantic import ValidationError

import routers.session as session_router
import routers.adaptive as adaptive_router
from services.vectorstore import DEFAULT_DOCUMENT_OWNER
import services.grader as grader_service
import services.learner_preferences as learner_preferences
import services.learning_path as learning_path
import services.memory as memory_service
import services.memory_persist as memory_persist
import services.rag as rag
import services.session as session_service
from main import app
from models.learning_path import PathBrief
from models.grader import AIFeedback
from models.quiz import Question, QuizResponse
from models.session import (
    QuizSession,
    QuizSessionAggregate,
    SessionStartRequest,
)
from services.quiz_sessions import QuizSessionStore
from services.session import answer_result_for_index


def _brief() -> PathBrief:
    return PathBrief(
        title="RAG 学习路径",
        scope="RAG 基础",
        level="beginner",
        target_count=3,
        keywords=["retrieval", "generation"],
    )


def _question(*, question: str = "RAG 是什么？") -> Question:
    return Question(
        question=question,
        options=["检索增强生成", "关系型数据库"],
        answer="检索增强生成",
        explanation="原文将 RAG 定义为检索增强生成。",
        source="RAG combines retrieval and generation.",
    )


def _session(session_id: str, *, status: str) -> QuizSession:
    answers = ["检索增强生成"] if status == "completed" else []
    return QuizSession(
        session_id=session_id,
        document_id="notes.md",
        user_id="user-1",
        questions=[_question()],
        user_answers=answers,
        status=status,
    )


class TestLearningPathEvidenceBoundary(unittest.IsolatedAsyncioTestCase):
    async def test_missing_document_stops_before_brief_provider_call(self):
        extract_brief = AsyncMock()
        with (
            patch.object(
                learning_path,
                "ensure_document_available",
                AsyncMock(side_effect=NotFoundError("missing")),
                create=True,
            ),
            patch.object(learning_path, "extract_brief", extract_brief),
        ):
            with self.assertRaises(NotFoundError):
                await learning_path.generate_learning_path("missing.md", owner_id=DEFAULT_DOCUMENT_OWNER)

        extract_brief.assert_not_awaited()

    async def test_all_retrieval_failures_stop_before_synthesis(self):
        synthesize = AsyncMock()
        with (
            patch.object(
                learning_path,
                "ensure_document_available",
                AsyncMock(),
            ),
            patch.object(
                learning_path, "extract_brief", AsyncMock(return_value=_brief())
            ),
            patch.object(
                learning_path,
                "hybrid_query_document",
                AsyncMock(side_effect=RuntimeError("vector store unavailable")),
            ),
            patch.object(learning_path, "synthesize", synthesize),
        ):
            with self.assertRaises(RuntimeError):
                await learning_path.generate_learning_path("notes.md", owner_id=DEFAULT_DOCUMENT_OWNER)

        synthesize.assert_not_awaited()

    async def test_empty_retrieval_evidence_stops_before_synthesis(self):
        synthesize = AsyncMock()
        with (
            patch.object(
                learning_path,
                "ensure_document_available",
                AsyncMock(),
            ),
            patch.object(
                learning_path, "extract_brief", AsyncMock(return_value=_brief())
            ),
            patch.object(
                learning_path,
                "hybrid_query_document",
                AsyncMock(return_value={"documents": [[]], "ids": [[]]}),
            ),
            patch.object(learning_path, "synthesize", synthesize),
        ):
            with self.assertRaises(RuntimeError):
                await learning_path.generate_learning_path("notes.md", owner_id=DEFAULT_DOCUMENT_OWNER)

        synthesize.assert_not_awaited()


class TestQuizProviderBoundary(unittest.IsolatedAsyncioTestCase):
    async def test_question_generation_uses_retrying_parse_entrypoint(self):
        parsed = QuizResponse(questions=[_question()])
        llm_parse = AsyncMock(
            return_value=SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))]
            )
        )
        raw_parse = AsyncMock(side_effect=AssertionError("raw provider call used"))

        with (
            patch.object(rag, "llm_parse", llm_parse, create=True),
            patch.object(rag.client.beta.chat.completions, "parse", raw_parse),
        ):
            result = await rag.generate_question_from_chunks(
                ["RAG combines retrieval and generation."],
                count=1,
                difficulty="easy",
                type="choice",
            )

        self.assertEqual(len(result.questions), 1)
        llm_parse.assert_awaited_once()
        raw_parse.assert_not_awaited()

    async def test_empty_provider_quiz_does_not_create_session(self):
        req = SessionStartRequest(
            document_id="notes.md",
            description="RAG",
            count=1,
            difficulty="easy",
            type="choice",
            user_id="user-1",
        )
        before = dict(session_service.sessions)

        with (
            patch.object(
                session_service,
                "_ensure_document_available",
                AsyncMock(),
                create=True,
            ),
            patch.object(
                session_service, "get_mastery", AsyncMock(return_value=None)
            ),
            patch.object(
                session_service, "get_weak_points", AsyncMock(return_value=[])
            ),
            patch.object(
                session_service,
                "generate_question",
                AsyncMock(return_value=QuizResponse(questions=[])),
            ),
        ):
            with self.assertRaises(RuntimeError):
                await session_service.start_session(req)

        self.assertEqual(session_service.sessions, before)

    async def test_blank_provider_question_does_not_create_session(self):
        req = SessionStartRequest(
            document_id="notes.md",
            description="RAG",
            count=1,
            difficulty="easy",
            type="choice",
            user_id="user-1",
        )
        before = dict(session_service.sessions)

        with (
            patch.object(
                session_service,
                "_ensure_document_available",
                AsyncMock(),
                create=True,
            ),
            patch.object(
                session_service, "get_mastery", AsyncMock(return_value=None)
            ),
            patch.object(
                session_service, "get_weak_points", AsyncMock(return_value=[])
            ),
            patch.object(
                session_service,
                "generate_question",
                AsyncMock(
                    return_value=QuizResponse(questions=[_question(question=" ")])
                ),
            ),
        ):
            with self.assertRaises(RuntimeError):
                await session_service.start_session(req)

        self.assertEqual(session_service.sessions, before)

    async def test_objective_answer_must_resolve_to_an_option(self):
        req = SessionStartRequest(
            document_id="notes.md",
            description="RAG",
            count=1,
            difficulty="easy",
            type="choice",
            user_id="user-1",
        )
        invalid = _question()
        invalid.answer = "Z"
        before = dict(session_service.sessions)

        with (
            patch.object(
                session_service,
                "_ensure_document_available",
                AsyncMock(),
            ),
            patch.object(
                session_service, "get_mastery", AsyncMock(return_value=None)
            ),
            patch.object(
                session_service, "get_weak_points", AsyncMock(return_value=[])
            ),
            patch.object(
                session_service,
                "generate_question",
                AsyncMock(return_value=QuizResponse(questions=[invalid])),
            ),
        ):
            with self.assertRaises(session_service.InvalidQuizResponseError):
                await session_service.start_session(req)

        self.assertEqual(session_service.sessions, before)


class TestAdaptiveStartBoundary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app, raise_server_exceptions=False)

    @staticmethod
    def _payload() -> dict:
        return {
            "user_id": "user-1",
            "document_id": "missing.md",
            "goal": "学习 RAG",
        }

    def test_missing_document_is_404_before_safety_profile_or_provider_calls(self):
        injection = AsyncMock(return_value=(False, ""))
        mastery = AsyncMock(return_value=None)
        decision = AsyncMock()
        with (
            patch.object(
                adaptive_router,
                "ensure_document_available",
                AsyncMock(side_effect=NotFoundError("missing")),
                create=True,
            ),
            patch.object(adaptive_router, "check_injection", injection),
            patch.object(adaptive_router, "get_mastery", mastery),
            patch.object(adaptive_router, "decide_next_step", decision),
        ):
            response = self.client.post(
                "/agent/adaptive/start",
                json=self._payload(),
            )

        self.assertEqual(response.status_code, 404, response.text)
        self.assertEqual(response.json(), {"detail": "文档不存在"})
        injection.assert_not_awaited()
        mastery.assert_not_awaited()
        decision.assert_not_awaited()

    def test_document_store_failure_is_redacted_503(self):
        with patch.object(
            adaptive_router,
            "ensure_document_available",
            AsyncMock(side_effect=InternalError("storage-secret")),
            create=True,
        ):
            response = self.client.post(
                "/agent/adaptive/start",
                json=self._payload(),
            )

        self.assertEqual(response.status_code, 503, response.text)
        self.assertEqual(response.json(), {"detail": "文档存储暂时不可用"})
        self.assertNotIn("storage-secret", response.text)


class TestAdaptiveProviderBoundary(unittest.IsolatedAsyncioTestCase):
    async def test_empty_provider_quiz_is_not_persisted(self):
        decision = adaptive_router.NextStepDecision(
            action="continue",
            topic="RAG",
            count=1,
            question_type="choice",
            reason="测试",
        )
        with patch.object(
            adaptive_router,
            "generate_question",
            AsyncMock(return_value=QuizResponse(questions=[])),
        ):
            with self.assertRaises(session_service.InvalidQuizResponseError):
                await adaptive_router._generate_quiz(
                    session_id="adapt-empty",
                    user_id="user-1",
                    document_id="notes.md",
                    decision=decision,
                    turn=1,
                )


class TestChoiceAnswerNormalization(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.original_sessions = dict(session_service.sessions)
        session_service.sessions.clear()

    def tearDown(self):
        session_service.sessions.clear()
        session_service.sessions.update(self.original_sessions)

    async def test_answer_label_matches_full_option_in_all_score_paths(self):
        session_service.sessions["choice"] = QuizSession(
            session_id="choice",
            document_id="notes.md",
            user_id="user-1",
            questions=[
                Question(
                    question="哪个选项描述了 RAG？",
                    options=["A. 缓存", "B. 排序", "C. 检索增强生成", "D. 压缩"],
                    answer="C",
                    explanation="原文说明 RAG 是检索增强生成。",
                    source="RAG combines retrieval and generation.",
                    type="choice",
                )
            ],
            user_answers=[],
            status="active",
        )
        memory_commit = AsyncMock()

        with patch.object(
            session_service,
            "commit_learning_memory",
            memory_commit,
        ):
            answer = await session_service.submit_answer("choice", "C. 检索增强生成")

        result = await session_service.get_result("choice")
        written_report = memory_commit.await_args.args[1]

        self.assertTrue(answer.correct)
        self.assertEqual(result.correct, 1)
        self.assertEqual(result.score, 1.0)
        self.assertEqual(written_report.correct, 1)
        self.assertTrue(written_report.grades[0].is_correct)
        memory_commit.assert_awaited_once()

    async def test_full_choice_text_does_not_trigger_unnecessary_llm_grading(self):
        session_service.sessions["choice-grade"] = QuizSession(
            session_id="choice-grade",
            document_id="notes.md",
            user_id="user-1",
            questions=[
                Question(
                    question="哪个选项描述了 RAG？",
                    options=["A. 缓存", "B. 排序", "C. 检索增强生成", "D. 压缩"],
                    answer="C",
                    explanation="原文说明 RAG 是检索增强生成。",
                    source="RAG combines retrieval and generation.",
                    type="choice",
                )
            ],
            user_answers=["C. 检索增强生成"],
            status="completed",
        )
        llm_grade = AsyncMock(
            return_value=AIFeedback(
                is_correct=True,
                feedback="正确",
                knowledge_gap="",
            )
        )

        with patch.object(grader_service, "_llm_grade", llm_grade):
            report = await grader_service.grade_session("choice-grade")

        self.assertEqual(report.correct, 1)
        self.assertTrue(report.grades[0].is_correct)
        llm_grade.assert_not_awaited()

    async def test_short_answer_profile_waits_for_semantic_grading(self):
        session_service.sessions["short"] = QuizSession(
            session_id="short",
            document_id="notes.md",
            user_id="user-1",
            questions=[
                Question(
                    question="解释 RAG",
                    options=None,
                    answer="检索增强生成",
                    explanation="语义相同即可。",
                    source="notes.md",
                    type="short_answer",
                )
            ],
            user_answers=[],
            status="active",
        )
        write_back = AsyncMock()

        with patch.object(session_service, "_write_back_profile", write_back):
            response = await session_service.submit_answer(
                "short",
                "先检索资料，再基于资料生成答案",
                question_index=0,
            )

        self.assertTrue(response.is_last)
        self.assertFalse(session_service.sessions["short"].profile_written)
        write_back.assert_not_awaited()

    def test_true_false_option_labels_use_the_same_normalization(self):
        question = Question(
            question="RAG 包含检索步骤。",
            options=["A. 正确", "B. 错误"],
            answer="A",
            explanation="RAG 的 R 代表 retrieval。",
            source="notes.md",
            type="true_false",
        )

        self.assertTrue(session_service.answers_match(question, "A. 正确"))


class TestSessionHttpBoundaries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app, raise_server_exceptions=False)

    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.now = [1000.0]
        self.quiz_store = QuizSessionStore(
            sqlite_path=str(Path(self.tempdir.name) / "quiz-sessions.sqlite3"),
            ttl_seconds=60,
            clock=lambda: self.now[0],
        )
        self.store_patch = patch.object(
            session_router,
            "quiz_sessions",
            self.quiz_store,
        )
        self.store_patch.start()

    def tearDown(self):
        self.store_patch.stop()
        self.tempdir.cleanup()

    def _seed(self, session: QuizSession) -> None:
        aggregate_kwargs = {"session": session}
        if session.user_answers:
            last_index = len(session.user_answers) - 1
            aggregate_kwargs.update(
                last_answer_index=last_index,
                last_answer_result=answer_result_for_index(session, last_index),
            )
        asyncio.run(
            self.quiz_store.create(QuizSessionAggregate(**aggregate_kwargs))
        )

    @staticmethod
    def _start_payload() -> dict:
        return {
            "document_id": "notes.md",
            "description": "RAG",
            "count": 1,
            "difficulty": "easy",
            "type": "choice",
            "user_id": "user-1",
        }

    def test_start_missing_document_is_404_before_profile_or_provider(self):
        mastery = AsyncMock()
        weak_points = AsyncMock()
        provider = AsyncMock()
        with (
            patch.object(
                session_service,
                "_ensure_document_available",
                AsyncMock(side_effect=NotFoundError("missing")),
            ),
            patch.object(session_service, "get_mastery", mastery),
            patch.object(session_service, "get_weak_points", weak_points),
            patch.object(session_service, "generate_question", provider),
        ):
            response = self.client.post("/session/start", json=self._start_payload())

        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json(), {"detail": "文档不存在"})
        mastery.assert_not_awaited()
        weak_points.assert_not_awaited()
        provider.assert_not_awaited()

    def test_start_document_store_failure_is_503(self):
        with patch.object(
            session_service,
            "_ensure_document_available",
            AsyncMock(side_effect=InternalError("storage-secret")),
        ):
            response = self.client.post("/session/start", json=self._start_payload())

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"detail": "文档存储暂时不可用"})
        self.assertNotIn("storage-secret", response.text)

    def test_start_idempotency_key_replays_and_rejects_payload_mismatch(self):
        prepared = _session("stable-start-session", status="active")
        prepare = AsyncMock(return_value=prepared)
        headers = {"Idempotency-Key": "web-quiz-start-key"}

        with patch.object(session_router, "prepare_session", prepare):
            first = self.client.post(
                "/session/start",
                json=self._start_payload(),
                headers=headers,
            )
            replay = self.client.post(
                "/session/start",
                json=self._start_payload(),
                headers=headers,
            )
            changed = self._start_payload()
            changed["difficulty"] = "hard"
            conflict = self.client.post(
                "/session/start",
                json=changed,
                headers=headers,
            )

        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(replay.status_code, 200, replay.text)
        self.assertEqual(replay.json(), first.json())
        prepare.assert_awaited_once()
        self.assertEqual(conflict.status_code, 409, conflict.text)
        self.assertEqual(conflict.json()["reason"], "payload_mismatch")

    def test_snapshot_is_browser_safe_and_survives_store_reopen(self):
        session = _session("safe-snapshot", status="active")
        session.questions[0].answer = "PRIVATE-CORRECT-ANSWER"
        session.questions[0].explanation = "PRIVATE-EXPLANATION"
        session.questions[0].source = "PRIVATE-SOURCE-CHUNK"
        self._seed(session)

        first = self.client.get(f"/session/{session.session_id}")
        reopened = QuizSessionStore(
            sqlite_path=str(Path(self.tempdir.name) / "quiz-sessions.sqlite3"),
            ttl_seconds=60,
            clock=lambda: self.now[0],
        )
        with patch.object(session_router, "quiz_sessions", reopened):
            after_reopen = self.client.get(f"/session/{session.session_id}")

        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(after_reopen.status_code, 200, after_reopen.text)
        self.assertEqual(after_reopen.json(), first.json())
        payload = first.json()
        self.assertEqual(payload["answered_count"], 0)
        self.assertEqual(
            set(payload["questions"][0]),
            {"index", "question", "options", "type"},
        )
        for private_value in (
            "PRIVATE-CORRECT-ANSWER",
            "PRIVATE-EXPLANATION",
            "PRIVATE-SOURCE-CHUNK",
        ):
            self.assertNotIn(private_value, first.text)
        self.assertNotIn("user_answers", first.text)

    def test_missing_session_is_404_for_every_session_endpoint(self):
        requests = (
            ("get", "/session/missing", None),
            (
                "post",
                "/session/missing/answer",
                {"answer": "A", "question_index": 0},
            ),
            ("get", "/session/missing/result", None),
            ("post", "/session/missing/grade", None),
            ("post", "/session/missing/report", None),
        )

        for method, path, payload in requests:
            with self.subTest(path=path):
                request = getattr(self.client, method)
                response = request(path, json=payload) if payload else request(path)
                self.assertEqual(response.status_code, 404)
                self.assertEqual(response.json()["code"], "quiz_session_not_found")

    def test_expired_session_is_410_for_every_session_endpoint(self):
        self._seed(_session("expired", status="active"))
        self.now[0] += 61

        requests = (
            ("get", "/session/expired", None),
            (
                "post",
                "/session/expired/answer",
                {"answer": "A", "question_index": 0},
            ),
            ("get", "/session/expired/result", None),
            ("post", "/session/expired/grade", None),
            ("post", "/session/expired/report", None),
        )
        for method, path, payload in requests:
            with self.subTest(path=path):
                request = getattr(self.client, method)
                response = request(path, json=payload) if payload else request(path)
                self.assertEqual(response.status_code, 410, response.text)
                self.assertEqual(response.json()["code"], "quiz_session_expired")

    def test_session_state_conflicts_are_409(self):
        self._seed(_session("active", status="active"))
        self._seed(_session("completed", status="completed"))

        requests = (
            (
                "post",
                "/session/completed/answer",
                {"answer": "A", "question_index": 1},
            ),
            ("get", "/session/active/result", None),
            ("post", "/session/active/grade", None),
            ("post", "/session/active/report", None),
        )

        for method, path, payload in requests:
            with self.subTest(path=path):
                request = getattr(self.client, method)
                response = request(path, json=payload) if payload else request(path)
                self.assertEqual(response.status_code, 409)

    def test_claimed_session_returns_busy_409_without_mutation(self):
        session = _session("busy", status="active")
        self._seed(session)
        claim = asyncio.run(self.quiz_store.claim(session.session_id, "other-worker"))
        self.assertTrue(claim.claimed)

        response = self.client.post(
            f"/session/{session.session_id}/answer",
            json={"answer": "A", "question_index": 0},
        )

        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(response.json()["code"], "quiz_session_busy")
        record = asyncio.run(self.quiz_store.inspect(session.session_id))
        self.assertEqual(record.aggregate.session.user_answers, [])
        asyncio.run(self.quiz_store.release(session.session_id, claim.token))

    def test_provider_validation_error_is_redacted(self):
        try:
            QuizResponse.model_validate(
                {
                    "questions": [
                        {
                            "question": None,
                            "options": [],
                            "answer": "provider-secret-answer",
                            "explanation": "x",
                            "source": "x",
                        }
                    ]
                }
            )
        except ValidationError as error:
            provider_validation_error = error
        else:  # pragma: no cover - guards against an unexpected Pydantic behavior change
            self.fail("expected provider response validation to fail")

        with patch.object(
            session_router,
            "prepare_session",
            AsyncMock(side_effect=provider_validation_error),
        ):
            response = self.client.post("/session/start", json=self._start_payload())

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"detail": "模型返回的题目格式无效"})
        self.assertNotIn("provider-secret-answer", response.text)


class TestQuizStartIntentAndReceipts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app, raise_server_exceptions=False)

    @classmethod
    def tearDownClass(cls):
        cls.client.close()

    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        root = Path(self.tempdir.name)
        self.quiz_store = QuizSessionStore(
            sqlite_path=str(root / "quiz-sessions.sqlite3"),
            ttl_seconds=60,
        )
        self.orig_store = memory_service.store
        memory_service.store = InMemoryStore()
        self.addCleanup(setattr, memory_service, "store", self.orig_store)

        self.snap_patch = patch.object(
            memory_persist,
            "snapshot_path",
            return_value=str(root / "memory_snapshot.json"),
        )
        self.snap_patch.start()
        self.addCleanup(self.snap_patch.stop)

        self.store_patch = patch.object(
            session_router,
            "quiz_sessions",
            self.quiz_store,
        )
        self.store_patch.start()
        self.addCleanup(self.store_patch.stop)

    @staticmethod
    def _generated_quiz_for_type(question_type: str) -> QuizResponse:
        if question_type == "short_answer":
            q = Question(
                question="请简述 RAG 的核心步骤。",
                options=None,
                answer="先检索相关片段，再基于证据生成答案。",
                explanation="RAG 结合检索与生成。",
                source="notes.md",
                type="short_answer",
            )
        else:
            q = Question(
                question="RAG 的核心步骤是什么？",
                options=["A. 检索增强生成", "B. 仅关键词匹配"],
                answer="A",
                explanation="RAG 指检索增强生成。",
                source="notes.md",
                type=question_type,
            )
        return QuizResponse(questions=[q])

    def test_omitted_vs_explicit_medium_choice_diverge_in_intent_receipts_and_generation(
        self,
    ):
        asyncio.run(
            learner_preferences.update_declared_preferences(
                DEFAULT_DOCUMENT_OWNER,
                scope="document",
                document_id="notes.md",
                expected_revision=0,
                set_preferences={
                    "difficulty": "hard",
                    "question_type": "short_answer",
                },
            )
        )
        calls: list[dict[str, object]] = []

        async def fake_generate(
            document_id,
            description,
            count,
            difficulty,
            question_type,
            **kwargs,
        ):
            calls.append(
                {
                    "document_id": document_id,
                    "description": description,
                    "count": count,
                    "difficulty": difficulty,
                    "type": question_type,
                    "difficulty_score": kwargs.get("difficulty_score"),
                }
            )
            return self._generated_quiz_for_type(question_type)

        omitted_body = {
            "document_id": "notes.md",
            "description": "RAG",
            "count": 1,
        }
        explicit_body = {
            "document_id": "notes.md",
            "description": "RAG",
            "count": 1,
            "difficulty": "medium",
            "type": "choice",
        }
        omitted_headers = {"Idempotency-Key": "r7-omitted-start-key"}
        explicit_headers = {"Idempotency-Key": "r7-explicit-start-key"}

        with (
            patch.object(session_service, "_ensure_document_available", AsyncMock()),
            patch.object(session_service, "generate_question", side_effect=fake_generate),
        ):
            omitted_resp = self.client.post(
                "/session/start",
                json=omitted_body,
                headers=omitted_headers,
            )
            conflict_explicit_on_omitted = self.client.post(
                "/session/start",
                json=explicit_body,
                headers=omitted_headers,
            )
            omitted_replay = self.client.post(
                "/session/start",
                json=omitted_body,
                headers=omitted_headers,
            )
            explicit_resp = self.client.post(
                "/session/start",
                json=explicit_body,
                headers=explicit_headers,
            )
            conflict_omitted_on_explicit = self.client.post(
                "/session/start",
                json=omitted_body,
                headers=explicit_headers,
            )

        self.assertEqual(omitted_resp.status_code, 200, omitted_resp.text)
        self.assertEqual(omitted_resp.json()["questions"][0]["type"], "short_answer")
        self.assertEqual(
            conflict_explicit_on_omitted.status_code,
            409,
            conflict_explicit_on_omitted.text,
        )
        self.assertEqual(
            conflict_explicit_on_omitted.json()["reason"], "payload_mismatch"
        )
        self.assertEqual(omitted_replay.status_code, 200, omitted_replay.text)
        self.assertEqual(omitted_replay.json(), omitted_resp.json())

        self.assertEqual(explicit_resp.status_code, 200, explicit_resp.text)
        self.assertEqual(explicit_resp.json()["questions"][0]["type"], "choice")
        self.assertNotEqual(
            explicit_resp.json()["session_id"], omitted_resp.json()["session_id"]
        )
        self.assertEqual(
            conflict_omitted_on_explicit.status_code,
            409,
            conflict_omitted_on_explicit.text,
        )
        self.assertEqual(
            conflict_omitted_on_explicit.json()["reason"], "payload_mismatch"
        )

        self.assertEqual(
            calls,
            [
                {
                    "document_id": "notes.md",
                    "description": "RAG",
                    "count": 1,
                    "difficulty": "hard",
                    "type": "short_answer",
                    "difficulty_score": 0.8,
                },
                {
                    "document_id": "notes.md",
                    "description": "RAG",
                    "count": 1,
                    "difficulty": "medium",
                    "type": "choice",
                    "difficulty_score": 0.5,
                },
            ],
        )

    def test_normalized_intent_survives_default_filling_and_matches_web_explicit_flags(
        self,
    ):
        omitted = SessionStartRequest.model_validate(
            {"document_id": "notes.md", "description": "RAG", "count": 1}
        )
        web_untouched = SessionStartRequest.model_validate(
            {
                "document_id": "notes.md",
                "description": "RAG",
                "count": 1,
                "difficulty": "medium",
                "type": "choice",
                "difficulty_explicit": False,
                "type_explicit": False,
            }
        )
        explicit_flagless = SessionStartRequest.model_validate(
            {
                "document_id": "notes.md",
                "description": "RAG",
                "count": 1,
                "difficulty": "medium",
                "type": "choice",
            }
        )
        web_explicit = SessionStartRequest.model_validate(
            {
                "document_id": "notes.md",
                "description": "RAG",
                "count": 1,
                "difficulty": "medium",
                "type": "choice",
                "difficulty_explicit": True,
                "type_explicit": True,
            }
        )
        partial = SessionStartRequest.model_validate(
            {
                "document_id": "notes.md",
                "description": "RAG",
                "count": 1,
                "difficulty": "medium",
            }
        )

        self.assertEqual(omitted.resolved_explicit_selection(), (False, False))
        self.assertEqual(web_untouched.resolved_explicit_selection(), (False, False))
        self.assertEqual(explicit_flagless.resolved_explicit_selection(), (True, True))
        self.assertEqual(web_explicit.resolved_explicit_selection(), (True, True))
        self.assertEqual(partial.resolved_explicit_selection(), (True, False))

        self.assertEqual(
            omitted.normalized_start_intent(), web_untouched.normalized_start_intent()
        )
        self.assertEqual(
            explicit_flagless.normalized_start_intent(),
            web_explicit.normalized_start_intent(),
        )
        self.assertNotEqual(
            omitted.normalized_start_intent(),
            explicit_flagless.normalized_start_intent(),
        )

        # Re-validating a default-filled dump or copying for a learning path stage
        # must preserve non-explicit intent rather than reading post-default fields_set.
        round_tripped = SessionStartRequest.model_validate(omitted.model_dump())
        self.assertIn("difficulty", round_tripped.model_fields_set)
        self.assertIn("type", round_tripped.model_fields_set)
        self.assertEqual(round_tripped.resolved_explicit_selection(), (False, False))
        self.assertEqual(
            round_tripped.normalized_start_intent(),
            omitted.normalized_start_intent(),
        )

        copied = omitted.model_copy(update={"description": "stage objective"})
        self.assertEqual(copied.resolved_explicit_selection(), (False, False))

    def test_web_explicit_flags_and_legacy_receipt_compatibility_with_digest_boundary(
        self,
    ):
        web_false_request = {
            "document_id": "notes.md",
            "description": "RAG",
            "count": 1,
            "difficulty": "medium",
            "type": "choice",
            "difficulty_explicit": False,
            "type_explicit": False,
            "user_id": DEFAULT_DOCUMENT_OWNER,
        }
        web_true_request = {
            **web_false_request,
            "difficulty_explicit": True,
            "type_explicit": True,
        }
        legacy_flagless_request = {
            "document_id": "notes.md",
            "description": "RAG",
            "count": 1,
            "difficulty": "medium",
            "type": "choice",
            "user_id": DEFAULT_DOCUMENT_OWNER,
        }
        for session_id, start_key, stored_request in (
            ("r7-web-false", "r7-web-false-key", web_false_request),
            ("r7-web-true", "r7-web-true-key", web_true_request),
            ("r7-legacy-flagless", "r7-legacy-flagless-key", legacy_flagless_request),
        ):
            asyncio.run(
                self.quiz_store.create(
                    QuizSessionAggregate(session=_session(session_id, status="active")),
                    start_key=start_key,
                    start_request=stored_request,
                )
            )

        with patch.object(
            session_router,
            "prepare_session",
            AsyncMock(side_effect=AssertionError("replay should not call provider")),
        ):
            # Existing Web explicit=false and explicit=true receipts stay replayable
            # and reject flipped flags.
            r_false_ok = self.client.post(
                "/session/start",
                json=web_false_request,
                headers={"Idempotency-Key": "r7-web-false-key"},
            )
            r_false_flip = self.client.post(
                "/session/start",
                json=web_true_request,
                headers={"Idempotency-Key": "r7-web-false-key"},
            )
            r_true_ok = self.client.post(
                "/session/start",
                json=web_true_request,
                headers={"Idempotency-Key": "r7-web-true-key"},
            )
            r_true_flip = self.client.post(
                "/session/start",
                json=web_false_request,
                headers={"Idempotency-Key": "r7-web-true-key"},
            )

            # Pre-R7 flagless legacy digest replays flagless retries and rejects
            # changed fields or newly supplied Web explicit flags.
            r_legacy_ok = self.client.post(
                "/session/start",
                json=legacy_flagless_request,
                headers={"Idempotency-Key": "r7-legacy-flagless-key"},
            )
            r_legacy_changed = self.client.post(
                "/session/start",
                json={**legacy_flagless_request, "difficulty": "hard"},
                headers={"Idempotency-Key": "r7-legacy-flagless-key"},
            )
            r_legacy_with_web_flags = self.client.post(
                "/session/start",
                json=web_false_request,
                headers={"Idempotency-Key": "r7-legacy-flagless-key"},
            )
            # Boundary: a pre-R7 one-way SHA-256 digest discarded whether
            # difficulty/type were omitted or explicit medium/choice, so it
            # cannot invert historical intent for flagless omitted retries.
            r_legacy_omitted_boundary = self.client.post(
                "/session/start",
                json={
                    "document_id": "notes.md",
                    "description": "RAG",
                    "count": 1,
                    "user_id": DEFAULT_DOCUMENT_OWNER,
                },
                headers={"Idempotency-Key": "r7-legacy-flagless-key"},
            )

        self.assertEqual(r_false_ok.status_code, 200, r_false_ok.text)
        self.assertEqual(r_false_ok.json()["session_id"], "r7-web-false")
        self.assertEqual(r_false_flip.status_code, 409, r_false_flip.text)
        self.assertEqual(r_false_flip.json()["reason"], "payload_mismatch")

        self.assertEqual(r_true_ok.status_code, 200, r_true_ok.text)
        self.assertEqual(r_true_ok.json()["session_id"], "r7-web-true")
        self.assertEqual(r_true_flip.status_code, 409, r_true_flip.text)
        self.assertEqual(r_true_flip.json()["reason"], "payload_mismatch")

        self.assertEqual(r_legacy_ok.status_code, 200, r_legacy_ok.text)
        self.assertEqual(r_legacy_ok.json()["session_id"], "r7-legacy-flagless")
        self.assertEqual(r_legacy_changed.status_code, 409, r_legacy_changed.text)
        self.assertEqual(r_legacy_changed.json()["reason"], "payload_mismatch")
        self.assertEqual(
            r_legacy_with_web_flags.status_code, 409, r_legacy_with_web_flags.text
        )
        self.assertEqual(
            r_legacy_with_web_flags.json()["reason"], "payload_mismatch"
        )
        self.assertEqual(
            r_legacy_omitted_boundary.status_code,
            200,
            r_legacy_omitted_boundary.text,
        )
        self.assertEqual(
            r_legacy_omitted_boundary.json()["session_id"], "r7-legacy-flagless"
        )


if __name__ == "__main__":
    unittest.main()
