"""碎片练习的 HTTP 契约：路由、状态码、请求校验，以及认证闸门。"""

from __future__ import annotations

import asyncio
import sys
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from chromadb.errors import ChromaError
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent))

from main import app
from models.quiz import Question, QuizResponse
from services import practice
from services.auth import require_user_id


def _chunks(count: int) -> list[dict]:
    return [
        {
            "chunk_id": f"doc_chunk_{index}",
            "chunk_index": index,
            "text": f"第 {index} 段。" + "间隔重复让遗忘曲线变平。" * 8,
            "page_number": None,
        }
        for index in range(count)
    ]


async def _generate(chunks, count, difficulty, type):
    marker = uuid.uuid4().hex[:6]
    return QuizResponse(
        questions=[
            Question(
                question=f"题 {marker}-{index}",
                options=["A. 甲", "B. 乙", "C. 丙", "D. 丁"],
                answer="D",
                explanation="解析",
                source="原文",
            )
            for index in range(count)
        ]
    )


class TestPracticeHttp(unittest.TestCase):
    def setUp(self) -> None:
        self.user = f"practice-http-{uuid.uuid4().hex}"
        self.documents = ["线性 代数.v2.pdf"]
        self.scheduled: list[tuple] = []

        async def get_all_document(*, owner_id):
            return [
                SimpleNamespace(name=name, metadata={"source_document_id": name}, id="v1")
                for name in self.documents
            ]

        async def get_document_chunks(document_id, *, owner_id):
            return _chunks(6)

        def schedule_build(user_id, document_id, version):
            self.scheduled.append((user_id, document_id, version))
            return True

        self.patches = [
            patch.object(practice, "get_all_document", get_all_document),
            patch.object(practice, "get_document_chunks", get_document_chunks),
            patch.object(practice, "generate_question_from_chunks", _generate),
            patch.object(practice, "schedule_build", schedule_build),
        ]
        for active in self.patches:
            active.start()
        app.dependency_overrides[require_user_id] = lambda: self.user
        self.client = TestClient(app, raise_server_exceptions=False)

    def tearDown(self) -> None:
        self.client.close()
        app.dependency_overrides.pop(require_user_id, None)
        for active in reversed(self.patches):
            active.stop()

    def _build(self) -> None:
        asyncio.run(practice.build_deck_batch(self.user, self.documents[0], "v1"))

    def test_today_lists_documents_before_any_deck_exists(self):
        response = self.client.get("/practice/today")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["decks"][0]["document_id"], "线性 代数.v2.pdf")
        self.assertEqual(body["decks"][0]["build"]["status"], "not_started")
        self.assertEqual((body["due_count"], body["new_count"]), (0, 0))

    def test_build_starts_generation_and_reports_the_deck(self):
        response = self.client.post(
            "/practice/decks/build", json={"document_id": "线性 代数.v2.pdf"}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["deck"]["document_id"], "线性 代数.v2.pdf")
        self.assertEqual(self.scheduled, [(self.user, "线性 代数.v2.pdf", "v1")])

    def test_build_for_a_missing_document_is_404(self):
        response = self.client.post("/practice/decks/build", json={"document_id": "nope.md"})

        self.assertEqual(response.status_code, 404)
        self.assertEqual(self.scheduled, [])

    def test_full_round_trip_take_cards_answer_and_see_progress(self):
        self._build()

        session = self.client.post("/practice/sessions", json={"count": 3}).json()
        self.assertEqual(len(session["cards"]), 3)
        card = session["cards"][0]
        self.assertEqual((card["answer_index"], card["kind"]), (3, "new"))
        self.assertIsNone(card["page_number"])

        review = {
            "review_id": "r-" + uuid.uuid4().hex,
            "session_id": session["session_id"],
            "card_id": card["card_id"],
            "selected_index": 3,
        }
        first = self.client.post("/practice/reviews", json=review)
        replay = self.client.post("/practice/reviews", json=review)

        self.assertEqual(first.status_code, 200)
        self.assertEqual((first.json()["correct"], first.json()["applied"]), (True, True))
        self.assertEqual(replay.json()["applied"], False)
        today = self.client.get("/practice/today").json()
        self.assertEqual((today["answered_today"], today["correct_today"]), (1, 1))
        self.assertEqual(today["streak_days"], 1)
        # 6 个片段 = 3 个窗口；第三个窗口要的是判断题，替身给的答案是 "D"，整窗被丢弃。
        self.assertEqual(today["new_count"], 5)

    def test_session_for_a_missing_document_is_404(self):
        response = self.client.post(
            "/practice/sessions", json={"count": 5, "document_id": "nope.md"}
        )
        self.assertEqual(response.status_code, 404)

    def test_review_for_an_unknown_card_is_404(self):
        response = self.client.post(
            "/practice/reviews",
            json={"review_id": "r-12345678", "card_id": "pc_" + "a" * 24, "selected_index": 0},
        )
        self.assertEqual(response.status_code, 404)

    def test_a_choice_that_is_not_on_the_card_is_422(self):
        self._build()
        card = self.client.post("/practice/sessions", json={"count": 1}).json()["cards"][0]

        response = self.client.post(
            "/practice/reviews",
            json={"review_id": "r-12345678", "card_id": card["card_id"], "selected_index": 7},
        )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.client.get("/practice/today").json()["answered_today"], 0)

    def test_an_answer_that_was_not_saved_is_a_503_so_the_client_resends(self):
        self._build()
        card = self.client.post("/practice/sessions", json={"count": 1}).json()["cards"][0]
        review = {"review_id": "r-12345678", "card_id": card["card_id"],
                  "selected_index": card["answer_index"]}

        with patch.object(practice, "persist_memory_snapshot", AsyncMock(return_value=False)):
            failed = self.client.post("/practice/reviews", json=review)
        resent = self.client.post("/practice/reviews", json=review)

        self.assertEqual(failed.status_code, 503)
        self.assertNotIn("snapshot", failed.text)
        self.assertEqual(resent.status_code, 200)
        self.assertEqual(self.client.get("/practice/today").json()["answered_today"], 1)

    def test_malformed_requests_are_rejected_before_any_work(self):
        for path, payload in (
            ("/practice/sessions", {"count": 0}),
            ("/practice/sessions", {"count": 21}),
            ("/practice/sessions", {"count": 5, "local_date": "30/11/2026"}),
            ("/practice/decks/build", {"document_id": "   "}),
            ("/practice/decks/build", {"document_id": "a.md", "local_date": "tomorrow"}),
            ("/practice/reviews", {"review_id": "short", "card_id": "pc_" + "a" * 24,
                                   "selected_index": 0}),
            ("/practice/reviews", {"review_id": "r-12345678", "card_id": "../etc",
                                   "selected_index": 0}),
            ("/practice/reviews", {"review_id": "r-12345678", "card_id": "pc_" + "a" * 24,
                                   "selected_index": -1}),
        ):
            with self.subTest(path=path, payload=payload):
                self.assertEqual(self.client.post(path, json=payload).status_code, 422)
        self.assertEqual(
            self.client.get("/practice/today", params={"local_date": "today"}).status_code, 422
        )

    def test_document_store_outage_is_a_503_not_a_crash(self):
        async def broken(*, owner_id):
            raise ChromaError("chroma down")

        with patch.object(practice, "get_all_document", broken):
            self.assertEqual(self.client.get("/practice/today").status_code, 503)
            self.assertEqual(
                self.client.post("/practice/sessions", json={"count": 5}).status_code, 503
            )


class TestPracticeAuthGate(unittest.TestCase):
    def test_every_practice_endpoint_requires_the_access_token_when_one_is_set(self):
        token = "practice-gate-token-0123456789"
        with patch.dict("os.environ", {"STUDYLOOP_AUTH_TOKEN": token}):
            client = TestClient(app, raise_server_exceptions=False)
            try:
                self.assertEqual(client.get("/practice/today").status_code, 401)
                for path in ("/practice/decks/build", "/practice/sessions", "/practice/reviews"):
                    with self.subTest(path=path):
                        self.assertEqual(client.post(path, json={}).status_code, 401)
            finally:
                client.close()


if __name__ == "__main__":
    unittest.main()
