"""R5 regression tests: due retest for already-resolved wrong questions (Issue 6)."""

from __future__ import annotations

import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from langgraph.store.memory import InMemoryStore

import main
import routers.session as session_router
import routers.wrong_questions as wrong_questions_router
import services.learner_preferences as learner_preferences
import services.memory as memory
import services.session as session_service
import services.srs as srs
from models.grader import GradingReport, QuestionGrade
from models.quiz import Question
from models.session import QuizSession
from services.memory_persist import save_snapshot
from services.quiz_sessions import QuizSessionStore
from services.vectorstore import DEFAULT_DOCUMENT_OWNER


def _q(text: str, answer: str = "A", *, source: str = "chunk-1") -> Question:
    return Question(
        question=text,
        options=["A. 正确", "B. 错误"],
        answer=answer,
        explanation="解析说明",
        source=source,
        type="choice",
    )


def _report(session_id: str, grades: list[QuestionGrade]) -> GradingReport:
    total = len(grades)
    correct = sum(1 for g in grades if g.is_correct)
    return GradingReport(
        session_id=session_id,
        total=total,
        correct=correct,
        score=round(correct / total, 2) if total else 0.0,
        grades=grades,
    )


class TestRemediationR5DueRetest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.snap_path = str(Path(self.temp_dir.name) / "memory.json")

        self.store_patch = patch.object(memory, "store", InMemoryStore())
        self.store_patch.start()
        self.addCleanup(self.store_patch.stop)

        self.db_patch = patch.object(memory, "DATABASE_URL", None)
        self.db_patch.start()
        self.addCleanup(self.db_patch.stop)

        self.snap_patch = patch.object(
            memory,
            "persist_memory_snapshot",
            AsyncMock(side_effect=lambda *, strict=False: save_snapshot(self.snap_path)),
        )
        self.snap_patch.start()
        self.addCleanup(self.snap_patch.stop)

        self.quiz_store = QuizSessionStore(
            sqlite_path=str(Path(self.temp_dir.name) / "r5_quiz.sqlite3")
        )

    def _app_patches(self):
        return (
            patch.object(wrong_questions_router, "quiz_sessions", self.quiz_store),
            patch.object(session_router, "quiz_sessions", self.quiz_store),
            patch.object(main, "_load_memory_snapshot", AsyncMock()),
            patch.object(main, "_save_memory_snapshot", AsyncMock()),
            patch.object(main, "_connect_mcp_live_servers", AsyncMock()),
            patch.object(main, "_cleanup_mcp_live_servers", AsyncMock()),
        )

    async def test_resolved_wrong_question_due_retest_advances_to_6_days_and_isolates_siblings(self):
        uid = DEFAULT_DOCUMENT_OWNER
        doc_a = "A.pdf"
        doc_b = "B.pdf"

        # Day D (2026-06-01): wrong on "链式法则" in A.pdf AND same-named "链式法则" in B.pdf
        q_a = _q("复合函数求导的链式法则是什么？")
        q_b = _q("B文档中的链式法则是什么？")
        with patch.object(memory, "_now_iso", return_value="2026-06-01T09:00:00"):
            await memory.commit_learning_memory(
                uid,
                _report(
                    "a-d0",
                    [
                        QuestionGrade(
                            index=0,
                            question=q_a.question,
                            user_answer="B",
                            correct_answer="A",
                            is_correct=False,
                            knowledge_gap="链式法则",
                        )
                    ],
                ),
                doc_a,
                questions=[q_a],
            )
            await memory.commit_learning_memory(
                uid,
                _report(
                    "b-d0",
                    [
                        QuestionGrade(
                            index=0,
                            question=q_b.question,
                            user_answer="B",
                            correct_answer="A",
                            is_correct=False,
                            knowledge_gap="链式法则",
                        )
                    ],
                ),
                doc_b,
                questions=[q_b],
            )

        p1, p2, p3, p4, p5, p6 = self._app_patches()
        with p1, p2, p3, p4, p5, p6, TestClient(main.app) as client:
            # Day D+1 (2026-06-02): normal wrong-question practice resolves A.pdf "链式法则"
            with patch.object(memory, "_now_iso", return_value="2026-06-02T09:00:00"):
                start1 = client.post(f"/wrong-questions/{doc_a}/practice")
                self.assertEqual(start1.status_code, 200, start1.text)
                sid1 = start1.json()["session_id"]

                ans1 = client.post(
                    f"/session/{sid1}/answer",
                    json={"answer": "A", "question_index": 0},
                )
                self.assertEqual(ans1.status_code, 200, ans1.text)

                # Normal wrong bank is now empty and ordinary practice returns 404
                bank_resp = client.get(f"/wrong-questions/{doc_a}")
                self.assertEqual(bank_resp.status_code, 200)
                self.assertEqual(bank_resp.json()["total"], 0)
                self.assertEqual(
                    client.post(f"/wrong-questions/{doc_a}/practice").status_code,
                    404,
                )

                # Seed unrelated point "积分变换" on A.pdf (due D+2, streak=0)
                q_unrelated = _q("傅里叶积分变换的定义？")
                await memory.commit_learning_memory(
                    uid,
                    _report(
                        "a-unrelated-d1",
                        [
                            QuestionGrade(
                                index=0,
                                question=q_unrelated.question,
                                user_answer="B",
                                correct_answer="A",
                                is_correct=False,
                                knowledge_gap="积分变换",
                            )
                        ],
                    ),
                    doc_a,
                    questions=[q_unrelated],
                )

            # Day D+2 (2026-06-03): "链式法则" is due again despite being resolved!
            with patch.object(memory, "_now_iso", return_value="2026-06-03T09:00:00"):
                due_resp = client.get(
                    f"/user/{uid}/reviews/due", params={"document_id": doc_a}
                )
                self.assertEqual(due_resp.status_code, 200, due_resp.text)
                due_items = {row["point"]: row for row in due_resp.json()["items"]}
                self.assertIn("链式法则", due_items)
                self.assertIn("积分变换", due_items)
                chain_target_id = due_items["链式法则"]["target_id"]
                unrelated_target_id = due_items["积分变换"]["target_id"]

                # Start due retest with target_id + Idempotency-Key
                start2 = client.post(
                    f"/wrong-questions/{doc_a}/practice",
                    json={"due_target_id": chain_target_id},
                    headers={"Idempotency-Key": "r5-due-retest-key-1"},
                )
                self.assertEqual(start2.status_code, 200, start2.text)
                body2 = start2.json()
                sid2 = body2["session_id"]
                self.assertEqual(body2["total"], 1)
                self.assertEqual(body2["questions"][0]["question"], q_a.question)

                # Same Idempotency-Key + same due_target_id replays same session
                replay = client.post(
                    f"/wrong-questions/{doc_a}/practice",
                    json={"due_target_id": chain_target_id},
                    headers={"Idempotency-Key": "r5-due-retest-key-1"},
                )
                self.assertEqual(replay.status_code, 200)
                self.assertEqual(replay.json()["session_id"], sid2)

                # Same Idempotency-Key + different due_target_id (or no target) conflicts (409)
                conflict1 = client.post(
                    f"/wrong-questions/{doc_a}/practice",
                    json={"due_target_id": unrelated_target_id},
                    headers={"Idempotency-Key": "r5-due-retest-key-1"},
                )
                self.assertEqual(conflict1.status_code, 409)
                conflict2 = client.post(
                    f"/wrong-questions/{doc_a}/practice",
                    headers={"Idempotency-Key": "r5-due-retest-key-1"},
                )
                self.assertEqual(conflict2.status_code, 409)

                # Server attached signed QuestionProvenanceSidecar bound to original resolved error
                stored2 = await self.quiz_store.inspect(sid2)
                self.assertEqual(stored2.aggregate.origin, "wrong_question")
                self.assertIsNotNone(stored2.aggregate.question_provenance)
                self.assertEqual(
                    stored2.aggregate.question_provenance.entries[0].source_error_id,
                    "a-d0:0",
                )

                # Submit real answer via /session/{sid}/answer -> advances SM-2 to interval=6!
                ans2 = client.post(
                    f"/session/{sid2}/answer",
                    json={"answer": "A", "question_index": 0},
                )
                self.assertEqual(ans2.status_code, 200, ans2.text)

        # Verify D+2 correct -> interval=6 (not due on D+7 2026-06-08, due on D+8 2026-06-09)
        self.assertNotIn(
            "链式法则", await srs.get_due_reviews(uid, doc_a, today=date(2026, 6, 8))
        )
        due_d8 = {
            row["point"]: row
            for row in await srs.get_due_review_items(uid, doc_a, today=date(2026, 6, 9))
        }
        self.assertEqual(due_d8["链式法则"]["interval"], 6)
        self.assertEqual(due_d8["链式法则"]["streak"], 2)
        self.assertEqual(due_d8["链式法则"]["due"], "2026-06-09")

        # Unrelated point in A.pdf is untouched
        self.assertEqual(due_d8["积分变换"]["interval"], 1)
        self.assertEqual(due_d8["积分变换"]["streak"], 0)
        self.assertEqual(due_d8["积分变换"]["due"], "2026-06-03")

        # Same-named point in B.pdf is untouched
        due_b = await srs.get_due_review_items(uid, doc_b, today=date(2026, 6, 3))
        self.assertEqual(len(due_b), 1)
        self.assertEqual(due_b[0]["point"], "链式法则")
        self.assertEqual(due_b[0]["interval"], 1)
        self.assertEqual(due_b[0]["streak"], 0)
        self.assertEqual(due_b[0]["due"], "2026-06-02")

    async def test_due_retest_rejects_forged_cross_doc_not_due_paused_ignored_and_spoof(self):
        uid = DEFAULT_DOCUMENT_OWNER
        doc_a = "A.pdf"
        doc_b = "B.pdf"

        q_a = _q("链式法则原题")
        q_b = _q("他文档同名原题")
        with patch.object(memory, "_now_iso", return_value="2026-06-01T09:00:00"):
            await memory.commit_learning_memory(
                uid,
                _report(
                    "sec-a",
                    [
                        QuestionGrade(
                            index=0,
                            question=q_a.question,
                            user_answer="B",
                            correct_answer="A",
                            is_correct=False,
                            knowledge_gap="链式法则",
                        )
                    ],
                ),
                doc_a,
                questions=[q_a],
            )
            await memory.commit_learning_memory(
                uid,
                _report(
                    "sec-b",
                    [
                        QuestionGrade(
                            index=0,
                            question=q_b.question,
                            user_answer="B",
                            correct_answer="A",
                            is_correct=False,
                            knowledge_gap="链式法则",
                        )
                    ],
                ),
                doc_b,
                questions=[q_b],
            )

        due_a = await srs.get_due_review_items(uid, doc_a, today=date(2026, 6, 2))
        due_b = await srs.get_due_review_items(uid, doc_b, today=date(2026, 6, 2))
        target_a = due_a[0]["target_id"]
        target_b = due_b[0]["target_id"]

        p1, p2, p3, p4, p5, p6 = self._app_patches()
        with p1, p2, p3, p4, p5, p6, TestClient(main.app) as client:
            # 1. Not due yet (same day D = 2026-06-01) -> 404
            with patch.object(memory, "_now_iso", return_value="2026-06-01T12:00:00"):
                self.assertEqual(
                    client.post(
                        f"/wrong-questions/{doc_a}/practice",
                        json={"due_target_id": target_a},
                    ).status_code,
                    404,
                )

            with patch.object(memory, "_now_iso", return_value="2026-06-02T09:00:00"):
                # 2. Forged target_id (unknown valid format) -> 404
                self.assertEqual(
                    client.post(
                        f"/wrong-questions/{doc_a}/practice",
                        json={"due_target_id": "due_" + "0" * 32},
                    ).status_code,
                    404,
                )
                # 3. Malformed target_id (raw error_id) & extra client fields -> 422
                self.assertEqual(
                    client.post(
                        f"/wrong-questions/{doc_a}/practice",
                        json={"due_target_id": "sec-a:0"},
                    ).status_code,
                    422,
                )
                self.assertEqual(
                    client.post(
                        f"/wrong-questions/{doc_a}/practice",
                        json={"due_target_id": target_a, "source_error_id": "sec-a:0"},
                    ).status_code,
                    422,
                )
                # 4. Cross-document target (B.pdf target sent to A.pdf) -> 404
                self.assertEqual(
                    client.post(
                        f"/wrong-questions/{doc_a}/practice",
                        json={"due_target_id": target_b},
                    ).status_code,
                    404,
                )
                # 5. Paused document -> 404
                ctrl = await learner_preferences.update_memory_controls(
                    uid,
                    expected_revision=0,
                    pause_document_id=doc_a,
                    idempotency_key="r5-pause-doc-a",
                )
                self.assertEqual(
                    client.post(
                        f"/wrong-questions/{doc_a}/practice",
                        json={"due_target_id": target_a},
                    ).status_code,
                    404,
                )
                # Resume document, then ignore weak point -> 404
                ctrl = await learner_preferences.update_memory_controls(
                    uid,
                    expected_revision=ctrl["revision"],
                    resume_document_id=doc_a,
                    ignore_weak_points=[{"document_id": doc_a, "point": "链式法则"}],
                    idempotency_key="r5-ignore-pt-a",
                )
                self.assertEqual(
                    client.post(
                        f"/wrong-questions/{doc_a}/practice",
                        json={"due_target_id": target_a},
                    ).status_code,
                    404,
                )

        # 6. Question-generated source="wrong-question:sec-b:0" on standard quiz cannot self-authorize
        spoof_q = _q("伪造来源题", source="wrong-question:sec-b:0")
        with patch.object(memory, "_now_iso", return_value="2026-06-02T10:00:00"):
            await memory.commit_learning_memory(
                uid,
                _report(
                    "spoof-std",
                    [
                        QuestionGrade(
                            index=0,
                            question=spoof_q.question,
                            user_answer="A",
                            correct_answer="A",
                            is_correct=True,
                        )
                    ],
                ),
                doc_b,
                questions=[spoof_q],
                session_origin="standard",
            )
        due_b_after = await srs.get_due_review_items(uid, doc_b, today=date(2026, 6, 2))
        self.assertEqual(due_b_after[0]["streak"], 0)
        self.assertEqual(due_b_after[0]["due"], "2026-06-02")

    async def test_low_confidence_stem_fallback_due_retest_targets_only_selected_error(self):
        uid = DEFAULT_DOCUMENT_OWNER
        doc = "dl.md"
        shared_prefix = "在深度神经网络反向传播计算梯度与参数更新的过程中以下哪一项叙述是完全准确且必然成立的？"
        q0 = _q(shared_prefix + "【题0】")
        q1 = _q(shared_prefix + "【题1】")
        sess = QuizSession(
            session_id="prefix-d0",
            document_id=doc,
            user_id=uid,
            questions=[q0, q1],
            user_answers=["B", "B"],
            status="completed",
        )
        with patch.object(memory, "_now_iso", return_value="2026-06-01T09:00:00"):
            await session_service.write_objective_profile(sess, sess.session_id)

        p1, p2, p3, p4, p5, p6 = self._app_patches()
        with p1, p2, p3, p4, p5, p6, TestClient(main.app) as client:
            # D+1: due-retest ONLY prefix-d0:0 -> resolves prefix-d0:0, streak=1, due D+2
            with patch.object(memory, "_now_iso", return_value="2026-06-02T09:00:00"):
                due_d1 = client.get(
                    f"/user/{uid}/reviews/due", params={"document_id": doc}
                ).json()["items"]
                by_eid = {row["source_error_id"]: row for row in due_d1}
                target_0 = by_eid["prefix-d0:0"]["target_id"]

                s1 = client.post(
                    f"/wrong-questions/{doc}/practice",
                    json={"due_target_id": target_0},
                )
                self.assertEqual(s1.status_code, 200, s1.text)
                self.assertEqual(s1.json()["questions"][0]["question"], q0.question)
                self.assertEqual(
                    client.post(
                        f"/session/{s1.json()['session_id']}/answer",
                        json={"answer": "A", "question_index": 0},
                    ).status_code,
                    200,
                )

            # D+2: due-retest already-resolved prefix-d0:0 -> advances ONLY prefix-d0:0 to interval=6
            with patch.object(memory, "_now_iso", return_value="2026-06-03T09:00:00"):
                s2 = client.post(
                    f"/wrong-questions/{doc}/practice",
                    json={"due_target_id": target_0},
                )
                self.assertEqual(s2.status_code, 200, s2.text)
                self.assertEqual(
                    client.post(
                        f"/session/{s2.json()['session_id']}/answer",
                        json={"answer": "A", "question_index": 0},
                    ).status_code,
                    200,
                )

        due_d8 = {
            row["source_error_id"]: row
            for row in await srs.get_due_review_items(uid, doc, today=date(2026, 6, 9))
        }
        self.assertEqual(due_d8["prefix-d0:0"]["interval"], 6)
        self.assertEqual(due_d8["prefix-d0:0"]["streak"], 2)
        self.assertEqual(due_d8["prefix-d0:1"]["interval"], 1)
        self.assertEqual(due_d8["prefix-d0:1"]["streak"], 0)


if __name__ == "__main__":
    unittest.main()


class TestDueTargetLookup(unittest.IsolatedAsyncioTestCase):
    async def test_older_resolved_source_and_its_confirmed_alias_are_both_reviewable(self):
        from services.concept_identity import register_confirmed_alias
        from services.wrong_questions import _entries_for_due_target

        user, doc = "old-target-user", "algorithms.pdf"
        with patch.object(memory, "store", InMemoryStore()):
            await register_confirmed_alias(
                user, document_id=doc, canonical_name="动态规划", alias_text="DP"
            )
            ns = memory._bank_ns(user, "error_log")
            source = {
                "document_id": doc,
                "question": "背包问题的最优子结构是什么？",
                "correct_answer": "子问题最优解组合",
                "knowledge_gap": "DP",
                "resolved_at": "2026-03-02",
                "timestamp": "2026-03-01",
            }
            memory.store.put(ns, "old", source)
            for idx in range(200):
                memory.store.put(ns, f"other:{idx}", {
                    **source, "knowledge_gap": "遍历", "timestamp": "2026-03-05"
                })
            for point in ("DP", "动态规划"):
                with self.subTest(point=point):
                    entries = await _entries_for_due_target(user, doc, {"point": point})
                    self.assertEqual([e.entry_id for e in entries], ["old"])
