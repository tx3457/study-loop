"""Stage C tests: evidence-backed concept SRS scheduling, provenance sidecars, and unified commit."""

from __future__ import annotations

import copy
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from langgraph.store.memory import InMemoryStore

import main
import routers.adaptive as adaptive_router
import routers.session as session_router
import routers.user as user_router
import routers.wrong_questions as wrong_questions_router
import services.memory as memory
import services.memory_context as memory_context
import services.practice as practice_service
import services.session as session_service
import services.srs as srs
from models.adaptive import NextStepDecision
from models.grader import GradingReport, QuestionGrade
from models.learning_path import LearningPath
from models.quiz import Question, QuizResponse
from models.session import (
    LearningPathQuizSource,
    QuestionProvenanceEntry,
    QuestionProvenanceSidecar,
    QuizSession,
    QuizSessionAggregate,
)
from services.adaptive_sessions import AdaptiveSessionStore
from services.learning_path_store import LearningPathStore
from services.memory_persist import save_snapshot
from services.quiz_sessions import QuizSessionStore
from services.vectorstore import DEFAULT_DOCUMENT_OWNER


def _q(
    text: str,
    answer: str = "A",
    *,
    source: str = "chunk-1",
    qtype: str = "choice",
) -> Question:
    return Question(
        question=text,
        options=["A. 正确", "B. 错误"] if qtype != "short_answer" else None,
        answer=answer,
        explanation="解析说明",
        source=source,
        type=qtype,
    )


def _report(
    session_id: str,
    grades: list[QuestionGrade],
) -> GradingReport:
    total = len(grades)
    correct = sum(1 for g in grades if g.is_correct)
    return GradingReport(
        session_id=session_id,
        total=total,
        correct=correct,
        score=round(correct / total, 2) if total else 0.0,
        grades=grades,
    )


class TestStageCReviewCommit(unittest.IsolatedAsyncioTestCase):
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

    async def test_sm2_lifecycle_d_wrong_d1_correct_1d_second_correct_6d_and_reset(self):
        uid = "srs-lifecycle-u"
        doc = "linear.md"
        day_d = date(2026, 6, 1)

        # Day D: wrong answer registers "矩阵求导" (D not due, D+1 due)
        q1 = _q("矩阵求导的基本规则是什么？")
        r1 = _report(
            "sess-d0",
            [
                QuestionGrade(
                    index=0,
                    question=q1.question,
                    user_answer="B",
                    correct_answer="A",
                    is_correct=False,
                    knowledge_gap="矩阵求导",
                )
            ],
        )
        with patch.object(memory, "_now_iso", return_value="2026-06-01T09:00:00"):
            await memory.commit_learning_memory(uid, r1, doc, questions=[q1])

        self.assertNotIn("矩阵求导", await srs.get_due_reviews(uid, doc, today=day_d))
        self.assertIn("矩阵求导", await srs.get_due_reviews(uid, doc, today=day_d + timedelta(days=1)))

        # Day D+1: verified wrong-question repractice CORRECT -> resolves weak point AND advances SM-2 to interval=1 (due D+2)
        repractice_q = _q(q1.question, source="wrong-question:sess-d0:0")
        prov_repractice = QuestionProvenanceSidecar.build(
            subject=uid,
            document_id=doc,
            origin="wrong_question",
            entries=[
                QuestionProvenanceEntry(
                    question_index=0,
                    kind="wrong_question",
                    source_error_id="sess-d0:0",
                )
            ],
        )
        r2 = _report(
            "sess-d1-correct",
            [
                QuestionGrade(
                    index=0,
                    question=q1.question,
                    user_answer="A",
                    correct_answer="A",
                    is_correct=True,
                )
            ],
        )
        with patch.object(memory, "_now_iso", return_value="2026-06-02T09:00:00"):
            await memory.commit_learning_memory(
                uid,
                r2,
                doc,
                questions=[repractice_q],
                session_origin="wrong_question",
                question_provenance=prov_repractice,
            )

        # Weak point exited "unresolved", yet SRS remains scheduled for D+2 (separate states!)
        self.assertEqual(await memory.get_weak_points(uid, doc), [])
        self.assertNotIn("矩阵求导", await srs.get_due_reviews(uid, doc, today=day_d + timedelta(days=1)))
        due_d2 = await srs.get_due_review_items(uid, doc, today=day_d + timedelta(days=2))
        self.assertEqual(len(due_d2), 1)
        self.assertEqual(due_d2[0]["point"], "矩阵求导")
        self.assertEqual(due_d2[0]["interval"], 1)
        self.assertEqual(due_d2[0]["streak"], 1)
        self.assertEqual(due_d2[0]["due"], "2026-06-03")

        # Day D+2: 2nd consecutive correct (verified concept_target provenance) -> interval=6 (due 2026-06-09)
        prov_target = QuestionProvenanceSidecar.build(
            subject=uid,
            document_id=doc,
            origin="standard",
            entries=[
                QuestionProvenanceEntry(
                    question_index=0,
                    kind="concept_target",
                    target_point="矩阵求导",
                )
            ],
        )
        r3 = _report(
            "sess-d2-correct",
            [
                QuestionGrade(
                    index=0,
                    question="矩阵求导进阶题",
                    user_answer="A",
                    correct_answer="A",
                    is_correct=True,
                )
            ],
        )
        with patch.object(memory, "_now_iso", return_value="2026-06-03T09:00:00"):
            await memory.commit_learning_memory(
                uid,
                r3,
                doc,
                questions=[_q("矩阵求导进阶题")],
                session_origin="standard",
                question_provenance=prov_target,
            )
        self.assertEqual(await srs.get_due_reviews(uid, doc, today=date(2026, 6, 8)), [])
        due_d8 = await srs.get_due_review_items(uid, doc, today=date(2026, 6, 9))
        self.assertEqual(due_d8[0]["interval"], 6)
        self.assertEqual(due_d8[0]["streak"], 2)
        self.assertEqual(due_d8[0]["due"], "2026-06-09")

        # Day D+8: wrong again -> resets n=0, interval=1, due 2026-06-10
        r4 = _report(
            "sess-d8-wrong",
            [
                QuestionGrade(
                    index=0,
                    question="矩阵求导复测",
                    user_answer="B",
                    correct_answer="A",
                    is_correct=False,
                    knowledge_gap="矩阵求导",
                )
            ],
        )
        with patch.object(memory, "_now_iso", return_value="2026-06-09T09:00:00"):
            await memory.commit_learning_memory(uid, r4, doc, questions=[_q("矩阵求导复测")])
        due_d9 = await srs.get_due_review_items(uid, doc, today=date(2026, 6, 10))
        self.assertEqual(due_d9[0]["interval"], 1)
        self.assertEqual(due_d9[0]["streak"], 0)
        self.assertEqual(due_d9[0]["due"], "2026-06-10")

    async def test_multi_question_same_point_in_one_session_collapses_once(self):
        uid = "srs-multi-u"
        doc = "calc.md"

        # Seed "链式法则" on 2026-06-01
        with patch.object(memory, "_now_iso", return_value="2026-06-01T09:00:00"):
            await memory.commit_learning_memory(
                uid,
                _report(
                    "seed",
                    [
                        QuestionGrade(
                            index=0,
                            question="Q0",
                            user_answer="B",
                            correct_answer="A",
                            is_correct=False,
                            knowledge_gap="链式法则",
                        )
                    ],
                ),
                doc,
                questions=[_q("Q0")],
            )

        # Two verified questions targeting "链式法则" in ONE session: both correct -> advances ONCE (n=1, interval=1, NOT 6)
        prov_two = QuestionProvenanceSidecar.build(
            subject=uid,
            document_id=doc,
            origin="standard",
            entries=[
                QuestionProvenanceEntry(question_index=0, kind="concept_target", target_point="链式法则"),
                QuestionProvenanceEntry(question_index=1, kind="concept_target", target_point="链式法则"),
            ],
        )
        with patch.object(memory, "_now_iso", return_value="2026-06-02T09:00:00"):
            await memory.commit_learning_memory(
                uid,
                _report(
                    "two-right",
                    [
                        QuestionGrade(index=0, question="Q1", user_answer="A", correct_answer="A", is_correct=True),
                        QuestionGrade(index=1, question="Q2", user_answer="A", correct_answer="A", is_correct=True),
                    ],
                ),
                doc,
                questions=[_q("Q1"), _q("Q2")],
                question_provenance=prov_two,
            )
        due = await srs.get_due_review_items(uid, doc, today=date(2026, 6, 3))
        self.assertEqual(due[0]["streak"], 1)
        self.assertEqual(due[0]["interval"], 1)

        # Two questions targeting "链式法则" in ONE session: 1 right + 1 wrong -> net WRONG (reset to n=0, interval=1)
        with patch.object(memory, "_now_iso", return_value="2026-06-03T09:00:00"):
            await memory.commit_learning_memory(
                uid,
                _report(
                    "one-right-one-wrong",
                    [
                        QuestionGrade(index=0, question="Q3", user_answer="A", correct_answer="A", is_correct=True),
                        QuestionGrade(
                            index=1,
                            question="Q4",
                            user_answer="B",
                            correct_answer="A",
                            is_correct=False,
                            knowledge_gap="链式法则",
                        ),
                    ],
                ),
                doc,
                questions=[_q("Q3"), _q("Q4")],
                question_provenance=prov_two,
            )
        due_after = await srs.get_due_review_items(uid, doc, today=date(2026, 6, 4))
        self.assertEqual(due_after[0]["streak"], 0)
        self.assertEqual(due_after[0]["interval"], 1)

    async def test_spoofed_prefix_unproved_correct_and_wrong_repractice_new_feedback(self):
        uid = "srs-spoof-u"
        doc = "retrieval.md"

        # Day 1: original wrong answer on "混合检索" and unrelated point "向量量化"
        q_orig = _q("RRF 融合原理？")
        with patch.object(memory, "_now_iso", return_value="2026-06-01T09:00:00"):
            await memory.commit_learning_memory(
                uid,
                _report(
                    "orig-1",
                    [
                        QuestionGrade(
                            index=0,
                            question=q_orig.question,
                            user_answer="B",
                            correct_answer="A",
                            is_correct=False,
                            knowledge_gap="混合检索",
                        ),
                        QuestionGrade(
                            index=1,
                            question="PQ 原理？",
                            user_answer="B",
                            correct_answer="A",
                            is_correct=False,
                            knowledge_gap="向量量化",
                        ),
                    ],
                ),
                doc,
                questions=[q_orig, _q("PQ 原理？")],
            )

        # Spoofed model-authored prefix in a standard quiz must neither resolve error_log nor advance SRS
        spoofed_q = _q("伪造前缀题", source="wrong-question:orig-1:0")
        with patch.object(memory, "_now_iso", return_value="2026-06-02T09:00:00"):
            await memory.commit_learning_memory(
                uid,
                _report(
                    "spoof-1",
                    [
                        QuestionGrade(
                            index=0,
                            question=spoofed_q.question,
                            user_answer="A",
                            correct_answer="A",
                            is_correct=True,
                        )
                    ],
                ),
                doc,
                questions=[spoofed_q],
            )
        err = memory.store.get(("users", uid, "error_log"), "orig-1:0")
        self.assertIsNone(err.value.get("resolved_at"))

        # Wrong-question repractice WRONG with a brand-new AI gap wording must reset "混合检索"
        # and MUST NOT create a second schedule entry or disturb unrelated "向量量化"!
        prov_wq = QuestionProvenanceSidecar.build(
            subject=uid,
            document_id=doc,
            origin="wrong_question",
            entries=[
                QuestionProvenanceEntry(
                    question_index=0,
                    kind="wrong_question",
                    source_error_id="orig-1:0",
                )
            ],
        )
        with patch.object(memory, "_now_iso", return_value="2026-06-02T10:00:00"):
            await memory.commit_learning_memory(
                uid,
                _report(
                    "repractice-wrong-new-text",
                    [
                        QuestionGrade(
                            index=0,
                            question=q_orig.question,
                            user_answer="B",
                            correct_answer="A",
                            is_correct=False,
                            knowledge_gap="完全不同的新反馈措辞",
                        )
                    ],
                ),
                doc,
                questions=[_q(q_orig.question, source="wrong-question:orig-1:0")],
                session_origin="wrong_question",
                question_provenance=prov_wq,
            )
        sched = await memory.read_bank_state(uid, "review_schedule")
        points_in_sched = {item["point"] for item in sched["items"].values()}
        self.assertEqual(points_in_sched, {"混合检索", "向量量化"})
        # Unrelated "向量量化" still due on 2026-06-02; "混合检索" reset to due 2026-06-03
        due_d2 = await srs.get_due_review_items(uid, doc, today=date(2026, 6, 2))
        self.assertEqual([row["point"] for row in due_d2], ["向量量化"])

        # Cross-document / missing error_id in provenance sidecar is counted in unprovable_attribution_count
        prov_bad = QuestionProvenanceSidecar.build(
            subject=uid,
            document_id=doc,
            origin="wrong_question",
            entries=[
                QuestionProvenanceEntry(
                    question_index=0,
                    kind="wrong_question",
                    source_error_id="nonexistent:99",
                )
            ],
        )
        with patch.object(memory, "_now_iso", return_value="2026-06-02T11:00:00"):
            await memory.commit_learning_memory(
                uid,
                _report(
                    "repractice-bad-ref",
                    [
                        QuestionGrade(
                            index=0,
                            question="Q",
                            user_answer="A",
                            correct_answer="A",
                            is_correct=True,
                        )
                    ],
                ),
                doc,
                questions=[_q("Q", source="wrong-question:nonexistent:99")],
                session_origin="wrong_question",
                question_provenance=prov_bad,
            )
        src = memory.store.get(("users", uid, "session_sources"), "repractice-bad-ref")
        self.assertEqual(src.value["unprovable_attribution_count"], 1)

    async def test_low_confidence_40_char_stem_fallback_distinguishes_same_prefix_questions(self):
        uid = "srs-prefix-u"
        doc = "dl.md"
        shared_prefix = "在深度神经网络反向传播计算梯度与参数更新的过程中以下哪一项叙述是完全准确且必然成立的？"
        self.assertGreater(len(shared_prefix), 40)
        q0 = _q(shared_prefix + "【第一题变体】")
        q1 = _q(shared_prefix + "【第二题变体】")
        session = QuizSession(
            session_id="obj-prefix-s1",
            document_id=doc,
            user_id=uid,
            questions=[q0, q1],
            user_answers=["B", "B"],
            status="completed",
        )
        with patch.object(memory, "_now_iso", return_value="2026-06-01T09:00:00"):
            await session_service.write_objective_profile(session, session.session_id)

        due_d1 = await srs.get_due_review_items(uid, doc, today=date(2026, 6, 2))
        self.assertEqual(len(due_d1), 2)
        self.assertEqual(
            {row["source_error_id"] for row in due_d1},
            {"obj-prefix-s1:0", "obj-prefix-s1:1"},
        )

        # Repractice ONLY Q0 correctly -> advances ONLY obj-prefix-s1:0; obj-prefix-s1:1 stays untouched!
        prov_q0 = QuestionProvenanceSidecar.build(
            subject=uid,
            document_id=doc,
            origin="wrong_question",
            entries=[
                QuestionProvenanceEntry(
                    question_index=0,
                    kind="wrong_question",
                    source_error_id="obj-prefix-s1:0",
                )
            ],
        )
        with patch.object(memory, "_now_iso", return_value="2026-06-02T09:00:00"):
            await memory.commit_learning_memory(
                uid,
                _report(
                    "repractice-q0-only",
                    [
                        QuestionGrade(
                            index=0,
                            question=q0.question,
                            user_answer="A",
                            correct_answer="A",
                            is_correct=True,
                        )
                    ],
                ),
                doc,
                questions=[q0.model_copy(update={"source": "wrong-question:obj-prefix-s1:0"})],
                session_origin="wrong_question",
                question_provenance=prov_q0,
            )

        due_after = await srs.get_due_review_items(uid, doc, today=date(2026, 6, 2))
        self.assertEqual(len(due_after), 1)
        self.assertEqual(due_after[0]["source_error_id"], "obj-prefix-s1:1")
        due_d2 = await srs.get_due_review_items(uid, doc, today=date(2026, 6, 3))
        by_eid = {row["source_error_id"]: row for row in due_d2}
        self.assertEqual(by_eid["obj-prefix-s1:0"]["streak"], 1)
        self.assertEqual(by_eid["obj-prefix-s1:1"]["streak"], 0)

    async def test_collision_free_tuple_keys_and_cross_document_isolation(self):
        # Delimiter collisions that old f"{doc}::{point}" suffered must never collide
        k1 = srs.encode_schedule_key("a", "b::c")
        k2 = srs.encode_schedule_key("a::b", "c")
        k3 = srs.encode_schedule_key(None, "p")
        k4 = srs.encode_schedule_key("_", "p")
        self.assertNotEqual(k1, k2)
        self.assertNotEqual(k3, k4)

        uid = "srs-cross-doc-u"
        with patch.object(memory, "_now_iso", return_value="2026-06-01T09:00:00"):
            await memory.commit_learning_memory(
                uid,
                _report(
                    "math-s1",
                    [
                        QuestionGrade(
                            index=0,
                            question="Q",
                            user_answer="B",
                            correct_answer="A",
                            is_correct=False,
                            knowledge_gap="向量",
                        )
                    ],
                ),
                "math.md",
                questions=[_q("Q")],
            )
            await memory.commit_learning_memory(
                uid,
                _report(
                    "phys-s1",
                    [
                        QuestionGrade(
                            index=0,
                            question="Q",
                            user_answer="B",
                            correct_answer="A",
                            is_correct=False,
                            knowledge_gap="向量",
                        )
                    ],
                ),
                "physics.md",
                questions=[_q("Q")],
            )

        # Advancing "向量" in math.md leaves physics.md's "向量" untouched
        prov_math = QuestionProvenanceSidecar.build(
            subject=uid,
            document_id="math.md",
            origin="standard",
            entries=[QuestionProvenanceEntry(question_index=0, kind="concept_target", target_point="向量")],
        )
        with patch.object(memory, "_now_iso", return_value="2026-06-02T09:00:00"):
            await memory.commit_learning_memory(
                uid,
                _report(
                    "math-s2",
                    [QuestionGrade(index=0, question="Q", user_answer="A", correct_answer="A", is_correct=True)],
                ),
                "math.md",
                questions=[_q("Q")],
                question_provenance=prov_math,
            )
        self.assertEqual(await srs.get_due_reviews(uid, "math.md", today=date(2026, 6, 2)), [])
        self.assertEqual(await srs.get_due_reviews(uid, "physics.md", today=date(2026, 6, 2)), ["向量"])

    async def test_duplicate_replay_and_cross_day_out_of_order_replay_with_legacy_baseline(self):
        uid = "srs-ooo-u"
        doc = "graph.md"

        # Seed a pre-Stage-C legacy schedule item ("graph.md::拓扑排序") with n=1, interval=1
        await memory.write_bank_state(
            uid,
            "review_schedule",
            {
                "items": {
                    f"{doc}::拓扑排序": {
                        "n": 1,
                        "ef": 2.5,
                        "interval": 1,
                        "point": "拓扑排序",
                        "document_id": doc,
                        "due": "2026-06-02",
                        "last": "2026-06-01",
                    },
                    f"{doc}::无关旧点": {
                        "n": 2,
                        "ef": 2.5,
                        "interval": 6,
                        "point": "无关旧点",
                        "document_id": doc,
                        "due": "2026-06-01",
                        "last": "2026-05-26",
                    },
                },
                "_applied_sessions": ["legacy-seed"],
                "last_updated": "2026-06-01",
            },
        )

        # Out-of-order: Day D+2 (2026-06-03) correct arrives FIRST (from baseline n=1 -> n=2, interval=6)
        prov = QuestionProvenanceSidecar.build(
            subject=uid,
            document_id=doc,
            origin="standard",
            entries=[QuestionProvenanceEntry(question_index=0, kind="concept_target", target_point="拓扑排序")],
        )
        r_later = _report(
            "sess-later",
            [QuestionGrade(index=0, question="Q", user_answer="A", correct_answer="A", is_correct=True)],
        )
        with patch.object(memory, "_now_iso", return_value="2026-06-03T10:00:00"):
            await memory.commit_learning_memory(
                uid, r_later, doc, questions=[_q("Q")], question_provenance=prov
            )
            # Duplicate replay must be a pure no-op
            await memory.commit_learning_memory(
                uid, r_later, doc, questions=[_q("Q")], question_provenance=prov
            )

        # Legacy key must be retired (no duplicate entries in get_due_review_items)
        all_due = await srs.get_due_review_items(uid, doc, today=date(2026, 6, 30))
        topo_rows = [row for row in all_due if row["point"] == "拓扑排序"]
        self.assertEqual(len(topo_rows), 1)
        self.assertEqual(topo_rows[0]["streak"], 2)
        self.assertEqual(topo_rows[0]["interval"], 6)

        # Late Day D+1 (2026-06-02) WRONG arrives AFTER Day D+2!
        # Chronological replay from baseline (n=1):
        #   2026-06-02 wrong -> n=0, interval=1
        #   2026-06-03 correct -> n=1, interval=1, due=2026-06-04!
        r_earlier = _report(
            "sess-earlier",
            [
                QuestionGrade(
                    index=0,
                    question="Q",
                    user_answer="B",
                    correct_answer="A",
                    is_correct=False,
                    knowledge_gap="拓扑排序",
                )
            ],
        )
        with patch.object(memory, "_now_iso", return_value="2026-06-02T10:00:00"):
            await memory.commit_learning_memory(uid, r_earlier, doc, questions=[_q("Q")])

        all_due_after = await srs.get_due_review_items(uid, doc, today=date(2026, 6, 30))
        by_point = {row["point"]: row for row in all_due_after}
        self.assertEqual(by_point["拓扑排序"]["streak"], 1)
        self.assertEqual(by_point["拓扑排序"]["interval"], 1)
        self.assertEqual(by_point["拓扑排序"]["due"], "2026-06-04")
        # Unrelated legacy point was NOT disturbed
        self.assertEqual(by_point["无关旧点"]["streak"], 2)
        self.assertEqual(by_point["无关旧点"]["due"], "2026-06-01")

    async def test_legacy_pre_stage_c_session_replay_does_not_backfill_today_srs(self):
        uid = "srs-legacy-replay-u"
        doc = "legacy.md"
        q = _q("旧题")
        r = _report(
            "pre-c-session",
            [
                QuestionGrade(
                    index=0,
                    question=q.question,
                    user_answer="B",
                    correct_answer="A",
                    is_correct=False,
                    knowledge_gap="旧历史知识点",
                )
            ],
        )
        # Seed a pre-Stage-C session_sources record WITHOUT review_observations_version
        memory.store.put(
            ("users", uid, "session_sources"),
            "pre-c-session",
            {
                "session_id": "pre-c-session",
                "document_id": doc,
                "date": "2025-01-01",
                "timestamp": "2025-01-01T09:00:00",
                "correct_rate": 0.0,
                "total_questions": 1,
                "knowledge_gaps": ["旧历史知识点"],
                "report_sha256": memory._report_sha256(r),
                "questions_sha256": memory._questions_sha256([q]),
                "source_error_ids": {},
            },
        )
        with patch.object(memory, "_now_iso", return_value="2026-06-15T12:00:00"):
            await memory.commit_learning_memory(uid, r, doc, questions=[q])

        # Mastery & weak_points repaired, but NO new today-dated SRS item created!
        self.assertEqual(await memory.get_mastery(uid, doc), 0.0)
        self.assertIsNone(await memory.read_bank_state(uid, "review_schedule"))

    async def test_partial_srs_failure_blocks_completion_and_retries_cleanly_in_quiz_and_adaptive(self):
        # 1. Web Quiz + Learning Path: SRS failure prevents profile_written and stage completion;
        #    retry completes from retained session_sources without re-grading!
        quiz_db = str(Path(self.temp_dir.name) / "quiz.sqlite3")
        lp_db = str(Path(self.temp_dir.name) / "lp.sqlite3")
        quiz_store = QuizSessionStore(sqlite_path=quiz_db)
        lp_store = LearningPathStore(sqlite_path=lp_db)

        path_model = LearningPath.model_validate({
            "document_id": "notes.md",
            "title": "Test Path",
            "total_stages": 1,
            "stages": [
                {
                    "stage": 1,
                    "title": "Stage 1",
                    "topics": ["Bayes"],
                    "description": "Learn Bayes",
                    "estimated_minutes": 15,
                }
            ],
        })
        lp_rec = await lp_store.create(
            DEFAULT_DOCUMENT_OWNER,
            "notes.md",
            path_model,
            idempotency_key="lp-c-test-key",
            request_fingerprint="a" * 64,
        )
        quiz_sess = QuizSession(
            session_id="quiz-partial-srs",
            document_id="notes.md",
            user_id=DEFAULT_DOCUMENT_OWNER,
            questions=[_q("贝叶斯公式？", answer="A", qtype="short_answer")],
            user_answers=["错误回答"],
            status="completed",
        )
        await quiz_store.create(
            QuizSessionAggregate(
                session=quiz_sess,
                last_answer_index=0,
                last_answer_result={
                    "evaluation_status": "pending_ai",
                    "correct": None,
                    "correct_answer": None,
                    "explanation": None,
                    "is_last": True,
                    "next_index": None,
                },
                learning_path_source=LearningPathQuizSource(
                    learning_path_id=lp_rec.path_id,
                    stage_id=1,
                ),
            )
        )

        grade_calls = []

        async def fake_grade(session, *, checkpoint=None):
            if session.grading_report is not None:
                return session.grading_report
            grade_calls.append(1)
            g = QuestionGrade(
                index=0,
                question=session.questions[0].question,
                user_answer="错误回答",
                correct_answer="A",
                is_correct=False,
                knowledge_gap="贝叶斯定理",
            )
            session.question_grades[0] = g
            session.grading_report = _report(session.session_id, [g])
            if checkpoint is not None:
                await checkpoint()
            return session.grading_report

        real_apply = srs.apply_session_review_observations
        fail_once = {"failed": False}

        async def flaky_apply(*args, **kwargs):
            if not fail_once["failed"]:
                fail_once["failed"] = True
                raise RuntimeError("srs transient failure")
            return await real_apply(*args, **kwargs)

        with patch.object(session_router, "quiz_sessions", quiz_store), patch.object(
            session_router, "learning_path_store", lp_store
        ), patch.object(
            session_router, "grade_quiz_session", side_effect=fake_grade
        ), patch.object(
            srs, "apply_session_review_observations", side_effect=flaky_apply
        ), patch.object(memory, "_now_iso", return_value="2026-06-01T09:00:00"):
            with self.assertRaisesRegex(RuntimeError, "srs transient failure"):
                await session_router.grade("quiz-partial-srs")

            mid = await quiz_store.inspect("quiz-partial-srs")
            self.assertIsNotNone(mid.aggregate.session.grading_report)
            self.assertFalse(mid.aggregate.session.profile_written)
            self.assertFalse(mid.aggregate.session.review_schedule_written)
            self.assertIsNone(mid.aggregate.learning_path_completion)
            lp_mid = await lp_store.get(lp_rec.path_id)
            self.assertEqual(lp_mid.completed_through, 0)

            # Retry on a LATER day: must NOT re-grade AND must preserve original business date 2026-06-01!
            with patch.object(memory, "_now_iso", return_value="2026-06-05T15:00:00"):
                resp = await session_router.grade("quiz-partial-srs")

        self.assertEqual(len(grade_calls), 1)
        self.assertIsNotNone(resp.learning_path_completion)
        done_rec = await quiz_store.inspect("quiz-partial-srs")
        self.assertTrue(done_rec.aggregate.session.profile_written)
        self.assertTrue(done_rec.aggregate.session.review_schedule_written)
        # Due date came from original retained source date (2026-06-01 + 1 = 2026-06-02), NOT retry date 2026-06-05!
        due = await srs.get_due_review_items(DEFAULT_DOCUMENT_OWNER, "notes.md", today=date(2026, 6, 2))
        self.assertEqual(len(due), 1)
        self.assertEqual(due[0]["point"], "贝叶斯定理")
        self.assertEqual(due[0]["due"], "2026-06-02")

        # 2. Adaptive durable submit: SRS failure preserves graded checkpoint; retry succeeds without re-grading!
        adapt_db = str(Path(self.temp_dir.name) / "adaptive.sqlite3")
        adapt_store = AdaptiveSessionStore(sqlite_path=adapt_db)
        decision = NextStepDecision(action="continue", topic="bayes", count=1, reason="test")
        quiz_resp = QuizResponse(questions=[_q("Adaptive题")])
        adapt_grade_calls = []

        async def fake_adapt_grade(quiz, *, checkpoint=None):
            if quiz.grading_report is not None:
                return quiz.grading_report
            adapt_grade_calls.append(1)
            g = QuestionGrade(
                index=0,
                question=quiz.questions[0].question,
                user_answer="B",
                correct_answer="A",
                is_correct=False,
                knowledge_gap="后验分布",
            )
            quiz.question_grades[0] = g
            quiz.grading_report = _report(quiz.session_id, [g])
            if checkpoint is not None:
                await checkpoint()
            return quiz.grading_report

        adapt_fail_once = {"failed": False}

        async def flaky_adapt_apply(*args, **kwargs):
            if not adapt_fail_once["failed"]:
                adapt_fail_once["failed"] = True
                raise RuntimeError("adaptive srs boom")
            return await real_apply(*args, **kwargs)

        with patch.object(adaptive_router, "adaptive_sessions", adapt_store), patch.object(
            adaptive_router, "ensure_document_available", AsyncMock()
        ), patch.object(
            adaptive_router, "check_injection", AsyncMock(return_value=(False, ""))
        ), patch.object(
            adaptive_router, "generate_question", AsyncMock(return_value=quiz_resp)
        ), patch.object(
            adaptive_router, "decide_next_step", AsyncMock(return_value=decision)
        ), patch.object(
            adaptive_router, "grade_quiz_session", side_effect=fake_adapt_grade
        ), patch.object(
            srs, "apply_session_review_observations", side_effect=flaky_adapt_apply
        ), patch.object(memory, "_now_iso", return_value="2026-06-01T10:00:00"):
            started = await adaptive_router.adaptive_start(
                adaptive_router.AdaptiveStartRequest(document_id="notes.md", goal="学贝叶斯"),
                idempotency_key="adapt-start-c1",
                subject=DEFAULT_DOCUMENT_OWNER,
            )
            submit_req = adaptive_router.AdaptiveSubmitRequest(
                adaptive_session_id=started.adaptive_session_id,
                turn=started.turn,
                revision=started.revision,
                answers=["B"],
            )
            with self.assertRaisesRegex(RuntimeError, "adaptive srs boom"):
                await adaptive_router.adaptive_submit(submit_req, idempotency_key="adapt-sub-c1")

            mid_adapt = await adapt_store.inspect(started.adaptive_session_id)
            self.assertFalse(mid_adapt.aggregate.current_quiz.profile_written)
            self.assertFalse(mid_adapt.aggregate.current_quiz.review_schedule_written)

            # Retry with exact same request & idempotency key succeeds without re-grading!
            settled = await adaptive_router.adaptive_submit(submit_req, idempotency_key="adapt-sub-c1")
            self.assertEqual(settled.turn, 2)
        self.assertEqual(len(adapt_grade_calls), 1)
        self.assertIn(
            "后验分布",
            await srs.get_due_reviews(DEFAULT_DOCUMENT_OWNER, "notes.md", today=date(2026, 6, 2)),
        )

    async def test_tutor_grader_worker_unified_srs_and_pending_retry_without_hint_leak(self):
        import agents.grader_worker as gw
        from services.session import sessions

        uid = "tutor-c-u1"
        doc = "algo.md"
        with patch.object(memory, "_now_iso", return_value="2026-06-01T09:00:00"):
            await memory.commit_learning_memory(
                uid,
                _report(
                    "seed-dp",
                    [
                        QuestionGrade(
                            index=0,
                            question="状态转移方程？",
                            user_answer="错",
                            correct_answer="对",
                            is_correct=False,
                            knowledge_gap="动态规划",
                        )
                    ],
                ),
                doc,
                questions=[_q("状态转移方程？")],
            )

        q_other = _q("图论 BFS 时间复杂度？")
        sessions["tutor-s1"] = QuizSession(
            session_id="tutor-s1",
            document_id=doc,
            user_id=uid,
            questions=[q_other],
            user_answers=["A"],
            status="completed",
        )
        self.addCleanup(sessions.pop, "tutor-s1", None)
        tutor_report = _report(
            "tutor-s1",
            [
                QuestionGrade(
                    index=0,
                    question=q_other.question,
                    user_answer="A",
                    correct_answer="A",
                    is_correct=True,
                )
            ],
        )
        with patch.object(
            gw.grader_agent,
            "ainvoke",
            AsyncMock(return_value={"grading_report": tutor_report.model_dump()}),
        ), patch.object(memory, "_now_iso", return_value="2026-06-02T10:00:00"):
            await gw.grader_worker({
                "user_id": uid,
                "document_id": doc,
                "session_id": "tutor-s1",
                "weak_points": ["动态规划"],
                "history": [],
            })

        due = await srs.get_due_review_items(uid, doc, today=date(2026, 6, 2))
        dp_row = next(row for row in due if row["point"] == "动态规划")
        self.assertEqual(dp_row["streak"], 0)
        self.assertEqual(dp_row["due"], "2026-06-02")
        self.assertTrue(sessions["tutor-s1"].profile_written)
        self.assertTrue(sessions["tutor-s1"].review_schedule_written)

    async def test_reviews_due_endpoint_quiz_priority_dashboard_and_fragment_practice_isolation(self):
        uid = DEFAULT_DOCUMENT_OWNER
        doc = "unified.md"

        # Seed fragment practice card + state directly to verify zero cross-talk
        card_payload = {
            "card_id": "card_frag_1",
            "document_id": doc,
            "question": "片段题",
            "answer": "A",
            "options": ["A", "B"],
            "explanation": "e",
            "type": "choice",
        }
        practice_state_before = {
            "cards": {
                "card_frag_1": {
                    "n": 1,
                    "ef": 2.5,
                    "interval": 1,
                    "due": "2026-06-05",
                    "last": "2026-06-04",
                }
            }
        }
        memory.store.put(("users", uid, practice_service.CARD_BANK), "card_frag_1", card_payload)
        await memory.write_bank_state(uid, practice_service.STATE_BANK, copy.deepcopy(practice_state_before))

        # Formal quiz wrong answer on "特征值分解" (2 days ago -> already due today!)
        past_day = date.today() - timedelta(days=2)
        with patch.object(memory, "_now_iso", return_value=f"{past_day.isoformat()}T09:00:00"):
            await memory.commit_learning_memory(
                uid,
                _report(
                    "quiz-unified-1",
                    [
                        QuestionGrade(
                            index=0,
                            question="特征值分解条件？",
                            user_answer="B",
                            correct_answer="A",
                            is_correct=False,
                            knowledge_gap="特征值分解",
                        )
                    ],
                ),
                doc,
                questions=[_q("特征值分解条件？")],
            )

        # 1. /user/{user_id}/reviews/due endpoint matches
        due_endpoint = await user_router.due_reviews(uid, document_id=doc, limit=20, subject=uid)
        self.assertEqual([item["point"] for item in due_endpoint["items"]], ["特征值分解"])

        # 2. Standard quiz adaptive_generation_params prioritizes due point first
        _, target_points = await session_service.adaptive_generation_params(uid, doc, "medium")
        self.assertEqual(target_points[0], "特征值分解")

        # 3. Dashboard / returning context agrees
        ctx = await memory_context.build_returning_context(uid, doc)
        self.assertEqual(ctx["due_reviews"], ["特征值分解"])

        # 4. Fragment practice cards & schedule state are 100% untouched
        self.assertEqual(
            memory.store.get(("users", uid, practice_service.CARD_BANK), "card_frag_1").value,
            card_payload,
        )
        self.assertEqual(
            await memory.read_bank_state(uid, practice_service.STATE_BANK),
            practice_state_before,
        )

    async def test_wrong_question_http_repractice_attaches_signed_provenance_and_advances_srs(self):
        uid = DEFAULT_DOCUMENT_OWNER
        doc = "http_wq.md"
        quiz_store = QuizSessionStore(sqlite_path=str(Path(self.temp_dir.name) / "http_quiz.sqlite3"))

        q_orig = _q("什么是梯度裁剪？")
        with patch.object(memory, "_now_iso", return_value="2026-06-01T09:00:00"):
            await memory.commit_learning_memory(
                uid,
                _report(
                    "http-orig-1",
                    [
                        QuestionGrade(
                            index=0,
                            question=q_orig.question,
                            user_answer="B",
                            correct_answer="A",
                            is_correct=False,
                            knowledge_gap="梯度裁剪",
                        )
                    ],
                ),
                doc,
                questions=[q_orig],
            )

        with patch.object(wrong_questions_router, "quiz_sessions", quiz_store), patch.object(
            session_router, "quiz_sessions", quiz_store
        ), patch.object(main, "_load_memory_snapshot", AsyncMock()), patch.object(
            main, "_save_memory_snapshot", AsyncMock()
        ), patch.object(main, "_connect_mcp_live_servers", AsyncMock()), patch.object(
            main, "_cleanup_mcp_live_servers", AsyncMock()
        ), patch.object(memory, "_now_iso", return_value="2026-06-02T09:00:00"):
            with TestClient(main.app) as client:
                started = client.post(f"/wrong-questions/{doc}/practice")
                self.assertEqual(started.status_code, 200, started.text)
                sid = started.json()["session_id"]

                stored = await quiz_store.inspect(sid)
                self.assertEqual(stored.aggregate.origin, "wrong_question")
                self.assertIsNotNone(stored.aggregate.question_provenance)
                self.assertEqual(
                    stored.aggregate.question_provenance.entries[0].source_error_id,
                    "http-orig-1:0",
                )

                ans = client.post(
                    f"/session/{sid}/answer",
                    json={"answer": "A", "question_index": 0},
                )
                self.assertEqual(ans.status_code, 200, ans.text)

        # Error resolved AND SRS advanced to streak=1, due=2026-06-03!
        self.assertEqual(await memory.get_weak_points(uid, doc), [])
        due_d2 = await srs.get_due_review_items(uid, doc, today=date(2026, 6, 3))
        self.assertEqual(len(due_d2), 1)
        self.assertEqual(due_d2[0]["point"], "梯度裁剪")
        self.assertEqual(due_d2[0]["streak"], 1)
        self.assertEqual(due_d2[0]["due"], "2026-06-03")

    def test_questions_sha256_unchanged_and_aggregate_sidecar_validation(self):
        # Question has no new default fields altering legacy questions_sha256
        q = _q("题干")
        self.assertEqual(
            set(q.model_dump(mode="json").keys()),
            {"question", "options", "answer", "explanation", "source", "type"},
        )
        # Legacy QuizSessionAggregate JSON without question_provenance deserializes cleanly
        sess = QuizSession(
            session_id="agg-legacy",
            document_id="d.md",
            user_id="u1",
            questions=[q],
            user_answers=[],
            status="active",
        )
        agg_plain = QuizSessionAggregate(session=sess)
        dumped = agg_plain.model_dump(mode="json")
        self.assertNotIn("question_provenance", dumped)
        restored = QuizSessionAggregate.model_validate(dumped)
        self.assertIsNone(restored.question_provenance)

        # Tampered provenance_sha256 must be rejected
        prov = QuestionProvenanceSidecar.build(
            subject="u1",
            document_id="d.md",
            origin="wrong_question",
            entries=[
                QuestionProvenanceEntry(
                    question_index=0, kind="wrong_question", source_error_id="s:0"
                )
            ],
        )
        bad_prov = prov.model_dump(mode="json")
        bad_prov["provenance_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            QuestionProvenanceSidecar.model_validate(bad_prov)


if __name__ == "__main__":
    unittest.main()
