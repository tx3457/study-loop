"""R6 (Problem 9 / Stage G) regressions: concept normalization across recall, controls, SRS, and API."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langgraph.store.memory import InMemoryStore

import routers.user as user_router
import services.concept_identity as ci
import services.learner_preferences as lp
import services.learning_strategy as strategy
import services.memory as memory
import services.memory_persist as memory_persist
import services.session as session_svc
import services.srs as srs
import services.tools as tools
from models.grader import GradingReport, QuestionGrade
from models.quiz import Question
from models.session import (
    QuestionProvenanceEntry,
    QuestionProvenanceSidecar,
    SessionStartRequest,
)
from services.auth import require_user_id
from services.vectorstore import NotFoundError


def _report(session_id: str, *, wrong: bool = False, point: str = "DP") -> GradingReport:
    return GradingReport(
        session_id=session_id,
        total=1,
        correct=0 if wrong else 1,
        score=0.0 if wrong else 1.0,
        grades=[
            QuestionGrade(
                index=0,
                question=f"q-{session_id}",
                user_answer="0" if wrong else "1",
                correct_answer="1",
                is_correct=not wrong,
                knowledge_gap=point if wrong else None,
            )
        ],
    )


def _question(source: str = "chunk-1", text: str = "q") -> Question:
    return Question(
        question=text,
        answer="1",
        explanation="exp",
        options=["0", "1"],
        source=source,
        type="choice",
    )


class TestRemediationR6Concepts(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.snap_path = str(Path(self.temp_dir.name) / "memory_snapshot.json")
        self.orig_store = memory.store
        memory.store = InMemoryStore()
        self.addCleanup(setattr, memory, "store", self.orig_store)
        self.snap_patch = patch.object(memory_persist, "snapshot_path", return_value=self.snap_path)
        self.snap_patch.start()
        self.addCleanup(self.snap_patch.stop)

    async def test_confirmed_alias_unifies_weak_points_quiz_profile_and_due_while_preserving_raw(self):
        u, d = "r6-u1", "algo.pdf"
        await ci.register_confirmed_alias(u, document_id=d, canonical_name="动态规划", alias_text="DP")

        with patch.object(memory, "_now_iso", return_value="2026-12-01T09:00:00"):
            await memory.commit_learning_memory(u, _report("s1", wrong=True, point="DP"), d, questions=[_question(text="q-s1")])
        with patch.object(memory, "_now_iso", return_value="2026-12-01T10:00:00"):
            await memory.commit_learning_memory(u, _report("s2", wrong=True, point="动态规划"), d, questions=[_question(text="q-s2")])

        # Weak point recall deduplicates to canonical name
        self.assertEqual(await memory.get_weak_points(u, d), ["动态规划"])
        self.assertEqual(await memory.get_prioritized_weak_points(u, d), ["动态规划"])
        scoped = await memory.get_scoped_weak_point_entries(u, d)
        self.assertEqual([e["point"] for e in (scoped or [])], ["动态规划"])

        # Profile tool recall shows canonical once
        prof = json.loads(await tools._get_user_profile(u, d))
        self.assertEqual(prof["weak_points"], ["动态规划"])

        # Normal quiz generation receives canonical weak point once
        gen = AsyncMock(side_effect=RuntimeError("capture"))
        with patch.object(session_svc, "_ensure_document_available", AsyncMock()), patch.object(
            session_svc, "generate_question", gen
        ):
            with self.assertRaises(RuntimeError):
                await session_svc.prepare_session(
                    SessionStartRequest(user_id=u, document_id=d, description="review")
                )
        self.assertEqual(gen.await_args.kwargs["weak_points"], ["动态规划"])

        # Due reviews & due review items show canonical once and target_id resolves
        due_day = date(2026, 12, 3)
        self.assertEqual(await srs.get_due_reviews(u, d, today=due_day), ["动态规划"])
        due_items = await srs.get_due_review_items(u, d, today=due_day)
        self.assertEqual(len(due_items), 1)
        self.assertEqual(due_items[0]["point"], "动态规划")
        resolved = await srs.resolve_due_review_target(u, d, due_items[0]["target_id"], today=due_day)
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved["point"], "动态规划")

        # Raw events are preserved intact
        raw_errors = await memory.list_errors(u, d)
        self.assertEqual({e["knowledge_gap"] for e in raw_errors}, {"DP", "动态规划"})
        raw_wp = await memory.read_bank_state(u, "weak_points")
        self.assertEqual({e["point"] for e in raw_wp["points"]}, {"DP", "动态规划"})

    async def test_ignore_either_alias_and_cross_document_isolation(self):
        u, doc_a, doc_b = "r6-u2", "algo.pdf", "other.pdf"
        await ci.register_confirmed_alias(u, document_id=doc_a, canonical_name="动态规划", alias_text="DP")

        with patch.object(memory, "_now_iso", return_value="2026-12-01T09:00:00"):
            await memory.commit_learning_memory(u, _report("a1", wrong=True, point="DP"), doc_a, questions=[_question()])
            await memory.commit_learning_memory(u, _report("a2", wrong=True, point="动态规划"), doc_a, questions=[_question()])
            await memory.commit_learning_memory(u, _report("b1", wrong=True, point="DP"), doc_b, questions=[_question()])

        due_day = date(2026, 12, 3)
        # Cross-document: B.pdf stays "DP" and global view keeps both documents separate
        self.assertEqual(await memory.get_weak_points(u, doc_b), ["DP"])
        self.assertEqual(set(await memory.get_weak_points(u, None)), {"动态规划", "DP"})
        self.assertEqual(await srs.get_due_reviews(u, doc_b, today=due_day), ["DP"])

        # Ignoring alias "DP" in doc_a suppresses canonical "动态规划" everywhere in doc_a, not doc_b
        r1 = await lp.update_memory_controls(
            u, expected_revision=0, ignore_weak_points=[{"document_id": doc_a, "point": "DP"}]
        )
        _, quiz_wps = await session_svc.adaptive_generation_params(u, doc_a, "medium")
        self.assertEqual(quiz_wps, [])
        self.assertEqual(await srs.get_due_reviews(u, doc_a, today=due_day), [])
        self.assertEqual(await srs.get_due_review_items(u, doc_a, today=due_day), [])
        self.assertEqual(json.loads(await tools._get_user_profile(u, doc_a))["weak_points"], [])
        self.assertEqual(await srs.get_due_reviews(u, doc_b, today=due_day), ["DP"])

        # Restore "DP" and ignore canonical "动态规划" -> also suppresses doc_a
        await lp.update_memory_controls(
            u,
            expected_revision=r1["revision"],
            restore_weak_points=[{"document_id": doc_a, "point": "DP"}],
            ignore_weak_points=[{"document_id": doc_a, "point": "动态规划"}],
        )
        _, quiz_wps2 = await session_svc.adaptive_generation_params(u, doc_a, "medium")
        self.assertEqual(quiz_wps2, [])
        self.assertEqual(await srs.get_due_reviews(u, doc_a, today=due_day), [])
        self.assertEqual(await srs.get_due_reviews(u, doc_b, today=due_day), ["DP"])

    async def test_plan_and_replay_use_confirmed_concepts_and_respect_suppression(self):
        u, d = "alias-plan", "algorithm.pdf"
        await ci.register_confirmed_alias(u, document_id=d, canonical_name="动态规划", alias_text="DP")
        await memory.append_decision(u, {
            "agent": "adapt_reader", "document_id": d, "decision_id": "d1",
            "concept": "动态规划", "timestamp": "2026-01-01T01:00:00",
        })
        with patch.object(memory, "_now_iso", return_value="2026-01-02T00:00:00"):
            await memory.commit_learning_memory(
                u, _report("err", wrong=True, point="DP"), d, questions=[_question()]
            )
        replay = await strategy.replay_user_learning_strategy(u, document_id=d)
        self.assertEqual(replay["items"][0]["outcome_status"], "failed")
        plan = await strategy.build_next_step_plan(u, document_id=d)
        self.assertEqual([item["target"] for item in plan["items"]], ["动态规划"])
        await lp.update_memory_controls(
            u, expected_revision=0, ignore_weak_points=[{"document_id": d, "point": "DP"}]
        )
        with patch.object(ci, "get_concept_identity_state", side_effect=RuntimeError("down")):
            self.assertEqual((await strategy.build_next_step_plan(u, document_id=d))["items"], [])
            self.assertTrue((await lp.get_memory_controls_fail_closed(u))[1])
        await lp.update_memory_controls(
            u, expected_revision=1, restore_weak_points=[{"document_id": d, "point": "动态规划"}]
        )
        self.assertEqual((await memory.get_weak_points(u, d)), ["动态规划"])
        self.assertEqual((await session_svc.adaptive_generation_params(u, d, "medium"))[1], ["动态规划"])

    async def test_true_sm2_interval_aggregation_and_reversible_split(self):
        u, d = "r6-u3", "algo.pdf"
        await ci.register_confirmed_alias(u, document_id=d, canonical_name="动态规划", alias_text="DP")

        # Day 1: wrong on "DP" -> n=0, interval=1, due=2026-12-02
        with patch.object(memory, "_now_iso", return_value="2026-12-01T09:00:00"):
            await memory.commit_learning_memory(u, _report("s1", wrong=True, point="DP"), d, questions=[_question(text="q-s1")])

        # Day 2: wrong-question repractice of "DP" passes -> n=1, interval=1, due=2026-12-03
        wq_prov = QuestionProvenanceSidecar.build(
            subject=u,
            document_id=d,
            origin="wrong_question",
            entries=[QuestionProvenanceEntry(question_index=0, kind="wrong_question", source_error_id="s1:0")],
        )
        with patch.object(memory, "_now_iso", return_value="2026-12-02T09:00:00"):
            await memory.commit_learning_memory(
                u, _report("s2", wrong=False), d,
                questions=[_question(source="wrong-question:s1:0", text="q-s1")],
                session_origin="wrong_question", question_provenance=wq_prov,
            )

        # Day 3: verified concept_target "动态规划" passes -> true SM-2 replay [wrong, pass, pass] => n=2, interval=6, due=2026-12-09
        ct_prov = QuestionProvenanceSidecar.build(
            subject=u,
            document_id=d,
            origin="standard",
            entries=[QuestionProvenanceEntry(question_index=0, kind="concept_target", target_point="动态规划")],
        )
        with patch.object(memory, "_now_iso", return_value="2026-12-03T09:00:00"):
            await memory.commit_learning_memory(
                u, _report("s3", wrong=False), d,
                questions=[_question(text="q-s3")],
                session_origin="standard", question_provenance=ct_prov,
            )

        # Not due on 2026-12-04 (proves real SM-2 interval=6, not display dedup of interval=1!)
        self.assertEqual(await srs.get_due_review_items(u, d, today=date(2026, 12, 4)), [])
        due_9 = await srs.get_due_review_items(u, d, today=date(2026, 12, 9))
        self.assertEqual(len(due_9), 1)
        self.assertEqual(due_9[0]["point"], "动态规划")
        self.assertEqual(due_9[0]["interval"], 6)
        self.assertEqual(due_9[0]["streak"], 2)
        self.assertEqual(due_9[0]["due"], "2026-12-09")

        # Reversible split: removing alias restores both independent schedules from raw observations
        await ci.remove_confirmed_alias(u, document_id=d, alias_text="DP")
        split_due = await srs.get_due_review_items(u, d, today=date(2026, 12, 9))
        by_point = {item["point"]: item for item in split_due}
        self.assertEqual(set(by_point.keys()), {"DP", "动态规划"})
        self.assertEqual((by_point["DP"]["streak"], by_point["DP"]["interval"], by_point["DP"]["due"]), (1, 1, "2026-12-03"))
        self.assertEqual((by_point["动态规划"]["streak"], by_point["动态规划"]["interval"], by_point["动态规划"]["due"]), (1, 1, "2026-12-04"))

    def test_confirmed_alias_api_ownership_and_validation(self):
        app = FastAPI()
        app.include_router(user_router.router)
        current_subject = ["u1"]
        app.dependency_overrides[require_user_id] = lambda: current_subject[0]

        async def _fake_ensure_doc(doc_id: str, owner_id: str | None = None):
            if doc_id == "owned.pdf" and owner_id == "u1":
                return None
            if doc_id == "forbidden.pdf":
                raise PermissionError("forbidden")
            raise NotFoundError("not found")

        client = TestClient(app)
        with patch.object(user_router, "ensure_document_available", side_effect=_fake_ensure_doc):
            # Cross-user requests hide account existence (404)
            current_subject[0] = "u2"
            resp = client.post(
                "/user/u1/memory/concepts/aliases",
                json={"document_id": "owned.pdf", "canonical_name": "动态规划", "alias_text": "DP"},
            )
            self.assertEqual(resp.status_code, 404)

            # Unowned / forbidden document rejected (404 / 403)
            current_subject[0] = "u1"
            self.assertEqual(
                client.post(
                    "/user/u1/memory/concepts/aliases",
                    json={"document_id": "missing.pdf", "canonical_name": "动态规划", "alias_text": "DP"},
                ).status_code,
                404,
            )
            self.assertEqual(
                client.post(
                    "/user/u1/memory/concepts/aliases",
                    json={"document_id": "forbidden.pdf", "canonical_name": "动态规划", "alias_text": "DP"},
                ).status_code,
                403,
            )

            # Validation: blank, control chars, unknown extra field rejected
            self.assertEqual(
                client.post(
                    "/user/u1/memory/concepts/aliases",
                    json={"document_id": "owned.pdf", "canonical_name": "动态规划", "alias_text": "   "},
                ).status_code,
                400,
            )
            self.assertEqual(
                client.post(
                    "/user/u1/memory/concepts/aliases",
                    json={"document_id": "owned.pdf", "canonical_name": "动态\x00规划", "alias_text": "DP"},
                ).status_code,
                400,
            )
            self.assertEqual(
                client.post(
                    "/user/u1/memory/concepts/aliases",
                    json={"document_id": "owned.pdf", "canonical_name": "动态规划", "alias_text": "DP", "extra": 1},
                ).status_code,
                422,
            )

            # Own user + own document: register -> list -> delete -> delete again (404)
            ok = client.post(
                "/user/u1/memory/concepts/aliases",
                json={"document_id": "owned.pdf", "canonical_name": "动态规划", "alias_text": "DP"},
            )
            self.assertEqual(ok.status_code, 200)
            self.assertEqual(ok.json()["canonical_name"], "动态规划")

            listed = client.get("/user/u1/memory/concepts/aliases", params={"document_id": "owned.pdf"})
            self.assertEqual(listed.status_code, 200)
            self.assertEqual(len(listed.json()["items"]), 1)

            deleted = client.delete(
                "/user/u1/memory/concepts/aliases",
                params={"document_id": "owned.pdf", "alias_text": "DP"},
            )
            self.assertEqual(deleted.status_code, 200)
            self.assertEqual(
                client.delete(
                    "/user/u1/memory/concepts/aliases",
                    params={"document_id": "owned.pdf", "alias_text": "DP"},
                ).status_code,
                404,
            )

    async def test_overview_merges_two_dp_errors_with_srs_date_parity_and_global_alias_restore(
        self,
    ) -> None:
        uid, doc_a, doc_b = "r6-r2-overview", "algo.pdf", "other.pdf"
        await ci.register_confirmed_alias(
            uid, document_id=doc_a, canonical_name="动态规划", alias_text="DP"
        )

        with patch.object(memory, "_now_iso", return_value="2026-12-01T09:00:00"):
            await memory.commit_learning_memory(
                uid, _report("dp1", wrong=True, point="DP"), doc_a, questions=[_question(text="q1")]
            )
            await memory.commit_learning_memory(
                uid, _report("b1", wrong=True, point="DP"), doc_b, questions=[_question(text="qb")]
            )
        with patch.object(memory, "_now_iso", return_value="2026-12-02T10:00:00"):
            await memory.commit_learning_memory(
                uid, _report("dp2", wrong=True, point="DP"), doc_a, questions=[_question(text="q2")]
            )

        scoped = await memory.get_scoped_weak_point_entries(uid, doc_a)
        self.assertEqual(len(scoped or []), 1)
        self.assertEqual(scoped[0]["document_id"], doc_a)
        self.assertEqual(scoped[0]["point"], "动态规划")
        self.assertEqual(scoped[0]["occurrences"], 2)
        self.assertEqual(scoped[0]["last_seen"], "2026-12-02T10:00:00")

        ov_a = await lp.build_memory_overview(uid, document_id=doc_a)
        due_a = await srs.get_due_review_items(uid, doc_a, today=date(2026, 12, 10))
        self.assertEqual(len(ov_a["weak_points"]), 1)
        row_a = ov_a["weak_points"][0]
        self.assertEqual(row_a["point"], "动态规划")
        self.assertEqual(row_a["error_count"], 2)
        self.assertEqual(row_a["next_due"], due_a[0]["due"])

        # Raw events remain untouched
        self.assertEqual([e["knowledge_gap"] for e in await memory.list_errors(uid, doc_a)], ["DP", "DP"])

        # Global ignore of "DP" suppresses aliased "动态规划" in doc_a; overview exposes global null action_ref
        c1 = await lp.update_memory_controls(
            uid,
            expected_revision=0,
            ignore_weak_points=[{"document_id": None, "point": "DP"}],
            idempotency_key="r6-global-dp",
        )
        ov_ig = await lp.build_memory_overview(uid, document_id=doc_a)
        self.assertEqual(len(ov_ig["weak_points"]), 1)
        ig_row = ov_ig["weak_points"][0]
        self.assertEqual(ig_row["point"], "动态规划")
        self.assertEqual(ig_row["status"], "ignored")
        self.assertEqual(ig_row["ignore_scope"], "global")
        self.assertIsNone(ig_row["action_ref"]["document_id"])
        self.assertEqual(ig_row["action_ref"]["point"], "DP")

        # Restoring via action_ref restores both doc_a and doc_b
        await lp.update_memory_controls(
            uid,
            expected_revision=c1["revision"],
            restore_weak_points=[ig_row["action_ref"]],
            idempotency_key="r6-global-dp-restore",
        )
        self.assertEqual(await srs.get_due_reviews(uid, doc_a, today=date(2026, 12, 10)), ["动态规划"])
        self.assertEqual(await srs.get_due_reviews(uid, doc_b, today=date(2026, 12, 10)), ["DP"])


if __name__ == "__main__":
    unittest.main()
