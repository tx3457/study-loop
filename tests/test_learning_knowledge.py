from __future__ import annotations

import tempfile
import unittest
import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

from langgraph.store.memory import InMemoryStore

import services.memory as memory
import services.memory_persist as memory_persist
from services.learning_knowledge import (
    KnowledgeConflictError,
    KnowledgeNotFoundError,
    KnowledgeValidationError,
    LearningKnowledgeService,
    compute_goal_progress,
)


def _goal_state(*, goal_id: str = "goal_7", document_id: str = "algo-v1") -> dict:
    return {
        "revision": 7,
        "scopes": {
            f'["document","{document_id}"]': {
                "learning_goal": {
                    "scope": "document",
                    "document_id": document_id,
                    "key": "learning_goal",
                    "value": "掌握动态规划",
                    "source": "explicit",
                    "revision": 7,
                    "goal_plan": {
                        "goal_id": goal_id,
                        "daily_minutes": 20,
                        "deadline": None,
                        "criteria": "能独立解决新题",
                        "status": "active",
                        "created_at": "2026-12-25T08:00:00+00:00",
                        "completed_at": None,
                    },
                }
            }
        },
        "updated_at": "2026-12-25T08:00:00+00:00",
        "_receipts": {},
    }


class LearningKnowledgeServiceTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.snapshot = str(Path(self.temp_dir.name) / "memory.json")
        self.original_store = memory.store
        memory.store = InMemoryStore()
        self.addCleanup(setattr, memory, "store", self.original_store)
        snapshot_patch = patch.object(memory_persist, "snapshot_path", return_value=self.snapshot)
        snapshot_patch.start()
        self.addCleanup(snapshot_patch.stop)
        async def evidence_loader(subject, *, document_id, **kwargs):
            del subject, document_id, kwargs
            return [
                {"evidence_id": "ev-1", "document_id": "algo-v1", "session_id": "err-s1", "business_date": "2026-12-20", "accepted_at": 1.0, "correct": False, "attribution_status": "verified", "concept_target": {"concept_id": "c-dp", "label": "动态规划"}},
                {"evidence_id": "ev-2", "document_id": "algo-v1", "session_id": "err-s2", "business_date": "2026-12-21", "accepted_at": 2.0, "correct": False, "attribution_status": "verified", "concept_target": {"concept_id": "c-dp", "label": "动态规划"}},
                {"evidence_id": "ev-dp-fail", "document_id": "algo-v1", "session_id": "err-s3", "business_date": "2026-12-22", "accepted_at": 3.0, "correct": False, "attribution_status": "verified", "concept_target": {"concept_id": "c-dp", "label": "动态规划"}},
            ]

        self.service = LearningKnowledgeService(evidence_loader=evidence_loader)

    async def _seed_goal(self, subject: str = "u1", *, document_id: str = "algo-v1") -> None:
        await memory.write_bank_state(subject, "declared_preferences", _goal_state(document_id=document_id))

    async def test_goal_scope_binds_existing_goal_and_keeps_old_version_frozen(self):
        await self._seed_goal()

        created = await self.service.bind_goal_scope(
            "u1",
            goal_id="goal_7",
            document_id="algo-v1",
            concepts=[
                {"concept_id": "c-dp", "label": "动态规划"},
                {"concept_id": "c-rec", "label": "递归"},
            ],
            expected_revision=0,
        )
        self.assertEqual(created["revision"], 1)
        self.assertEqual(created["item"]["scope_version"], 1)

        updated = await self.service.update_goal_scope(
            "u1",
            goal_id="goal_7",
            concepts=[{"concept_id": "c-dp", "label": "动态规划"}],
            expected_revision=1,
        )
        self.assertEqual(updated["item"]["scope_version"], 2)
        old = await self.service.get_goal_scope("u1", "goal_7", 1)
        self.assertEqual([c["concept_id"] for c in old["concepts"]], ["c-dp", "c-rec"])
        current = await self.service.get_goal_scope("u1", "goal_7")
        self.assertEqual([c["concept_id"] for c in current["concepts"]], ["c-dp"])

        with self.assertRaises(KnowledgeConflictError):
            await self.service.update_goal_scope(
                "u1",
                goal_id="goal_7",
                concepts=[{"concept_id": "c-rec", "label": "递归"}],
                expected_revision=1,
            )

    async def test_goal_scope_rejects_unverified_global_goal(self):
        await self._seed_goal()
        with self.assertRaises(KnowledgeNotFoundError):
            await self.service.bind_goal_scope(
                "u1",
                goal_id="goal-other",
                document_id="algo-v1",
                concepts=[{"concept_id": "c-dp", "label": "动态规划"}],
                expected_revision=0,
            )

    async def test_expired_or_completed_global_goal_cannot_be_bound_or_read_as_active_scope(self):
        expired = _goal_state()
        goal_entry = expired["scopes"]['["document","algo-v1"]']["learning_goal"]
        goal_entry["expires_at"] = "2026-01-01T00:00:00+00:00"
        await memory.write_bank_state("u1", "declared_preferences", expired)
        with self.assertRaises(KnowledgeNotFoundError):
            await self.service.bind_goal_scope(
                "u1",
                goal_id="goal_7",
                document_id="algo-v1",
                concepts=[{"concept_id": "c-dp", "label": "动态规划"}],
                expected_revision=0,
            )

        active = _goal_state()
        await memory.write_bank_state("u1", "declared_preferences", active)
        await self.service.bind_goal_scope(
            "u1",
            goal_id="goal_7",
            document_id="algo-v1",
            concepts=[{"concept_id": "c-dp", "label": "动态规划"}],
            expected_revision=0,
        )
        active["scopes"]['["document","algo-v1"]']["learning_goal"]["goal_plan"]["status"] = "completed"
        await memory.write_bank_state("u1", "declared_preferences", active)
        with self.assertRaises(KnowledgeNotFoundError):
            await self.service.get_goal_scope("u1", "goal_7")

    async def test_prerequisite_cycle_is_rejected_and_candidates_do_not_become_active(self):
        first = await self.service.add_prerequisite(
            "u1",
            document_id="algo-v1",
            prerequisite={"concept_id": "c-rec", "label": "递归"},
            dependent={"concept_id": "c-dp", "label": "动态规划"},
            status="confirmed",
            source_evidence_ids=["ev-1"],
            expected_revision=0,
        )
        candidate = await self.service.add_prerequisite(
            "u1",
            document_id="algo-v1",
            prerequisite={"concept_id": "c-overlap", "label": "重叠子问题"},
            dependent={"concept_id": "c-rec", "label": "递归"},
            status="candidate",
            source_evidence_ids=["ev-2"],
            expected_revision=first["revision"],
        )
        context = await self.service.tutor_knowledge_context("u1", "algo-v1")
        self.assertEqual(len(context["prerequisites"]), 1)
        self.assertEqual(context["prerequisites"][0]["prerequisite"], "递归")

        with self.assertRaises(KnowledgeConflictError) as caught:
            await self.service.add_prerequisite(
                "u1",
                document_id="algo-v1",
                prerequisite={"concept_id": "c-dp", "label": "动态规划"},
                dependent={"concept_id": "c-rec", "label": "递归"},
                status="confirmed",
                source_evidence_ids=["ev-3"],
                expected_revision=candidate["revision"],
            )
        self.assertEqual(caught.exception.code, "cycle_detected")

    async def test_cross_document_mapping_is_explicit_reversible_and_owner_isolated(self):
        created = await self.service.add_mapping(
            "u1",
            left={"document_id": "algo-v1", "concept_id": "c-dp-1", "label": "动态规划"},
            right={"document_id": "algo-v2", "concept_id": "c-dp-2", "label": "动态规划"},
            expected_revision=0,
        )
        mapping_id = created["item"]["mapping_id"]
        self.assertEqual(len((await self.service.overview("u1"))["mappings"]), 1)
        self.assertEqual((await self.service.overview("u2"))["mappings"], [])

        removed = await self.service.remove_mapping(
            "u1", mapping_id=mapping_id, expected_revision=created["revision"]
        )
        self.assertEqual(removed["item"]["status"], "revoked")
        self.assertEqual((await self.service.overview("u1"))["mappings"], [])

    async def test_denied_inference_leaves_audit_trail_and_same_evidence_cannot_recreate_it(self):
        made = await self.service.add_inference(
            "u1",
            document_id="algo-v1",
            concept_id="c-dp",
            label="动态规划",
            description="可能混淆状态与转移",
            evidence_ids=["ev-1", "ev-2"],
            expected_revision=0,
        )
        denied = await self.service.set_inference_status(
            "u1",
            inference_id=made["item"]["inference_id"],
            status="denied",
            expected_revision=made["revision"],
        )
        self.assertEqual(denied["item"]["status"], "denied")
        context = await self.service.tutor_knowledge_context("u1", "algo-v1")
        self.assertEqual(context["inferences"], [])
        audit = await self.service.overview("u1", document_id="algo-v1", include_inactive=True)
        self.assertEqual(audit["inferences"][0]["status"], "denied")

        with self.assertRaises(KnowledgeConflictError) as caught:
            await self.service.add_inference(
                "u1",
                document_id="algo-v1",
                concept_id="c-dp",
                label="动态规划",
                description="换个说法仍是同批证据",
                evidence_ids=["ev-2", "ev-1"],
                expected_revision=denied["revision"],
            )
        self.assertEqual(caught.exception.code, "duplicate_evidence_set")

    async def test_inference_cannot_be_forged_from_other_concepts_or_unverified_evidence(self):
        with self.assertRaises(KnowledgeValidationError) as caught:
            await self.service.add_inference(
                "u1",
                document_id="algo-v1",
                concept_id="c-rec",
                label="递归",
                description="不能把动态规划错误伪造成递归误解",
                evidence_ids=["ev-1", "ev-2"],
                expected_revision=0,
            )
        self.assertEqual(caught.exception.code, "insufficient_evidence")

    async def test_tutor_context_is_small_allowlist_and_only_confirmed_corrections_affect_teaching(self):
        await self._seed_goal()
        bound = await self.service.bind_goal_scope(
            "u1",
            goal_id="goal_7",
            document_id="algo-v1",
            concepts=[{"concept_id": "c-dp", "label": "动态规划"}],
            expected_revision=0,
        )
        candidate = await self.service.add_inference(
            "u1",
            document_id="algo-v1",
            concept_id="c-dp",
            label="动态规划",
            description="可能混淆状态与转移，PRIVATE_EVIDENCE_BODY",
            evidence_ids=["ev-1", "ev-2"],
            expected_revision=bound["revision"],
        )
        context = await self.service.tutor_knowledge_context("u1", "algo-v1")
        self.assertEqual(context["inferences"], [])

        confirmed = await self.service.set_inference_status(
            "u1",
            inference_id=candidate["item"]["inference_id"],
            status="confirmed",
            expected_revision=candidate["revision"],
        )
        context = await self.service.tutor_knowledge_context("u1", "algo-v1")
        self.assertEqual(context["inferences"], [{"concept": "动态规划", "status": "confirmed"}])
        rendered = json.dumps(context, ensure_ascii=False)
        self.assertLessEqual(len(rendered), 1024)
        for private_key in ("goal_id", "title", "inference_id", "evidence_ids", "description"):
            self.assertNotIn(private_key, rendered)

        await self.service.set_inference_status(
            "u1",
            inference_id=candidate["item"]["inference_id"],
            status="denied",
            expected_revision=confirmed["revision"],
        )
        self.assertEqual(
            (await self.service.tutor_knowledge_context("u1", "algo-v1"))["inferences"],
            [],
        )

    async def test_suggestion_continue_never_writes_a_prerequisite_failure(self):
        suggested = await self.service.add_prerequisite_suggestion(
            "u1",
            document_id="algo-v1",
            concept={"concept_id": "c-rec", "label": "递归"},
            based_on_evidence_id="ev-dp-fail",
            expected_revision=0,
        )
        decided = await self.service.decide_prerequisite_suggestion(
            "u1",
            suggestion_id=suggested["item"]["suggestion_id"],
            decision="continue",
            expected_revision=suggested["revision"],
        )
        self.assertEqual(decided["item"]["status"], "continued")
        self.assertNotIn("correct", decided["item"])
        self.assertNotIn("passed", decided["item"])

    async def test_teaching_review_is_sourced_observation_not_causal_or_client_authored(self):
        async def observed_loader(subject, *, document_id, **kwargs):
            del subject, document_id, kwargs
            return [{
                "evidence_id": "ev-after",
                "session_id": "teach-s1",
                "business_date": "2026-12-25",
                "correct": True,
                "source_kind": "quiz",
            }]

        service = LearningKnowledgeService(evidence_loader=observed_loader)
        await memory.append_decision("u1", {
            "decision_id": "dec-example",
            "document_id": "algo-v1",
            "session_id": "teach-s1",
            "teaching_method": "example",
            "timestamp": "2026-12-24T08:00:00Z",
            "rationale": "PRIVATE_INTERNAL_REASON",
        })
        view = await service.overview("u1", document_id="algo-v1")
        review = view["teaching_reviews"][0]
        self.assertEqual(review["review_id"], "dec-example")
        self.assertEqual(review["status"], "observed")
        self.assertFalse(review["causal_claim"])
        self.assertEqual(review["observations"][0]["evidence_id"], "ev-after")
        self.assertNotIn("PRIVATE_INTERNAL_REASON", json.dumps(review))

    async def test_mutations_survive_snapshot_reload_without_copying_source_events(self):
        made = await self.service.add_mapping(
            "u1",
            left={"document_id": "algo-v1", "concept_id": "c-dp-1", "label": "动态规划"},
            right={"document_id": "algo-v2", "concept_id": "c-dp-2", "label": "动态规划"},
            expected_revision=0,
        )
        self.assertTrue(Path(self.snapshot).exists())
        memory.store = InMemoryStore()
        self.assertGreater(memory_persist.load_snapshot(self.snapshot), 0)
        restored = await self.service.overview("u1")
        self.assertEqual(restored["revision"], made["revision"])
        self.assertEqual(restored["mappings"][0]["mapping_id"], made["item"]["mapping_id"])

    async def test_concept_candidates_only_use_bound_scope_or_verified_server_evidence(self):
        await self._seed_goal()
        await self.service.bind_goal_scope(
            "u1",
            goal_id="goal_7",
            document_id="algo-v1",
            concepts=[
                {"concept_id": "c-dp", "label": "动态规划"},
                {"concept_id": "c-rec", "label": "递归"},
            ],
            expected_revision=0,
        )
        items = await self.service.list_concepts("u1", document_id="algo-v1")
        by_id = {item["concept_id"]: item for item in items}
        self.assertEqual(set(by_id), {"c-dp", "c-rec"})
        self.assertEqual(by_id["c-dp"]["source_kind"], "verified_evidence")
        self.assertEqual(by_id["c-rec"]["source_kind"], "goal_scope")

    async def test_repeated_verified_errors_create_stable_candidate_without_ui_posting_raw_ids(self):
        created = await self.service.observe_repeated_error_candidates("u1", "algo-v1")
        self.assertEqual(len(created), 1)
        self.assertEqual(created[0]["status"], "candidate")
        self.assertEqual(created[0]["label"], "动态规划")
        replay = await self.service.observe_repeated_error_candidates("u1", "algo-v1")
        self.assertEqual(replay, [])
        view = await self.service.overview("u1", document_id="algo-v1")
        self.assertEqual(len(view["inferences"]), 1)

    async def test_paused_personalization_blocks_automatic_candidates_but_keeps_evidence(self):
        await memory.write_bank_state("u1", "memory_controls", {
            "revision": 1,
            "paused_documents": {"algo-v1": {"paused": True}},
            "ignored_weak_points": {},
            "updated_at": "2026-12-25T00:00:00Z",
            "_receipts": {},
        })
        self.assertEqual(
            await self.service.observe_repeated_error_candidates("u1", "algo-v1"),
            [],
        )
        view = await self.service.overview("u1", document_id="algo-v1")
        self.assertTrue(view["personalization_paused"])
        self.assertGreaterEqual(len(view["recent_evidence"]), 1)
        self.assertEqual(view["inferences"], [])

    async def test_refresh_creates_one_optional_prerequisite_microtest_without_failure_propagation(self):
        relation = await self.service.add_prerequisite(
            "u1",
            document_id="algo-v1",
            prerequisite={"concept_id": "c-rec", "label": "递归"},
            dependent={"concept_id": "c-dp", "label": "动态规划"},
            status="confirmed",
            source_evidence_ids=[],
            expected_revision=0,
        )
        await self.service.observe_repeated_error_candidates("u1", "algo-v1")
        view = await self.service.overview("u1", document_id="algo-v1")
        self.assertEqual(len(view["prerequisite_suggestions"]), 1)
        suggestion = view["prerequisite_suggestions"][0]
        self.assertEqual(suggestion["concept"], {"concept_id": "c-rec", "label": "递归"})
        self.assertEqual(suggestion["status"], "pending")
        self.assertTrue(suggestion["optional"])
        self.assertNotIn("passed", suggestion)
        self.assertNotIn("correct", suggestion)
        self.assertGreater(view["revision"], relation["revision"])

        await self.service.observe_repeated_error_candidates("u1", "algo-v1")
        self.assertEqual(
            len((await self.service.overview("u1", document_id="algo-v1"))["prerequisite_suggestions"]),
            1,
        )

    async def test_overview_shows_safe_legacy_observations_as_unknown_not_goal_credit(self):
        await memory.append_session_brief("u1", {
            "session_id": "legacy-s1",
            "document_id": "algo-v1",
            "date": "2026-12-20",
            "timestamp": "2026-12-20T08:00:00Z",
            "correct_rate": 0.0,
            "total_questions": 1,
            "review_observations_version": "old-v1",
            "review_observations": [{
                "point": "递归",
                "min_question_index": 0,
                "passed": False,
                "observed_at": "2026-12-20T08:00:00Z",
                "review_date": "2026-12-20",
            }],
            "private_answer": "MUST_NOT_LEAK",
        })
        empty_loader = LearningKnowledgeService(evidence_loader=AsyncMock(return_value=[]))
        view = await empty_loader.overview("u1", document_id="algo-v1")
        legacy = view["recent_evidence"][0]
        self.assertEqual(legacy["source_kind"], "legacy_review_observation")
        self.assertEqual(legacy["hint_status"], "unknown")
        self.assertEqual(legacy["novelty_status"], "unknown")
        self.assertNotIn("MUST_NOT_LEAK", json.dumps(view, ensure_ascii=False))

    async def test_evidence_attribution_dispute_is_owner_scoped_reversible_and_preserves_source(self):
        evidence = [
            {"evidence_id": "qe_p1", "subject": "u1", "document_id": "algo-v1", "goal_id": "goal_7", "scope_version": 1, "concept_target": {"concept_id": "c-dp", "label": "动态规划"}, "session_id": "s1", "business_date": "2026-12-20", "accepted_at": 1.0, "correct": True, "question_fingerprint": "q1", "novelty_status": "unseen_before", "exposure_status": "seen", "hint_status": "none_recorded", "attribution_status": "verified", "source_kind": "quiz"},
            {"evidence_id": "qe_p2", "subject": "u1", "document_id": "algo-v1", "goal_id": "goal_7", "scope_version": 1, "concept_target": {"concept_id": "c-dp", "label": "动态规划"}, "session_id": "s2", "business_date": "2026-12-21", "accepted_at": 2.0, "correct": True, "question_fingerprint": "q2", "novelty_status": "unseen_before", "exposure_status": "seen", "hint_status": "none_recorded", "attribution_status": "verified", "source_kind": "quiz"},
        ]

        async def loader(subject, *, document_id, **kwargs):
            del subject, kwargs
            return [dict(row) for row in evidence if row["document_id"] == document_id]

        service = LearningKnowledgeService(evidence_loader=loader)
        await self._seed_goal()
        bound = await service.bind_goal_scope(
            "u1", goal_id="goal_7", document_id="algo-v1",
            concepts=[{"concept_id": "c-dp", "label": "动态规划"}], expected_revision=0,
        )
        before = await service.overview("u1", document_id="algo-v1", goal_id="goal_7")
        self.assertEqual(before["goal_progress"]["verified"], 1)

        disputed = await service.set_evidence_attribution_dispute(
            "u1", document_id="algo-v1", evidence_id="qe_p2",
            disputed=True, expected_revision=bound["revision"],
        )
        after = await service.overview("u1", document_id="algo-v1", goal_id="goal_7")
        self.assertEqual(after["goal_progress"]["verified"], 0)
        by_id = {row["evidence_id"]: row for row in after["recent_evidence"]}
        self.assertEqual(by_id["qe_p2"]["attribution_status"], "disputed")
        self.assertEqual(evidence[1]["attribution_status"], "verified")

        with self.assertRaises(KnowledgeConflictError):
            await service.set_evidence_attribution_dispute(
                "u1", document_id="algo-v1", evidence_id="qe_p2",
                disputed=False, expected_revision=bound["revision"],
            )

        restored = await service.set_evidence_attribution_dispute(
            "u1", document_id="algo-v1", evidence_id="qe_p2",
            disputed=False, expected_revision=disputed["revision"],
        )
        self.assertGreater(restored["item"]["history_count"], 1)
        again = await service.overview("u1", document_id="algo-v1", goal_id="goal_7")
        self.assertEqual(again["goal_progress"]["verified"], 1)
        restored_row = next(
            row for row in again["recent_evidence"] if row["evidence_id"] == "qe_p2"
        )
        self.assertEqual(
            restored_row["attribution_correction"],
            {
                "disputed": False,
                "history_count": 2,
                "updated_at": restored["item"]["updated_at"],
            },
        )

        with self.assertRaises(KnowledgeNotFoundError):
            await service.set_evidence_attribution_dispute(
                "u1", document_id="other-doc", evidence_id="qe_p2",
                disputed=True, expected_revision=restored["revision"],
            )
        with self.assertRaises(KnowledgeNotFoundError):
            await service.set_evidence_attribution_dispute(
                "u2", document_id="algo-v1", evidence_id="qe_p2",
                disputed=True, expected_revision=0,
            )

    async def test_disputed_evidence_exits_inferences_suggestions_and_teaching_reviews(self):
        await memory.append_decision("u1", {
            "decision_id": "dec-hint", "document_id": "algo-v1",
            "session_id": "err-s2", "teaching_method": "hint",
            "timestamp": "2026-12-24T08:00:00Z",
        })
        relation = await self.service.add_prerequisite(
            "u1", document_id="algo-v1",
            prerequisite={"concept_id": "c-rec", "label": "递归"},
            dependent={"concept_id": "c-dp", "label": "动态规划"},
            status="confirmed", source_evidence_ids=[], expected_revision=0,
        )
        await self.service.observe_repeated_error_candidates("u1", "algo-v1")
        before = await self.service.overview("u1", document_id="algo-v1")
        self.assertEqual(len(before["inferences"]), 1)
        self.assertEqual(len(before["prerequisite_suggestions"]), 1)
        self.assertEqual(before["teaching_reviews"][0]["status"], "observed")

        disputed = await self.service.set_evidence_attribution_dispute(
            "u1", document_id="algo-v1", evidence_id="ev-2",
            disputed=True, expected_revision=before["revision"],
        )
        after = await self.service.overview("u1", document_id="algo-v1")
        self.assertEqual(after["inferences"], [])
        self.assertEqual(after["teaching_reviews"][0]["status"], "unknown")

        basis_disputed = await self.service.set_evidence_attribution_dispute(
            "u1", document_id="algo-v1", evidence_id="ev-dp-fail",
            disputed=True, expected_revision=disputed["revision"],
        )
        self.assertEqual(
            (await self.service.overview("u1", document_id="algo-v1"))["prerequisite_suggestions"],
            [],
        )

        first_restored = await self.service.set_evidence_attribution_dispute(
            "u1", document_id="algo-v1", evidence_id="ev-2",
            disputed=False, expected_revision=basis_disputed["revision"],
        )
        await self.service.set_evidence_attribution_dispute(
            "u1", document_id="algo-v1", evidence_id="ev-dp-fail",
            disputed=False, expected_revision=first_restored["revision"],
        )
        restored = await self.service.overview("u1", document_id="algo-v1")
        self.assertEqual(len(restored["inferences"]), 1)
        self.assertEqual(len(restored["prerequisite_suggestions"]), 1)
        self.assertEqual(relation["item"]["status"], "confirmed")

    async def test_tutor_context_omits_ignored_goal_targets(self):
        await self._seed_goal()
        await self.service.bind_goal_scope(
            "u1", goal_id="goal_7", document_id="algo-v1",
            concepts=[{"concept_id": "c-dp", "label": "动态规划"}], expected_revision=0,
        )
        await memory.write_bank_state("u1", "memory_controls", {
            "revision": 1,
            "paused_documents": {},
            "ignored_weak_points": {
                '["algo-v1","动态规划"]': {
                    "document_id": "algo-v1", "point": "动态规划", "source": "user_action"
                }
            },
            "updated_at": "2026-12-25T00:00:00Z",
            "_receipts": {},
        })
        context = await self.service.tutor_knowledge_context("u1", "algo-v1")
        self.assertEqual(context["goal_progress"], [])

    async def test_legacy_synthetic_evidence_attribution_can_be_disputed_without_rewrite(self):
        original = {
            "session_id": "legacy-k1",
            "document_id": "algo-v1",
            "date": "2026-12-19",
            "timestamp": "2026-12-19T08:00:00Z",
            "correct_rate": 0.0,
            "total_questions": 1,
            "review_observations_version": "legacy-v1",
            "review_observations": [{
                "point": "递归", "min_question_index": 0, "passed": False,
                "observed_at": "2026-12-19T08:00:00Z", "review_date": "2026-12-19",
            }],
        }
        await memory.append_session_brief("u1", original)
        service = LearningKnowledgeService(evidence_loader=AsyncMock(return_value=[]))
        before = await service.overview("u1", document_id="algo-v1")
        evidence_id = before["recent_evidence"][0]["evidence_id"]
        changed = await service.set_evidence_attribution_dispute(
            "u1", document_id="algo-v1", evidence_id=evidence_id,
            disputed=True, expected_revision=0,
        )
        after = await service.overview("u1", document_id="algo-v1")
        self.assertEqual(after["recent_evidence"][0]["attribution_status"], "disputed")
        retained = (await memory.get_session_briefs("u1", document_id="algo-v1"))[0]
        self.assertEqual(retained["review_observations"], original["review_observations"])
        self.assertEqual(changed["item"]["evidence_id"], evidence_id)


class GoalProgressTest(unittest.TestCase):
    def test_only_two_days_with_later_unseen_unhelped_new_item_verify_a_concept(self):
        scope = {
            "goal_id": "goal_7",
            "scope_version": 1,
            "concepts": [{"concept_id": "c-dp", "label": "动态规划"}],
        }
        evidence = [
            {"evidence_id": "old-pass", "goal_id": "goal_7", "scope_version": 1, "concept_id": "c-dp", "session_id": "s0", "business_date": "2026-12-20", "accepted_at": "2026-12-20T08:00:00Z", "correct": True, "question_fingerprint": "q0", "novelty_status": "unseen_before", "exposure_status": "seen", "hint_status": "none_recorded", "attribution_status": "verified"},
            {"evidence_id": "fail", "goal_id": "goal_7", "scope_version": 1, "concept_id": "c-dp", "session_id": "s1", "business_date": "2026-12-21", "accepted_at": "2026-12-21T08:00:00Z", "correct": False, "question_fingerprint": "q1", "novelty_status": "unseen_before", "exposure_status": "seen", "hint_status": "none_recorded", "attribution_status": "verified"},
            {"evidence_id": "day-one", "goal_id": "goal_7", "scope_version": 1, "concept_id": "c-dp", "session_id": "s2", "business_date": "2026-12-22", "accepted_at": "2026-12-22T08:00:00Z", "correct": True, "question_fingerprint": "q2", "novelty_status": "unseen_before", "exposure_status": "seen", "hint_status": "none_recorded", "attribution_status": "verified"},
            {"evidence_id": "unknown-help", "goal_id": "goal_7", "scope_version": 1, "concept_id": "c-dp", "session_id": "s3", "business_date": "2026-12-23", "accepted_at": "2026-12-23T08:00:00Z", "correct": True, "question_fingerprint": "q3", "exposure_status": "seen", "hint_status": "unknown", "attribution_status": "verified"},
            {"evidence_id": "day-two-new", "goal_id": "goal_7", "scope_version": 1, "concept_id": "c-dp", "session_id": "s4", "business_date": "2026-12-24", "accepted_at": "2026-12-24T08:00:00Z", "correct": True, "question_fingerprint": "q4", "novelty_status": "unseen_before", "exposure_status": "seen", "hint_status": "none_recorded", "attribution_status": "verified"},
        ]
        progress = compute_goal_progress(scope, evidence)
        self.assertEqual(progress["verified"], 1)
        self.assertEqual(progress["total"], 1)
        self.assertEqual(progress["items"][0]["status"], "verified")
        self.assertEqual(progress["items"][0]["qualifying_evidence_ids"], ["day-one", "day-two-new"])

    def test_same_day_same_session_or_repeated_question_never_verifies(self):
        scope = {
            "goal_id": "goal_7",
            "scope_version": 1,
            "concepts": [{"concept_id": "c-dp", "label": "动态规划"}],
        }
        evidence = [
            {"evidence_id": "a", "goal_id": "goal_7", "scope_version": 1, "concept_id": "c-dp", "session_id": "same", "business_date": "2026-12-22", "accepted_at": "2026-12-22T08:00:00Z", "correct": True, "question_fingerprint": "q1", "novelty_status": "unseen_before", "exposure_status": "seen", "hint_status": "none_recorded", "attribution_status": "verified"},
            {"evidence_id": "b", "goal_id": "goal_7", "scope_version": 1, "concept_id": "c-dp", "session_id": "same", "business_date": "2026-12-22", "accepted_at": "2026-12-22T09:00:00Z", "correct": True, "question_fingerprint": "q2", "novelty_status": "unseen_before", "exposure_status": "seen", "hint_status": "none_recorded", "attribution_status": "verified"},
            {"evidence_id": "c", "goal_id": "goal_7", "scope_version": 1, "concept_id": "c-dp", "session_id": "other", "business_date": "2026-12-23", "accepted_at": "2026-12-23T08:00:00Z", "correct": True, "question_fingerprint": "q1", "novelty_status": "previously_seen", "exposure_status": "seen", "hint_status": "none_recorded", "attribution_status": "verified"},
        ]
        progress = compute_goal_progress(scope, evidence)
        self.assertEqual(progress["verified"], 0)
        self.assertEqual(progress["items"][0]["status"], "in_progress")

    def test_invalid_or_unscoped_evidence_is_visible_but_never_counts(self):
        scope = {
            "goal_id": "goal_7",
            "scope_version": 2,
            "concepts": [{"concept_id": "c-dp", "label": "动态规划"}],
        }
        evidence = [
            {"evidence_id": "old-scope", "concept_id": "c-dp", "goal_id": "goal_7", "scope_version": 1, "session_id": "s1", "business_date": "2026-12-22", "accepted_at": "2026-12-22T08:00:00Z", "correct": True, "question_fingerprint": "q1", "exposure_status": "seen", "hint_status": "none_recorded", "attribution_status": "verified"},
            {"evidence_id": "disputed", "concept_id": "c-dp", "goal_id": "goal_7", "scope_version": 2, "session_id": "s2", "business_date": "2026-12-23", "accepted_at": "2026-12-23T08:00:00Z", "correct": True, "question_fingerprint": "q2", "exposure_status": "seen", "hint_status": "none_recorded", "attribution_status": "disputed"},
        ]
        progress = compute_goal_progress(scope, evidence)
        self.assertEqual(progress["verified"], 0)
        self.assertEqual(progress["items"][0]["qualifying_evidence_ids"], [])

    def test_numeric_acceptance_time_orders_latest_failure_before_retests(self):
        scope = {
            "goal_id": "goal_7",
            "scope_version": 1,
            "concepts": [{"concept_id": "c-dp", "label": "动态规划"}],
        }
        evidence = [
            {"evidence_id": "early", "goal_id": "goal_7", "scope_version": 1, "concept_id": "c-dp", "session_id": "s1", "business_date": "2026-12-22", "accepted_at": 9.0, "correct": True, "question_fingerprint": "q1", "novelty_status": "unseen_before", "exposure_status": "seen", "hint_status": "none_recorded", "attribution_status": "verified"},
            {"evidence_id": "later-fail", "goal_id": "goal_7", "scope_version": 1, "concept_id": "c-dp", "session_id": "s2", "business_date": "2026-12-23", "accepted_at": 10.0, "correct": False, "question_fingerprint": "q2", "exposure_status": "seen", "hint_status": "none_recorded", "attribution_status": "verified"},
        ]
        progress = compute_goal_progress(scope, evidence)
        self.assertEqual(progress["items"][0]["status"], "needs_retest")
        self.assertEqual(progress["items"][0]["qualifying_evidence_ids"], [])

    def test_disputed_failure_does_not_reset_verified_progress(self):
        scope = {"goal_id": "g", "scope_version": 1, "concepts": [{"concept_id": "c", "label": "C"}]}
        evidence = [
            {"evidence_id": "p1", "goal_id": "g", "scope_version": 1, "concept_id": "c", "session_id": "s1", "business_date": "2026-12-20", "accepted_at": 1.0, "correct": True, "question_fingerprint": "q1", "novelty_status": "unseen_before", "exposure_status": "seen", "hint_status": "none_recorded", "attribution_status": "verified"},
            {"evidence_id": "p2", "goal_id": "g", "scope_version": 1, "concept_id": "c", "session_id": "s2", "business_date": "2026-12-21", "accepted_at": 2.0, "correct": True, "question_fingerprint": "q2", "novelty_status": "unseen_before", "exposure_status": "seen", "hint_status": "none_recorded", "attribution_status": "verified"},
            {"evidence_id": "bad-attribution", "goal_id": "g", "scope_version": 1, "concept_id": "c", "session_id": "s3", "business_date": "2026-12-22", "accepted_at": 3.0, "correct": False, "question_fingerprint": "q3", "novelty_status": "unseen_before", "exposure_status": "seen", "hint_status": "none_recorded", "attribution_status": "disputed"},
        ]
        self.assertEqual(compute_goal_progress(scope, evidence)["verified"], 1)

    def test_previously_seen_or_unknown_novelty_never_counts_as_new_item(self):
        scope = {"goal_id": "g", "scope_version": 1, "concepts": [{"concept_id": "c", "label": "C"}]}
        evidence = [
            {"evidence_id": "p1", "goal_id": "g", "scope_version": 1, "concept_id": "c", "session_id": "s1", "business_date": "2026-12-20", "accepted_at": 1.0, "correct": True, "question_fingerprint": "q1", "novelty_status": "unseen_before", "exposure_status": "seen", "hint_status": "none_recorded", "attribution_status": "verified"},
            {"evidence_id": "seen", "goal_id": "g", "scope_version": 1, "concept_id": "c", "session_id": "s2", "business_date": "2026-12-21", "accepted_at": 2.0, "correct": True, "question_fingerprint": "q2", "novelty_status": "previously_seen", "exposure_status": "seen", "hint_status": "none_recorded", "attribution_status": "verified"},
            {"evidence_id": "legacy-unknown", "goal_id": "g", "scope_version": 1, "concept_id": "c", "session_id": "s3", "business_date": "2026-12-22", "accepted_at": 3.0, "correct": True, "question_fingerprint": "q3", "exposure_status": "seen", "hint_status": "none_recorded", "attribution_status": "verified"},
        ]
        progress = compute_goal_progress(scope, evidence)
        self.assertEqual(progress["verified"], 0)
        self.assertEqual(progress["items"][0]["qualifying_evidence_ids"], ["p1"])
