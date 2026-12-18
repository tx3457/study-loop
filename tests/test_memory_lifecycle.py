"""Learning memory keeps evidence, current state, and replay semantics aligned."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from models.grader import GradingReport, QuestionGrade
from models.quiz import Question


def report(session_id, *, wrong=False, point="chain rule"):
    return GradingReport(
        session_id=session_id, total=1, correct=0 if wrong else 1,
        score=0.0 if wrong else 1.0,
        grades=[QuestionGrade(
            index=0, question="differentiate", user_answer="0" if wrong else "1",
            correct_answer="1", is_correct=not wrong,
            knowledge_gap=point if wrong else None,
        )],
    )


def question(source="chunk-1"):
    return Question(
        question="differentiate", answer="1", explanation="chain rule",
        options=["0", "1"], source=source, type="choice",
    )


class TestMemoryLifecycle(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from langgraph.store.memory import InMemoryStore
        import services.memory as memory

        self.memory = memory
        self.store_patch = patch.object(memory, "store", InMemoryStore())
        self.store_patch.start()
        self.addCleanup(self.store_patch.stop)
        self.user = "lifecycle-user"
        self.doc = "calculus.md"

    async def test_repeat_refreshes_recency_and_frequency_but_replay_does_not(self):
        m = self.memory
        with patch.object(m, "_now_iso", return_value="2026-12-01T09:00:00"):
            await m.update_semantic_memory(self.user, report("first", wrong=True), self.doc)
        with patch.object(m, "_now_iso", return_value="2026-12-02T09:00:00"):
            await m.update_semantic_memory(
                self.user, report("other", wrong=True, point="integrals"), self.doc,
            )
        with patch.object(m, "_now_iso", return_value="2026-12-03T09:00:00"):
            await m.update_semantic_memory(self.user, report("again", wrong=True), self.doc)
        before = await m.read_bank_state(self.user, "weak_points")
        with patch.object(m, "_now_iso", return_value="2026-12-04T09:00:00"):
            await m.update_semantic_memory(self.user, report("again", wrong=True), self.doc)
        self.assertEqual(await m.read_bank_state(self.user, "weak_points"), before)
        point = next(p for p in before["points"] if p["point"] == "chain rule")
        self.assertEqual(point["occurrences"], 2)
        self.assertEqual(point["first_seen"], "2026-12-01T09:00:00")
        self.assertEqual(point["last_seen"], "2026-12-03T09:00:00")
        self.assertEqual(point["source_session_ids"], ["first", "again"])
        self.assertEqual(
            await m.get_prioritized_weak_points(self.user, self.doc),
            ["chain rule", "integrals"],
        )

    async def test_resolved_point_is_hidden_and_new_wrong_evidence_reactivates_it(self):
        from models.session import QuestionProvenanceEntry, QuestionProvenanceSidecar

        m = self.memory
        original = report("wrong", wrong=True)
        await m.commit_learning_memory(self.user, original, self.doc, questions=[question()])
        prov = QuestionProvenanceSidecar.build(
            subject=self.user,
            document_id=self.doc,
            origin="wrong_question",
            entries=[
                QuestionProvenanceEntry(
                    question_index=0,
                    kind="wrong_question",
                    source_error_id="wrong:0",
                )
            ],
        )
        await m.commit_learning_memory(
            self.user, report("correct"), self.doc,
            questions=[question("wrong-question:wrong:0")],
            session_origin="wrong_question",
            question_provenance=prov,
        )
        self.assertEqual(await m.get_weak_points(self.user, self.doc), [])
        self.assertEqual(await m.get_prioritized_weak_points(self.user, self.doc), [])
        record = (await m.read_bank_state(self.user, "weak_points"))["points"][0]
        self.assertEqual(record["status"], "resolved")
        self.assertEqual(record["resolved_session_id"], "correct")
        await m.update_semantic_memory(self.user, original, self.doc)
        self.assertEqual(await m.get_weak_points(self.user, self.doc), [])
        await m.commit_learning_memory(self.user, report("new", wrong=True), self.doc)
        self.assertEqual(await m.get_weak_points(self.user, self.doc), ["chain rule"])

    async def test_other_unresolved_error_keeps_the_point_active(self):
        m = self.memory
        for sid in ("wrong-1", "wrong-2"):
            await m.commit_learning_memory(self.user, report(sid, wrong=True), self.doc)
        await m.resolve_error(self.user, "wrong-1:0", "practice-1")
        self.assertEqual(await m.get_weak_points(self.user, self.doc), ["chain rule"])
        await m.resolve_error(self.user, "wrong-2:0", "practice-2")
        self.assertEqual(await m.get_weak_points(self.user, self.doc), [])

    async def test_old_resolution_replay_does_not_hide_new_wrong_evidence(self):
        m = self.memory
        await m.commit_learning_memory(self.user, report("wrong", wrong=True), self.doc)
        await m.resolve_error(self.user, "wrong:0", "resolved")
        await m.update_semantic_memory(self.user, report("again", wrong=True), self.doc)
        await m.resolve_error(self.user, "wrong:0", "resolved")
        self.assertEqual(await m.get_weak_points(self.user, self.doc), ["chain rule"])

    async def test_late_semantic_write_does_not_reactivate_already_resolved_error(self):
        m = self.memory
        wrong = report("partial", wrong=True)
        await m.write_episodic_memory(self.user, wrong, self.doc)
        await m.resolve_error(self.user, "partial:0", "practice")
        await m.update_semantic_memory(self.user, wrong, self.doc)
        self.assertEqual(await m.get_weak_points(self.user, self.doc), [])

    async def test_conflicting_completed_report_cannot_change_derived_memory(self):
        m = self.memory
        await m.commit_learning_memory(self.user, report("same"), self.doc)
        with self.assertRaises(ValueError):
            await m.commit_learning_memory(self.user, report("same", wrong=True), self.doc)
        self.assertEqual(await m.list_errors(self.user, self.doc), [])
        self.assertEqual(await m.get_weak_points(self.user, self.doc), [])
        self.assertEqual(await m.get_mastery(self.user, self.doc), 1.0)

    async def test_late_projection_matches_chronological_observation_order(self):
        m = self.memory
        older, newer = report("older", wrong=True), report("newer")
        with patch.object(m, "_now_iso", return_value="2026-12-05T09:00:00"):
            await m.write_episodic_memory(self.user, older, self.doc, [question()])
        with patch.object(m, "_now_iso", return_value="2026-12-05T10:00:00"):
            await m.commit_learning_memory(self.user, newer, self.doc, questions=[question()])
        with patch.object(m, "_now_iso", return_value="2026-12-05T11:00:00"):
            await m.commit_learning_memory(self.user, older, self.doc, questions=[question()])
        self.assertEqual(await m.get_mastery(self.user, self.doc), 0.4)
        point = (await m.read_bank_state(self.user, "weak_points"))["points"][0]
        self.assertEqual(point["last_seen"], "2026-12-05T09:00:00")
        signal = (await m.get_preferences(self.user))["learning_signals"][self.doc]
        self.assertEqual(signal["type_perf"]["choice"], {"n": 2, "avg": 0.4})

    async def test_source_only_conflicting_retry_is_rejected_before_projections(self):
        m = self.memory
        original_put = m.store.put

        def interrupted_put(store, ns, key, value, **kwargs):
            if ns[-1] == "session_briefs":
                raise RuntimeError("crash")
            return original_put(ns, key, value, **kwargs)

        with patch.object(type(m.store), "put", new=interrupted_put):
            with self.assertRaises(RuntimeError):
                await m.commit_learning_memory(self.user, report("same", wrong=True), self.doc)
        self.assertEqual((await m.get_user_profile(self.user))["total_sessions"], 1)
        self.assertEqual((await m.get_user_sessions(self.user))[0]["correct_rate"], 0.0)
        with self.assertRaises(ValueError):
            await m.commit_learning_memory(self.user, report("same"), self.doc)
        self.assertIsNone(await m.get_mastery(self.user, self.doc))
        await m.commit_learning_memory(self.user, report("same", wrong=True), self.doc)
        self.assertEqual(await m.get_mastery(self.user, self.doc), 0.0)

    async def test_source_only_retry_cannot_change_or_omit_question_metadata(self):
        m = self.memory
        original_put = m.store.put

        def interrupted_put(store, ns, key, value, **kwargs):
            if ns[-1] == "session_briefs":
                raise RuntimeError("crash")
            return original_put(ns, key, value, **kwargs)

        value = report("question-bound", wrong=True)
        with patch.object(type(m.store), "put", new=interrupted_put):
            with self.assertRaises(RuntimeError):
                await m.commit_learning_memory(self.user, value, self.doc, questions=[question()])
        altered = question().model_copy(update={"type": "short_answer", "explanation": "altered"})
        for changed in ([altered], None):
            with self.assertRaises(ValueError):
                await m.commit_learning_memory(self.user, value, self.doc, questions=changed)
        self.assertEqual(await m.list_errors(self.user, self.doc), [])

    async def test_delayed_wrong_repractice_cannot_reopen_a_later_resolution(self):
        from models.session import QuestionProvenanceEntry, QuestionProvenanceSidecar

        m = self.memory
        await m.commit_learning_memory(self.user, report("original", wrong=True), self.doc)
        practice_question = question("wrong-question:original:0")
        prov = QuestionProvenanceSidecar.build(
            subject=self.user,
            document_id=self.doc,
            origin="wrong_question",
            entries=[
                QuestionProvenanceEntry(
                    question_index=0,
                    kind="wrong_question",
                    source_error_id="original:0",
                )
            ],
        )
        older = report("older-practice", wrong=True)
        await m.write_episodic_memory(
            self.user,
            older,
            self.doc,
            [practice_question],
            session_origin="wrong_question",
            question_provenance=prov,
        )
        await m.write_episodic_memory(
            self.user,
            report("later-correct"),
            self.doc,
            [practice_question],
            session_origin="wrong_question",
            question_provenance=prov,
        )
        await m.update_semantic_memory(self.user, older, self.doc)
        self.assertEqual(await m.get_weak_points(self.user, self.doc), [])

    async def test_latest_resolution_survives_weak_point_eviction(self):
        from models.session import QuestionProvenanceEntry, QuestionProvenanceSidecar

        m = self.memory
        await m.commit_learning_memory(self.user, report("original", wrong=True), self.doc)
        q = question("wrong-question:original:0")
        prov = QuestionProvenanceSidecar.build(
            subject=self.user,
            document_id=self.doc,
            origin="wrong_question",
            entries=[
                QuestionProvenanceEntry(
                    question_index=0,
                    kind="wrong_question",
                    source_error_id="original:0",
                )
            ],
        )
        await m.write_episodic_memory(
            self.user, report("correct-1"), self.doc, [q],
            session_origin="wrong_question", question_provenance=prov,
        )
        delayed = report("wrong-again", wrong=True)
        await m.write_episodic_memory(
            self.user, delayed, self.doc, [q],
            session_origin="wrong_question", question_provenance=prov,
        )
        await m.write_episodic_memory(
            self.user, report("correct-2"), self.doc, [q],
            session_origin="wrong_question", question_provenance=prov,
        )
        await m.append_weak_points(
            self.user, [f"other-{i}" for i in range(m.WEAK_POINTS_MAX)], self.doc,
        )
        await m.update_semantic_memory(self.user, delayed, self.doc)
        self.assertNotIn("chain rule", await m.get_weak_points(self.user, self.doc))

    async def test_delayed_correct_projection_does_not_suppress_later_wrong_observation(self):
        m = self.memory
        q = question("wrong-question:original:0")
        await m.commit_learning_memory(self.user, report("original", wrong=True), self.doc)
        with patch.object(m, "_now_iso", return_value="2026-12-06T09:00:00"):
            await m.append_session_brief(self.user, {
                "session_id": "early-correct", "document_id": self.doc,
                "date": "2026-12-06", "correct_rate": 1.0,
            })
        wrong = report("later-wrong", wrong=True)
        with patch.object(m, "_now_iso", return_value="2026-12-06T10:00:00"):
            await m.write_episodic_memory(self.user, wrong, self.doc, [q])
        with patch.object(m, "_now_iso", return_value="2026-12-06T11:00:00"):
            await m.resolve_error(self.user, "original:0", "early-correct")
            await m.update_semantic_memory(self.user, wrong, self.doc)
        self.assertIn("chain rule", await m.get_weak_points(self.user, self.doc))

    async def test_legacy_inference_is_not_claimed_as_a_user_declaration(self):
        from services.memory_context import build_profile_card

        m = self.memory
        await m.update_preferences(self.user, {"preferred_difficulty": "hard"})
        card = await build_profile_card(self.user, self.doc)
        self.assertIn("来源未标注", card)

    async def test_legacy_retained_gaps_cannot_be_replaced_by_conflicting_replay(self):
        m = self.memory
        await m.append_session_brief(self.user, {
            "session_id": "legacy-gaps", "document_id": self.doc,
            "correct_rate": 0.0, "total_questions": 1, "knowledge_gaps": ["chain rule"],
        })
        with self.assertRaises(ValueError):
            await m.commit_learning_memory(
                self.user, report("legacy-gaps", wrong=True, point="unrelated"), self.doc,
            )
        self.assertEqual(await m.get_weak_points(self.user, self.doc), [])

    async def test_legacy_history_replay_ledger_is_separate_from_resolvable_sources(self):
        m = self.memory
        value = report("legacy")
        await m.consolidate_session_extras(
            self.user, value, self.doc, history=[{"score": 1.0}, {"score": 1.0}],
        )
        signal = (await m.get_preferences(self.user))["learning_signals"][self.doc]
        self.assertEqual(signal["source_session_ids"], [])
        self.assertEqual(signal["_applied_session_ids"], ["legacy"])
        self.assertEqual(signal["evidence_kind"], "legacy_history")

    async def test_replay_repairs_card_after_optional_projection_write_failure(self):
        m = self.memory
        original = m.update_preferences

        async def failing_card(user, patch_value):
            if "profile_card" in patch_value:
                raise RuntimeError("card write failed")
            await original(user, patch_value)

        with patch.object(m, "update_preferences", side_effect=failing_card):
            await m.commit_learning_memory(self.user, report("card"), self.doc,
                                           questions=[question()])
        self.assertNotIn("profile_card", await m.get_preferences(self.user))
        await m.commit_learning_memory(self.user, report("card"), self.doc,
                                       questions=[question()])
        self.assertIn("profile_card", await m.get_preferences(self.user))

    async def test_optional_inference_failure_does_not_lose_core_learning_result(self):
        m = self.memory
        published = []
        with patch.object(m, "consolidate_session_extras",
                          AsyncMock(side_effect=RuntimeError("inference failed"))):
            await m.commit_learning_memory(
                self.user, report("core"), self.doc,
                on_core_written=lambda: published.append(True),
            )
        self.assertEqual(published, [True])
        self.assertEqual(await m.get_mastery(self.user, self.doc), 1.0)

    async def test_legacy_points_remain_readable_and_duplicate_input_counts_once(self):
        m = self.memory
        await m.write_bank_state(self.user, "weak_points", {"points": [{
            "point": "chain rule", "ts": "2026-11-01", "document_id": self.doc,
        }]})
        await m.append_weak_points(self.user, [" chain rule ", "chain rule"], self.doc)
        points = (await m.read_bank_state(self.user, "weak_points"))["points"]
        self.assertEqual(len(points), 1)
        self.assertEqual(points[0]["occurrences"], 2)
        self.assertEqual(points[0]["first_seen"], "2026-11-01")

    async def test_archive_retains_immutable_document_sources(self):
        m = self.memory
        for index in range(14):
            await m.write_episodic_memory(
                self.user, report(f"s-{index}", wrong=index % 2 == 0),
                self.doc if index % 2 == 0 else "biology.md",
            )
            await m.maybe_archive_session_briefs(self.user)
        sources = await m.get_session_briefs(self.user, self.doc)
        self.assertEqual(len(sources), 7)
        self.assertTrue(all(s["document_id"] == self.doc for s in sources))
        self.assertEqual(await m.get_user_session_count(self.user, self.doc), 7)
        archive = next(s for s in await m.get_user_sessions(self.user)
                       if s.get("type") == "archive")
        self.assertEqual(archive["source_bank"], "session_sources")
        self.assertEqual(archive["source_session_ids"], archive["session_ids"])
        await m.write_episodic_memory(self.user, report("s-0", wrong=False), self.doc)
        retained = next(s for s in await m.get_session_briefs(self.user)
                        if s["session_id"] == "s-0")
        self.assertEqual(retained["correct_rate"], 0.0)
        self.assertEqual(await m.get_user_session_count(self.user), 14)

    async def test_legacy_raw_sources_are_preserved_before_archiving(self):
        m = self.memory
        ns = ("users", self.user, "session_briefs")
        for index in range(11):
            m.store.put(ns, f"legacy-{index}", {
                "session_id": f"legacy-{index}", "document_id": self.doc,
                "date": f"2026-11-{index+1:02d}", "correct_rate": 0.5,
                "knowledge_gaps": [f"gap-{index}"],
            })
        await m.maybe_archive_session_briefs(self.user)
        self.assertEqual(len(await m.get_session_briefs(self.user, self.doc)), 11)

    async def test_archive_source_references_use_session_identity_not_legacy_store_key(self):
        m = self.memory
        for index in range(11):
            m.store.put(("users", self.user, "session_briefs"), f"old-key-{index}", {
                "session_id": f"session-{index}", "document_id": self.doc,
                "date": "2026-11-01", "correct_rate": 1.0,
            })
        await m.maybe_archive_session_briefs(self.user)
        archive = next(s for s in await m.get_user_sessions(self.user)
                       if s.get("type") == "archive")
        for source_id in archive["source_session_ids"]:
            source = m.store.get(("users", self.user, "session_sources"), source_id)
            self.assertIsNotNone(source)
            self.assertEqual(source.value["session_id"], source_id)

    async def test_source_survives_a_crash_before_working_brief_write(self):
        m = self.memory
        original_put = m.store.put

        def interrupted_put(store, ns, key, value, **kwargs):
            if ns[-1] == "session_briefs":
                raise RuntimeError("working projection unavailable")
            return original_put(ns, key, value, **kwargs)

        with patch.object(type(m.store), "put", new=interrupted_put):
            with self.assertRaises(RuntimeError):
                await m.write_episodic_memory(self.user, report("crash", wrong=True), self.doc)
        await m.write_episodic_memory(self.user, report("crash", wrong=False), self.doc)
        retained = (await m.get_session_briefs(self.user, self.doc))[0]
        self.assertEqual(retained["correct_rate"], 0.0)
        self.assertEqual((await m.get_user_sessions(self.user))[0]["correct_rate"], 0.0)

    async def test_default_commit_builds_scoped_signals_without_rewriting_settings(self):
        m = self.memory
        await m.update_preferences(self.user, {"preferred_difficulty": "easy"})
        for sid in ("high-1", "high-2"):
            await m.commit_learning_memory(self.user, report(sid), self.doc,
                                           questions=[question()])
        before = await m.get_preferences(self.user)
        signals = before["learning_signals"][self.doc]
        self.assertEqual(before["preferred_difficulty"], "easy")
        self.assertEqual(signals["recommended_difficulty"], "hard")
        self.assertEqual(signals["strongest_type"], "choice")
        self.assertEqual(signals["type_perf"]["choice"]["n"], 2)
        self.assertEqual(signals["source_session_ids"], ["high-1", "high-2"])
        self.assertEqual(signals["kind"], "inferred")
        await m.commit_learning_memory(self.user, report("high-2"), self.doc,
                                       questions=[question()])
        self.assertEqual((await m.get_preferences(self.user))["learning_signals"],
                         before["learning_signals"])
        await m.commit_learning_memory(self.user, report("bio", wrong=True), "biology.md")
        signals = (await m.get_preferences(self.user))["learning_signals"]
        self.assertEqual(signals[self.doc], before["learning_signals"][self.doc])
        self.assertEqual(signals["biology.md"]["source_session_ids"], ["bio"])

    async def test_snapshot_roundtrip_retains_source_provenance(self):
        from langgraph.store.memory import InMemoryStore
        from services.memory_persist import load_snapshot, save_snapshot

        m = self.memory
        await m.commit_learning_memory(self.user, report("persisted", wrong=True), self.doc)
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "snapshot.json")
            self.assertTrue(save_snapshot(path))
            with patch.object(m, "store", InMemoryStore()):
                self.assertGreater(load_snapshot(path), 0)
                source = (await m.get_session_briefs(self.user, self.doc))[0]
                self.assertEqual(source["session_id"], "persisted")
                point = (await m.read_bank_state(self.user, "weak_points"))["points"][0]
                self.assertEqual(point["source_session_ids"], ["persisted"])
