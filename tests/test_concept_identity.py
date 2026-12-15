"""Stage G tests: stable concept identity, reversible merge/split, zero false merges, and dual-read compatibility."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langgraph.store.memory import InMemoryStore

import services.concept_identity as ci
import services.memory as memory
import services.memory_persist as memory_persist


def _obs(
    obs_id: str,
    *,
    document_id: str,
    point: str,
    passed: bool,
    observed_at: str,
    session_id: str,
    question_index: int = 0,
    resolved: bool = False,
) -> dict:
    return {
        "observation_id": obs_id,
        "document_id": document_id,
        "point": point,
        "passed": passed,
        "quality": 4 if passed else 1,
        "observed_at": observed_at,
        "review_date": observed_at[:10],
        "session_id": session_id,
        "min_question_index": question_index,
        "resolved": resolved,
    }


class TestConceptIdentityG(unittest.IsolatedAsyncioTestCase):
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

    def test_light_normalization_preserves_case_math_and_languages_with_zero_false_merges_on_benchmark(self):
        # Light whitespace normalization only
        self.assertEqual(ci.light_normalize_text("  动态   规划 \t "), "动态 规划")
        # Must NOT blindly fold case, math notation, or language names!
        self.assertNotEqual(ci.light_normalize_text("O(N)"), ci.light_normalize_text("O(n)"))
        self.assertNotEqual(ci.light_normalize_text("C++"), ci.light_normalize_text("C"))
        self.assertNotEqual(ci.light_normalize_text("x^2"), ci.light_normalize_text("x2"))

        # Fixed benchmark pairs that MUST NOT auto-merge (0 false merges!)
        empty_state = ci.empty_concept_state()
        non_merge_pairs = [
            # (doc_a, text_a, stem_a, doc_b, text_b, stem_b)
            # 1. Unconfirmed DP vs 动态规划 stays separate until explicitly confirmed
            ("algo.pdf", "DP", None, "algo.pdf", "动态规划", None),
            # 2. Homonyms in different domains/documents
            ("theory.pdf", "归约", None, "distributed.pdf", "归约", None),
            # 3. Cross-document identical concept name must NEVER auto-merge
            ("algo_v1.pdf", "动态规划", None, "algo_v2.pdf", "动态规划", None),
            # 4. Same 40-char stem prefix from different questions (stem fallback)
            (
                "algo.pdf",
                "请详细分析下面这个经典图论最短路径算法在稀疏图与稠密图上的时间复杂度差异以及适用场景并说明理由"[:40],
                "请详细分析下面这个经典图论最短路径算法在稀疏图与稠密图上的时间复杂度差异以及适用场景并说明理由：Dijkstra 算法",
                "algo.pdf",
                "请详细分析下面这个经典图论最短路径算法在稀疏图与稠密图上的时间复杂度差异以及适用场景并说明理由"[:40],
                "请详细分析下面这个经典图论最短路径算法在稀疏图与稠密图上的时间复杂度差异以及适用场景并说明理由：Bellman-Ford 算法",
            ),
            # 5. Case-sensitive complexity / language tokens
            ("algo.pdf", "O(N)", None, "algo.pdf", "O(n)", None),
            ("lang.pdf", "C", None, "lang.pdf", "C++", None),
        ]
        false_merges = 0
        for doc_a, text_a, stem_a, doc_b, text_b, stem_b in non_merge_pairs:
            res_a = ci.resolve_concept_identity(
                empty_state,
                subject="u1",
                document_id=doc_a,
                raw_text=text_a,
                stem_text=stem_a,
                graph_candidates=["动态规划"] if text_a == "DP" else None,
            )
            res_b = ci.resolve_concept_identity(
                empty_state,
                subject="u1",
                document_id=doc_b,
                raw_text=text_b,
                stem_text=stem_b,
            )
            if (
                res_a["concept_id"] is not None
                and res_b["concept_id"] is not None
                and res_a["concept_id"] == res_b["concept_id"]
            ):
                false_merges += 1
        self.assertEqual(false_merges, 0)

    async def test_resolution_priority_trusted_binding_over_confirmed_alias_over_exact_text(self):
        reg = await ci.register_confirmed_alias(
            "u1",
            document_id="algo.pdf",
            canonical_name="动态规划",
            alias_text="DP",
        )
        dp_cid = reg["concept_id"]
        # Register a second distinct concept for trusted_concept_id priority check
        reg2 = await ci.register_confirmed_alias(
            "u1",
            document_id="algo.pdf",
            canonical_name="贪心算法",
            alias_text="Greedy",
        )
        greedy_cid = reg2["concept_id"]

        state = await ci.get_concept_identity_state("u1")
        # 1. Confirmed alias resolves "DP" -> 动态规划's concept_id
        r_alias = ci.resolve_concept_identity(
            state, subject="u1", document_id="algo.pdf", raw_text="  DP  "
        )
        self.assertEqual(r_alias["concept_id"], dp_cid)
        self.assertEqual(r_alias["canonical_name"], "动态规划")
        self.assertEqual(r_alias["match_source"], "confirmed_alias")

        # 2. Trusted question concept_id takes highest priority over text/alias
        r_trusted = ci.resolve_concept_identity(
            state,
            subject="u1",
            document_id="algo.pdf",
            raw_text="DP",
            trusted_concept_id=greedy_cid,
        )
        self.assertEqual(r_trusted["concept_id"], greedy_cid)
        self.assertEqual(r_trusted["match_source"], "trusted_question")

        # 3. Cross-document isolation: "DP" in another doc MUST NOT match algo.pdf's alias!
        r_other_doc = ci.resolve_concept_identity(
            state, subject="u1", document_id="other.pdf", raw_text="DP"
        )
        self.assertNotEqual(r_other_doc["concept_id"], dp_cid)

    async def test_lossless_merge_and_split_roundtrip_with_dedup_and_conservative_ignore(self):
        # Register two concepts in same document: "动态规划" and "DP"
        c_target = await ci.register_confirmed_alias(
            "u1", document_id="algo.pdf", canonical_name="动态规划", alias_text="动态规划"
        )
        c_source = await ci.register_confirmed_alias(
            "u1", document_id="algo.pdf", canonical_name="DP", alias_text="DP"
        )
        # Raw immutable observations (including one duplicate observation_id!)
        observations = [
            _obs("obs-1", document_id="algo.pdf", point="动态规划", passed=False, observed_at="2026-12-01T10:00:00Z", session_id="s1"),
            _obs("obs-1", document_id="algo.pdf", point="动态规划", passed=False, observed_at="2026-12-01T10:00:00Z", session_id="s1"),
            _obs("obs-2", document_id="algo.pdf", point="DP", passed=False, observed_at="2026-12-02T10:00:00Z", session_id="s2"),
            _obs("obs-3", document_id="algo.pdf", point="DP", passed=True, observed_at="2026-12-03T10:00:00Z", session_id="s3", resolved=True),
        ]

        # Snapshot pre-merge views for lossless roundtrip verification
        state_before = await ci.get_concept_identity_state("u1")
        pre_target_view = ci.recompute_concept_metrics(
            state_before, concept_id=c_target["concept_id"], observations=observations
        )
        pre_source_view = ci.recompute_concept_metrics(
            state_before, concept_id=c_source["concept_id"], observations=observations
        )
        self.assertEqual(pre_target_view["occurrences"], 1)  # obs-1 deduplicated!
        self.assertEqual(pre_source_view["occurrences"], 2)  # obs-2 + obs-3

        # Merge DP -> 动态规划 while DP is ignored in Stage F -> conservative ignore inherited!
        merged = await ci.merge_concepts(
            "u1",
            document_id="algo.pdf",
            target_concept_id=c_target["concept_id"],
            source_concept_id=c_source["concept_id"],
            observations=observations,
            ignored_points={("algo.pdf", "DP")},
        )
        self.assertTrue(merged["effective_ignored"])
        self.assertEqual(merged["metrics"]["occurrences"], 3)  # obs-1 + obs-2 + obs-3 (deduped)
        self.assertEqual(merged["metrics"]["unresolved_count"], 2)  # obs-1 + obs-2
        self.assertIsNotNone(merged["metrics"]["schedule"])
        merge_id = merged["merge_id"]

        # Lossless split reverses merge and restores exact pre-merge occurrences & schedules!
        split_out = await ci.split_concept(
            "u1",
            document_id="algo.pdf",
            merge_id=merge_id,
            observations=observations,
        )
        self.assertEqual(split_out["target_metrics"]["occurrences"], pre_target_view["occurrences"])
        self.assertEqual(split_out["target_metrics"]["schedule"], pre_target_view["schedule"])
        self.assertEqual(split_out["restored_metrics"]["occurrences"], pre_source_view["occurrences"])
        self.assertEqual(split_out["restored_metrics"]["schedule"], pre_source_view["schedule"])

    async def test_blocks_cross_document_merge_and_missing_observation_evidence_and_preserves_legacy_dual_read(self):
        c1 = await ci.register_confirmed_alias(
            "u1", document_id="doc1.pdf", canonical_name="动态规划", alias_text="动态规划"
        )
        c2 = await ci.register_confirmed_alias(
            "u1", document_id="doc2.pdf", canonical_name="动态规划", alias_text="动态规划"
        )
        with self.assertRaises(ci.ConceptIdentityError) as cross_err:
            await ci.merge_concepts(
                "u1",
                document_id="doc1.pdf",
                target_concept_id=c1["concept_id"],
                source_concept_id=c2["concept_id"],
                observations=[_obs("o1", document_id="doc1.pdf", point="动态规划", passed=False, observed_at="2026-12-01T00:00:00Z", session_id="s1")],
            )
        self.assertEqual(cross_err.exception.code, "cross_document_merge_forbidden")

        # Missing observation_id blocks auto-merge!
        c3 = await ci.register_confirmed_alias(
            "u1", document_id="doc1.pdf", canonical_name="DP", alias_text="DP"
        )
        with self.assertRaises(ci.ConceptIdentityError) as ev_err:
            await ci.merge_concepts(
                "u1",
                document_id="doc1.pdf",
                target_concept_id=c1["concept_id"],
                source_concept_id=c3["concept_id"],
                observations=[{"document_id": "doc1.pdf", "point": "DP", "passed": False}],
            )
        self.assertEqual(ev_err.exception.code, "insufficient_observation_evidence")

        # Dual-read with NO mappings preserves legacy text-only weak points verbatim
        legacy_records = [
            {"point": "旧记录A", "document_id": "legacy.pdf", "occurrences": 2},
            {"point": "旧记录B", "document_id": "legacy.pdf", "occurrences": 1},
        ]
        view = ci.dual_read_weak_points(
            ci.empty_concept_state(),
            subject="u1",
            document_id="legacy.pdf",
            records=legacy_records,
        )
        self.assertEqual([item["display_name"] for item in view], ["旧记录A", "旧记录B"])
        self.assertEqual([item["occurrences"] for item in view], [2, 1])


if __name__ == "__main__":
    unittest.main()
