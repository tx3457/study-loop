from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from routers.learning_knowledge import router
from services.auth import require_user_id
from services.learning_knowledge import KnowledgeConflictError, KnowledgeNotFoundError


class LearningKnowledgeApiTest(unittest.TestCase):
    def setUp(self) -> None:
        app = FastAPI()
        app.include_router(router)
        app.dependency_overrides[require_user_id] = lambda: "owner-a"
        self.client = TestClient(app)

    def test_overview_uses_authenticated_owner_and_returns_bounded_public_fields(self):
        response = {
            "revision": 3,
            "document_id": "doc-a",
            "goals": [],
            "goal_progress": None,
            "recent_evidence": [
                {
                    "evidence_id": "ev-1",
                    "document_id": "doc-a",
                    "business_date": "2026-12-25",
                    "question_index": 2,
                    "attribution_status": "verified",
                    "hint_status": "unknown",
                }
            ],
            "inferences": [],
            "prerequisites": [],
            "prerequisite_suggestions": [],
            "mappings": [],
            "teaching_reviews": [],
            "personalization_paused": False,
        }
        with patch(
            "routers.learning_knowledge.learning_knowledge_service.overview",
            AsyncMock(return_value=response),
        ) as overview, patch("routers.learning_knowledge.ensure_document_available", AsyncMock()):
            got = self.client.get("/learning/knowledge?document_id=doc-a&limit=5")
        self.assertEqual(got.status_code, 200)
        self.assertEqual(got.json(), response)
        overview.assert_awaited_once_with(
            "owner-a",
            document_id="doc-a",
            goal_id=None,
            scope_version=None,
            limit=5,
            include_inactive=False,
        )

    def test_mutation_requires_expected_revision_and_maps_cycle_to_conflict(self):
        payload = {
            "expected_revision": 2,
            "document_id": "doc-a",
            "prerequisite": {"concept_id": "c-a", "label": "A"},
            "dependent": {"concept_id": "c-b", "label": "B"},
            "status": "confirmed",
            "source_evidence_ids": ["ev-1"],
        }
        with patch(
            "routers.learning_knowledge.learning_knowledge_service.add_prerequisite",
            AsyncMock(side_effect=KnowledgeConflictError("cycle_detected", "关系会形成环路", current_revision=2)),
        ), patch("routers.learning_knowledge.ensure_document_available", AsyncMock()):
            got = self.client.post("/learning/knowledge/prerequisites", json=payload)
        self.assertEqual(got.status_code, 409)
        self.assertEqual(got.json()["detail"]["code"], "cycle_detected")
        self.assertEqual(got.json()["detail"]["current_revision"], 2)

    def test_cross_owner_resources_are_hidden_as_not_found(self):
        with patch(
            "routers.learning_knowledge.learning_knowledge_service.remove_mapping",
            AsyncMock(side_effect=KnowledgeNotFoundError("mapping_not_found", "not found")),
        ):
            got = self.client.delete("/learning/knowledge/mappings/map-secret?expected_revision=0")
        self.assertEqual(got.status_code, 404)
        self.assertNotIn("owner", got.text.lower())

    def test_concept_candidates_are_owner_scoped_and_document_verified(self):
        items = [{
            "concept_id": "c-dp",
            "label": "动态规划",
            "document_id": "doc-a",
            "source_kind": "verified_evidence",
        }]
        with patch(
            "routers.learning_knowledge.learning_knowledge_service.list_concepts",
            AsyncMock(return_value=items),
        ) as list_concepts, patch(
            "routers.learning_knowledge.ensure_document_available", AsyncMock()
        ):
            got = self.client.get("/learning/knowledge/concepts?document_id=doc-a")
        self.assertEqual(got.status_code, 200)
        self.assertEqual(got.json(), {"items": items})
        list_concepts.assert_awaited_once_with("owner-a", document_id="doc-a", limit=100)

    def test_goal_only_overview_verifies_document_derived_from_owned_scope_before_query(self):
        response = {
            "revision": 0,
            "document_id": "doc-a",
            "goals": [],
            "goal_progress": None,
            "recent_evidence": [],
            "inferences": [],
            "prerequisites": [],
            "prerequisite_suggestions": [],
            "mappings": [],
            "teaching_reviews": [],
            "personalization_paused": False,
        }
        with patch(
            "routers.learning_knowledge.learning_knowledge_service.get_goal_scope",
            AsyncMock(return_value={"document_id": "doc-a"}),
        ), patch(
            "routers.learning_knowledge.ensure_document_available", AsyncMock()
        ) as owned, patch(
            "routers.learning_knowledge.learning_knowledge_service.overview",
            AsyncMock(return_value=response),
        ):
            got = self.client.get("/learning/knowledge?goal_id=goal-1")
        self.assertEqual(got.status_code, 200)
        owned.assert_awaited_once_with("doc-a", owner_id="owner-a")

    def test_evidence_attribution_dispute_uses_authenticated_owner_and_revision(self):
        result = {
            "revision": 4,
            "item": {
                "evidence_id": "qe_1", "document_id": "doc-a",
                "disputed": True, "history_count": 1,
            },
        }
        with patch(
            "routers.learning_knowledge.ensure_document_available", AsyncMock()
        ), patch(
            "routers.learning_knowledge.learning_knowledge_service.set_evidence_attribution_dispute",
            AsyncMock(return_value=result),
        ) as setter:
            got = self.client.post(
                "/learning/knowledge/evidence/qe_1/attribution",
                json={"document_id": "doc-a", "expected_revision": 3, "disputed": True},
            )
        self.assertEqual(got.status_code, 200)
        self.assertEqual(got.json(), result)
        setter.assert_awaited_once_with(
            "owner-a", document_id="doc-a", evidence_id="qe_1",
            disputed=True, expected_revision=3,
        )
