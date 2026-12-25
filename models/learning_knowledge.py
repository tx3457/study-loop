"""Public contracts for the correctable long-term learning knowledge model."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ConceptRef(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    concept_id: str = Field(min_length=1, max_length=128)
    label: str = Field(min_length=1, max_length=200)


class DocumentConceptRef(ConceptRef):
    document_id: str = Field(min_length=1, max_length=512)


class RevisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    expected_revision: int = Field(ge=0)


class GoalScopeCreate(RevisionRequest):
    goal_id: str = Field(min_length=1, max_length=128)
    document_id: str = Field(min_length=1, max_length=512)
    concepts: list[ConceptRef] = Field(min_length=1, max_length=100)

    @field_validator("concepts")
    @classmethod
    def unique_concepts(cls, value: list[ConceptRef]) -> list[ConceptRef]:
        if len({item.concept_id for item in value}) != len(value):
            raise ValueError("concept_id must be unique within a goal scope")
        return value


class GoalScopeUpdate(RevisionRequest):
    concepts: list[ConceptRef] = Field(min_length=1, max_length=100)

    @field_validator("concepts")
    @classmethod
    def unique_concepts(cls, value: list[ConceptRef]) -> list[ConceptRef]:
        return GoalScopeCreate.unique_concepts(value)


class PrerequisiteCreate(RevisionRequest):
    document_id: str = Field(min_length=1, max_length=512)
    prerequisite: ConceptRef
    dependent: ConceptRef
    status: Literal["candidate", "confirmed"] = "candidate"
    source_evidence_ids: list[str] = Field(default_factory=list, max_length=20)

    @model_validator(mode="after")
    def distinct_concepts(self):
        if self.prerequisite.concept_id == self.dependent.concept_id:
            raise ValueError("a concept cannot be its own prerequisite")
        return self


class MappingCreate(RevisionRequest):
    left: DocumentConceptRef
    right: DocumentConceptRef

    @model_validator(mode="after")
    def cross_document_only(self):
        if self.left.document_id == self.right.document_id:
            raise ValueError("cross-document mappings require two different documents")
        return self


class InferenceCreate(RevisionRequest):
    document_id: str = Field(min_length=1, max_length=512)
    concept_id: str = Field(min_length=1, max_length=128)
    label: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=500)
    evidence_ids: list[str] = Field(min_length=2, max_length=20)

    @field_validator("evidence_ids")
    @classmethod
    def unique_evidence(cls, value: list[str]) -> list[str]:
        if any(not item.strip() or len(item) > 256 for item in value):
            raise ValueError("invalid evidence_id")
        if len(set(value)) != len(value):
            raise ValueError("evidence_ids must be unique")
        return value


class SuggestionCreate(RevisionRequest):
    document_id: str = Field(min_length=1, max_length=512)
    concept: ConceptRef
    based_on_evidence_id: str = Field(min_length=1, max_length=256)


class SuggestionDecision(RevisionRequest):
    decision: Literal["continue", "accept", "dismiss"]


class EvidenceAttributionRequest(RevisionRequest):
    document_id: str = Field(min_length=1, max_length=512)
    disputed: bool
