import hashlib
import json
import re
import unicodedata
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    field_validator,
    model_serializer,
    model_validator,
)

from models.grader import GradingReport, QuestionGrade
from models.quiz import Question
from models.report import LearningReport


_LEARNING_EVIDENCE_SPACE_RE = re.compile(r"\s+")
_LEARNING_EVIDENCE_OPTION_PREFIX_RE = re.compile(
    r"^\s*(?:\(?[A-Za-z0-9]+\)[.)、:：]?|[A-Za-z0-9]+[.)、:：])\s*"
)


def _normalize_learning_question_text(value: str) -> str:
    return _LEARNING_EVIDENCE_SPACE_RE.sub(
        " ", unicodedata.normalize("NFKC", value).strip()
    )


def compute_learning_question_fingerprint(
    document_id: str,
    question: Question,
    *,
    document_version: str | None = None,
) -> str:
    """Identify the public question form while ignoring presentation-only drift."""
    normalized_options = []
    for option in question.options or []:
        normalized = _normalize_learning_question_text(option)
        normalized = _LEARNING_EVIDENCE_OPTION_PREFIX_RE.sub("", normalized, count=1)
        normalized_options.append(normalized)
    payload = {
        "document_id": document_id,
        "question": _normalize_learning_question_text(question.question),
        "options": sorted(normalized_options),
        "type": question.type,
    }
    if document_version is not None:
        payload["document_version"] = document_version
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _legacy_learning_question_fingerprint(
    document_id: str,
    question: Question,
) -> str:
    canonical = json.dumps(
        {
            "document_id": document_id,
            "question": question.question,
            "options": question.options,
            "type": question.type,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class QuestionProvenanceEntry(BaseModel):
    """Server-verified per-question attribution for SRS review and wrong-question resolution."""

    model_config = ConfigDict(extra="forbid")

    question_index: int = Field(ge=0)
    kind: Literal["wrong_question", "concept_target", "variant_review"]
    source_error_id: str | None = Field(default=None, min_length=1, max_length=256)
    target_point: str | None = Field(default=None, min_length=1, max_length=512)
    variant_question_sha256: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    variant_evidence_sha256: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    variant_source_excerpt: str | None = Field(default=None, min_length=1, max_length=4000)

    @model_validator(mode="after")
    def validate_entry(self):
        if self.kind == "wrong_question":
            if not self.source_error_id or not self.source_error_id.strip():
                raise ValueError("wrong_question provenance requires source_error_id")
            if self.target_point is not None and not self.target_point.strip():
                raise ValueError("target_point must not be blank when supplied")
        elif self.kind == "concept_target":
            if not self.target_point or not self.target_point.strip():
                raise ValueError("concept_target provenance requires target_point")
            if self.source_error_id is not None:
                raise ValueError("concept_target provenance must not carry source_error_id")
        elif self.kind == "variant_review":
            if not self.source_error_id or not self.source_error_id.strip():
                raise ValueError("variant_review provenance requires source_error_id")
            if not self.target_point or not self.target_point.strip():
                raise ValueError("variant_review provenance requires target_point")
            attestation = (
                self.variant_question_sha256,
                self.variant_evidence_sha256,
                self.variant_source_excerpt,
            )
            if any(value is not None for value in attestation) and not all(
                value is not None for value in attestation
            ):
                raise ValueError("variant review attestation must be complete")
        if self.kind != "variant_review" and any(
            value is not None
            for value in (
                self.variant_question_sha256,
                self.variant_evidence_sha256,
                self.variant_source_excerpt,
            )
        ):
            raise ValueError("only variant_review provenance may carry attestation")
        return self


def compute_variant_question_sha256(question: Question) -> str:
    """Bind durable variant provenance to the exact server-held question."""
    canonical = json.dumps(
        question.model_dump(mode="json"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_variant_evidence_sha256(
    *,
    target_point: str,
    question: Question,
    source_excerpt: str,
) -> str:
    """Bind the accepted target, answer, explanation, and selected source excerpt."""
    canonical = json.dumps(
        {
            "target_point": " ".join(target_point.split()),
            "question_sha256": compute_variant_question_sha256(question),
            "source_excerpt": " ".join(source_excerpt.split()),
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def variant_attestation_matches(
    entry: QuestionProvenanceEntry,
    question: Question,
) -> bool:
    """Return whether a legacy-compatible provenance entry carries valid strong evidence."""
    if (
        entry.kind != "variant_review"
        or not entry.target_point
        or not entry.variant_question_sha256
        or not entry.variant_evidence_sha256
        or not entry.variant_source_excerpt
    ):
        return False
    return (
        entry.variant_question_sha256 == compute_variant_question_sha256(question)
        and entry.variant_evidence_sha256
        == compute_variant_evidence_sha256(
            target_point=entry.target_point,
            question=question,
            source_excerpt=entry.variant_source_excerpt,
        )
    )


def compute_question_provenance_sha256(
    *,
    version: int,
    subject: str,
    document_id: str,
    origin: Literal["standard", "wrong_question"],
    entries: list[QuestionProvenanceEntry],
) -> str:
    canonical = json.dumps(
        {
            "version": version,
            "subject": subject,
            "document_id": document_id,
            "origin": origin,
            "entries": [
                {
                    key: value
                    for key, value in entry.model_dump(mode="json").items()
                    if value is not None
                    or key not in {
                        "variant_question_sha256",
                        "variant_evidence_sha256",
                        "variant_source_excerpt",
                    }
                }
                for entry in sorted(entries, key=lambda item: item.question_index)
            ],
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class QuestionProvenanceSidecar(BaseModel):
    """Optional versioned server-side provenance table stored alongside QuizSessionAggregate.

    Kept outside ``Question`` so legacy ``questions_sha256`` digests remain stable.
    """

    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    subject: str = Field(min_length=1, max_length=128)
    document_id: str = Field(min_length=1, max_length=512)
    origin: Literal["standard", "wrong_question"]
    entries: list[QuestionProvenanceEntry] = Field(default_factory=list)
    provenance_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @classmethod
    def build(
        cls,
        *,
        subject: str,
        document_id: str,
        origin: Literal["standard", "wrong_question"],
        entries: list[QuestionProvenanceEntry],
    ) -> "QuestionProvenanceSidecar":
        ordered = sorted(entries, key=lambda item: item.question_index)
        digest = compute_question_provenance_sha256(
            version=1,
            subject=subject,
            document_id=document_id,
            origin=origin,
            entries=ordered,
        )
        return cls(
            version=1,
            subject=subject,
            document_id=document_id,
            origin=origin,
            entries=ordered,
            provenance_sha256=digest,
        )

    @model_validator(mode="after")
    def validate_sidecar(self):
        if not self.subject.strip() or not self.document_id.strip():
            raise ValueError("provenance subject and document_id must not be blank")
        seen_indices: set[int] = set()
        for entry in self.entries:
            if entry.question_index in seen_indices:
                raise ValueError("duplicate question_index in question_provenance")
            seen_indices.add(entry.question_index)
            if self.origin == "standard" and entry.kind in {
                "wrong_question",
                "variant_review",
            }:
                raise ValueError("standard quiz provenance cannot claim review-backed entries")
            if self.origin == "wrong_question" and entry.kind not in {
                "wrong_question",
                "variant_review",
            }:
                raise ValueError(
                    "wrong_question provenance only permits review-backed entries"
                )
        expected = compute_question_provenance_sha256(
            version=self.version,
            subject=self.subject,
            document_id=self.document_id,
            origin=self.origin,
            entries=self.entries,
        )
        if self.provenance_sha256 != expected:
            raise ValueError("question_provenance digest mismatch")
        return self


class LearningPathQuizSource(BaseModel):
    """Immutable binding between a Web Quiz and one Learning Path stage."""

    learning_path_id: str = Field(pattern=r"^lp_[0-9a-f]{32}$")
    stage_id: int = Field(ge=1, le=12, strict=True)


class LearningPathCompletion(BaseModel):
    """Durable acknowledgment that a bound Quiz advanced path progress."""

    learning_path_id: str = Field(pattern=r"^lp_[0-9a-f]{32}$")
    stage_id: int = Field(ge=1, le=12, strict=True)
    completed_through: int = Field(ge=1, le=12, strict=True)
    revision: int = Field(ge=2, le=13, strict=True)

    @model_validator(mode="after")
    def validate_completion(self):
        if self.completed_through < self.stage_id:
            raise ValueError("completion cannot precede its bound stage")
        if self.revision != self.completed_through + 1:
            raise ValueError("completion revision is inconsistent")
        return self


class SessionStartRequest(BaseModel):
    document_id: str = Field(min_length=1, max_length=512)
    description: str = Field(max_length=4000)
    count: int = Field(default=5, ge=1, le=10)
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    type: Literal["choice", "true_false", "short_answer"] = "choice"
    difficulty_explicit: bool | None = None
    type_explicit: bool | None = None
    user_id: str = Field(default="default_user", min_length=1, max_length=128)
    learning_path_source: LearningPathQuizSource | None = None

    _legacy_omitted_explicit_fields: tuple[str, ...] = PrivateAttr(default=())

    @field_validator("document_id", "user_id")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("value must not be blank")
        return value

    @field_validator("description")
    @classmethod
    def normalize_description(cls, value: str) -> str:
        return value.strip()

    @model_validator(mode="after")
    def normalize_explicit_selection(self):
        omitted_flags: list[str] = []
        if self.difficulty_explicit is None:
            omitted_flags.append("difficulty_explicit")
        if self.type_explicit is None:
            omitted_flags.append("type_explicit")
        self._legacy_omitted_explicit_fields = tuple(omitted_flags)
        difficulty_explicit, type_explicit = self.resolved_explicit_selection()
        object.__setattr__(self, "difficulty_explicit", difficulty_explicit)
        object.__setattr__(self, "type_explicit", type_explicit)
        return self

    def resolved_explicit_selection(self) -> tuple[bool, bool]:
        """Return ``(difficulty_explicit, type_explicit)`` using one shared rule."""
        difficulty_explicit = (
            self.difficulty_explicit
            if self.difficulty_explicit is not None
            else ("difficulty" in self.model_fields_set)
        )
        type_explicit = (
            self.type_explicit
            if self.type_explicit is not None
            else ("type" in self.model_fields_set)
        )
        return bool(difficulty_explicit), bool(type_explicit)

    def normalized_start_intent(self) -> dict[str, object]:
        """Normalized quiz-start intent shared by fingerprinting and generation.

        Always encodes resolved boolean ``difficulty_explicit`` and
        ``type_explicit`` so omitting ``difficulty``/``type`` stays distinct
        from explicitly passing ``medium``/``choice`` without relying on
        post-default ``model_fields_set``.
        """
        difficulty_explicit, type_explicit = self.resolved_explicit_selection()
        payload = self.model_dump(mode="json", exclude_none=True)
        payload["difficulty_explicit"] = difficulty_explicit
        payload["type_explicit"] = type_explicit
        return payload

    def legacy_start_request_payload(self) -> dict[str, object] | None:
        """Pre-normalization hash payload for legacy receipts without explicit flags.

        Pre-normalization receipts stored only the SHA-256 digest of the
        default-filled request body with ``None`` explicit flags excluded.
        Because that one-way digest cannot be inverted to recover whether a
        historical caller omitted ``difficulty``/``type`` or passed
        ``medium``/``choice`` explicitly, this fallback applies only when
        replaying an existing legacy receipt for a request that omitted at
        least one explicit flag; all newly created receipts hash
        :meth:`normalized_start_intent`.
        """
        if not self._legacy_omitted_explicit_fields:
            return None
        return self.model_dump(
            mode="json",
            exclude=set(self._legacy_omitted_explicit_fields),
            exclude_none=True,
        )


class QuestionView(BaseModel):
    """题目视图：对用户隐藏答案和解析"""

    index: int
    question: str
    options: list[str] | None = None
    type: Literal["choice", "true_false", "short_answer"] = "choice"


class AnswerRequest(BaseModel):
    answer: str = Field(min_length=1, max_length=4000)
    question_index: int = Field(ge=0)

    @field_validator("answer")
    @classmethod
    def reject_blank_answer(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("answer must not be blank")
        return value


class AnswerResult(BaseModel):
    evaluation_status: Literal["final", "pending_ai"] = "final"
    correct: bool | None
    correct_answer: str | None
    explanation: str | None
    is_last: bool
    next_index: int | None = None
    revision: int | None = Field(default=None, ge=1)
    expires_at: float | None = None


class SessionResultDetail(BaseModel):
    index: int
    question: str
    user_answer: str
    correct_answer: str | None
    correct: bool | None
    explanation: str | None
    evaluation_status: Literal["final", "pending_ai"]


class SessionResult(BaseModel):
    session_id: str
    document_id: str
    total: int
    correct: int
    incorrect: int
    pending: int = 0
    score: float | None  # 0.0 – 1.0; None while semantic grading is pending
    details: list[SessionResultDetail]
    revision: int | None = Field(default=None, ge=1)
    expires_at: float | None = None


class QuizSession(BaseModel):
    session_id: str
    document_id: str
    user_id: str
    questions: list[Question]
    user_answers: list[str]
    status: str  # "active" / "completed"
    question_grades: dict[int, QuestionGrade] = Field(default_factory=dict)
    grading_report: GradingReport | None = None
    learning_report: LearningReport | None = None
    profile_written: bool = (
        False  # 画像写回幂等标记（submit_answer 与 /grade 两条路径去重）
    )
    extras_written: bool = False
    review_schedule_written: bool = False


class QuestionLearningEvidenceState(BaseModel):
    """Mutable assistance state bound to one server-held Quiz question."""

    model_config = ConfigDict(extra="forbid")

    question_index: int = Field(ge=0)
    question_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    question_type: Literal["choice", "true_false", "short_answer"]
    exposure_status: Literal["unknown", "seen"] = "unknown"
    hint_status: Literal["unknown", "none_recorded", "requested", "shown"] = "unknown"
    hint_level: int = Field(default=0, ge=0, le=3)
    accepted_at: float | None = Field(default=None, gt=0)


class AssistanceReceipt(BaseModel):
    """Idempotency receipt for a task-scoped assistance command."""

    model_config = ConfigDict(extra="forbid")

    request_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    question_index: int = Field(ge=0)
    action: Literal["show", "hint", "leave"]
    status: Literal["accepted", "requested", "shown"]
    hint_level: int = Field(default=0, ge=0, le=3)


class LearningEvidenceSidecar(BaseModel):
    """Private task binding and per-question help trace stored with a live Quiz."""

    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    subject: str = Field(min_length=1, max_length=128)
    task_id: str = Field(min_length=1, max_length=128)
    document_id: str = Field(min_length=1, max_length=512)
    document_version: str | None = Field(default=None, min_length=1, max_length=256)
    goal_id: str | None = Field(default=None, min_length=1, max_length=128)
    scope_version: int | None = Field(default=None, ge=1)
    questions: list[QuestionLearningEvidenceState]
    assistance_receipts: dict[str, AssistanceReceipt] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_question_bindings(self):
        if (
            not self.subject.strip()
            or not self.task_id.strip()
            or not self.document_id.strip()
            or (self.document_version is not None and not self.document_version.strip())
        ):
            raise ValueError("learning evidence scope must not be blank")
        expected = list(range(len(self.questions)))
        if [item.question_index for item in self.questions] != expected:
            raise ValueError("learning evidence questions must cover ordered Quiz positions")
        for key_hash, receipt in self.assistance_receipts.items():
            if (
                len(key_hash) != 64
                or any(char not in "0123456789abcdef" for char in key_hash)
                or receipt.question_index >= len(self.questions)
            ):
                raise ValueError("invalid learning evidence assistance receipt")
        return self


class QuizSessionAggregate(BaseModel):
    """Versioned durable payload for a Web Quiz session.

    The private ``Question`` objects remain server-side.  Only
    :class:`SessionSnapshot` is safe to return to a browser.
    """

    schema_version: Literal[1] = 1
    origin: Literal["standard", "wrong_question"] = "standard"
    session: QuizSession
    last_answer_index: int | None = Field(default=None, ge=0)
    last_answer_result: AnswerResult | None = None
    answer_request_hashes: dict[str, str] = Field(default_factory=dict)
    learning_path_source: LearningPathQuizSource | None = None
    learning_path_completion: LearningPathCompletion | None = None
    question_provenance: QuestionProvenanceSidecar | None = None
    learning_evidence: LearningEvidenceSidecar | None = None

    @model_serializer(mode="wrap")
    def omit_missing_private_sidecars(self, handler):
        data = handler(self)
        if data.get("question_provenance") is None:
            data.pop("question_provenance", None)
        if data.get("learning_evidence") is None:
            data.pop("learning_evidence", None)
        return data

    @model_validator(mode="after")
    def validate_state_machine(self):
        session = self.session
        total = len(session.questions)
        answered = len(session.user_answers)

        if total == 0:
            raise ValueError("quiz session must contain at least one question")
        if answered > total:
            raise ValueError("quiz session contains too many answers")
        if session.status == "active":
            if answered >= total:
                raise ValueError("active quiz session must have an unanswered question")
        elif session.status == "completed":
            if answered != total:
                raise ValueError("completed quiz session must contain every answer")
        else:
            raise ValueError("invalid durable quiz session status")

        if answered == 0:
            if self.last_answer_index is not None or self.last_answer_result is not None:
                raise ValueError("unanswered quiz session cannot contain feedback")
        else:
            if self.last_answer_index != answered - 1 or self.last_answer_result is None:
                raise ValueError("last answer feedback does not match quiz progress")
            expected_last = session.status == "completed"
            if self.last_answer_result.is_last != expected_last:
                raise ValueError("last answer completion flag does not match quiz status")
            expected_next = None if expected_last else answered
            if self.last_answer_result.next_index != expected_next:
                raise ValueError("last answer next index does not match quiz progress")

        if len(self.answer_request_hashes) > answered:
            raise ValueError("quiz session contains too many answer request bindings")
        for key_hash, request_hash in self.answer_request_hashes.items():
            if (
                len(key_hash) != 64
                or len(request_hash) != 64
                or any(char not in "0123456789abcdef" for char in key_hash)
                or any(char not in "0123456789abcdef" for char in request_hash)
            ):
                raise ValueError("invalid answer request binding")

        if self.learning_path_source is None:
            if self.learning_path_completion is not None:
                raise ValueError("unbound quiz cannot publish learning path progress")
        else:
            if self.origin != "standard":
                raise ValueError("wrong-question quiz cannot bind a learning path stage")
            completion = self.learning_path_completion
            if completion is not None:
                if (
                    completion.learning_path_id
                    != self.learning_path_source.learning_path_id
                    or completion.stage_id != self.learning_path_source.stage_id
                ):
                    raise ValueError("learning path completion differs from its source")
                if session.grading_report is None or not session.profile_written:
                    raise ValueError(
                        "learning path progress requires canonical grading and memory"
                    )

        if self.question_provenance is not None:
            prov = self.question_provenance
            if (
                prov.subject != session.user_id
                or prov.document_id != session.document_id
                or prov.origin != self.origin
            ):
                raise ValueError("question provenance does not match quiz session scope")
            for entry in prov.entries:
                if entry.question_index >= total:
                    raise ValueError("question provenance index is out of range")

        if self.learning_evidence is not None:
            evidence = self.learning_evidence
            if (
                evidence.subject != session.user_id
                or evidence.document_id != session.document_id
                or len(evidence.questions) != total
            ):
                raise ValueError("learning evidence does not match quiz session scope")
            if any(
                item.accepted_at is not None and item.question_index >= answered
                for item in evidence.questions
            ):
                raise ValueError("learning evidence acceptance time has no submitted answer")
            for item, question in zip(evidence.questions, session.questions, strict=True):
                accepted_fingerprints = {
                    compute_learning_question_fingerprint(
                        session.document_id,
                        question,
                        document_version=evidence.document_version,
                    )
                }
                if evidence.document_version is None:
                    accepted_fingerprints.add(
                        _legacy_learning_question_fingerprint(
                            session.document_id, question
                        )
                    )
                if item.question_fingerprint not in accepted_fingerprints:
                    raise ValueError(
                        "learning evidence question fingerprint does not match quiz session"
                    )

        for index, grade in session.question_grades.items():
            if index < 0 or index >= total:
                raise ValueError("cached question grade index is out of range")
            if index >= answered:
                raise ValueError("cached question grade has no submitted answer")
            question = session.questions[index]
            if (
                grade.index != index
                or grade.question != question.question
                or grade.user_answer != session.user_answers[index]
                or grade.correct_answer != question.answer
            ):
                raise ValueError("cached question grade does not match quiz session")

        grading = session.grading_report
        if grading is not None:
            if session.status != "completed":
                raise ValueError("active quiz session cannot contain a grading report")
            if grading.session_id != session.session_id or grading.total != total:
                raise ValueError("grading report does not belong to quiz session")
            if len(grading.grades) != total:
                raise ValueError("grading report does not cover every question")
            expected_indices = list(range(total))
            if [grade.index for grade in grading.grades] != expected_indices:
                raise ValueError("grading report indices do not match quiz session")
            if sorted(session.question_grades) != expected_indices:
                raise ValueError("grading report is missing cached question grades")
            if any(
                grade.model_dump() != session.question_grades[index].model_dump()
                for index, grade in enumerate(grading.grades)
            ):
                raise ValueError("grading report differs from cached question grades")
            correct = sum(grade.is_correct for grade in grading.grades)
            expected_score = round(correct / total, 2)
            if grading.correct != correct or grading.score != expected_score:
                raise ValueError("grading report summary is inconsistent")

        report = session.learning_report
        if report is not None:
            if grading is None:
                raise ValueError("learning report requires a canonical grading report")
            if (
                report.session_id != session.session_id
                or report.document_id != session.document_id
                or report.overall_score != grading.score
            ):
                raise ValueError("learning report does not belong to quiz session")

        return self


class SessionSnapshot(BaseModel):
    """Browser-safe projection used to recover a Quiz page after navigation."""

    schema_version: Literal[1] = 1
    origin: Literal["standard", "wrong_question"] = "standard"
    session_id: str
    document_id: str
    revision: int = Field(ge=1)
    status: Literal["active", "completed"]
    total: int = Field(ge=1)
    answered_count: int = Field(ge=0)
    questions: list[QuestionView]
    last_answer_index: int | None = Field(default=None, ge=0)
    last_user_answer: str | None = None
    last_answer_result: AnswerResult | None = None
    result: SessionResult | None = None
    grading_report: GradingReport | None = None
    learning_report: LearningReport | None = None
    learning_path_source: LearningPathQuizSource | None = None
    learning_path_completion: LearningPathCompletion | None = None
    expires_at: float
    busy: bool = False
