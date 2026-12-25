from __future__ import annotations

import hashlib
import json
import logging
import re
import unicodedata

from models.quiz import Question, QuizConceptTarget, QuizResponse
from models.session import (
    QuestionProvenanceEntry,
    QuestionProvenanceSidecar,
    QuizSession,
)


async def current_material_version(subject: str, document_id: str) -> str | None:
    """Use the same collection identity as Today, never a filename as a version."""
    from services.practice import list_documents

    try:
        return (await list_documents(subject)).get(document_id) or None
    except Exception as exc:
        logging.getLogger(__name__).warning("quiz material version unavailable: %s", type(exc).__name__)
        return None


_SPACE_RE = re.compile(r"\s+")
_TEXT_PART_RE = re.compile(r"[a-z0-9]+|[\u3400-\u9fff]+", re.IGNORECASE)
_CONTENT_STOP_TERMS = {
    "什么", "哪个", "以下", "上述", "根据", "材料", "正确", "错误", "问题",
    "which", "what", "according", "correct", "incorrect", "question", "answer",
    "a", "an", "the", "is", "are", "of", "to", "in", "and", "or", "i",
}


def _normalized(value: str) -> str:
    return _SPACE_RE.sub(
        " ", unicodedata.normalize("NFKC", value).strip().casefold()
    )


def _content_terms(value: str) -> set[str]:
    terms: set[str] = set()
    for part in _TEXT_PART_RE.findall(_normalized(value)):
        if part.isascii():
            terms.add(part)
        else:
            terms.update(part[i:i + 2] for i in range(len(part) - 1))
    return terms - _CONTENT_STOP_TERMS


_BINARY_ANSWERS = {
    "true", "false", "yes", "no", "correct", "incorrect",
    "正确", "错误", "是", "否", "对", "错",
}


def _resolved_answer_text(question: Question) -> str:
    answer = question.answer.strip()
    options = question.options or []
    if answer in options:
        return answer
    normalized = answer.casefold().rstrip(".、:：)")
    labels = "abcdefghijklmnopqrstuvwxyz"
    if len(normalized) == 1 and normalized in labels:
        index = labels.index(normalized)
        if index < len(options):
            return options[index]
    if normalized.isascii() and normalized.isdigit() and len(normalized) <= 3:
        index = int(normalized) - 1
        if 0 <= index < len(options):
            return options[index]
    return answer


def question_grounding_error(question: Question, target_point: str) -> str | None:
    """Apply the same conservative lexical checks to quizzes and generated variants.

    A mixed-topic citation cannot link an unrelated stem via a distractor or
    another sentence. This filter does not establish semantic correctness.
    """
    # Only the requested single-character concept (e.g. 熵) may match by
    # character. Indexing all Chinese characters would admit common particles.
    single = _normalized(target_point)
    if not re.fullmatch(r"[\u3400-\u9fff]", single) or single in "的是了和与或在有中":
        single = ""

    def tokens(value: str) -> set[str]:
        terms = _content_terms(value)
        if single and single in value:
            terms.add(single)
        return terms

    target = tokens(target_point)
    stem = tokens(question.question)
    relevant = set()
    for clause in re.split(r"[，,。！？；;!?\n]|\.\s+", question.source):
        terms = tokens(clause)
        if terms & target:
            relevant.update(terms)
    if not (stem & relevant):
        return "题干与目标知识点对应的原文缺少可信关联"

    answer = _resolved_answer_text(question)
    answer_terms = tokens(answer)
    if answer.casefold() not in _BINARY_ANSWERS and not (answer_terms & relevant):
        return "答案缺少选定原文依据"
    explanation = tokens(question.explanation)
    if not (explanation & relevant):
        return "解析缺少选定原文依据"
    if not (target & (stem | answer_terms | explanation)):
        # Compact equations can be fully grounded without naming their topic.
        numbers = {term for term in stem & relevant if term.isdigit()}
        if len(numbers) < 2 or not (answer_terms & explanation & relevant):
            return "题干、正确答案和解析均未覆盖目标知识点"
    return None


def verify_quiz_concept_targets(
    quiz: QuizResponse, chunks: list[str]
) -> QuizResponse:
    """Keep only provider targets grounded in this retrieval result.

    A target is evidence only when the question's cited source is present in one
    server-retrieved chunk and the target is present in that cited source.  The
    provider cannot make an ungrounded target authoritative by merely returning
    it in structured output.
    """
    normalized_chunks = [_normalized(chunk) for chunk in chunks if chunk.strip()]
    verified: list[QuizConceptTarget] = []
    seen_indices: set[int] = set()

    for claim in quiz.concept_targets:
        index = claim.question_index
        if index in seen_indices or not (0 <= index < len(quiz.questions)):
            continue
        question = quiz.questions[index]
        source = _normalized(question.source)
        target = _normalized(claim.target_point)
        if not source or not target:
            continue
        if target not in source:
            continue
        if not any(source in chunk for chunk in normalized_chunks):
            continue
        if question_grounding_error(question, claim.target_point) is not None:
            continue
        verified.append(
            QuizConceptTarget(
                question_index=index,
                target_point=claim.target_point.strip(),
            )
        )
        seen_indices.add(index)

    quiz.concept_targets = verified
    quiz._concept_targets_verified = True
    return quiz


def build_standard_quiz_provenance(
    *,
    session: QuizSession,
    quiz: QuizResponse,
) -> QuestionProvenanceSidecar | None:
    """Build a session-scoped sidecar only from a verified retrieval result."""
    if not getattr(quiz, "_concept_targets_verified", False) or not getattr(
        quiz, "concept_targets", None
    ):
        return None
    return QuestionProvenanceSidecar.build(
        subject=session.user_id,
        document_id=session.document_id,
        origin="standard",
        entries=[
            QuestionProvenanceEntry(
                question_index=target.question_index,
                kind="concept_target",
                target_point=target.target_point,
            )
            for target in quiz.concept_targets
        ],
    )


def bind_prepared_provenance(
    session: QuizSession, provenance: QuestionProvenanceSidecar | None
) -> None:
    """Carry sidecar from generation to the immediate durable create boundary."""
    object.__setattr__(session, "_prepared_question_provenance", provenance)
    object.__setattr__(
        session,
        "_prepared_question_provenance_seal",
        _prepared_provenance_seal(session, provenance),
    )


def _prepared_provenance_seal(
    session: QuizSession, provenance: QuestionProvenanceSidecar | None
) -> str:
    canonical = json.dumps(
        {
            "session_id": session.session_id,
            "subject": session.user_id,
            "document_id": session.document_id,
            "questions": [
                question.model_dump(mode="json") for question in session.questions
            ],
            "provenance_sha256": (
                provenance.provenance_sha256 if provenance is not None else None
            ),
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def prepared_provenance(session: QuizSession) -> QuestionProvenanceSidecar | None:
    provenance = getattr(session, "_prepared_question_provenance", None)
    if provenance is None:
        return None
    seal = getattr(session, "_prepared_question_provenance_seal", None)
    if seal != _prepared_provenance_seal(session, provenance):
        return None
    if (
        provenance.subject != session.user_id
        or provenance.document_id != session.document_id
        or provenance.origin != "standard"
    ):
        return None
    if any(entry.question_index >= len(session.questions) for entry in provenance.entries):
        return None
    return provenance


def target_by_question_index(
    provenance: QuestionProvenanceSidecar | None,
    *,
    session: QuizSession,
) -> dict[int, str]:
    if provenance is None:
        return {}
    if (
        provenance.subject != session.user_id
        or provenance.document_id != session.document_id
        or provenance.origin != "standard"
    ):
        return {}
    return {
        entry.question_index: entry.target_point.strip()
        for entry in provenance.entries
        if entry.kind == "concept_target" and entry.target_point
    }
