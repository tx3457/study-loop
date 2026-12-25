"""Fail-closed validation and generation for formal Tutor quiz variants."""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from typing import Any, Mapping

from pydantic import ValidationError

from models.session import (
    QuestionProvenanceEntry,
    QuestionProvenanceSidecar,
    QuizSession,
    SessionStartRequest,
    compute_learning_question_fingerprint,
)
from services.quiz_concepts import (
    bind_prepared_provenance,
    current_material_version,
    question_grounding_error,
)
from services.srs import variant_questions_near_duplicate


class TutorVariantConflictError(RuntimeError):
    """The requested source cannot safely authorize a formal variant quiz."""


class TutorVariantGenerationError(RuntimeError):
    """One provider attempt did not yield a safe same-concept new question."""


@dataclass(frozen=True, slots=True)
class TutorVariantSource:
    task_id: str
    session_id: str
    document_id: str
    document_version: str
    question_index: int
    target_point: str
    original_question: str
    question_type: str
    context_memory_allowed: bool
    control_revision: int = 0
    attribution_revision: int = 0


def _conflict() -> TutorVariantConflictError:
    return TutorVariantConflictError(
        "引用的原练习不满足同会话、同材料版本和已核验题级归因要求"
    )


def _normalized(value: str) -> str:
    return " ".join(value.casefold().split())


async def resolve_variant_source(
    subject: str,
    intent: Mapping[str, Any],
) -> TutorVariantSource:
    """Resolve a source only through owner-bound task, session and evidence stores."""
    from services.learning_knowledge import (
        _apply_attribution_overrides,
        _default_evidence_loader,
        learning_knowledge_service,
    )
    from services.learner_preferences import (
        get_memory_controls_fail_closed,
        is_document_personalization_paused,
        is_weak_point_ignored,
    )
    from services.quiz_sessions import quiz_sessions
    from services.tutor_tasks import tutor_tasks

    source_task_id = intent.get("variant_of_task_id")
    question_index = intent.get("variant_question_index")
    if (
        not isinstance(source_task_id, str)
        or not source_task_id.strip()
        or isinstance(question_index, bool)
        or not isinstance(question_index, int)
        or question_index < 0
        or intent.get("context_memory_allowed") is not True
    ):
        raise _conflict()

    controls, controls_unavailable = await get_memory_controls_fail_closed(subject)
    document_id = intent.get("document_id")
    if (
        controls_unavailable
        or not isinstance(document_id, str)
        or is_document_personalization_paused(controls, document_id)
    ):
        raise _conflict()

    source_task = await tutor_tasks.get_task(subject, source_task_id)
    if (
        source_task is None
        or source_task.get("kind") != "quiz"
        or source_task.get("state") != "completed"
        or source_task.get("thread_id") != intent.get("thread_id")
        or source_task.get("document_id") != intent.get("document_id")
        or source_task.get("knowledge_base_id") is not None
        or source_task.get("goal_id") != intent.get("goal_id")
        or source_task.get("scope_version") != intent.get("scope_version")
        or source_task.get("context_memory_allowed") is not True
        or not source_task.get("engine_ref")
    ):
        raise _conflict()

    record = await quiz_sessions.inspect(source_task["engine_ref"])
    if record is None or record.expired or record.busy:
        raise _conflict()
    aggregate = record.aggregate
    session = aggregate.session
    evidence = aggregate.learning_evidence
    provenance = aggregate.question_provenance
    if (
        session.session_id != source_task["engine_ref"]
        or session.user_id != subject
        or session.document_id != intent.get("document_id")
        or session.status != "completed"
        or not session.profile_written
        or evidence is None
        or evidence.subject != subject
        or evidence.task_id != source_task_id
        or evidence.document_id != session.document_id
        or evidence.goal_id != intent.get("goal_id")
        or evidence.scope_version != intent.get("scope_version")
        or not evidence.document_version
        or provenance is None
        or provenance.subject != subject
        or provenance.document_id != session.document_id
        or provenance.origin != "standard"
        or question_index >= len(session.questions)
        or question_index >= len(evidence.questions)
    ):
        raise _conflict()

    entries = [
        entry
        for entry in provenance.entries
        if entry.question_index == question_index
        and entry.kind == "concept_target"
        and entry.target_point
    ]
    if len(entries) != 1:
        raise _conflict()
    target_point = str(entries[0].target_point).strip()
    if is_weak_point_ignored(
        controls,
        session.document_id,
        target_point,
        concept_state=controls.get("_concept_state"),
    ):
        raise _conflict()
    current_version = await current_material_version(subject, session.document_id)
    if not current_version or current_version != evidence.document_version:
        raise _conflict()

    knowledge_state = await learning_knowledge_service._state(subject)
    rows = _apply_attribution_overrides(
        knowledge_state,
        await _default_evidence_loader(
            subject,
            document_id=session.document_id,
            goal_id=evidence.goal_id,
            scope_version=evidence.scope_version,
            limit=1000,
        ),
        document_id=session.document_id,
    )
    state = evidence.questions[question_index]
    matching = [
        row
        for row in rows
        if row.get("task_id") == source_task_id
        and row.get("session_id") == session.session_id
        and row.get("question_index") == question_index
        and row.get("question_fingerprint") == state.question_fingerprint
        and row.get("attribution_status") == "verified"
        and isinstance(row.get("concept_target"), dict)
        and _normalized(str(row["concept_target"].get("label") or ""))
        == _normalized(target_point)
        and row["concept_target"].get("document_version") == evidence.document_version
    ]
    if len(matching) != 1:
        raise _conflict()

    question = session.questions[question_index]
    return TutorVariantSource(
        task_id=source_task_id,
        session_id=session.session_id,
        document_id=session.document_id,
        document_version=evidence.document_version,
        question_index=question_index,
        target_point=target_point,
        original_question=question.question,
        question_type=question.type,
        context_memory_allowed=True,
        control_revision=int(controls.get("revision", 0)),
        attribution_revision=int(knowledge_state.get("revision", 0)),
    )


async def validate_variant_reference(
    subject: str,
    intent: Mapping[str, Any],
) -> bool:
    """Validate before task creation and return the historical memory control."""
    source = await resolve_variant_source(subject, intent)
    return source.context_memory_allowed


async def prepare_tutor_variant(
    req: SessionStartRequest,
    task: Mapping[str, Any],
) -> QuizSession:
    """Generate exactly one grounded variant without sending the old stem or answer."""
    from services.rag import generate_question_from_chunks
    from services.session import (
        InvalidQuizResponseError,
        resolve_quiz_generation_options,
        validate_provider_questions,
    )
    from services.vectorstore import retrieve_with_rewrite

    try:
        source = await resolve_variant_source(req.user_id, task)
        if req.count != 1 or source.question_type != req.type:
            raise _conflict()

        difficulty = req.difficulty
        question_type = source.question_type
        difficulty_score = None
        preference_hints: dict[str, str] = {}
        if task.get("context_memory_allowed") is True and source.context_memory_allowed:
            options = await resolve_quiz_generation_options(
                req.user_id,
                req.document_id,
                difficulty=req.difficulty,
                question_type=question_type,
                difficulty_explicit=bool(req.difficulty_explicit),
                type_explicit=True,
            )
            difficulty = str(options["difficulty"])
            difficulty_score = float(options["difficulty_score"])
            preference_hints = dict(options["prompt_safe_hints"])

        retrieval = await retrieve_with_rewrite(
            source.document_id,
            source.target_point,
            owner_id=req.user_id,
        )
        document_groups = retrieval.get("documents") if isinstance(retrieval, dict) else None
        chunks = document_groups[0] if document_groups else []
        if not chunks or not any(isinstance(chunk, str) and chunk.strip() for chunk in chunks):
            raise TutorVariantGenerationError("没有可核验的新题原文依据")

        generated = await generate_question_from_chunks(
            chunks,
            1,
            difficulty,
            question_type,
            difficulty_score=difficulty_score,
            weak_points=[source.target_point],
            reflected_message=(
                "这是正式变式复测。只考查给定目标知识点，必须使用不同题干和情境；"
                "不得猜测、复述或索取任何历史题目及答案。\n"
                f"目标知识点：{source.target_point}"
            ),
            preference_hints=preference_hints,
        )
        questions = getattr(generated, "questions", None)
        if not isinstance(questions, list) or len(questions) != 1:
            raise TutorVariantGenerationError("变式复测必须返回且只返回一道题")
        validate_provider_questions(questions, question_type)
        question = questions[0]
        if variant_questions_near_duplicate(source.original_question, question.question):
            raise TutorVariantGenerationError("生成结果仅改写了原题")
        normalized_source = _normalized(question.source)
        if (
            len(normalized_source) < 8
            or not any(
                normalized_source in _normalized(chunk)
                for chunk in chunks
                if isinstance(chunk, str)
            )
            or not question.explanation.strip()
            or question_grounding_error(question, source.target_point) is not None
        ):
            raise TutorVariantGenerationError("生成结果未通过同概念原文核验")
        confirmed_source = await resolve_variant_source(req.user_id, task)
        if confirmed_source != source:
            raise TutorVariantConflictError("出题期间来源授权或题级归因发生变化")

        from services.learning_evidence import learning_evidence_store

        candidate_session_id = str(uuid.uuid4())
        fingerprint = compute_learning_question_fingerprint(
            source.document_id,
            question,
            document_version=source.document_version,
        )
        if await learning_evidence_store.was_seen_in_other_session(
            subject=req.user_id,
            session_id=candidate_session_id,
            document_id=source.document_id,
            question_fingerprint=fingerprint,
        ):
            raise TutorVariantGenerationError("该变式题已在其他练习中出现")

        session = QuizSession(
            session_id=candidate_session_id,
            document_id=source.document_id,
            user_id=req.user_id,
            questions=[question],
            user_answers=[],
            status="active",
        )
        provenance = QuestionProvenanceSidecar.build(
            subject=req.user_id,
            document_id=source.document_id,
            origin="standard",
            entries=[
                QuestionProvenanceEntry(
                    question_index=0,
                    kind="concept_target",
                    target_point=source.target_point,
                )
            ],
        )
        bind_prepared_provenance(session, provenance)
        return session
    except asyncio.CancelledError:
        raise
    except TutorVariantConflictError:
        raise
    except TutorVariantGenerationError:
        raise
    except (InvalidQuizResponseError, ValidationError) as exc:
        raise TutorVariantGenerationError("模型返回的变式复测题无效") from exc
    except Exception as exc:
        raise TutorVariantGenerationError("无法完成变式复测安全核验") from exc
