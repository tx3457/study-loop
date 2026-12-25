import logging
import re
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from models.grader import GradingReport, QuestionGrade
from services.learner_preferences import (
    filter_weak_points_with_controls,
    get_memory_controls_fail_closed,
    is_document_personalization_paused,
    resolve_effective_preferences,
)
from services.memory import (
    commit_learning_memory,
    get_mastery,
    get_weak_points,
)
from models.quiz import Question
from models.session import (
    AnswerResult,
    QuestionView,
    QuizSession,
    SessionResult,
    SessionStartRequest,
)
from services.rag import generate_question
from services.quiz_concepts import (
    bind_prepared_provenance,
    build_standard_quiz_provenance,
    target_by_question_index,
)
from services.srs import get_due_reviews
from services.vectorstore import ensure_document_available as _ensure_document_available

logger = logging.getLogger(__name__)

# Adaptive/Tutor legacy cache. Stable Web Quiz routes use QuizSessionStore.
sessions: dict[str, QuizSession] = {}

# 文字难度 → 连续值（无用户画像时的兜底）
_DIFFICULTY_SCORE = {"easy": 0.2, "medium": 0.5, "hard": 0.8}

_OPTION_PREFIX = re.compile(r"^\s*([A-Z])(?:\s*[.．、:：)）]\s*|\s+)(.+?)\s*$", re.I)


class InvalidQuizResponseError(RuntimeError):
    """The provider returned no usable questions."""


class SessionNotFoundError(ValueError):
    """The requested quiz session does not exist."""


class SessionConflictError(ValueError):
    """The requested operation conflicts with the current session state."""


def _normalized_text(value: str) -> str:
    return " ".join(value.strip().casefold().split())


def _option_label(value: str, options: list[str]) -> str | None:
    """Resolve a label from ``C``, ``C. text``, or an exact option body."""
    normalized = _normalized_text(value)
    valid_labels = {chr(ord("a") + index) for index in range(len(options))}
    if normalized in valid_labels:
        return normalized

    prefixed = _OPTION_PREFIX.match(value)
    if prefixed and prefixed.group(1).casefold() in valid_labels:
        return prefixed.group(1).casefold()

    for index, option in enumerate(options):
        fallback_label = chr(ord("a") + index)
        option_match = _OPTION_PREFIX.match(option)
        option_label = (
            option_match.group(1).casefold() if option_match else fallback_label
        )
        if normalized == _normalized_text(option):
            return option_label
        if option_match and normalized == _normalized_text(option_match.group(2)):
            return option_label
    return None


def answers_match(question: Question, user_answer: str) -> bool:
    """Compare answers consistently across feedback, memory, and final results."""
    if _normalized_text(user_answer) == _normalized_text(question.answer):
        return True
    if question.type == "short_answer" or not question.options:
        return False
    expected_label = _option_label(question.answer, question.options)
    submitted_label = _option_label(user_answer, question.options)
    return expected_label is not None and expected_label == submitted_label


def validate_provider_questions(questions: list[Question], question_type: str) -> None:
    if not questions:
        raise InvalidQuizResponseError("模型未返回题目")
    for question in questions:
        # The requested mode is authoritative; providers may omit this optional
        # field and otherwise inherit Question's "choice" default.
        question.type = question_type
        if not question.question.strip() or not question.answer.strip():
            raise InvalidQuizResponseError("模型返回了空题目或空答案")
        if question_type in {"choice", "true_false"}:
            if not question.options:
                raise InvalidQuizResponseError("模型返回的客观题缺少选项")
            if _option_label(question.answer, question.options) is None:
                raise InvalidQuizResponseError("模型返回的答案不属于任何选项")


def question_views(session: QuizSession) -> list[QuestionView]:
    return [
        QuestionView(index=i, question=q.question, options=q.options, type=q.type)
        for i, q in enumerate(session.questions)
    ]


async def read_controlled_learning_state(
    user_id: str,
    document_id: str,
    *,
    include_due_reviews: bool = False,
    controls_only: bool = False,
    get_mastery_fn: Callable[[str, str], Awaitable[float | None]] | None = None,
    get_weak_points_fn: Callable[[str, str], Awaitable[list[str]]] | None = None,
) -> dict[str, Any]:
    """Read learner mastery and weak points with centralized memory-control enforcement.

    Fail-closed: when control storage cannot be read or personalization is paused for
    ``document_id``, returns ``paused=True``, ``mastery=None``, and ``weak_points=[]``
    without reading or modifying raw learning history.
    """
    controls, controls_unavailable = await get_memory_controls_fail_closed(user_id)
    paused = controls_unavailable or is_document_personalization_paused(
        controls, document_id
    )
    try:
        control_revision: int | None = (
            None if controls_unavailable else int(controls.get("revision", 0))
        )
    except (TypeError, ValueError):
        control_revision = None
        controls_unavailable = True
        paused = True

    if paused or controls_only:
        return {
            "controls": controls,
            "controls_unavailable": controls_unavailable,
            "paused": paused,
            "control_revision": control_revision,
            "mastery": None,
            "weak_points": [],
        }

    mastery_reader = get_mastery_fn or get_mastery
    weak_points_reader = get_weak_points_fn or get_weak_points
    try:
        mastery = await mastery_reader(user_id, document_id)
        weak_points = await weak_points_reader(user_id, document_id)
    except Exception as exc:
        logger.warning(
            "learner profile unavailable for question targeting: error_type=%s",
            type(exc).__name__,
        )
        mastery = None
        weak_points = []
    weak_points = filter_weak_points_with_controls(
        weak_points, controls, document_id=document_id
    )

    if include_due_reviews:
        # 到期的复习点优先于历史薄弱点：遗忘曲线上的今天就是最该重练的时机。
        try:
            due = await get_due_reviews(user_id, document_id)
        except Exception as exc:
            logger.warning(
                "review schedule unavailable for question targeting: error_type=%s",
                type(exc).__name__,
            )
            due = []
        due = filter_weak_points_with_controls(due, controls, document_id=document_id)
        if due:
            weak_points = list(dict.fromkeys([*due, *weak_points]))

    return {
        "controls": controls,
        "controls_unavailable": False,
        "paused": False,
        "control_revision": control_revision,
        "mastery": mastery,
        "weak_points": weak_points,
    }


async def adaptive_generation_params(
    user_id: str, document_id: str, difficulty: str
) -> tuple[float, list[str]]:
    """本次出题的难度与侧重点，由这位学习者的历史和记忆控制决定。

    答题页和 Agent 的 generate_quiz 工具共用这一份逻辑，两条路径才会以同样的
    方式自适应。画像与复习调度都只是出题的侧重，任一不可用时照常出题，不让它们
    成为出题的前提；控制存储不可读或当前文档暂停个性化时禁用受控推荐，绝不退回全量画像。
    """
    state = await read_controlled_learning_state(
        user_id, document_id, include_due_reviews=True
    )
    if state["paused"]:
        return _DIFFICULTY_SCORE.get(difficulty, 0.5), []

    mastery = state["mastery"]
    if mastery is not None:
        # 有该文档的历史成绩：难度 = 掌握度 + 0.15（略高于当前水平，触发学习区间）
        difficulty_score = round(min(mastery + 0.15, 1.0), 2)
    else:
        # 新用户或新文档：将文字难度转换为连续值；仍可使用本文档已有薄弱点。
        difficulty_score = _DIFFICULTY_SCORE.get(difficulty, 0.5)
    return difficulty_score, list(state["weak_points"])


async def resolve_quiz_generation_options(
    user_id: str,
    document_id: str,
    *,
    difficulty: str = "medium",
    question_type: str = "choice",
    difficulty_explicit: bool = False,
    type_explicit: bool = False,
    adaptive_params_fn: Callable[[str, str, str], Awaitable[tuple[float, list[str]]]] | None = None,
) -> dict[str, Any]:
    """Resolve effective quiz difficulty, numeric score, question type, weak points, and hints.

    Priority for difficulty and difficulty_score:
      1. This-request explicit selection (``difficulty_explicit=True``)
      2. Declared explicit preference (document scope > global scope)
      3. Adaptive mastery policy (``mastery + 0.15`` when not paused) / default fallback
    """
    effective_difficulty = difficulty
    effective_type = question_type
    difficulty_from_declared_pref = False
    prompt_safe_hints: dict[str, str] = {}
    try:
        resolved = await resolve_effective_preferences(
            user_id, document_id=document_id
        )
        eff = resolved.get("effective") or {}
        if (
            not difficulty_explicit
            and eff.get("difficulty", {}).get("source") == "explicit"
            and eff["difficulty"].get("value") in _DIFFICULTY_SCORE
        ):
            effective_difficulty = str(eff["difficulty"]["value"])
            difficulty_from_declared_pref = True
        if (
            not type_explicit
            and eff.get("question_type", {}).get("source") == "explicit"
            and eff["question_type"].get("value") in {"choice", "true_false", "short_answer"}
        ):
            effective_type = str(eff["question_type"]["value"])
        prompt_safe_hints = dict(resolved.get("prompt_safe_hints") or {})
    except Exception as exc:
        logger.warning(
            "learner preferences unavailable during quiz resolution: error_type=%s",
            type(exc).__name__,
        )

    params_fn = adaptive_params_fn or adaptive_generation_params
    difficulty_score, weak_points = await params_fn(
        user_id, document_id, effective_difficulty
    )
    if difficulty_explicit or difficulty_from_declared_pref:
        difficulty_score = _DIFFICULTY_SCORE.get(effective_difficulty, 0.5)

    return {
        "difficulty": effective_difficulty,
        "question_type": effective_type,
        "difficulty_score": difficulty_score,
        "weak_points": weak_points,
        "prompt_safe_hints": prompt_safe_hints,
    }


async def prepare_session(req: SessionStartRequest, *, context_memory_allowed: bool = True) -> QuizSession:
    """Generate and validate a QuizSession without choosing a storage backend."""
    await _ensure_document_available(req.document_id, owner_id=req.user_id)

    intent = req.normalized_start_intent()
    if context_memory_allowed:
        options = await resolve_quiz_generation_options(
            req.user_id,
            req.document_id,
            difficulty=str(intent["difficulty"]),
            question_type=str(intent["type"]),
            difficulty_explicit=bool(intent["difficulty_explicit"]),
            type_explicit=bool(intent["type_explicit"]),
        )
    else:
        # Opt-out applies to weak points, difficulty and preference lookups alike.
        options = dict(difficulty=req.difficulty, question_type=req.type,
                       difficulty_score=_DIFFICULTY_SCORE[req.difficulty],
                       weak_points=[], prompt_safe_hints={})
    effective_difficulty = str(options["difficulty"])
    effective_type = str(options["question_type"])
    difficulty_score = float(options["difficulty_score"])
    weak_points = list(options["weak_points"])
    prompt_safe_hints = dict(options["prompt_safe_hints"])

    extra_gen_kwargs: dict[str, object] = {}
    if prompt_safe_hints:
        extra_gen_kwargs["preference_hints"] = prompt_safe_hints

    quiz_response = await generate_question(
        req.document_id,
        req.description,
        req.count,
        effective_difficulty,
        effective_type,
        difficulty_score=difficulty_score,
        weak_points=weak_points,
        owner_id=req.user_id,
        **extra_gen_kwargs,
    )
    questions = getattr(quiz_response, "questions", None)
    if not isinstance(questions, list):
        raise InvalidQuizResponseError("模型题目响应结构无效")
    validate_provider_questions(questions, effective_type)

    session_id = str(uuid.uuid4())
    session = QuizSession(
        session_id=session_id,
        document_id=req.document_id,
        user_id=req.user_id,
        questions=questions,
        user_answers=[],
        status="active",
    )
    bind_prepared_provenance(
        session,
        build_standard_quiz_provenance(session=session, quiz=quiz_response),
    )
    return session


async def start_session(req: SessionStartRequest) -> tuple[str, list[QuestionView]]:
    """Legacy in-memory start used by Adaptive/Tutor-oriented callers."""
    session = await prepare_session(req)
    sessions[session.session_id] = session
    return session.session_id, question_views(session)


async def apply_answer_to_session(
    session: QuizSession,
    answer: str,
    *,
    question_index: int | None = None,
    before_commit: Callable[[], Awaitable[None]] | None = None,
) -> AnswerResult:
    """Validate and append one answer to an explicitly owned session object."""
    if session.status != "active":
        raise SessionConflictError("Session is not accepting answers")

    current_index = len(session.user_answers)
    if current_index >= len(session.questions):
        raise SessionConflictError("All questions already answered")
    if question_index is not None and question_index != current_index:
        raise SessionConflictError("Question index no longer matches session state")

    if before_commit is not None:
        await before_commit()
    session.user_answers.append(answer)

    is_last = len(session.user_answers) == len(session.questions)
    if is_last:
        session.status = "completed"

    return answer_result_for_index(session, current_index)


def answer_result_for_index(session: QuizSession, index: int) -> AnswerResult:
    """Reconstruct the canonical submit response for an already stored answer."""
    if index < 0 or index >= len(session.user_answers) or index >= len(session.questions):
        raise SessionConflictError("Answer index is not present in session")
    question = session.questions[index]
    answer = session.user_answers[index]
    requires_semantic_grading = question.type == "short_answer"
    correct = None if requires_semantic_grading else answers_match(question, answer)
    is_last = index == len(session.questions) - 1
    return AnswerResult(
        evaluation_status=("pending_ai" if requires_semantic_grading else "final"),
        correct=correct,
        correct_answer=None if requires_semantic_grading else question.answer,
        explanation=None if requires_semantic_grading else question.explanation,
        is_last=is_last,
        next_index=index + 1 if not is_last else None,
    )


async def submit_answer(
    session_id: str,
    answer: str,
    *,
    question_index: int | None = None,
    before_commit: Callable[[], Awaitable[None]] | None = None,
) -> AnswerResult:
    session = sessions.get(session_id)
    if not session:
        raise SessionNotFoundError(f"Session {session_id} not found")
    response = await apply_answer_to_session(
        session,
        answer,
        question_index=question_index,
        before_commit=before_commit,
    )
    if response.is_last:
        # 画像写回统一使用 memory bank API；失败时不影响答题结果返回。
        if not any(question.type == "short_answer" for question in session.questions):
            try:
                await _write_back_profile(session, session_id)
                session.profile_written = True
            except Exception as e:
                logger.warning(
                    "[session] 画像写回失败（不影响答题结果）: error_type=%s",
                    type(e).__name__,
                )

    return response


async def write_objective_profile(
    session: QuizSession,
    session_id: str,
    *,
    session_origin: str = "standard",
    question_provenance=None,
) -> None:
    """会话完成后把成绩写回画像（session_briefs / error_log / mastery EMA / weak_points / SRS）。

    与 adapt_writer 走同一套 commit_learning_memory，
    保证两条轨道（/session/* 与 /agent/stream grade）的记忆口径一致。
    本轨道为字符串比较批改；有服务端核验的 concept_target 时按知识点归因，
    否则错题继续以题干截断兜底。
    """
    grades = []
    correct_count = 0
    verified_targets = target_by_question_index(
        question_provenance,
        session=session,
    )
    for i, (q, ua) in enumerate(zip(session.questions, session.user_answers)):
        is_correct = answers_match(q, ua)
        correct_count += is_correct
        grades.append(
            QuestionGrade(
                index=i,
                question=q.question,
                user_answer=ua,
                correct_answer=q.answer,
                is_correct=is_correct,
                ai_feedback=None if is_correct else q.explanation,
                knowledge_gap=(
                    None
                    if is_correct
                    else verified_targets.get(i, q.question[:40])
                ),
            )
        )
    total = len(session.questions)
    report = GradingReport(
        session_id=session_id,
        total=total,
        correct=correct_count,
        score=round(correct_count / total, 2) if total else 0.0,
        grades=grades,
    )

    def mark_written() -> None:
        session.profile_written = True
        session.review_schedule_written = True

    await commit_learning_memory(
        session.user_id,
        report,
        session.document_id,
        questions=session.questions,
        session_origin=session_origin,
        question_provenance=question_provenance,
        on_core_written=mark_written,
    )


async def _write_back_profile(session: QuizSession, session_id: str) -> None:
    """Backward-compatible legacy hook used by in-memory session tests/callers."""
    await write_objective_profile(session, session_id)


def build_result(session: QuizSession) -> SessionResult:
    """Build the public completed result from an explicitly supplied session."""
    if session.status != "completed":
        raise SessionConflictError("Session not completed")

    details = []
    correct_count = 0
    incorrect_count = 0
    pending_count = 0
    cached_grades = (
        {grade.index: grade for grade in session.grading_report.grades}
        if session.grading_report is not None
        else {}
    )
    for i, (q, user_ans) in enumerate(zip(session.questions, session.user_answers)):
        cached_grade = cached_grades.get(i)
        if cached_grade is not None:
            is_correct: bool | None = cached_grade.is_correct
            evaluation_status = "final"
        elif q.type == "short_answer":
            is_correct = None
            evaluation_status = "pending_ai"
        else:
            is_correct = answers_match(q, user_ans)
            evaluation_status = "final"

        if is_correct is True:
            correct_count += 1
        elif is_correct is False:
            incorrect_count += 1
        else:
            pending_count += 1
        details.append(
            {
                "index": i,
                "question": q.question,
                "user_answer": user_ans,
                "correct_answer": q.answer if evaluation_status == "final" else None,
                "correct": is_correct,
                "explanation": q.explanation if evaluation_status == "final" else None,
                "evaluation_status": evaluation_status,
            }
        )

    total = len(session.questions)
    return SessionResult(
        session_id=session.session_id,
        document_id=session.document_id,
        total=total,
        correct=correct_count,
        incorrect=incorrect_count,
        pending=pending_count,
        score=(
            session.grading_report.score
            if session.grading_report is not None
            else round(correct_count / total, 2)
            if total > 0 and pending_count == 0
            else None
        ),
        details=details,
    )


async def get_result(session_id: str) -> SessionResult:
    """Legacy result wrapper for the in-memory Adaptive/Tutor cache."""
    session = sessions.get(session_id)
    if not session:
        raise SessionNotFoundError(f"Session {session_id} not found")
    return build_result(session)
