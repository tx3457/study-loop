"""Isolated integration server for real frontend-backend E2E verification.

Reuses ``main.app`` (real auth, lifespan, PostgreSQL, Chroma, business logic)
while replacing only upstream OpenAI model/embedding/classifier SDK clients
with deterministic in-process fakes.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import threading
from types import SimpleNamespace
from typing import TypedDict

if os.getenv("STUDYLOOP_E2E_ISOLATED") != "1":
    raise RuntimeError(
        "scripts.integration_server can only be imported when STUDYLOOP_E2E_ISOLATED=1"
    )

from fastapi import Depends  # noqa: E402

import main  # noqa: E402
from models.grader import AIFeedback  # noqa: E402
from models.learning_path import (  # noqa: E402
    CompressedReport,
    LearningPathWire,
    LearningStageWire,
    PathBrief,
    PathCritique,
)
from models.quiz import Question, QuizResponse  # noqa: E402
from models.report import TopicMastery, _ReportCore  # noqa: E402
from services import llm as llm_service  # noqa: E402
from services import provider_health as provider_health_service  # noqa: E402
from services import vectorstore as vectorstore_service  # noqa: E402
from services.auth import require_user_id  # noqa: E402
from services.injection import _InjectionVerdict  # noqa: E402
from services.provider_config import load_provider_configs  # noqa: E402
from services.request_context import current_request_path  # noqa: E402

_EMBED_DIM = 16
_GAP_LABEL = "RRF 融合权重与倒数排名"
_LOCK = threading.Lock()


class _Stats(TypedDict):
    total_parse_calls: int
    chat_calls: int
    embed_calls: int
    by_format: dict[str, int]
    quiz_calls: list[dict]


_STATS: _Stats = {
    "total_parse_calls": 0,
    "chat_calls": 0,
    "embed_calls": 0,
    "by_format": {},
    "quiz_calls": [],
}

_CHOICE_BANK: tuple[tuple[str, list[str], str, str, str], ...] = (
    (
        "How does Reciprocal Rank Fusion (RRF) combine dense and sparse rankings?",
        [
            "Reciprocal Rank Fusion combines rankings with 1 / (k + rank)",
            "BM25 ignores term frequency during lexical scoring",
            "Dense retrieval only matches exact keywords",
            "SM-2 replaces all vector indexes",
        ],
        "Reciprocal Rank Fusion combines rankings with 1 / (k + rank)",
        "RRF merges dense and BM25 rankings using 1 / (k + rank) where k is 60.",
        "Reciprocal Rank Fusion combines dense and sparse rankings with score 1 / (k + rank) where k is 60.",
    ),
    (
        "What signals does BM25 use for lexical scoring?",
        [
            "Term frequency saturation and inverse document frequency",
            "Random projection weights only",
            "Image OCR confidence scores",
            "Browser session storage keys",
        ],
        "Term frequency saturation and inverse document frequency",
        "BM25 ranks lexical matches with term frequency saturation and IDF.",
        "BM25 scores exact lexical matches using term frequency saturation and inverse document frequency.",
    ),
    (
        "How does spaced repetition schedule review intervals in the document?",
        [
            "Using SM-2 easiness factor updates after each recall",
            "By deleting documents after one quiz",
            "By skipping wrong questions permanently",
            "By disabling vector search",
        ],
        "Using SM-2 easiness factor updates after each recall",
        "SM-2 updates easiness factors after recall to schedule review intervals.",
        "Spaced repetition schedules review intervals using SM-2 easiness factor updates after each recall.",
    ),
)


def _deterministic_vector(text: str) -> list[float]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    raw = [((digest[i] - 127.5) / 127.5) for i in range(_EMBED_DIM)]
    norm = math.sqrt(sum(v * v for v in raw))
    if norm == 0.0:
        return [1.0] + [0.0] * (_EMBED_DIM - 1)
    return [round(v / norm, 6) for v in raw]


def _user_text(messages: list) -> str:
    parts = [
        str(m.get("content", ""))
        for m in messages
        if isinstance(m, dict) and m.get("role") == "user"
    ]
    return "\n".join(parts)


def _extract_doc_id(text: str) -> str:
    for pattern in (r"document_id=([^\s\n]+)", r"文档 ID：([^\s\n]+)"):
        match = re.search(pattern, text)
        if match:
            return match.group(1).strip()
    return "synthetic.pdf"


def _build_quiz_response(user_text: str) -> QuizResponse:
    count_match = re.search(r"数量：(\d+)", user_text)
    type_match = re.search(r"道\s*(choice|true_false|short_answer)\s*题", user_text)
    weak_match = re.search(r"用户薄弱知识点（优先围绕这些知识点出题）：([^\n]+)", user_text)

    count = max(1, min(int(count_match.group(1)) if count_match else 3, 10))
    qtype = type_match.group(1) if type_match else "choice"
    weak_points = (
        [item.strip() for item in weak_match.group(1).split("、") if item.strip()]
        if weak_match
        else []
    )
    with _LOCK:
        _STATS["quiz_calls"].append(
            {
                "path": current_request_path(),
                "count": count,
                "question_type": qtype,
                "targeted_weak_points": weak_points,
            }
        )

    questions: list[Question] = []
    for idx in range(count):
        stem, options, answer, explanation, source = _CHOICE_BANK[idx % len(_CHOICE_BANK)]
        suffix = f" ({idx + 1})" if idx >= len(_CHOICE_BANK) else ""
        if qtype == "true_false":
            questions.append(
                Question(
                    question=f"True or false: {answer}{suffix}",
                    options=["正确", "错误"],
                    answer="正确",
                    explanation=explanation,
                    source=source,
                    type="true_false",
                )
            )
        elif qtype == "short_answer":
            questions.append(
                Question(
                    question=f"{stem}{suffix}",
                    options=[],
                    answer=answer,
                    explanation=explanation,
                    source=source,
                    type="short_answer",
                )
            )
        else:
            questions.append(
                Question(
                    question=f"{stem}{suffix}",
                    options=list(options),
                    answer=answer,
                    explanation=explanation,
                    source=source,
                    type="choice",
                )
            )
    return QuizResponse(questions=questions)


def _route_structured(response_format, messages: list):
    text = _user_text(messages)
    if response_format is PathBrief:
        return PathBrief(
            title="Hybrid Retrieval Mastery",
            scope="Hybrid retrieval, RRF, and spaced repetition",
            level="intermediate",
            target_count=3,
            keywords=["Hybrid Retrieval", "BM25", "Reciprocal Rank Fusion"],
        )
    if response_format is CompressedReport:
        return CompressedReport(
            summary=(
                "Covers dense vector retrieval, BM25 lexical scoring, "
                "Reciprocal Rank Fusion (RRF), and SM-2 spaced repetition."
            ),
            key_concepts=["Hybrid Retrieval", "BM25", "Reciprocal Rank Fusion", "SM-2"],
            suggested_stage_count=3,
        )
    if response_format is LearningPathWire:
        doc_id = _extract_doc_id(text)
        return LearningPathWire(
            document_id=doc_id,
            title="Hybrid Retrieval Mastery",
            total_stages=3,
            stages=[
                LearningStageWire(
                    stage=1,
                    title="Hybrid Retrieval & RRF Foundations",
                    topics=["BM25", "Reciprocal Rank Fusion"],
                    description="Master dense retrieval, BM25 lexical scoring, and Reciprocal Rank Fusion.",
                    estimated_minutes=15,
                ),
                LearningStageWire(
                    stage=2,
                    title="Spaced Repetition Scheduling",
                    topics=["SM-2", "Review Intervals"],
                    description="Understand SM-2 easiness factor updates and review intervals.",
                    estimated_minutes=15,
                ),
                LearningStageWire(
                    stage=3,
                    title="Adaptive Error Resolution",
                    topics=["Knowledge Gaps", "Repractice"],
                    description="Use structured grading and wrong-question repractice to resolve gaps.",
                    estimated_minutes=20,
                ),
            ],
        )
    if response_format is PathCritique:
        return PathCritique(
            overall_score=0.92,
            issues=[],
            needs_revision=False,
            revision_hints="",
        )
    if response_format is QuizResponse:
        return _build_quiz_response(text)
    if response_format is AIFeedback:
        return AIFeedback(
            is_correct=False,
            feedback="RRF 使用 1 / (k + rank) 融合稠密与稀疏排序，而不是忽略词频。",
            knowledge_gap=_GAP_LABEL,
        )
    if response_format is _ReportCore:
        return _ReportCore(
            topic_mastery=[
                TopicMastery(
                    topic="Reciprocal Rank Fusion",
                    mastery_pct=66.7,
                    question_count=3,
                    correct_count=2,
                )
            ],
            strengths=["BM25", "SM-2"],
            weaknesses=[_GAP_LABEL],
            recommendations=[
                "复习 RRF 倒数排名融合公式 1 / (k + rank)",
                "重练错题以巩固混合检索概念",
                "对比 BM25 与向量检索的互补性",
            ],
            summary="整体掌握良好，需重点巩固 RRF 倒数排名融合原理。",
        )
    if response_format is _InjectionVerdict:
        return _InjectionVerdict(is_injection=False, reason="")
    raise RuntimeError(f"Unsupported synthetic response_format: {response_format!r}")


class _SyntheticCompletions:
    async def parse(self, *, messages: list, response_format, **kwargs):
        del kwargs
        parsed = _route_structured(response_format, messages)
        fmt_name = getattr(response_format, "__name__", str(response_format))
        with _LOCK:
            _STATS["total_parse_calls"] = int(_STATS["total_parse_calls"]) + 1
            by_format = _STATS["by_format"]
            by_format[fmt_name] = int(by_format.get(fmt_name, 0)) + 1
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(parsed=parsed, content=None, refusal=None),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=32, completion_tokens=24),
        )

    async def create(self, *, messages: list, **kwargs):
        del kwargs
        with _LOCK:
            _STATS["chat_calls"] = int(_STATS["chat_calls"]) + 1
        text = _user_text(messages).strip() or "Hybrid retrieval and RRF"
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(
                        content=f"Hybrid retrieval combines BM25 and dense vectors for: {text[:120]}",
                        refusal=None,
                        tool_calls=None,
                    ),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=24, completion_tokens=16),
        )


class _SyntheticEmbeddings:
    async def create(self, *, input: list[str], **kwargs):
        del kwargs
        texts = [input] if isinstance(input, str) else list(input)
        with _LOCK:
            _STATS["embed_calls"] = int(_STATS["embed_calls"]) + 1
        data = [
            SimpleNamespace(index=i, embedding=_deterministic_vector(str(t)))
            for i, t in enumerate(texts)
        ]
        return SimpleNamespace(
            data=data,
            usage=SimpleNamespace(prompt_tokens=len(texts) * 8, total_tokens=len(texts) * 8),
        )


class _SyntheticModels:
    async def list(self):
        configs = load_provider_configs()
        model_ids = sorted({cfg.model for cfg in configs.values() if cfg.model})
        return SimpleNamespace(data=[SimpleNamespace(id=m) for m in model_ids])


class _SyntheticOpenAI:
    def __init__(self, *args, **kwargs) -> None:
        del args, kwargs
        completions = _SyntheticCompletions()
        self.chat = SimpleNamespace(completions=completions)
        self.beta = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        self.embeddings = _SyntheticEmbeddings()
        self.models = _SyntheticModels()

    async def close(self) -> None:
        return None


def _install_synthetic_providers() -> None:
    for managed in (
        llm_service._client,
        llm_service.structured_client,
        vectorstore_service.client,
    ):
        managed._client_factory = _SyntheticOpenAI
        managed._client = None

    provider_health_service.provider_health_checker._client_factory = lambda *args, **kwargs: (
        _SyntheticOpenAI()
    )
    provider_health_service.provider_health_checker.clear_cache()


_install_synthetic_providers()
app = main.app


@app.get("/__e2e__/stats", dependencies=[Depends(require_user_id)])
async def e2e_stats():
    """Read-only synthetic model call counters for E2E deduplication assertions."""
    with _LOCK:
        return {
            "total_parse_calls": _STATS["total_parse_calls"],
            "chat_calls": _STATS["chat_calls"],
            "embed_calls": _STATS["embed_calls"],
            "by_format": dict(_STATS["by_format"]),
            "quiz_calls": list(_STATS["quiz_calls"]),
        }
