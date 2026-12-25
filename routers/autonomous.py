"""
Autonomous Agent 端点：ReAct + HITL

── 设计 ────────────────────────────────────────────────────────────────────
- 真 ReAct：LLM 全权决定每轮动作（含"不调工具"）
- finalize(reason, final_answer)：LLM 主动声明结束 + 给理由（explicit > implicit）
- ask_user(question)：LLM 卡住时求助用户，触发两段式 HITL
- 每轮 inject [Current state] summary：LLM 不健忘
- plan 降级为可选 hint：短 query 跳过 plan，省一次 LLM call

── 两段式 HITL 协议（ask_user）──────────────────────────────────────────────
  Step 1: POST /agent/autonomous
          → LLM 调 ask_user → 响应 awaiting_user_input=True + conversation_id + question
  Step 2: 前端弹框，用户输入答案
  Step 3: POST /agent/autonomous/continue
          → 携带 conversation_id + user_reply → 后端恢复 messages 继续 ReAct loop

"""
import asyncio
import hashlib
import json
import logging
import uuid
from typing import Awaitable, Callable, Optional

from fastapi import Depends, APIRouter, Header, HTTPException, Path as ApiPath
from pydantic import BaseModel, Field, ValidationError, model_serializer, model_validator

from models.citation import CitationView, GroundingStatus
from models.knowledge_evidence import KnowledgeRunState, SourceCitation
from services.auth import require_user_id
from services.citations import (
    CitationResolution,
    EvidenceRegistry,
    collect_search_evidence,
    resolve_citations,
)
from services.autonomous_sessions import (
    AutonomousSessionStore,
    SessionCapacityError,
    SessionPayloadTooLargeError,
)
from services.autonomous_plan import generate_plan
from services.autonomous_snapshot import (
    MAX_AUTONOMOUS_ROUNDS,
    AutonomousSession,
    StepRecord,
    AskUserArgs as _AskUserArgs,
    FinalizeArgs as _FinalizeArgs,
    current_registry_sha256 as _current_registry_sha256,
    pending_ask_question as _pending_ask_question,
    public_plan as _public_plan,
    public_steps as _public_steps,
    session_from_payload as _session_from_payload,
    session_to_payload as _session_to_payload,
)
from services.context_control import (
    ContextControlError,
    ContextPolicy,
    ModelOutputTruncatedError,
    accept_model_response,
    prepare_model_context,
)
from services.injection import check_injection, check_output_leak
from services.knowledge_agent import KnowledgeAgentContext, KNOWLEDGE_SYSTEM_PROMPT
from services.learner_preferences import get_control_revision
from services.idempotency import (
    IdempotencyConflictError,
    ReceiptLease,
    abort_idempotency_claim,
    normalize_idempotency_key,
    request_fingerprint,
    request_idempotency,
)
from services.llm import EmptyModelOutputError, _client as _client, llm_chat
from services.provider_config import resolve_context_policy
from services.react_controls import (
    CONTROL_TOOL_NAMES,
    build_control_tools,
    build_react_decision_prompt,
    build_react_system_prompt,
)
from services.tools import (
    AGENT_WEB_SEARCH_ACTIVE,
    DOCUMENT_EVIDENCE_TOOLS,
    DOCUMENT_NAVIGATION_TOOLS_ACTIVE,
    DOCUMENT_OUTLINE_TOOL_ACTIVE,
    WEB_SEARCH_ARGUMENT,
    get_read_only_tool_capabilities,
    get_tool_definitions,
    is_web_chunk_id,
    web_search_backend_ready,
)
from services.tool_registry import SideEffectAmbiguousError, tool_registry
from services.tool_loop import TruncatedModelOutputError, run_tool_round
from services.tool_scope import (
    RequestToolScope,
    ToolResultProvenance,
    build_business_tool_scope_guard,
)
from services.vectorstore import NotFoundError, ensure_document_available

router = APIRouter()
logger = logging.getLogger(__name__)

_RESPONSE_SCHEMA_VERSION = 2
PLAN_SKIP_QUERY_LEN = 80               # 短于此长度的 query 跳过 plan 阶段
_GROUNDING_ABSTENTION = "现有检索证据不足，无法提供满足完整引用约束的回答。"
_KNOWLEDGE_CONTROL_TOOL_NAMES = {"ask_user"}
_KNOWLEDGE_JSON_RESPONSE_FORMAT = {"type": "json_object"}


def _empty_model_output_detail(exc: EmptyModelOutputError, *, before_dispatch: bool) -> str:
    suffix = "未执行或发布结果" if before_dispatch else "未发布回答"
    if exc.reason == "refusal":
        return f"模型明确拒绝生成回答，{suffix}；请调整问题后重试"
    if exc.reason == "content_filter":
        return f"模型响应被内容过滤，{suffix}；请调整问题后重试"
    return f"模型返回空响应，{suffix}；请重试"


def _knowledge_retrieval_ready(steps: list[StepRecord]) -> bool:
    return any(
        step.tool_name in {"search_knowledge_base", "fetch_web"}
        and step.blocked_reason is None
        for step in steps
    )


def _knowledge_decision_prompt(state_summary: str, *, retrieval_ready: bool) -> str:
    if not retrieval_ready:
        instruction = (
            "尚未完成证据检索。必须调用 search_knowledge_base 或 fetch_web；"
            "缺少必要用户信息时可调用 ask_user。此阶段不得直接回答或弃答。"
        )
    else:
        instruction = (
            "证据检索阶段已完成。可以继续调用只读工具或 ask_user；若要结束，"
            "直接返回一个完整 JSON 对象，且只能包含 final_answer(string)、"
            "reason(string)、citation_ids(array)、abstained(boolean)。"
            "final_answer 是唯一面向用户的完整答案，必须覆盖用户的每个子问题，"
            "不能只给标题、引言或稍后回答的承诺。citation_ids 必须来自本轮真实 "
            "evidence_id，且只能引用实际支持回答的证据。材料无关或不足时设置 "
            "abstained=true；材料本身没有答案不要求调用 ask_user。"
        )
    return f"[Current state]\n{state_summary}\n\n{instruction}"


def _knowledge_state_summary(
    context: KnowledgeAgentContext,
    steps: list[StepRecord],
    round_idx: int,
) -> str:
    trusted_names = context.state.tool_names() | {"ask_user"}
    recent_tools = [
        step.tool_name for step in steps
        if step.tool_name in trusted_names
    ][-8:]
    evidence_ids = list(context.state.evidence)[-64:]
    return (
        f"轮次：{round_idx + 1}/{MAX_AUTONOMOUS_ROUNDS}\n"
        f"已记录工具：{recent_tools}\n"
        f"可引用 evidence_ids：{evidence_ids}"
    )


def _parse_knowledge_answer(content: str, *, retrieval_ready: bool) -> _FinalizeArgs:
    if not retrieval_ready:
        raise HTTPException(
            status_code=503,
            detail="模型在成功检索证据前尝试结束回答，未发布结果；请重试",
        )
    try:
        return _FinalizeArgs.model_validate_json(content)
    except ValidationError:
        raise HTTPException(
            status_code=503,
            detail="模型未返回符合严格契约的完整 JSON 回答，未发布结果；请重试",
        ) from None

# 业务工具白名单由 run_tool_round 从 ToolRegistry 派生，不在路由中硬编码。


# 控制工具不进 ToolRegistry，由 ReAct loop 本地处理。
_CONTROL_TOOLS = build_control_tools(
    ask_user_resume_hint="调用后循环会暂停，等用户回答后通过 /agent/autonomous/continue 续跑。"
)
_REACT_SYSTEM = build_react_system_prompt(
    navigation_tools=DOCUMENT_NAVIGATION_TOOLS_ACTIVE,
    outline_tool=DOCUMENT_OUTLINE_TOOL_ACTIVE,
    web_search=AGENT_WEB_SEARCH_ACTIVE,
)


def _web_search_offered(registry, run_id: str, *, grounding_required: bool) -> bool:
    """Whether this round offers search_document's include_web.

    One decision drives both the schema shown to the model and the registry's
    allowed_gated_arguments, so the model can only use what it was shown.
    Never in strict grounding (web text is not document evidence), never
    without the live search backend, and at most once per run: not after taint
    or after any earlier attempt, whatever it returned.
    """
    return (
        AGENT_WEB_SEARCH_ACTIVE
        and not grounding_required
        and web_search_backend_ready()
        and not registry.has_untrusted_content(run_id)
        and not registry.has_gated_attempt(run_id)
    )


# ═══════════════════════════════════════════════════════════════════════════
# Session State（HITL 中断后续跑用）
# ═══════════════════════════════════════════════════════════════════════════
autonomous_sessions = AutonomousSessionStore.from_environment()


# ═══════════════════════════════════════════════════════════════════════════
# 请求 / 响应模型
# ═══════════════════════════════════════════════════════════════════════════
class AutonomousRequest(BaseModel):
    retrieval_only: bool = Field(default=False, strict=True)
    query: str = Field(
        ..., min_length=1, max_length=8000, description="用户自然语言学习目标"
    )
    user_id: str = Field(
        default="default", min_length=1, max_length=128, description="用户 ID"
    )
    document_id: Optional[str] = Field(
        default=None, max_length=512, description="可选文档 ID"
    )
    grounding_required: bool = Field(
        default=False,
        description="为 true 时，文档回答必须返回本轮检索得到的有效 chunk ID，否则安全弃答。",
    )
    knowledge_base_id: Optional[str] = Field(
        default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$"
    )
    web_enabled: bool = False

    @model_serializer(mode="wrap")
    def legacy_compatible_payload(self, handler):
        payload = handler(self)
        if not self.retrieval_only:
            payload.pop("retrieval_only", None)
        if self.knowledge_base_id is None:
            payload.pop("knowledge_base_id", None)
            payload.pop("web_enabled", None)
        return payload

    @model_validator(mode="after")
    def require_document_for_strict_grounding(self):
        if self.retrieval_only and (self.web_enabled or not (self.document_id or self.knowledge_base_id)):
            raise ValueError("只读检索必须绑定本地资料且关闭联网")
        if self.retrieval_only:
            self.grounding_required = True
        if self.knowledge_base_id is not None:
            if not self.knowledge_base_id.strip() or self.document_id is not None:
                raise ValueError("knowledge_base_id and document_id are exclusive")
            self.grounding_required = True
        elif self.web_enabled:
            raise ValueError("web_enabled requires a knowledge_base_id")
        if not self.query.strip():
            raise ValueError("query must not be blank")
        if not self.user_id.strip():
            raise ValueError("user_id must not be blank")
        if self.document_id is not None and not self.document_id.strip():
            raise ValueError("document_id must not be blank when supplied")
        if self.grounding_required and not self.knowledge_base_id and (
            self.document_id is None or not self.document_id.strip()
        ):
            raise ValueError("grounding_required requires a document_id")
        return self


class ContinueRequest(BaseModel):
    conversation_id: str = Field(
        ..., min_length=1, max_length=128,
        description="ask_user 时返回的 conversation_id",
    )
    user_reply: str = Field(
        ..., min_length=1, max_length=8000,
        description="用户对 ask_user 问题的回答",
    )

    @model_validator(mode="after")
    def require_nonblank_values(self):
        if not self.conversation_id.strip():
            raise ValueError("conversation_id must not be blank")
        if not self.user_reply.strip():
            raise ValueError("user_reply must not be blank")
        return self


class AutonomousResponse(BaseModel):
    response_schema_version: int = Field(
        default=_RESPONSE_SCHEMA_VERSION,
        ge=1,
        le=_RESPONSE_SCHEMA_VERSION,
    )
    plan: list[str] = Field(default_factory=list, description="可选的 plan 步骤列表（短 query 时为空）")
    steps: list[StepRecord] = Field(default_factory=list, description="实际执行的步骤序列")
    final_answer: str = Field(default="", description="最终面向用户的回复（finalize 触发时填）")
    rounds_used: int = Field(default=0, description="实际执行轮数")
    truncated: bool = Field(default=False, description="是否触发 max_rounds 强制收尾")
    tools_called: list[str] = Field(default_factory=list, description="所有被调用的工具名（去重）")

    # HITL 字段
    awaiting_user_input: bool = Field(default=False, description="是否在等用户回答 ask_user")
    user_question: Optional[str] = Field(default=None, description="ask_user 的具体问题")
    conversation_id: Optional[str] = Field(default=None, description="续跑用 ID")

    # 范式标记
    finalize_reason: Optional[str] = Field(default=None, description="LLM 调用 finalize 时给的结束理由")

    # 可验证引用字段（向后兼容：旧客户端可忽略）
    citations: list[CitationView] = Field(default_factory=list)
    source_citations: list[SourceCitation] = Field(default_factory=list)
    knowledge_base_id: Optional[str] = None
    web_enabled: bool = False
    web_only: bool = False
    invalid_citation_ids: list[str] = Field(
        default_factory=list,
        description="兼容旧客户端的保留字段；服务端不回显模型生成的无效 ID 原文",
    )
    invalid_citation_count: int = Field(default=0, ge=0)
    abstained: bool = Field(default=False, description="是否因证据不足或安全策略而拒答")
    grounding_status: GroundingStatus = Field(default=GroundingStatus.NOT_REQUESTED)
    grounding_required: bool = Field(default=False, description="本轮实际采用的引用约束")
    grounding_document_id: Optional[str] = Field(
        default=None,
        description="本轮工具的 document_id 参数被锁定到此值；为空表示未指定单文档范围",
    )


async def _validate_replayed_response(
    response_payload: dict, *, knowledge_owner_id: str | None = None,
) -> AutonomousResponse:
    """Validate durable responses against the current public state machine."""
    raw_schema_version = (
        response_payload.get("response_schema_version", 1)
        if isinstance(response_payload, dict)
        else 1
    )
    if (
        not isinstance(raw_schema_version, int)
        or isinstance(raw_schema_version, bool)
        or raw_schema_version not in {1, _RESPONSE_SCHEMA_VERSION}
    ):
        raise HTTPException(status_code=410, detail="缓存响应版本无效；请重新开始")
    try:
        response = AutonomousResponse.model_validate(response_payload)
    except ValidationError as exc:
        raise HTTPException(
            status_code=410,
            detail="缓存响应格式无效；请重新开始",
        ) from exc
    if response.knowledge_base_id is not None:
        return await _validate_knowledge_replayed_response(response, owner_id=knowledge_owner_id)
    if response.web_enabled or response.source_citations or response.web_only:
        raise HTTPException(410, "缓存响应包含未经授权的知识库来源")
    citation_payload_invalid = any(
        not citation.chunk_id.strip()
        or not citation.document_id.strip()
        or not citation.snippet.strip()
        for citation in response.citations
    )
    legacy_unverifiable_citations = (
        raw_schema_version == 1 and bool(response.citations)
    )
    citation_scope_missing = bool(response.citations) and not (
        response.grounding_document_id
        and response.grounding_document_id.strip()
    )
    scope_mismatch = any(
        citation.document_id != response.grounding_document_id
        for citation in response.citations
    )
    strict_scope_missing = (
        response.grounding_required
        and (
            not response.grounding_document_id
            or not response.grounding_document_id.strip()
        )
    )
    if (
        citation_payload_invalid
        or legacy_unverifiable_citations
        or citation_scope_missing
        or scope_mismatch
        or strict_scope_missing
    ):
        raise HTTPException(
            status_code=410,
            detail="缓存引用无法通过当前范围校验；请重新开始",
        )
    if response.user_question is not None and check_output_leak(
        response.user_question
    )[0]:
        raise HTTPException(
            status_code=410,
            detail="缓存的暂停问题未通过当前安全检查；请重新开始",
        )
    legacy_invalid_ids = list(response.invalid_citation_ids)
    updates = {
        "response_schema_version": _RESPONSE_SCHEMA_VERSION,
        "plan": [] if response.abstained else _public_plan(response.plan),
        "steps": _public_steps(response.steps, redact_details=response.abstained),
        "invalid_citation_count": max(
            response.invalid_citation_count,
            len(response.invalid_citation_ids),
        ),
        "invalid_citation_ids": [],
    }
    replay_leaked = check_output_leak(
        f"{response.final_answer}\n{response.finalize_reason or ''}"
    )[0] or any(
        check_output_leak(citation.model_dump_json())[0]
        for citation in response.citations
    )
    if replay_leaked:
        updates.update({
            "final_answer": "输出包含敏感信息已拦截。",
            "finalize_reason": "output_leak_blocked",
            "abstained": True,
            "grounding_status": GroundingStatus.ABSTAINED,
            "citations": [],
            "plan": [],
            "steps": _public_steps(response.steps, redact_details=True),
        })
    elif legacy_invalid_ids:
        # Older receipts allowed mixed valid/invalid IDs. They cannot be safely
        # replayed under the current strict contract because the unsupported
        # claim-to-ID relationship was never recorded.
        updates.update({
            "final_answer": _GROUNDING_ABSTENTION,
            "finalize_reason": "legacy_invalid_citation_replay",
            "abstained": True,
            "grounding_status": GroundingStatus.ABSTAINED,
            "citations": [],
            "plan": [],
            "steps": _public_steps(response.steps, redact_details=True),
        })
    elif response.abstained:
        safe_reasons = {
            "input_safety_blocked",
            "output_leak_blocked",
            "model_abstained",
            "grounding_required_with_invalid_citation",
            "grounding_required_without_valid_citation",
            "grounding_required_without_document_citation",
            "legacy_invalid_citation_replay",
        }
        fixed_answers = {
            "input_safety_blocked": "输入安全检查未通过。请修改目标后重试。",
            "output_leak_blocked": "输出包含敏感信息已拦截。",
        }
        updates.update({
            "final_answer": fixed_answers.get(
                response.finalize_reason, _GROUNDING_ABSTENTION
            ),
            "finalize_reason": (
                response.finalize_reason
                if response.finalize_reason in safe_reasons
                else "legacy_abstained"
            ),
            "citations": [],
            "grounding_status": GroundingStatus.ABSTAINED,
        })
    response = response.model_copy(update=updates)

    if response.awaiting_user_input:
        pending_contract_invalid = (
            response.user_question is None
            or not response.user_question.strip()
            or response.conversation_id is None
            or not response.conversation_id.strip()
            or bool(response.final_answer.strip())
            or response.finalize_reason is not None
            or response.abstained
            or bool(response.citations)
            or response.invalid_citation_count != 0
            or bool(response.invalid_citation_ids)
        )
        if pending_contract_invalid:
            raise HTTPException(
                status_code=410,
                detail="缓存的暂停响应状态不一致；请重新开始",
            )

        inspection = await autonomous_sessions.inspect(
            response.conversation_id,
            **({"owner_id": knowledge_owner_id} if knowledge_owner_id is not None else {}),
        )
        if inspection is None:
            raise HTTPException(
                status_code=410,
                detail="暂停会话已过期；请使用新的 Idempotency-Key 重新开始",
            )
        if inspection.state == "in_flight":
            raise HTTPException(
                status_code=409, detail="conversation 正在续跑，请稍后重试"
            )
        if inspection.state != "paused":
            raise HTTPException(
                status_code=410,
                detail="暂停会话状态无效；请重新开始",
            )
        try:
            session = _session_from_payload(
                response.conversation_id, inspection.payload
            )
        except (TypeError, ValueError, ValidationError) as exc:
            raise HTTPException(
                status_code=410,
                detail="暂停会话快照无效；请重新开始",
            ) from exc

        if response.user_question != _session_question(session):
            raise HTTPException(
                status_code=410,
                detail="缓存的暂停问题与会话快照不一致；请重新开始",
            )

        expected_status = (
            GroundingStatus.PENDING
            if session.grounding_required
            else GroundingStatus.NOT_REQUESTED
        )
        if raw_schema_version == 1:
            response = response.model_copy(update={
                "grounding_required": session.grounding_required,
                "grounding_document_id": session.document_id,
                "grounding_status": expected_status,
            })
        elif (
            response.grounding_required != session.grounding_required
            or response.grounding_document_id != session.document_id
            or response.grounding_status != expected_status
        ):
            raise HTTPException(
                status_code=410,
                detail="缓存的暂停响应与会话范围不一致；请重新开始",
            )
        return response

    if (
        response.user_question is not None
        or response.conversation_id is not None
        or response.grounding_status == GroundingStatus.PENDING
    ):
        raise HTTPException(
            status_code=410,
            detail="缓存的终态响应包含暂停字段；请重新开始",
        )

    if response.grounding_required:
        grounded_terminal = (
            not response.abstained
            and bool(response.citations)
            and response.invalid_citation_count == 0
            and response.grounding_status == GroundingStatus.CITATION_IDS_VALID
        )
        abstained_terminal = (
            response.abstained
            and not response.citations
            and response.grounding_status == GroundingStatus.ABSTAINED
        )
        if not (grounded_terminal or abstained_terminal):
            raise HTTPException(
                status_code=410,
                detail="缓存响应不满足严格引用契约；请重新开始",
            )
    elif response.abstained:
        if response.citations or response.grounding_status != GroundingStatus.ABSTAINED:
            raise HTTPException(
                status_code=410,
                detail="缓存的拒答状态不一致；请重新开始",
            )
    elif response.citations:
        if response.grounding_status != GroundingStatus.CITATION_IDS_VALID:
            raise HTTPException(
                status_code=410,
                detail="缓存的引用状态不一致；请重新开始",
            )
    elif response.grounding_status != GroundingStatus.NOT_REQUESTED:
        raise HTTPException(
            status_code=410,
            detail="缓存的引用状态无效；请重新开始",
        )
    return response


async def _validate_knowledge_replayed_response(
    response: AutonomousResponse, *, owner_id: str | None = None,
) -> AutonomousResponse:
    """Validate additive KB responses without relaxing the legacy replay contract."""
    if not response.grounding_required or response.grounding_document_id or response.citations:
        raise HTTPException(410, "缓存知识库范围无效；请重新开始")
    for citation in response.source_citations:
        if (
            citation.kind == "kb_chunk" and citation.knowledge_base_id != response.knowledge_base_id
        ) or (citation.kind == "web_snapshot" and not response.web_enabled):
            raise HTTPException(410, "缓存引用超出知识库范围")
    names = {"search_knowledge_base"}
    if response.web_enabled:
        names.update({"search_web", "fetch_web"})
    if response.awaiting_user_input:
        if (not response.conversation_id or not response.user_question or response.final_answer
                or response.finalize_reason is not None or response.abstained
                or response.source_citations or response.invalid_citation_count
                or response.invalid_citation_ids or response.grounding_status != GroundingStatus.PENDING):
            raise HTTPException(410, "缓存知识库暂停状态无效")
        inspection = await autonomous_sessions.inspect(
            response.conversation_id, **({"owner_id": owner_id} if owner_id is not None else {}),
        )
        if inspection is None or inspection.state not in {"paused", "in_flight"}:
            raise HTTPException(410, "暂停会话已过期；请重新开始")
        if inspection.state == "in_flight":
            raise HTTPException(409, "conversation 正在续跑，请稍后重试")
        try:
            session = _session_from_payload(response.conversation_id, inspection.payload)
        except (ValueError, TypeError) as exc:
            raise HTTPException(410, "暂停会话快照无效") from exc
        state = session.knowledge_state
        if (state is None or state.knowledge_base_id != response.knowledge_base_id
                or state.web_enabled != response.web_enabled
                or _session_question(session) != response.user_question):
            raise HTTPException(410, "暂停会话知识库范围不一致")
        if owner_id is not None and owner_id != state.owner_id:
            raise HTTPException(404, "暂停会话不存在")
        context = KnowledgeAgentContext(state)
        if context.fingerprint() != session.registry_sha256:
            raise HTTPException(410, "暂停会话工具契约已变化")
        await context.ensure_current(verify_web=True)
    else:
        if (response.conversation_id is not None or response.user_question is not None
                or response.grounding_status == GroundingStatus.PENDING):
            raise HTTPException(410, "缓存知识库终态无效")
        if response.abstained:
            if response.source_citations or response.grounding_status != GroundingStatus.ABSTAINED:
                raise HTTPException(410, "缓存知识库弃答状态无效")
        elif (not response.source_citations or response.invalid_citation_count
              or response.invalid_citation_ids
              or response.grounding_status != GroundingStatus.CITATION_IDS_VALID):
            raise HTTPException(410, "缓存知识库回答缺少有效引用")
    leaked = check_output_leak(response.final_answer)[0] or any(
        check_output_leak(citation.model_dump_json())[0] for citation in response.source_citations
    )
    if response.user_question and check_output_leak(response.user_question)[0]:
        raise HTTPException(410, "缓存的暂停问题未通过安全检查")
    updates = {
        "steps": _public_steps(response.steps, redact_details=response.abstained or leaked,
                               business_tool_names=names),
        "plan": [] if response.abstained or leaked else _public_plan(response.plan),
        "web_only": bool(response.source_citations and all(
            citation.kind == "web_snapshot" for citation in response.source_citations
        )),
    }
    if not response.awaiting_user_input and not response.abstained and not leaked:
        from services.knowledge_client import knowledge_client

        historical_sources = []
        for citation in response.source_citations:
            source_status = "historical"
            if citation.kind == "kb_chunk" and owner_id is not None:
                try:
                    current = await knowledge_client.request(
                        "GET", f"/knowledge-bases/{citation.knowledge_base_id}/sources/{citation.source_version_id}",
                        owner_id=owner_id,
                    )
                    candidate = current.json().get("source_status")
                    if candidate in {"current", "historical", "deleted"}:
                        source_status = candidate
                except HTTPException as error:
                    source_status = "deleted" if error.status_code == 404 else "unavailable"
                except (ValueError, TypeError):
                    source_status = "unavailable"
            historical_sources.append(citation.model_copy(update={"source_status": source_status}))
        updates["source_citations"] = historical_sources
    if leaked or response.abstained:
        updates.update(final_answer=_GROUNDING_ABSTENTION, source_citations=[], web_only=False,
                       abstained=True, grounding_status=GroundingStatus.ABSTAINED)
    return response.model_copy(update=updates)


def _initial_conversation_id_for_recovery_token(recovery_token: str) -> str:
    digest = hashlib.sha256(
        f"agent.autonomous:{recovery_token}".encode("utf-8")
    ).hexdigest()
    return f"conv_{digest}"


def _initial_conversation_id(receipt_lease: ReceiptLease | None) -> str | None:
    """Use a stable pause ID so an ACK-lost start can find its first snapshot."""
    if receipt_lease is None:
        return None
    return _initial_conversation_id_for_recovery_token(
        receipt_lease.recovery_token
    )


async def _abort_receipt(receipt_lease: ReceiptLease | None) -> bool:
    if receipt_lease is None:
        return False
    return await abort_idempotency_claim(request_idempotency, receipt_lease)


async def _recover_initial_pause_from_session(
    key: str,
    req: AutonomousRequest,
    *,
    recovery_token: str | None = None,
    owner_id: str | None = None,
) -> AutonomousResponse | None:
    """Repair an ACK-lost start receipt from its deterministic pause snapshot."""
    payload = req.model_dump(mode="json")
    if recovery_token is None:
        recovery_token = await request_idempotency.recovery_token(
            key,
            "agent.autonomous",
            payload,
        )
    if recovery_token is None:
        return None
    conversation_id = _initial_conversation_id_for_recovery_token(
        recovery_token
    )
    inspection = await autonomous_sessions.inspect(
        conversation_id, **({"owner_id": owner_id} if owner_id is not None else {}),
    )
    if inspection is None and owner_id is not None:
        # This ID is derived from a private receipt recovery token already bound
        # to the full authenticated initial request. Presence alone can identify
        # corruption without reading an unowned payload or mutating its lease.
        if await autonomous_sessions.exists_without_reaping(conversation_id):
            raise HTTPException(410, detail="暂停会话数据无效；请重新开始")
    if inspection is None or inspection.state != "paused":
        return None
    try:
        session = _session_from_payload(conversation_id, inspection.payload)
    except (TypeError, ValueError, ValidationError) as exc:
        logger.error(
            "[autonomous] invalid initial pause during recovery: "
            "cid_prefix=%s error_type=%s",
            conversation_id[:13],
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=410,
            detail="暂停会话数据无效；请重新开始",
        ) from exc
    response = await _validate_replayed_response(
        _paused_response(session).model_dump(mode="json"), knowledge_owner_id=owner_id,
    )
    await request_idempotency.reconcile_completed(
        key,
        "agent.autonomous",
        payload,
        response.model_dump(mode="json"),
    )
    return response


async def _recover_continue_outcome_from_session(
    key: str,
    req: ContinueRequest,
    *,
    owner_id: str | None = None,
) -> AutonomousResponse | None:
    """Repair an ACK-lost continue receipt from its completed session outcome."""
    payload = req.model_dump(mode="json")
    expected_fingerprint = request_fingerprint(
        "agent.autonomous.continue", payload
    )
    inspection = await autonomous_sessions.inspect(
        req.conversation_id, **({"owner_id": owner_id} if owner_id is not None else {}),
    )
    if (
        inspection is None
        or inspection.state != "completed"
        or inspection.outcome is None
        or inspection.continue_fingerprint != expected_fingerprint
    ):
        return None
    response = await _validate_replayed_response(inspection.outcome, knowledge_owner_id=owner_id)
    await request_idempotency.reconcile_completed(
        key,
        "agent.autonomous.continue",
        payload,
        response.model_dump(mode="json"),
        allow_effect_started=True,
    )
    return response


# ═══════════════════════════════════════════════════════════════════════════
# State Summary（每轮注入给 LLM 防健忘）
# ═══════════════════════════════════════════════════════════════════════════
def _build_state_summary(
    steps: list[StepRecord],
    tools_called: list[str],
    plan: list[str],
    round_idx: int,
    evidence_registry: EvidenceRegistry,
) -> str:
    """浓缩当前进度，让 LLM 一眼看清。"""
    tools_used_unique = list(dict.fromkeys(tools_called))
    parts = [
        f"轮次：{round_idx + 1}/{MAX_AUTONOMOUS_ROUNDS}",
        f"已调用工具（按顺序）：{tools_used_unique or '无'}",
    ]
    if plan:
        parts.append(f"原始 plan ({len(plan)} 步)：{'; '.join(plan)}")
    # 最近 2 步的 observation 摘要
    recent = steps[-2:] if steps else []
    if recent:
        parts.append("最近 observation：")
        for s in recent:
            preview = (s.observation_preview or "")[:120]
            parts.append(f"  · {s.tool_name}({s.tool_args}) → {preview}")
    if evidence_registry:
        parts.append(f"本轮可引用 chunk_ids：{list(evidence_registry)[-8:]}")
    return "\n".join(parts)



# ═══════════════════════════════════════════════════════════════════════════
# 核心：ReAct Loop（拆出来供主入口和 continue 端点复用）
# ═══════════════════════════════════════════════════════════════════════════
def _is_empty_document_payload(result: str | None) -> bool:
    """A well-formed navigation result that simply found nothing (or reported an error)."""
    try:
        payload = json.loads(result or "")
    except (TypeError, json.JSONDecodeError):
        return False
    return isinstance(payload, dict) and payload.get("chunks") == [] and payload.get("chunk_ids") == []


def _tutor_retrieval_tools() -> tuple[list[dict], set[str]]:
    schemas, read_only = get_read_only_tool_capabilities()
    allowed = read_only & (DOCUMENT_EVIDENCE_TOOLS | {"get_document_outline"})
    return [s for s in schemas if s["function"]["name"] in allowed], allowed


async def _run_react_loop(
    messages: list,
    plan: list[str],
    steps: list[StepRecord],
    tools_called: list[str],
    user_id: str,
    document_id: Optional[str],
    starting_round: int,
    run_id: str,
    evidence_registry: EvidenceRegistry,
    grounding_required: bool,
    receipt_lease: ReceiptLease | None = None,
    on_before_round: Callable[[], Awaitable[None]] | None = None,
    on_before_tool_calls: Callable[[], Awaitable[None]] | None = None,
    on_before_tool_dispatch: Callable[[], Awaitable[None]] | None = None,
    pause_session_saver: Callable[
        [AutonomousSession, AutonomousResponse],
        Awaitable[AutonomousResponse | None],
    ] | None = None,
    initial_conversation_id: str | None = None,
    knowledge_context: KnowledgeAgentContext | None = None,
    tool_scope: RequestToolScope | None = None,
    context_policy: ContextPolicy | None = None,
    seen_evidence_ids: set[str] | None = None,
    memory_control_version: int | None = None,
    retrieval_only: bool = False,
) -> AutonomousResponse:
    """从 starting_round 开始跑 ReAct 循环。命中 finalize / ask_user / max_rounds 时返回。"""
    truncated = False
    final_answer = ""
    finalize_reason: Optional[str] = None
    active_context_policy = (
        context_policy
        if context_policy is not None
        else (
            resolve_context_policy("knowledge", knowledge_profile=knowledge_context.llm_profile)
            if knowledge_context is not None
            else resolve_context_policy("chat")
        )
    )
    active_seen_evidence_ids: set[str] = (
        set(seen_evidence_ids) if seen_evidence_ids is not None else set()
    )
    if knowledge_context is not None:
        active_seen_evidence_ids.update(knowledge_context.state.observed_evidence_ids)

    async def finish(*args, **kwargs):
        if knowledge_context is not None:
            await knowledge_context.ensure_current(verify_web=True)
        return _build_response(
            *args,
            **kwargs,
            knowledge_context=knowledge_context,
            observed_evidence_ids=(
                active_seen_evidence_ids
                if active_context_policy.mode == "enforce"
                else None
            ),
        )

    active_registry = knowledge_context.registry if knowledge_context else tool_registry
    restricted = _tutor_retrieval_tools() if retrieval_only and not knowledge_context else None
    controls = _CONTROL_TOOLS
    if knowledge_context:
        controls = [
            schema for schema in build_control_tools(
                ask_user_resume_hint="暂停后通过 continue 端点恢复。"
            )
            if schema["function"]["name"] == "ask_user"
        ]

    async def guarded_dispatch():
        if knowledge_context is not None:
            await knowledge_context.ensure_current()
        if on_before_tool_dispatch is not None:
            await on_before_tool_dispatch()

    active_tool_scope = (
        None
        if knowledge_context is not None
        else (
            tool_scope
            if tool_scope is not None
            else RequestToolScope.for_request(
                subject=user_id,
                document_id=document_id,
                allow_unbound_document_selection=True,
            )
        )
    )
    guard_business_tool = build_business_tool_scope_guard(
        user_id=user_id,
        document_id=document_id,
        allow_unbound_document_selection=True,
        tool_scope=active_tool_scope,
    )

    for round_idx in range(starting_round, MAX_AUTONOMOUS_ROUNDS):
        if knowledge_context is not None:
            await knowledge_context.ensure_current()
        if on_before_round is not None:
            await on_before_round()
        # ── 注入 [Current state] 让 LLM 不健忘（仅本次调用，不持久化）──
        retrieval_ready = bool(
            knowledge_context
            and _knowledge_retrieval_ready(steps)
        )
        if knowledge_context:
            knowledge_system_suffix = _knowledge_decision_prompt(
                _knowledge_state_summary(knowledge_context, steps, round_idx),
                retrieval_ready=retrieval_ready,
            )
            state_msg = None
        else:
            knowledge_system_suffix = None
            state_summary = _build_state_summary(
                steps, tools_called, plan, round_idx, evidence_registry
            )
            state_msg = [{
                "role": "system",
                "content": build_react_decision_prompt(state_summary),
            }]

        # ── 单轮：run_tool_round 处理业务工具，控制工具交回本函数处理。──
        offer_web = not retrieval_only and knowledge_context is None and _web_search_offered(
            active_registry, run_id, grounding_required=grounding_required,
        )
        try:
            rr = await run_tool_round(
                messages,
                tools=(
                    active_registry.get_openai_schemas()
                    if knowledge_context else restricted[0] if restricted else get_tool_definitions(web_search=offer_web)
                ) + controls,
                **({"business_tool_allowlist": restricted[1]} if restricted else {}),
                # Passed only in rounds that offer include_web, so every other
                # round dispatches exactly as before and the registry refuses it.
                **(
                    {"allowed_gated_arguments": frozenset({WEB_SEARCH_ARGUMENT})}
                    if offer_web else {}
                ),
                client=(
                    knowledge_context.llm_profile.client
                    if knowledge_context else _client
                ),
                control_tools=(
                    _KNOWLEDGE_CONTROL_TOOL_NAMES
                    if knowledge_context else CONTROL_TOOL_NAMES
                ),
                run_id=run_id,
                user_id=user_id,
                idempotency_key=(
                    receipt_lease.key if receipt_lease is not None else None
                ),
                idempotency_lease=receipt_lease,
                tool_choice=(
                    "required"
                    if knowledge_context is not None and not retrieval_ready
                    else "auto"
                ),
                extra_call_messages=state_msg,
                ephemeral_system_suffix=knowledge_system_suffix,
                on_before_tool_calls=on_before_tool_calls,
                on_before_tool_dispatch=(
                    guarded_dispatch
                    if knowledge_context else on_before_tool_dispatch
                ),
                business_tool_guard=(
                    None if knowledge_context else guard_business_tool
                ),
                tool_scope=active_tool_scope,
                document_verifier=(
                    None if knowledge_context else ensure_document_available
                ),
                context_policy=active_context_policy,
                seen_evidence_ids=(
                    active_seen_evidence_ids
                    if (active_context_policy.mode != "off" or knowledge_context is not None)
                    else None
                ),
                source_revision=f"{run_id}:r{round_idx}",
                **({"registry": active_registry} if knowledge_context else {}),
                **(
                    {
                        **knowledge_context.llm_profile.call_kwargs,
                        "reject_truncated_output": True,
                        "require_nonempty_response": True,
                        **(
                            {"response_format": _KNOWLEDGE_JSON_RESPONSE_FORMAT}
                            if retrieval_ready else {}
                        ),
                    }
                    if knowledge_context else {}
                ),
            )
            if knowledge_context is not None and active_seen_evidence_ids:
                knowledge_context.mark_observed(active_seen_evidence_ids)
        except ModelOutputTruncatedError:
            if knowledge_context is not None:
                raise HTTPException(
                    status_code=503,
                    detail="模型输出达到长度上限，未执行不完整结果；请重试",
                ) from None
            raise
        except EmptyModelOutputError as exc:
            raise HTTPException(
                status_code=503,
                detail=_empty_model_output_detail(exc, before_dispatch=True),
            ) from None

        # ── 无 tool_calls：LLM 直接给文字（视为隐式 finalize）──
        if not rr.has_tool_calls:
            if knowledge_context is not None:
                answer = _parse_knowledge_answer(
                    rr.content or "", retrieval_ready=retrieval_ready
                )
                return await finish(
                    plan, steps, tools_called, answer.final_answer,
                    round_idx + 1, truncated, answer.reason,
                    evidence_registry=evidence_registry,
                    grounding_required=grounding_required,
                    grounding_document_id=document_id,
                    citation_ids=answer.citation_ids,
                    abstained=answer.abstained,
                )
            final_answer = rr.content or ""
            if final_answer:
                finalize_reason = "implicit_finalize_no_tool_calls"
            else:
                final_answer = "（LLM 未给出回复且未调用工具，循环结束）"
                finalize_reason = "empty_response"
            return await finish(
                plan, steps, tools_called, final_answer,
                round_idx + 1, truncated, finalize_reason,
                evidence_registry=evidence_registry,
                grounding_required=grounding_required,
                grounding_document_id=document_id,
            )

        # ── 逐个处理本轮 outcomes（顺序与 LLM 给的 tool_calls 一致）──
        for oc in rr.outcomes:
            fn_name, fn_args = oc.name, oc.arguments

            # ── 控制工具：finalize ──
            if oc.kind == "control" and fn_name == "finalize":
                try:
                    finalize_args = _FinalizeArgs.model_validate(fn_args)
                except ValidationError:
                    reason = "invalid_finalize_arguments"
                    messages.append({
                        "role": "tool",
                        "tool_call_id": oc.call_id,
                        "content": (
                            '{"error":"finalize 参数无效，请按 schema 重新调用",'
                            f'"reason":"{reason}"}}'
                        ),
                    })
                    steps.append(StepRecord(
                        round_index=round_idx,
                        tool_name="finalize",
                        tool_args=fn_args if isinstance(fn_args, dict) else None,
                        blocked_reason=reason,
                    ))
                    continue

                final_answer = finalize_args.final_answer
                finalize_reason = finalize_args.reason
                citation_ids = finalize_args.citation_ids
                abstained = finalize_args.abstained
                # 补一个 tool message 让 messages 完整（OpenAI 协议要求 tool_call 都有 response）
                messages.append({"role": "tool", "tool_call_id": oc.call_id, "content": "Acknowledged."})
                # final_answer 只允许通过经过安全与引用检查的顶层字段对外返回，
                # 不能在公开 trajectory 中保留一份未经检查的副本。
                public_tool_args = {
                    key: value for key, value in fn_args.items()
                    if key != "final_answer"
                }
                steps.append(StepRecord(
                    round_index=round_idx, tool_name="finalize", tool_args=public_tool_args,
                    observation_preview="(loop ended)",
                ))
                return await finish(
                    plan, steps, tools_called, final_answer,
                    round_idx + 1, truncated, finalize_reason,
                    evidence_registry=evidence_registry,
                    grounding_required=grounding_required,
                    grounding_document_id=document_id,
                    citation_ids=citation_ids,
                    abstained=abstained,
                )

            # ── 控制工具：ask_user → 保存 session 并返回 ──
            if oc.kind == "control" and fn_name == "ask_user":
                try:
                    ask_args = _AskUserArgs.model_validate(fn_args)
                except ValidationError:
                    reason = "invalid_ask_user_arguments"
                    messages.append({
                        "role": "tool",
                        "tool_call_id": oc.call_id,
                        "content": (
                            '{"error":"ask_user 参数无效，请按 schema 重新调用",'
                            f'"reason":"{reason}"}}'
                        ),
                    })
                    steps.append(StepRecord(
                        round_index=round_idx,
                        tool_name="ask_user",
                        tool_args=fn_args if isinstance(fn_args, dict) else None,
                        blocked_reason=reason,
                    ))
                    continue

                # A flagged passage can steer what the model asks for. The
                # outbound and write tools are already withdrawn at this point,
                # but ask_user is a control tool and stays available, so the user
                # is the last check: say the question may have been influenced
                # rather than presenting it as a neutral request. The same flags
                # go into the snapshot, so replays rebuild this exact question.
                untrusted_content = active_registry.has_untrusted_content(run_id)
                question = _displayed_question(
                    ask_args.question,
                    untrusted_content=untrusted_content,
                    knowledge_state=knowledge_context.state if knowledge_context else None,
                )
                question_leaked, _ = check_output_leak(question)
                if question_leaked:
                    messages.append({
                        "role": "tool",
                        "tool_call_id": oc.call_id,
                        "content": "Rejected: sensitive output.",
                    })
                    steps.append(StepRecord(
                        round_index=round_idx,
                        tool_name="ask_user",
                        tool_args=fn_args,
                        blocked_reason="output_leak_blocked",
                    ))
                    return await finish(
                        plan, steps, tools_called, question,
                        round_idx + 1, truncated, "ask_user_output_leak",
                        evidence_registry=evidence_registry,
                        grounding_required=grounding_required,
                        grounding_document_id=document_id,
                        abstained=True,
                    )

                conversation_id = initial_conversation_id or f"conv_{uuid.uuid4().hex}"
                # 注意：messages 已含 assistant message（含 ask_user 的 tool_call）
                # 续跑时 user_reply 会作为该 tool_call 的 tool response 填回去
                steps.append(StepRecord(
                    round_index=round_idx, tool_name="ask_user", tool_args=fn_args,
                    observation_preview="(awaiting user reply)",
                ))
                session = AutonomousSession(
                    retrieval_only=retrieval_only,
                    conversation_id=conversation_id,
                    messages=messages,
                    plan=plan,
                    steps=steps,
                    tools_called=tools_called,
                    rounds_used=round_idx + 1,
                    user_id=user_id,
                    document_id=document_id,
                    evidence_registry=evidence_registry,
                    grounding_required=grounding_required,
                    pending_ask_call_id=oc.call_id,
                    registry_sha256=(
                        knowledge_context.fingerprint() if knowledge_context else _current_registry_sha256()
                    ),
                    semantic_reservation_digests=(
                        active_registry.snapshot_run_policy_state(run_id)
                    ),
                    knowledge_state=knowledge_context.state if knowledge_context else None,
                    untrusted_content=untrusted_content,
                    web_search_attempted=active_registry.has_gated_attempt(run_id),
                    memory_mode=(
                        active_tool_scope.memory_mode
                        if active_tool_scope is not None
                        else None
                    ),
                    effective_document_id=(
                        active_tool_scope.effective_document_id
                        if active_tool_scope is not None
                        else None
                    ),
                    scope_version=(
                        active_tool_scope.version
                        if active_tool_scope is not None
                        else 0
                    ),
                    logical_session_id=(
                        active_tool_scope.logical_session_id
                        if active_tool_scope is not None
                        else None
                    ),
                    tool_result_provenance=(
                        active_tool_scope.serialize_provenance()
                        if active_tool_scope is not None
                        else {}
                    ),
                    observed_evidence_ids=(
                        sorted(active_seen_evidence_ids)
                        if active_seen_evidence_ids
                        else []
                    ),
                    context_policy_version=(
                        active_context_policy.policy_version
                        if active_context_policy.mode != "off"
                        else None
                    ),
                    context_route_fingerprint=(
                        active_context_policy.route_fingerprint
                        if active_context_policy.mode != "off"
                        else None
                    ),
                    memory_control_version=(
                        memory_control_version
                        if (knowledge_context is None and memory_control_version is not None and memory_control_version > 0)
                        else None
                    ),
                )
                response = AutonomousResponse(
                    plan=_public_plan(plan),
                    steps=_public_steps(
                        steps, business_tool_names=knowledge_context.state.tool_names()
                        if knowledge_context else None,
                    ),
                    tools_called=list(dict.fromkeys(tools_called)),
                    rounds_used=round_idx + 1,
                    truncated=False,
                    awaiting_user_input=True,
                    user_question=question,
                    conversation_id=conversation_id,
                    grounding_status=(
                        GroundingStatus.PENDING
                        if grounding_required
                        else GroundingStatus.NOT_REQUESTED
                    ),
                    grounding_required=grounding_required,
                    grounding_document_id=document_id,
                    knowledge_base_id=knowledge_context.state.knowledge_base_id if knowledge_context else None,
                    web_enabled=knowledge_context.state.web_enabled if knowledge_context else False,
                )
                if knowledge_context is not None:
                    await knowledge_context.ensure_current(verify_web=True)
                try:
                    if pause_session_saver is None:
                        await autonomous_sessions.save(
                            conversation_id, _session_to_payload(session)
                        )
                    else:
                        canonical = await pause_session_saver(session, response)
                        if canonical is not None:
                            response = canonical
                except SessionCapacityError as exc:
                    raise HTTPException(
                        status_code=503,
                        detail="暂停会话容量已满，请稍后重试",
                    ) from exc
                except SessionPayloadTooLargeError as exc:
                    raise HTTPException(
                        status_code=413,
                        detail="暂停会话数据过大，无法继续保存",
                    ) from exc
                logger.info(
                    "[autonomous] ask_user paused: cid_prefix=%s",
                    conversation_id[:13],
                )
                return response

            # ── 业务工具被白名单拦截（run_tool_round 已回灌错误 message）──
            if oc.kind == "blocked":
                steps.append(StepRecord(
                    round_index=round_idx, tool_name=fn_name, tool_args=fn_args,
                    blocked_reason=oc.blocked_reason,
                ))
                continue

            # ── 业务工具已 dispatch（run_tool_round 已回灌 tool message）──
            tools_called.append(fn_name)
            observation_preview = (oc.result or "")[:300]
            evidence_error = None
            if fn_name in DOCUMENT_EVIDENCE_TOOLS:
                accepted = collect_search_evidence(
                    oc.result or "",
                    evidence_registry,
                    expected_document_id=document_id,
                )
                if accepted == 0:
                    evidence_error = (
                        "document_tool_returned_no_chunks"
                        if fn_name != "search_document"
                        and _is_empty_document_payload(oc.result)
                        else "citation_payload_invalid_or_empty"
                    )
            steps.append(StepRecord(
                round_index=round_idx, tool_name=fn_name, tool_args=fn_args,
                observation_preview=observation_preview,
                blocked_reason=oc.blocked_reason or evidence_error,
            ))

    # ── 达 max_rounds：强制收尾 ──
    truncated = True
    logger.warning(f"[autonomous] truncated at {MAX_AUTONOMOUS_ROUNDS} rounds")
    messages.append({
        "role": "user",
        "content": (
            "已达到最大执行轮次。请基于已有 observation 返回完整 JSON 对象，"
            "且只能包含 final_answer(string)、reason(string)、citation_ids(array)、"
            "abstained(boolean)。final_answer 是唯一面向用户的完整答案，必须覆盖"
            "每个子问题，不能只给标题、引言或稍后回答的承诺；只能引用实际支持"
            "回答的 evidence_id，材料无关或不足时设置 abstained=true。"
            if knowledge_context else
            "已达到最大执行轮次。请基于已有 observation 给出最终回答（直接文字，无需调工具）。"
        ),
    })
    if on_before_round is not None:
        await on_before_round()
    finish_revision = f"{run_id}:finish"
    finish_prepared_holder: list = []

    def _build_finish_context(*, aggressive: bool = False, target_budget: int | None = None, response_format=None):
        prepared = prepare_model_context(
            messages,
            response_format=response_format,
            policy=active_context_policy,
            source_revision=finish_revision,
            aggressive=aggressive,
            target_budget=target_budget,
        )
        if finish_prepared_holder:
            finish_prepared_holder[0] = prepared
        else:
            finish_prepared_holder.append(prepared)
        return prepared

    if knowledge_context is not None:
        retrieval_ready = _knowledge_retrieval_ready(steps)
        if not retrieval_ready:
            raise HTTPException(
                status_code=503,
                detail="达到最大轮次前未成功完成证据检索，未发布回答；请重试",
            )
        kb_finish_prepared = (
            _build_finish_context(response_format=_KNOWLEDGE_JSON_RESPONSE_FORMAT)
            if active_context_policy.mode != "off"
            else None
        )
        kb_context_kwargs = (
            {
                "reject_truncated_output": True,
                "context_policy": active_context_policy,
                "prepared_context": kb_finish_prepared,
                "context_rebuilder": (
                    lambda target: _build_finish_context(
                        aggressive=True,
                        target_budget=target,
                        response_format=_KNOWLEDGE_JSON_RESPONSE_FORMAT,
                    )
                ),
                "source_revision": finish_revision,
            }
            if active_context_policy.mode != "off"
            else {}
        )
        try:
            finish_resp = await llm_chat(
                messages,
                client=knowledge_context.llm_profile.client,
                **knowledge_context.llm_profile.call_kwargs,
                require_nonempty_response=True,
                response_format=_KNOWLEDGE_JSON_RESPONSE_FORMAT,
                **kb_context_kwargs,
            )
            if getattr(finish_resp.choices[0], "finish_reason", None) == "length":
                raise TruncatedModelOutputError("model output reached its token limit")
            final_kb_prepared = (
                finish_prepared_holder[0] if finish_prepared_holder else kb_finish_prepared
            )
            if final_kb_prepared is not None:
                await accept_model_response(
                    final_kb_prepared,
                    finish_resp,
                    ownership_fence=on_before_tool_calls,
                    seen_evidence_ids=active_seen_evidence_ids,
                    reject_truncated=True,
                )
                if active_seen_evidence_ids:
                    knowledge_context.mark_observed(active_seen_evidence_ids)
        except ModelOutputTruncatedError:
            raise HTTPException(
                status_code=503,
                detail="模型输出达到长度上限，未发布不完整回答；请重试",
            ) from None
        except EmptyModelOutputError as exc:
            raise HTTPException(
                status_code=503,
                detail=_empty_model_output_detail(exc, before_dispatch=False),
            ) from None
        answer = _parse_knowledge_answer(
            finish_resp.choices[0].message.content or "",
            retrieval_ready=True,
        )
        return await finish(
            plan, steps, tools_called, answer.final_answer,
            MAX_AUTONOMOUS_ROUNDS, truncated, answer.reason,
            evidence_registry=evidence_registry,
            grounding_required=grounding_required,
            grounding_document_id=document_id,
            citation_ids=answer.citation_ids,
            abstained=answer.abstained,
        )

    std_finish_prepared = (
        _build_finish_context()
        if active_context_policy.mode != "off"
        else None
    )
    std_context_kwargs = (
        {
            "context_policy": active_context_policy,
            "prepared_context": std_finish_prepared,
            "context_rebuilder": (
                lambda target: _build_finish_context(aggressive=True, target_budget=target)
            ),
            "source_revision": finish_revision,
        }
        if active_context_policy.mode != "off"
        else {}
    )
    try:
        finish_resp = await llm_chat(
            messages,
            client=_client,
            **std_context_kwargs,
        )
        final_std_prepared = (
            finish_prepared_holder[0] if finish_prepared_holder else std_finish_prepared
        )
        if final_std_prepared is not None and active_context_policy.mode == "enforce":
            await accept_model_response(
                final_std_prepared,
                finish_resp,
                ownership_fence=on_before_tool_calls,
                seen_evidence_ids=active_seen_evidence_ids,
                reject_truncated=True,
            )
        final_answer = finish_resp.choices[0].message.content or "执行被截断"
    except ContextControlError:
        raise
    except Exception as e:
        logger.warning(
            "[autonomous] finish call failed: error_type=%s",
            type(e).__name__,
        )
        final_answer = f"执行被截断（{MAX_AUTONOMOUS_ROUNDS} 轮）"

    return await finish(
        plan, steps, tools_called, final_answer,
        MAX_AUTONOMOUS_ROUNDS, truncated, "max_rounds_truncated",
        evidence_registry=evidence_registry,
        grounding_required=grounding_required,
        grounding_document_id=document_id,
    )


def _build_response(
    plan, steps, tools_called, final_answer, rounds_used, truncated, finalize_reason,
    *,
    evidence_registry: EvidenceRegistry,
    grounding_required: bool,
    grounding_document_id: Optional[str],
    citation_ids: list[str] | None = None,
    abstained: bool = False,
    knowledge_context: KnowledgeAgentContext | None = None,
    observed_evidence_ids: set[str] | None = None,
) -> AutonomousResponse:
    if not isinstance(final_answer, str):
        final_answer = "" if final_answer is None else str(final_answer)
    if finalize_reason is not None and not isinstance(finalize_reason, str):
        finalize_reason = str(finalize_reason)

    output_blocked, _ = check_output_leak(
        f"{final_answer}\n{finalize_reason or ''}"
    )
    if output_blocked:
        logger.warning("[autonomous] output leak blocked by safety policy")
        final_answer = "输出包含敏感信息已拦截。"
        finalize_reason = "output_leak_blocked"
        abstained = True

    resolution = (
        knowledge_context.resolve(
            citation_ids,
            enforce_observed=(observed_evidence_ids is not None),
        )
        if knowledge_context
        else resolve_citations(
            citation_ids,
            evidence_registry,
            observed_ids=observed_evidence_ids,
        )
    )
    if grounding_document_id is None and knowledge_context is None:
        # Unscoped tool observations are useful to the model, but public
        # citations need a persisted document boundary that can be replayed
        # and independently revalidated later.
        resolution = CitationResolution(
            citations=[], invalid_ids=resolution.invalid_ids
        )
    if not output_blocked and any(
        check_output_leak(citation.model_dump_json())[0]
        for citation in resolution.citations
    ):
        output_blocked = True
        final_answer = "输出包含敏感信息已拦截。"
        finalize_reason = "output_leak_blocked"
        abstained = True

    if output_blocked:
        # Output safety is the highest-priority terminal reason; grounding
        # checks must not overwrite it with a less precise explanation.
        pass
    elif abstained:
        # `abstained` is model-controlled input. Never let a confident answer
        # survive next to an abstention status in the public response.
        final_answer = _GROUNDING_ABSTENTION
        finalize_reason = "model_abstained"
    elif grounding_required and resolution.invalid_ids:
        # In strict mode, one forged ID may represent an unsupported claim;
        # a different surviving citation cannot make that answer safe.
        final_answer = _GROUNDING_ABSTENTION
        finalize_reason = "grounding_required_with_invalid_citation"
        abstained = True
    elif grounding_required and not resolution.citations:
        final_answer = _GROUNDING_ABSTENTION
        finalize_reason = "grounding_required_without_valid_citation"
        abstained = True
    elif (
        grounding_required
        and knowledge_context is None
        and all(is_web_chunk_id(citation.chunk_id) for citation in resolution.citations)
    ):
        # Strict grounding means grounded in the selected document. Web results
        # are never offered in that mode; if one is cited anyway it cannot be
        # the only support.
        final_answer = _GROUNDING_ABSTENTION
        finalize_reason = "grounding_required_without_document_citation"
        abstained = True

    if abstained:
        grounding_status = GroundingStatus.ABSTAINED
    elif resolution.citations:
        grounding_status = GroundingStatus.CITATION_IDS_VALID
    else:
        grounding_status = GroundingStatus.NOT_REQUESTED

    return AutonomousResponse(
        plan=[] if abstained else _public_plan(plan),
        steps=_public_steps(
            steps, redact_details=abstained,
            business_tool_names=knowledge_context.state.tool_names() if knowledge_context else None,
        ),
        tools_called=list(dict.fromkeys(tools_called)),
        rounds_used=rounds_used, truncated=truncated,
        final_answer=final_answer, finalize_reason=finalize_reason,
        citations=[] if abstained or knowledge_context else resolution.citations,
        source_citations=resolution.citations if knowledge_context and not abstained else [],
        knowledge_base_id=knowledge_context.state.knowledge_base_id if knowledge_context else None,
        web_enabled=knowledge_context.state.web_enabled if knowledge_context else False,
        web_only=bool(knowledge_context and not abstained and resolution.citations and all(
            citation.kind == "web_snapshot" for citation in resolution.citations
        )),
        invalid_citation_ids=[],
        invalid_citation_count=len(resolution.invalid_ids),
        abstained=abstained,
        grounding_status=grounding_status,
        grounding_required=grounding_required,
        grounding_document_id=grounding_document_id,
    )


_SUSPICIOUS_QUESTION_PREFIX = "（本轮材料中检测到可疑指令内容，请谨慎判断下面的问题）\n"


def _displayed_question(
    question: str | None,
    *,
    untrusted_content: bool,
    knowledge_state: KnowledgeRunState | None,
) -> str | None:
    """The ask_user question as shown to the user.

    Derived only from fields the pause snapshot persists, so replays and
    lost-ACK recovery rebuild exactly what the live pause returned.
    """
    if question and (
        untrusted_content
        or (knowledge_state is not None and knowledge_state.outbound_blocked)
    ):
        return _SUSPICIOUS_QUESTION_PREFIX + question
    return question


def _session_question(session: AutonomousSession) -> str | None:
    return _displayed_question(
        _pending_ask_question(session.messages, session.pending_ask_call_id),
        untrusted_content=session.untrusted_content,
        knowledge_state=session.knowledge_state,
    )


def _paused_response(session: AutonomousSession) -> AutonomousResponse:
    question = _session_question(session)
    if not question:
        raise ValueError("persisted pause is missing its ask_user question")
    return AutonomousResponse(
        plan=_public_plan(session.plan),
        steps=_public_steps(
            session.steps, business_tool_names=session.knowledge_state.tool_names()
            if session.knowledge_state else None,
        ),
        tools_called=list(dict.fromkeys(session.tools_called)),
        rounds_used=session.rounds_used,
        truncated=False,
        awaiting_user_input=True,
        user_question=question,
        conversation_id=session.conversation_id,
        grounding_status=(
            GroundingStatus.PENDING
            if session.grounding_required
            else GroundingStatus.NOT_REQUESTED
        ),
        grounding_required=session.grounding_required,
        grounding_document_id=session.document_id,
        knowledge_base_id=session.knowledge_state.knowledge_base_id if session.knowledge_state else None,
        web_enabled=session.knowledge_state.web_enabled if session.knowledge_state else False,
    )


# ═══════════════════════════════════════════════════════════════════════════
# 主入口
# ═══════════════════════════════════════════════════════════════════════════
def _build_context_hint(
    req: AutonomousRequest,
    *,
    knowledge_context_present: bool,
    navigation_tools: bool,
    outline_tool: bool = False,
) -> str:
    """Request-specific hints appended to the user's query."""
    context_hint = f"\n\n当前用户 ID: {req.user_id}"
    if knowledge_context_present:
        context_hint += f"\n当前知识库：{req.knowledge_base_id}；联网允许：{req.web_enabled}。"
    if req.document_id:
        context_hint += (
            f"\n当前文档 ID: {req.document_id}"
            + (
                "\n所有 search_document / find_in_document / read_document_context "
                + ("/ get_document_outline " if outline_tool else "")
                + "调用都必须使用这个文档 ID。"
                if navigation_tools else
                "\n所有 search_document 调用都必须使用这个文档 ID。"
            )
        )
    if req.grounding_required and not knowledge_context_present:
        context_hint += (
            (
                "\n本次请求要求可验证引用：必须先用文档工具（search_document 或 find_in_document）"
                "取得证据，"
                if navigation_tools else
                "\n本次请求要求可验证引用：必须先调用 search_document，"
            )
            + "并在 finalize 的 citation_ids 中仅填写 observation 返回的真实 chunk_ids；"
            "证据不足时设置 abstained=true。"
        )
        if navigation_tools:
            context_hint += (
                "\nsearch_document 只返回最相关的 3 个片段。片段缺少上下文时，用 "
                "read_document_context 读取它前后的片段；问题里有原文专有名词、代码标识符或"
                "编号时，可用 find_in_document 逐字查找。这两个工具返回的 chunk_ids 同样可以引用。"
            )
        if navigation_tools and outline_tool:
            context_hint += (
                "\n问题涉及文档结构、要通读某一节或综合多个部分时，先用 get_document_outline "
                "查看章节目录，再用 read_document_context 的 chunk_index 读取对应片段；"
                "目录条目不能引用。"
            )
    return context_hint


async def _execute_autonomous(
    req: AutonomousRequest,
    *,
    run_id: str,
    receipt_lease: ReceiptLease | None,
) -> AutonomousResponse:
    """Autonomous ReAct Agent 端点。

    范式：真 ReAct（LLM 全权决策）
    可选 plan：短 query 跳过，长 query 生成 plan 作为 hint
    HITL：LLM 可调 ask_user 触发两段式协议
    """
    # 第 1 层：Prompt Injection 检测
    is_injection, _ = await check_injection(req.query)
    if is_injection:
        logger.warning("[autonomous] input blocked by injection policy")
        return AutonomousResponse(
            final_answer="输入安全检查未通过。请修改目标后重试。",
            finalize_reason="input_safety_blocked",
            abstained=True,
            grounding_status=GroundingStatus.ABSTAINED,
            grounding_required=req.grounding_required,
            grounding_document_id=req.document_id,
            knowledge_base_id=req.knowledge_base_id,
            web_enabled=req.web_enabled,
        )

    knowledge_context = None
    if req.knowledge_base_id:
        knowledge_context = await KnowledgeAgentContext.start(
            req.knowledge_base_id, req.user_id, req.web_enabled, user_query=req.query,
        )
    context_hint = _build_context_hint(
        req,
        knowledge_context_present=knowledge_context is not None,
        navigation_tools=DOCUMENT_NAVIGATION_TOOLS_ACTIVE,
        outline_tool=DOCUMENT_OUTLINE_TOOL_ACTIVE,
    )

    # Plan 可选：短 query 跳过
    if req.retrieval_only or knowledge_context or len(req.query.strip()) < PLAN_SKIP_QUERY_LEN:
        plan: list[str] = []
        logger.info(f"[autonomous] skip plan (query len={len(req.query.strip())})")
    else:
        plan = await generate_plan(req.query)
        logger.info("[autonomous] plan generated: steps=%d", len(plan))

    # 构造初始 messages；工具调用由 ReAct 自主决策
    messages: list = [
        {"role": "system", "content": (
            KNOWLEDGE_SYSTEM_PROMPT if knowledge_context else _REACT_SYSTEM
        ) + context_hint},
        {"role": "user", "content": req.query},
    ]
    if plan:
        plan_summary = "\n".join(f"{i+1}. {s}" for i, s in enumerate(plan))
        messages.append({
            "role": "system",
            "content": f"参考 plan（hint，非强制）：\n{plan_summary}",
        })

    async def renew_receipt() -> None:
        if receipt_lease is None:
            return
        if await request_idempotency.renew(receipt_lease) is None:
            raise IdempotencyConflictError("in_progress")

    async def save_initial_pause(
        session: AutonomousSession,
        response: AutonomousResponse,
    ) -> AutonomousResponse:
        # The provider call may outlive the receipt lease. Fence immediately
        # before publishing a pause so a stale worker cannot later reconcile
        # its response over the current owner.
        await renew_receipt()
        async def recover_committed_pause() -> AutonomousResponse | None:
            inspection = await autonomous_sessions.inspect(session.conversation_id)
            if inspection is None:
                return None
            if inspection.state == "in_flight":
                raise IdempotencyConflictError("in_progress")
            if inspection.state != "paused":
                raise IdempotencyConflictError("ambiguous")
            persisted = _session_from_payload(
                session.conversation_id, inspection.payload
            )
            canonical = await _validate_replayed_response(
                _paused_response(persisted).model_dump(mode="json"), knowledge_owner_id=req.user_id,
            )
            if receipt_lease is not None:
                # Initial pauses are only safe to repair from a clean pending
                # receipt. An effect-started receipt may belong to a newer
                # takeover owner and must remain fail-closed.
                await request_idempotency.reconcile_completed(
                    receipt_lease.key,
                    "agent.autonomous",
                    req.model_dump(mode="json"),
                    canonical.model_dump(mode="json"),
                )
            return canonical

        try:
            await autonomous_sessions.save(
                session.conversation_id, _session_to_payload(session)
            )
            return response
        except BaseException as save_exc:
            # save() may commit and then lose its ACK. Drain a shielded lookup
            # (also under repeated cancellation) before deciding whether the
            # canonical pause exists. This prevents deleting the receipt and
            # generating a second recovery capability after a committed save.
            repair_task = asyncio.create_task(recover_committed_pause())
            cancellation = (
                save_exc if isinstance(save_exc, asyncio.CancelledError) else None
            )
            while not repair_task.done():
                try:
                    await asyncio.shield(repair_task)
                except asyncio.CancelledError as later_cancel:
                    cancellation = later_cancel
                    continue
            try:
                recovered = repair_task.result()
            except BaseException as repair_exc:
                if cancellation is not None:
                    raise cancellation
                raise repair_exc from save_exc
            if cancellation is not None:
                raise cancellation
            if recovered is not None:
                return recovered
            raise

    initial_control_version: int | None = None
    if knowledge_context is None:
        try:
            initial_control_version = await get_control_revision(req.user_id)
        except Exception:
            initial_control_version = 0

    return await _run_react_loop(
        messages=messages, plan=plan, steps=[], tools_called=[],
        user_id=req.user_id, document_id=req.document_id,
        starting_round=0, run_id=run_id,
        evidence_registry={}, grounding_required=req.grounding_required,
        receipt_lease=receipt_lease,
        on_before_round=renew_receipt,
        pause_session_saver=(
            save_initial_pause if receipt_lease is not None else None
        ),
        initial_conversation_id=_initial_conversation_id(receipt_lease),
        knowledge_context=knowledge_context,
        memory_control_version=initial_control_version,
        **({"retrieval_only": True} if req.retrieval_only else {}),
    )


@router.post("/agent/autonomous", response_model=AutonomousResponse)
async def autonomous_agent(
    req: AutonomousRequest,
    idempotency_key: Optional[str] = Header(
        default=None, alias="Idempotency-Key"
    ),
    subject: str = Depends(require_user_id),
) -> AutonomousResponse:
    """Run one request with an optional durable replay receipt."""
    # 请求体里自报的 user_id 不作数：身份只来自 Authorization 头解析出的主体。
    req.user_id = subject
    key = normalize_idempotency_key(idempotency_key)
    receipt_lease = None
    request_payload = req.model_dump(mode="json")
    if key:
        try:
            decision = await request_idempotency.begin(
                key, "agent.autonomous", request_payload
            )
        except IdempotencyConflictError as exc:
            if exc.reason in {"in_progress", "ambiguous"}:
                recovered = await _recover_initial_pause_from_session(key, req, owner_id=subject)
                if recovered is not None:
                    return recovered
            raise
        if decision.replayed:
            return await _validate_replayed_response(decision.response, knowledge_owner_id=subject)
        receipt_lease = decision.lease
        if receipt_lease is None:
            raise RuntimeError("idempotency claim returned without ownership data")
        recovered = await _recover_initial_pause_from_session(
            key,
            req,
            recovery_token=receipt_lease.recovery_token,
            owner_id=subject,
        )
        if recovered is not None:
            return recovered

    run_id = f"auto_{uuid.uuid4().hex[:12]}"
    durable_pause = False
    try:
        response = await _execute_autonomous(
            req, run_id=run_id, receipt_lease=receipt_lease
        )
        durable_pause = response.awaiting_user_input
        if receipt_lease is not None:
            try:
                await request_idempotency.complete(
                    receipt_lease, response.model_dump(mode="json")
                )
            except Exception:
                if not durable_pause:
                    raise
                await request_idempotency.reconcile_completed(
                    key,
                    "agent.autonomous",
                    request_payload,
                    response.model_dump(mode="json"),
                )
        return response
    except BaseException as exc:
        if isinstance(exc, asyncio.CancelledError):
            # Cancellation is an uncertain network/process boundary. Keep the
            # bounded lease so an exact retry can take over or repair a pause;
            # deleting it here could orphan a commit whose ACK was lost.
            raise
        if (
            isinstance(exc, IdempotencyConflictError)
            and exc.reason in {"in_progress", "ambiguous"}
        ):
            raise
        if durable_pause:
            # The exact pending response is already represented by the durable
            # pause snapshot. Keep the browser's exact key bound for repair
            # instead of turning a receipt-ack failure into a terminal conflict.
            if isinstance(exc, Exception):
                raise IdempotencyConflictError("in_progress") from exc
            raise
        durable_effect = await _abort_receipt(receipt_lease)
        # 写工具成功后，下一轮 provider 仍可能失败。此时整个请求不可作为
        # 普通 503 自动重试；持久 receipt 不依赖可淘汰的进程内 audit。
        effect_attempted = durable_effect or tool_registry.has_effect_attempt(run_id)
        if (
            isinstance(exc, Exception)
            and effect_attempted
            and not isinstance(exc, SideEffectAmbiguousError)
        ):
            raise SideEffectAmbiguousError("autonomous_request") from exc
        raise
    finally:
        tool_registry.clear_run_policy_state(run_id)


@router.delete("/agent/autonomous/{conversation_id}")
async def cancel_autonomous_session(
    conversation_id: str = ApiPath(
        ...,
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9_-]+$",
    ),
    subject: str = Depends(require_user_id),
) -> dict[str, str]:
    """Cancel only a currently paused HITL session.

    A running owner is never interrupted by this endpoint. Missing, expired,
    and already-completed capabilities are idempotent no-ops for the browser.
    """
    result = await autonomous_sessions.discard_paused(
        conversation_id, **({"owner_id": subject} if isinstance(subject, str) else {}),
    )
    if result.reason == "in_progress":
        raise HTTPException(
            status_code=409,
            detail="conversation 正在续跑，当前不能取消",
        )
    if result.reason == "ambiguous":
        raise IdempotencyConflictError("ambiguous")
    return {
        "status": "canceled" if result.discarded else "missing",
    }


@router.post("/agent/autonomous/continue", response_model=AutonomousResponse)
async def continue_autonomous(
    req: ContinueRequest,
    idempotency_key: Optional[str] = Header(
        default=None, alias="Idempotency-Key"
    ),
    subject: str = Depends(require_user_id),
) -> AutonomousResponse:
    """ask_user 后用户回答的续跑端点。

    协议：把 user_reply 作为 ask_user 的 tool response 填回 messages，从下一轮继续 ReAct。
    """
    key = normalize_idempotency_key(idempotency_key)
    owner_id = subject if isinstance(subject, str) else None
    if owner_id is not None:
        if not await autonomous_sessions.owned(req.conversation_id, owner_id):
            raise HTTPException(404, "conversation 不存在或已过期")
    receipt_lease = None
    if key:
        try:
            decision = await request_idempotency.begin(
                key, "agent.autonomous.continue", req.model_dump(mode="json")
            )
        except IdempotencyConflictError as exc:
            if exc.reason in {"in_progress", "ambiguous"}:
                recovered = await _recover_continue_outcome_from_session(
                    key, req, owner_id=owner_id,
                )
                if recovered is not None:
                    return recovered
            raise
        if decision.replayed:
            return await _validate_replayed_response(
                decision.response, knowledge_owner_id=subject if isinstance(subject, str) else None,
            )
        receipt_lease = decision.lease
        if receipt_lease is None:
            raise RuntimeError("idempotency claim returned without ownership data")

    # 数据库 CAS 认领 session，跨进程也只允许一个续跑 owner。
    continue_fingerprint = request_fingerprint(
        "agent.autonomous.continue", req.model_dump(mode="json")
    )
    try:
        claim = await autonomous_sessions.claim(
            req.conversation_id, continue_fingerprint,
            **({"owner_id": owner_id} if owner_id is not None else {}),
        )
    except BaseException:
        await _abort_receipt(receipt_lease)
        raise
    if not claim.claimed:
        if claim.reason == "completed":
            if claim.outcome is None:
                await _abort_receipt(receipt_lease)
                raise HTTPException(
                    status_code=410,
                    detail="续跑结果记录无效；请重新开始",
                )
            response = await _validate_replayed_response(claim.outcome, knowledge_owner_id=owner_id)
            if receipt_lease is not None:
                await request_idempotency.complete(
                    receipt_lease, response.model_dump(mode="json")
                )
            return response
        await _abort_receipt(receipt_lease)
        if claim.reason == "payload_mismatch":
            raise IdempotencyConflictError("payload_mismatch")
        if claim.reason == "ambiguous":
            raise IdempotencyConflictError("ambiguous")
        if claim.reason == "in_progress":
            raise IdempotencyConflictError("in_progress")
        raise HTTPException(status_code=404, detail="conversation 不存在或已过期")
    if not claim.claim_token:
        raise RuntimeError("session claim returned without ownership data")

    claim_token = claim.claim_token
    if claim.payload is None:
        await autonomous_sessions.consume(req.conversation_id, claim_token)
        await _abort_receipt(receipt_lease)
        logger.error(
            "[autonomous] unreadable persisted session: cid_prefix=%s reason=%s",
            req.conversation_id[:13],
            claim.reason,
        )
        raise HTTPException(
            status_code=410,
            detail="暂停会话数据无效，已安全终止；请重新开始",
        )

    try:
        session = _session_from_payload(req.conversation_id, claim.payload)
    except (TypeError, ValueError, ValidationError) as exc:
        await autonomous_sessions.consume(req.conversation_id, claim_token)
        await _abort_receipt(receipt_lease)
        logger.error(
            "[autonomous] invalid persisted session: cid_prefix=%s error_type=%s",
            req.conversation_id[:13],
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=410,
            detail="暂停会话数据无效，已安全终止；请重新开始",
        ) from exc

    if owner_id is not None and session.user_id != owner_id:
        await autonomous_sessions.release(req.conversation_id, claim_token)
        await _abort_receipt(receipt_lease)
        raise HTTPException(404, "conversation 不存在或已过期")

    # 注入检测尚未改变 session 或执行工具；失败时把 clean claim 原子退回暂停态。
    try:
        is_injection, _ = await check_injection(req.user_reply)
    except BaseException:
        released = await autonomous_sessions.release(
            req.conversation_id, claim_token
        )
        await _abort_receipt(receipt_lease)
        if not released:
            raise IdempotencyConflictError("in_progress")
        raise
    if is_injection:
        logger.warning("[autonomous] continuation blocked by injection policy")
        released = await autonomous_sessions.release(
            req.conversation_id, claim_token
        )
        await _abort_receipt(receipt_lease)
        if not released:
            raise IdempotencyConflictError("in_progress")
        raise HTTPException(
            status_code=422,
            detail="用户回答安全检查未通过，请修改后重试",
        )

    # copy-on-resume：provider 临时失败时保留数据库中的原始 JSON 快照。
    resume_messages = list(session.messages)
    resume_steps = list(session.steps)
    resume_tools_called = list(session.tools_called)
    resume_evidence_registry = dict(session.evidence_registry)
    resume_messages.append({
        "role": "tool",
        "tool_call_id": session.pending_ask_call_id,
        "content": f"User replied: {req.user_reply}",
    })

    progress_started = False
    outcome_committed = False
    outcome_commit_attempted = False

    async def renew_ownership() -> None:
        if receipt_lease is not None:
            renewed = await request_idempotency.renew(receipt_lease)
            if renewed is None:
                raise IdempotencyConflictError("in_progress")
        if not await autonomous_sessions.renew(
            req.conversation_id, claim_token
        ):
            raise IdempotencyConflictError("in_progress")

    async def mark_progress_before_tool_calls() -> None:
        nonlocal progress_started
        marked = await autonomous_sessions.mark_progress(
            req.conversation_id, claim_token
        )
        if not marked:
            raise IdempotencyConflictError("in_progress")
        progress_started = True

    async def handoff_to_next_pause(
        next_session: AutonomousSession,
        response: AutonomousResponse,
    ) -> AutonomousResponse:
        nonlocal outcome_commit_attempted, outcome_committed
        outcome_commit_attempted = True
        handed_off = await autonomous_sessions.handoff(
            req.conversation_id,
            claim_token,
            next_session.conversation_id,
            _session_to_payload(next_session),
            response.model_dump(mode="json"),
        )
        if not handed_off:
            raise RuntimeError("lost autonomous session claim during pause handoff")
        outcome_committed = True
        return response

    run_id = f"auto_cont_{uuid.uuid4().hex[:12]}"
    knowledge_context = (
        KnowledgeAgentContext(session.knowledge_state.model_copy(deep=True))
        if session.knowledge_state is not None else None
    )
    active_registry = knowledge_context.registry if knowledge_context else tool_registry
    try:
        fingerprint = knowledge_context.fingerprint() if knowledge_context else _current_registry_sha256()
        if session.registry_sha256 != fingerprint:
            raise ValueError("persisted tool registry fingerprint is stale")
        active_registry.restore_run_policy_state(
            run_id,
            session.semantic_reservation_digests,
        )
        # 续跑换了 run_id，污点要显式带过来；否则用户一回答，被注入的
        # 正文还在上下文里，写入禁令却已解除。
        if session.untrusted_content:
            active_registry.mark_run_untrusted_content(run_id)
        # 联网机会同样是一次运行一次，续跑不重新给。
        if session.web_search_attempted:
            active_registry.mark_gated_attempt(run_id)
    except ValueError as exc:
        await autonomous_sessions.consume(req.conversation_id, claim_token)
        await _abort_receipt(receipt_lease)
        tool_registry.clear_run_policy_state(run_id)
        logger.warning(
            "[autonomous] invalid persisted tool policy state: cid_prefix=%s",
            req.conversation_id[:13],
        )
        raise HTTPException(
            status_code=410,
            detail="暂停会话安全状态无效，已终止；请重新开始",
        ) from exc
    resume_tool_scope: RequestToolScope | None = None
    if knowledge_context is None:
        try:
            if session.memory_mode is not None:
                resume_scope_kwargs: dict[str, object] = {}
                if session.logical_session_id is not None:
                    resume_scope_kwargs["logical_session_id"] = session.logical_session_id
                resume_tool_scope = RequestToolScope(
                    subject=session.user_id,
                    request_document_id=session.document_id,
                    memory_mode=session.memory_mode,
                    effective_document_id=session.effective_document_id,
                    version=session.scope_version,
                    allow_unbound_document_selection=True,
                    tool_result_provenance={
                        call_id: ToolResultProvenance.from_dict(call_id, entry)
                        for call_id, entry in session.tool_result_provenance.items()
                    },
                    **resume_scope_kwargs,
                )
            else:
                resume_tool_scope = RequestToolScope.for_request(
                    subject=session.user_id,
                    document_id=session.document_id,
                    allow_unbound_document_selection=True,
                )
        except (TypeError, ValueError, KeyError) as exc:
            await autonomous_sessions.consume(req.conversation_id, claim_token)
            await _abort_receipt(receipt_lease)
            tool_registry.clear_run_policy_state(run_id)
            raise HTTPException(
                status_code=410,
                detail="暂停会话范围状态无效，已终止；请重新开始",
            ) from exc

        if (
            resume_tool_scope.memory_mode == "document"
            and resume_tool_scope.effective_document_id is not None
        ):
            try:
                await ensure_document_available(
                    resume_tool_scope.effective_document_id,
                    owner_id=session.user_id,
                )
            except (NotFoundError, PermissionError, ValueError) as exc:
                await autonomous_sessions.consume(req.conversation_id, claim_token)
                await _abort_receipt(receipt_lease)
                tool_registry.clear_run_policy_state(run_id)
                raise HTTPException(
                    status_code=410,
                    detail="暂停会话关联的文档已不可用，已终止；请重新开始",
                ) from exc
            except BaseException:
                await autonomous_sessions.release(req.conversation_id, claim_token)
                await _abort_receipt(receipt_lease)
                tool_registry.clear_run_policy_state(run_id)
                raise

    try:
        resume_context_policy = (
            resolve_context_policy("knowledge", knowledge_profile=knowledge_context.llm_profile)
            if knowledge_context is not None
            else resolve_context_policy("chat")
        )
    except ContextControlError:
        await autonomous_sessions.release(req.conversation_id, claim_token)
        await _abort_receipt(receipt_lease)
        tool_registry.clear_run_policy_state(run_id)
        raise

    if resume_context_policy.mode == "enforce":
        has_raw_evidence = bool(session.evidence_registry) or (
            session.knowledge_state is not None and bool(session.knowledge_state.evidence)
        )
        policy_compatible = (
            session.context_policy_version == resume_context_policy.policy_version
            and session.context_route_fingerprint == resume_context_policy.route_fingerprint
        )
        if not policy_compatible or (has_raw_evidence and not session.context_policy_version):
            await autonomous_sessions.consume(req.conversation_id, claim_token)
            await _abort_receipt(receipt_lease)
            tool_registry.clear_run_policy_state(run_id)
            logger.warning(
                "[autonomous] incompatible context policy on resume: cid_prefix=%s",
                req.conversation_id[:13],
            )
            raise HTTPException(
                status_code=410,
                detail="暂停会话上下文预算策略已变更或不兼容，已安全终止；请重新开始",
            )

    resume_seen_evidence_ids: set[str] = set(session.observed_evidence_ids)
    if knowledge_context is not None:
        resume_seen_evidence_ids.update(knowledge_context.state.observed_evidence_ids)
        knowledge_context.mark_observed(resume_seen_evidence_ids)

    resume_control_version: int | None = None
    if knowledge_context is None:
        try:
            resume_control_version = await get_control_revision(session.user_id)
        except Exception:
            await autonomous_sessions.release(req.conversation_id, claim_token)
            await _abort_receipt(receipt_lease)
            tool_registry.clear_run_policy_state(run_id)
            raise HTTPException(
                status_code=503,
                detail="学习记忆控制状态暂时不可用，请稍后重试",
            ) from None
        expected_control_ver = (
            session.memory_control_version
            if session.memory_control_version is not None
            else 0
        )
        if resume_control_version != expected_control_ver:
            await autonomous_sessions.consume(req.conversation_id, claim_token)
            await _abort_receipt(receipt_lease)
            tool_registry.clear_run_policy_state(run_id)
            raise HTTPException(
                status_code=410,
                detail="学习记忆控制设置已变更，旧暂停会话已安全终止；请重新开始",
            )

    baseline = (
        len(resume_messages),
        len(resume_steps),
        len(resume_tools_called),
        len(resume_evidence_registry),
    )
    # handoff_to_next_pause 会在 _run_react_loop 返回前提交结果并置位
    # outcome_committed，此时下面这个绑定还不存在。显式初始化让异常处理
    # 能够区分"已提交且拿得到响应"和"已提交但引用未绑定"。
    response: AutonomousResponse | None = None
    try:
        if knowledge_context is not None:
            await knowledge_context.ensure_current(verify_web=True)
        response = await _run_react_loop(
            messages=resume_messages, plan=session.plan,
            steps=resume_steps, tools_called=resume_tools_called,
            user_id=session.user_id, document_id=session.document_id,
            starting_round=session.rounds_used, run_id=run_id,
            evidence_registry=resume_evidence_registry,
            grounding_required=session.grounding_required,
            receipt_lease=receipt_lease,
            on_before_round=renew_ownership,
            on_before_tool_calls=renew_ownership,
            on_before_tool_dispatch=mark_progress_before_tool_calls,
            pause_session_saver=handoff_to_next_pause,
            knowledge_context=knowledge_context,
            tool_scope=resume_tool_scope,
            context_policy=resume_context_policy,
            seen_evidence_ids=resume_seen_evidence_ids,
            memory_control_version=resume_control_version,
            **({"retrieval_only": True} if session.retrieval_only else {}),
        )
        if not outcome_committed:
            outcome_commit_attempted = True
            if not await autonomous_sessions.finish(
                req.conversation_id,
                claim_token,
                response.model_dump(mode="json"),
            ):
                raise RuntimeError("lost autonomous session claim during completion")
            outcome_committed = True
        if receipt_lease is not None:
            await request_idempotency.complete(
                receipt_lease, response.model_dump(mode="json")
            )
        return response
    except BaseException as exc:
        if (
            outcome_commit_attempted
            and receipt_lease is not None
            and isinstance(exc, Exception)
        ):
            try:
                recovered = await _recover_continue_outcome_from_session(
                    receipt_lease.key,
                    req,
                    owner_id=owner_id,
                )
            except Exception as recovery_exc:
                raise IdempotencyConflictError("in_progress") from recovery_exc
            if recovered is not None:
                return recovered
        if isinstance(exc, Exception):
            # A long provider call can outlive the session lease.  finish or
            # handoff then reports ordinary False/RuntimeError, while a round
            # fence reports IdempotencyConflictError.  Recheck ownership for
            # both shapes before deciding whether this is a normal provider
            # failure or a peer-owned/canonical state transition.
            session_still_owned = await autonomous_sessions.renew(
                req.conversation_id, claim_token
            )
        else:
            session_still_owned = True
        if (
            isinstance(exc, Exception)
            and (
                not session_still_owned
                or isinstance(exc, IdempotencyConflictError)
            )
        ):
            inspection = await autonomous_sessions.inspect(
                req.conversation_id, **({"owner_id": owner_id} if owner_id is not None else {}),
            )
            if (
                inspection is not None
                and inspection.state == "completed"
                and inspection.outcome is not None
                and inspection.continue_fingerprint == continue_fingerprint
            ):
                recovered_response = await _validate_replayed_response(
                    inspection.outcome, knowledge_owner_id=owner_id,
                )
                if receipt_lease is not None:
                    await request_idempotency.reconcile_completed(
                        receipt_lease.key,
                        "agent.autonomous.continue",
                        req.model_dump(mode="json"),
                        recovered_response.model_dump(mode="json"),
                        allow_effect_started=True,
                    )
                return recovered_response
            if inspection is not None and inspection.state == "ambiguous":
                await _abort_receipt(receipt_lease)
                raise IdempotencyConflictError("ambiguous") from exc
            if inspection is not None and inspection.state == "in_flight":
                if session_still_owned and not progress_started:
                    await autonomous_sessions.release(
                        req.conversation_id, claim_token
                    )
                raise IdempotencyConflictError("in_progress") from exc
            if (
                inspection is not None
                and inspection.state == "paused"
                and inspection.continue_fingerprint == continue_fingerprint
            ):
                # Inspect may reap our expired clean session lease back to the
                # same canonical pause. Drop only our fenced receipt claim and
                # let the exact browser request acquire both leases again.
                await _abort_receipt(receipt_lease)
                raise IdempotencyConflictError("in_progress") from exc
        trajectory_progressed = baseline != (
            len(resume_messages),
            len(resume_steps),
            len(resume_tools_called),
            len(resume_evidence_registry),
        )
        business_tool_dispatched = len(resume_tools_called) > baseline[2]
        if outcome_committed:
            if not isinstance(exc, Exception):
                raise
            if response is None:
                # 结果已经提交，但本地拿不到那份响应，无法用它对账收据。
                # 报 ambiguous 让调用方带原 key 重试，从会话快照取回结果。
                raise IdempotencyConflictError("in_progress") from exc
            if receipt_lease is not None:
                try:
                    await request_idempotency.reconcile_completed(
                        receipt_lease.key,
                        "agent.autonomous.continue",
                        req.model_dump(mode="json"),
                        response.model_dump(mode="json"),
                        allow_effect_started=True,
                    )
                except Exception:
                    # Keep the canonical session outcome and exact browser key;
                    # the next retry can repeat this repair without rerunning.
                    raise IdempotencyConflictError("in_progress") from exc
                return response
            raise

        # Registry 在非幂等/未知 handler 前写 started marker。即使工具已开始而
        # trajectory 尚未来得及 append，也必须 fail closed，避免重放副作用。
        durable_effect = await _abort_receipt(receipt_lease)
        effect_attempted = (
            durable_effect or tool_registry.has_effect_attempt(run_id)
        )
        # Model/control trajectory changes are still local until a terminal
        # outcome is journaled. Only an actually dispatched business tool (or
        # its durable side-effect marker) makes a retry unsafe.
        progressed = (
            progress_started or business_tool_dispatched or effect_attempted
        )

        if not progressed:
            released = await autonomous_sessions.release(
                req.conversation_id, claim_token
            )
            if released:
                raise

        await autonomous_sessions.consume(req.conversation_id, claim_token)

        logger.warning(
            "[autonomous] continuation terminated fail-closed: "
            "cid_prefix=%s progressed=%s trajectory_changed=%s",
            req.conversation_id[:13],
            progressed,
            trajectory_progressed,
        )
        if knowledge_context and isinstance(exc, HTTPException) and exc.status_code in {409, 410, 503}:
            raise
        if isinstance(exc, Exception):
            raise HTTPException(
                status_code=410,
                detail=(
                    "续跑已执行部分操作，无法安全重试；请重新开始"
                    if progressed
                    else "暂停会话已过期或状态已变化；请重新开始"
                ),
            ) from exc
        raise
    finally:
        tool_registry.clear_run_policy_state(run_id)
