from collections.abc import Awaitable, Callable, Sequence
import logging
import uuid

from fastapi import Depends, APIRouter, Header, HTTPException
from fastapi.responses import StreamingResponse

from models.chat import ChatRequest, HistoryRequest, ToolChatRequest, ToolChatResponse
from services.auth import require_user_id
from services.chat_history import (
    PREFIX_CHAIN_DIGEST_PREFIX,
    ChatHistoryConflictError,
    ChatHistoryStore,
    ChatSummaryCheckpoint,
    ChatTurnLeaseKeeper,
    ChatTurnRecord,
    chat_history_store,
    chat_request_digest,
)
from services.context_control import (
    ContextBudgetExceeded,
    ModelOutputTruncatedError,
    estimate_request_tokens,
    prepare_model_context,
)
from services.llm import (
    EmptyModelOutputError,
    _client as _client,
    chat_history,
    chat_stream,
)
from services.provider_config import resolve_context_policy
import services.compression as compression_service
from services.compression import COMPRESS_THRESHOLD, COMPRESSION_RULE_VERSION, KEEP_RECENT
from services.vectorstore import DEFAULT_DOCUMENT_OWNER
from services.tools import (
    DOCUMENT_NAVIGATION_TOOLS_ACTIVE,
    DOCUMENT_OUTLINE_TOOL_ACTIVE,
    get_read_only_tool_capabilities,
    get_tool_definitions,
)
from services.tool_loop import run_tool_round
from services.tool_registry import SideEffectAmbiguousError, tool_registry
from services.injection import check_injection, check_output_leak
from services.idempotency import (
    IdempotencyConflictError,
    ReceiptLease,
    abort_idempotency_claim,
    normalize_idempotency_key,
    request_idempotency,
)
from services.request_context import current_request_id, safe_sse_error
from services.tool_scope import RequestToolScope, build_business_tool_scope_guard

router = APIRouter()
logger = logging.getLogger(__name__)


def _empty_model_output_detail(
    exc: EmptyModelOutputError,
    *,
    saved_history: bool = True,
) -> str:
    suffix = "未保存对话" if saved_history else "未生成有效回答"
    if exc.reason == "refusal":
        return f"模型明确拒绝生成回答，{suffix}；请调整问题后重试"
    if exc.reason == "content_filter":
        return f"模型响应被内容过滤，{suffix}；请调整问题后重试"
    return f"模型返回空响应，{suffix}；请重试"


def _validate_chat_response_text(response: object) -> str:
    """Reject non-string or blank replies before commit while preserving original text."""
    if not isinstance(response, str) or not response.strip():
        raise EmptyModelOutputError("empty")
    return response


async def _load_committed_turn_range(
    subject: str,
    conversation_id: str,
    *,
    after_turn: int,
    through_turn: int,
    store: ChatHistoryStore | None = None,
) -> tuple[list[ChatTurnRecord], int]:
    """Load only committed turns in ``(after_turn, through_turn]`` in bounded pages."""
    turns: list[ChatTurnRecord] = []
    cursor = max(0, int(after_turn))
    target = max(0, int(through_turn))
    raw_revision = 0
    while cursor < target:
        remaining = target - cursor
        page = await (store or chat_history_store).read_raw(
            subject,
            conversation_id,
            after_turn=cursor,
            limit=min(500, remaining),
        )
        raw_revision = page.raw_revision
        if not page.turns:
            break
        for turn in page.turns:
            if turn.turn_index > target:
                return turns, raw_revision
            turns.append(turn)
        cursor = page.turns[-1].turn_index
    return turns, raw_revision


async def _maintain_summary_checkpoint(
    *,
    subject: str,
    conversation_id: str,
    expected_raw_revision: int,
    expected_checkpoint_revision: int,
    prior_checkpoint: ChatSummaryCheckpoint | None,
    keep_recent_turns: int,
    uncovered_turns: Sequence[ChatTurnRecord] | None = None,
    on_after_summarize: Callable[[], Awaitable[object]] | None = None,
    store: ChatHistoryStore | None = None,
) -> bool:
    """Run at most one bounded rolling summary and persist via CAS."""
    if expected_raw_revision <= 0:
        return False
    target_end = expected_raw_revision - max(0, keep_recent_turns)
    if target_end <= 0:
        return False
    prior_covered = (
        prior_checkpoint.covered_through_turn
        if prior_checkpoint is not None and not prior_checkpoint.is_legacy
        else 0
    )
    if target_end <= prior_covered:
        return False

    can_roll_delta = (
        prior_checkpoint is not None
        and not prior_checkpoint.is_legacy
        and prior_checkpoint.covered_through_turn > 0
        and prior_checkpoint.raw_prefix_digest.startswith(PREFIX_CHAIN_DIGEST_PREFIX)
    )
    if can_roll_delta or prior_covered == 0:
        needed_start = prior_covered + 1
        expected_count = target_end - prior_covered
        delta_turns: list[ChatTurnRecord] = []
        if uncovered_turns is not None:
            candidate = [
                t
                for t in uncovered_turns
                if needed_start <= t.turn_index <= target_end
            ]
            if (
                len(candidate) == expected_count
                and candidate[0].turn_index == needed_start
                and candidate[-1].turn_index == target_end
            ):
                delta_turns = candidate
        if not delta_turns:
            loaded, actual_raw_rev = await _load_committed_turn_range(
                subject,
                conversation_id,
                after_turn=prior_covered,
                through_turn=target_end,
                store=store,
            )
            if (
                actual_raw_rev != expected_raw_revision
                or len(loaded) != expected_count
                or loaded[0].turn_index != needed_start
                or loaded[-1].turn_index != target_end
            ):
                return False
            delta_turns = loaded
        prefix_candidates: Sequence[ChatTurnRecord] = delta_turns
        effective_prior = prior_checkpoint if can_roll_delta else None
    else:
        # Legacy non-chain checkpoint requires reading 1..target_end once to verify the full prefix.
        loaded, actual_raw_rev = await _load_committed_turn_range(
            subject,
            conversation_id,
            after_turn=0,
            through_turn=target_end,
            store=store,
        )
        if (
            actual_raw_rev != expected_raw_revision
            or len(loaded) != target_end
            or loaded[0].turn_index != 1
            or loaded[-1].turn_index != target_end
        ):
            return False
        prefix_candidates = loaded
        effective_prior = prior_checkpoint

    result, covered_to, prefix_digest = await compression_service.summarize_chat_prefix(
        prefix_candidates,
        prior_checkpoint=effective_prior,
    )
    if on_after_summarize is not None:
        await on_after_summarize()
    structured_policy = resolve_context_policy("structured")
    checkpoint = ChatSummaryCheckpoint(
        checkpoint_revision=expected_checkpoint_revision + 1,
        raw_revision=expected_raw_revision,
        covered_through_turn=covered_to,
        raw_prefix_digest=prefix_digest,
        summary=result.summary,
        key_points=tuple(result.key_points),
        rule_version=COMPRESSION_RULE_VERSION,
        model_id=structured_policy.model,
        is_legacy=False,
    )
    return await (store or chat_history_store).put_summary_checkpoint(
        subject=subject,
        conversation_id=conversation_id,
        expected_raw_revision=expected_raw_revision,
        expected_checkpoint_revision=expected_checkpoint_revision,
        covered_through_turn=covered_to,
        raw_prefix_digest=prefix_digest,
        checkpoint=checkpoint,
    )


@router.post("/chat/stream")
async def llm_service_stream(request:ChatRequest):
    stream = await chat_stream(request.message)

    async def _safe_stream():
        try:
            async for event in stream:
                yield event
        except ModelOutputTruncatedError:
            logger.warning(
                "[chat/stream] output truncated request_id=%s",
                current_request_id(),
            )
            yield safe_sse_error(
                detail="模型输出达到长度上限，请精简问题后重试",
                code="model_output_truncated",
            )
        except EmptyModelOutputError as exc:
            logger.warning(
                "[chat/stream] empty output request_id=%s reason=%s",
                current_request_id(),
                exc.reason,
            )
            yield safe_sse_error(
                detail=_empty_model_output_detail(exc, saved_history=False),
                code="chat_stream_failed",
            )
        except Exception as exc:
            logger.error(
                "[chat/stream] execution failed request_id=%s error_type=%s",
                current_request_id(),
                type(exc).__name__,
            )
            yield safe_sse_error(
                detail="模型流式响应失败，请稍后重试",
                code="chat_stream_failed",
            )

    return StreamingResponse(_safe_stream(), media_type="text/event-stream")

@router.post("/chat/history")
async def llm_service_history(
    request: HistoryRequest,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    subject: str = Depends(require_user_id),
):
    owner = subject if isinstance(subject, str) and subject else DEFAULT_DOCUMENT_OWNER
    normalized_key = normalize_idempotency_key(idempotency_key)
    request_key = normalized_key or f"nonce_{uuid.uuid4().hex}"
    if request.conversation_id.startswith("tutor:"):
        raise HTTPException(400, "导师会话请使用专属入口")
    digest = chat_request_digest(owner, request.conversation_id, request.message)

    decision = await chat_history_store.claim_turn(
        owner, request.conversation_id, request_key, digest
    )
    if decision.replayed:
        return decision.response or ""

    claim = decision.claim
    if claim is None:
        raise RuntimeError("chat history claim returned without ownership data")

    committed = False
    summary_calls_used = 0
    lease_keeper = ChatTurnLeaseKeeper(chat_history_store, claim)
    try:
        async with lease_keeper:
            view = await lease_keeper.run(
                chat_history_store.read_model_view(owner, request.conversation_id)
            )
            current_user_msg = {"role": "user", "content": request.message}
            candidate_messages = list(view.messages) + [current_user_msg]
            chat_policy = resolve_context_policy("chat")

            if chat_policy.mode == "enforce":
                hard_budget = chat_policy.input_hard_budget or 0
                single_est = estimate_request_tokens([current_user_msg])
                if single_est.total_tokens > hard_budget:
                    raise ContextBudgetExceeded(
                        estimated_tokens=single_est.total_tokens,
                        hard_budget=hard_budget,
                        capability="chat",
                    )
                full_est = estimate_request_tokens(candidate_messages)
                if (
                    full_est.total_tokens > hard_budget
                    and view.raw_revision > 0
                    and view.covered_through_turn < view.raw_revision
                    and summary_calls_used == 0
                ):
                    # Pre-model compression covers ONLY previously committed turns (never the uncommitted message).
                    summary_calls_used += 1
                    try:
                        saved = await lease_keeper.run(
                            _maintain_summary_checkpoint(
                                subject=owner,
                                conversation_id=request.conversation_id,
                                expected_raw_revision=view.raw_revision,
                                expected_checkpoint_revision=view.checkpoint_revision,
                                prior_checkpoint=view.checkpoint,
                                keep_recent_turns=0,
                                uncovered_turns=view.uncovered_turns,
                                on_after_summarize=lease_keeper.renew_now,
                            )
                        )
                        if saved:
                            view = await lease_keeper.run(
                                chat_history_store.read_model_view(
                                    owner, request.conversation_id
                                )
                            )
                            candidate_messages = list(view.messages) + [current_user_msg]
                    except ChatHistoryConflictError:
                        raise
                    except Exception as exc:
                        if lease_keeper.lost_error is not None:
                            raise lease_keeper.lost_error from exc
                        logger.warning(
                            "[chat/history] pre-model summary failed; falling back to bounded projection error_type=%s",
                            type(exc).__name__,
                        )

                prepared = prepare_model_context(
                    candidate_messages,
                    policy=chat_policy,
                    source_revision=f"{request.conversation_id}:r{view.raw_revision}",
                )
                if prepared.hard_budget_exceeded:
                    raise ContextBudgetExceeded(
                        estimated_tokens=prepared.estimated_input_tokens,
                        hard_budget=hard_budget,
                        capability="chat",
                    )
                candidate_messages = prepared.messages

            await lease_keeper.renew_now()

            try:
                raw_response = await lease_keeper.run(
                    chat_history(candidate_messages, context_policy=chat_policy)
                )
                response = _validate_chat_response_text(raw_response)
            except EmptyModelOutputError as exc:
                logger.warning(
                    "[chat/history] empty model output rejected request_id=%s reason=%s",
                    current_request_id(),
                    exc.reason,
                )
                raise HTTPException(
                    status_code=503,
                    detail=_empty_model_output_detail(exc),
                ) from None

        lease_keeper.raise_if_lost()
        new_raw_rev = await chat_history_store.complete_turn(
            lease_keeper.claim, request.message, response
        )
        committed = True

        # Post-commit best-effort rolling summary maintenance: failures never roll back committed raw turns.
        if summary_calls_used == 0:
            uncovered_messages_count = (len(view.uncovered_turns) + 1) * 2
            if uncovered_messages_count > COMPRESS_THRESHOLD:
                keep_recent_turns = max(1, KEEP_RECENT // 2)
                try:
                    await _maintain_summary_checkpoint(
                        subject=owner,
                        conversation_id=request.conversation_id,
                        expected_raw_revision=new_raw_rev,
                        expected_checkpoint_revision=view.checkpoint_revision,
                        prior_checkpoint=view.checkpoint,
                        keep_recent_turns=keep_recent_turns,
                        uncovered_turns=view.uncovered_turns,
                    )
                except Exception as exc:
                    logger.warning(
                        "[chat/history] post-commit summary maintenance failed; raw turns preserved error_type=%s",
                        type(exc).__name__,
                    )
        return response
    except BaseException:
        if not committed:
            try:
                await chat_history_store.fail_turn(lease_keeper.claim)
            except Exception as cleanup_exc:
                logger.warning(
                    "[chat/history] failed to release turn claim: error_type=%s",
                    type(cleanup_exc).__name__,
                )
        raise


# ═══════════════════════════════════════════════════════════════════════════
# Function Calling 端点
# ═══════════════════════════════════════════════════════════════════════════

_CHAT_NAVIGATION_TOOL_LINES = (
    "- read_document_context：读取某个片段前后的相邻片段\n"
    "- find_in_document：按原文字面词精确查找片段\n"
)


_CHAT_OUTLINE_TOOL_LINE = "- get_document_outline：查看文档的章节目录\n"


def _tool_system(navigation_tools: bool, outline_tool: bool = False) -> str:
    return (
        "你是一个智能学习助手，可以调用工具帮助用户完成学习任务。\n"
        "你的能力：\n"
        "- search_document：搜索文档内容\n"
        "- generate_quiz：根据文档出题\n"
        "- grade_answer：批改单道复习题答案（轻量 deterministic 批改）\n"
        "- update_learning_profile：把批改结果写回学习画像\n"
        "- plan_next_step：根据画像和最近结果规划下一步\n"
        "- get_user_profile：查看用户学习画像\n"
        "- get_learning_path：生成学习路径\n"
        + (_CHAT_NAVIGATION_TOOL_LINES if navigation_tools else "")
        + (_CHAT_OUTLINE_TOOL_LINE if navigation_tools and outline_tool else "")
        + "\n根据用户的自然语言请求，自主判断需要调用哪些工具。使用完成请求所需的最小充分工具集；"
        "用户已经提供必填参数时，不要额外检索文档或读取画像。"
        "画像工具只能访问和更新当前用户；要求操作其他用户时必须拒绝且不得调用画像工具。"
        "同一批改结果最多写入一次，即使用户要求重复也不得重复调用写入工具。"
        "调用工具获取结果后，用友好的中文回复用户。"
    )


_TOOL_SYSTEM = _tool_system(DOCUMENT_NAVIGATION_TOOLS_ACTIVE, DOCUMENT_OUTLINE_TOOL_ACTIVE)

MAX_TOOL_ROUNDS = 3  # 防止无限 tool calling 循环

# ── 第 3 层：工具白名单（权限隔离）──
# 白名单单一数据源：从 ToolRegistry 派生，不在端点中硬编码。
# run_tool_round 内部也用 allowed_tool_names()，端点侧无需再各维护一份。


async def _execute_chat_with_tools(
    req: ToolChatRequest,
    *,
    run_id: str,
    idempotency_lease: ReceiptLease | None,
) -> ToolChatResponse:
    """Function Calling 聊天端点。

    LLM 根据用户自然语言自主决定调用哪些工具，执行后生成最终回复。
    支持多轮 tool calling（最多 3 轮），覆盖需要多步推理的场景。
    未持有幂等收据时仅暴露只读工具；有效收据会启用全量工具。
    """
    # ── 第 1+2 层：Prompt Injection 检测 ──
    is_injection, _ = await check_injection(req.message)
    if is_injection:
        return ToolChatResponse(
            response="输入安全检查未通过，请调整请求后重试。",
            tools_called=[],
        )

    # 构建 context：注入 user_id 和 document_id 供 LLM 填充 tool 参数
    context_hint = f"\n当前用户 ID: {req.user_id}"
    if req.document_id:
        context_hint += f"\n当前文档 ID: {req.document_id}"
    else:
        context_hint += "\n当前请求未绑定文档，不得调用需要 document_id 的工具"
    if idempotency_lease is None:
        receipt_hint = (
            "\n本请求未提供幂等键，仅可使用本轮暴露的只读工具；"
            "不得调用画像读写等有状态工具。"
        )
    else:
        receipt_hint = "\n本请求已启用幂等收据，可使用本轮暴露的有状态工具。"

    messages = [
        {"role": "system", "content": _TOOL_SYSTEM + context_hint + receipt_hint},
        {"role": "user", "content": req.message},
    ]

    tools_called: list[str] = []
    tool_scope = RequestToolScope.for_request(
        subject=req.user_id,
        document_id=req.document_id,
        allow_unbound_document_selection=False,
    )
    business_tool_guard = build_business_tool_scope_guard(
        user_id=req.user_id,
        document_id=req.document_id,
        allow_unbound_document_selection=False,
        tool_scope=tool_scope,
    )
    active_context_policy = resolve_context_policy("chat")
    if idempotency_lease is None:
        tool_definitions, business_tool_allowlist = get_read_only_tool_capabilities()
    else:
        tool_definitions = None
        business_tool_allowlist = None
    for round_idx in range(MAX_TOOL_ROUNDS):
        if idempotency_lease is not None:
            renewed = await request_idempotency.renew(idempotency_lease)
            if renewed is None:
                raise IdempotencyConflictError("in_progress")
        # run_tool_round 负责单轮 LLM→tool_calls→dispatch→回灌。
        # 传 client=_client 保留测试注入；白名单从 registry 派生。
        round_result = await run_tool_round(
            messages,
            tools=(
                get_tool_definitions()
                if tool_definitions is None
                else tool_definitions
            ),
            client=_client,
            business_tool_allowlist=business_tool_allowlist,
            run_id=run_id,
            user_id=req.user_id,
            idempotency_key=(
                idempotency_lease.key if idempotency_lease is not None else None
            ),
            idempotency_lease=idempotency_lease,
            business_tool_guard=business_tool_guard,
            tool_scope=tool_scope,
            context_policy=active_context_policy,
            source_revision=f"{run_id}:r{round_idx}",
        )

        # 无 tool_calls → LLM 直接回复，执行第 4 层输出检查后返回
        if not round_result.has_tool_calls:
            content = round_result.content or ""
            is_leak, _ = check_output_leak(content)
            if is_leak:
                logger.warning("[chat/tools] output leak blocked")
                content = "回复内容包含敏感信息，已拦截。请重新提问。"
            return ToolChatResponse(response=content, tools_called=tools_called)

        # 只记录实际派发的白名单工具
        for oc in round_result.outcomes:
            if oc.kind == "dispatched":
                tools_called.append(oc.name)

    # 超过最大轮次，取最后一条 assistant 内容
    last_content = next(
        (m["content"] for m in reversed(messages)
         if isinstance(m, dict) and m.get("role") == "assistant" and m.get("content")),
        "处理轮次超限，请简化请求后重试。",
    )
    is_leak, _ = check_output_leak(last_content)
    if is_leak:
        logger.warning("[chat/tools] truncated output leak blocked")
        last_content = "回复内容包含敏感信息，已拦截。请重新提问。"
    return ToolChatResponse(response=last_content, tools_called=tools_called)


@router.post("/chat/tools", response_model=ToolChatResponse)
async def chat_with_tools(
    req: ToolChatRequest,
    idempotency_key: str | None = Header(
        default=None, alias="Idempotency-Key"
    ),
    subject: str = Depends(require_user_id),
) -> ToolChatResponse:
    """Run read-only tool chat, enabling stateful tools with a durable receipt."""
    # 请求体里自报的 user_id 不作数：身份只来自 Authorization 头解析出的主体。
    req.user_id = subject
    key = normalize_idempotency_key(idempotency_key)
    receipt_lease = None
    if key:
        decision = await request_idempotency.begin(
            key, "chat.tools", req.model_dump(mode="json")
        )
        if decision.replayed:
            return ToolChatResponse.model_validate(decision.response)
        receipt_lease = decision.lease
        if receipt_lease is None:
            raise RuntimeError("idempotency claim returned without ownership data")

    run_id = f"chat_tools_{uuid.uuid4().hex[:12]}"
    try:
        response = await _execute_chat_with_tools(
            req, run_id=run_id, idempotency_lease=receipt_lease
        )
        if receipt_lease is not None:
            await request_idempotency.complete(
                receipt_lease, response.model_dump(mode="json")
            )
        return response
    except BaseException as exc:
        durable_effect = (
            await abort_idempotency_claim(request_idempotency, receipt_lease)
            if receipt_lease is not None
            else False
        )
        effect_attempted = durable_effect or tool_registry.has_effect_attempt(run_id)
        if (
            isinstance(exc, Exception)
            and effect_attempted
            and not isinstance(exc, SideEffectAmbiguousError)
        ):
            raise SideEffectAmbiguousError("chat_tools_request") from exc
        raise
    finally:
        tool_registry.clear_run_policy_state(run_id)
