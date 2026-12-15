import logging
import uuid
from collections import OrderedDict

from fastapi import Depends, APIRouter, Header
from fastapi.responses import StreamingResponse

from models.chat import ChatRequest, HistoryRequest, ToolChatRequest, ToolChatResponse
from services.auth import require_user_id
from services.context_control import ModelOutputTruncatedError
from services.llm import _client as _client, chat_stream, chat_history
from services.provider_config import resolve_context_policy
from services.compression import compress_chat_history, COMPRESS_THRESHOLD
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

# 进程内对话历史：只在单 worker 拓扑下成立，进程重启即丢失，不跨副本共享。
# 用有界 LRU 限制会话数——没有上限的话，每个新出现的 conversation_id 都会
# 永久占住一份历史。淘汰模式与 services/vectorstore.py 的 _bm25_cache 一致。
MAX_TRACKED_CONVERSATIONS = 200

conversations: "OrderedDict[str, list]" = OrderedDict()


def _touch_history(conversation_id: str) -> list:
    """取出该会话的历史并标记为最近使用，超出上限时淘汰最久未用的会话。"""
    history = conversations.pop(conversation_id, [])
    conversations[conversation_id] = history
    while len(conversations) > MAX_TRACKED_CONVERSATIONS:
        conversations.popitem(last=False)
    return history


router = APIRouter()
logger = logging.getLogger(__name__)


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
async def llm_service_history(request: HistoryRequest):
    history = _touch_history(request.conversation_id)
    history.append({"role": "user", "content": request.message})
    response = await chat_history(history)
    history.append({"role": "assistant", "content": response})

    # 超过阈值时自动压缩旧消息，保持 context 窗口可控
    if len(history) > COMPRESS_THRESHOLD:
        conversations[request.conversation_id] = await compress_chat_history(history)

    return response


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

    示例：
      用户: "帮我出 5 道关于 Transformer 的选择题"
      LLM → tool_call: generate_quiz(document_id=..., topic="Transformer", count=5)
      → 执行工具 → LLM 生成包含题目的自然语言回复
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
