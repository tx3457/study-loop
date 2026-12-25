from collections.abc import Callable
from typing import Optional

from openai import AsyncOpenAI, LengthFinishReasonError

from services.context_control import (
    VALID_OUTPUT_PARAMETERS,
    ContextBudgetExceeded,
    ContextPolicy,
    ContextPolicyConfigurationError,
    ModelOutputTruncatedError,
    PreparedContext,
    ProviderContextOverflow,
    context_metrics,
    is_provider_context_overflow_error,
    prepare_model_context,
)
from services.provider_config import (
    PROVIDER_REQUEST_DEADLINE_SECONDS,
    ManagedProviderClient,
    build_managed_async_openai,
    load_provider_configs,
    resolve_context_policy,
    run_with_provider_deadline,
)
from services.retry import with_retry
from services.usage import usage_ledger

_provider_configs = load_provider_configs()
_chat_config = _provider_configs["chat"]
_structured_config = _provider_configs["structured"]

api_key = _chat_config.api_key
base_url = _chat_config.base_url
model = _chat_config.model

# 模块级共享 client：统一 LLM 入口默认用它；调用方可注入自己的 client（测试 mock / 多租户）。
_client = build_managed_async_openai(_chat_config)

# ── 结构化输出（json_schema）供应商分离 ──────────────────────────────────────
# DeepSeek 等厂商不支持 OpenAI 的 json_schema response_format（实测 400:
# "This response_format type is unavailable now"）。chat 切换厂商时，所有
# beta.chat.completions.parse 调用仍走 STRUCTURED_*（未配置则跟随 LLM_*）。
# SiliconFlow 高峰期 TLS 建连可达 4-6s，超过 openai SDK 默认 connect=5.0s →
# 全部请求在握手阶段就 APITimeoutError。放宽 connect 超时。
structured_model = _structured_config.model
structured_client = build_managed_async_openai(_structured_config)


class EmptyModelOutputError(RuntimeError):
    """The provider returned neither text nor a candidate tool call."""

    def __init__(self, reason: str = "empty") -> None:
        self.reason = reason
        super().__init__(f"model returned no usable output: {reason}")


def _field(value, name: str, default=None):
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _empty_output_reason(response) -> str | None:
    choices = _field(response, "choices", []) or []
    if not choices:
        return "empty"
    choice = choices[0]
    # Token truncation has its own caller-side classifier and must not consume
    # the one empty-output retry or be mislabeled as an empty completion.
    if _field(choice, "finish_reason") == "length":
        return None
    message = _field(choice, "message")
    if message is None:
        return "empty"
    if _field(message, "refusal"):
        return "refusal"
    if _field(choice, "finish_reason") == "content_filter":
        return "content_filter"
    if _field(message, "tool_calls"):
        return None
    content = _field(message, "content")
    if isinstance(content, str):
        if content.strip():
            return None
    elif content:
        return None
    return "empty"


def _response_usage_tokens(response) -> tuple[int | None, int | None]:
    usage = _field(response, "usage")
    if usage is None:
        return None, None
    prompt = _field(usage, "prompt_tokens")
    completion = _field(usage, "completion_tokens")
    return (
        prompt if isinstance(prompt, int) and not isinstance(prompt, bool) else None,
        completion if isinstance(completion, int) and not isinstance(completion, bool) else None,
    )


def _client_provider_identity(use_client) -> str | None:
    if isinstance(use_client, ManagedProviderClient):
        return use_client._config.provider_identity
    raw_base = getattr(use_client, "base_url", None)
    if raw_base is not None:
        text = str(raw_base).strip().rstrip("/")
        if text.startswith(("http://", "https://")):
            return text.lower()
    return None


def _requested_output_tokens(kwargs: dict) -> int | None:
    raw = kwargs.get("max_completion_tokens")
    if raw is None:
        raw = kwargs.get("max_tokens")
    if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
        return raw
    return None


def _resolve_active_policy(
    capability: str,
    context_policy: ContextPolicy | None,
    kwargs: dict,
) -> ContextPolicy:
    requested_out = _requested_output_tokens(kwargs)
    if context_policy is not None:
        return (
            context_policy.with_output_tokens(requested_out)
            if requested_out is not None
            else context_policy
        )
    return resolve_context_policy(
        capability,
        requested_output_tokens=requested_out,
    )


def _check_route_binding(
    policy: ContextPolicy,
    use_client,
    effective_model: str | None,
) -> str | None:
    """Return a mismatch reason if actual model/client route disagrees with ``policy``."""
    if not policy.is_complete_for_enforce:
        return "incomplete_context_policy"
    if effective_model != policy.model:
        return "model_route_mismatch"
    client_identity = _client_provider_identity(use_client)
    if (
        client_identity is not None
        and policy.provider_identity is not None
        and client_identity != policy.provider_identity
    ):
        return "provider_route_mismatch"
    return None


def _normalize_output_kwargs(kwargs: dict, policy: ContextPolicy) -> dict:
    """Enforce a single output-limit dialect; never send max_tokens and max_completion_tokens together."""
    out = dict(kwargs)
    if policy.output_parameter not in VALID_OUTPUT_PARAMETERS:
        raise ContextPolicyConfigurationError(policy.capability, "invalid_output_parameter")
    other = (
        "max_tokens"
        if policy.output_parameter == "max_completion_tokens"
        else "max_completion_tokens"
    )
    out.pop(other, None)
    out[policy.output_parameter] = policy.output_tokens
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 统一 LLM 入口：为经本模块发起的调用应用上下文预算、退避重试和总时间预算。
# ═══════════════════════════════════════════════════════════════════════════
async def llm_chat(
    messages: list,
    *,
    client: Optional[AsyncOpenAI] = None,
    max_retries: int = 2,
    base_delay: float = 1.0,
    timeout: Optional[float] = None,
    total_timeout: Optional[float] = PROVIDER_REQUEST_DEADLINE_SECONDS,
    require_nonempty_response: bool = False,
    reject_truncated_output: bool = False,
    context_policy: ContextPolicy | None = None,
    prepared_context: PreparedContext | None = None,
    context_rebuilder: Callable[[int], PreparedContext] | None = None,
    source_revision: str = "0",
    **kwargs,
):
    """统一 chat.completions.create 入口，带上下文预算控制、重试和端到端时间预算。

    透传 model 之外的全部 kwargs（tools / tool_choice / temperature / max_tokens / stream...）。
    model 默认取模块级配置，可被 kwargs 覆盖。context_policy 等内部参数绝不透传给供应商。
    """
    use_client = client or _client
    kwargs.setdefault("model", model)
    policy = _resolve_active_policy("chat", context_policy, kwargs)
    effective_model = kwargs.get("model")
    tools_schema = kwargs.get("tools")
    response_format = kwargs.get("response_format")
    is_stream = bool(kwargs.get("stream"))

    if policy.mode == "off":
        active_prepared = prepared_context
        send_messages = messages
        send_kwargs = dict(kwargs)
    else:
        mismatch_reason = _check_route_binding(policy, use_client, effective_model)
        if policy.mode == "enforce":
            if mismatch_reason is not None:
                raise ContextPolicyConfigurationError(policy.capability, mismatch_reason)
            send_kwargs = _normalize_output_kwargs(kwargs, policy)
            active_prepared = (
                prepared_context
                if prepared_context is not None
                else prepare_model_context(
                    messages,
                    tools=tools_schema,
                    response_format=response_format,
                    policy=policy,
                    source_revision=source_revision,
                )
            )
            if active_prepared.hard_budget_exceeded:
                context_metrics.record(
                    policy=policy,
                    prepared=active_prepared,
                    provider_attempts=0,
                )
                raise ContextBudgetExceeded(
                    estimated_tokens=active_prepared.estimated_input_tokens,
                    hard_budget=policy.input_hard_budget or 0,
                    capability=policy.capability,
                )
            send_messages = active_prepared.messages
        else:
            # Shadow mode: observe without mutating messages, kwargs, or rejecting.
            send_kwargs = dict(kwargs)
            active_prepared = (
                prepared_context
                if prepared_context is not None and not mismatch_reason
                else prepare_model_context(
                    messages,
                    tools=tools_schema,
                    response_format=response_format,
                    policy=policy,
                    source_revision=source_revision,
                    binding_mismatch=mismatch_reason is not None,
                )
            )
            send_messages = messages

    enforce_truncation = reject_truncated_output or (policy.mode == "enforce" and not is_stream)
    provider_attempts = 0
    overflow_recoveries = 0

    async def provider_attempt(call_messages: list, transport_retries: int):
        nonlocal provider_attempts
        provider_attempts += 1
        response = await with_retry(
            lambda: use_client.chat.completions.create(messages=call_messages, **send_kwargs),
            model_kind="chat",
            max_retries=transport_retries,
            base_delay=base_delay,
            timeout=timeout,
        )
        # Every successful provider response is billed, including the one an
        # empty-output retry below discards, so each attempt is recorded.
        usage_ledger.record("chat", response)
        return response

    async def call_with_overflow_recovery():
        nonlocal active_prepared, overflow_recoveries
        current_messages = send_messages
        try:
            return await provider_attempt(current_messages, max_retries)
        except Exception as exc:
            if (
                policy.mode != "enforce"
                or is_stream
                or not is_provider_context_overflow_error(exc)
            ):
                raise
            prev_tokens = active_prepared.estimated_input_tokens
            prev_bytes = active_prepared.view_utf8_bytes
            shrink_target = max(1, prev_tokens - max(256, prev_tokens // 4))
            if context_rebuilder is not None:
                shrunk = context_rebuilder(shrink_target)
            else:
                shrunk = prepare_model_context(
                    messages,
                    tools=tools_schema,
                    response_format=response_format,
                    policy=policy,
                    source_revision=source_revision,
                    aggressive=True,
                    target_budget=shrink_target,
                )
            if (
                shrunk.hard_budget_exceeded
                or shrunk.estimated_input_tokens >= prev_tokens
                or shrunk.view_utf8_bytes >= prev_bytes
            ):
                context_metrics.record(
                    policy=policy,
                    prepared=active_prepared,
                    provider_attempts=provider_attempts,
                    overflow_recoveries=overflow_recoveries,
                )
                raise ProviderContextOverflow(
                    "provider_context_overflow_unshrinkable",
                    capability=policy.capability,
                ) from exc
            overflow_recoveries = 1
            active_prepared = shrunk
            try:
                # Single strictly smaller retry; transport_retries=0 preserves retry quota.
                return await provider_attempt(shrunk.messages, 0)
            except Exception as retry_exc:
                if is_provider_context_overflow_error(retry_exc):
                    context_metrics.record(
                        policy=policy,
                        prepared=active_prepared,
                        provider_attempts=provider_attempts,
                        overflow_recoveries=overflow_recoveries,
                    )
                    raise ProviderContextOverflow(
                        "provider_context_overflow",
                        capability=policy.capability,
                    ) from retry_exc
                raise

    async def validated_call():
        response = await call_with_overflow_recovery()
        if not is_stream and enforce_truncation:
            choices = _field(response, "choices", []) or []
            if choices and _field(choices[0], "finish_reason") == "length":
                if policy.mode != "off" and active_prepared is not None:
                    actual_p, actual_c = _response_usage_tokens(response)
                    context_metrics.record(
                        policy=policy,
                        prepared=active_prepared,
                        provider_attempts=provider_attempts,
                        overflow_recoveries=overflow_recoveries,
                        actual_prompt_tokens=actual_p,
                        actual_completion_tokens=actual_c,
                    )
                raise ModelOutputTruncatedError("model output reached its token limit")
        if not require_nonempty_response:
            if not is_stream and policy.mode != "off" and active_prepared is not None:
                actual_p, actual_c = _response_usage_tokens(response)
                context_metrics.record(
                    policy=policy,
                    prepared=active_prepared,
                    provider_attempts=provider_attempts,
                    overflow_recoveries=overflow_recoveries,
                    actual_prompt_tokens=actual_p,
                    actual_completion_tokens=actual_c,
                )
            return response
        reason = _empty_output_reason(response)
        if reason is None:
            if policy.mode != "off" and active_prepared is not None:
                actual_p, actual_c = _response_usage_tokens(response)
                context_metrics.record(
                    policy=policy,
                    prepared=active_prepared,
                    provider_attempts=provider_attempts,
                    overflow_recoveries=overflow_recoveries,
                    actual_prompt_tokens=actual_p,
                    actual_completion_tokens=actual_c,
                )
            return response
        # Explicit refusal/filter outcomes are deliberate provider decisions,
        # so another identical request must not be issued automatically.
        if reason in {"refusal", "content_filter"}:
            raise EmptyModelOutputError(reason)
        # The one semantic retry does not open a second transport-retry
        # budget. The shared outer deadline still covers both requests.
        response = await provider_attempt(
            active_prepared.messages if (policy.mode == "enforce" and active_prepared) else send_messages,
            0,
        )
        if enforce_truncation:
            choices = _field(response, "choices", []) or []
            if choices and _field(choices[0], "finish_reason") == "length":
                raise ModelOutputTruncatedError("model output reached its token limit")
        reason = _empty_output_reason(response)
        if reason is not None:
            raise EmptyModelOutputError(reason)
        if policy.mode != "off" and active_prepared is not None:
            actual_p, actual_c = _response_usage_tokens(response)
            context_metrics.record(
                policy=policy,
                prepared=active_prepared,
                provider_attempts=provider_attempts,
                overflow_recoveries=overflow_recoveries,
                actual_prompt_tokens=actual_p,
                actual_completion_tokens=actual_c,
            )
        return response

    return await run_with_provider_deadline(
        validated_call,
        total_timeout=total_timeout,
    )


async def llm_parse(
    messages: list,
    response_format,
    *,
    client: Optional[AsyncOpenAI] = None,
    max_retries: int = 2,
    base_delay: float = 1.0,
    timeout: Optional[float] = None,
    total_timeout: Optional[float] = PROVIDER_REQUEST_DEADLINE_SECONDS,
    reject_truncated_output: bool = False,
    context_policy: ContextPolicy | None = None,
    prepared_context: PreparedContext | None = None,
    source_revision: str = "0",
    **kwargs,
):
    """统一结构化输出入口，带上下文预算控制、重试和端到端时间预算。

    默认走 structured_client / structured_model：chat 与结构化输出可分属不同厂商。
    """
    use_client = client or structured_client
    kwargs.setdefault("model", structured_model)
    policy = _resolve_active_policy("structured", context_policy, kwargs)
    effective_model = kwargs.get("model")

    if policy.mode == "off":
        active_prepared = prepared_context
        send_messages = messages
        send_kwargs = dict(kwargs)
    else:
        mismatch_reason = _check_route_binding(policy, use_client, effective_model)
        if policy.mode == "enforce":
            if mismatch_reason is not None:
                raise ContextPolicyConfigurationError(policy.capability, mismatch_reason)
            send_kwargs = _normalize_output_kwargs(kwargs, policy)
            active_prepared = (
                prepared_context
                if prepared_context is not None
                else prepare_model_context(
                    messages,
                    response_format=response_format,
                    policy=policy,
                    source_revision=source_revision,
                )
            )
            if active_prepared.hard_budget_exceeded:
                context_metrics.record(
                    policy=policy,
                    prepared=active_prepared,
                    provider_attempts=0,
                )
                raise ContextBudgetExceeded(
                    estimated_tokens=active_prepared.estimated_input_tokens,
                    hard_budget=policy.input_hard_budget or 0,
                    capability=policy.capability,
                )
            send_messages = active_prepared.messages
        else:
            send_kwargs = dict(kwargs)
            active_prepared = prepare_model_context(
                messages,
                response_format=response_format,
                policy=policy,
                source_revision=source_revision,
                binding_mismatch=mismatch_reason is not None,
            )
            send_messages = messages

    enforce_truncation = reject_truncated_output or policy.mode == "enforce"
    provider_attempts = 0
    overflow_recoveries = 0

    async def single_parse(call_messages: list, transport_retries: int):
        nonlocal provider_attempts
        provider_attempts += 1
        try:
            response = await with_retry(
                lambda: use_client.beta.chat.completions.parse(
                    messages=call_messages, response_format=response_format, **send_kwargs
                ),
                model_kind="structured",
                max_retries=transport_retries,
                base_delay=base_delay,
                timeout=timeout,
            )
        except LengthFinishReasonError as exc:
            raise ModelOutputTruncatedError("structured output reached its token limit") from exc
        usage_ledger.record("structured", response)
        if enforce_truncation:
            choices = _field(response, "choices", []) or []
            if choices and _field(choices[0], "finish_reason") == "length":
                raise ModelOutputTruncatedError("structured output reached its token limit")
        return response

    async def parse_attempt():
        nonlocal active_prepared, overflow_recoveries
        try:
            response = await single_parse(send_messages, max_retries)
        except Exception as exc:
            if policy.mode != "enforce" or not is_provider_context_overflow_error(exc):
                raise
            prev_tokens = active_prepared.estimated_input_tokens
            prev_bytes = active_prepared.view_utf8_bytes
            shrink_target = max(1, prev_tokens - max(256, prev_tokens // 4))
            shrunk = prepare_model_context(
                messages,
                response_format=response_format,
                policy=policy,
                source_revision=source_revision,
                aggressive=True,
                target_budget=shrink_target,
            )
            if (
                shrunk.hard_budget_exceeded
                or shrunk.estimated_input_tokens >= prev_tokens
                or shrunk.view_utf8_bytes >= prev_bytes
            ):
                raise ProviderContextOverflow(
                    "provider_context_overflow_unshrinkable",
                    capability=policy.capability,
                ) from exc
            overflow_recoveries = 1
            active_prepared = shrunk
            try:
                response = await single_parse(shrunk.messages, 0)
            except Exception as retry_exc:
                if is_provider_context_overflow_error(retry_exc):
                    raise ProviderContextOverflow(
                        "provider_context_overflow",
                        capability=policy.capability,
                    ) from retry_exc
                raise
        if policy.mode != "off" and active_prepared is not None:
            actual_p, actual_c = _response_usage_tokens(response)
            context_metrics.record(
                policy=policy,
                prepared=active_prepared,
                provider_attempts=provider_attempts,
                overflow_recoveries=overflow_recoveries,
                actual_prompt_tokens=actual_p,
                actual_completion_tokens=actual_c,
            )
        return response

    return await run_with_provider_deadline(parse_attempt, total_timeout=total_timeout)


def _encode_sse_data(text: str) -> str:
    """Encode arbitrary (possibly multi-line) text as one valid SSE data event."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return "".join(f"data: {line}\n" for line in normalized.split("\n")) + "\n"


def _extract_nonempty_chat_content(response) -> str:
    """Validate and return the exact non-blank text from a chat completion."""
    choices = _field(response, "choices", []) or []
    if not choices:
        raise EmptyModelOutputError("empty")
    choice = choices[0]
    if _field(choice, "finish_reason") == "length":
        raise ModelOutputTruncatedError("model output reached its token limit")
    reason = _empty_output_reason(response)
    if reason is not None:
        raise EmptyModelOutputError(reason)
    message = _field(choice, "message")
    content = _field(message, "content") if message is not None else None
    if not isinstance(content, str) or not content.strip():
        raise EmptyModelOutputError("empty")
    return content


async def chat_stream(message: str, *, context_policy: ContextPolicy | None = None):
    response = await llm_chat(
        [{"role": "user", "content": message}],
        stream=True,
        context_policy=context_policy,
    )

    async def iter_events():
        async for text in _validated_deltas(response):
            yield _encode_sse_data(text)

    return iter_events()


async def stream_chat_text(messages: list, *, require_stop: bool = False):
    """Emit plain text deltas for a multi-turn prompt, closing the provider on abort."""
    response = await llm_chat(messages, stream=True)
    try:
        async for text in _validated_deltas(response, require_stop=require_stop):
            yield text
    finally:
        close = getattr(response, "close", None) or getattr(response, "aclose", None)
        if close:
            await close()


async def _validated_deltas(response, *, require_stop: bool = False):
    has_nonblank = False
    stopped = False
    async for chunk in response:
        choices = _field(chunk, "choices", []) or []
        if not choices:
            continue
        choice = choices[0]
        delta_obj = _field(choice, "delta")
        if delta_obj is not None and _field(delta_obj, "refusal"):
            raise EmptyModelOutputError("refusal")
        delta = _field(delta_obj, "content") if delta_obj is not None else None
        if isinstance(delta, str) and delta:
            if delta.strip():
                has_nonblank = True
            yield delta
        finish_reason = _field(choice, "finish_reason")
        if finish_reason == "stop":
            stopped = True
        if finish_reason == "length":
            raise ModelOutputTruncatedError("streaming output reached its token limit")
        if finish_reason == "content_filter":
            raise EmptyModelOutputError("content_filter")
    if not has_nonblank:
        raise EmptyModelOutputError("empty")
    if require_stop and not stopped:
        raise ModelOutputTruncatedError("stream ended before completion")


async def chat_history(messages: list, *, context_policy: ContextPolicy | None = None):
    response = await llm_chat(
        messages,
        context_policy=context_policy,
        require_nonempty_response=True,
        reject_truncated_output=True,
    )
    return _extract_nonempty_chat_content(response)
