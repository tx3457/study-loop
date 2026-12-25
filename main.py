import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from openai import APIError, APITimeoutError, RateLimitError
from agents.supervisor import supervisor_enabled
from routers.chat import router as chat_router
from routers.personal_tutor import router as personal_tutor_router
from routers.tutor_tasks import router as tutor_tasks_router
from routers.tutor_actions import router as tutor_actions_router
from routers.learning_knowledge import router as learning_knowledge_router
from routers.documents import router as document_router
from routers.knowledge import router as knowledge_router
from routers.quiz import router as quiz_router
from routers.learning_path import router as learning_path_router
from routers.learning_backup import router as learning_backup_router
from routers.session import router as session_router
from routers.wrong_questions import router as wrong_questions_router
from routers.practice import router as practice_router
from routers.user import router as user_router
from routers.orchestrator import router as orchestrator_router
from routers.stream import router as stream_router
from routers.eval import router as eval_router
from routers.autonomous import router as autonomous_router
from routers.adaptive import router as adaptive_router
from routers.audit import router as audit_router
from routers.usage import router as usage_router
from routers.health import router as health_router
from services.auth import auth_enabled, require_user_id, verify_configuration
from services.execution_trace import TRACE_ID_HEADER, execution_trace_enabled
from services.chat_history import ChatHistoryConflictError
from services.learner_preferences import (
    LearnerMemoryConflictError,
    LearnerMemoryValidationError,
)
from services.memory import MemoryCommitShuttingDownError
from services.memory_persist import load_snapshot, persist_snapshot
from services.idempotency import (
    IdempotencyConflictError,
    InvalidIdempotencyKeyError,
)
from services.context_control import (
    ContextBudgetExceeded,
    ContextPolicyConfigurationError,
    ModelOutputTruncatedError,
    ProviderContextOverflow,
)
from services.provider_config import (
    ProviderDeadlineExceeded,
    ProviderConfigurationError,
    close_managed_provider_clients,
    validate_context_control_configuration,
)
from services.retry import RetryExhausted
from services.tool_registry import SideEffectAmbiguousError
from services.quiz_sessions import QuizSessionApiError
from services.request_context import (
    RequestContextMiddleware,
    SafeErrorMiddleware,
    current_request_id,
    public_error_payload,
)
from services.origin_guard import (
    OriginGuardMiddleware,
    require_token_for_remote_origins,
    trusted_browser_origins,
)


logger = logging.getLogger(__name__)


async def _start_memory_commits():
    """Open a fresh learner-memory commit lifecycle before accepting requests."""
    from services.memory import start_memory_commits

    start_memory_commits()


async def _initialize_postgres_schemas():
    """Initialize required PostgreSQL business schemas once at startup."""
    from services.postgres_readiness import initialize_postgres_schemas
    from services.storage_readiness import (
        _configured_database_url,
        storage_readiness_checker,
    )

    database_url = _configured_database_url()
    if database_url is None:
        return
    initialized = await asyncio.to_thread(
        initialize_postgres_schemas,
        database_url_loader=lambda: database_url,
    )
    if initialized:
        storage_readiness_checker.clear_cache()


async def _load_memory_snapshot():
    """本机记忆快照兜底：InMemoryStore 重启后从 JSON 完整恢复（生产 DATABASE_URL→PostgresStore 时 no-op）。

    损坏或不可读的本地快照必须拒绝启动并传播到 lifespan，防止空内存 Store 在退出时覆盖原文件。
    """
    from services.memory import recover_pending_memory_commits

    n = load_snapshot()
    if n:
        logger.info("[startup] 跨会话记忆：从本机快照恢复 %s 条", n)
    recovered = await recover_pending_memory_commits()
    if recovered:
        logger.info("[startup] 跨会话记忆：恢复关机未完成提交 %s 条", recovered)


async def _save_memory_snapshot():
    """停机屏障：先停止接纳新提交、等待已开始的提交完成，再刷新本机最终快照。

    超时无法确认完成时保留上次可靠快照、记录可恢复 pending 信息并显式报错，
    绝不把后台半成品覆盖为最终快照。PostgreSQL 后端本地快照自动 no-op。
    """
    from services.memory import MemoryShutdownTimeoutError, shutdown_memory_commits

    try:
        await shutdown_memory_commits(persist_fn=persist_snapshot)
    except MemoryShutdownTimeoutError:
        logger.error(
            "[shutdown] learner-memory commit drain timed out; last reliable snapshot preserved"
        )
        raise
    except Exception as exc:
        logger.warning(
            "[shutdown] persist_snapshot failed; continuing error_type=%s",
            type(exc).__name__,
        )


async def _connect_mcp_live_servers():
    """接入真实 MCP live server（灰度 MCP_LIVE_ENABLED）：联网搜索/抓取工具注册进 ToolRegistry。"""
    try:
        from services.mcp_servers import connect_and_register_all
        names = await connect_and_register_all()
        if names:
            logger.info("[startup] MCP live tools connected: count=%d", len(names))
    except Exception as exc:
        logger.warning(
            "[startup] MCP live unavailable; continuing error_type=%s",
            type(exc).__name__,
        )


async def _cleanup_mcp_live_servers():
    """释放 MCP live server 子进程。"""
    try:
        from services.mcp_servers import cleanup_all
        await cleanup_all()
    except Exception:
        pass


async def _cancel_practice_builds():
    """停掉还在后台生成题卡的任务；已落盘的题卡不受影响，下次接着出。"""
    try:
        from services.practice import cancel_practice_builds

        await cancel_practice_builds()
    except Exception as exc:
        logger.warning(
            "[shutdown] practice build cleanup failed; continuing error_type=%s",
            type(exc).__name__,
        )


async def _shutdown_vectorstore_io():
    """Give owned embedded-Chroma work a bounded opportunity to finish."""
    try:
        from services.vectorstore import shutdown_vectorstore_io

        await shutdown_vectorstore_io()
    except Exception as exc:
        logger.warning(
            "[shutdown] vectorstore I/O cleanup failed; continuing error_type=%s",
            type(exc).__name__,
        )


async def _start_vectorstore_io():
    """Open a fresh embedded-Chroma lifecycle before accepting requests."""
    from services.vectorstore import start_vectorstore_io

    start_vectorstore_io()


def _include_experimental_routers(application: FastAPI) -> bool:
    """Register opt-in Lab APIs only when enabled at process startup."""
    if not supervisor_enabled():
        return False
    from routers.tutor import router as tutor_router

    application.include_router(tutor_router, dependencies=_AUTHENTICATED)
    return True


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Own startup resources and release them in reverse dependency order."""
    # 快照只有在本次启动走到"加载"这一步之后才允许写回。启动在那之前就失败时
    # （例如下面两项配置检查不通过），内存里的 Store 还是空的，照常写回会把磁盘上
    # 完好的学习记忆覆盖成空文件。
    memory_snapshot_loaded = False
    try:
        # 令牌配置错误在这里就让进程起不来，而不是每个请求各报一次 500。
        verify_configuration()
        # 显式开启上下文硬预算但缺少容量配置时，在启动阶段 fail-closed。
        validate_context_control_configuration()
        # 页面放到本机以外却没设令牌，同样拒绝启动。
        require_token_for_remote_origins(_TRUSTED_ORIGINS, token_enabled=auth_enabled())
        await _start_vectorstore_io()
        await _initialize_postgres_schemas()
        await _start_memory_commits()
        await _load_memory_snapshot()
        memory_snapshot_loaded = True
        await _connect_mcp_live_servers()
        yield
    finally:
        # 题卡生成任务还会读写 Chroma 和记忆存储，必须在它们关闭之前停下。
        await _cancel_practice_builds()
        try:
            await _cleanup_mcp_live_servers()
        finally:
            try:
                if memory_snapshot_loaded:
                    await _save_memory_snapshot()
            finally:
                try:
                    await _shutdown_vectorstore_io()
                finally:
                    await close_managed_provider_clients()


app = FastAPI(
    title="StudyLoop API",
    description="Document-grounded adaptive tutoring and bounded tool-use agents.",
    version="0.1.0",
    lifespan=lifespan,
)

# 配置写错在这里就让进程起不来：见 services/origin_guard.py。
_TRUSTED_ORIGINS = trusted_browser_origins()

app.add_middleware(SafeErrorMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_TRUSTED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID"] + ([TRACE_ID_HEADER] if execution_trace_enabled() and auth_enabled() else []),
)
app.add_middleware(OriginGuardMiddleware, allowed_origins=_TRUSTED_ORIGINS)
app.add_middleware(RequestContextMiddleware)

# 闸门挂在 include_router 上而不是逐个端点：默认关闭，将来新增的端点
# 自动落在闸门内侧，不会因为有人忘了加 Depends 而漏出去。
# 豁免的只有 "/"、/health/live 和 /health/ready，由 tests/test_auth_subject.py 钉死。
_AUTHENTICATED = [Depends(require_user_id)]

app.include_router(chat_router, dependencies=_AUTHENTICATED)
app.include_router(personal_tutor_router, dependencies=_AUTHENTICATED)
app.include_router(tutor_tasks_router, dependencies=_AUTHENTICATED)
app.include_router(tutor_actions_router, dependencies=_AUTHENTICATED)
app.include_router(learning_knowledge_router, dependencies=_AUTHENTICATED)
app.include_router(document_router, dependencies=_AUTHENTICATED)
app.include_router(knowledge_router, dependencies=_AUTHENTICATED)
app.include_router(quiz_router, dependencies=_AUTHENTICATED)
app.include_router(learning_path_router, dependencies=_AUTHENTICATED)
app.include_router(learning_backup_router, dependencies=_AUTHENTICATED)
app.include_router(session_router, dependencies=_AUTHENTICATED)
app.include_router(wrong_questions_router, dependencies=_AUTHENTICATED)
app.include_router(practice_router, dependencies=_AUTHENTICATED)
app.include_router(user_router, dependencies=_AUTHENTICATED)
app.include_router(orchestrator_router, dependencies=_AUTHENTICATED)
app.include_router(stream_router, dependencies=_AUTHENTICATED)
app.include_router(eval_router, dependencies=_AUTHENTICATED)
app.include_router(autonomous_router, dependencies=_AUTHENTICATED)
app.include_router(adaptive_router, dependencies=_AUTHENTICATED)
app.include_router(audit_router, dependencies=_AUTHENTICATED)
app.include_router(usage_router, dependencies=_AUTHENTICATED)
_include_experimental_routers(app)
app.include_router(health_router)


@app.get("/")
async def root():
    return {"name": "StudyLoop", "status": "ok"}



@app.exception_handler(InvalidIdempotencyKeyError)
async def invalid_idempotency_key_handler(
    request: Request, exc: InvalidIdempotencyKeyError
):
    return JSONResponse(
        status_code=400,
        content={
            "error": "参数错误",
            "detail": str(exc),
            "code": "invalid_idempotency_key",
        },
    )


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    """Unhandled ValueError means an internal contract broke, not a bad request.

    Client-side validation already fails earlier: FastAPI raises
    RequestValidationError (422) for malformed bodies, and routers raise explicit
    HTTPException for domain errors (see routers/session.py and
    routers/wrong_questions.py). Anything still reaching this handler is an
    internal invariant failure — for example the retrieval alignment assertion in
    services/tools.py or a pydantic ValidationError on an outbound model, both of
    which are ValueError subclasses. Reporting those as 400 hid real 500s from
    error budgets and alerting, so this handler reports 500 and stays opaque both
    on the wire and in the log.
    """
    # 只记类型和 request_id，不带 exc_info：ValueError 的消息可能含 provider
    # 连接串等凭据（见 tests/test_request_error_boundaries.py 的脱敏用例），
    # traceback 会把它一起写进日志。定位靠 request_id 关联。
    logger.error(
        "unhandled ValueError escaped to the HTTP boundary request_id=%s error_type=%s",
        current_request_id(),
        type(exc).__name__,
    )
    return JSONResponse(
        status_code=500,
        content=public_error_payload(
            error="服务内部错误",
            detail="请求处理失败，请稍后重试",
            code="internal_error",
            include_request_id=True,
        ),
    )


@app.exception_handler(QuizSessionApiError)
async def quiz_session_error_handler(request: Request, exc: QuizSessionApiError):
    content = {"detail": exc.detail, "code": exc.code}
    if exc.reason is not None:
        content["reason"] = exc.reason
    return JSONResponse(status_code=exc.status_code, content=content)


@app.exception_handler(SideEffectAmbiguousError)
async def side_effect_ambiguous_handler(
    request: Request, exc: SideEffectAmbiguousError
):
    logging.getLogger(__name__).error(
        "tool result ambiguous; automatic retry forbidden: %s",
        exc.tool_name,
    )
    return JSONResponse(
        status_code=409,
        content={
            "detail": "工具执行结果不确定，请勿自动重试；请刷新学习状态后重新开始",
            "code": "side_effect_ambiguous",
            "reason": "ambiguous",
        },
    )


@app.exception_handler(LearnerMemoryValidationError)
async def learner_memory_validation_handler(
    request: Request, exc: LearnerMemoryValidationError
):
    return JSONResponse(
        status_code=400,
        content={
            "error": "参数错误",
            "detail": str(exc),
            "code": "invalid_memory_request",
        },
    )


@app.exception_handler(LearnerMemoryConflictError)
async def learner_memory_conflict_handler(
    request: Request, exc: LearnerMemoryConflictError
):
    content: dict[str, object] = {
        "detail": exc.detail,
        "code": exc.code,
        "reason": exc.reason,
    }
    if exc.current_revision is not None:
        content["current_revision"] = exc.current_revision
    return JSONResponse(status_code=409, content=content)


@app.exception_handler(MemoryCommitShuttingDownError)
async def memory_commit_shutting_down_handler(
    request: Request, exc: MemoryCommitShuttingDownError
):
    logger.warning(
        "learner-memory commit rejected during shutdown request_id=%s",
        current_request_id(),
    )
    return JSONResponse(
        status_code=503,
        content={
            "error": "服务正在关闭",
            "detail": "服务正在保存学习记录并关闭，请稍后重试",
            "code": "service_shutting_down",
        },
    )


@app.exception_handler(ChatHistoryConflictError)
async def chat_history_conflict_handler(
    request: Request, exc: ChatHistoryConflictError
):
    details = {
        "idempotency_conflict": "该 Idempotency-Key 已用于不同的对话请求，请生成新 key",
        "request_in_progress": "相同对话请求正在处理中，请稍后重试",
        "conversation_busy": "当前会话正在处理其他请求，请稍后重试",
        "tutor_scope_conflict": "学习材料与会话不匹配，请新建导师会话",
    }
    return JSONResponse(
        status_code=409,
        content={
            "detail": details.get(exc.code, "当前对话请求冲突，请稍后重试"),
            "code": exc.code,
            "reason": exc.reason,
        },
    )


@app.exception_handler(IdempotencyConflictError)
async def idempotency_conflict_handler(
    request: Request, exc: IdempotencyConflictError
):
    details = {
        "payload_mismatch": "该 Idempotency-Key 已用于不同请求，请生成新 key",
        "in_progress": "相同请求正在处理中，请勿并发重复提交",
        "ambiguous": "此前请求可能已执行写操作，请刷新学习状态后重新开始",
    }
    return JSONResponse(
        status_code=409,
        content={
            "detail": details.get(exc.reason, "请求无法安全重复执行"),
            "code": "idempotency_conflict",
            "reason": exc.reason,
        },
    )


@app.exception_handler(RetryExhausted)
async def retry_exhausted_handler(request: Request, exc: RetryExhausted):
    logger.warning(
        "provider retries exhausted request_id=%s error_type=%s",
        current_request_id(),
        type(exc).__name__,
    )
    return _provider_failure_response(exc)


def _exception_chain(exc: BaseException):
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _provider_failure_response(exc: BaseException) -> JSONResponse:
    chain = tuple(_exception_chain(exc))
    if any(isinstance(item, RateLimitError) for item in chain):
        return JSONResponse(
            status_code=429,
            content={
                "error": "模型服务请求过于频繁",
                "detail": "模型服务当前限流，请稍后重试",
                "code": "provider_rate_limited",
            },
        )
    if any(
        isinstance(item, (ProviderDeadlineExceeded, APITimeoutError))
        for item in chain
    ):
        return JSONResponse(
            status_code=504,
            content={
                "error": "模型服务请求超时",
                "detail": "模型服务未在时间预算内响应",
                "code": "provider_timeout",
            },
        )
    return JSONResponse(
        status_code=503,
        content={
            "error": "服务暂时不可用",
            "detail": "模型服务请求失败",
            "code": "provider_unavailable",
        },
    )


@app.exception_handler(ProviderDeadlineExceeded)
async def provider_deadline_handler(
    request: Request, exc: ProviderDeadlineExceeded
):
    logging.getLogger(__name__).warning(
        "provider request exceeded %.1fs deadline",
        exc.deadline_seconds,
    )
    return _provider_failure_response(exc)


@app.exception_handler(ProviderConfigurationError)
async def provider_configuration_handler(
    request: Request, exc: ProviderConfigurationError
):
    logging.getLogger(__name__).warning(
        "provider configuration invalid for %s: %s",
        exc.capability,
        ",".join(exc.issues),
    )
    return JSONResponse(
        status_code=503,
        content={
            "error": "服务暂时不可用",
            "detail": "模型服务尚未正确配置",
            "code": "provider_not_configured",
        },
    )


@app.exception_handler(ContextBudgetExceeded)
async def context_budget_exceeded_handler(
    request: Request, exc: ContextBudgetExceeded
):
    logger.warning(
        "context budget exceeded request_id=%s capability=%s",
        current_request_id(),
        exc.capability,
    )
    return JSONResponse(
        status_code=413,
        content={
            "error": "上下文超限",
            "detail": "请求上下文超出当前模型窗口预算，请精简输入后重试",
            "code": "context_budget_exceeded",
        },
    )


@app.exception_handler(ContextPolicyConfigurationError)
async def context_policy_configuration_handler(
    request: Request, exc: ContextPolicyConfigurationError
):
    logger.warning(
        "context policy unconfigured request_id=%s capability=%s reason=%s",
        current_request_id(),
        exc.capability,
        exc.reason,
    )
    return JSONResponse(
        status_code=503,
        content={
            "error": "服务暂时不可用",
            "detail": "上下文预算策略尚未正确配置",
            "code": "context_policy_unconfigured",
        },
    )


@app.exception_handler(ProviderContextOverflow)
async def provider_context_overflow_handler(
    request: Request, exc: ProviderContextOverflow
):
    logger.warning(
        "provider context overflow request_id=%s capability=%s",
        current_request_id(),
        exc.capability,
    )
    return JSONResponse(
        status_code=503,
        content={
            "error": "服务暂时不可用",
            "detail": "请求上下文超出模型服务限制，请精简后重试",
            "code": "provider_context_overflow",
        },
    )


@app.exception_handler(ModelOutputTruncatedError)
async def model_output_truncated_handler(
    request: Request, exc: ModelOutputTruncatedError
):
    logger.warning(
        "model output truncated request_id=%s error_type=%s",
        current_request_id(),
        type(exc).__name__,
    )
    return JSONResponse(
        status_code=503,
        content={
            "error": "服务暂时不可用",
            "detail": "模型输出达到长度上限，未发布不完整结果；请重试",
            "code": "model_output_truncated",
        },
    )


@app.exception_handler(APIError)
async def provider_error_handler(request: Request, exc: APIError):
    logging.getLogger(__name__).warning(
        "provider request failed: %s", type(exc).__name__
    )
    return _provider_failure_response(exc)
