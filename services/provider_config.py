"""Provider configuration and OpenAI-compatible client construction.

The application supports separate chat, structured-output, and embedding
providers.  This module is the single place where their environment fallback
rules and safe client defaults are defined.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import os
import weakref
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from dotenv import load_dotenv
from openai import AsyncOpenAI


load_dotenv(Path(__file__).parent.parent / ".env")


def _positive_seconds(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a positive number") from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive number")
    return value


PROVIDER_REQUEST_DEADLINE_SECONDS = _positive_seconds(
    "PROVIDER_REQUEST_DEADLINE_SECONDS",
    60.0,
)
PROVIDER_TIMEOUT = httpx.Timeout(
    PROVIDER_REQUEST_DEADLINE_SECONDS,
    connect=min(20.0, PROVIDER_REQUEST_DEADLINE_SECONDS),
)
_CLIENT_CLOSE_TIMEOUT_SECONDS = 5.0
logger = logging.getLogger(__name__)


def _clean(value: object) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    return cleaned or None


def _is_placeholder(value: str) -> bool:
    lowered = value.lower()
    return (
        lowered.startswith("replace-with-")
        or lowered.rstrip("/") == "https://api.example.com/v1"
    )


def _valid_base_url(value: str) -> bool:
    try:
        parsed = urlsplit(value)
        _ = parsed.port
    except ValueError:
        return False
    return (
        parsed.scheme in {"http", "https"}
        and bool(parsed.hostname)
        and parsed.username is None
        and parsed.password is None
        and not parsed.query
        and not parsed.fragment
    )


def _identity_url(value: str) -> str:
    parsed = urlsplit(value)
    path = parsed.path.rstrip("/")
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}{path}"


class ProviderConfigurationError(RuntimeError):
    """A model capability was used before its provider was configured."""

    def __init__(self, capability: str, issues: tuple[str, ...]) -> None:
        self.capability = capability
        self.issues = issues
        super().__init__(
            f"provider configuration invalid for {capability}: {', '.join(issues)}"
        )


class ProviderDeadlineExceeded(TimeoutError):
    """A provider operation exceeded its end-to-end retry budget."""

    def __init__(self, deadline_seconds: float) -> None:
        self.deadline_seconds = deadline_seconds
        super().__init__(
            f"provider operation exceeded {deadline_seconds:g} seconds"
        )


async def run_with_provider_deadline(
    operation: Callable[[], Awaitable],
    *,
    total_timeout: float | None = PROVIDER_REQUEST_DEADLINE_SECONDS,
):
    """Run a provider operation within one budget, including retries/backoff."""
    if total_timeout is None:
        return await operation()
    if not math.isfinite(total_timeout) or total_timeout <= 0:
        raise ValueError("total_timeout must be a positive number or None")
    try:
        return await asyncio.wait_for(operation(), timeout=total_timeout)
    except asyncio.TimeoutError as exc:
        raise ProviderDeadlineExceeded(total_timeout) from exc


class _UnconfiguredProviderClient:
    """Lazy failure object that keeps application import and health routes alive."""

    def __init__(self, config: "ProviderConfig", issues: tuple[str, ...]) -> None:
        self._config = config
        self._issues = issues

    def __getattr__(self, name: str):
        raise ProviderConfigurationError(self._config.capability, self._issues)

    async def close(self) -> None:
        return None


@dataclass(frozen=True, slots=True)
class ProviderConfig:
    """Effective configuration for one model capability.

    Secrets are excluded from ``repr`` so accidental debug logging does not
    print API keys.
    """

    capability: str
    api_key: str | None = field(repr=False)
    base_url: str | None = field(repr=False)
    model: str | None
    inherited_fields: tuple[str, ...] = ()

    @property
    def issues(self) -> tuple[str, ...]:
        issues = list(self.connection_issues)
        value = self.model
        if value is None:
            issues.append("model_missing")
        elif _is_placeholder(value):
            issues.append("model_placeholder")
        return tuple(issues)

    @property
    def connection_issues(self) -> tuple[str, ...]:
        issues: list[str] = []
        for field_name, value in (
            ("api_key", self.api_key),
            ("base_url", self.base_url),
        ):
            if value is None:
                issues.append(f"{field_name}_missing")
            elif _is_placeholder(value):
                issues.append(f"{field_name}_placeholder")

        if (
            self.base_url is not None
            and not _is_placeholder(self.base_url)
            and not _valid_base_url(self.base_url)
        ):
            issues.append("base_url_invalid")
        return tuple(issues)

    @property
    def configured(self) -> bool:
        return not self.issues

    @property
    def provider_identity(self) -> str | None:
        if (
            self.base_url is None
            or _is_placeholder(self.base_url)
            or not _valid_base_url(self.base_url)
        ):
            return None
        return _identity_url(self.base_url)

    @property
    def credential_identity(self) -> tuple[str, str] | None:
        if self.connection_issues or self.base_url is None or self.api_key is None:
            return None
        key_fingerprint = hashlib.sha256(self.api_key.encode("utf-8")).hexdigest()
        return (_identity_url(self.base_url), key_fingerprint)


class ManagedProviderClient:
    """Stable proxy that lazily creates and safely recreates an SDK client."""

    def __init__(
        self,
        config: ProviderConfig,
        *,
        timeout: float | httpx.Timeout = PROVIDER_TIMEOUT,
        max_retries: int = 0,
        client_factory=AsyncOpenAI,
    ) -> None:
        self._config = config
        self._timeout = timeout
        self._max_retries = max_retries
        self._client_factory = client_factory
        self._client = None

    @property
    def capability(self) -> str:
        return self._config.capability

    @property
    def is_initialized(self) -> bool:
        return self._client is not None

    def _ensure_client(self):
        if self._config.issues:
            raise ProviderConfigurationError(
                self._config.capability, self._config.issues
            )
        if self._client is None:
            self._client = self._client_factory(
                api_key=self._config.api_key,
                base_url=self._config.base_url,
                timeout=self._timeout,
                max_retries=self._max_retries,
            )
        return self._client

    def __getattr__(self, name: str):
        return getattr(self._ensure_client(), name)

    async def close(self) -> None:
        client = self._client
        self._client = None
        if client is not None:
            await client.close()


_managed_provider_clients = weakref.WeakSet()


def build_managed_async_openai(
    config: ProviderConfig,
    *,
    timeout: float | httpx.Timeout = PROVIDER_TIMEOUT,
    max_retries: int = 0,
    client_factory=AsyncOpenAI,
) -> ManagedProviderClient:
    """Create a shared client; service-level with_retry owns retry policy."""

    client = ManagedProviderClient(
        config,
        timeout=timeout,
        max_retries=max_retries,
        client_factory=client_factory,
    )
    _managed_provider_clients.add(client)
    return client


async def close_managed_provider_clients() -> None:
    """Close all initialized shared clients while keeping proxies reusable."""

    async def close_one(client: ManagedProviderClient) -> None:
        try:
            await asyncio.wait_for(
                client.close(), timeout=_CLIENT_CLOSE_TIMEOUT_SECONDS
            )
        except Exception as exc:
            logger.warning(
                "provider client close failed for %s (%s)",
                client.capability,
                type(exc).__name__,
            )

    await asyncio.gather(
        *(close_one(client) for client in tuple(_managed_provider_clients))
    )


# The variable a person edits to fix each field, per capability. Kept beside
# load_provider_configs because that function is the one that reads them; a
# field inherited from the chat pair is fixed by editing the chat variable.
_ENV_NAMES = {
    ("chat", "api_key"): "LLM_API_KEY",
    ("chat", "base_url"): "LLM_BASE_URL",
    ("chat", "model"): "LLM_MODEL",
    ("structured", "api_key"): "STRUCTURED_API_KEY",
    ("structured", "base_url"): "STRUCTURED_BASE_URL",
    ("structured", "model"): "STRUCTURED_MODEL",
    ("embedding", "api_key"): "EMBEDDING_API_KEY",
    ("embedding", "base_url"): "EMBEDDING_BASE_URL",
    ("embedding", "model"): "LLM_EMBEDDING_MODEL",
}
_INHERITED_ENV_NAMES = {
    "api_key": "LLM_API_KEY",
    "base_url": "LLM_BASE_URL",
    "model": "LLM_MODEL",
}


def issue_env_var(config: ProviderConfig, issue: str) -> str | None:
    """Name the environment variable that resolves one configuration issue.

    Returns the name only, never a value, so it is safe to show to a caller.
    """
    field_name = next(
        (name for name in ("api_key", "base_url", "model") if issue.startswith(f"{name}_")),
        None,
    )
    if field_name is None:
        return None
    if field_name in config.inherited_fields:
        return _INHERITED_ENV_NAMES[field_name]
    return _ENV_NAMES.get((config.capability, field_name))


def load_provider_configs(
    environ: Mapping[str, str] | None = None,
) -> dict[str, ProviderConfig]:
    """Return effective chat, structured, and embedding configurations.

    Structured output and embeddings inherit the chat key and base URL only
    when both dedicated values are blank.  A partial credential override is
    invalid so a secret is never sent to an unintended host.  Structured
    output also inherits the chat model; the embedding model must always be
    configured explicitly.
    """

    env = os.environ if environ is None else environ

    chat_key = _clean(env.get("LLM_API_KEY"))
    chat_url = _clean(env.get("LLM_BASE_URL"))
    chat_model = _clean(env.get("LLM_MODEL"))

    structured_key = _clean(env.get("STRUCTURED_API_KEY"))
    structured_url = _clean(env.get("STRUCTURED_BASE_URL"))
    structured_model = _clean(env.get("STRUCTURED_MODEL"))
    structured_inherited: list[str] = []
    if structured_key is None and structured_url is None:
        structured_key = chat_key
        structured_url = chat_url
        structured_inherited.append("api_key")
        structured_inherited.append("base_url")
    if structured_model is None:
        structured_model = chat_model
        structured_inherited.append("model")

    embedding_key = _clean(env.get("EMBEDDING_API_KEY"))
    embedding_url = _clean(env.get("EMBEDDING_BASE_URL"))
    embedding_inherited: list[str] = []
    if embedding_key is None and embedding_url is None:
        embedding_key = chat_key
        embedding_url = chat_url
        embedding_inherited.append("api_key")
        embedding_inherited.append("base_url")

    return {
        "chat": ProviderConfig(
            capability="chat",
            api_key=chat_key,
            base_url=chat_url,
            model=chat_model,
        ),
        "structured": ProviderConfig(
            capability="structured",
            api_key=structured_key,
            base_url=structured_url,
            model=structured_model,
            inherited_fields=tuple(structured_inherited),
        ),
        "embedding": ProviderConfig(
            capability="embedding",
            api_key=embedding_key,
            base_url=embedding_url,
            model=_clean(env.get("LLM_EMBEDDING_MODEL")),
            inherited_fields=tuple(embedding_inherited),
        ),
    }


def build_async_openai(
    config: ProviderConfig,
    *,
    timeout: float | httpx.Timeout = PROVIDER_TIMEOUT,
    max_retries: int = 2,
    require_model: bool = True,
) -> AsyncOpenAI | _UnconfiguredProviderClient:
    """Build a client without making missing configuration fatal at import.

    An incomplete or placeholder configuration returns a lazy local failure
    object.  This keeps liveness and diagnostics available while ensuring that
    a missing base URL can never fall through to the SDK's public default.
    """

    issues = config.issues if require_model else config.connection_issues
    if issues:
        return _UnconfiguredProviderClient(config, issues)

    api_key = config.api_key
    base_url = config.base_url

    return AsyncOpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        max_retries=max_retries,
    )


def _positive_int_env(env: Mapping[str, str], name: str) -> int | None:
    raw = _clean(env.get(name))
    if raw is None:
        return None
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be a positive integer") from None
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _non_negative_int_env(env: Mapping[str, str], name: str) -> int | None:
    raw = _clean(env.get(name))
    if raw is None:
        return None
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be a non-negative integer") from None
    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _choice_env(
    env: Mapping[str, str],
    name: str,
    allowed: frozenset[str],
    default: str | None = None,
) -> str | None:
    raw = _clean(env.get(name))
    if raw is None:
        return default
    normalized = raw.lower()
    if normalized not in allowed:
        raise ValueError(f"{name} must be one of {sorted(allowed)}")
    return normalized


def load_context_control_mode(
    environ: Mapping[str, str] | None = None,
):
    """Parse CONTEXT_CONTROL_MODE (off | shadow | enforce), defaulting to off."""
    from services.context_control import VALID_CONTEXT_CONTROL_MODES

    env = os.environ if environ is None else environ
    mode = _choice_env(env, "CONTEXT_CONTROL_MODE", VALID_CONTEXT_CONTROL_MODES, default="off")
    assert mode is not None
    return mode


def resolve_context_policy(
    capability: str,
    *,
    environ: Mapping[str, str] | None = None,
    provider_configs: Mapping[str, ProviderConfig] | None = None,
    knowledge_profile=None,
    requested_output_tokens: int | None = None,
):
    """Build a route-bound ``ContextPolicy`` without guessing capacities from model names.

    Inheritance from chat is permitted ONLY when both normalized base_url and model
    are identical.
    """
    from services.context_control import (
        DEFAULT_OUTPUT_TOKENS,
        VALID_OUTPUT_PARAMETERS,
        VALID_REASONING_POLICIES,
        ContextPolicy,
    )

    env = os.environ if environ is None else environ
    mode = load_context_control_mode(env)
    configs = load_provider_configs(env) if provider_configs is None else provider_configs
    chat_cfg = configs["chat"]
    chat_window = _positive_int_env(env, "LLM_CONTEXT_WINDOW_TOKENS")
    chat_output_param = _choice_env(
        env, "LLM_OUTPUT_PARAMETER", VALID_OUTPUT_PARAMETERS, default="max_tokens"
    )
    chat_reasoning = _choice_env(
        env, "LLM_REASONING_POLICY", VALID_REASONING_POLICIES, default="none"
    )
    chat_output_tokens = _positive_int_env(env, "LLM_MAX_OUTPUT_TOKENS") or DEFAULT_OUTPUT_TOKENS
    chat_headroom = _non_negative_int_env(env, "LLM_CONTEXT_HEADROOM_TOKENS")

    if capability == "chat":
        provider_identity = chat_cfg.provider_identity
        model_name = chat_cfg.model
        window = chat_window
        output_param = chat_output_param or "max_tokens"
        reasoning_policy = chat_reasoning or "none"
        output_tokens = requested_output_tokens or chat_output_tokens
        headroom = chat_headroom
    elif capability == "structured":
        struct_cfg = configs["structured"]
        provider_identity = struct_cfg.provider_identity
        model_name = struct_cfg.model
        same_route = bool(
            provider_identity is not None
            and chat_cfg.provider_identity is not None
            and provider_identity == chat_cfg.provider_identity
            and model_name is not None
            and model_name == chat_cfg.model
        )
        explicit_window = _positive_int_env(env, "STRUCTURED_CONTEXT_WINDOW_TOKENS")
        window = explicit_window if explicit_window is not None else (chat_window if same_route else None)
        explicit_param = _choice_env(env, "STRUCTURED_OUTPUT_PARAMETER", VALID_OUTPUT_PARAMETERS)
        output_param = explicit_param or (chat_output_param if same_route else "max_tokens") or "max_tokens"
        explicit_reasoning = _choice_env(env, "STRUCTURED_REASONING_POLICY", VALID_REASONING_POLICIES)
        reasoning_policy = explicit_reasoning or (chat_reasoning if same_route else "none") or "none"
        default_out = _positive_int_env(env, "STRUCTURED_MAX_OUTPUT_TOKENS") or (
            chat_output_tokens if same_route else DEFAULT_OUTPUT_TOKENS
        )
        output_tokens = requested_output_tokens or default_out
        explicit_headroom = _non_negative_int_env(env, "STRUCTURED_CONTEXT_HEADROOM_TOKENS")
        headroom = explicit_headroom if explicit_headroom is not None else (chat_headroom if same_route else None)
    elif capability == "knowledge":
        is_override = bool(getattr(knowledge_profile, "is_override", False))
        if knowledge_profile is not None and is_override:
            provider_identity = getattr(knowledge_profile, "provider_identity", None)
            model_name = getattr(knowledge_profile, "model", None)
            profile_out = getattr(knowledge_profile, "max_output_tokens", None) or DEFAULT_OUTPUT_TOKENS
        else:
            provider_identity = chat_cfg.provider_identity
            model_name = getattr(knowledge_profile, "model", None) or chat_cfg.model
            profile_out = chat_output_tokens
        same_route = (not is_override) or bool(
            provider_identity is not None
            and chat_cfg.provider_identity is not None
            and provider_identity == chat_cfg.provider_identity
            and model_name is not None
            and model_name == chat_cfg.model
        )
        explicit_window = _positive_int_env(env, "KNOWLEDGE_QA_CONTEXT_WINDOW_TOKENS")
        window = explicit_window if explicit_window is not None else (chat_window if same_route else None)
        explicit_param = _choice_env(env, "KNOWLEDGE_QA_OUTPUT_PARAMETER", VALID_OUTPUT_PARAMETERS)
        output_param = explicit_param or (chat_output_param if same_route else "max_tokens") or "max_tokens"
        explicit_reasoning = _choice_env(env, "KNOWLEDGE_QA_REASONING_POLICY", VALID_REASONING_POLICIES)
        reasoning_policy = explicit_reasoning or (chat_reasoning if same_route else "none") or "none"
        output_tokens = requested_output_tokens or int(profile_out)
        explicit_headroom = _non_negative_int_env(env, "KNOWLEDGE_QA_CONTEXT_HEADROOM_TOKENS")
        headroom = explicit_headroom if explicit_headroom is not None else (chat_headroom if same_route else None)
    else:
        raise ValueError(f"unsupported context capability: {capability!r}")

    return ContextPolicy.create(
        capability=capability,
        provider_identity=provider_identity,
        model=model_name,
        context_window_tokens=window,
        output_tokens=output_tokens,
        headroom_tokens=headroom,
        output_parameter=output_param,
        reasoning_policy=reasoning_policy,
        mode=mode,
    )


def validate_context_control_configuration(
    environ: Mapping[str, str] | None = None,
) -> None:
    """Statically validate declared context-control settings during application startup."""
    env = os.environ if environ is None else environ
    mode = load_context_control_mode(env)
    if mode == "off":
        return
    # Parse and validate all declared route settings; invalid values raise ValueError.
    configs = load_provider_configs(env)
    for capability in ("chat", "structured", "knowledge"):
        resolve_context_policy(capability, environ=env, provider_configs=configs)
