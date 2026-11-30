"""Reject browser-initiated state changes from untrusted origins."""

from __future__ import annotations

import ipaddress
import logging
import os
import re
from collections.abc import Collection, Mapping
from urllib.parse import urlsplit

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from services.request_context import current_request_id, public_error_payload


logger = logging.getLogger(__name__)

ALLOWED_BROWSER_ORIGINS = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4001",
    "http://127.0.0.1:4001",
    "http://localhost:8001",
    "http://127.0.0.1:8001",
)

# 部署到本机以外（例如手机通过 HTTPS 域名访问）时，页面的 Origin 不再是 localhost。
# 逗号分隔，逐个写出完整来源，例如 https://studyloop.example.ts.net；不支持通配符。
TRUSTED_ORIGINS_ENV = "STUDYLOOP_TRUSTED_ORIGINS"
_DEFAULT_PORTS = {"http": 80, "https": 443}
_HOST_LABEL = re.compile(r"[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?")

_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


class TrustedOriginConfigurationError(RuntimeError):
    """STUDYLOOP_TRUSTED_ORIGINS 里有一项不是合法的浏览器来源。"""


def _normalize_origin(value: str) -> str:
    """把配置项规范成浏览器实际发送的 Origin 形式（小写主机、省略默认端口）。

    配置写错时拒绝启动：悄悄忽略会让手机上的所有写操作莫名其妙地 403，
    悄悄放宽则等于关掉了这道防线。
    """
    if "*" in value:
        raise TrustedOriginConfigurationError(
            f"{TRUSTED_ORIGINS_ENV} 不支持通配符，请逐个写出完整来源"
        )
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError as error:
        raise TrustedOriginConfigurationError(
            f"{TRUSTED_ORIGINS_ENV} 含有无法解析的来源"
        ) from error
    if (
        parsed.scheme not in _DEFAULT_PORTS
        or not parsed.hostname
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
        or parsed.username
        or parsed.password
    ):
        raise TrustedOriginConfigurationError(
            f"{TRUSTED_ORIGINS_ENV} 的每一项必须是 http(s)://主机[:端口]，不带路径"
        )
    host = _normalize_host(parsed.hostname)
    if host is None:
        # 带空格、没转成 punycode 的中文域名之类：浏览器永远不会发来这样的 Origin，
        # 放过去等于这一项悄悄不生效。
        raise TrustedOriginConfigurationError(
            f"{TRUSTED_ORIGINS_ENV} 的主机名只能是字母、数字、连字符组成的域名或 IP 地址"
            "（中文域名请写 punycode 形式）"
        )
    if port is None or port == _DEFAULT_PORTS[parsed.scheme]:
        return f"{parsed.scheme}://{host}"
    return f"{parsed.scheme}://{host}:{port}"


def _normalize_host(host: str) -> str | None:
    """域名原样返回，IP 地址规范成浏览器的写法；不是合法主机名返回 None。"""
    if "%" in host:
        return None
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        labels = host.split(".")
        return host if all(_HOST_LABEL.fullmatch(label) for label in labels) else None
    return f"[{address.compressed}]" if address.version == 6 else str(address)


def _is_loopback_origin(origin: str) -> bool:
    host = urlsplit(origin).hostname or ""
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def require_token_for_remote_origins(origins: Collection[str], *, token_enabled: bool) -> None:
    """声明了本机以外的来源，就必须同时开启访问令牌。

    来源校验只防浏览器的跨站请求，不是身份认证。把页面放到本机以外却不设令牌，
    等于让能连上它的任何人都以同一个用户的身份读写全部材料和学习记录。
    """
    if token_enabled:
        return
    if any(not _is_loopback_origin(origin) for origin in origins):
        raise TrustedOriginConfigurationError(
            f"{TRUSTED_ORIGINS_ENV} 声明了本机以外的来源，必须同时设置 STUDYLOOP_AUTH_TOKEN"
        )


def trusted_browser_origins(environ: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """内置的本机来源，加上部署时通过环境变量声明的来源。"""
    raw = (os.environ if environ is None else environ).get(TRUSTED_ORIGINS_ENV, "")
    extras = [_normalize_origin(item.strip()) for item in raw.split(",") if item.strip()]
    return tuple(dict.fromkeys((*ALLOWED_BROWSER_ORIGINS, *extras)))


class OriginGuardMiddleware:
    """Require an exact trusted ``Origin`` on browser state changes.

    Requests without an Origin header remain available to non-browser clients.
    Inspecting the raw ASGI headers lets the guard fail closed for repeated
    Origin fields before either the request body or an application route is
    reached.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        allowed_origins: Collection[str] = ALLOWED_BROWSER_ORIGINS,
    ) -> None:
        self.app = app
        self.allowed_origins = frozenset(allowed_origins)

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        method = str(scope.get("method", "UNKNOWN")).upper()
        if method in _SAFE_METHODS:
            await self.app(scope, receive, send)
            return

        origin_values = [
            value for name, value in scope.get("headers", ()) if name.lower() == b"origin"
        ]
        if not origin_values:
            await self.app(scope, receive, send)
            return

        if len(origin_values) == 1 and origin_values[0].decode("latin-1") in self.allowed_origins:
            await self.app(scope, receive, send)
            return

        logger.warning(
            "unsafe request origin rejected request_id=%s method=%s",
            current_request_id(),
            method,
        )
        response = JSONResponse(
            status_code=403,
            content=public_error_payload(
                error="请求被拒绝",
                detail="请求来源不受信任",
                code="origin_not_allowed",
                include_request_id=True,
            ),
        )
        await response(scope, receive, send)
