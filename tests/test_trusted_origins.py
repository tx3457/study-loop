"""部署时声明的可信来源（STUDYLOOP_TRUSTED_ORIGINS）：解析、拒绝错误配置、实际放行。"""

from __future__ import annotations

import asyncio
import unittest
import unittest.mock
from unittest.mock import AsyncMock

from services.origin_guard import (
    ALLOWED_BROWSER_ORIGINS,
    TRUSTED_ORIGINS_ENV,
    OriginGuardMiddleware,
    TrustedOriginConfigurationError,
    require_token_for_remote_origins,
    trusted_browser_origins,
)


class TestTrustedOriginConfiguration(unittest.TestCase):
    def test_default_is_exactly_the_built_in_loopback_origins(self):
        self.assertEqual(trusted_browser_origins({}), ALLOWED_BROWSER_ORIGINS)
        self.assertEqual(
            trusted_browser_origins({TRUSTED_ORIGINS_ENV: "  ,  "}), ALLOWED_BROWSER_ORIGINS
        )

    def test_declared_origins_are_added_in_the_form_browsers_send(self):
        origins = trusted_browser_origins({
            TRUSTED_ORIGINS_ENV: (
                " https://StudyLoop.Tail1234.ts.net/ , https://study.example:443,"
                "http://192.168.1.20:4001, http://[FD7A:0:0::1]:8080, http://localhost:4001,"
                "https://xn--fsqu00a.example"
            )
        })

        self.assertEqual(origins[:len(ALLOWED_BROWSER_ORIGINS)], ALLOWED_BROWSER_ORIGINS)
        self.assertEqual(
            origins[len(ALLOWED_BROWSER_ORIGINS):],
            (
                "https://studyloop.tail1234.ts.net",
                "https://study.example",
                "http://192.168.1.20:4001",
                "http://[fd7a::1]:8080",
                "https://xn--fsqu00a.example",
            ),
        )

    def test_misconfiguration_refuses_to_start_instead_of_widening_or_ignoring(self):
        for value in (
            "*",
            "https://*.ts.net",
            "studyloop.ts.net",
            "ftp://studyloop.ts.net",
            "https://studyloop.ts.net/app",
            "https://studyloop.ts.net?x=1",
            "https://user:pw@studyloop.ts.net",
            "https://studyloop.ts.net:notaport",
            "https://",
            # 浏览器永远不会发来的写法：放过去等于这一项悄悄不生效。
            "https://exa mple.com",
            "https://例子.example",
            "https://-bad-.example",
            "https://[fe80::1%25eth0]",
        ):
            with self.subTest(value=value):
                with self.assertRaises(TrustedOriginConfigurationError):
                    trusted_browser_origins({TRUSTED_ORIGINS_ENV: value})


class TestRemoteOriginsNeedTheAccessToken(unittest.TestCase):
    def test_loopback_origins_do_not_need_a_token(self):
        origins = trusted_browser_origins(
            {TRUSTED_ORIGINS_ENV: "http://localhost:3000, http://127.0.0.1:9000, http://[::1]:4001"}
        )
        require_token_for_remote_origins(origins, token_enabled=False)

    def test_a_remote_origin_without_a_token_refuses_to_start(self):
        for value in ("https://studyloop.tail1234.ts.net", "http://192.168.1.20:4001"):
            with self.subTest(value=value):
                origins = trusted_browser_origins({TRUSTED_ORIGINS_ENV: value})
                with self.assertRaises(TrustedOriginConfigurationError):
                    require_token_for_remote_origins(origins, token_enabled=False)
                require_token_for_remote_origins(origins, token_enabled=True)

    def test_startup_enforces_it(self):
        import asyncio

        import main

        async def run_lifespan():
            async with main.lifespan(main.app):
                pass

        remote = trusted_browser_origins({TRUSTED_ORIGINS_ENV: "https://studyloop.tail1234.ts.net"})
        with unittest.mock.patch.object(main, "_TRUSTED_ORIGINS", remote), \
                unittest.mock.patch.dict("os.environ", {"STUDYLOOP_AUTH_TOKEN": ""}):
            with self.assertRaises(TrustedOriginConfigurationError):
                asyncio.run(run_lifespan())


class TestDeclaredOriginIsEnforced(unittest.TestCase):
    def _post(self, origin: bytes, allowed) -> tuple[AsyncMock, list]:
        inner_app = AsyncMock()
        sent: list = []

        async def send(message):
            sent.append(message)

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/practice/reviews",
            "headers": [(b"origin", origin)],
        }
        middleware = OriginGuardMiddleware(inner_app, allowed_origins=allowed)
        asyncio.run(middleware(scope, AsyncMock(), send))
        return inner_app, sent

    def test_state_changes_from_the_declared_origin_reach_the_app(self):
        allowed = trusted_browser_origins(
            {TRUSTED_ORIGINS_ENV: "https://studyloop.tail1234.ts.net"}
        )

        inner_app, sent = self._post(b"https://studyloop.tail1234.ts.net", allowed)

        inner_app.assert_awaited_once()
        self.assertEqual(sent, [])

    def test_other_origins_stay_rejected(self):
        allowed = trusted_browser_origins(
            {TRUSTED_ORIGINS_ENV: "https://studyloop.tail1234.ts.net"}
        )

        for origin in (
            b"https://attacker.example",
            b"http://studyloop.tail1234.ts.net",
            b"https://studyloop.tail1234.ts.net.attacker.example",
        ):
            with self.subTest(origin=origin):
                inner_app, sent = self._post(origin, allowed)
                inner_app.assert_not_awaited()
                start = next(m for m in sent if m["type"] == "http.response.start")
                self.assertEqual(start["status"], 403)


if __name__ == "__main__":
    unittest.main()
