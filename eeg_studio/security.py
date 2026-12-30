"""Защита локального API от посторонних сайтов (CSRF, DNS rebinding, доступ из сети).

Уровни:
  1. сервер слушает только 127.0.0.1;
  2. Host должен быть localhost/127.0.0.1 с нашим портом (против DNS rebinding);
  3. Origin, если есть, должен быть нашим; Sec-Fetch-Site: cross-site отклоняется;
  4. все /api и /ws требуют одноразовый токен сеанса, который знает только страница, отданная нашим сервером
     (чужой сайт не может прочитать страницу из-за same-origin policy, CORS не включён);
  5. состояние-изменяющие запросы принимают только application/json.
"""
from __future__ import annotations

import hmac
import secrets
from urllib.parse import parse_qs

from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send


def new_token() -> str:
    return secrets.token_urlsafe(32)


class LocalOnlyMiddleware:
    def __init__(self, app: ASGIApp, token: str, port: int):
        self.app = app
        self.token = token
        self.hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        self.origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}

    @staticmethod
    def _headers(scope: Scope) -> dict[str, str]:
        return {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}

    def _token_ok(self, supplied: str | None) -> bool:
        return bool(supplied) and hmac.compare_digest(supplied.encode(), self.token.encode())

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        h = self._headers(scope)
        problem = None
        if h.get("host", "") not in self.hosts:
            problem = "bad host"
        elif "origin" in h and h["origin"] not in self.origins:
            problem = "bad origin"
        path = scope["path"]
        top_level_page = (scope["type"] == "http" and scope["method"] == "GET" and path == "/"
                          and h.get("sec-fetch-mode", "navigate") == "navigate")
        if problem is None and h.get("sec-fetch-site") == "cross-site" and not top_level_page:
            # Открыть саму страницу по ссылке с другого сайта безопасно (токен чужой сайт прочитать не может);
            # любые запросы к API/WebSocket с чужого сайта запрещены.
            problem = "cross-site"
        if problem is None and (path.startswith("/api") or path == "/ws"):
            supplied = h.get("x-eeg-token")
            if scope["type"] == "websocket":
                qs = parse_qs(scope.get("query_string", b"").decode())
                supplied = (qs.get("token") or [None])[0]
            if not self._token_ok(supplied):
                problem = "no token"
            elif scope["type"] == "http" and scope["method"] in ("POST", "PUT", "PATCH", "DELETE"):
                ct = h.get("content-type", "").split(";")[0].strip()
                if "transfer-encoding" in h:  # тело без объявленного размера обошло бы предел размера и проверку JSON; страница так не отправляет
                    problem = "length required"
                elif ct != "application/json" and h.get("content-length", "0") not in ("0", ""):
                    problem = "bad content-type"
        if problem:
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 4403})
                return
            resp = PlainTextResponse(f"403: {problem}", status_code=403)
            return await resp(scope, receive, send)
        await self.app(scope, receive, send)
