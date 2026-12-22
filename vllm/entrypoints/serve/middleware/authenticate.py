# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import hashlib
import secrets
from collections.abc import Awaitable

from starlette._utils import get_route_path
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

GUARDED_PREFIX = ("/v1", "/v2", "/inference", "/cohere")

# Routes of the Anthropic Messages API, whose 401 uses Anthropic's error shape.
ANTHROPIC_PREFIX = "/v1/messages"


def _is_anthropic_path(path: str) -> bool:
    return path == ANTHROPIC_PREFIX or path.startswith(ANTHROPIC_PREFIX + "/")


class AuthenticationMiddleware:
    """Pure ASGI middleware that authenticates each request by checking
    that a presented API key equals any of "{api_key}".

    A key is presented as `Authorization: Bearer <key>` or, as the Anthropic
    API also accepts, `x-api-key: <key>`. A request passes when either header
    carries a valid key: clients such as Claude Code send both, with one of
    them set to a placeholder.

    Note:
        There are two cases in which authentication is skipped:

        1. The HTTP method is OPTIONS.
        2. The request path doesn't start with GUARDED_PREFIX (e.g. /health).

    """

    def __init__(self, app: ASGIApp, tokens: list[str]) -> None:
        self.app = app
        self.api_tokens = [hashlib.sha256(t.encode("utf-8")).digest() for t in tokens]

    def _matches(self, key: str) -> bool:
        key_hash = hashlib.sha256(key.encode("utf-8")).digest()
        token_match = False
        for token_hash in self.api_tokens:
            token_match |= secrets.compare_digest(key_hash, token_hash)
        return token_match

    def verify_token(self, headers: Headers) -> bool:
        bearer_match = False
        if authorization_header_value := headers.get("Authorization"):
            scheme, _, param = authorization_header_value.partition(" ")
            bearer_match = scheme.lower() == "bearer" and self._matches(param)

        api_key_match = False
        if (api_key := headers.get("x-api-key")) is not None:
            api_key_match = self._matches(api_key)

        return bearer_match or api_key_match

    def __call__(self, scope: Scope, receive: Receive, send: Send) -> Awaitable[None]:
        if (
            scope["type"] not in ("http", "websocket")
            or scope.get("method") == "OPTIONS"
        ):
            # scope["type"] can be "lifespan" or "startup" for example,
            # in which case we don't need to do anything
            return self.app(scope, receive, send)
        # Use Starlette's own segment-boundary-aware root_path stripping
        # so the auth guard agrees with the router on the effective path.
        url_path = get_route_path(scope)
        headers = Headers(scope=scope)
        # Type narrow to satisfy mypy.
        if url_path.startswith(GUARDED_PREFIX) and not self.verify_token(headers):
            if _is_anthropic_path(url_path):
                # Anthropic SDKs dispatch on `error.type`.
                content = {
                    "type": "error",
                    "error": {
                        "type": "authentication_error",
                        "message": "Unauthorized",
                    },
                }
            else:
                content = {"error": "Unauthorized"}
            response = JSONResponse(content=content, status_code=401)
            return response(scope, receive, send)
        return self.app(scope, receive, send)
