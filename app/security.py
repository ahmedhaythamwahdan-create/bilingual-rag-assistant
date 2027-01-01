"""Optional password and a per-client rate limit."""
from __future__ import annotations

import base64
import binascii
import os
import secrets
import time
from collections import defaultdict, deque

from fastapi import Request
from fastapi.responses import JSONResponse, Response

_hits: dict[str, deque[float]] = defaultdict(deque)


def _password_ok(header: str, password: str) -> bool:
    scheme, _, value = header.partition(" ")
    if scheme.lower() != "basic":
        return False
    try:
        supplied = base64.b64decode(value).decode("utf-8").partition(":")[2]
    except (binascii.Error, UnicodeDecodeError):
        return False
    return secrets.compare_digest(supplied.encode(), password.encode())


async def guard(request: Request, call_next) -> Response:
    if request.url.path == "/api/health":
        return await call_next(request)
    client = request.client.host if request.client else "unknown"
    if request.method != "GET":
        limit = int(os.getenv("RATE_LIMIT_PER_MINUTE", "20"))
        now = time.monotonic()
        window = _hits[client]
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= limit:
            return JSONResponse({"detail": "Too many requests. Try again in a minute."}, status_code=429)
        window.append(now)
    password = os.getenv("APP_PASSWORD", "")
    if password and not _password_ok(request.headers.get("authorization", ""), password):
        return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="rag"'})
    return await call_next(request)
