"""PER-196: base class for per-role agent wrappers.

A ``RoleAgent`` resolves the assigned model lazily on first use and
talks to its OpenAI-compatible endpoint. Per-role subclasses override
``system_prompt`` and ``parse_response`` and pass their call args in.

Uses a per-event-loop shared ``httpx.AsyncClient`` keep-alive pool
keyed by ``WeakKeyDictionary[AbstractEventLoop, dict[bool, httpx.AsyncClient]]``
so sequential and concurrent 13-role calls reuse warm localhost TCP sockets
without leaking clients across closed pytest event loops.
"""

from __future__ import annotations

import asyncio
import logging
import os
import weakref
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

import httpx

if TYPE_CHECKING:
    from explorer.role_resolver import ModelEndpoint, ModuleRole, RoleResolver

logger = logging.getLogger("explorer.agents")


# Reference to the unpatched httpx.AsyncClient class so monkeypatched
# httpx.AsyncClient test doubles continue to run through context managers.
_REAL_ASYNC_CLIENT = httpx.AsyncClient
_CLIENT_LIMITS = httpx.Limits(max_keepalive_connections=32, max_connections=64)
_LOOP_CLIENT_POOLS: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[bool, httpx.AsyncClient]]" = (
    weakref.WeakKeyDictionary()
)


def is_async_client_monkeypatched(client_cls: Any = None) -> bool:
    """Return True when a unit test has monkeypatched ``httpx.AsyncClient``."""
    active = httpx.AsyncClient if client_cls is None else client_cls
    return active is not _REAL_ASYNC_CLIENT


def get_shared_async_client(*, trust_env: bool = False) -> httpx.AsyncClient:
    """Return a warm keep-alive ``httpx.AsyncClient`` bound to the running event loop."""
    loop = asyncio.get_running_loop()
    per_loop = _LOOP_CLIENT_POOLS.get(loop)
    if per_loop is None:
        per_loop = {}
        _LOOP_CLIENT_POOLS[loop] = per_loop
    client = per_loop.get(trust_env)
    if client is None or client.is_closed:
        client = _REAL_ASYNC_CLIENT(
            limits=_CLIENT_LIMITS,
            trust_env=trust_env,
            timeout=httpx.Timeout(120.0),
        )
        per_loop[trust_env] = client
    return client


async def close_shared_async_clients() -> None:
    """Explicitly close pooled clients for the running event loop if present."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    per_loop = _LOOP_CLIENT_POOLS.pop(loop, None)
    if not per_loop:
        return
    for client in per_loop.values():
        if not client.is_closed:
            await client.aclose()


# Where llama-swap / llama-server router listens for chat completions.
# Used as the default when an ``LLMModel.endpoint_url`` is NULL.
#
# PER-201 #3: the worker is a HOST process (it drives the iOS simulator),
# so the local Metal server on the same host is reachable at plain localhost
# — NOT host.docker.internal (that only resolves from inside a container).
# Overridable via TA_LLAMA_SWAP_URL / TA_LLM_BASE_URL.
DEFAULT_LLAMA_SWAP_URL = os.environ.get(
    "TA_LLAMA_SWAP_URL",
    os.environ.get("TA_LLM_BASE_URL", "http://127.0.0.1:8080"),
)


@dataclass
class RoleAgentResult:
    """Wrap an LLM call result with the role + model that produced it.

    Used to enrich diagnostics — when ``planner.decide()`` returns
    something useful we want to log "Planner (gemma-4-e4b) → tap
    submit_btn" without callers having to thread the model name
    through.
    """

    role: str
    model_name: str
    content: str
    raw: dict[str, Any]


class RoleAgent:
    """Base class for per-role wrappers."""

    role: "ModuleRole"  # set by subclasses

    def __init__(self, resolver: "RoleResolver", llama_swap_url: str | None = None):
        self._resolver = resolver
        effective_url = (
            llama_swap_url
            or os.environ.get("TA_LLAMA_SWAP_URL")
            or os.environ.get("TA_LLM_BASE_URL")
            or DEFAULT_LLAMA_SWAP_URL
        )
        self._llama_swap_url = effective_url.rstrip("/")

    async def _endpoint(self, *, required: bool = True) -> "ModelEndpoint | None":
        return await self._resolver.resolve(self.role, required=required)

    def _chat_url(self, endpoint: "ModelEndpoint") -> str:
        """Pick the URL to POST chat completions to.

        Order:
            1. Per-model ``endpoint_url`` from the LLMModel passport
               (set when the model lives behind its own server, not
               llama-swap).
            2. Default local router URL — routes by ``model`` field
               in the request body.
        """
        return f"{(endpoint.endpoint_url or self._llama_swap_url).rstrip('/')}/v1/chat/completions"

    async def call(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int = 512,
        response_format: dict[str, Any] | None = None,
        timeout: float = 120.0,
    ) -> RoleAgentResult | None:
        """Plain OpenAI chat completion against the resolved endpoint.

        Returns ``None`` when the role is unassigned (caller's
        responsibility to handle — typically by falling back to the
        legacy monolith path). Network / 5xx errors are logged and
        also return ``None`` so a single LLM hiccup doesn't kill the
        run.
        """
        endpoint = await self._endpoint(required=False)
        if endpoint is None:
            from explorer.ai_telemetry import get_ai_telemetry
            get_ai_telemetry().record_fallback(self.role, "role_unassigned")
            logger.debug("RoleAgent[%s]: role unassigned, returning None", self.role.value)
            return None

        body: dict[str, Any] = {
            "model": endpoint.model_name,
            "messages": messages,
            "temperature": temperature if temperature is not None else endpoint.default_temperature,
            "top_p": endpoint.default_top_p,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {
                "enable_thinking": bool(getattr(endpoint, "supports_thinking", False))
            },
        }
        if endpoint.default_top_k is not None:
            body["top_k"] = endpoint.default_top_k
        if endpoint.default_min_p is not None:
            body["min_p"] = endpoint.default_min_p
        if response_format and endpoint.supports_json_schema:
            body["response_format"] = response_format

        chat_url = self._chat_url(endpoint)
        effective_base_url = (endpoint.endpoint_url or self._llama_swap_url).rstrip("/")
        import time as _t
        from explorer.ai_telemetry import get_ai_telemetry
        _telem = get_ai_telemetry()
        _t0 = _t.monotonic()
        _retries = 0
        try:
            if is_async_client_monkeypatched(httpx.AsyncClient):
                async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
                    resp = await client.post(chat_url, json=body)
            else:
                client = get_shared_async_client(trust_env=False)
                resp = await client.post(chat_url, json=body, timeout=timeout)
            if (
                resp.status_code >= 400
                and resp.status_code < 500
                and "response_format" in body
                and any(tok in resp.text.lower() for tok in ("response_format", "json_schema", "grammar"))
            ):
                _retries += 1
                plain_body = {k: v for k, v in body.items() if k != "response_format"}
                if is_async_client_monkeypatched(httpx.AsyncClient):
                    async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
                        resp = await client.post(chat_url, json=plain_body)
                else:
                    client = get_shared_async_client(trust_env=False)
                    resp = await client.post(chat_url, json=plain_body, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPError as exc:
            _telem.record_call(
                self.role,
                model_name=endpoint.model_name,
                provider=endpoint.provider,
                endpoint_url=effective_base_url,
                latency_ms=(_t.monotonic() - _t0) * 1000.0,
                error=True,
                http_ok=False,
                useful=False,
                retries=_retries,
                fallback=True,
                outcome="http_error",
                tariff=endpoint.extras,
            )
            logger.warning(
                "RoleAgent[%s] HTTP error against %s: %s",
                self.role.value, endpoint.model_name, exc,
            )
            return None
        except Exception as exc:
            _telem.record_call(
                self.role,
                model_name=endpoint.model_name,
                provider=endpoint.provider,
                endpoint_url=effective_base_url,
                latency_ms=(_t.monotonic() - _t0) * 1000.0,
                error=True,
                http_ok=False,
                useful=False,
                retries=_retries,
                fallback=True,
                outcome="unexpected_error",
                tariff=endpoint.extras,
            )
            logger.warning("RoleAgent[%s] unexpected error: %s", self.role.value, exc)
            return None

        usage = data.get("usage") if isinstance(data, dict) else None
        usage = usage if isinstance(usage, dict) else {}
        _pt = int(usage.get("prompt_tokens") or 0)
        _ct = int(usage.get("completion_tokens") or 0)
        _tt = int(usage.get("total_tokens") or (_pt + _ct))
        _dur_ms = (_t.monotonic() - _t0) * 1000.0

        # llama-server returns the OpenAI-compatible shape; pluck the
        # first choice's text. Empty response → return None so callers
        # know to fall back, instead of propagating an empty string
        # that would JSON-parse to nothing useful downstream.
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            _telem.record_call(
                self.role,
                model_name=endpoint.model_name,
                provider=endpoint.provider,
                endpoint_url=effective_base_url,
                latency_ms=_dur_ms,
                prompt_tokens=_pt,
                completion_tokens=_ct,
                total_tokens=_tt,
                error=True,
                http_ok=False,
                useful=False,
                retries=_retries,
                fallback=True,
                outcome="bad_response_shape",
                tariff=endpoint.extras,
            )
            logger.warning(
                "RoleAgent[%s] unexpected response shape: %s",
                self.role.value, str(data)[:200],
            )
            return None
        if not isinstance(content, str) or not content.strip():
            _telem.record_call(
                self.role,
                model_name=endpoint.model_name,
                provider=endpoint.provider,
                endpoint_url=effective_base_url,
                latency_ms=_dur_ms,
                prompt_tokens=_pt,
                completion_tokens=_ct,
                total_tokens=_tt,
                http_ok=True,
                useful=False,
                retries=_retries,
                fallback=True,
                outcome="empty_content",
                tariff=endpoint.extras,
            )
            return None

        _telem.record_call(
            self.role,
            model_name=endpoint.model_name,
            provider=endpoint.provider,
            endpoint_url=effective_base_url,
            latency_ms=_dur_ms,
            prompt_tokens=_pt,
            completion_tokens=_ct,
            total_tokens=_tt,
            http_ok=True,
            useful=True,
            retries=_retries,
            outcome="ok",
            tariff=endpoint.extras,
        )
        return RoleAgentResult(
            role=self.role.value,
            model_name=endpoint.model_name,
            content=content,
            raw=data,
        )
