"""PER-196: Memory agent — text → embedding vector.

Used by the episodic memory layer to retrieve similar past screens.
Talks to llama-server's /v1/embeddings endpoint (not /v1/chat/completions
like the other agents), so this one doesn't go through RoleAgent.call.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import httpx

from explorer.agents.base import DEFAULT_LLAMA_SWAP_URL, RoleAgent
from explorer.role_resolver import ModuleRole

if TYPE_CHECKING:
    from explorer.role_resolver import RoleResolver

logger = logging.getLogger("explorer.agents.memory")


class MemoryAgent(RoleAgent):
    role = ModuleRole.MEMORY

    async def embed(self, text: str, *, timeout: float = 30.0) -> list[float] | None:
        """Return an embedding vector or ``None`` when unassigned /
        the model errored."""
        endpoint = await self._endpoint(required=False)
        if endpoint is None:
            from explorer.ai_telemetry import get_ai_telemetry
            get_ai_telemetry().record_fallback(self.role, "role_unassigned")
            return None

        base = (endpoint.endpoint_url or self._llama_swap_url).rstrip("/")
        url = f"{base}/v1/embeddings"
        body = {"model": endpoint.model_name, "input": text}

        import time as _t
        from explorer.ai_telemetry import get_ai_telemetry
        _telem = get_ai_telemetry()
        _t0 = _t.monotonic()
        try:
            async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
                resp = await client.post(url, json=body)
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usage") if isinstance(data, dict) else None
            usage = usage if isinstance(usage, dict) else {}
            _pt = int(usage.get("prompt_tokens") or 0)
            _tt = int(usage.get("total_tokens") or _pt)
            vec = data["data"][0]["embedding"]
            if not isinstance(vec, list) or not vec:
                raise ValueError("empty embedding vector")
            _telem.record_call(
                self.role,
                model_name=endpoint.model_name,
                provider=endpoint.provider,
                endpoint_url=base,
                latency_ms=(_t.monotonic() - _t0) * 1000.0,
                prompt_tokens=_pt,
                total_tokens=_tt,
                http_ok=True,
                useful=True,
                applied=True,
                outcome="embedded",
                tariff=endpoint.extras,
            )
            return vec
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            _telem.record_call(
                self.role,
                model_name=endpoint.model_name,
                provider=endpoint.provider,
                endpoint_url=base,
                latency_ms=(_t.monotonic() - _t0) * 1000.0,
                error=True,
                http_ok=False,
                useful=False,
                fallback=True,
                outcome="embed_error",
                tariff=endpoint.extras,
            )
            logger.warning("MemoryAgent.embed failed (%s): %s", endpoint.model_name, exc)
            return None
