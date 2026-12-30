"""PER-198: perception agents — Context Identifier / Dynamic Perceiver /
Screen Parser.

Unlike the LLM agents (base.RoleAgent, OpenAI chat protocol), these hit
the perception microservice's REST endpoints (/classify, /compare,
/parse). They still resolve their endpoint via RoleResolver so the
operator controls the wiring through ModuleAssignment, but the wire
format is bespoke per service.

All three degrade gracefully: if the role is unassigned or the service
is down, the method returns ``None`` and the caller falls back to its
legacy behaviour (AX-tree only, no context label, etc.).
"""

from __future__ import annotations

import base64
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import httpx

from explorer.agents.base import (
    get_shared_async_client,
    is_async_client_monkeypatched,
)
from explorer.role_resolver import ModuleRole

if TYPE_CHECKING:
    from explorer.role_resolver import RoleResolver

logger = logging.getLogger("explorer.agents.perception")


class _PerceptionAgent:
    """Shared endpoint resolution for perception services."""

    role: ModuleRole

    def __init__(self, resolver: "RoleResolver"):
        self._resolver = resolver

    async def _base_url(self) -> str | None:
        endpoint = await self._resolver.resolve(self.role, required=False)
        if endpoint is None or not endpoint.endpoint_url:
            from explorer.ai_telemetry import get_ai_telemetry
            get_ai_telemetry().record_fallback(self.role, "role_unassigned")
            return None
        self._last_model_name = endpoint.model_name
        self._last_provider = endpoint.provider
        self._last_tariff = endpoint.extras
        self._last_endpoint_url = endpoint.endpoint_url.rstrip("/")
        return self._last_endpoint_url


# ─────────────────────────────────────────────────────────────────────
# Context Identifier — the key module for the PIN bug
# ─────────────────────────────────────────────────────────────────────

@dataclass
class ContextResult:
    label: str
    confidence: float
    all_scores: dict[str, float]

    @property
    def is_pin_entry(self) -> bool:
        """True when the top label looks like a PIN/secret-code screen.

        Handles BOTH the legacy text-classifier labels (e.g. "PIN code
        entry screen") and the new vision screen-type keys (e.g.
        "pin_entry"). Used by scenario_runner to inject the «after N
        digits, the submit button is mandatory» hint into the Planner
        prompt — the behavioural fix the routing-only refactor (PER-196)
        couldn't deliver on its own.
        """
        l = self.label.lower()
        return "pin" in l or "secret" in l or "код" in l


class ContextIdentifierAgent(_PerceptionAgent):
    role = ModuleRole.CONTEXT_IDENTIFIER

    async def classify(
        self,
        screen_text: str,
        candidate_labels: list[str] | None = None,
        *,
        timeout: float = 20.0,
    ) -> ContextResult | None:
        base = await self._base_url()
        if base is None:
            return None
        body: dict = {"text": screen_text}
        if candidate_labels:
            body["candidate_labels"] = candidate_labels
        import time as _t
        from explorer.ai_telemetry import get_ai_telemetry
        _telem = get_ai_telemetry()
        _t0 = _t.monotonic()
        try:
            if is_async_client_monkeypatched(httpx.AsyncClient):
                async with httpx.AsyncClient(timeout=timeout, trust_env=False) as c:
                    r = await c.post(f"{base}/classify", json=body)
            else:
                r = await get_shared_async_client(trust_env=False).post(
                    f"{base}/classify", json=body, timeout=timeout
                )
            r.raise_for_status()
            data = r.json()
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            _telem.record_call(
                self.role,
                model_name=getattr(self, "_last_model_name", "context-identifier"),
                provider=getattr(self, "_last_provider", "perception"),
                endpoint_url=getattr(self, "_last_endpoint_url", base),
                latency_ms=(_t.monotonic() - _t0) * 1000.0,
                error=True,
                http_ok=False,
                useful=False,
                fallback=True,
                outcome="classify_error",
                tariff=getattr(self, "_last_tariff", None),
            )
            logger.warning("ContextIdentifier.classify failed: %s", exc)
            return None
        _telem.record_call(
            self.role,
            model_name=getattr(self, "_last_model_name", "context-identifier"),
            provider=getattr(self, "_last_provider", "perception"),
            endpoint_url=getattr(self, "_last_endpoint_url", base),
            latency_ms=(_t.monotonic() - _t0) * 1000.0,
            http_ok=True,
            useful=True,
            applied=True,
            outcome=f"classified:{data.get('label', 'unknown')}",
            tariff=getattr(self, "_last_tariff", None),
        )
        return ContextResult(
            label=data["label"],
            confidence=float(data["confidence"]),
            all_scores=data.get("all_scores", {}),
        )

    async def classify_vision(
        self,
        png: bytes,
        candidate_types: dict[str, str] | None = None,
        *,
        timeout: float = 30.0,
    ) -> ContextResult | None:
        """PER-175 Phase B: classify the screen TYPE from the SCREENSHOT
        (SigLIP2 zero-shot), not the AX-tree text.

        This is the blindness fix: on a canvas keypad the AX-tree is empty
        but the image is unambiguous. Returns a ``ContextResult`` whose
        ``label`` is the short screen-type key (e.g. ``pin_entry``).
        ``None`` when the role is unassigned / service down → caller falls
        back to the text classifier or legacy behaviour.
        """
        base = await self._base_url()
        if base is None:
            return None
        body: dict = {"png_b64": base64.b64encode(png).decode()}
        if candidate_types:
            body["candidate_types"] = candidate_types
        try:
            if is_async_client_monkeypatched(httpx.AsyncClient):
                async with httpx.AsyncClient(timeout=timeout, trust_env=False) as c:
                    r = await c.post(f"{base}/classify_vision", json=body)
            else:
                r = await get_shared_async_client(trust_env=False).post(
                    f"{base}/classify_vision", json=body, timeout=timeout
                )
            r.raise_for_status()
            data = r.json()
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            logger.warning("ContextIdentifier.classify_vision failed: %s", exc)
            return None
        return ContextResult(
            label=data["screen_type"],
            confidence=float(data["confidence"]),
            all_scores=data.get("all_scores", {}),
        )


# ─────────────────────────────────────────────────────────────────────
# Dynamic Perceiver — "did the screen actually change?"
# ─────────────────────────────────────────────────────────────────────

@dataclass
class SimilarityResult:
    similarity: float
    changed: bool


class DynamicPerceiverAgent(_PerceptionAgent):
    role = ModuleRole.DYNAMIC_PERCEIVER

    async def compare(
        self,
        before_png: bytes,
        after_png: bytes,
        *,
        changed_threshold: float = 0.98,
        timeout: float = 20.0,
    ) -> SimilarityResult | None:
        base = await self._base_url()
        if base is None:
            return None
        body = {
            "before_png_b64": base64.b64encode(before_png).decode(),
            "after_png_b64": base64.b64encode(after_png).decode(),
            "changed_threshold": changed_threshold,
        }
        import time as _t
        from explorer.ai_telemetry import get_ai_telemetry
        _telem = get_ai_telemetry()
        _t0 = _t.monotonic()
        try:
            if is_async_client_monkeypatched(httpx.AsyncClient):
                async with httpx.AsyncClient(timeout=timeout, trust_env=False) as c:
                    r = await c.post(f"{base}/compare", json=body)
            else:
                r = await get_shared_async_client(trust_env=False).post(
                    f"{base}/compare", json=body, timeout=timeout
                )
            r.raise_for_status()
            data = r.json()
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            _telem.record_call(
                self.role,
                model_name=getattr(self, "_last_model_name", "dynamic-perceiver"),
                provider=getattr(self, "_last_provider", "perception"),
                endpoint_url=getattr(self, "_last_endpoint_url", base),
                latency_ms=(_t.monotonic() - _t0) * 1000.0,
                error=True,
                http_ok=False,
                useful=False,
                fallback=True,
                outcome="compare_error",
                tariff=getattr(self, "_last_tariff", None),
            )
            logger.warning("DynamicPerceiver.compare failed: %s", exc)
            return None
        _telem.record_call(
            self.role,
            model_name=getattr(self, "_last_model_name", "dynamic-perceiver"),
            provider=getattr(self, "_last_provider", "perception"),
            endpoint_url=getattr(self, "_last_endpoint_url", base),
            latency_ms=(_t.monotonic() - _t0) * 1000.0,
            http_ok=True,
            useful=True,
            applied=True,
            outcome=f"changed:{bool(data.get('changed'))}",
            tariff=getattr(self, "_last_tariff", None),
        )
        return SimilarityResult(
            similarity=float(data["similarity"]),
            changed=bool(data["changed"]),
        )


# ─────────────────────────────────────────────────────────────────────
# Screen Parser — OmniParser-v2 element detection
# ─────────────────────────────────────────────────────────────────────

@dataclass
class ParsedScreen:
    elements: list[dict]  # [{bbox:[x1,y1,x2,y2] normalized, confidence}]
    count: int


class ScreenParserAgent(_PerceptionAgent):
    role = ModuleRole.SCREEN_PARSER

    async def parse(
        self, png: bytes, *, box_threshold: float = 0.05, timeout: float = 60.0
    ) -> ParsedScreen | None:
        base = await self._base_url()
        if base is None:
            return None
        body = {"png_b64": base64.b64encode(png).decode(), "box_threshold": box_threshold}
        import time as _t
        from explorer.ai_telemetry import get_ai_telemetry
        _telem = get_ai_telemetry()
        _t0 = _t.monotonic()
        try:
            if is_async_client_monkeypatched(httpx.AsyncClient):
                async with httpx.AsyncClient(timeout=timeout, trust_env=False) as c:
                    r = await c.post(f"{base}/parse", json=body)
            else:
                r = await get_shared_async_client(trust_env=False).post(
                    f"{base}/parse", json=body, timeout=timeout
                )
            r.raise_for_status()
            data = r.json()
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            _telem.record_call(
                self.role,
                model_name=getattr(self, "_last_model_name", "screen-parser"),
                provider=getattr(self, "_last_provider", "perception"),
                endpoint_url=getattr(self, "_last_endpoint_url", base),
                latency_ms=(_t.monotonic() - _t0) * 1000.0,
                error=True,
                http_ok=False,
                useful=False,
                fallback=True,
                outcome="parse_error",
                tariff=getattr(self, "_last_tariff", None),
            )
            logger.warning("ScreenParser.parse failed: %s", exc)
            return None
        _telem.record_call(
            self.role,
            model_name=getattr(self, "_last_model_name", "screen-parser"),
            provider=getattr(self, "_last_provider", "perception"),
            endpoint_url=getattr(self, "_last_endpoint_url", base),
            latency_ms=(_t.monotonic() - _t0) * 1000.0,
            http_ok=True,
            useful=True,
            applied=True,
            outcome=f"boxes:{int(data.get('count', 0))}",
            tariff=getattr(self, "_last_tariff", None),
        )
        return ParsedScreen(elements=data.get("elements", []), count=data.get("count", 0))
