"""PER-195: per-role LLM endpoint resolver with TTL cache.

Provides ``resolve_role(role)`` that asks the backend which model is
currently assigned to a given ``ModuleRole`` and caches the answer for
``CACHE_TTL_SEC`` seconds.

Why a separate module instead of inlining the lookup in each call site:
    * Sub-second hot paths (planner.decide on every step) shouldn't
      hammer the backend — a 5-min cache amortises the cost of
      operator changes.
    * Tests can monkeypatch ``resolve_role`` to a fake mapping without
      mocking the BackendClient.
    * The ``ModelEndpoint`` dataclass is the **single shape** all
      role-specific call sites read from — they don't know about the
      raw backend response.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, TYPE_CHECKING
from urllib.parse import urlsplit

import httpx

if TYPE_CHECKING:
    from explorer.worker import BackendClient

logger = logging.getLogger("explorer.role_resolver")


CACHE_TTL_SEC = 300  # 5 minutes — see module docstring
DEFAULT_LOCAL_LLM_URL = "http://127.0.0.1:8080"
DEFAULT_LOCAL_PERCEPTION_URL = "http://127.0.0.1:8090"

PERCEPTION_ROLES: frozenset["ModuleRole"]  # populated below ModuleRole

_DOCKER_INTERNAL_HOST_MARKERS: tuple[str, ...] = (
    "http://llm:",
    "https://llm:",
    "http://llm/",
    "http://llama-swap:",
    "https://llama-swap:",
    "http://llama-swap/",
    "host.docker.internal",
    "http://perception:",
    "https://perception:",
)


_LOCAL_SERVICE_HOSTS: frozenset[str] = frozenset({
    "127.0.0.1",
    "localhost",
    "::1",
    "0.0.0.0",
    "host.docker.internal",
    "llm",
    "llama-swap",
    "perception",
})


def is_docker_internal_url(url: str | None) -> bool:
    """Return True if ``url`` points to an internal Docker container hostname."""
    if not url:
        return False
    low = url.strip().lower()
    if low in ("http://llm", "https://llm", "http://llama-swap", "https://llama-swap"):
        return True
    return any(marker in low for marker in _DOCKER_INTERNAL_HOST_MARKERS)


def is_local_service_url(url: str | None) -> bool:
    """Return True only when ``url``'s parsed hostname is a confirmed local/internal host."""
    if not url:
        return False
    try:
        parts = urlsplit(str(url).strip())
    except Exception:
        return False
    if parts.scheme.lower() not in ("http", "https"):
        return False
    host = (parts.hostname or "").strip().lower()
    return host in _LOCAL_SERVICE_HOSTS


def infer_provider_for_url(
    url: str | None,
    *,
    default_local: str = "llama_cpp",
    default_remote: str = "openai_compatible",
) -> str:
    """Determine provider class from the endpoint URL's parsed host."""
    return default_local if is_local_service_url(url) else default_remote


class ModuleRole(str, Enum):
    """Mirror of backend ``app.models.module_assignment.ModuleRole``.

    Worker holds its own copy so this module doesn't pull SQLAlchemy
    into the explorer process. Keep the string values in lock-step
    with the backend — they're the URL segment for the API.
    """

    SCREEN_PARSER = "SCREEN_PARSER"
    DYNAMIC_PERCEIVER = "DYNAMIC_PERCEIVER"
    CONTEXT_IDENTIFIER = "CONTEXT_IDENTIFIER"
    PLANNER = "PLANNER"
    GROUNDER = "GROUNDER"
    GROUNDING_VERIFIER = "GROUNDING_VERIFIER"
    MEMORY = "MEMORY"
    REFLECTION = "REFLECTION"
    SAFETY_GUARD = "SAFETY_GUARD"
    REWARD_CRITIC = "REWARD_CRITIC"
    AMBIGUITY_RESOLVER = "AMBIGUITY_RESOLVER"
    # PER-175 full integration: the 12th module — pure code, no model, so
    # it has no assignable endpoint, but it gets a role so it appears in
    # the inventory and the (future) per-module config UI as a first-class
    # pipeline citizen.
    PLATFORM_ADAPTER = "PLATFORM_ADAPTER"
    # ScreenSeekeR — algorithmic region-narrowing grounding refinement.
    # Also code-only; a role so it's configurable (e.g. max iterations).
    SCREEN_SEEKER = "SCREEN_SEEKER"


ALL_MODULE_ROLES: tuple[ModuleRole, ...] = tuple(ModuleRole)

# PER-175: modules implemented purely in code (no LLM/model endpoint).
# They still carry a ModuleRole so the startup inventory and the future
# per-module config UI treat them as first-class pipeline citizens, but
# RoleResolver never expects an endpoint for them.
CODE_ONLY_ROLES = frozenset({ModuleRole.PLATFORM_ADAPTER, ModuleRole.SCREEN_SEEKER})
PERCEPTION_ROLES = frozenset({
    ModuleRole.CONTEXT_IDENTIFIER,
    ModuleRole.DYNAMIC_PERCEIVER,
    ModuleRole.SCREEN_PARSER,
})


@dataclass
class ModelEndpoint:
    """The flat shape every role-call site reads from.

    Mirrors the backend ``/api/internal/module-assignments/{role}``
    response, minus fields the worker doesn't use yet. New fields
    added on the backend just appear in ``extras`` until a caller
    pulls them up.
    """

    role: ModuleRole
    model_name: str
    family: str
    provider: str
    endpoint_url: str | None
    context_length: int
    supports_vision: bool
    supports_tool_use: bool
    supports_thinking: bool
    supports_json_schema: bool
    thinking_activation: str | None
    thinking_extract_regex: str | None
    default_temperature: float
    default_top_p: float
    default_top_k: int | None
    default_min_p: float | None
    tap_at_coord_space: str
    image_min_tokens: int | None
    screenshot_max_dim: int | None
    extras: dict = field(default_factory=dict)

    @classmethod
    def from_backend_payload(cls, role: ModuleRole, payload: dict) -> "ModelEndpoint":
        """Build an instance from the raw backend dict.

        Unknown fields land in ``extras`` so a backend addition
        doesn't break the worker — caller can `endpoint.extras.get(...)`
        to read them.
        """
        known = {
            "model_name", "family", "provider", "endpoint_url",
            "context_length", "supports_vision", "supports_tool_use",
            "supports_thinking", "supports_json_schema",
            "thinking_activation", "thinking_extract_regex",
            "default_temperature", "default_top_p", "default_top_k",
            "default_min_p", "tap_at_coord_space", "image_min_tokens",
            "screenshot_max_dim",
        }
        extras = {k: v for k, v in payload.items() if k not in known | {"role", "model_id", "gguf_path", "mmproj_path", "supported_roles"}}
        return cls(
            role=role,
            model_name=payload["model_name"],
            family=payload.get("family", "unknown"),
            provider=payload.get("provider", "llama_cpp"),
            endpoint_url=payload.get("endpoint_url"),
            context_length=int(payload.get("context_length", 32768)),
            supports_vision=bool(payload.get("supports_vision", False)),
            supports_tool_use=bool(payload.get("supports_tool_use", False)),
            supports_thinking=bool(payload.get("supports_thinking", False)),
            supports_json_schema=bool(payload.get("supports_json_schema", True)),
            thinking_activation=payload.get("thinking_activation"),
            thinking_extract_regex=payload.get("thinking_extract_regex"),
            default_temperature=float(payload.get("default_temperature", 0.7)),
            default_top_p=float(payload.get("default_top_p", 0.9)),
            default_top_k=payload.get("default_top_k"),
            default_min_p=payload.get("default_min_p"),
            tap_at_coord_space=payload.get("tap_at_coord_space", "points"),
            image_min_tokens=payload.get("image_min_tokens"),
            screenshot_max_dim=payload.get("screenshot_max_dim"),
            extras=extras,
        )


class RoleNotAssignedError(RuntimeError):
    """Raised when a call site needs a role that has no model assigned."""

    def __init__(self, role: ModuleRole):
        super().__init__(
            f"Role {role.value} has no LLM model assigned. "
            f"Assign one via /admin/module-assignments in the SPA."
        )
        self.role = role


# 100% Western 11-model + 2-algorithmic = 13-role local architecture (strictly 1 role = 1 model):
#   * 8 GGUF LLM / VLM / Embedding models on Apple Metal llama-server (127.0.0.1:8080)
#   * 3 PyTorch / MPS Perception models on perception/service.py (127.0.0.1:8090)
#   * 2 Algorithmic code-only modules (PLATFORM_ADAPTER, SCREEN_SEEKER)
LOCAL_WESTERN_ROLE_DEFAULTS: dict[ModuleRole, dict[str, Any]] = {
    ModuleRole.PLANNER: {
        "model_name": "gemma-4-e4b",
        "family": "gemma4",
        "provider": "llama_cpp",
        "context_length": 32768,
        "supports_vision": True,
        "supports_json_schema": True,
        "default_temperature": 0.65,
        "default_top_p": 0.95,
        "default_top_k": 64,
        "default_min_p": 0.05,
    },
    ModuleRole.GROUNDER: {
        "model_name": "ministral-3-8b-2512",
        "family": "ministral3",
        "provider": "llama_cpp",
        "context_length": 16384,
        "supports_vision": True,
        "supports_json_schema": True,
        "default_temperature": 0.1,
        "default_top_p": 0.9,
    },
    ModuleRole.REWARD_CRITIC: {
        "model_name": "gemma-4-e4b-critic",
        "family": "gemma4",
        "provider": "llama_cpp",
        "context_length": 16384,
        "supports_vision": False,
        "supports_json_schema": True,
        "default_temperature": 0.2,
        "default_top_p": 0.95,
    },
    ModuleRole.SAFETY_GUARD: {
        "model_name": "shieldstral-1.0-3b",
        "family": "shieldstral",
        "provider": "llama_cpp",
        "context_length": 8192,
        "supports_vision": False,
        "supports_json_schema": True,
        "default_temperature": 0.0,
        "default_top_p": 0.9,
    },
    ModuleRole.AMBIGUITY_RESOLVER: {
        "model_name": "granite-4.1-3b",
        "family": "granite4",
        "provider": "llama_cpp",
        "context_length": 16384,
        "supports_vision": False,
        "supports_json_schema": True,
        "default_temperature": 0.2,
        "default_top_p": 0.9,
    },
    ModuleRole.REFLECTION: {
        "model_name": "ministral-3-3b-2512",
        "family": "ministral3",
        "provider": "llama_cpp",
        "context_length": 16384,
        "supports_vision": True,
        "supports_json_schema": True,
        "default_temperature": 0.3,
        "default_top_p": 0.9,
    },
    ModuleRole.GROUNDING_VERIFIER: {
        "model_name": "gemma-4-e2b",
        "family": "gemma4",
        "provider": "llama_cpp",
        "context_length": 16384,
        "supports_vision": True,
        "supports_json_schema": True,
        "default_temperature": 0.0,
        "default_top_p": 0.95,
    },
    ModuleRole.CONTEXT_IDENTIFIER: {
        "model_name": "context-identifier-deberta",
        "family": "deberta_v3",
        "provider": "perception",
        "context_length": 512,
        "supports_vision": True,
        "supports_json_schema": False,
        "default_temperature": 0.0,
        "default_top_p": 1.0,
    },
    ModuleRole.DYNAMIC_PERCEIVER: {
        "model_name": "dynamic-perceiver-siglip2",
        "family": "siglip2",
        "provider": "perception",
        "context_length": 512,
        "supports_vision": True,
        "supports_json_schema": False,
        "default_temperature": 0.0,
        "default_top_p": 1.0,
    },
    ModuleRole.SCREEN_PARSER: {
        "model_name": "screen-parser-omniparser",
        "family": "omniparser_v2",
        "provider": "perception",
        "context_length": 512,
        "supports_vision": True,
        "supports_json_schema": False,
        "default_temperature": 0.0,
        "default_top_p": 1.0,
    },
    ModuleRole.MEMORY: {
        "model_name": "nomic-embed-text-v2-moe",
        "family": "nomic_embed",
        "provider": "llama_cpp",
        "context_length": 8192,
        "supports_vision": False,
        "supports_json_schema": False,
        "default_temperature": 0.0,
        "default_top_p": 1.0,
    },
}


class RoleResolver:
    """TTL-cached lookup of role → ModelEndpoint via backend or standalone config.

    Supports two explicit operating modes:
      1. Backend-connected mode (``backend`` is a ``BackendClient``): queries
         ``/api/internal/module-assignments/{role}`` with optional local Mac
         override / fallback.
      2. Standalone / backendless mode (``backend is None`` or ``standalone=True``):
         never touches ``self._backend``; resolves OpenAI-compatible roles from
         explicit ``role_endpoints`` -> ``llm_base_url`` -> env vars, and only
         enables separate-wire-protocol ``PERCEPTION_ROLES`` when an explicit
         perception URL (``perception_base_url``, ``role_endpoints``, or
         ``TA_PERCEPTION_BASE_URL``) is configured.
    """

    def __init__(
        self,
        backend: "BackendClient | None" = None,
        ttl_sec: float = CACHE_TTL_SEC,
        *,
        standalone: bool | None = None,
        llm_base_url: str | None = None,
        model_name: str | None = None,
        perception_base_url: str | None = None,
        role_endpoints: dict[str, str] | None = None,
        role_models: dict[str, str] | None = None,
    ):
        self._backend = backend
        self._standalone = (backend is None) if standalone is None else bool(standalone)
        self._ttl = ttl_sec
        self._llm_base_url = llm_base_url.rstrip("/") if llm_base_url else None
        self._model_name = (model_name or "").strip() or None
        self._perception_base_url = (
            perception_base_url.rstrip("/") if perception_base_url else None
        )
        self._role_endpoints: dict[str, str] = {
            (k.value if isinstance(k, ModuleRole) else str(k).strip().upper()): str(v).rstrip("/")
            for k, v in (role_endpoints or {}).items()
            if k and v
        }
        self._role_models: dict[str, str] = {
            (k.value if isinstance(k, ModuleRole) else str(k).strip().upper()): str(v).strip()
            for k, v in (role_models or {}).items()
            if k and v and str(v).strip()
        }
        # role.value → (expires_at_unix, ModelEndpoint | None)
        self._cache: dict[str, tuple[float, ModelEndpoint | None]] = {}
        # base_url → (expires_at_unix, tuple[model_ids, ...])
        self._models_probe_cache: dict[str, tuple[float, tuple[str, ...]]] = {}

    async def _probe_local_models(self, base_url: str) -> tuple[str, ...]:
        """Probe ``{base_url}/v1/models`` once per URL per TTL window to detect available models."""
        key = base_url.rstrip("/")
        now = time.time()
        cached = self._models_probe_cache.get(key)
        if cached is not None and cached[0] > now:
            return cached[1]

        models: list[str] = []
        url = f"{key}/v1/models"
        try:
            from explorer.agents.base import (
                get_shared_async_client,
                is_async_client_monkeypatched,
            )

            if is_async_client_monkeypatched(httpx.AsyncClient):
                async with httpx.AsyncClient(timeout=0.6, trust_env=False) as client:
                    resp = await client.get(url)
            else:
                client = get_shared_async_client(trust_env=False)
                resp = await client.get(url, timeout=0.6)
            if resp.status_code == 200:
                body = resp.json()
                for item in body.get("data") or []:
                    if isinstance(item, dict) and item.get("id"):
                        models.append(str(item["id"]))
        except Exception:
            models = []

        result = tuple(models)
        self._models_probe_cache[key] = (now + self._ttl, result)
        return result

    async def _build_local_default_endpoint(
        self,
        role: ModuleRole,
        *,
        profile_mode: str,
        local_base_url: str,
        local_perception_url: str | None = None,
    ) -> ModelEndpoint | None:
        base_spec = LOCAL_WESTERN_ROLE_DEFAULTS.get(role)
        if base_spec is None:
            return None
        payload = dict(base_spec)
        perception_url = (
            local_perception_url
            or os.environ.get("TA_PERCEPTION_BASE_URL", DEFAULT_LOCAL_PERCEPTION_URL)
        ).rstrip("/")
        if role in PERCEPTION_ROLES and profile_mode != "compact_ai":
            payload["endpoint_url"] = perception_url
            return ModelEndpoint.from_backend_payload(role, payload)

        payload["endpoint_url"] = local_base_url
        if profile_mode == "compact_ai":
            if role in PERCEPTION_ROLES:
                return None
            payload["model_name"] = os.environ.get("TA_LLM_MODEL_NAME", "gemma-4-e4b")
            payload["family"] = "gemma4"
            payload["supports_vision"] = True

        loaded = await self._probe_local_models(local_base_url)
        if len(loaded) == 1 and payload["model_name"] not in loaded:
            payload["model_name"] = loaded[0]
        elif len(loaded) > 1 and payload["model_name"] not in loaded:
            if "gemma-4-e4b" in loaded:
                payload["model_name"] = "gemma-4-e4b"
            elif "chat" in loaded:
                payload["model_name"] = "chat"
            else:
                payload["model_name"] = loaded[0]

        return ModelEndpoint.from_backend_payload(role, payload)

    def _explicit_role_url(self, role: ModuleRole) -> str | None:
        env_val = os.environ.get(f"TA_ROLE_{role.value}_URL", "").strip()
        if env_val:
            return env_val.rstrip("/")
        return self._role_endpoints.get(role.value)

    def _explicit_role_model(self, role: ModuleRole) -> str | None:
        env_val = os.environ.get(f"TA_ROLE_{role.value}_MODEL", "").strip()
        if env_val:
            return env_val
        return self._role_models.get(role.value)

    async def _resolve_standalone(self, role: ModuleRole) -> ModelEndpoint | None:
        """Resolve ``role`` in backendless mode with strict URL/model priority."""
        base_spec = LOCAL_WESTERN_ROLE_DEFAULTS.get(role)
        if base_spec is None:
            return None

        profile_mode = os.environ.get("TA_PROFILE_MODE", "").strip().lower()
        local_defaults = os.environ.get("TA_LOCAL_ROLE_DEFAULTS", "").strip() == "1"
        explicit_url = self._explicit_role_url(role)
        explicit_model = self._explicit_role_model(role)

        # Separate-protocol perception services (/classify, /compare, /parse)
        # are ONLY enabled when explicitly configured, never silently guessed.
        if role in PERCEPTION_ROLES:
            if profile_mode == "compact_ai" and not explicit_url:
                return None
            perc_url = (
                explicit_url
                or self._perception_base_url
                or os.environ.get("TA_PERCEPTION_BASE_URL", "").strip().rstrip("/")
                or (DEFAULT_LOCAL_PERCEPTION_URL if profile_mode == "full_ai" else "")
            )
            if not perc_url:
                return None
            payload = dict(base_spec)
            payload["endpoint_url"] = perc_url
            payload["provider"] = infer_provider_for_url(
                perc_url,
                default_local="perception",
                default_remote="external_perception",
            )
            if explicit_model:
                payload["model_name"] = explicit_model
            return ModelEndpoint.from_backend_payload(role, payload)

        # OpenAI-compatible roles: explicit role URL > explicit constructor URL >
        # env URL > DEFAULT_LOCAL_LLM_URL (only if local defaults/profile opted in).
        env_llm_url = (
            os.environ.get("TA_CLI_LLM_URL", "").strip()
            or os.environ.get("TA_LLM_BASE_URL", "").strip()
            or os.environ.get("TA_LLAMA_SWAP_URL", "").strip()
        ).rstrip("/")
        target_url = (
            explicit_url
            or self._llm_base_url
            or env_llm_url
            or (
                DEFAULT_LOCAL_LLM_URL
                if (local_defaults or profile_mode in ("full_ai", "compact_ai"))
                else ""
            )
        )
        if not target_url:
            return None

        payload = dict(base_spec)
        payload["endpoint_url"] = target_url
        payload["provider"] = infer_provider_for_url(
            target_url,
            default_local="llama_cpp",
            default_remote="openai_compatible",
        )
        env_model = os.environ.get("TA_LLM_MODEL_NAME", "").strip() or None
        if profile_mode == "compact_ai":
            payload["family"] = "gemma4"
            payload["supports_vision"] = True

        loaded = await self._probe_local_models(target_url)
        if explicit_model:
            payload["model_name"] = explicit_model
        elif self._model_name:
            payload["model_name"] = self._model_name
        elif env_model and profile_mode == "compact_ai":
            if not loaded or env_model in loaded or payload["model_name"] not in loaded:
                payload["model_name"] = env_model
        elif len(loaded) == 1 and payload["model_name"] not in loaded:
            payload["model_name"] = loaded[0]
        elif len(loaded) > 1 and payload["model_name"] not in loaded:
            if "gemma-4-e4b" in loaded:
                payload["model_name"] = "gemma-4-e4b"
            elif "chat" in loaded:
                payload["model_name"] = "chat"
            else:
                payload["model_name"] = loaded[0]

        return ModelEndpoint.from_backend_payload(role, payload)

    async def resolve(
        self, role: ModuleRole, *, required: bool = True
    ) -> ModelEndpoint | None:
        """Look up the endpoint for ``role``.

        ``required=True`` (default) raises ``RoleNotAssignedError`` on
        a NULL assignment. ``required=False`` returns ``None`` —
        useful for optional roles like GROUNDING_VERIFIER.
        """
        if role in CODE_ONLY_ROLES:
            return None
        now = time.time()
        cached = self._cache.get(role.value)
        if cached and cached[0] > now:
            endpoint = cached[1]
        elif self._standalone or self._backend is None:
            endpoint = await self._resolve_standalone(role)
            self._cache[role.value] = (now + self._ttl, endpoint)
        else:
            profile_mode = os.environ.get("TA_PROFILE_MODE", "").strip().lower()
            local_override = os.environ.get("TA_LOCAL_LLM_OVERRIDE", "").strip() == "1"
            local_defaults = os.environ.get("TA_LOCAL_ROLE_DEFAULTS", "").strip() == "1"
            is_local_mac_mode = (
                profile_mode in ("full_ai", "compact_ai")
                or local_override
                or local_defaults
            )
            local_base_url = (
                self._llm_base_url
                or os.environ.get("TA_LLM_BASE_URL", DEFAULT_LOCAL_LLM_URL)
            ).rstrip("/")
            local_perception_url = (
                self._perception_base_url
                or os.environ.get("TA_PERCEPTION_BASE_URL", DEFAULT_LOCAL_PERCEPTION_URL)
            ).rstrip("/")

            payload: dict | None = None
            if is_local_mac_mode:
                try:
                    payload = await self._backend.get_module_assignment(role.value)
                except Exception as exc:
                    logger.debug(
                        "RoleResolver[%s] backend assignment fetch failed (%s); using local fallback",
                        role.value,
                        exc,
                    )
                    payload = None
            else:
                payload = await self._backend.get_module_assignment(role.value)

            endpoint = (
                ModelEndpoint.from_backend_payload(role, payload)
                if payload
                else None
            )

            if is_local_mac_mode:
                if endpoint is not None:
                    target_local_url = (
                        local_perception_url
                        if (role in PERCEPTION_ROLES or endpoint.provider == "perception")
                        else local_base_url
                    )
                    if local_override or not endpoint.endpoint_url or is_docker_internal_url(endpoint.endpoint_url):
                        endpoint.endpoint_url = target_local_url
                    if endpoint.endpoint_url.rstrip("/") == local_base_url and role not in PERCEPTION_ROLES:
                        loaded = await self._probe_local_models(local_base_url)
                        if len(loaded) == 1 and endpoint.model_name not in loaded:
                            endpoint.model_name = loaded[0]
                elif local_defaults or profile_mode in ("full_ai", "compact_ai"):
                    endpoint = await self._build_local_default_endpoint(
                        role,
                        profile_mode=profile_mode,
                        local_base_url=local_base_url,
                        local_perception_url=local_perception_url,
                    )

            explicit_url = self._explicit_role_url(role)
            explicit_model = self._explicit_role_model(role)
            if endpoint is not None:
                if explicit_url:
                    endpoint.endpoint_url = explicit_url
                if explicit_model:
                    endpoint.model_name = explicit_model

            self._cache[role.value] = (now + self._ttl, endpoint)

        if endpoint is None and required:
            raise RoleNotAssignedError(role)
        return endpoint

    async def probe_inventory(self) -> dict[str, ModelEndpoint | None]:
        """Resolve every role once and return the map.

        Used at run startup to log a clear inventory ("PLANNER →
        gemma-4-e4b, GROUNDER → ministral-3-8b-2512, …, AMBIGUITY → granite-4.1-3b"),
        so an operator can spot a missing assignment before the run
        eats minutes hitting it on a hot path.
        """
        out: dict[str, ModelEndpoint | None] = {}
        for role in ALL_MODULE_ROLES:
            try:
                out[role.value] = await self.resolve(role, required=False)
            except Exception as exc:  # defensive — never fail startup
                logger.warning("probe_inventory(%s) errored: %s", role.value, exc)
                out[role.value] = None
        return out


def format_inventory(inventory: dict[str, ModelEndpoint | None]) -> str:
    """Pretty one-liner per role for the startup log."""
    code_only = {r.value for r in CODE_ONLY_ROLES}
    lines = []
    for role_value, endpoint in inventory.items():
        if role_value in code_only:
            lines.append(f"  {role_value:22s} → (code-only module)")
        elif endpoint is None:
            lines.append(f"  {role_value:22s} → (unset)")
        else:
            vis = " +vision" if endpoint.supports_vision else ""
            lines.append(
                f"  {role_value:22s} → {endpoint.model_name} "
                f"({endpoint.family}{vis})"
            )
    return "PER-175 role inventory:\n" + "\n".join(lines)
