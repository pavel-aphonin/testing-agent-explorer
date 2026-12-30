"""Observability and per-role telemetry for Markov's 13-module architecture.

Tracks every invocation across all 13 roles (11 AI model roles + 2 code-only
algorithmic roles) with strict per-run ContextVar isolation and allowlisted
fixed outcome codes — never storing passwords, secrets, Bearer tokens, OTP/PIN
codes, emails, PII, prompts, or free-form user strings:
  - actual invocations per role (``calls``)
  - configured vs unavailable roles and actual models used
  - input / output / total token counts (``prompt_tokens``, ``completion_tokens``, ``total_tokens``)
  - call latency statistics (``latency_ms_total``, ``latency_ms_mean``, ``latency_ms_max``)
  - truthful cost in USD: ``0.0`` for local on-device Metal/MPS/code execution;
    exact USD when explicit tariffs exist for *every* token direction used
    (distinguishing missing ``None`` rates from explicit ``0.0`` rates);
    ``None`` whenever any direction with ``tokens > 0`` lacks a verified rate
  - ``errors``, ``retries``, and ``fallbacks``
  - allowlisted fixed decision outcome counters (``outcomes``)
  - correlation of decisions with discovering a new screen or new transition
    (``steps_influenced``, ``new_screens_attributed``, ``new_edges_attributed``)
"""

from __future__ import annotations

import contextvars
import json
import os
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from explorer.role_resolver import (
    ALL_MODULE_ROLES,
    CODE_ONLY_ROLES,
    ModuleRole,
    infer_provider_for_url,
)

_LOCAL_FREE_PROVIDERS = frozenset({"llama_cpp", "perception", "code_only", "local", "mlx"})


def sanitize_endpoint_url(url: str | None) -> str | None:
    """Keep ONLY ``scheme://host`` or ``scheme://host:port``; strip userinfo, path, query, and fragment."""
    if url is None:
        return None
    raw = str(url).strip()
    if not raw:
        return None
    try:
        parts = urlsplit(raw)
        scheme = (parts.scheme or "").strip().lower()
        host = (parts.hostname or "").strip().lower()
        if scheme not in ("http", "https") or not host:
            return "invalid_endpoint"
        port = parts.port  # raises ValueError on invalid port
    except Exception:
        return "invalid_endpoint"
    host_fmt = f"[{host}]" if ":" in host and not host.startswith("[") else host
    return f"{scheme}://{host_fmt}:{port}" if port is not None else f"{scheme}://{host_fmt}"

# Strict allowlist of fixed outcome codes. Any free-form or untrusted tag is
# mapped to ``"redacted_outcome"`` so arbitrary strings (Bearer tokens, OTPs,
# emails, user text) can structurally NEVER appear in telemetry snapshots.
_ALLOWED_OUTCOME_CODES: frozenset[str] = frozenset({
    "ok",
    "safe",
    "blocked",
    "explicit_allow",
    "ambiguous_verdict",
    "embedded",
    "found",
    "unreachable",
    "tap",
    "input",
    "role_unassigned",
    "http_error",
    "unexpected_error",
    "bad_response_shape",
    "empty_content",
    "embed_error",
    "classify_error",
    "compare_error",
    "parse_error",
    "invalid_action_index",
    "chat_error",
    "prior_parse_failed",
    "puct_step_fallback",
    "ranked_priors",
    "classified",
    "changed_true",
    "changed_false",
    "boxes_found",
    "boxes_empty",
    "fallback",
    "error",
    "unspecified",
    "redacted_outcome",
})


def sanitize_outcome_tag(tag: str | None) -> str:
    """Map an outcome label to a fixed, secret- and PII-free outcome code."""
    if tag is None:
        return "unspecified"
    raw = str(tag).strip()
    if not raw:
        return "unspecified"
    low = raw.lower()
    if low in _ALLOWED_OUTCOME_CODES:
        return low
    # Normalize structured internal prefixes without retaining payload text.
    if low.startswith("ranked_priors:"):
        return "ranked_priors"
    if low.startswith("classified:"):
        return "classified"
    if low == "changed:true":
        return "changed_true"
    if low == "changed:false":
        return "changed_false"
    if low.startswith("boxes:"):
        suffix = low.split(":", 1)[1].strip()
        return "boxes_empty" if suffix == "0" else "boxes_found"
    return "redacted_outcome"


def _load_pricing_table() -> dict[str, dict[str, float]]:
    """Optional verified tariff map from ``TA_MODEL_PRICING_JSON``.

    Expected shape:
      ``{"model-name": {"input_per_1m_usd": 0.15, "output_per_1m_usd": 0.60}}``
    """
    raw = os.environ.get("TA_MODEL_PRICING_JSON", "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return {
                str(k): v for k, v in parsed.items() if isinstance(v, dict)
            }
    except Exception:
        pass
    return {}


def _lookup_rate(rates: dict[str, Any], primary_key: str, alt_key: str) -> float | None:
    """Return explicit numeric rate (>= 0.0, preserving explicit 0.0) or None if absent."""
    if primary_key in rates and rates[primary_key] is not None:
        val = rates[primary_key]
    elif alt_key in rates and rates[alt_key] is not None:
        val = rates[alt_key]
    else:
        return None
    if isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if num >= 0.0 else None


def compute_call_cost_usd(
    *,
    model_name: str | None,
    provider: str | None,
    prompt_tokens: int,
    completion_tokens: int,
    tariff: dict[str, Any] | None = None,
    endpoint_url: str | None = None,
) -> float | None:
    """Compute truthful USD cost for one call, or ``None`` when any used direction's rate is unknown.

    Distinguishes an absent rate (``None``) from an explicit zero rate (``0`` / ``0.0``):
      - Confirmed free local/code providers (``llama_cpp``, ``perception``, ``code_only``,
        ``local``, ``mlx``) without a remote endpoint return ``0.0`` unless an explicit
        passport tariff overrides them.
      - External providers require explicit verified rates for every direction with ``tokens > 0``:
        * If ``prompt_tokens > 0`` and ``input_per_1m_usd`` is missing -> ``None``.
        * If ``completion_tokens > 0`` and ``output_per_1m_usd`` is missing -> ``None``.
        * If ``prompt_tokens == 0`` and ``completion_tokens == 0``, returns ``0.0`` only when
          at least one rate is explicitly configured, else ``None``.
    """
    try:
        pt = int(prompt_tokens)
        ct = int(completion_tokens)
    except (TypeError, ValueError):
        return None
    if pt < 0 or ct < 0:
        return None

    prov = (provider or "").strip().lower()
    if prov == "code_only":
        return 0.0
    if endpoint_url:
        inferred = infer_provider_for_url(
            endpoint_url,
            default_local=(prov if prov in _LOCAL_FREE_PROVIDERS else "llama_cpp"),
            default_remote="openai_compatible",
        )
        if inferred not in _LOCAL_FREE_PROVIDERS:
            prov = inferred

    passport_rates = dict(tariff) if isinstance(tariff, dict) else {}
    passport_in = _lookup_rate(passport_rates, "input_per_1m_usd", "input_cost_per_1m_usd")
    passport_out = _lookup_rate(passport_rates, "output_per_1m_usd", "output_cost_per_1m_usd")

    if prov in _LOCAL_FREE_PROVIDERS and passport_in is None and passport_out is None:
        return 0.0

    rates = passport_rates
    if passport_in is None and passport_out is None and model_name:
        rates = _load_pricing_table().get(model_name, {})

    in_rate = _lookup_rate(rates, "input_per_1m_usd", "input_cost_per_1m_usd")
    out_rate = _lookup_rate(rates, "output_per_1m_usd", "output_cost_per_1m_usd")

    if in_rate is None and out_rate is None:
        return None
    if pt > 0 and in_rate is None:
        return None
    if ct > 0 and out_rate is None:
        return None

    in_usd = (pt / 1_000_000.0) * float(in_rate) if pt > 0 and in_rate is not None else 0.0
    out_usd = (ct / 1_000_000.0) * float(out_rate) if ct > 0 and out_rate is not None else 0.0
    return round(in_usd + out_usd, 8)


@dataclass
class RoleTelemetryRecord:
    role: str
    kind: str = "model"  # "model" | "code_only"
    available: bool | None = None
    configured_model: str | None = None
    configured_endpoint: str | None = None
    calls: int = 0
    http_ok_calls: int = 0
    useful_calls: int = 0
    applied_calls: int = 0
    empty_responses: int = 0
    models: dict[str, int] = field(default_factory=dict)
    models_http_ok: dict[str, int] = field(default_factory=dict)
    models_succeeded: dict[str, int] = field(default_factory=dict)
    models_applied: dict[str, int] = field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms_total: float = 0.0
    latency_ms_max: float = 0.0
    cost_usd: float | None = 0.0
    has_unknown_cost: bool = False
    errors: int = 0
    retries: int = 0
    fallbacks: int = 0
    outcomes: dict[str, int] = field(default_factory=dict)
    steps_influenced: int = 0
    new_screens_attributed: int = 0
    new_edges_attributed: int = 0

    def to_dict(self) -> dict[str, Any]:
        mean_ms = round(self.latency_ms_total / self.calls, 2) if self.calls > 0 else 0.0
        cost_out: float | None
        if self.has_unknown_cost:
            cost_out = None
        elif self.calls == 0 and self.kind == "model":
            cost_out = 0.0
        else:
            cost_out = round(float(self.cost_usd or 0.0), 6)
        return {
            "role": self.role,
            "kind": self.kind,
            "available": True if self.kind == "code_only" else self.available,
            "configured_model": self.configured_model,
            "configured_endpoint": sanitize_endpoint_url(self.configured_endpoint),
            "calls": self.calls,
            "http_ok_calls": self.http_ok_calls,
            "useful_calls": self.useful_calls,
            "applied_calls": self.applied_calls,
            "empty_responses": self.empty_responses,
            "models": dict(self.models),
            "models_http_ok": dict(self.models_http_ok),
            "models_succeeded": dict(self.models_succeeded),
            "models_applied": dict(self.models_applied),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "latency_ms_total": round(self.latency_ms_total, 2),
            "latency_ms_mean": mean_ms,
            "latency_ms_max": round(self.latency_ms_max, 2),
            "cost_usd": cost_out,
            "errors": self.errors,
            "retries": self.retries,
            "fallbacks": self.fallbacks,
            "outcomes": dict(self.outcomes),
            "steps_influenced": self.steps_influenced,
            "new_screens_attributed": self.new_screens_attributed,
            "new_edges_attributed": self.new_edges_attributed,
        }


class AITelemetryCollector:
    """Isolated per-run collector for all 13 Markov roles."""

    def __init__(self) -> None:
        self.requested_mode: str | None = None
        self.effective_mode: str | None = None
        self.ai_endpoints_wired: bool = False
        self._frozen: bool = False
        self._roles: dict[str, RoleTelemetryRecord] = {}
        self.reset()

    def reset(self) -> None:
        self.requested_mode = None
        self.effective_mode = None
        self.ai_endpoints_wired = False
        self._frozen = False
        self._roles = {
            r.value: RoleTelemetryRecord(
                role=r.value,
                kind="code_only" if r in CODE_ONLY_ROLES else "model",
                available=(True if r in CODE_ONLY_ROLES else None),
            )
            for r in ALL_MODULE_ROLES
        }

    def freeze(self) -> None:
        """Freeze this collector when its owning run stops."""
        self._frozen = True

    def set_run_mode(
        self,
        *,
        requested_mode: str,
        effective_mode: str,
        ai_endpoints_wired: bool,
    ) -> None:
        if self._frozen:
            return
        self.requested_mode = requested_mode
        self.effective_mode = effective_mode
        self.ai_endpoints_wired = bool(ai_endpoints_wired)

    def set_role_availability(
        self,
        role: str | ModuleRole,
        *,
        available: bool,
        model_name: str | None = None,
        endpoint_url: str | None = None,
    ) -> None:
        if self._frozen:
            return
        rec = self._entry(role)
        if rec.kind == "code_only":
            rec.available = True
            return
        rec.available = bool(available)
        rec.configured_model = model_name
        rec.configured_endpoint = sanitize_endpoint_url(endpoint_url)

    def _entry(self, role: str | ModuleRole) -> RoleTelemetryRecord:
        key = role.value if isinstance(role, ModuleRole) else str(role).strip().upper()
        rec = self._roles.get(key)
        if rec is None:
            rec = RoleTelemetryRecord(role=key, kind="model")
            self._roles[key] = rec
        return rec

    def record_call(
        self,
        role: str | ModuleRole,
        *,
        model_name: str | None = None,
        provider: str | None = "llama_cpp",
        endpoint_url: str | None = None,
        latency_ms: float = 0.0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int | None = None,
        error: bool = False,
        http_ok: bool | None = None,
        useful: bool | None = None,
        applied: bool = False,
        retries: int = 0,
        fallback: bool = False,
        outcome: str | None = None,
        tariff: dict[str, Any] | None = None,
    ) -> None:
        if self._frozen:
            return
        rec = self._entry(role)
        rec.calls += 1
        safe_tag = sanitize_outcome_tag(outcome) if outcome is not None else None
        is_empty = safe_tag == "empty_content"
        is_http_ok = (not error) if http_ok is None else (bool(http_ok) and not error)
        is_useful = (
            (is_http_ok and not is_empty and not fallback)
            if useful is None
            else (bool(useful) and not error and not is_empty)
        )
        if rec.kind == "model" and is_http_ok:
            rec.available = True
        mname = (model_name or ("code_only" if rec.kind == "code_only" else "unassigned")).strip()
        if mname:
            rec.models[mname] = rec.models.get(mname, 0) + 1
            if is_http_ok:
                rec.models_http_ok[mname] = rec.models_http_ok.get(mname, 0) + 1
            if is_useful:
                rec.models_succeeded[mname] = rec.models_succeeded.get(mname, 0) + 1
            if applied and is_useful:
                rec.models_applied[mname] = rec.models_applied.get(mname, 0) + 1
        if is_http_ok:
            rec.http_ok_calls += 1
        if is_empty:
            rec.empty_responses += 1
        if is_useful:
            rec.useful_calls += 1
        if applied and is_useful:
            rec.applied_calls += 1
        pt = max(0, int(prompt_tokens or 0))
        ct = max(0, int(completion_tokens or 0))
        tt = max(pt + ct, int(total_tokens or 0))
        rec.prompt_tokens += pt
        rec.completion_tokens += ct
        rec.total_tokens += tt
        dur = max(0.0, float(latency_ms or 0.0))
        rec.latency_ms_total += dur
        if dur > rec.latency_ms_max:
            rec.latency_ms_max = dur
        if error:
            rec.errors += 1
        if retries > 0:
            rec.retries += int(retries)
        if fallback:
            rec.fallbacks += 1
        if safe_tag is not None:
            rec.outcomes[safe_tag] = rec.outcomes.get(safe_tag, 0) + 1
        call_cost = compute_call_cost_usd(
            model_name=mname,
            provider=("code_only" if rec.kind == "code_only" else provider),
            prompt_tokens=pt,
            completion_tokens=ct,
            tariff=tariff,
            endpoint_url=endpoint_url,
        )
        if call_cost is None:
            rec.has_unknown_cost = True
            rec.cost_usd = None
        elif not rec.has_unknown_cost:
            rec.cost_usd = float(rec.cost_usd or 0.0) + call_cost

    def record_application(
        self,
        role: str | ModuleRole,
        model_name: str | None = None,
        outcome: str | None = None,
    ) -> None:
        """Mark that a model response was parsed cleanly and applied by the role."""
        if self._frozen:
            return
        rec = self._entry(role)
        rec.applied_calls += 1
        mname = (model_name or "").strip()
        if mname and mname != "unassigned":
            rec.models_applied[mname] = rec.models_applied.get(mname, 0) + 1
        if outcome is not None:
            safe_tag = sanitize_outcome_tag(outcome)
            rec.outcomes[safe_tag] = rec.outcomes.get(safe_tag, 0) + 1

    def mark_response_discarded(
        self,
        role: str | ModuleRole,
        model_name: str | None = None,
        reason: str = "fallback",
    ) -> None:
        """Demote a tentative HTTP-200 non-empty call whose payload was rejected by role parsing."""
        if self._frozen:
            return
        rec = self._entry(role)
        if rec.useful_calls > 0:
            rec.useful_calls -= 1
        mname = (model_name or "").strip()
        if mname and mname in rec.models_succeeded:
            rem = rec.models_succeeded[mname] - 1
            if rem <= 0:
                rec.models_succeeded.pop(mname, None)
            else:
                rec.models_succeeded[mname] = rem
        rec.fallbacks += 1
        safe_tag = sanitize_outcome_tag(reason)
        rec.outcomes[safe_tag] = rec.outcomes.get(safe_tag, 0) + 1

    def record_fallback(self, role: str | ModuleRole, reason: str = "fallback") -> None:
        if self._frozen:
            return
        rec = self._entry(role)
        rec.fallbacks += 1
        safe_tag = sanitize_outcome_tag(reason)
        rec.outcomes[safe_tag] = rec.outcomes.get(safe_tag, 0) + 1

    def record_decision_outcome(self, role: str | ModuleRole, outcome: str) -> None:
        if self._frozen:
            return
        rec = self._entry(role)
        safe_tag = sanitize_outcome_tag(outcome)
        rec.outcomes[safe_tag] = rec.outcomes.get(safe_tag, 0) + 1

    def attribute_step_discovery(
        self,
        roles: set[str | ModuleRole] | list[str | ModuleRole],
        *,
        discovered_new_screen: bool,
        discovered_new_edge: bool,
    ) -> None:
        if self._frozen:
            return
        for role in roles:
            rec = self._entry(role)
            rec.steps_influenced += 1
            if discovered_new_screen:
                rec.new_screens_attributed += 1
            if discovered_new_edge:
                rec.new_edges_attributed += 1

    def snapshot(self) -> dict[str, Any]:
        roles_out = {k: rec.to_dict() for k, rec in self._roles.items()}
        model_calls = sum(
            r["calls"] for r in roles_out.values() if r["kind"] == "model"
        )
        http_ok_model_calls = sum(
            r["http_ok_calls"] for r in roles_out.values() if r["kind"] == "model"
        )
        successful_model_calls = sum(
            r["useful_calls"] for r in roles_out.values() if r["kind"] == "model"
        )
        applied_model_calls = sum(
            r["applied_calls"] for r in roles_out.values() if r["kind"] == "model"
        )
        empty_model_responses = sum(
            r["empty_responses"] for r in roles_out.values() if r["kind"] == "model"
        )
        code_calls = sum(
            r["calls"] for r in roles_out.values() if r["kind"] == "code_only"
        )
        total_tokens = sum(r["total_tokens"] for r in roles_out.values())
        any_unknown = any(
            r["cost_usd"] is None and r["calls"] > 0 for r in roles_out.values()
        )
        total_cost = (
            None
            if any_unknown
            else round(
                sum(float(r["cost_usd"] or 0.0) for r in roles_out.values()),
                6,
            )
        )
        active_model_roles = [
            k for k, r in roles_out.items() if r["kind"] == "model" and r["calls"] > 0
        ]
        configured_model_roles = [
            k for k, r in roles_out.items()
            if r["kind"] == "model" and r["available"] is True
        ]
        unavailable_model_roles = [
            k for k, r in roles_out.items()
            if r["kind"] == "model" and r["available"] is False
        ]
        models_attempted = sorted({
            m
            for r in roles_out.values()
            if r["kind"] == "model"
            for m, cnt in r["models"].items()
            if m and m != "unassigned" and cnt > 0
        })
        models_actually_used = sorted({
            m
            for r in roles_out.values()
            if r["kind"] == "model"
            for m, cnt in r["models_succeeded"].items()
            if m and m != "unassigned" and cnt > 0
        })
        models_applied = sorted({
            m
            for r in roles_out.values()
            if r["kind"] == "model"
            for m, cnt in r["models_applied"].items()
            if m and m != "unassigned" and cnt > 0
        })
        return {
            "requested_mode": self.requested_mode,
            "effective_mode": self.effective_mode,
            "ai_endpoints_wired": self.ai_endpoints_wired,
            "actual_model_used": successful_model_calls > 0,
            "models_attempted": models_attempted,
            "models_actually_used": models_actually_used,
            "models_applied": models_applied,
            "configured_model_roles": configured_model_roles,
            "unavailable_model_roles": unavailable_model_roles,
            "total_roles_registered": len(roles_out),
            "active_model_roles": active_model_roles,
            "total_model_calls": model_calls,
            "http_ok_model_calls": http_ok_model_calls,
            "successful_model_calls": successful_model_calls,
            "useful_model_calls": successful_model_calls,
            "applied_model_calls": applied_model_calls,
            "empty_model_responses": empty_model_responses,
            "total_code_role_calls": code_calls,
            "total_tokens": total_tokens,
            "total_cost_usd": total_cost,
            "roles": roles_out,
        }


_COLLECTOR_VAR: contextvars.ContextVar[AITelemetryCollector | None] = contextvars.ContextVar(
    "markov_ai_telemetry_collector",
    default=None,
)


def bind_ai_telemetry(collector: AITelemetryCollector | None = None) -> AITelemetryCollector:
    """Bind a fresh (or supplied) ``AITelemetryCollector`` to the current execution context."""
    inst = collector if collector is not None else AITelemetryCollector()
    _COLLECTOR_VAR.set(inst)
    return inst


def get_ai_telemetry() -> AITelemetryCollector:
    """Return the active context's ``AITelemetryCollector`` (isolated per run/task)."""
    try:
        from explorer import timing
        sess = timing.current_session()
        if sess is not None:
            return sess.ai_telemetry
    except Exception:
        pass
    cur = _COLLECTOR_VAR.get()
    if cur is None:
        cur = AITelemetryCollector()
        _COLLECTOR_VAR.set(cur)
    return cur


def reset_ai_telemetry() -> AITelemetryCollector:
    """Bind a brand-new collector in the current context without mutating sibling runs."""
    try:
        from explorer import timing
        sess = timing.current_session()
        if sess is not None and sess.active:
            sess.ai_telemetry = AITelemetryCollector()
            _COLLECTOR_VAR.set(sess.ai_telemetry)
            return sess.ai_telemetry
    except Exception:
        pass
    return bind_ai_telemetry(AITelemetryCollector())
