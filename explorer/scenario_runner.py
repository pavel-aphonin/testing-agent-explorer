"""Deterministic scenario executor (PER-18).

Walks the steps of a single scenario in order, looking up each
referenced UI element on the current screen and executing the
specified action. Emits ``scenario.step_*`` events to the worker so
the UI can render a "M из N" progress indicator on /runs/{id}/results.

The scenario format (from backend's Scenario.steps_json["steps"]):
    {
      "screen_name": "Login",         # informational; not enforced
      "action": "tap" | "input" | "assert" | "swipe" | "back",
      "element_label": "Войти",       # how to find the element
      "value": "user@example.com",    # for input; supports {{test_data.X}}
      "expected_result": "..."        # informational; not enforced
    }

Failure handling: a step that can't find its element after retries
emits ``scenario.step_failed`` with the reason and the runner moves
on to the next step (instead of bombing the whole run). This matches
human tester behaviour — note the failure, keep going, don't lose
the entire session over one missing button.

When the scenario finishes (or every step has been attempted), the
caller (LLMExplorationLoop / MC loop) takes over for free
exploration.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from explorer.axe_client import (
    AXeExplorerClient,
    dismiss_system_alert_once,
    has_loading_indicator,
    screen_fingerprint,
    screen_fingerprint_structural,
)
from explorer.expression import ExprError, evaluate as eval_expr
from explorer.goal_schema import (
    _COORD_ONLY_ACTIONS,
    _ELEMENT_TARGETED_ACTIONS,
    _is_container_id,
    _is_editable_kind,
    build_actions_block,
    build_elements_block,
    build_goal_schema,
    build_test_data_block,
    normalize_decision,
    resolve_value,
)

logger = logging.getLogger("explorer.scenario_runner")

# PER-203 Phase 3: planner hints extracted to explorer.planning.hints so
# the bus planner-runner reuses the identical intelligence. Imported
# under the old private name to keep call sites unchanged.
from explorer.planning.hints import (  # noqa: E402
    _is_digit_tap,
    append_pin_submit as _append_pin_submit,
    count_digit_taps as _count_digit_taps,
    credential_routing_hint as _credential_routing_hint_fn,
    loop_breaker_hint as _loop_breaker_hint,
    pin_keypad_hint as _pin_keypad_hint,
    pin_submit_hint as _pin_submit_hint,
)


# PER-111: prompt template fetched from backend (/api/internal/system-
# prompts). Cache for 60s — admin edits propagate within a minute,
# which is fast enough for hot-reload and slow enough that thousands
# of LLM-calls during a single run don't all hammer the backend.
_PROMPT_CACHE_TTL_SEC = 60.0
_prompt_cache: dict[str, tuple[float, str]] = {}


async def _load_prompt(code: str, backend_url: str, worker_token: str) -> str | None:
    """Fetch a prompt template by code, with 60-second TTL cache.

    Returns the ``content`` string from the backend's
    ``/api/internal/system-prompts/{code}`` endpoint, or None when the
    backend is unreachable / the slot was never seeded. Callers
    decide whether to fall back to a baked-in default — for goal-decide
    we keep one in ``_GOAL_DECIDE_SYSTEM_FALLBACK`` below.
    """
    cached = _prompt_cache.get(code)
    if cached is not None and time.monotonic() - cached[0] < _PROMPT_CACHE_TTL_SEC:
        return cached[1]
    url = f"{backend_url.rstrip('/')}/api/internal/system-prompts/{code}"
    try:
        async with httpx.AsyncClient(timeout=5.0, trust_env=False) as client:
            resp = await client.get(
                url, headers={"Authorization": f"Bearer {worker_token}"}
            )
            if resp.status_code != 200:
                return None
            content = resp.json().get("content")
            if isinstance(content, str) and content:
                _prompt_cache[code] = (time.monotonic(), content)
                return content
            return None
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("Failed to load prompt %s: %s", code, exc)
        return None


# Fallbacks for when the backend has not been migrated yet (first boot
# after deploy) — match the migration seed text. Keep these in sync
# with alembic/versions/20260513_system_prompts.py.
# PER-111 v2: fallbacks the worker uses only when the backend's
# /api/internal/system-prompts endpoint is unreachable at boot. The
# canonical prompts live in the system_prompts table (migration
# 20260518_per111_v2); these are a degraded-mode safety net so the
# agent doesn't crash on a fresh install before migrations finish.
# Both fallback texts are *deliberately* minimal — they describe the
# new contract enough for the worker to keep working, but rely on the
# DB-stored prompt for the full ruleset.
_GOAL_DECIDE_SYSTEM_FALLBACK = (
    "Ты — автотестер мобильного приложения. Возвращай строго один "
    "JSON-объект по схеме (response_format уже включён). Поля: "
    "done, reason, action, action_args, element_id, element_label, "
    "value_source, value_literal, reasoning. action бери из списка "
    "доступных действий в user-сообщении. value_source: "
    "test_data.<ключ> если есть подходящие данные; goal_literal "
    "если значение указано буквально в цели; improvised если ни то "
    "ни другое; none если действие не требует ввода. element_id — "
    "идентификатор из списка элементов экрана."
)
_GOAL_DECIDE_USER_FALLBACK = (
    "Режим: {{mode}}\n"
    "Цель: {{goal}}\n"
    "Шаг: {{step_idx}} из {{max_steps}}\n"
    "Критерий успеха: {{success_criteria}}\n\n"
    "Текущий экран — элементы:\n{{elements_block}}\n\n"
    "Доступные действия:\n{{actions_block}}\n\n"
    "Доступные данные (test_data):\n{{test_data_block}}\n\n"
    "История действий:\n{{history_block}}"
)


def _render_template(template: str, values: dict[str, str]) -> str:
    """Substitute ``{{key}}`` / ``{{ key }}`` placeholders with values.

    Unknown placeholders stay verbatim — easier to spot a missing key
    in the prompt output than to silently drop content. We do NOT
    reuse ``_substitute_test_data`` because that one specifically
    walks the ``test_data.*`` namespace; here we want a generic
    "render this whole template" pass.
    """
    if not template or "{{" not in template:
        return template

    def _repl(match: "re.Match[str]") -> str:
        key = match.group(1).strip()
        v = values.get(key)
        return v if v is not None else match.group(0)

    return re.sub(r"\{\{\s*([\w.]+)\s*\}\}", _repl, template)


# How many times to refresh elements + retry the lookup before giving
# up on a step. Apps need a beat to settle after navigation, so the
# first miss is normal — by the third we're confident the element
# isn't on this screen.
_LOOKUP_RETRIES = 3
_LOOKUP_DELAY_SEC = 1.0

# Settle time between actions — long enough for navigation animations
# but short enough that 5-step scenarios don't take 30 seconds. Same
# constant LLMExplorationLoop uses for its own settle (SETTLE_DELAY).
_ACTION_SETTLE_SEC = 1.2


def _norm_kind(raw_kind: Any) -> str:
    """Normalize AX/UIKit element kinds (e.g. 'AXButton' -> 'button')."""
    low = str(raw_kind or "").strip().lower()
    if low.startswith("ax") and len(low) > 2:
        return low[2:]
    return low


def _substitute_test_data(text: str, test_data: dict[str, str]) -> str:
    """Replace ``{{test_data.KEY}}`` and ``{{KEY}}`` with values from
    ``test_data``. Same regex shape as llm_loop._substitute_test_data
    so the syntax is consistent across the worker. Unresolved keys
    are left as the literal placeholder — the caller logs them via
    the same path as the LLM-prompt substitution."""
    if not text or "{{" not in text:
        return text

    def _repl(match: "re.Match[str]") -> str:
        key = match.group(1).strip()
        return test_data.get(key, match.group(0))

    text = re.sub(r"\{\{\s*test_data\.(\w+)\s*\}\}", _repl, text)
    text = re.sub(r"\{\{\s*(\w+)\s*\}\}", _repl, text)
    return text


class ScenarioRunner:
    """Drives one scenario's steps to completion (or first hard error).

    ``controller`` must implement the AXe-controller interface used by
    the rest of the worker: ``tap_by_label``, ``tap_by_id``,
    ``set_text_in_field``, ``swipe``, ``go_back``, ``get_ui_elements``,
    ``take_screenshot``.

    ``event_callback`` is the same async sink LLMExplorationLoop uses;
    we emit ``{type: "scenario.step_*", scenario_id, step_idx, ...}``
    events so the backend can persist progress.
    """

    def __init__(
        self,
        controller,
        scenarios: list[dict[str, Any]],
        test_data: dict[str, str] | None = None,
        event_callback: Callable[[dict], Awaitable[None]] | None = None,
        # PER-86: scenarios referenced via sub_scenario nodes but not
        # executed as entry points. The runner mixes these into its
        # by-id lookup table for sub-call resolution but never runs
        # them at the top level.
        linked_scenarios: list[dict[str, Any]] | None = None,
        # PER-37: optional RAG hookup. When all three are provided AND
        # a step has both ``expected_result`` and the scenario has
        # ``rag_document_ids``, the runner cross-checks the observed
        # post-action screen against the spec. Mismatch → step_failed
        # with reason="spec_mismatch" + a defect callback fires.
        rag_base_url: str | None = None,
        rag_token: str | None = None,
        defect_callback: Callable[[dict], Awaitable[None]] | None = None,
        run_id: str | None = None,
        # PER-85: optional LLM client for semantic screen matching.
        # When provided AND a node carries ``screen_description``, the
        # runner asks the LLM whether the current screen matches the
        # description before executing the action. Without this client
        # ``screen_description`` is silently ignored — backwards-compat
        # with scenarios authored before the feature shipped.
        llm_client: Any | None = None,
        # PER-111 v2: workspace-enabled action dictionary, shipped by
        # backend in RunClaimResponse.actions. Each entry has code /
        # name / description / arguments_schema (JSON-schema for that
        # action's args). The runner feeds this to goal-node decode so
        # the LLM picks ``action`` from a real dictionary instead of a
        # hardcoded enum baked into the prompt. Empty list = degraded
        # mode (LLM gets no action constraints — workspace is broken,
        # operator needs to seed action types).
        actions: list[dict[str, Any]] | None = None,
        # PER-127: screen-stability tuning shipped by the backend per
        # workspace. ``settle_timeout_ms`` caps how long we wait for
        # the AXe tree to stop changing between actions;
        # ``settle_poll_ms`` is the polling cadence;
        # ``loading_indicator_keywords`` is the list of substrings
        # the worker scans element labels/values for to detect "still
        # loading" screens (e.g. "Секундочку, пожалуйста"). All
        # optional; defaults are conservative.
        settle_timeout_ms: int = 2500,
        settle_poll_ms: int = 200,
        loading_indicator_keywords: list[str] | None = None,
        # PER-131-lite: thinking-mode passport. Comes from the
        # backend's claim_next, sourced from the LLMModel row. When
        # ``supports_thinking`` is true the goal-decide call splits
        # into two passes (free-form reasoning, then constrained
        # JSON) so any model the operator plugs in — Gemma 4 today,
        # something else tomorrow — gets reasoning without code
        # changes. ``thinking_activation`` is the model-specific
        # token (Gemma: ``<|think|>``);
        # ``thinking_extract_regex`` peels the final answer out of
        # the reasoning-wrapped response (Gemma:
        # ``<channel\|>\n?(.*)``).
        supports_thinking: bool = False,
        thinking_activation: str | None = None,
        thinking_extract_regex: str | None = None,
        # PER-138: full capabilities. ``supports_json_schema`` controls
        # whether goal-decide sends ``response_format`` at all;
        # ``supports_multimodal_image`` decides whether to attach the
        # screenshot to chat calls. Defaults match the legacy
        # llama-server + Gemma 4 setup.
        supports_json_schema: bool = True,
        supports_multimodal_image: bool = True,
        # PER-145 L1: coordinate space the model emits for ``tap_at``.
        # ``points`` — raw screen points (Gemma family default).
        # ``normalized_1000`` — 0–1000 (Qwen2.5/3-VL convention).
        # ``pixels`` — raw pixels (Nemotron-style; scale down by
        # device retina factor).
        tap_at_coord_space: str = "points",
        # PER-163 retry: per-model screenshot resize ceiling. ``None``
        # = legacy logical-points behaviour (controller default).
        # Integer = pass to controller.take_screenshot(max_dim=N) so
        # vision-grounding models see near-native pixel detail.
        screenshot_max_dim: int | None = None,
        # PER-164: dedicated UI-grounder client. When the chat-LLM
        # emits ``tap_at`` with ``args.target_description`` (e.g.
        # "digit 8 on PIN keypad"), the dispatcher hands the
        # screenshot + description to this client instead of
        # trusting the chat-LLM's own (x, y) guess. ``None`` =
        # pre-PER-164 behaviour: always use the chat-LLM's coords.
        # The client itself silently falls back when no active
        # grounder is configured in the DB, so passing one here is
        # opt-in for the worker but transparent for the user.
        grounder: Any | None = None,
        # PER-164 followup: per-model sampling profile. Default
        # values match the LLMModel column defaults so legacy runs
        # without a passport keep the old behaviour (T=0.7 average).
        # NULL on top_k/min_p = omit from request (server picks).
        sampling_temperature: float = 0.7,
        sampling_top_p: float = 0.9,
        sampling_top_k: int | None = None,
        sampling_min_p: float | None = None,
        memory: Any | None = None,
        app_bundle_id: str | None = None,
        graph_recorder: Callable[..., Awaitable[None]] | None = None,
    ) -> None:
        self.controller = controller
        self._app_bundle_id = (app_bundle_id or "").strip() or None
        self.graph_recorder = graph_recorder
        self.scenarios = scenarios or []
        self.test_data = test_data or {}
        self.event_callback = event_callback
        self.rag_base_url = (rag_base_url or "").rstrip("/") or None
        self.rag_token = rag_token or ""
        self.defect_callback = defect_callback
        self.run_id = run_id
        self.llm_client = llm_client
        # PER-198: optional Context Identifier agent. Set externally by
        # the worker after construction (sr.context_agent = ...). When
        # present, each goal decision is preceded by a screen-type
        # classification; a PIN_entry verdict + >=4 digit taps in
        # history injects a hard «press submit now» rule into the
        # prompt — the behavioural fix the routing-only refactor
        # (PER-196) couldn't deliver. None → legacy behaviour.
        self.context_agent: Any | None = None
        # PER-204: last PIN-screen verdict from _context_pin_hint, read
        # by _goal_decide to stamp the decision so the submit-macro
        # fires in _run_goal_node. Defensive default before first classify.
        self._context_is_pin_last: bool = False
        # PER-200: Reflection agent — invoked when the loop-breaker
        # detects the agent is stuck, to produce a specific «try this
        # instead» recommendation. Set externally by the worker.
        self.reflection_agent: Any | None = None
        # Compact cross-goal memory of distinct screens & key controls visited
        # earlier in the same scenario session (structural_fp -> human summary).
        self._session_landmarks: dict[str, str] = {}
        # PER-203 Phase 4: when TA_BUS_MODE=1, the goal loop publishes
        # screen.captured and awaits ground.produced from the bus
        # runners instead of calling _goal_decide + per-action grounding
        # synchronously. Sync path stays the default (flag off). The
        # BusClient is lazy-created on first use.
        import os as _os
        _use_bus_raw = _os.environ.get("TA_USE_BUS", "").strip().lower()
        _bus_mode_raw = _os.environ.get("TA_BUS_MODE", "0").strip().lower()
        if not self.run_id or _use_bus_raw in ("0", "false", "no", "off"):
            self._bus_mode = False
        else:
            self._bus_mode = (
                _bus_mode_raw in ("1", "true", "yes", "on", "memory", "redis")
                or _use_bus_raw in ("1", "true", "yes", "on")
            )
        self._bus = None  # type: ignore[assignment]
        self._actions: list[dict[str, Any]] = list(actions or [])
        # PER-127 settle config. Sane defaults if the backend ships
        # nothing (legacy workspace pre-migration, or test fixtures).
        self._settle_timeout_ms: int = max(0, int(settle_timeout_ms or 5000))
        self._settle_poll_ms: int = max(50, int(settle_poll_ms or 500))
        self._loading_keywords: list[str] = list(loading_indicator_keywords or [])
        # PER-131-lite thinking config.
        self._supports_thinking: bool = bool(supports_thinking)
        self._thinking_activation: str = thinking_activation or ""
        self._thinking_extract_regex: str = thinking_extract_regex or ""
        # PER-138 transport capabilities.
        self._supports_json_schema: bool = bool(supports_json_schema)
        self._supports_multimodal_image: bool = bool(supports_multimodal_image)
        # PER-145 L1 / PER-164 coord-space normalization for tap_at.
        # ``points``           — raw screen logical points (Gemma family).
        # ``normalized_1000``  — 0–1000 (Qwen2.5/3-VL convention).
        # ``pixels``           — raw native-device pixels (Nemotron-style;
        #                       worker scales down by retina factor).
        # ``image_pixels``     — PER-164: pixels of the IMAGE that was
        #                       sent to the model (UI-TARS family). The
        #                       image was resized to ``screenshot_max_dim``
        #                       before sending, so coords must scale back
        #                       to phone logical points by
        #                       ``raw * screen_logical / image_dim``,
        #                       NOT by retina factor.
        allowed_spaces = {
            "points",
            "normalized_1000",
            "normalized_0_1000",
            "pixels",
            "image_pixels",
        }
        space = (tap_at_coord_space or "points").lower()
        if space == "normalized_0_1000":
            space = "normalized_1000"
        self._tap_at_coord_space: str = space if space in allowed_spaces else "points"
        # PER-163 retry: forward to controller.take_screenshot(max_dim=N).
        self._screenshot_max_dim: int | None = (
            int(screenshot_max_dim) if screenshot_max_dim else None
        )
        # PER-164: dedicated grounder client (None = pre-PER-164 behaviour).
        self._grounder = grounder
        # PER-164 followup: sampling profile threaded into every
        # _goal_decide LLM call.
        self._sampling_temperature: float = float(sampling_temperature)
        self._sampling_top_p: float = float(sampling_top_p)
        self._sampling_top_k: int | None = (
            int(sampling_top_k) if sampling_top_k is not None else None
        )
        self._sampling_min_p: float | None = (
            float(sampling_min_p) if sampling_min_p is not None else None
        )
        # PER-169: episodic memory layer.
        self._memory = memory
        # PER-85: cache (screen-fingerprint, description) → (matches, reason)
        # so each unique description is only verified once per visited
        # screen. Reset per scenario in _run_graph.
        self._screen_match_cache: dict[tuple[str, str], tuple[bool, str]] = {}
        # Cache scenario_id → rag_document_ids so each step doesn't
        # re-walk the scenarios list.
        self._docs_by_scenario: dict[str, list[str]] = {
            str(s.get("id")): [str(d) for d in (s.get("rag_document_ids") or [])]
            for s in self.scenarios
        }
        # Same lookup for the full scenario payload, keyed by id, used
        # by sub_scenario nodes to find the linked graph at runtime.
        # Includes BOTH entry-point scenarios and the linked-only
        # library so sub-calls can resolve either way.
        self._scenarios_by_id: dict[str, dict[str, Any]] = {
            str(s.get("id")): s for s in self.scenarios if s.get("id")
        }
        for s in linked_scenarios or []:
            sid = str(s.get("id") or "")
            if sid and sid not in self._scenarios_by_id:
                self._scenarios_by_id[sid] = s
        # Sub-scenario call stack — protects against direct or
        # transitive recursion (A links to B, B links back to A).
        self._sub_call_stack: list[str] = []
        # PER-83: rolling context fed to edge-condition evaluator. Lives
        # at instance scope so a decision node can read state from the
        # action that ran upstream of it. Reset between scenarios in
        # ``_run_graph``.
        self._cond_ctx: dict[str, Any] = {
            "test_data": dict(self.test_data),
            "last_action_result": None,
            "last_screen": None,
        }

    async def _take_screenshot_bytes(self) -> tuple[bytes, int, int]:
        """PER-164: capture screenshot + return (raw_bytes, width_px, height_px).

        ``controller.take_screenshot`` returns base64-encoded PNG
        (the chat-LLM wants it that way for image_url inlining).
        The grounder wants raw bytes so it can do its own encoding,
        AND when the grounder's coord_space is ``image_pixels``
        the dispatcher needs the actual image dimensions to scale
        UI-TARS-style "pixel of the input image" coordinates back
        to phone logical points. We decode once here and probe
        PIL for the dims — keeps that knowledge out of the
        grounder client.
        """
        import base64 as _b64
        import io as _io
        from PIL import Image as _Image
        b64 = await self.controller.take_screenshot(
            max_dim=self._screenshot_max_dim,
        )
        if not isinstance(b64, str):
            raise RuntimeError("take_screenshot returned non-string payload")
        raw = _b64.b64decode(b64)
        with _Image.open(_io.BytesIO(raw)) as img:
            w, h = img.width, img.height
        return raw, w, h

    async def run_all(self) -> dict[str, Any]:
        """Execute every scenario in order. Returns a summary dict so
        the caller can log "executed N steps across M scenarios"
        without rummaging through events."""
        completed = 0
        failed = 0
        for sc in self.scenarios:
            res = await self._run_one(sc)
            completed += res["completed"]
            failed += res["failed"]
        summary = {
            "scenarios": len(self.scenarios),
            "completed": completed,
            "failed": failed,
        }
        logger.info("[scenario] all scenarios done: %s", summary)
        return summary

    async def _run_one(self, scenario: dict[str, Any]) -> dict[str, int]:
        """PER-81 dispatcher. Picks the graph traversal when the
        scenario carries a v2 ``graph`` payload, otherwise falls back
        to the legacy linear walk over ``steps``."""
        sid = scenario.get("id", "?")
        title = scenario.get("title") or "(без названия)"

        graph = scenario.get("graph")
        if (
            isinstance(graph, dict)
            and isinstance(graph.get("nodes"), list)
            and isinstance(graph.get("edges"), list)
        ):
            return await self._run_graph(sid, title, graph)

        # Legacy linear path — kept around so an old worker config
        # without ``graph`` still works (and so freshly-flattened v2
        # scenarios from internal_runs.py keep running while we roll
        # out the graph traversal end-to-end).
        return await self._run_linear(sid, title, scenario.get("steps") or [])

    # ---------------------------------------------------------------- linear

    async def _run_linear(
        self, sid: str, title: str, steps: list[dict[str, Any]]
    ) -> dict[str, int]:
        await self._emit({
            "type": "scenario.started",
            "scenario_id": sid,
            "title": title,
            "total_steps": len(steps),
        })
        completed = 0
        failed = 0
        for idx, step in enumerate(steps):
            ok, reason = await self._run_step(sid, idx, step)
            if ok:
                completed += 1
            else:
                failed += 1
                logger.warning(
                    "[scenario] step %d/%d failed (%s) — continuing",
                    idx + 1, len(steps), reason,
                )
            # Settle between steps so the next lookup sees the new screen.
            await asyncio.sleep(_ACTION_SETTLE_SEC)
        await self._emit({
            "type": "scenario.finished",
            "scenario_id": sid,
            "completed_steps": completed,
            "failed_steps": failed,
            "total_steps": len(steps),
        })
        return {"completed": completed, "failed": failed}

    # ---------------------------------------------------------------- graph

    # Hard cap on total node visits per scenario, regardless of loops or
    # branching. A degenerate cycle with no exit would otherwise spin
    # the worker forever. PER-84 will let users tune per-loop iteration
    # limits; this top-level cap stays as a safety net.
    _MAX_NODE_VISITS = 200

    async def _run_graph(
        self, sid: str, title: str, graph: dict[str, Any]
    ) -> dict[str, int]:
        nodes_by_id: dict[str, dict[str, Any]] = {
            n["id"]: n
            for n in graph.get("nodes", [])
            if isinstance(n, dict) and isinstance(n.get("id"), str)
        }
        edges_from: dict[str, list[dict[str, Any]]] = {}
        for e in graph.get("edges", []):
            if isinstance(e, dict) and isinstance(e.get("source"), str):
                edges_from.setdefault(e["source"], []).append(e)

        action_count = sum(
            1 for n in nodes_by_id.values() if n.get("type") == "action"
        )
        # PER-83: reset rolling context per scenario so a previous
        # scenario's last_screen doesn't leak into this one's branches.
        # Sub-scenario calls preserve the parent's last_action_result
        # / last_screen on the way IN by snapshotting them; this is the
        # default reset for top-level entry.
        self._cond_ctx = {
            "test_data": dict(self.test_data),
            "last_action_result": None,
            "last_screen": None,
        }
        await self._emit({
            "type": "scenario.started",
            "scenario_id": sid,
            "title": title,
            # ``total_steps`` stays the field name the UI already binds
            # to. For graphs it's the count of action nodes (upper
            # bound — branching may execute fewer).
            "total_steps": action_count,
        })

        # Find start node. We accept any node with type=start; if there
        # are several (the schema validator should have caught this on
        # save) we pick the first.
        start_id = next(
            (nid for nid, n in nodes_by_id.items() if n.get("type") == "start"),
            None,
        )
        if start_id is None:
            await self._emit({
                "type": "scenario.step_failed",
                "scenario_id": sid,
                "reason": "no_start_node",
            })
            await self._emit({
                "type": "scenario.finished",
                "scenario_id": sid,
                "completed_steps": 0,
                "failed_steps": 1,
                "total_steps": action_count,
            })
            return {"completed": 0, "failed": 1}

        completed = 0
        failed = 0
        # action_idx assigns a stable monotonic 0..N-1 to action node
        # executions so the existing UI (which still keys on step_idx)
        # keeps lining up timeline rows. node_id is also propagated so
        # PER-82's UI can highlight the live node.
        action_idx = 0
        # Per-node loop-edge visit counter. When traversal crosses an
        # edge with ``data.loop = True`` (or ``data.max_iterations``
        # set), we increment this map keyed by the edge's target and
        # cap the count using the resolved max_iterations (edge first,
        # node second — see the resolution block ~line 520). The
        # counter never spins to ``_MAX_NODE_VISITS`` for a properly
        # configured loop edge; that ceiling is the safety net for
        # cycles WITHOUT a loop-edge cap.
        loop_visits: dict[str, int] = {}

        current = start_id
        visits = 0
        while current is not None and visits < self._MAX_NODE_VISITS:
            visits += 1
            node = nodes_by_id.get(current)
            if node is None:
                await self._emit({
                    "type": "scenario.step_failed",
                    "scenario_id": sid,
                    "node_id": current,
                    "reason": "node_id_not_found",
                })
                failed += 1
                break

            ntype = node.get("type")
            if ntype == "end":
                break

            if ntype == "action":
                step = node.get("data") or {}
                ok, reason = await self._run_step(sid, action_idx, step, node_id=current)
                if ok:
                    completed += 1
                else:
                    failed += 1
                    logger.warning(
                        "[scenario] action %s failed (%s) — continuing",
                        current, reason,
                    )
                # PER-83: feed the action's outcome into the rolling
                # context so a downstream decision can branch on it.
                self._cond_ctx["last_action_result"] = {
                    "ok": ok,
                    "reason": reason,
                    "action": (step.get("action") or "tap").lower(),
                    "element_label": step.get("element_label") or "",
                }
                action_idx += 1
                await asyncio.sleep(_ACTION_SETTLE_SEC)
            elif ntype in ("start", "decision", "loop_back", "group"):
                # Decision nodes don't *do* anything by themselves —
                # the branching happens on outgoing edges via
                # _pick_edge below. start, loop_back, and group are
                # no-ops at runtime (group is purely a UI affordance).
                pass
            elif ntype == "wait":
                # PER-85 (cheap): honor a ``ms`` field on wait nodes.
                ms = (node.get("data") or {}).get("ms")
                try:
                    seconds = max(0.0, float(ms or 0) / 1000.0)
                except (TypeError, ValueError):
                    seconds = 0.0
                if seconds > 0:
                    await asyncio.sleep(seconds)
            elif ntype == "screen_check":
                # PER-85: dedicated assertion node. Mandatory
                # ``screen_description`` — fail fast if missing rather
                # than silently passing the check.
                desc = ((node.get("data") or {}).get("screen_description") or "").strip()
                if not desc:
                    await self._emit({
                        "type": "scenario.step_failed",
                        "scenario_id": sid,
                        "node_id": current,
                        "reason": "screen_check_missing_description",
                    })
                    failed += 1
                    break
                ok, reason = await self._check_screen_with_retries(
                    desc, sid, current,
                )
                # Surface a step_completed/step_failed so the timeline
                # treats the check the same as an action would.
                self._cond_ctx["last_screen"] = {
                    "matches": ok,
                    "reason": reason,
                    "description": desc,
                }
                evt: dict[str, Any] = {
                    "type": "scenario.step_completed" if ok else "scenario.step_failed",
                    "scenario_id": sid,
                    "node_id": current,
                    "action": "screen_check",
                    "element_label": desc,
                    "reason": None if ok else f"screen_mismatch: {reason}",
                }
                await self._emit(evt)
                if ok:
                    completed += 1
                else:
                    failed += 1
                    # Match the runner's "keep going on soft failure"
                    # philosophy from action steps — the user can wire
                    # a decision node downstream if they want a hard stop.
            elif ntype == "goal":
                # PER-110: high-level NL instruction. The runner runs a
                # mini LLM-loop until the LLM declares the goal done
                # (or max_steps is exhausted). Behaves like a single
                # scenario step from the timeline's point of view —
                # one step_started, one step_completed/step_failed.
                step = node.get("data") or {}
                ok, reason = await self._run_goal_node(
                    sid, action_idx, step, node_id=current,
                )
                if ok:
                    completed += 1
                else:
                    failed += 1
                    next_edges = edges_from.get(current, [])
                    has_error_branch = bool(step.get("continue_on_failure")) or any(
                        (nodes_by_id.get(e.get("target")) or {}).get("type") == "decision"
                        or ((e.get("data") or {}).get("condition") or "").strip()
                        for e in next_edges
                    )
                    if not has_error_branch:
                        logger.warning(
                            "[scenario] prerequisite goal %s failed (%s) with no decision branch — stopping scenario",
                            current, reason,
                        )
                        break
                    logger.warning(
                        "[scenario] goal %s failed (%s) — continuing to conditional branch",
                        current, reason,
                    )
                self._cond_ctx["last_action_result"] = {
                    "ok": ok,
                    "reason": reason,
                    "action": "goal",
                    "element_label": (step.get("description") or "")[:80],
                }
                action_idx += 1
                await asyncio.sleep(_ACTION_SETTLE_SEC)
            elif ntype == "sub_scenario":
                target_id = ((node.get("data") or {}).get("linked_scenario_id") or "").strip()
                if not target_id:
                    await self._emit({
                        "type": "scenario.step_failed",
                        "scenario_id": sid,
                        "node_id": current,
                        "reason": "sub_scenario_link_missing",
                    })
                    failed += 1
                    break
                # Direct + transitive recursion guard. We don't want
                # A → B → A to spin until the global node-visit cap
                # kicks in — be loud about it instead.
                if target_id in self._sub_call_stack or target_id == sid:
                    await self._emit({
                        "type": "scenario.step_failed",
                        "scenario_id": sid,
                        "node_id": current,
                        "reason": f"sub_scenario_cycle: {' -> '.join(self._sub_call_stack + [sid, target_id])}",
                    })
                    failed += 1
                    break
                target = self._scenarios_by_id.get(target_id)
                if target is None:
                    await self._emit({
                        "type": "scenario.step_failed",
                        "scenario_id": sid,
                        "node_id": current,
                        "reason": f"sub_scenario_not_loaded: {target_id}",
                    })
                    failed += 1
                    break
                await self._emit({
                    "type": "scenario.sub_started",
                    "scenario_id": sid,
                    "node_id": current,
                    "sub_scenario_id": target_id,
                    "sub_scenario_title": target.get("title") or target_id,
                })
                # Run the linked scenario inline with full traversal.
                # _run_one will reset _cond_ctx; we snapshot the
                # parent's so condition data lives on after we return.
                ctx_snapshot = dict(self._cond_ctx)
                self._sub_call_stack.append(sid)
                try:
                    sub_summary = await self._run_one(target)
                finally:
                    self._sub_call_stack.pop()
                # Restore parent context + remember the sub's outcome
                # for downstream decisions to branch on.
                self._cond_ctx = ctx_snapshot
                self._cond_ctx["last_sub_scenario"] = {
                    "id": target_id,
                    "title": target.get("title"),
                    "completed": sub_summary.get("completed", 0),
                    "failed": sub_summary.get("failed", 0),
                }
                await self._emit({
                    "type": "scenario.sub_finished",
                    "scenario_id": sid,
                    "node_id": current,
                    "sub_scenario_id": target_id,
                    **sub_summary,
                })
                if sub_summary.get("failed", 0) > 0:
                    failed += 1
                else:
                    completed += 1
            else:
                # Unknown node type — should be impossible after
                # backend validation, but emit a diagnostic instead of
                # crashing the worker.
                await self._emit({
                    "type": "scenario.node_skipped",
                    "scenario_id": sid,
                    "node_id": current,
                    "node_type": ntype,
                    "reason": "unknown_node_type",
                })

            outgoing = edges_from.get(current, [])
            if not outgoing:
                # Nowhere to go and we're not at end → dangling.
                await self._emit({
                    "type": "scenario.step_failed",
                    "scenario_id": sid,
                    "node_id": current,
                    "reason": "dangling_node_no_outgoing_edge",
                })
                failed += 1
                break

            # PER-83: condition-aware edge picking.
            #
            # An edge with an empty / missing condition is the
            # ``default`` branch — used when no other edge matches and
            # also as the only sensible pick on plain action → action
            # transitions where authoring conditions makes no sense.
            #
            # Walk outgoing in order; first edge with a truthy
            # condition wins. If every edge has a condition and none
            # matches, we fall back to the first edge without one. If
            # there is no default either → step_failed with the list
            # of conditions tried so the user can debug.
            picked = await self._pick_edge(outgoing, sid, current)
            if picked is None:
                # ``_pick_edge`` already emitted the diagnostic event.
                failed += 1
                break
            next_id = picked.get("target") if isinstance(picked, dict) else None

            # PER-84: per-loop iteration guard. Three places provide
            # the cap, in order of precedence:
            #   1. ``data.max_iterations`` on the back-edge itself
            #   2. ``data.max_iterations`` on the target loop_back node
            #   3. default 10
            # Crossing the loop edge ``max_iterations`` times in a row
            # without finding an exit emits a ``scenario.loop_exceeded``
            # event and stops the scenario.
            if isinstance(picked, dict) and (picked.get("data") or {}).get("loop"):
                edge_cap = (picked.get("data") or {}).get("max_iterations")
                target_node = nodes_by_id.get(next_id or "")
                node_cap = (
                    (target_node.get("data") or {}).get("max_iterations")
                    if target_node
                    else None
                )
                cap = (
                    edge_cap if isinstance(edge_cap, int) and edge_cap > 0
                    else node_cap if isinstance(node_cap, int) and node_cap > 0
                    else 10
                )
                loop_visits[next_id or ""] = loop_visits.get(next_id or "", 0) + 1
                if loop_visits[next_id or ""] > cap:
                    await self._emit({
                        "type": "scenario.loop_exceeded",
                        "scenario_id": sid,
                        "node_id": next_id,
                        "max_iterations": cap,
                        "reason": "loop_iteration_limit",
                    })
                    failed += 1
                    break

            current = next_id

        if visits >= self._MAX_NODE_VISITS:
            await self._emit({
                "type": "scenario.step_failed",
                "scenario_id": sid,
                "reason": f"max_node_visits ({self._MAX_NODE_VISITS}) exceeded",
            })
            failed += 1

        await self._emit({
            "type": "scenario.finished",
            "scenario_id": sid,
            "completed_steps": completed,
            "failed_steps": failed,
            "total_steps": action_count,
        })
        return {"completed": completed, "failed": failed}

    async def _pick_edge(
        self,
        outgoing: list[dict[str, Any]],
        sid: str,
        from_node: str,
    ) -> dict[str, Any] | None:
        """Choose the next edge to traverse from a node with multiple
        out-edges (PER-83).

        Algorithm:
          1. Walk outgoing in array order; first edge with a non-empty
             condition that evaluates truthy wins.
          2. Failing that, fall back to the first edge with no
             condition at all (the "default" branch).
          3. If neither yields a winner, emit a diagnostic
             ``step_failed`` event with the list of conditions tried
             and return None — caller stops the scenario.
        """
        default_edge: dict[str, Any] | None = None
        tried: list[str] = []
        for edge in outgoing:
            if not isinstance(edge, dict):
                continue
            data = edge.get("data") or {}
            cond = (data.get("condition") or "").strip()
            if not cond:
                if default_edge is None:
                    default_edge = edge
                continue
            try:
                ok = eval_expr(cond, self._cond_ctx)
            except ExprError as exc:
                # Bad expressions don't kill the scenario — log,
                # remember as tried, and keep walking. If every other
                # edge also fails to match we'll fall through to the
                # default (or step_failed below).
                logger.warning(
                    "[scenario] bad condition on edge from %s: %r — %s",
                    from_node, cond, exc,
                )
                tried.append(f"{cond!r} (parse error: {exc})")
                continue
            tried.append(f"{cond!r} → {ok}")
            if ok:
                return edge
        if default_edge is not None:
            return default_edge
        # No condition matched and there's no default — emit a
        # diagnostic event so the user can see WHICH conditions ran
        # before the run summary.
        await self._emit({
            "type": "scenario.step_failed",
            "scenario_id": sid,
            "node_id": from_node,
            "reason": "no_branch_matched",
            "tried": tried,
        })
        return None

    async def _run_step(
        self,
        scenario_id: str,
        step_idx: int,
        step: dict[str, Any],
        node_id: str | None = None,
    ) -> tuple[bool, str | None]:
        action = (step.get("action") or "tap").lower()
        label = step.get("element_label") or ""
        value = _substitute_test_data(step.get("value") or "", self.test_data)
        expected = (step.get("expected_result") or "").strip()
        started_evt: dict[str, Any] = {
            "type": "scenario.step_started",
            "scenario_id": scenario_id,
            "step_idx": step_idx,
            "action": action,
            "element_label": label,
        }
        if node_id is not None:
            # PER-81: the visual editor wants to highlight the live
            # node — propagate the id when we're walking a graph.
            started_evt["node_id"] = node_id
        await self._emit(started_evt)

        # PER-85: optional pre-flight screen check. When the action
        # node has a ``screen_description``, ask the LLM to confirm
        # we're on the expected screen before we tap. Three retries
        # absorb async navigation; final mismatch fails the step
        # cleanly with the LLM's own reason in the log.
        screen_desc = (step.get("screen_description") or "").strip()
        if screen_desc:
            ok, reason = await self._check_screen_with_retries(
                screen_desc, scenario_id, node_id,
            )
            if not ok:
                fail_evt: dict[str, Any] = {
                    "type": "scenario.step_failed",
                    "scenario_id": scenario_id,
                    "step_idx": step_idx,
                    "action": action,
                    "element_label": label,
                    "reason": f"screen_mismatch: {reason}",
                }
                if node_id is not None:
                    fail_evt["node_id"] = node_id
                await self._emit(fail_evt)
                return False, f"screen_mismatch: {reason}"

        _before_step_els: list[dict] | None = None
        _before_step_shot: str | None = None
        if self.graph_recorder is not None:
            try:
                _before_step_els = await asyncio.wait_for(self.controller.get_ui_elements(), timeout=8)
            except Exception:
                _before_step_els = None
            _ts_fn = getattr(self.controller, "take_screenshot", None)
            if callable(_ts_fn):
                try:
                    _before_step_shot = await asyncio.wait_for(_ts_fn(), timeout=6)
                except Exception:
                    _before_step_shot = None

        try:
            ok, reason = await self._dispatch(action, label, value)
        except Exception as exc:
            logger.exception("[scenario] step crashed")
            ok, reason = False, f"crash: {exc}"

        if ok and self.graph_recorder is not None:
            try:
                _after_els, _ = await self._wait_for_screen_stable()
                _ts_fn = getattr(self.controller, "take_screenshot", None)
                _after_shot = await asyncio.wait_for(_ts_fn(), timeout=6) if callable(_ts_fn) else None
                _raw_val_key = (step.get("value") or "").lower()
                _safe_val = (
                    "••••"
                    if value and any(k in _raw_val_key for k in ("password", "pin", "sms", "secret", "код", "пароль"))
                    else (value or None)
                )
                await self.graph_recorder(
                    before_elements=_before_step_els,
                    before_screenshot_b64=_before_step_shot,
                    action_name=action,
                    target_label=label,
                    target_test_id=None,
                    target_frame=None,
                    input_value=_safe_val,
                    after_elements=_after_els,
                    after_screenshot_b64=_after_shot,
                    reasoning=f"Шаг сценария: {action} «{label or '—'}»",
                )
            except Exception:
                logger.debug("[scenario] graph_recorder failed on linear step", exc_info=True)

        # PER-37: spec verification. Only runs when the action itself
        # succeeded — a tap on a missing button shouldn't ALSO get a
        # spec_mismatch defect on top. Requires expected_result on
        # the step + rag_document_ids on the scenario + RAG endpoint
        # configured. Failure here downgrades ok to False with a
        # specific reason and emits a P1 spec_mismatch defect.
        rag_verdict: dict | None = None
        if ok and expected and self.rag_base_url and self._docs_by_scenario.get(scenario_id):
            rag_verdict = await self._verify_expected_against_rag(
                expected=expected,
                step_label=label,
                step_value=value,
                document_ids=self._docs_by_scenario[scenario_id],
            )
            if rag_verdict is not None and not rag_verdict.get("matched", True):
                ok = False
                reason = "spec_mismatch"
                # Best-effort defect: don't kill the step if the
                # callback raises (e.g. backend down).
                try:
                    if self.defect_callback and self.run_id:
                        # PER-120: defects now reference priority +
                        # severity rows by ``code``. Spec mismatches
                        # default to high / critical — the LLM
                        # confirmed the screen disagrees with the
                        # written specification, which is by definition
                        # a regression.
                        await self.defect_callback({
                            "run_id": self.run_id,
                            "step_idx": step_idx,
                            "screen_name": (step.get("screen_name") or "")[:500] or None,
                            "priority_code": "high",
                            "severity_code": "critical",
                            "kind": "spec_mismatch",
                            "title": f"Несоответствие спеке на шаге {step_idx + 1}",
                            "description": (
                                f"Ожидалось: «{expected}».\n"
                                f"Найденный фрагмент спеки: «{rag_verdict.get('snippet') or '—'}».\n"
                                f"Score: {rag_verdict.get('score', 0):.2f}."
                            ),
                            "llm_analysis_json": rag_verdict,
                        })
                except Exception:
                    logger.exception("[scenario] defect callback failed")

        evt: dict[str, Any] = {
            "type": "scenario.step_completed" if ok else "scenario.step_failed",
            "scenario_id": scenario_id,
            "step_idx": step_idx,
            "action": action,
            "element_label": label,
            "reason": reason,
        }
        if node_id is not None:
            evt["node_id"] = node_id
        if rag_verdict is not None:
            evt["rag_verdict"] = rag_verdict
        await self._emit(evt)
        return ok, reason

    async def _verify_expected_against_rag(
        self,
        *,
        expected: str,
        step_label: str,
        step_value: str,
        document_ids: list[str],
    ) -> dict | None:
        """Ask the workspace's RAG corpus whether ``expected`` matches
        the spec. Returns the structured verdict (same shape as PER-36
        Edge.rag_verdict_json) or None on transport failure.

        Threshold mirror PER-36: matched=True when distance < 0.7
        (i.e. score > 0.3). Tighter than the visual ✓/⚠/✗ split
        because spec verification is harsher — partial matches
        shouldn't pass."""
        import httpx
        # Compose a query that gives the embedder both the user
        # expectation and the action that produced it. The action
        # context narrows search to the right section of the spec.
        query = (
            f"Expected behaviour after action '{step_label or 'step'}'"
            + (f" with value '{step_value}'" if step_value else "")
            + f": {expected}"
        )
        # PER-106 #4: always include the run_id so the backend can
        # narrow to the run's workspace when ``document_ids`` is empty.
        # Without this fallback the worker would search every tenant's
        # corpus and match the wrong document.
        payload = {
            "query": query,
            "top_k": 3,
            "document_ids": document_ids,
            "run_id": self.run_id,
        }
        try:
            # Use the internal RAG endpoint (worker-token-protected)
            # rather than /api/admin/knowledge/query (admin-JWT only) —
            # otherwise we get 401 and silently skip every spec check.
            # trust_env=False mirrors BackendClient and bypasses macOS
            # system proxy on corporate dev macs (PER-51).
            async with httpx.AsyncClient(timeout=15.0, trust_env=False) as client:
                resp = await client.post(
                    f"{self.rag_base_url}/api/internal/runs/knowledge-query",
                    headers={"Authorization": f"Bearer {self.rag_token}"},
                    json=payload,
                )
                if resp.status_code != 200:
                    return None
                data = resp.json()
                matches = data.get("matches", [])
                if not matches:
                    return {
                        "matched": False, "score": 0.0,
                        "snippet": "", "document_id": None,
                        "document_title": None,
                    }
                top = matches[0]
                dist = float(top.get("distance", 1.0))
                return {
                    "matched": dist < 0.7,
                    "score": round(max(0.0, 1.0 - dist), 3),
                    "snippet": (top.get("text") or "")[:300],
                    "document_id": top.get("document_id"),
                    "document_title": top.get("document_title"),
                }
        except Exception as exc:
            logger.warning("[scenario] RAG verify failed: %s", exc)
            return None

    # ─────────────────────────────────────── PER-85: screen match

    # How many times to wait for the screen to settle before deciding
    # the LLM-rendered "no" is final. Async navigation animations and
    # loaders take a moment; without a retry the very first frame
    # after a tap loses the verdict.
    _SCREEN_MATCH_RETRIES = 3
    _SCREEN_MATCH_DELAY_SEC = 1.0

    async def _verify_screen(
        self,
        description: str,
        *,
        elements: list[dict] | None = None,
        goal_context: str | None = None,
    ) -> tuple[bool, str]:
        """Ask the LLM whether the current screen matches the user's
        free-form ``description``. Returns (matches, reason).

        Caches per (fingerprint, description) so a multi-step scenario
        on the same screen pays the LLM cost only once. ``reason`` is a
        short sentence the editor can surface in run logs.
        """
        if not self.llm_client:
            # Without an LLM we can't reason about descriptions. Treat
            # as match so legacy scenarios that filled in
            # ``screen_description`` still run.
            return True, "no LLM configured"

        if elements is None:
            try:
                elements = await asyncio.wait_for(
                    self.controller.get_ui_elements(), timeout=10
                )
            except (asyncio.TimeoutError, Exception) as exc:  # noqa: BLE001
                logger.warning("[scenario] get_ui_elements failed: %s", exc)
                return False, f"could not read screen ({exc})"

        fingerprint = screen_fingerprint(elements)
        cache_key = (fingerprint, f"{goal_context or ''}||{description}")
        cached = self._screen_match_cache.get(cache_key)
        if cached is not None:
            return cached

        elements_block_clean, _ = build_elements_block(elements)
        prompt_lines = ["Текущий экран (элементы):", elements_block_clean, ""]
        if goal_context:
            prompt_lines.append(f'Выполняемая цель шага: "{goal_context}"')
        prompt_lines.append(f'Ожидаемый результат: "{description}"')
        prompt_lines.append(
            "Выполнен ли «Ожидаемый результат» на текущем экране?\n"
            "Правила:\n"
            '- Ответь "yes" ТОЛЬКО если описанное в «Ожидаемый результат» УЖЕ открыто/достигнуто на текущем экране.\n'
            '- ВАЖНО (авторизация / запуск из слепка сессии): если цель шага — авторизация/вход, а «Ожидаемый результат» — увидеть имя пользователя или личный кабинет, '
            'и на текущем экране УЖЕ открыт авторизованный кабинет (видно имя пользователя даже на кнопке профиля вроде «Иван, профиль» или «Иван Иванов», счета или нижние вкладки «Главный» / «Платежи», без формы логина) — '
            'сразу ответь "yes" (повторно искать форму входа не требуется!).\n'
            "- ВАЖНО (открытие экрана): если «Ожидаемый результат» требует ТОЛЬКО навигационного ОТКРЫТИЯ экрана или раздела без совершения операции (например, «Открылся экран перевода между своими счетами»), "
            'то как только заголовок `[Heading]` этого экрана и его поля уже отображаются на экране — ответь "yes" (даже если в поле суммы пока стоит `0 ₽` и поля ещё не заполнены!). '
            'Отвечай "no" только если мы всё ещё на предыдущем экране меню, где название целевого раздела видно лишь на кнопке `[Button]` перехода в этот раздел.\n'
            "- КРИТИЧЕСКИ ВАЖНО (выполнение / отправка / инициирование операции): если «Ожидаемый результат» содержит глаголы или существительные совершённого действия "
            "(например, «перевод выполнен», «перевод инициирован / отправлен / подтверждён», «сумма переведена», «суммы на счетах изменились», «объект создан / сохранён») — "
            'пустая или ещё не отправленная форма ввода (экран «Между счетами» с полями выбора счёта или суммой `0 ₽` / до нажатия «Перевести») КАТЕГОРИЧЕСКИ НЕ подходит (обязательно отвечай "no"!). '
            'Отвечай "yes" ТОЛЬКО когда виден экран подтверждения успешной операции (чек / «Перевод выполнен») либо реально изменившиеся балансы счетов!\n'
            '- Ответь "no", если мы всё ещё на предыдущем/промежуточном шаге и «Ожидаемый результат» пока не наступил.\n'
            'Формат ответа строго: первая строка "yes" или "no", вторая строка — одно короткое предложение-объяснение на русском.'
        )
        user_prompt = "\n".join(prompt_lines)
        system_prompt = (
            "Ты проверяешь для автотеста, соответствует ли текущий экран ожидаемому результату шага. "
            "Оценивай объективно по списку элементов экрана, без лишнего скептицизма. Отвечай кратко."
        )

        try:
            resp = await self.llm_client.chat(
                system=system_prompt, user=user_prompt, max_tokens=80
            )
        except Exception as exc:
            logger.warning("[scenario] LLM screen-match failed: %s", exc)
            return False, f"LLM error: {exc}"

        if not resp:
            return False, "LLM returned no response"

        # Parse: first non-empty line is the verdict, rest is the reason.
        parts = [line.strip() for line in resp.strip().splitlines() if line.strip()]
        if not parts:
            return False, "empty LLM response"
        verdict_raw = parts[0].lower().rstrip(".:")
        matches = verdict_raw.startswith("yes") or verdict_raw.startswith("да")
        reason = " ".join(parts[1:])[:200] or parts[0][:200]
        logger.info(
            "[verify_screen] matches=%s expected=%r reason=%r",
            matches,
            description[:70],
            reason[:140],
        )
        result = (matches, reason)
        self._screen_match_cache[cache_key] = result
        return result

    async def _quick_ax_snapshot(self) -> list[dict] | None:
        """One-shot AXe poll without settle / retries — used between
        batch items to cheaply detect that the screen drifted from the
        one the LLM planned the batch on.

        Returns the element list, or None on failure. Bounded at 3s
        so a slow AXe doesn't blow up batch dispatch latency more than
        a single tap would. PER-170 retry (Codex QA #2)."""
        try:
            return await asyncio.wait_for(
                self.controller.get_ui_elements(), timeout=3
            )
        except (asyncio.TimeoutError, Exception):  # noqa: BLE001
            return None

    async def _wait_for_screen_stable(
        self,
    ) -> tuple[list[dict], bool]:
        """Poll AXe until two consecutive snapshots have the same
        fingerprint AND no loading-indicator keywords are visible.

        Returns ``(elements, stable)``:
          * ``elements`` — the last snapshot we read, even on timeout
            (so callers can proceed best-effort).
          * ``stable`` — True when convergence was actually reached
            within ``settle_timeout_ms``; False on timeout. The caller
            can pass this to the LLM as a hint ("экран ещё грузится").

        PER-127: instead of a flat ``asyncio.sleep`` between actions,
        the runner uses this to wait for the app to settle — typing
        animations, lazy navigation, network round-trips. If the
        workspace's ``loading_indicator_keywords`` are configured, an
        explicit spinner/«Секундочку, пожалуйста» on the screen
        defeats convergence even when fingerprints match (a frozen
        spinner is the *same* AXe tree across two polls).
        """
        timeout_ms = self._settle_timeout_ms
        poll_ms = self._settle_poll_ms
        if timeout_ms <= 0:
            # Feature disabled per workspace — just grab one frame and
            # return. Useful for super-fast sandboxes where any wait
            # is wasted.
            try:
                elements = await asyncio.wait_for(
                    self.controller.get_ui_elements(), timeout=10
                )
            except (asyncio.TimeoutError, Exception):  # noqa: BLE001
                elements = []
            return elements, True

        last_fingerprint: str | None = None
        elements: list[dict] = []
        deadline = asyncio.get_event_loop().time() + (timeout_ms / 1000.0)
        # We need at least two polls separated by poll_ms to declare
        # stability; loop budget is timeout_ms / poll_ms iterations.
        iterations = max(2, int(timeout_ms / poll_ms))
        dismissed_alerts = 0
        from inspect import signature as _get_ui_sig
        try:
            _ui_params = _get_ui_sig(self.controller.get_ui_elements).parameters
            _accepts_web = "web" in _ui_params
            _accepts_reuse = "reuse" in _ui_params
        except (TypeError, ValueError):
            _accepts_web = False
            _accepts_reuse = False

        async def _upgrade_to_web() -> list[dict]:
            if _accepts_web and _accepts_reuse:
                return await asyncio.wait_for(
                    self.controller.get_ui_elements(reuse=True, web=True), timeout=10
                )
            return await asyncio.wait_for(
                self.controller.get_ui_elements(web=True), timeout=10
            )

        for _ in range(iterations + 4):
            try:
                elements = await asyncio.wait_for(
                    self.controller.get_ui_elements(web=False)
                    if _accepts_web
                    else self.controller.get_ui_elements(),
                    timeout=10,
                )
            except (asyncio.TimeoutError, Exception) as exc:  # noqa: BLE001
                logger.warning("[settle] get_ui_elements failed: %s", exc)
                if asyncio.get_event_loop().time() >= deadline:
                    return elements, False
                await asyncio.sleep(poll_ms / 1000.0)
                continue
            if dismissed_alerts < 4 and await dismiss_system_alert_once(self.controller, elements):
                dismissed_alerts += 1
                last_fingerprint = None
                deadline = max(deadline, asyncio.get_event_loop().time() + 3.0)
                await asyncio.sleep(1.2)
                continue
            fp = screen_fingerprint(elements)
            loading = has_loading_indicator(elements, self._loading_keywords)
            if last_fingerprint == fp and not loading:
                if _accepts_web:
                    try:
                        elements = await _upgrade_to_web()
                    except (asyncio.TimeoutError, Exception):
                        pass
                    # If the screen is an empty navigation shell (only 'backButton' / 'Назад'
                    # and zero other interactive controls), give the embedded WebView / async
                    # network page up to ~5s to populate its DOM before handing a blank shell to LLM.
                    def _is_bare_back_shell(els: list[dict]) -> bool:
                        if not els:
                            return False
                        non_back_ctrl = 0
                        has_back = False
                        for _el in els:
                            if not isinstance(_el, dict) or _el.get("obscured"):
                                continue
                            _k = _norm_kind(_el.get("kind") or _el.get("type"))
                            _id = str(_el.get("id") or _el.get("test_id") or "").lower()
                            _lb = str(_el.get("label") or "").strip().lower()
                            if _k in ("textfield", "securetextfield", "textview", "searchfield", "radiobutton", "tab", "cell", "switch", "checkbox"):
                                non_back_ctrl += 1
                            elif _k == "button":
                                if "back" in _id or _lb in ("назад", "back"):
                                    has_back = True
                                else:
                                    non_back_ctrl += 1
                        return has_back and non_back_ctrl == 0

                    if _is_bare_back_shell(elements):
                        from explorer import web_content as _wc
                        for _w_try in range(6):
                            await asyncio.sleep(0.85)
                            try:
                                _wc.forget(getattr(self.controller, "_udid", ""))
                                elements = await asyncio.wait_for(
                                    self.controller.get_ui_elements(web=True), timeout=10
                                )
                            except (asyncio.TimeoutError, Exception):
                                break
                            if not _is_bare_back_shell(elements):
                                break
                return elements, True
            last_fingerprint = fp
            if asyncio.get_event_loop().time() >= deadline:
                if _accepts_web:
                    try:
                        elements = await _upgrade_to_web()
                    except (asyncio.TimeoutError, Exception):
                        pass
                return elements, False
            await asyncio.sleep(poll_ms / 1000.0)
        if _accepts_web:
            try:
                elements = await _upgrade_to_web()
            except (asyncio.TimeoutError, Exception):
                pass
        return elements, False

    async def _check_screen_with_retries(
        self, description: str, sid: str, node_id: str | None
    ) -> tuple[bool, str]:
        """Wrap ``_verify_screen`` with the retry policy: try N times
        with a delay so navigation animations and loaders get a chance
        to finish before we decide the screen is wrong."""
        last_reason = ""
        for attempt in range(self._SCREEN_MATCH_RETRIES):
            ok, reason = await self._verify_screen(description)
            last_reason = reason
            if ok:
                return True, reason
            if attempt < self._SCREEN_MATCH_RETRIES - 1:
                await asyncio.sleep(self._SCREEN_MATCH_DELAY_SEC)
        # Final mismatch — emit a diagnostic event so it shows in the
        # timeline alongside the failure.
        await self._emit({
            "type": "scenario.screen_mismatch",
            "scenario_id": sid,
            "node_id": node_id,
            "description": description,
            "reason": last_reason,
        })
        return False, last_reason

    def _record_session_landmark(self, structural_fp: str, elements: list[dict[str, Any]]) -> None:
        """Record a compact summary of the current screen's title and top controls for cross-goal planning."""
        if not structural_fp or not elements:
            return
        title = ""
        priority_labels: list[str] = []
        regular_labels: list[str] = []
        seen_lbls: set[str] = set()
        _HIGH_SIGNAL_KW = (
            "нов", "открыт", "созда", "добав", "оформ", "все мои",
            "продукт", "счёт", "счет", "перевод", "платеж", "между",
            "главн",
        )
        for el in elements:
            if not isinstance(el, dict) or el.get("obscured"):
                continue
            kind = _norm_kind(el.get("type") or el.get("kind"))
            lbl = str(el.get("label") or "").strip()
            val = str(el.get("value") or "").strip()
            if not lbl:
                continue
            if not title and kind == "heading" and len(lbl) <= 50:
                title = lbl
            if not title and kind in ("radiobutton", "tab") and val == "1":
                title = lbl
            if kind in ("button", "radiobutton", "tab", "cell") and len(lbl) <= 56:
                norm = " ".join(lbl.split())
                if norm in seen_lbls:
                    continue
                seen_lbls.add(norm)
                fr = el.get("frame") or {}
                try:
                    ey = float((fr.get("y", 0) if isinstance(fr, dict) else 0) or 0)
                except (TypeError, ValueError):
                    ey = 0.0
                low = norm.lower()
                if kind in ("radiobutton", "tab") or any(k in low for k in _HIGH_SIGNAL_KW):
                    priority_labels.append(norm)
                elif -20.0 <= ey <= 920.0:
                    regular_labels.append(norm)
        key_labels = (priority_labels + regular_labels)[:20]
        if not key_labels and not title:
            return
        head = f"Экран «{title or 'Без заголовка'}»"
        summary = f"{head}: [{', '.join(key_labels)}]"
        if structural_fp in self._session_landmarks:
            self._session_landmarks[structural_fp] = summary
        else:
            if len(self._session_landmarks) >= 12:
                oldest = next(iter(self._session_landmarks))
                self._session_landmarks.pop(oldest, None)
            self._session_landmarks[structural_fp] = summary

    # ─────────────────────────────────────── PER-110: goal node loop

    # Default cap on inner LLM-loop iterations for a single goal node.
    # ~15 actions is enough for "login + navigate + fill one form".
    # Authors can override per-node via data.max_steps.
    _GOAL_DEFAULT_MAX_STEPS = 15

    async def _run_goal_node(
        self,
        scenario_id: str,
        step_idx: int,
        data: dict[str, Any],
        node_id: str | None = None,
    ) -> tuple[bool, str | None]:
        """Drive a 'goal' node — the LLM picks actions until it
        declares the task done or max_steps is exhausted.

        PER-111 contract:
            * The system + user prompts come from ``system_prompts.*``
              rows in the backend (loaded once per node via
              ``_load_prompt`` with TTL cache). Admin edits propagate
              within a minute, no redeploy.
            * The LLM does NOT return a raw ``value`` to type. Instead
              it picks ``value_source`` from a constrained enum
              (``test_data.<key>`` / ``goal_literal`` / ``improvised``
              / ``none``). The worker — not the model — substitutes
              real values via :func:`goal_schema.resolve_value`. This
              physically prevents fabricated phones / emails / etc.
            * ``improvised_memory`` lives for the lifetime of this
              goal: when the model invents a value for a label, the
              next visit to the same label reuses the same string.

        Emits one ``scenario.step_started`` then a
        ``scenario.step_completed`` or ``scenario.step_failed`` so the
        timeline treats the goal as a single high-level step. Inner
        actions emit ``scenario.goal_action`` events for the UI's
        verbose log view.
        """
        raw_goal_template = (data.get("description") or "").strip()
        description = _substitute_test_data(raw_goal_template, self.test_data)
        from explorer.planning.subgoals import (
            SubGoal,
            has_composite_or_conditional_clauses,
            plan_subgoals,
        )
        from explorer.semantic_cache import get_semantic_cache, normalize_goal_signature
        _use_sem_cache = bool(self._app_bundle_id)
        _sem_cache = get_semantic_cache()

        def _scoped_goal_sig(goal_tpl: str) -> str:
            scoped = f"{self._app_bundle_id}::{goal_tpl}" if self._app_bundle_id else goal_tpl
            return normalize_goal_signature(scoped, set(self.test_data.keys()))

        _goal_cache_sig = _scoped_goal_sig(raw_goal_template)
        expected = (data.get("expected_outcome") or "").strip()
        try:
            max_steps = int(data.get("max_steps") or self._GOAL_DEFAULT_MAX_STEPS)
        except (TypeError, ValueError):
            max_steps = self._GOAL_DEFAULT_MAX_STEPS
        max_steps = max(1, min(max_steps, 50))

        # PER-111 v2: empty description = explore mode (free wandering).
        # The label shown in the timeline still needs *something*, so
        # mark it explicitly instead of an empty string.
        started_evt: dict[str, Any] = {
            "type": "scenario.step_started",
            "scenario_id": scenario_id,
            "step_idx": step_idx,
            "action": "goal",
            "element_label": (description or "(explore)")[:200],
        }
        if node_id is not None:
            started_evt["node_id"] = node_id
        await self._emit(started_evt)

        if not self.llm_client:
            # Goals require an LLM by definition — no fallback that
            # makes sense without one. Fail loudly so the user sees
            # the misconfiguration in the timeline rather than a
            # silent skip.
            await self._emit({
                "type": "scenario.step_failed",
                "scenario_id": scenario_id,
                "step_idx": step_idx,
                "node_id": node_id,
                "action": "goal",
                "reason": "llm_client_unavailable",
            })
            return False, "llm_client_unavailable"

        # Load prompt templates from the DB once per goal — they don't
        # change between inner steps. ``self.rag_base_url`` doubles as
        # the worker's "backend URL" because the same param is used
        # for the knowledge-query endpoint; if either bit of glue is
        # missing we degrade to the baked-in fallback constants above.
        system_prompt = _GOAL_DECIDE_SYSTEM_FALLBACK
        user_template = _GOAL_DECIDE_USER_FALLBACK
        if self.rag_base_url and self.rag_token:
            sys_from_db = await _load_prompt(
                "goal_decide.system", self.rag_base_url, self.rag_token,
            )
            usr_from_db = await _load_prompt(
                "goal_decide.user", self.rag_base_url, self.rag_token,
            )
            if sys_from_db:
                system_prompt = sys_from_db
            if usr_from_db:
                user_template = usr_from_db

        # PER-111 v2: action dictionary shipped with the claim (in
        # config["actions"]). Empty list = no workspace-side dictionary
        # — schema falls back to a permissive ``action: string``, but
        # the worker logs a warning so the operator notices.
        actions_dict: list[dict] = list(self._actions or [])
        if not actions_dict:
            logger.warning(
                "[goal] no actions in run config — schema will be permissive"
            )
        # Pre-build per-goal blocks that don't depend on the screen.
        # actions_block is identical across inner steps; elements_block
        # is rebuilt each step from the live AXe snapshot.
        actions_block = build_actions_block(actions_dict)
        # PER-145 L1: append a per-model coord-space hint for tap_at so
        # the model knows what space to emit (x, y) in. Worker scales
        # back to AXe screen points before the actual tap — see
        # ``_dispatch`` tap_at branch. Without this hint a normalized-
        # 1000 model (Qwen2.5/3-VL) and a points model (Gemma) would
        # both look correct in the prompt but produce wildly different
        # tap targets.
        tap_at_hint = self._tap_at_hint_for_prompt()
        if tap_at_hint:
            actions_block = f"{actions_block}\n\n{tap_at_hint}"
        test_data_block = build_test_data_block(self.test_data)
        success_criteria = expected or "—"
        # PER-111 v2: mode comes from whether the goal has a description.
        # No description → explore (free wandering with no completion
        # criterion).
        mode = "scenario" if description else "explore"
        goal_text = description or "—"

        history: list[str] = []
        # PER-111 v2: improvised values are memoized by element_id so
        # re-visits of the same field reproduce the same value.
        improvised_memory: dict[str, str] = {}
        last_reason: str | None = None
        done = False
        # PER-111 v2: anti-loop guard, two patterns.
        #
        # `recent_attempts` (last 3): catches the "repeat the same
        # failing call N times" pattern. First live run caught Gemma 4
        # repeating the same failing input 15 times despite the FAIL
        # marker in history — the model rationalised "let me try
        # again" and burned the whole max_steps budget on one stuck
        # field. P3 in the prompt is advisory; this is structural.
        #
        # `oscillation_window` (last 6): catches the A,B,A,B pattern
        # — second live run had the model bouncing between "Войти"
        # and "Back" until max_steps ran out. Identical-failures
        # check doesn't fire because the tuples aren't identical;
        # but if the last 6 steps contain only 2 unique tuples we're
        # in a 3-cycle and won't escape.
        from collections import deque
        recent_attempts: deque[tuple[str, str | None, str, bool]] = deque(maxlen=3)
        oscillation_window: deque[tuple[str, str | None]] = deque(maxlen=6)
        # PER-128: fingerprint of the screen we last saw, used to mark
        # in history whether each action actually changed anything.
        # ``None`` until the first iteration completes.
        last_pre_fingerprint: str | None = None
        # PER-161: algorithmic quick wins (Fastbot2 / AutoDroid / LLMDroid).
        #
        # ``visited_actions[structural_fp]`` — set of (action, element_id)
        # already executed (and succeeded) on this logical screen. We
        # surface it in the user-prompt history block so the model
        # doesn't keep retrying the same dead-end on the same screen.
        # Keyed by *structural* fingerprint (label-free) so a balance
        # card with a different ₽ number is still recognised as the
        # same screen.
        #
        # ``plateau_window`` — last N structural fingerprints. If the
        # window contains 0 fingerprints we haven't seen before, the
        # goal is making no progress in screen-coverage terms and we
        # cut it short with ``coverage_plateau`` rather than burning
        # the rest of max_steps.
        #
        # ``seen_fingerprints`` — running set of every structural
        # fingerprint visited during this goal. Counted against the
        # plateau window.
        #
        # ``backtrack_stack`` — chronological list of structural
        # fingerprints visited in this goal. When the current screen
        # is fully explored (visited_actions covers every interactive
        # element id on it), we synthesize a ``back`` so the agent
        # leaves rather than spamming the LLM for "one more action".
        visited_actions: dict[str, set[tuple[str, str | None]]] = {}
        noop_elements_by_fp: dict[str, set[str]] = {}
        noop_scroll_fps: set[str] = set()
        scroll_count_by_fp: dict[str, int] = {}
        last_tap_target: tuple[str, str] | None = None
        last_tap_struct: tuple[str, str, bool] | None = None
        last_forward_transition: tuple[str, str, str] | None = None
        prev_structural_fp: str | None = None
        last_scroll_fp: str | None = None
        seen_fingerprints: set[str] = set()
        plateau_window: deque[str] = deque(maxlen=10)
        backtrack_stack: list[str] = []

        # PER-170: per-screen batch — each ``_goal_decide`` LLM call
        # returns a list of actions to dispatch on the current screen,
        # not a single decision. ``inner_step`` counts *dispatched
        # actions*, not LLM calls — so a batch of 4 (e.g. PIN 8520)
        # bumps it by 4 while costing only one Gemma 4 round-trip.
        # The outer while replaces the old fixed-range for-loop so we
        # can advance the counter from the inner batch loop too.
        inner_step = 0
        skipped_budget = 0
        empty_ax_streak = 0
        hang_relaunches = 0
        _outcome_pre_verified = False
        _pending_graph_tx: dict[str, Any] | None = None
        _goal_trace_candidates: list[tuple[str, list[dict[str, Any]]]] = []
        _last_step_from_cache: tuple[str, str] | None = None
        _last_subgoal_sig: str | None = None
        _subgoal_queue: deque[SubGoal] = deque()
        _subgoal_total = 0
        _subgoal_idx = 0
        _subgoal_checked_initial = False
        _subgoal_picker_rechecked = False
        _subgoal_replanned_on_stall = False
        _is_conditional_goal = has_composite_or_conditional_clauses(description)
        _premature_done_rejections = 0
        _verified_content_fps: set[str] = set()
        _carryover_settled: tuple[list[dict], bool] | None = None

        async def _advance_subgoal_or_finish(verdict_reason: str) -> bool:
            """Pop completed sub-goal. Returns True if more sub-goals remain."""
            nonlocal _subgoal_idx, _last_subgoal_sig, last_tap_target, last_tap_struct, last_forward_transition, prev_structural_fp, last_scroll_fp
            if not _subgoal_queue:
                return False
            finished_sg = _subgoal_queue.popleft()
            _last_subgoal_sig = _scoped_goal_sig(finished_sg.goal)
            if not _subgoal_queue:
                history.append(
                    f"(система) ✓ Финальная подцель {_subgoal_idx}/{_subgoal_total} "
                    f"«{finished_sg.title}» выполнена ({verdict_reason})"
                )
                return False
            prev_idx = _subgoal_idx
            _subgoal_idx += 1
            next_sg = _subgoal_queue[0]
            # Clear per-phase screen/action loop trackers so returning to hubs
            # (e.g. Главный -> Платежи -> Между счетами after creating an account)
            # is treated as fresh progress for the new sub-goal.
            plateau_window.clear()
            oscillation_window.clear()
            recent_attempts.clear()
            visited_actions.clear()
            noop_elements_by_fp.clear()
            noop_scroll_fps.clear()
            scroll_count_by_fp.clear()
            last_tap_target = None
            last_tap_struct = None
            last_forward_transition = None
            prev_structural_fp = None
            last_scroll_fp = None
            seen_fingerprints.clear()
            _verified_content_fps.clear()
            if _goal_trace_candidates:
                if _use_sem_cache:
                    _prev_sig = _scoped_goal_sig(finished_sg.goal)
                    await _sem_cache.commit_goal_trace(_prev_sig, list(_goal_trace_candidates))
                _goal_trace_candidates.clear()
            history.append(
                f"(система) ✓ Подцель {prev_idx}/{_subgoal_total} «{finished_sg.title}» "
                f"выполнена ({verdict_reason}). Переходим к подцели {_subgoal_idx}/{_subgoal_total}: "
                f"«{next_sg.title}» — {next_sg.goal}"
            )
            await self._emit({
                "type": "scenario.goal_action",
                "scenario_id": scenario_id,
                "step_idx": step_idx,
                "node_id": node_id,
                "inner_step": inner_step,
                "action": "subgoal_completed",
                "element_label": f"Подцель {prev_idx}/{_subgoal_total}: {finished_sg.title}"[:120],
                "value_source": "none",
                "reasoning": f"Далее ({_subgoal_idx}/{_subgoal_total}): {next_sg.title}"[:300],
            })
            return True
        # Signal from the inner per-item loop that the outer loop must
        # terminate (anti-loop break, max_steps hit, etc.). We can't
        # use plain ``break`` because it only exits the inner ``for``.
        outer_break = False
        while inner_step < max_steps:
            if _carryover_settled is not None:
                elements, stable = _carryover_settled
                _carryover_settled = None
            else:
                elements, stable = await self._wait_for_screen_stable()
            if not elements:
                empty_ax_streak += 1
                last_reason = "get_ui_elements failed (empty after settle)"
                if (
                    empty_ax_streak >= 2
                    and hang_relaunches < 2
                    and self._app_bundle_id
                    and hasattr(self.controller, "terminate_app")
                    and hasattr(self.controller, "launch_app")
                ):
                    hang_relaunches += 1
                    empty_ax_streak = 0
                    logger.warning(
                        "[goal] UI freeze / unresponsive AX tree detected for %s — relaunching app (%d/2)",
                        self._app_bundle_id,
                        hang_relaunches,
                    )
                    if self.event_callback is not None:
                        try:
                            await self.event_callback({
                                "type": "log",
                                "step_idx": 0,
                                "message": (
                                    f"⚠️ Обнаружено зависание главного потока приложения "
                                    f"({self._app_bundle_id}) — автоматически перезапускаем приложение…"
                                ),
                            })
                        except Exception:
                            pass
                    try:
                        await self.controller.terminate_app(self._app_bundle_id)
                        await asyncio.sleep(0.6)
                        await self.controller.launch_app(self._app_bundle_id)
                        await asyncio.sleep(3.0)
                    except Exception:
                        logger.exception("[goal] app relaunch after UI freeze failed")
                    continue
                if empty_ax_streak >= 4:
                    logger.error("[goal] AX tree remained unresponsive after retries; aborting goal")
                    break
                continue
            empty_ax_streak = 0
            if not stable:
                logger.warning(
                    "[goal] screen did not stabilise within %d ms at step %d; "
                    "proceeding anyway",
                    self._settle_timeout_ms, inner_step,
                )

            # PER-128: compare the current fingerprint against the
            # one we saw before the previous action BEFORE appending any
            # `(система)` settle warning to `history` so `history[-1]`
            # still points at the last dispatched action!
            current_fingerprint = screen_fingerprint(elements)
            if (
                last_pre_fingerprint is not None
                and current_fingerprint == last_pre_fingerprint
                and history
                and "[OK" in history[-1]
            ):
                history[-1] = history[-1].replace(
                    "[OK]", "[OK, но экран не изменился]"
                )
                if _goal_trace_candidates:
                    _goal_trace_candidates.pop()
                if last_tap_target is not None:
                    noop_elements_by_fp.setdefault(last_tap_target[0], set()).add(last_tap_target[1])
                if last_scroll_fp is not None:
                    noop_scroll_fps.add(last_scroll_fp)
                if _last_step_from_cache:
                    logger.info("[semantic-cache] cached decision did not change screen; invalidating %s", _last_step_from_cache[1][:12])
                    await _sem_cache.invalidate_goal_decision(_last_step_from_cache[0], _last_step_from_cache[1])
                    _last_step_from_cache = None
            if not stable:
                history.append(
                    "(система) экран ещё грузится — стоит дать ему время или "
                    "выбрать действие `wait`",
                )
            last_tap_target = None
            last_tap_struct = None
            last_forward_transition = None
            prev_structural_fp = None
            last_scroll_fp = None
            last_pre_fingerprint = current_fingerprint

            # PER-161: structural fingerprint (label-free) for
            # visited_actions / plateau / backtrack. Labels can carry
            # rolling counters (balance, timestamps, message count)
            # that bump screen_fingerprint without us really being on
            # a new screen — structural ignores those.
            structural_fp = screen_fingerprint_structural(elements)
            if (
                last_forward_transition is not None
                and prev_structural_fp == last_forward_transition[2]
                and structural_fp == last_forward_transition[0]
            ):
                _orig_fp, _orig_elem, _dest_fp = last_forward_transition
                noop_elements_by_fp.setdefault(_orig_fp, set()).add(_orig_elem)
                logger.info(
                    "[goal] dead-end backtrack %s -> %s -> %s: excluding %s on origin screen for current sub-goal",
                    _orig_fp[:12],
                    _dest_fp[:12],
                    structural_fp[:12],
                    _orig_elem,
                )
                last_forward_transition = None
            elif last_tap_struct is not None:
                _t_fp, _t_elem, _t_escape = last_tap_struct
                if structural_fp != _t_fp and not _t_escape:
                    last_forward_transition = (_t_fp, _t_elem, structural_fp)
                elif structural_fp != _t_fp:
                    last_forward_transition = None
            last_tap_struct = None
            prev_structural_fp = structural_fp
            self._record_session_landmark(structural_fp, elements)
            is_new_screen = structural_fp not in seen_fingerprints
            seen_fingerprints.add(structural_fp)
            # plateau_window records True for "a screen we'd never
            # seen before in this goal", False for revisits. When the
            # window is full and contains no True → no new screens
            # for ``window.maxlen`` steps → coverage plateau.
            plateau_window.append(structural_fp if is_new_screen else None)
            if not backtrack_stack or backtrack_stack[-1] != structural_fp:
                backtrack_stack.append(structural_fp)

            # Dynamic recovery sub-goal decomposition if the agent stalls for 4
            # consecutive steps on the same screens before the 10-step plateau abort.
            if (
                mode != "explore"
                and not _subgoal_queue
                and not _subgoal_replanned_on_stall
                and (_is_conditional_goal or len(description) >= 35)
                and len(plateau_window) >= 4
                and all(entry is None for entry in list(plateau_window)[-4:])
            ):
                _subgoal_replanned_on_stall = True
                _sgs, _sg_why = await plan_subgoals(
                    llm_client=self.llm_client,
                    parent_goal=description,
                    parent_expected_outcome=expected,
                    elements=elements,
                    stuck_history=history[-6:],
                    supports_json_schema=self._supports_json_schema,
                    known_app_screens=list(self._session_landmarks.values()),
                )
                if len(_sgs) >= 2:
                    _subgoal_queue.extend(_sgs)
                    _subgoal_total = len(_sgs)
                    _subgoal_idx = 1
                    max_steps = min(55, max(max_steps, inner_step + len(_sgs) * 14))
                    plateau_window.clear()
                    oscillation_window.clear()
                    recent_attempts.clear()
                    visited_actions.clear()
                    seen_fingerprints.clear()
                    seen_fingerprints.add(structural_fp)
                    plateau_window.append(structural_fp)
                    _titles = " → ".join(sg.title for sg in _sgs)
                    logger.info("[subgoals] stall recovery decomposed into %d sub-goals: %s", len(_sgs), _titles)
                    await self._emit({
                        "type": "scenario.goal_action",
                        "scenario_id": scenario_id,
                        "step_idx": step_idx,
                        "node_id": node_id,
                        "inner_step": inner_step,
                        "action": "subgoal_plan",
                        "element_label": f"Декомпозиция ({len(_sgs)} фазы): {_titles}"[:120],
                        "value_source": "none",
                        "reasoning": _sg_why[:300],
                    })

            # Plateau guard. Cheap, runs every step. The 10-step
            # window mirrors the LLMDroid paper's escalation
            # threshold; small enough that we don't waste many turns,
            # large enough that one slow LLM decision (where the
            # screen happens not to change) doesn't trip it.
            if (
                len(plateau_window) == plateau_window.maxlen
                and all(entry is None for entry in plateau_window)
            ):
                logger.warning(
                    "[goal] coverage plateau: 0 new screens in last %d "
                    "steps; aborting goal early",
                    plateau_window.maxlen,
                )
                last_reason = (
                    f"coverage_plateau: 0 new screens in last "
                    f"{plateau_window.maxlen} steps"
                )
                break

            screenshot_b64: str | None = None
            take_screenshot_fn = getattr(self.controller, "take_screenshot", None)
            if (self._supports_multimodal_image or self.graph_recorder is not None) and callable(take_screenshot_fn):
                try:
                    shot_kwargs: dict[str, int] = {}
                    if self._screenshot_max_dim:
                        from inspect import signature as _sig, Parameter
                        try:
                            params = _sig(take_screenshot_fn).parameters
                            accepts_max_dim = (
                                "max_dim" in params
                                or any(
                                    p.kind == Parameter.VAR_KEYWORD
                                    for p in params.values()
                                )
                            )
                            if accepts_max_dim:
                                shot_kwargs["max_dim"] = self._screenshot_max_dim
                        except (TypeError, ValueError):
                            pass
                    screenshot_b64 = await asyncio.wait_for(
                        take_screenshot_fn(**shot_kwargs), timeout=10
                    )
                except (asyncio.TimeoutError, Exception) as exc:  # noqa: BLE001
                    logger.warning(
                        "[goal] take_screenshot failed (step %d): %s; "
                        "decision will be text-only",
                        inner_step, exc,
                    )
                    screenshot_b64 = None

            if _pending_graph_tx is not None and self.graph_recorder is not None:
                _tx = _pending_graph_tx
                _pending_graph_tx = None
                try:
                    await self.graph_recorder(
                        **_tx,
                        after_elements=elements,
                        after_screenshot_b64=screenshot_b64,
                    )
                except Exception:
                    logger.debug("[goal] graph_recorder flush failed", exc_info=True)

            if (
                mode != "explore"
                and not _subgoal_queue
                and _is_conditional_goal
                and (
                    not _subgoal_checked_initial
                    or (
                        not _subgoal_picker_rechecked
                        and 1 <= inner_step <= 4
                        and is_new_screen
                    )
                )
            ):
                if _subgoal_checked_initial:
                    _subgoal_picker_rechecked = True
                _subgoal_checked_initial = True
                _sgs0, _sg_why0 = await plan_subgoals(
                    llm_client=self.llm_client,
                    parent_goal=description,
                    parent_expected_outcome=expected,
                    elements=elements,
                    stuck_history=history[-4:] if history else None,
                    supports_json_schema=self._supports_json_schema,
                    screenshot_b64=screenshot_b64 if self._supports_multimodal_image else None,
                    known_app_screens=list(self._session_landmarks.values()),
                )
                if len(_sgs0) >= 2:
                    _subgoal_queue.extend(_sgs0)
                    _subgoal_total = len(_sgs0)
                    _subgoal_idx = 1
                    max_steps = min(55, max(max_steps, len(_sgs0) * 14))
                    if inner_step >= 1:
                        plateau_window.clear()
                        oscillation_window.clear()
                        recent_attempts.clear()
                        visited_actions.clear()
                        seen_fingerprints.clear()
                        seen_fingerprints.add(structural_fp)
                        plateau_window.append(structural_fp)
                    _titles0 = " → ".join(sg.title for sg in _sgs0)
                    logger.info("[subgoals] decomposed composite goal into %d sub-goals: %s", len(_sgs0), _titles0)
                    for _sgi, _sg_obj in enumerate(_sgs0, start=1):
                        logger.info(
                            "[subgoals]   #%d %s | goal=%r | expected=%r",
                            _sgi,
                            _sg_obj.title,
                            _sg_obj.goal,
                            _sg_obj.expected_outcome,
                        )
                    await self._emit({
                        "type": "scenario.goal_action",
                        "scenario_id": scenario_id,
                        "step_idx": step_idx,
                        "node_id": node_id,
                        "inner_step": inner_step,
                        "action": "subgoal_plan",
                        "element_label": f"План ({len(_sgs0)} подцели): {_titles0}"[:120],
                        "value_source": "none",
                        "reasoning": _sg_why0[:300],
                    })

            if _subgoal_queue:
                _cur_sg = _subgoal_queue[0]
                _active_goal_text = (
                    f"[Подцель {_subgoal_idx}/{_subgoal_total}: {_cur_sg.title}] "
                    f"{_cur_sg.goal}\n(Контекст общей цели: {description})"
                )
                _active_expected = _cur_sg.expected_outcome
                _active_success_criteria = _cur_sg.expected_outcome or success_criteria
                _active_cache_sig = _scoped_goal_sig(_cur_sg.goal)
            else:
                _active_goal_text = goal_text
                _active_expected = expected
                _active_success_criteria = success_criteria
                _active_cache_sig = _goal_cache_sig

            if (
                mode != "explore"
                and _active_expected
                and (inner_step >= 1 or (not _is_conditional_goal and not _subgoal_queue))
                and current_fingerprint not in _verified_content_fps
            ):
                _verified_content_fps.add(current_fingerprint)
                _ok_pre, _why_pre = await self._verify_screen(
                    _active_expected, elements=elements, goal_context=_active_goal_text
                )
                if _ok_pre:
                    if await _advance_subgoal_or_finish(_why_pre):
                        _carryover_settled = (elements, stable)
                        continue
                    logger.info(
                        "[goal] expected_outcome satisfied on arrival at new screen (step=%d): %s",
                        inner_step, _why_pre,
                    )
                    await self._emit({
                        "type": "scenario.goal_action",
                        "scenario_id": scenario_id,
                        "step_idx": step_idx,
                        "node_id": node_id,
                        "inner_step": inner_step,
                        "action": "verify_outcome",
                        "element_label": expected[:120],
                        "value_source": "none",
                        "reasoning": f"Цель достигнута: {_why_pre}",
                    })
                    done = True
                    _outcome_pre_verified = (_active_expected == expected)
                    last_reason = f"Цель достигнута: {_why_pre}"[:300]
                    break

            # PER-161: assemble a "уже пробовали на этом экране" hint
            # from visited_actions for the current screen. Empty when
            # no successful action has run on this screen yet (first
            # visit or all attempts failed).
            visited_summary = self._format_visited_actions(
                visited_actions.get(structural_fp, set())
            )

            # PER-169: pull episodic memory recall for this goal —
            # the agent gets explicit "you already did X" context so
            # it stops looping. Recall is time-bounded (3s); on
            # timeout / no memory configured we get "" and fall
            # through to the legacy history_block + visited hints.
            memory_block = ""
            if self._memory is not None:
                goal_scope_recall = node_id or f"step_{step_idx}"
                # Query phrased to surface action history relevant
                # to the current goal.
                recall_query = (
                    f"What actions have I already taken toward this goal: {goal_text}. "
                    f"What is the current progress?"
                )
                try:
                    memory_block = await self._memory.summary_for_prompt(
                        run_id=str(self.run_id or "no_run"),
                        goal_id=goal_scope_recall,
                        query=recall_query,
                    )
                except Exception:
                    logger.exception("[memory] recall failed (non-fatal)")
                    memory_block = ""

            # 2. Check SemanticActionCache first (<5ms), else ask the LLM/Bus.
            _last_step_from_cache = None
            decision = None
            if _use_sem_cache and mode != "explore" and raw_goal_template:
                decision = await _sem_cache.lookup_goal_decision(
                    goal_sig=_active_cache_sig,
                    structural_fp=structural_fp,
                    elements=elements,
                    visited_on_screen=visited_actions.get(structural_fp, set()),
                    available_test_data=self.test_data,
                )
                if decision is not None:
                    _last_step_from_cache = (_active_cache_sig, structural_fp)
                    logger.info(
                        "[semantic-cache] HIT for goal=%s screen=%s (%d actions)",
                        _active_cache_sig[:10],
                        structural_fp[:12],
                        len(decision.get("actions") or []),
                    )
            if decision is None:
                _decide_kwargs = dict(
                    goal_text=_active_goal_text,
                    mode=mode,
                    success_criteria=_active_success_criteria,
                    elements=elements,
                    history=history,
                    step_idx=inner_step,
                    max_steps=max_steps,
                    system_prompt=system_prompt,
                    user_template=user_template,
                    actions=actions_dict,
                    actions_block=actions_block,
                    test_data_block=test_data_block,
                    screenshot_b64=screenshot_b64,
                    visited_summary=visited_summary,
                    memory_block=memory_block,
                    excluded_element_ids=sorted(noop_elements_by_fp.get(structural_fp, ())),
                    known_app_screens=list(self._session_landmarks.values()),
                    exclude_scroll=(
                        structural_fp in noop_scroll_fps
                        or scroll_count_by_fp.get(structural_fp, 0) >= 2
                    ),
                )
                if self._bus_mode:
                    decision = await self._bus_goal_decide(**_decide_kwargs)
                else:
                    decision = await self._goal_decide(**_decide_kwargs)
            if decision is None:
                last_reason = "llm_no_decision"
                break

            # PER-170: parse into the canonical batch shape — even if
            # the model emitted a legacy single-action object we get a
            # uniform ``{done, reason, expected_next_screen, actions}``
            # back, so the inner dispatch loop has one branch to walk.
            # PER-204: read the PIN verdict BEFORE normalize_decision
            # (which drops non-canonical keys), then apply the submit
            # macro. Bus path already grounded a submit on the bus →
            # the macro detects it and no-ops; sync path gets the submit
            # appended here and grounded inline at dispatch.
            _context_is_pin = bool(decision.get("context_is_pin"))
            _has_vis_submit = any(
                isinstance(_e, dict)
                and _norm_kind(_e.get("kind") or _e.get("type")) == "button"
                and any(
                    _kw in f"{_e.get('label') or ''} {_e.get('id') or ''}".lower()
                    for _kw in (
                        "вперёд", "вперед", "продолж", "войти", "готово",
                        "подтверд", "сохран", "далее", "submit", "continue",
                        "next", "done", "save",
                    )
                )
                for _e in elements
            )
            decision = normalize_decision(decision)
            if decision.get("done") and decision.get("actions"):
                # Strip legacy single-action terminal placeholders (done=true,
                # action='tap', element_id=null) while preserving real final actions.
                decision["actions"] = [
                    _act for _act in decision["actions"]
                    if not (
                        isinstance(_act, dict)
                        and str(_act.get("action") or "").strip().lower() in _ELEMENT_TARGETED_ACTIONS
                        and not str(_act.get("element_id") or "").strip()
                    )
                ]
            decision["actions"] = _append_pin_submit(
                decision.get("actions"),
                _context_is_pin,
                has_visible_submit=_has_vis_submit if elements else None,
            )
            batch_actions = list(decision.get("actions") or [])

            # Log the batch envelope once per LLM call (cheap one line).
            # The per-item details are logged inside the inner loop with
            # the same "[goal] decision step=…" prefix as before so
            # downstream parsers / kibana dashboards keep working.
            logger.info(
                "[goal] batch decision: done=%s actions=%d reason=%r",
                decision.get("done"),
                len(batch_actions),
                (decision.get("reason") or "")[:120],
            )

            if decision.get("done") and not batch_actions:
                # "done with nothing to do" — terminal verdict with no
                # actions to dispatch. Honour it (except explore mode,
                # where the prompt forbids done=true and we just keep
                # exploring until max_steps).
                if mode == "explore":
                    logger.warning(
                        "[goal] model returned done=true in explore mode; "
                        "ignoring and continuing"
                    )
                    _carryover_settled = (elements, stable)
                    continue
                if (
                    _active_expected
                    and _premature_done_rejections < 3
                    and inner_step + 1 < max_steps
                ):
                    _ok_done, _why_done = await self._verify_screen(
                        _active_expected,
                        elements=elements,
                        goal_context=_active_goal_text,
                    )
                    if not _ok_done:
                        _premature_done_rejections += 1
                        inner_step += 1
                        logger.info(
                            "[goal] rejecting premature done=true (%d/3): %s",
                            _premature_done_rejections,
                            _why_done,
                        )
                        history.append(
                            f"(система) Завершение отклонено (done=true преждевременно): "
                            f"ожидаемый результат «{_active_expected}» ещё НЕ достигнут на текущем экране — "
                            f"{_why_done}. Выполни оставшееся действие (например, нажми «ОК» / «Готово» "
                            f"для закрытия диалога или заверши переход)."
                        )
                        _carryover_settled = (elements, stable)
                        continue
                    _outcome_pre_verified = (_active_expected == expected)
                _done_reason = (decision.get("reason") or "goal reported as done")[:300]
                if await _advance_subgoal_or_finish(_done_reason):
                    _premature_done_rejections = 0
                    _carryover_settled = (elements, stable)
                    continue
                done = True
                last_reason = _done_reason
                break
            if not decision.get("done") and not batch_actions:
                logger.warning(
                    "[goal] model returned done=false with empty actions=[]; nudging for concrete action"
                )
                history.append(
                    "(система) при done=false массив actions[] не может быть пустым — "
                    "выбери конкретное действие (или верни done=true, если критерий успеха уже достигнут)"
                )
                skipped_budget += 1
                if skipped_budget > 8:
                    inner_step += 1
                _carryover_settled = (elements, stable)
                continue

            # PER-170 inner loop: dispatch each action in the batch
            # without another LLM call. Between items there's no
            # _wait_for_screen_stable — that gates only the next
            # _goal_decide. If the screen drifts mid-batch (modal pops,
            # error appears), the *next* outer iteration will see the
            # new screenshot and adapt; the in-batch dispatcher just
            # plows ahead with what the LLM planned.
            # PER-205: map element_id → is-editable for THIS screen so
            # the batch validator can reject input / enter_text aimed at
            # a non-field (heading, label, button) — typing there is a
            # silent device no-op that makes the agent loop.
            _editable_by_id: dict[str, bool] = {}
            _value_by_id: dict[str, str] = {}
            _kind_by_id: dict[str, str] = {}
            _enabled_by_id: dict[str, bool] = {}
            _caption_by_id: dict[str, str] = {}
            _keypad_digit_btns: dict[str, str] = {}
            _keypad_clear_id: str | None = None
            _non_back_interactive_count = 0
            _screen_text_low = " ".join(
                f"{_e.get('label') or ''} {_e.get('value') or ''}"
                for _e in elements
                if isinstance(_e, dict)
            ).lower()
            _is_sms_otp_screen = (
                "sms_code" in self.test_data
                and any(
                    _tok in _screen_text_low
                    for _tok in ("код из сообщения", "код из смс", "смс-код", "одноразовый код")
                )
            )
            _is_pin_pad_screen = (
                "pin_code" in self.test_data
                and any(
                    _tok in _screen_text_low
                    for _tok in ("числовой код", "код от 4 до 8 цифр", "повторите код")
                )
            )
            _running_caption = ""
            for _e in elements:
                if isinstance(_e, dict) and not _e.get("obscured"):
                    _eid = str(
                        _e.get("id") or _e.get("identifier")
                        or _e.get("test_id") or ""
                    )
                    _ekind = _norm_kind(_e.get("kind") or _e.get("type"))
                    _elbl = str(_e.get("label") or "").strip()
                    if _ekind in ("statictext", "heading", "label", "genericelement") and _elbl:
                        if _elbl.lower() not in ("optional", "необязательно") and len(_elbl) <= 60:
                            _running_caption = _elbl
                    if _ekind in ("textfield", "securetextfield", "textview", "searchfield", "radiobutton", "tab", "cell", "switch", "checkbox"):
                        _non_back_interactive_count += 1
                    elif _ekind == "button" and not ("back" in _eid.lower() or _elbl.lower() in ("назад", "back")):
                        _non_back_interactive_count += 1
                    if _eid:
                        _editable_by_id[_eid] = _is_editable_kind(_ekind)
                        _value_by_id[_eid] = str(_e.get("value") or "").strip()
                        _kind_by_id[_eid] = _ekind
                        _enabled_by_id[_eid] = bool(_e.get("enabled", True))
                        _caption_by_id[_eid] = _elbl or _running_caption
                        if _ekind == "button":
                            if len(_elbl) == 1 and _elbl.isdigit():
                                _keypad_digit_btns.setdefault(_elbl, _eid)
                            elif len(_eid) == 1 and _eid.isdigit():
                                _keypad_digit_btns.setdefault(_eid, _eid)
                            elif _elbl.lower() == "очистить":
                                _keypad_clear_id = _eid

            for batch_item_idx, action_item in enumerate(batch_actions):
                if inner_step >= max_steps:
                    outer_break = True
                    break

                # Diagnostic log: every dispatched action lands in
                # /tmp/ta-worker.log so we can debug "goal didn't progress"
                # without instrumenting the prompt itself. Cheap, one line
                # per inner step. The ``batch_item_idx/total`` suffix
                # makes it obvious whether the model is running a
                # multi-action plan or one-shotting per LLM call.
                logger.info(
                    "[goal] decision step=%d (batch %d/%d) done=%s action=%s args=%s "
                    "element_id=%s label=%r value_source=%s reasoning=%r",
                    inner_step,
                    batch_item_idx + 1,
                    len(batch_actions),
                    decision.get("done"),
                    action_item.get("action"),
                    action_item.get("action_args"),
                    action_item.get("element_id"),
                    action_item.get("element_label"),
                    action_item.get("value_source"),
                    (action_item.get("reasoning") or "")[:200],
                )

                action = (action_item.get("action") or "").strip().lower()
                label = (action_item.get("element_label") or "").strip() or None
                element_id = (action_item.get("element_id") or "").strip() or None
                action_args = action_item.get("action_args") or {}
                if not isinstance(action_args, dict):
                    action_args = {}
                # PER-111 v2: value resolved by the WORKER from value_source.
                value = resolve_value(action_item, self.test_data, improvised_memory)
                value_source = action_item.get("value_source") or ""

                # PER-170 retry (Codex QA #1+#3): validate the batch
                # item BEFORE dispatch — schema-side enforcement is
                # unreliable because llama-server's GBNF compiler
                # ignores per-branch oneOf constraints (we already saw
                # this for tap/element_id=null at the base level).
                # Without this guard, an action like
                # ``{"action":"tap","element_id":null}`` reached
                # _dispatch which called _find_element('') and either
                # returned a misleading FAIL or — worse — landed on the
                # app root container, corrupting visited_actions and
                # anti-loop. Now we skip the item, push a synthetic
                # «[SKIPPED: …]» history entry so the LLM sees it next
                # turn and adapts, and break the batch — continuing
                # would dispatch siblings that depended on this one
                # (e.g. a Forward tap whose precondition was a digit
                # tap that just got skipped).
                skip_reason: str | None = None
                _pin_secret = str(self.test_data.get("pin_code") or "").strip()
                _tapping_empty_pin_submit = (
                    _is_pin_pad_screen
                    and action == "tap"
                    and "введено символов" not in _screen_text_low
                    and any(
                        _skw in f"{element_id or ''} {label or ''}".lower()
                        for _skw in ("sohranit", "сохран", "prodolzh", "продолж")
                    )
                )
                _wants_keypad_pin = (
                    (
                        action in ("input", "enter_text")
                        and element_id
                        and element_id in _editable_by_id
                        and not _editable_by_id[element_id]
                        and bool((value or "").strip())
                        and (value or "").strip().isdigit()
                    )
                    or (
                        _is_pin_pad_screen
                        and (_is_digit_tap(action_item) or _tapping_empty_pin_submit)
                        and bool(_pin_secret)
                        and _pin_secret.isdigit()
                    )
                )
                _target_keypad_digits = (
                    (value or "").strip()
                    if (action in ("input", "enter_text") and (value or "").strip().isdigit())
                    else _pin_secret
                )
                if not action:
                    skip_reason = "action is empty"
                elif (
                    _wants_keypad_pin
                    and _target_keypad_digits
                    and all(_ch in _keypad_digit_btns for _ch in _target_keypad_digits)
                ):
                    # PER-175 Platform Adapter: execute the exact PIN digit sequence
                    # from test_data via native AX keypad buttons (eliminating VLM
                    # enum-index drift where reasoning says '8' but element_id='1'),
                    # then press the active submit button ('Продолжить' / 'Сохранить').
                    _vsrc = value_source if (value_source and value_source != "none") else "test_data.pin_code"
                    logger.info(
                        "[adapter] executing exact AX keypad sequence (%d digits via %s)",
                        len(_target_keypad_digits), _vsrc,
                    )
                    if "введено символов" in _screen_text_low and _keypad_clear_id:
                        await self._dispatch("tap", "Очистить", "", element_id=_keypad_clear_id)
                        await asyncio.sleep(0.25)
                    _pad_ok = True
                    _pad_err: str | None = None
                    for _d_ch in _target_keypad_digits:
                        _d_id = _keypad_digit_btns[_d_ch]
                        _pad_ok, _pad_err = await self._dispatch(
                            "tap", _d_ch, "", element_id=_d_id
                        )
                        if not _pad_ok:
                            break
                        await asyncio.sleep(0.2)
                    _sub_pressed = ""
                    if _pad_ok:
                        await asyncio.sleep(0.4)
                        try:
                            from inspect import signature as _pad_sig
                            _pad_els = await (
                                self.controller.get_ui_elements(web=False)
                                if "web" in _pad_sig(self.controller.get_ui_elements).parameters
                                else self.controller.get_ui_elements()
                            )
                        except Exception:
                            _pad_els = []
                        for _pe in _pad_els or []:
                            if not isinstance(_pe, dict) or _pe.get("obscured"):
                                continue
                            if str(_pe.get("kind") or _pe.get("type") or "").lower() != "button":
                                continue
                            _plbl = str(_pe.get("label") or "").strip()
                            _pid = str(_pe.get("id") or _pe.get("test_id") or "").strip()
                            if any(
                                _kw in _plbl.lower()
                                for _kw in ("продолж", "сохран", "вперёд", "вперед", "войти", "готово")
                            ):
                                logger.info("[adapter] tapping keypad submit button %r (%s)", _plbl, _pid)
                                await self._dispatch("tap", _plbl, "", element_id=_pid or None)
                                _sub_pressed = f" + «{_plbl}»"
                                # If this was step 1 of a 2-step PIN setup («Введите код» → «Повторите код»),
                                # complete the mandatory confirmation entry immediately with the exact same PIN.
                                if "продолж" in _plbl.lower():
                                    await asyncio.sleep(1.0)
                                    try:
                                        _rep_els = await (
                                            self.controller.get_ui_elements(web=False)
                                            if "web" in _pad_sig(self.controller.get_ui_elements).parameters
                                            else self.controller.get_ui_elements()
                                        )
                                    except Exception:
                                        _rep_els = []
                                    _rep_txt = " ".join(
                                        f"{_re.get('label') or ''} {_re.get('value') or ''}"
                                        for _re in (_rep_els or [])
                                        if isinstance(_re, dict)
                                    ).lower()
                                    if "повторите код" in _rep_txt:
                                        logger.info("[adapter] detected 'Повторите код' — repeating PIN + 'Сохранить'")
                                        for _d_ch2 in _target_keypad_digits:
                                            await self._dispatch("tap", _d_ch2, "", element_id=_keypad_digit_btns[_d_ch2])
                                            await asyncio.sleep(0.2)
                                        await asyncio.sleep(0.45)
                                        try:
                                            _rep_els2 = await (
                                                self.controller.get_ui_elements(web=False)
                                                if "web" in _pad_sig(self.controller.get_ui_elements).parameters
                                                else self.controller.get_ui_elements()
                                            )
                                        except Exception:
                                            _rep_els2 = []
                                        for _pe2 in _rep_els2 or []:
                                            if not isinstance(_pe2, dict) or _pe2.get("obscured"):
                                                continue
                                            if str(_pe2.get("kind") or _pe2.get("type") or "").lower() != "button":
                                                continue
                                            _plbl2 = str(_pe2.get("label") or "").strip()
                                            _pid2 = str(_pe2.get("id") or _pe2.get("test_id") or "").strip()
                                            if any(_kw2 in _plbl2.lower() for _kw2 in ("сохран", "готово", "продолж", "подтверд")):
                                                logger.info("[adapter] tapping repeat-PIN confirm %r (%s)", _plbl2, _pid2)
                                                await self._dispatch("tap", _plbl2, "", element_id=_pid2 or None)
                                                _sub_pressed += f" + повтор PIN + «{_plbl2}»"
                                                # Dismiss optional post-PIN confirmation modal ("Вы успешно установили секретный код" -> "ОК")
                                                await asyncio.sleep(1.3)
                                                try:
                                                    _post_pin_els = await (
                                                        self.controller.get_ui_elements(web=False)
                                                        if "web" in _pad_sig(self.controller.get_ui_elements).parameters
                                                        else self.controller.get_ui_elements()
                                                    )
                                                except Exception:
                                                    _post_pin_els = []
                                                for _pe3 in _post_pin_els or []:
                                                    if not isinstance(_pe3, dict) or _pe3.get("obscured"):
                                                        continue
                                                    if str(_pe3.get("kind") or _pe3.get("type") or "").lower() != "button":
                                                        continue
                                                    _plbl3 = str(_pe3.get("label") or "").strip()
                                                    _pid3 = str(_pe3.get("id") or _pe3.get("test_id") or "").strip()
                                                    if _plbl3.lower() in ("ок", "ok", "готово", "понятно"):
                                                        logger.info("[adapter] dismissing post-PIN confirmation alert %r (%s)", _plbl3, _pid3)
                                                        await self._dispatch("tap", _plbl3, "", element_id=_pid3 or None)
                                                        _sub_pressed += f" + «{_plbl3}»"
                                                        break
                                                break
                                break
                    await self._emit({
                        "type": "scenario.goal_action",
                        "scenario_id": scenario_id,
                        "step_idx": step_idx,
                        "node_id": node_id,
                        "inner_step": inner_step,
                        "action": "keypad_input",
                        "element_label": f"Числовой код ({len(_target_keypad_digits)} цифр){_sub_pressed}",
                        "value_source": _vsrc,
                        "reasoning": (action_item.get("reasoning") or "")[:300],
                    })
                    history.append(
                        f"keypad_input «Числовой код» ({len(_target_keypad_digits)} цифр via {_vsrc}){_sub_pressed} "
                        + ("[OK]" if _pad_ok else f"[FAIL: {_pad_err}]")
                    )
                    if _pad_ok and self.graph_recorder is not None:
                        _pending_graph_tx = {
                            "before_elements": elements,
                            "before_screenshot_b64": screenshot_b64,
                            "action_name": "keypad_input",
                            "target_label": f"Числовой код ({len(_target_keypad_digits)} цифр){_sub_pressed}",
                            "target_test_id": element_id,
                            "target_frame": None,
                            "input_value": "••••",
                            "reasoning": (action_item.get("reasoning") or "")[:300] or None,
                        }
                    last_reason = _pad_err
                    inner_step += 1
                    break
                elif (
                    action in ("input", "enter_text")
                    and element_id
                    and element_id in _editable_by_id
                    and not _editable_by_id[element_id]
                ):
                    skip_reason = (
                        f"{action!r} targets element_id={element_id!r}, "
                        f"which is NOT a text field — typing there does "
                        f"nothing. Tap a text field first, or tap the digit buttons '0'..'9'."
                    )
                elif (
                    _is_pin_pad_screen
                    and action == "tap"
                    and element_id
                    and _kind_by_id.get(element_id) == "genericelement"
                ):
                    skip_reason = (
                        f"элемент {element_id!r} — это индикатор введённых точек кода, "
                        f"нажатие на него ничего не делает; нажимай сразу кнопки цифр '0'..'9' "
                        f"из test_data.pin_code или кнопкy «Продолжить» / «Сохранить»"
                    )
                elif (
                    action in ("input", "enter_text")
                    and element_id
                    and (value or "").strip()
                    and (
                        _value_by_id.get(element_id) == (value or "").strip()
                        or (
                            (value or "").strip().isdigit()
                            and re.sub(
                                r"(?:[.,]00)?$",
                                "",
                                re.sub(r"[\s\u00a0\u2009₽$€£¥]", "", _value_by_id.get(element_id) or ""),
                            )
                            == (value or "").strip()
                        )
                    )
                ):
                    if hasattr(self.controller, "dismiss_keyboard_if_covering"):
                        try:
                            await self.controller.dismiss_keyboard_if_covering()
                        except Exception:
                            pass
                    skip_reason = (
                        f"в поле {element_id!r} уже введено требуемое значение ({_value_by_id.get(element_id)!r}) — "
                        f"повторный ввод запрещён; убедись, что выбраны оба счёта/поля, и нажми кнопку подтверждения "
                        f"(«Перевести» / «Готово» / «Продолжить»)"
                    )
                elif action in _ELEMENT_TARGETED_ACTIONS and not element_id:
                    skip_reason = (
                        f"{action!r} requires element_id but model "
                        f"emitted element_id=null"
                    )
                elif (
                    action in _ELEMENT_TARGETED_ACTIONS
                    and element_id
                    and _is_container_id(element_id)
                ):
                    # PER-172: the LLM picked a root / app-shell
                    # container id when it really wanted a specific
                    # control that isn't in the AX-tree (the classic
                    # "PIN-screen Submit button is canvas-rendered"
                    # failure mode). Tapping a container does nothing
                    # visible, looks to the model like a no-op screen,
                    # and the next turn re-emits the same plan. Skip
                    # with a clear hint: the model gets «[SKIPPED:
                    # container_tap_forbidden]» in history and is
                    # expected to retry with tap_at + target_description.
                    skip_reason = (
                        f"{action!r} on container element_id={element_id!r} "
                        f"is forbidden — use tap_at with target_description "
                        f"to localise a non-AX button instead"
                    )
                elif (
                    action in ("input", "enter_text")
                    and str(value_source or "") in (
                        "test_data.user_login",
                        "test_data.login",
                        "test_data.email",
                        "test_data.password",
                        "test_data.pin_code",
                        "test_data.sms_code",
                    )
                    and (
                        "phone" in (element_id or "").lower()
                        or "телефон" in (label or "").lower()
                    )
                ):
                    skip_reason = (
                        f"нельзя вводить {value_source} в поле номера телефона "
                        f"({element_id!r}); для входа по логину открой меню стенда "
                        f"(«Switch to test») и введи логин в поле «Login»"
                    )
                elif (
                    action in ("input", "enter_text")
                    and str(value_source or "") in (
                        "test_data.user_login",
                        "test_data.login",
                        "test_data.email",
                        "test_data.password",
                        "test_data.pin_code",
                        "test_data.sms_code",
                    )
                    and any(
                        _hdr in f"{element_id or ''} {label or ''} {_caption_by_id.get(element_id or '', '')}".lower()
                        for _hdr in ("x-feature-name", "idpl", "feature-name", "custom host")
                    )
                ):
                    skip_reason = (
                        f"поле {element_id!r} («{_caption_by_id.get(element_id or '', '')}») — технический "
                        f"заголовок стенда, туда НЕЛЬЗЯ вводить {value_source}! Для входа по логину "
                        f"используй только поле «Login» и нажми «Готово»"
                    )
                elif (
                    _non_back_interactive_count == 0
                    and (
                        action == "back"
                        or (
                            action == "tap"
                            and (
                                "back" in (element_id or "").lower()
                                or "назад" in (label or "").lower()
                            )
                        )
                    )
                    and not (history and history[-1].startswith("wait"))
                ):
                    logger.info("[goal] bare navigation shell still loading — waiting 2.5s instead of tapping Back")
                    await asyncio.sleep(2.5)
                    history.append("wait «ожидание загрузки WebView/экрана» [OK]")
                    break
                elif (
                    _is_sms_otp_screen
                    and (
                        action == "back"
                        or (
                            action == "tap"
                            and (
                                "back" in (element_id or "").lower()
                                or "назад" in (label or "").lower()
                            )
                        )
                    )
                    and not any("test_data.sms_code" in _h for _h in history[-3:])
                ):
                    _otp_tf = next(
                        (_eid for _eid, _ed in _editable_by_id.items() if _ed),
                        "TextField",
                    )
                    skip_reason = (
                        f"экран «Введите код из сообщения» — это штатный шаг многофакторного "
                        f"входа! НЕ нажимай «Назад» ({element_id or 'back'}); введи код из СМС "
                        f"через action='input', element_id={_otp_tf!r}, value_source='test_data.sms_code'"
                    )
                elif (
                    _is_pin_pad_screen
                    and (
                        action == "back"
                        or (
                            action == "tap"
                            and any(
                                _bad in f"{element_id or ''} {label or ''}".lower()
                                for _bad in ("smenit_tip", "сменить тип", "otmen", "отмен", "switch_to_test", "switch to test")
                            )
                        )
                    )
                ):
                    skip_reason = (
                        "это экран ввода/установки цифрового ПИН-кода! НЕ уходи с него через "
                        "«Сменить тип пароля» / «Отменить» / «Switch to test» — нажми 4 цифры "
                        "кода из test_data.pin_code по кнопкам '0'..'9', затем кнопку «Продолжить» или «Сохранить»"
                    )
                elif (
                    action == "tap"
                    and element_id
                    and element_id in _enabled_by_id
                    and not _enabled_by_id[element_id]
                ):
                    skip_reason = (
                        f"кнопка {element_id!r} сейчас неактивна (disabled) — "
                        f"сначала заполни обязательные поля или введи код на этом экране"
                    )
                elif action in _COORD_ONLY_ACTIONS:
                    # tap_at: x,y OR target_description. The
                    # arguments_schema (PER-164 followup) explicitly
                    # makes both optional and delegates the «at least
                    # one of (x,y)|target_description» check to the
                    # runtime — when a grounder is wired up, the
                    # model is encouraged to emit description only
                    # and let UI-TARS resolve the pixel. Reject only
                    # when BOTH are missing.
                    _ax = action_args.get("x")
                    _ay = action_args.get("y")
                    _desc = action_args.get("target_description")
                    has_xy = True
                    try:
                        int(_ax); int(_ay)
                    except (TypeError, ValueError):
                        has_xy = False
                    has_desc = isinstance(_desc, str) and _desc.strip() != ""
                    if not has_xy and not has_desc:
                        skip_reason = (
                            f"{action!r} requires either numeric x,y "
                            f"or target_description, got neither"
                        )
                if skip_reason is not None:
                    logger.warning(
                        "[batch] item %d/%d invalid — %s; skipping and "
                        "breaking batch so next LLM call sees the failure",
                        batch_item_idx + 1, len(batch_actions), skip_reason,
                    )
                    history.append(
                        f"{action or '?'} «{label or element_id or '?'}» "
                        f"[SKIPPED: {skip_reason}]"
                    )
                    last_reason = f"invalid_batch_item: {skip_reason}"
                    skipped_budget += 1
                    if skipped_budget > 8:
                        inner_step += 1
                    # Break batch — don't run dependent siblings against
                    # a now-uncertain screen.
                    break

                # Emit a granular event so the user's timeline can show
                # what the LLM is actually doing inside the goal. Not
                # persisted — broadcast-only via redis_bus.
                await self._emit({
                    "type": "scenario.goal_action",
                    "scenario_id": scenario_id,
                    "step_idx": step_idx,
                    "node_id": node_id,
                    "inner_step": inner_step,
                    "action": action,
                    "element_label": label,
                    "value_source": value_source,
                    "reasoning": (action_item.get("reasoning") or "")[:300],
                })

                # 3. Execute via the existing _dispatch contract.
                # PER-111 v2: pass element_id + action_args alongside
                # label. The dispatcher's id-first lookup matches the LLM's
                # stable identifier even when the visible label changes
                # (re-render, localization); action_args carry direction /
                # ms / duration_ms for the gesture- and timing-based
                # actions.
                try:
                    ok, reason = await self._dispatch(
                        action,
                        label or element_id or "",
                        value or "",
                        element_id=element_id,
                        action_args=action_args,
                    )
                except Exception as exc:
                    ok, reason = False, f"crash: {exc}"
                # PER-163: for coordinate-only actions (``tap_at``) the
                # element_id the LLM picks is the app root container —
                # carries no semantics. The real identity of the action
                # is the (x, y) it tapped. We bucket coordinates to a
                # 50pt grid so two visually-different taps don't get
                # collapsed by anti-loop, but micro-jitter (model
                # generating 670/675/680 for the same logical target)
                # still groups into one bucket. ``tap_id`` is what we
                # feed into visited_actions / oscillation_window /
                # recent_attempts in place of bare element_id.
                tap_id: str | None = element_id
                tap_coord_hint = ""
                if action == "tap_at":
                    _ax = action_args.get("x") if isinstance(action_args, dict) else None
                    _ay = action_args.get("y") if isinstance(action_args, dict) else None
                    try:
                        _bx = int(_ax) // 50 * 50
                        _by = int(_ay) // 50 * 50
                        tap_id = f"@({_bx},{_by})"
                        tap_coord_hint = f" ({int(_ax)},{int(_ay)})"
                    except (TypeError, ValueError):
                        pass

                history_line = (
                    f"{action} «{label or tap_id or element_id or '?'}»"
                    + tap_coord_hint
                    + (
                        # PER-143: enter_text also benefits from the
                        # resolved-value annotation. Keeps the LLM's history
                        # honest about WHICH source produced the typed
                        # string when value_source was used.
                        f" → {value} (via {value_source})"
                        if action in ("input", "enter_text") and value else ""
                    )
                    + (" [OK]" if ok else f" [FAIL: {reason}]")
                )
                history.append(history_line)
                last_reason = reason
                if ok and action in ("scroll", "swipe"):
                    last_scroll_fp = structural_fp
                    scroll_count_by_fp[structural_fp] = scroll_count_by_fp.get(structural_fp, 0) + 1

                if ok and self.graph_recorder is not None and action != "wait":
                    if _pending_graph_tx is not None:
                        # Previous action in the same multi-action batch ran on `elements`;
                        # replace with the compound batch representation or flush against quick snapshot.
                        _pending_graph_tx["target_label"] = (
                            f"{_pending_graph_tx.get('target_label') or ''} → {label or tap_id or element_id or action}"
                        )[:200]
                    else:
                        _is_secret_vs = any(
                            _sk in str(value_source or "").lower()
                            for _sk in ("password", "pin", "sms", "secret")
                        )
                        _safe_input_val = (
                            ("••••" if _is_secret_vs else value)
                            if (action in ("input", "enter_text") and value)
                            else None
                        )
                        _matched_frame = next(
                            (
                                _el.get("frame")
                                for _el in elements
                                if isinstance(_el, dict)
                                and str(_el.get("id") or _el.get("test_id") or "") == str(element_id or "")
                            ),
                            None,
                        )
                        _pending_graph_tx = {
                            "before_elements": elements,
                            "before_screenshot_b64": screenshot_b64,
                            "action_name": action,
                            "target_label": label or _caption_by_id.get(element_id or "") or tap_id or element_id,
                            "target_test_id": element_id,
                            "target_frame": _matched_frame,
                            "input_value": _safe_input_val,
                            "reasoning": (action_item.get("reasoning") or "")[:300] or None,
                        }

                # PER-169: record the action into episodic memory so the
                # next decision step can recall "you already tapped digit
                # 8 here". Fire-and-forget — Graphiti's entity extraction
                # takes ~15s per episode on the local Qwen3-8B and we
                # must not block the agent on it.
                if self._memory is not None:
                    goal_scope = node_id or f"step_{step_idx}"
                    target_hint = ""
                    if isinstance(action_args, dict):
                        desc = action_args.get("target_description")
                        if isinstance(desc, str) and desc.strip():
                            target_hint = f" target='{desc[:80]}'"
                    # ``inner_step`` is the index within the current goal
                    # (0..max_steps-1) — what we want in the memory so the
                    # chat-LLM sees "Step 0, 1, 2…" as it walks PIN entry.
                    # ``step_idx`` is the goal's position in the parent
                    # scenario, which would always print "Step 0" for the
                    # first goal (PER-169 smoke #1 bug — all episodes were
                    # labelled Step 0 because each goal restarted the count).
                    episode_text = (
                        f"Step {inner_step} (goal {goal_scope}): "
                        f"{action} on '{label or element_id or '?'}'"
                        f"{tap_coord_hint}{target_hint}"
                        + (f" with value '{value}' (via {value_source})"
                           if action in ("input", "enter_text") and value else "")
                        + (" — OK" if ok else f" — FAIL: {reason}")
                    )
                    try:
                        await self._memory.add_action_fire_and_forget(
                            run_id=str(self.run_id or "no_run"),
                            goal_id=goal_scope,
                            episode_text=episode_text,
                            episode_name=f"step_{inner_step}_{action}",
                        )
                    except Exception:
                        logger.exception("[memory] add_action dispatch failed (non-fatal)")

                # PER-161: remember what we've successfully tried on this
                # screen so the next turn's prompt can warn the model
                # away from it. Only record successful actions — a failed
                # try might genuinely deserve a retry on a different
                # element (e.g. after the keyboard finally opens).
                #
                # PER-163: use ``tap_id`` (the bucketed coord) for tap_at
                # so distinct taps don't all hash to (tap_at, app_root).
                if ok:
                    visited_actions.setdefault(structural_fp, set()).add(
                        (action, tap_id)
                    )
                    if action == "tap" and element_id:
                        last_tap_target = (structural_fp, element_id)
                        _t_kind = _kind_by_id.get(element_id, "")
                        _t_lbl = f"{element_id} {label or ''} {_caption_by_id.get(element_id, '')}".lower()
                        _t_frame = next(
                            (
                                _el.get("frame") or {}
                                for _el in elements
                                if isinstance(_el, dict)
                                and str(_el.get("id") or _el.get("test_id") or "") == element_id
                            ),
                            {},
                        )
                        _ty = float(_t_frame.get("y", 400) or 400)
                        _tw = float(_t_frame.get("width", 200) or 200)
                        _is_nav_escape = (
                            _t_kind in ("radiobutton", "tab")
                            or _ty >= 775
                            or (_ty <= 115 and _tw <= 130)
                            or any(_kw in _t_lbl for _kw in ("back", "назад", "close", "закрыт", "cancel", "отмен"))
                        )
                        last_tap_struct = (structural_fp, element_id, _is_nav_escape)
                    if _use_sem_cache and mode != "explore" and raw_goal_template and action != "wait":
                        _goal_trace_candidates.append((structural_fp, [dict(action_item)]))
                elif _last_step_from_cache:
                    await _sem_cache.invalidate_goal_decision(_last_step_from_cache[0], _last_step_from_cache[1])
                    _last_step_from_cache = None

                # Anti-loop check #1: if the same (action, element_id,
                # value_source) failed `recent_attempts.maxlen` times in
                # a row, the model isn't going to find a way out and the
                # remaining max_steps would just be more of the same.
                # PER-170: anti-loop breaks BOTH the inner batch loop
                # and the outer LLM loop — once we've decided the goal
                # is stuck, dispatching the rest of the batch would
                # only burn budget on the same failing pattern.
                recent_attempts.append((action, tap_id, value_source, ok))
                if (
                    len(recent_attempts) == recent_attempts.maxlen
                    and all(not entry[3] for entry in recent_attempts)
                    and len({entry[:3] for entry in recent_attempts}) == 1
                ):
                    logger.warning(
                        "[goal] anti-loop: %d identical failures of (%s, %s, %s); "
                        "aborting goal early",
                        recent_attempts.maxlen, action, element_id, value_source,
                    )
                    last_reason = (
                        f"stuck_loop: {recent_attempts.maxlen}× same failing "
                        f"({action}, element_id={element_id}, "
                        f"value_source={value_source})"
                    )
                    outer_break = True
                    break

                # Anti-loop check #2: oscillation pattern (A,B,A,B,…).
                # If the last 6 steps have only 2 unique (action, id)
                # pairs the model is stuck in a 3-cycle between two
                # actions and won't escape on its own. Mostly catches
                # "tap Войти ↔ tap Back" loops where the model thinks
                # each branch will help but the screen just toggles.
                # PER-163: bucket the coord into the tuple so two
                # tap_ats at meaningfully different points don't look
                # identical here either.
                if not _is_digit_tap(action_item):
                    oscillation_window.append((action, tap_id))
                if (
                    len(oscillation_window) == oscillation_window.maxlen
                    and len(set(oscillation_window)) <= 2
                ):
                    unique_pairs = ", ".join(
                        f"({a},{e})" for a, e in set(oscillation_window)
                    )
                    logger.warning(
                        "[goal] anti-loop: oscillation in last %d steps "
                        "(only 2 unique actions: %s); aborting goal early",
                        oscillation_window.maxlen, unique_pairs,
                    )
                    last_reason = (
                        f"stuck_loop: oscillation between {unique_pairs} "
                        f"over last {oscillation_window.maxlen} steps"
                    )
                    outer_break = True
                    break

                # Consecutive keypad digit taps in one batch (e.g. 4 digits
                # of a PIN code) count as a single logical step toward
                # max_steps and should not break mid-code when a PIN-dot
                # indicator updates its view hierarchy after digit 1.
                next_is_digit_continuation = (
                    batch_item_idx + 1 < len(batch_actions)
                    and _is_digit_tap(action_item)
                    and _is_digit_tap(batch_actions[batch_item_idx + 1])
                )
                if not next_is_digit_continuation:
                    inner_step += 1
                await asyncio.sleep(0)

                if (
                    _is_sms_otp_screen
                    and action in ("input", "enter_text")
                    and ok
                    and batch_item_idx + 1 < len(batch_actions)
                ):
                    logger.info("[batch] multi-cell SMS OTP filled; breaking batch before sibling OTP box")
                    break

                if (
                    not next_is_digit_continuation
                    and batch_item_idx + 1 < len(batch_actions)
                    and action in ("tap", "tap_at", "input", "enter_text")
                ):
                    try:
                        snap = await self._quick_ax_snapshot()
                    except Exception:
                        snap = None
                    if snap is not None:
                        post_fp = screen_fingerprint_structural(snap)
                        if post_fp != structural_fp:
                            logger.info(
                                "[batch] screen changed after item %d/%d "
                                "(fingerprint %s → %s); breaking batch for "
                                "fresh replan",
                                batch_item_idx + 1, len(batch_actions),
                                structural_fp[:12], post_fp[:12],
                            )
                            break
            # ── end for action_item in batch_actions ──

            # PER-170: propagate anti-loop / budget break from the
            # inner batch loop to the outer LLM loop.
            if outer_break:
                break

            # PER-170: a batch where every item completed without
            # tripping anti-loop, AND the model said done=true alongside,
            # is the normal "goal complete" exit. (Pure done=true with
            # no actions is handled before the inner loop above.)
            # Explore mode never honours done — the prompt forbids it
            # and the goal terminates on max_steps instead, mirroring
            # the pre-PER-170 behaviour exercised by T13.
            if decision.get("done") and mode != "explore":
                if (
                    _active_expected
                    and _premature_done_rejections < 3
                    and inner_step + 1 < max_steps
                ):
                    _post_batch_els, _post_batch_stable = await self._wait_for_screen_stable()
                    _carryover_settled = (_post_batch_els, _post_batch_stable)
                    _ok_done2, _why_done2 = await self._verify_screen(
                        _active_expected,
                        elements=_post_batch_els or None,
                        goal_context=_active_goal_text,
                    )
                    if not _ok_done2:
                        _premature_done_rejections += 1
                        logger.info(
                            "[goal] rejecting post-batch premature done=true (%d/3): %s",
                            _premature_done_rejections,
                            _why_done2,
                        )
                        history.append(
                            f"(система) Завершение отклонено (done=true преждевременно): "
                            f"ожидаемый результат «{_active_expected}» ещё НЕ достигнут — "
                            f"{_why_done2}. Продолжи выполнение."
                        )
                        continue
                    _outcome_pre_verified = (_active_expected == expected)
                _done_reason2 = (decision.get("reason") or "goal reported as done")[:300]
                if await _advance_subgoal_or_finish(_done_reason2):
                    _premature_done_rejections = 0
                    continue
                done = True
                last_reason = _done_reason2
                break
            elif decision.get("done") and mode == "explore":
                logger.warning(
                    "[goal] model returned done=true in explore mode; "
                    "ignoring and continuing"
                )

        if _pending_graph_tx is not None and self.graph_recorder is not None:
            _tx_end = _pending_graph_tx
            _pending_graph_tx = None
            try:
                _end_els, _ = await self._wait_for_screen_stable()
                _ts_end = getattr(self.controller, "take_screenshot", None)
                _end_shot = await asyncio.wait_for(_ts_end(), timeout=6) if callable(_ts_end) else None
                await self.graph_recorder(
                    **_tx_end,
                    after_elements=_end_els,
                    after_screenshot_b64=_end_shot,
                )
            except Exception:
                logger.debug("[goal] final graph_recorder flush failed", exc_info=True)

        # 4. Optional expected_outcome verification once the LLM
        # claims done. Mismatch downgrades the result AND opens a
        # defect (PER-129) — when the agent insists "done" but the
        # screen doesn't match the spec, that's a regression worth
        # surfacing, not just a silent failure.
        if done and expected and not _outcome_pre_verified:
            ok, why = await self._check_screen_with_retries(
                expected, scenario_id, node_id,
            )
            if not ok:
                done = False
                last_reason = f"expected_outcome_mismatch: {why}"
                try:
                    if self.defect_callback and self.run_id:
                        # Priority/severity stay at "high"/"major" by
                        # default — operator triages from there. Note
                        # we use *code* values per PER-120 contract,
                        # not the old P1/P2 strings.
                        await self.defect_callback({
                            "run_id": self.run_id,
                            "step_idx": step_idx,
                            "screen_name": (description or "")[:500] or None,
                            "priority_code": "high",
                            "severity_code": "major",
                            "kind": "spec_mismatch",
                            "title": (
                                f"Цель «{description[:60]}…» не достигнута"
                                if len(description) > 60
                                else f"Цель «{description}» не достигнута"
                            ),
                            "description": (
                                f"Ожидание: {expected}\n"
                                f"LLM-вердикт: {why}"
                            ),
                            "llm_analysis_json": {
                                "node_id": node_id,
                                "mode": mode,
                                "history_tail": history[-8:],
                            },
                        })
                except Exception:
                    logger.exception("[goal] defect callback failed")

        # PER-111 v2: explore-mode goals never set done=true by design
        # (the LLM is told not to, and the worker would override it
        # anyway). Exhausting max_steps in explore mode is the *designed*
        # exit, not a failure — report it as completed so the timeline
        # doesn't show a red mark on every free-exploration node.
        if mode == "explore" and not done:
            done = True
            last_reason = (
                last_reason
                or f"explore mode finished after {max_steps} steps"
            )

        if _use_sem_cache and done and mode != "explore" and raw_goal_template and _goal_trace_candidates:
            try:
                _target_sig = _last_subgoal_sig or _goal_cache_sig
                _committed = await _sem_cache.commit_goal_trace(_target_sig, _goal_trace_candidates)
                logger.info("[semantic-cache] committed %d verified step(s) for goal=%s", _committed, _target_sig[:10])
            except Exception:
                logger.debug("[semantic-cache] commit_goal_trace failed", exc_info=True)

        evt: dict[str, Any] = {
            "type": "scenario.step_completed" if done else "scenario.step_failed",
            "scenario_id": scenario_id,
            "step_idx": step_idx,
            "action": "goal",
            "element_label": (description or "(explore)")[:200],
            "reason": last_reason or (None if done else "max_steps_exceeded"),
        }
        if node_id is not None:
            evt["node_id"] = node_id
        await self._emit(evt)
        return done, evt.get("reason")

    def _tap_at_hint_for_prompt(self) -> str:
        """PER-145 L1: per-model coord-space guidance for ``tap_at``.

        Different VLMs were trained on different coordinate spaces, and
        the worker scales their output into AXe screen points (which is
        what the device actually understands). We tell the model what
        space to emit so it doesn't fight its own training:

          * ``points``           — Gemma family. Output in raw screen
            points already (≤ device width × height).
          * ``normalized_1000``  — Qwen2.5/3-VL. The ``{"point_2d":
            [x, y]}`` convention with both axes in 0–1000.
          * ``pixels``           — Nemotron-style. Raw retina pixels;
            worker divides by device scale.

        Returns an empty string for default ``points`` (no extra
        instruction needed — the model just looks at the screen).
        """
        space = self._tap_at_coord_space
        screen_w = int(getattr(self.controller, "_width", 0) or 0)
        screen_h = int(getattr(self.controller, "_height", 0) or 0)
        if space == "normalized_1000":
            return (
                "ВАЖНО про tap_at: координаты (x, y) задавай в "
                "НОРМАЛИЗОВАННОМ пространстве 0–1000 по обеим осям "
                "(стандартный grounding-формат Qwen-VL). Worker сам "
                "пересчитает в реальные точки экрана. Пример: центр "
                "экрана = (500, 500); правый нижний угол = (1000, 1000)."
            )
        if space == "pixels":
            scale = float(getattr(self.controller, "_scale", 1.0) or 1.0)
            if screen_w > 0 and screen_h > 0:
                px_w = int(round(screen_w * scale))
                px_h = int(round(screen_h * scale))
                return (
                    f"ВАЖНО про tap_at: координаты (x, y) задавай в "
                    f"raw пикселях экрана: x ∈ [0, {px_w}], "
                    f"y ∈ [0, {px_h}]. Worker масштабирует в "
                    f"point-пространство контроллера."
                )
            return (
                "ВАЖНО про tap_at: координаты (x, y) задавай в raw "
                "пикселях экрана. Worker масштабирует обратно."
            )
        if space == "image_pixels":
            # PER-170 retry (Codex QA #5): the constructor accepts
            # ``image_pixels`` in ``allowed_spaces`` but until now the
            # prompt-hint method silently fell through to «emit in
            # points». A chat-LLM mis-configured (or new chat-LLM
            # whose author picked this space) would then receive a
            # contradictory hint vs the dispatcher's actual
            # interpretation. Wire it up: image_pixels means
            # "coordinates of the input image we sent you", and the
            # max image dim is owned by screenshot_max_dim (or the
            # raw screenshot when no resize). We don't have the
            # exact image dims at prompt-build time (they depend on
            # the screenshot of the moment), so we emit a generic
            # hint and trust the model to bound by what it sees.
            return (
                "ВАЖНО про tap_at: координаты (x, y) задавай в "
                "ПИКСЕЛЯХ ИЗОБРАЖЕНИЯ, которое тебе показано (как "
                "UI-TARS/Qwen-VL-grounder). Не пересчитывай в реальный "
                "экран — это сделает worker. Не превышай размер картинки."
            )
        # points — пишем явный диапазон, чтобы модель не отправляла
        # пиксели «на всякий случай».
        if screen_w > 0 and screen_h > 0:
            return (
                f"ВАЖНО про tap_at: координаты (x, y) задавай в "
                f"point-пространстве этого устройства: x ∈ "
                f"[0, {screen_w}], y ∈ [0, {screen_h}]. НЕ пиксели."
            )
        return ""

    async def _goal_think_pass(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        screenshot_b64: str | None,
    ) -> str:
        """First pass of the PER-131-lite two-step decode for
        thinking-capable models.

        Prepends ``self._thinking_activation`` to the system prompt
        to switch the model into reasoning mode, sends the prompt
        WITHOUT ``response_format`` (so the model can emit free
        text before its final answer), then extracts the final
        answer using ``self._thinking_extract_regex``. The returned
        string is fed back into the second (constrained-JSON) pass
        so the model can lean on its own reasoning when filling the
        schema.

        Returns "" if the model errors out, returns no useful
        thinking, or the extract regex is missing / fails to match.
        The caller treats an empty return as "fall back to
        single-pass".
        """
        import re as _re
        sysprompt_with_think = (
            f"{self._thinking_activation}\n{system_prompt}"
            if self._thinking_activation else system_prompt
        )
        try:
            raw = await self.llm_client.chat(
                system=sysprompt_with_think,
                user=user_prompt,
                # PER-144: raised 1500 → 4000. Nemotron-style reasoning
                # models on real goal-decide prompts (history + elements
                # + screenshot) need >1500 tokens just to fit the
                # <think> block; with the old cap the response hits
                # finish_reason=length before the model closes
                # </think> and content arrives empty. 4000 gives the
                # tail enough breathing room to also write a JSON
                # answer after the think block — measured on Nemotron
                # 3 Nano Omni 30B-A3B and Qwen-3.6 with sane budgets.
                # If you trim this back, also lower
                # ``json_max_tokens`` in _goal_decide for symmetry.
                max_tokens=4000,
                screenshot_b64=screenshot_b64,
            )
        except Exception as exc:
            logger.warning("[scenario] thinking pass failed: %s", exc)
            return ""
        if not raw:
            return ""
        if not self._thinking_extract_regex:
            # Nothing to extract — treat the whole response as the
            # model's thinking and pass it through.
            return raw.strip()
        try:
            m = _re.search(self._thinking_extract_regex, raw, _re.DOTALL)
        except _re.error as exc:
            logger.warning(
                "[scenario] thinking_extract_regex invalid (%s); "
                "passing through raw response",
                exc,
            )
            return raw.strip()
        if not m:
            # Pattern didn't match — model probably didn't emit the
            # expected wrapper. Better to forward the whole text than
            # to discard everything.
            return raw.strip()
        # Group 1 holds the final answer; some patterns might capture
        # the thinking part instead, but that's a passport bug we
        # surface upstream rather than mask here.
        return (m.group(1) or "").strip()

    @staticmethod
    def _format_visited_actions(
        visited: set[tuple[str, str | None]],
    ) -> str:
        """PER-161: render visited_actions for the current screen as
        a one-line «уже пробовали» note. Empty string when nothing
        has been tried yet — caller skips the section then.

        Sorted output keeps the prompt diff-stable run-to-run (cache
        hits in llama.cpp), avoiding spurious re-encodes when the set
        order shuffles.
        """
        if not visited:
            return ""
        parts: list[str] = []
        for action, element_id in sorted(
            visited,
            key=lambda pair: (str(pair[0] or ""), str(pair[1] or "")),
        ):
            if element_id:
                parts.append(f"{action} «{element_id}»")
            else:
                parts.append(action)
        return ", ".join(parts)

    async def _context_pin_hint(
        self, elements_block: str, history: list[str] | None
    ) -> str | None:
        """PER-198: classify the screen and, on a PIN/secret-code screen
        with >=4 digit taps already in history, return a hard rule for
        the Planner. None when no context agent, classification fails,
        screen isn't PIN, or fewer than 4 digits entered.

        Counting heuristic: a «digit tap» is any history entry that
        mentions tap/tap_at plus a single 0-9 token (the keypad presses
        our own logs render as «tap_at … цифра 8 …» / «input … pin»).
        Deliberately loose — over-counting only makes the submit hint
        fire one step earlier, which is harmless; under-counting is the
        failure we're fixing.
        """
        structural_pin = (
            all(f"[Button] {d}" in elements_block for d in "0123456789")
            and "✏️[поле ввода" not in elements_block
        )
        result = None
        if self.context_agent is not None:
            try:
                result = await self.context_agent.classify(elements_block)
            except Exception as exc:  # never break the decision loop
                logger.debug("context classify failed: %s", exc)
        # PER-204: cache the PIN verdict so _goal_decide can stamp the
        # decision and the submit-macro fires in _run_goal_node.
        self._context_is_pin_last = bool(structural_pin or (result and result.is_pin_entry))
        if not self._context_is_pin_last:
            return None

        # PER-203 Phase 3: counting + hint text now live in the shared
        # planning.hints module (reused by the bus planner-runner).
        digit_taps = _count_digit_taps(history)
        logger.info(
            "[PER-198 context] screen=%s conf=%.2f digit_taps=%d",
            result.label, result.confidence, digit_taps,
        )
        # >=4 digits → submit; else → keypad strategy (tap digit buttons,
        # never enter_text on a canvas keypad).
        return _pin_submit_hint(digit_taps) or _pin_keypad_hint()

    def _credential_routing_hint(self) -> str | None:
        """PER-200: tell the Planner which test_data key maps to which
        code-entry screen, so it stops grabbing the wrong credential.

        The PER-198 smoke showed the model entering ``sms_code`` (0000)
        on a PIN screen instead of ``pin_code`` (8520) — the goal text
        crams four similar credentials together and the 4B model can't
        disambiguate. This static routing table is injected on every
        goal decision (cheap, no LLM) and only references keys that
        actually exist in test_data, with values MASKED (we never put
        real secrets in the prompt beyond what value_source already
        does).
        """
        # PER-203 Phase 3: delegated to shared planning.hints.
        return _credential_routing_hint_fn(set(self.test_data.keys()))

    async def _bus_goal_decide(
        self,
        *,
        goal_text: str,
        mode: str,
        success_criteria: str,
        elements: list,
        history: list[str],
        step_idx: int,
        max_steps: int,
        system_prompt: str,
        user_template: str,
        actions: list[dict],
        actions_block: str,
        test_data_block: str,
        screenshot_b64: str | None = None,
        visited_summary: str = "",
        memory_block: str = "",
        excluded_element_ids: list[str] | None = None,
        known_app_screens: list[str] | None = None,
        exclude_scroll: bool = False,
    ) -> dict[str, Any] | None:
        """PER-203 Phase 4: bus-mode replacement for ``_goal_decide``.

        Publishes ``screen.captured`` with the full screen state and
        awaits ``ground.produced`` from the runner chain (context →
        planner → grounder). Returns the canonical
        ``{done, reason, expected_next_screen, actions}`` decision with
        the grounder's coords merged into each action's ``action_args``
        (x, y) — so the EXISTING inner dispatch loop taps pre-resolved
        coordinates and runs the whole batch atomically, no per-action
        grounding, no mid-batch re-planning. None on timeout.
        """
        from explorer.bus import BusClient, Envelope, InMemoryBusClient, MsgType

        if self._bus is None:
            self._bus = BusClient(consumer_name=f"worker-{self.run_id}")
            await self._bus.connect()

        if isinstance(self._bus, InMemoryBusClient) and len(asyncio.all_tasks()) <= 1:
            logger.debug("[bus] memory bus has no active runner tasks in loop; falling back to sync _goal_decide")
            return await self._goal_decide(
                goal_text=goal_text,
                mode=mode,
                success_criteria=success_criteria,
                elements=elements,
                history=history,
                step_idx=step_idx,
                max_steps=max_steps,
                system_prompt=system_prompt,
                user_template=user_template,
                actions=actions,
                actions_block=actions_block,
                test_data_block=test_data_block,
                screenshot_b64=screenshot_b64,
                visited_summary=visited_summary,
                memory_block=memory_block,
                excluded_element_ids=excluded_element_ids,
                known_app_screens=known_app_screens,
                exclude_scroll=exclude_scroll,
            )

        payload = {
            "goal_text": goal_text,
            "mode": mode,
            "success_criteria": success_criteria,
            "elements": elements,
            "elements_block": build_elements_block(elements)[0],
            "history": history,
            "step_idx": step_idx,
            "max_steps": max_steps,
            "system_prompt": system_prompt,
            "user_template": user_template,
            "actions": actions,
            "actions_block": actions_block,
            "test_data_block": test_data_block,
            "test_data_keys": list(self.test_data.keys()),
            "visited_summary": visited_summary,
            "memory_block": memory_block,
            "excluded_element_ids": list(excluded_element_ids or []),
            "known_app_screens": list(known_app_screens or []),
            "exclude_scroll": bool(exclude_scroll),
            "screenshot_b64": screenshot_b64,
            # PER-175 Phase C: screen pixel dims so the Context Identifier
            # runner can scale OmniParser's normalized bboxes into the
            # affordance map's pixel space. Secrets (test_data values) are
            # deliberately NOT put on the bus — they stay in the worker.
            "screen_w": int(getattr(self.controller, "_width", 0) or 0),
            "screen_h": int(getattr(self.controller, "_height", 0) or 0),
        }
        await self._bus.publish(Envelope(
            run_id=str(self.run_id), step_id=step_idx,
            type=MsgType.SCREEN_CAPTURED, payload=payload,
        ))
        logger.info("[bus] published screen.captured step=%d — awaiting ground.verified", step_idx)

        import time as _time
        deadline = _time.time() + 180.0
        while _time.time() < deadline:
            got = await self._bus.consume_run_reply(
                MsgType.GROUND_VERIFIED, str(self.run_id), count=8, block_ms=5000
            )
            for _entry_id, env in got:
                if env.run_id != str(self.run_id) or env.step_id != step_idx:
                    continue
                ga = env.payload.get("grounded_actions") or env.payload.get("actions") or []
                # Merge grounder coords into action_args.x/y so the
                # existing tap_at dispatch uses them directly.
                for a in ga:
                    coords = a.get("coords")
                    if coords and len(coords) == 2:
                        aa = a.get("action_args") if isinstance(a.get("action_args"), dict) else {}
                        aa["x"], aa["y"] = coords[0], coords[1]
                        if a.get("coord_space"):
                            aa["_coord_space"] = a["coord_space"]
                        a["action_args"] = aa
                logger.info("[bus] ground.verified step=%d actions=%d", step_idx, len(ga))
                # PER-175 Phase C: deterministic keypad macro. The vision
                # Context Identifier put an affordance_map on the bus; if it
                # says this is a PIN screen and we hold the code, drive the
                # canvas keypad ourselves (tap digits in order + submit)
                # instead of trusting the planner's mechanism choice — the
                # exact fix for the cccc3333 canvas no-op loop. Secret is
                # read here worker-side; never rode the bus.
                amap_dict = env.payload.get("affordance_map") or {}
                from explorer.affordances import AffordanceMap
                from explorer.platform_adapter import (
                    keypad_macro, should_fire_keypad_macro,
                )
                amap_obj = AffordanceMap.from_dict(amap_dict)
                # PER-175 Phase C SAFETY (smoke dddd4444): fire ONLY on
                # corroborated evidence — a real keypad grid (OmniParser
                # >=6 digit keys) or a high-confidence PIN screen_type. The
                # SigLIP label alone (uniform ~0.09) fired the macro on the
                # LOGIN screen, nearly typing the PIN there. Otherwise fall
                # through to the planner — never type a secret on an
                # unverified screen.
                macro = None
                if should_fire_keypad_macro(amap_obj):
                    macro = keypad_macro(self.test_data)
                if macro:
                    logger.info(
                        "[bus] keypad macro fired (screen_type=%s conf=%.2f "
                        "keypad_keys=%d) → %d actions (digit taps + submit)",
                        amap_obj.screen_type, amap_obj.screen_confidence,
                        len(amap_obj.keypad_keys), len(macro),
                    )
                    return {
                        "done": False,
                        "reason": env.payload.get("reason"),
                        "expected_next_screen": env.payload.get("expected_next_screen"),
                        "actions": macro,
                        "context_is_pin": True,
                    }
                return {
                    "done": bool(env.payload.get("done", False)),
                    "reason": env.payload.get("reason"),
                    "expected_next_screen": env.payload.get("expected_next_screen"),
                    "actions": ga,
                    # PER-204: carry the context runner's PIN verdict so
                    # the submit-macro in _run_goal_node knows the screen
                    # type (the bus runner already appended+grounded a
                    # submit, so this is the idempotent safety net).
                    "context_is_pin": bool(env.payload.get("context_is_pin")),
                }
        logger.warning("[bus] timeout awaiting ground.produced step=%d", step_idx)
        return None

    async def _goal_decide(
        self,
        *,
        goal_text: str,
        mode: str,
        success_criteria: str,
        elements: list,
        history: list[str],
        step_idx: int,
        max_steps: int,
        system_prompt: str,
        user_template: str,
        actions: list[dict],
        actions_block: str,
        test_data_block: str,
        screenshot_b64: str | None = None,
        visited_summary: str = "",
        # PER-169: episodic memory block — already-recalled text
        # the caller wants prepended to the user prompt. Empty
        # means no memory (no graphiti / no relevant episodes).
        memory_block: str = "",
        excluded_element_ids: list[str] | None = None,
        known_app_screens: list[str] | None = None,
        exclude_scroll: bool = False,
    ) -> dict[str, Any] | None:
        """One LLM round for a goal node (PER-111 v2).

        Returns the raw decoded JSON object the model produced, or
        None on transport / parse failure (caller breaks the loop).

        ``actions`` is the workspace-curated action dictionary
        (claim_next ships it); ``actions_block`` and
        ``test_data_block`` are the pre-rendered prompt fragments.
        Schema is rebuilt per call because ``element_id`` enum
        depends on what's on screen right now — that's the whole
        point of the new contract.

        PER-119: ``screenshot_b64`` is the rendered screen as base64
        PNG. When provided, the user message is sent as a multimodal
        content array (text + image) so the LLM can ground its
        decision on the visible UI. When None we fall back to
        text-only — the AXe accessibility dump still has everything
        the model needs for screens with proper labels.
        """
        # Per-step elements block (and the live id enum the schema
        # depends on).
        elements_block, element_ids = build_elements_block(elements)
        if excluded_element_ids:
            excl_set = set(excluded_element_ids)
            filtered_ids = [eid for eid in element_ids if eid not in excl_set]
            if filtered_ids:
                element_ids = filtered_ids
                elements_block = (
                    elements_block
                    + "\n  (⛔ Исключены из выбора на этом экране, т.к. нажатие не изменило экран: "
                    + ", ".join(sorted(excl_set))
                    + ")"
                )
        history_block = (
            "\n".join(
                f"  {i + 1}. {h}" for i, h in enumerate(history[-8:])
            )
            if history else "  (пока ничего)"
        )
        # PER-161: prepend visited_actions when present. The LLM
        # already reads history; tucking the note in at the top of
        # the same block keeps the prompt template stable (no new
        # placeholder) and the model picks it up without retraining.
        if visited_summary:
            history_block = (
                f"  (на этом экране уже пробовали: {visited_summary})\n"
                + history_block
            )

        ctx_hint = await self._context_pin_hint(elements_block, history)

        test_data_keys = list(self.test_data.keys())
        effective_actions = list(actions or [])
        if exclude_scroll:
            non_scroll = [
                a for a in effective_actions
                if str((a.get("code") if isinstance(a, dict) else a) or "").lower() not in ("scroll", "swipe")
            ]
            if non_scroll:
                effective_actions = non_scroll
                elements_block = (
                    elements_block
                    + "\n  (⛔ Прокрутка scroll/swipe на этом экране отключена, т.к. экран больше не прокручивается — выбери конкретную кнопку или элемент на экране!)"
                )
        schema = build_goal_schema(
            test_data_keys=test_data_keys,
            actions=effective_actions,
            element_ids=element_ids,
            max_actions=6 if self._context_is_pin_last else 2,
        )

        user_prompt = _render_template(
            user_template,
            {
                "mode": mode,
                "goal": goal_text,
                "step_idx": str(step_idx + 1),
                "max_steps": str(max_steps),
                "success_criteria": success_criteria,
                "elements_block": elements_block,
                "actions_block": actions_block,
                "test_data_block": test_data_block,
                "history_block": history_block,
            },
        )
        if ctx_hint:
            user_prompt = ctx_hint + "\n\n" + user_prompt

        # PER-200 (loop-breaker, pure-Python slice): if the last 3
        # history entries are near-identical the agent is stuck in a
        # cycle (the «tap 8 ×5» pattern). Inject a hard «this isn't
        # working, do something DIFFERENT» rule. Cheap — no LLM call —
        # and complements the Context Identifier hint for the general
        # case (non-PIN loops too).
        loop_hint = _loop_breaker_hint(history)
        if loop_hint:
            # PER-200: when stuck, escalate to the Reflection agent for a
            # specific «try this instead» recommendation (LLM, but only
            # fires on the rare stuck-event, not every step). Falls back
            # to the static hint when reflection is unavailable / fails.
            if self.reflection_agent is not None and goal_text:
                try:
                    note = await self.reflection_agent.review(goal_text, history or [])
                except Exception as exc:
                    logger.debug("reflection review failed: %s", exc)
                    note = None
                if note is not None and note.recommendation:
                    logger.info(
                        "[PER-200 reflection] stuck=%s rec=%s",
                        note.stuck, note.recommendation[:120],
                    )
                    loop_hint = (
                        loop_hint
                        + f"\n🧭 РЕКОМЕНДАЦИЯ РЕФЛЕКСИИ: {note.recommendation}"
                    )
            user_prompt = loop_hint + "\n\n" + user_prompt

        # PER-200: credential→screen routing. Always-on (cheap) so the
        # model picks the right test_data key per screen type — the
        # direct fix for the «entered sms_code on the PIN screen» bug.
        from explorer.planning.hints import (
            session_landmarks_hint as _session_landmarks_hint,
            subgoal_navigation_hint as _subgoal_navigation_hint,
        )
        nav_hint = _subgoal_navigation_hint(goal_text, elements)
        if nav_hint:
            user_prompt = nav_hint + "\n\n" + user_prompt
        landmarks_hint = _session_landmarks_hint(known_app_screens)
        if landmarks_hint:
            user_prompt = landmarks_hint + "\n\n" + user_prompt

        cred_hint = self._credential_routing_hint()
        if cred_hint:
            user_prompt = cred_hint + "\n\n" + user_prompt

        # PER-169: episodic memory recall as a prepended block.
        # We prepend instead of using a template placeholder so the
        # legacy DB system_prompts.user template (which has no
        # {{memory_block}} marker) keeps working — agents on old
        # workspaces get the same behaviour, opt-in is "wire
        # EpisodicMemory into ScenarioRunner".
        if memory_block:
            user_prompt = (
                "Память о ранее выполненных действиях в этой цели "
                "(используй чтобы НЕ повторять уже сделанное):\n"
                f"{memory_block}\n\n"
                + user_prompt
            )

        # PER-131-lite: if the active model carries a thinking
        # passport, we split the call into two passes — first a
        # free-form reasoning pass with the activation token in the
        # system prompt and NO response_format (the model would
        # otherwise be forced to emit JSON from token #1, leaving no
        # room for the reasoning block); then a constrained JSON
        # pass with the reasoning fed back as context. Without the
        # passport (legacy / non-thinking model) we collapse to the
        # single constrained call the worker has done from day one.
        try:
            if self._supports_thinking and self._thinking_activation:
                thinking_text = await self._goal_think_pass(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    screenshot_b64=screenshot_b64,
                )
                # On a thinking-pass failure (timeout / parse error)
                # fall through to single-pass with the original
                # prompt so the run keeps making progress instead of
                # stalling on a brittle preamble.
                effective_user = (
                    user_prompt
                    if not thinking_text
                    else (
                        f"{user_prompt}\n\n"
                        f"Твои предварительные размышления:\n{thinking_text}\n\n"
                        f"Теперь сформируй окончательный JSON-ответ по схеме."
                    )
                )
            else:
                effective_user = user_prompt

            # PER-138: only ask for json_schema constrained decoding
            # when the backend can compile a grammar from it. For
            # endpoints that can't (some OpenAI-compat, Anthropic
            # API, custom adapters), drop response_format and rely
            # on parse-recovery (raw_decode tolerates trailing
            # chatter and markdown fences) plus the existing
            # anti-loop guard for shape-violating outputs.
            # PER-138 follow-up: reasoning models (Nemotron Reasoning,
            # Qwen3-Thinking) can sneak <think>…</think> into the JSON
            # pass too — 400 tokens cuts the JSON in half (real bug:
            # `"value_l` truncation on Nemotron smoke). 1500 gives
            # enough headroom both for residual reasoning and for the
            # 9-field JSON shape, including long value_literal /
            # reasoning fields.
            # PER-144 fix: thinking-capable models (Nemotron Reasoning,
            # Qwen3-Thinking) often emit `<think>…</think>` even on the
            # JSON pass that already saw the reasoning from pass #1, and
            # 1500 tokens isn't enough — the model burns through them
            # inside the second think-block and hits finish_reason=length
            # before any visible JSON. Doubled budget gives reasoning
            # models the headroom; non-thinking models almost never use
            # more than ~200 tokens for the JSON shape anyway, so the
            # ceiling-bump costs nothing in the dense-instruct case.
            json_max_tokens = 4000 if self._supports_thinking else 512
            chat_kwargs = {
                "system": system_prompt,
                "user": effective_user,
                "max_tokens": json_max_tokens,
                "screenshot_b64": screenshot_b64,
                # PER-164 followup: per-model sampling. Without this,
                # llm_client.chat() defaulted to T=0.2 for every
                # model — root cause of Gemma 4's "impulsive back-tap
                # after one wait" on loading screens. Passport now
                # forwards Gemma 4's recommended T=0.65/top_p=0.95/
                # top_k=64/min_p=0.05, Qwen-family's T=0.7/top_p=0.8/
                # top_k=20/min_p=0, etc.
                "temperature": self._sampling_temperature,
                "top_p": self._sampling_top_p,
                "top_k": self._sampling_top_k,
                "min_p": self._sampling_min_p,
            }
            if self._supports_json_schema:
                chat_kwargs["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "goal_decision",
                        "schema": schema,
                    },
                }
            resp = await self.llm_client.chat(**chat_kwargs)
        except Exception as exc:
            logger.warning("[scenario] goal LLM call failed: %s", exc)
            return None
        if not resp:
            # PER-143 follow-up: thinking-capable models (Nemotron
            # Reasoning, Qwen3-Thinking) sometimes consume the entire
            # max_tokens budget inside <think>…</think> on the JSON
            # pass and emit no visible answer before EOS. Without this
            # log the goal silently fails with ``llm_no_decision``,
            # making the issue invisible. The empty string is the
            # signal — see PER-144 for the structural fix.
            logger.warning(
                "[scenario] goal LLM returned empty response "
                "(likely all max_tokens consumed by thinking); "
                "thinking_passport=%s, json_schema=%s",
                self._supports_thinking, self._supports_json_schema,
            )
            return None

        # Even with constrained decoding the chat-template can wrap the
        # JSON in markdown fences or a leading "Answer:" prefix — strip
        # those, then use raw_decode to read exactly one balanced
        # object (immune to trailing chatter the model might add when
        # the grammar is not enforced — graceful-fallback path).
        text = resp.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S)
        start = text.find("{")
        if start < 0:
            logger.warning(
                "[scenario] goal LLM returned no JSON: %r", text[:200]
            )
            return None
        try:
            obj, _ = json.JSONDecoder().raw_decode(text[start:])
        except json.JSONDecodeError as exc:
            logger.warning(
                "[scenario] goal LLM JSON parse failed: %s; raw=%r",
                exc, text[start:start + 300],
            )
            return None

        # PER-163 retry #2: post-decode validation.
        #
        # Background: llama-server's JSON-Schema → GBNF compiler does
        # not reliably enforce per-branch ``oneOf`` constraints. The
        # PER-163 fix made base ``element_id`` nullable (so coord-only
        # ``tap_at`` can return null per the prompt), and per-branch
        # oneOf for element-targeted actions tries to pin a non-null
        # string from the enum — but the grammar compiler often
        # ignores the branch constraint. Result: model can return
        # ``action=tap`` (or input/long_press/assert) with
        # ``element_id=null`` — which then crashes ``_find_element``
        # or worse, falls through to a fake-id retry that wastes
        # max_steps.
        #
        # We catch it here, log loudly, and return None so the goal
        # loop counts the step as ``llm_no_decision`` and moves on.
        # The dispatcher will not see this malformed shape; the LLM
        # gets a fresh prompt next iteration where visited_actions
        # already covers any partial state.
        try:
            from explorer.goal_schema import _ELEMENT_TARGETED_ACTIONS
        except ImportError:
            _ELEMENT_TARGETED_ACTIONS = frozenset()
        decoded_action = (obj.get("action") or "").strip().lower()
        # done=true short-circuits the goal loop regardless of action;
        # validation only matters when the loop will actually
        # dispatch.
        if (
            not obj.get("done")
            and decoded_action in _ELEMENT_TARGETED_ACTIONS
            and obj.get("element_id") in (None, "", "null")
        ):
            logger.warning(
                "[scenario] schema-leak rejected: action=%r requires "
                "element_id, model returned null; treating as no_decision",
                decoded_action,
            )
            return None
        # PER-204: stamp the cached PIN verdict (set by _context_pin_hint
        # above) so _run_goal_node can fire the submit-macro.
        obj["context_is_pin"] = self._context_is_pin_last
        return obj

    async def _dispatch(
        self,
        action: str,
        label: str,
        value: str,
        element_id: str | None = None,
        action_args: dict[str, Any] | None = None,
    ) -> tuple[bool, str | None]:
        """Map a scenario action onto a controller call.

        PER-111 v2:
            * ``element_id`` (when provided) takes priority over
              ``label`` for element lookup. Goal-node decisions always
              carry an id; legacy linear scenarios only carry a label,
              hence the optional parameter.
            * ``action_args`` carries the structured args the LLM
              produced for direction-based / timing-based actions
              (``swipe.direction``, ``scroll.direction``, ``wait.ms``,
              ``long_press.duration_ms``). For tap / input / back /
              assert the dict is empty.
            * Every action seeded by migration 20260518_per111_v2
              (tap / input / swipe / wait / assert / long_press /
              scroll / back) has a real implementation here — no
              silent fall-through to tap, which previously made
              ``scroll`` from the LLM look like a successful step
              while actually doing the wrong thing.
        """
        args = action_args or {}

        if action == "back":
            ok = await self.controller.go_back()
            return ok, None if ok else "go_back returned False"

        # PER-137: coordinate tap and free-form text entry. Both let
        # the LLM act on UIs whose elements aren't in the accessibility
        # tree (PIN keypads, canvas-painted buttons, RN screens without
        # accessibilityIdentifier). Neither requires element_id — the
        # action argues directly with the screen, not via the AXe enum.
        if action == "tap_at":
            # PER-164: when the chat-LLM provides a
            # ``target_description``, route the coordinate decision
            # through the dedicated UI-grounder (UI-TARS et al)
            # instead of trusting the chat-LLM's own (x, y) — dense
            # general-purpose VLMs are unreliable at canvas-keypad
            # localisation (see PER-163 retry #2 smoke comparison).
            # The grounder returns its own (x, y) tagged with its
            # own coord_space (UI-TARS = ``pixels``, Molmo =
            # ``normalized_1000``, etc.), so the space used for
            # scaling depends on which model produced the number.
            target_description = (args.get("target_description") or "").strip()
            grounder_used = False
            raw_x: int
            raw_y: int
            space: str = self._tap_at_coord_space
            # Image dims used by the grounder — needed when its
            # coord_space is image_pixels so we can scale back to
            # phone logical points. Zero = unknown / not applicable.
            grounder_image_w: int = 0
            grounder_image_h: int = 0
            # Fast exact AX match when target_description names a keypad digit 0..9
            # or a visible named button (e.g. «кнопка Продолжить», «Сохранить», «ОК»).
            if target_description:
                _td_low = target_description.lower()
                _dm = re.search(
                    r"(?:цифр\w*|кнопк\w*|клавиш\w*|digit|button|key)\s*['\"«]?(\d)['\"»]?|\b(\d)\b",
                    _td_low,
                )
                _want_digit = (_dm.group(1) or _dm.group(2)) if _dm else None
                try:
                    from inspect import signature as _ax_sig
                    _cur_els = await (
                        self.controller.get_ui_elements(reuse=True, web=False)
                        if "reuse" in _ax_sig(self.controller.get_ui_elements).parameters
                        else self.controller.get_ui_elements()
                    )
                except Exception:
                    _cur_els = []
                for _ce in _cur_els or []:
                    if not isinstance(_ce, dict) or _ce.get("obscured"):
                        continue
                    if _norm_kind(_ce.get("kind") or _ce.get("type")) != "button":
                        continue
                    _clbl = str(_ce.get("label") or "").strip()
                    _cid = str(_ce.get("id") or _ce.get("test_id") or "").strip()
                    _matched = False
                    if _want_digit is not None and (_clbl == _want_digit or _cid == _want_digit):
                        _matched = True
                    elif _want_digit is None and len(_clbl) >= 2 and _clbl.lower() in _td_low:
                        _matched = True
                    if _matched:
                        _cfr = _ce.get("frame") or {}
                        if (_cfr.get("width") or 0) > 0 and (_cfr.get("height") or 0) > 0:
                            raw_x = int(_cfr.get("x", 0) + _cfr.get("width", 0) / 2)
                            raw_y = int(_cfr.get("y", 0) + _cfr.get("height", 0) / 2)
                            space = "points"
                            grounder_used = True
                            logger.info(
                                "tap_at: exact AX button %r → (%d,%d) pts (target=%r)",
                                _clbl or _cid, raw_x, raw_y, target_description,
                            )
                            break
            if not grounder_used and target_description and self._grounder is not None:
                shot: tuple[bytes, int, int] | None = None
                try:
                    shot = await self._take_screenshot_bytes()
                except Exception:
                    logger.exception(
                        "tap_at: failed to capture screenshot for grounder "
                        "— falling back to chat-LLM coords"
                    )
                if shot is not None:
                    shot_bytes, grounder_image_w, grounder_image_h = shot
                    try:
                        located = await self._grounder.locate(shot_bytes, target_description)
                    except Exception:
                        logger.exception(
                            "tap_at: grounder.locate raised — falling back to chat-LLM coords"
                        )
                        located = None
                    if located is not None:
                        raw_x = int(located.x)
                        raw_y = int(located.y)
                        space = located.coord_space
                        grounder_used = True
                        logger.info(
                            "tap_at: grounder %s → (%d,%d) space=%s image=(%d,%d) target=%r",
                            getattr(located, "raw_text", "")[:60] or "?",
                            raw_x, raw_y, space,
                            grounder_image_w, grounder_image_h,
                            target_description,
                        )
            if not grounder_used:
                if args.get("_coord_space"):
                    space = str(args.get("_coord_space")).lower()
                try:
                    raw_x = int(args.get("x"))
                    raw_y = int(args.get("y"))
                except (TypeError, ValueError):
                    return False, (
                        "tap_at requires integer x, y "
                        "(or args.target_description when a grounder is active)"
                    )
            if space == "normalized_0_1000":
                space = "normalized_1000"
            # PER-145 L1 / PER-164: scale into screen points by space.
            #   ``points``           → pass through (Gemma family)
            #   ``normalized_1000``  → 0–1000 normalized (Qwen2.5/3-VL)
            #   ``pixels``           → raw retina pixels (Nemotron)
            #   ``image_pixels``     → PER-164: pixels of the sent image,
            #                          which was resized to
            #                          screenshot_max_dim BEFORE going to
            #                          the grounder. Scale by
            #                          screen_logical / image_dim, NOT
            #                          retina factor — model never saw
            #                          retina-native pixels.
            # Screen dimensions live on the AXe controller, captured
            # at connect-time. Fall back to (raw_x, raw_y) if dims are
            # missing — better to try than to crash.
            screen_w = int(getattr(self.controller, "_width", 0) or 0)
            screen_h = int(getattr(self.controller, "_height", 0) or 0)
            scale = float(getattr(self.controller, "_scale", 1.0) or 1.0)
            if space == "normalized_1000" and screen_w > 0 and screen_h > 0:
                x = int(round(raw_x / 1000.0 * screen_w))
                y = int(round(raw_y / 1000.0 * screen_h))
            elif space == "image_pixels" and (
                grounder_image_w > 0 and grounder_image_h > 0
                and screen_w > 0 and screen_h > 0
            ):
                x = int(round(raw_x * screen_w / grounder_image_w))
                y = int(round(raw_y * screen_h / grounder_image_h))
            elif space == "pixels" and scale > 0:
                x = int(round(raw_x / scale))
                y = int(round(raw_y / scale))
            else:
                x, y = raw_x, raw_y
            tap_at_fn = getattr(self.controller, "tap_at", None)
            if not callable(tap_at_fn):
                return False, "controller has no tap_at"
            if hasattr(self.controller, "dismiss_keyboard_if_covering"):
                try:
                    await self.controller.dismiss_keyboard_if_covering(
                        {"x": x, "y": y, "width": 1, "height": 1}
                    )
                except Exception:
                    logger.warning("dismiss_keyboard_if_covering before tap_at failed", exc_info=True)
            result = await tap_at_fn(x, y)
            ok = bool(result and getattr(result, "ok", True))
            return ok, None if ok else (
                f"tap_at(raw={raw_x},{raw_y} space={space} → "
                f"pts={x},{y}) failed"
            )

        if action == "enter_text":
            # PER-143: prefer the value already resolved by the caller
            # via :func:`goal_schema.resolve_value` (which honours
            # value_source ∈ {test_data, improvised, literal}). Fall
            # back to a literal ``args.text`` only if the LLM emitted
            # the text inline without setting value_source. This keeps
            # enter_text consistent with ``input``: the model can pick
            # either contract and the runtime still gets the right
            # string — including secret-aware lookups like
            # test_data.phone → "+79051543055" (with leading prefix)
            # rather than the raw digits the LLM tends to inline.
            text = value if value else args.get("text")
            if not isinstance(text, str) or not text:
                return False, (
                    "enter_text requires non-empty text "
                    "(set value_source or args.text)"
                )
            # PER-160: enter_text was the original "free-form text
            # into the currently focused field" action, but
            # ``controller.type_text`` still routes through CDP first
            # if available — which silently bypasses native input
            # events the same way set_text_in_field did. Prefer the
            # HID-only path when the controller exposes one (real AXe
            # controller does; FakeController in tests does not, hence
            # the getattr fallback).
            hid_fn = getattr(self.controller, "type_text_via_hid", None)
            if callable(hid_fn):
                typed = await hid_fn(text)
            else:
                type_fn = getattr(self.controller, "type_text", None)
                if not callable(type_fn):
                    return False, "controller has no type_text or type_text_via_hid"
                typed = await type_fn(text)
            return bool(typed), None if typed else "type_text returned False"

        if action == "wait":
            ms = args.get("ms")
            # Controller may not implement wait_ms on every backend —
            # fall back to plain asyncio sleep so the action still
            # behaves correctly.
            wait_ms_fn = getattr(self.controller, "wait_ms", None)
            try:
                ms_int = int(ms) if ms is not None else 500
            except (TypeError, ValueError):
                ms_int = 500
            if callable(wait_ms_fn):
                ok = await wait_ms_fn(ms_int)
            else:
                await asyncio.sleep(max(0.1, min(ms_int / 1000.0, 60.0)))
                ok = True
            return bool(ok), None if ok else "wait failed"

        if action == "swipe":
            direction = (args.get("direction") or "").strip().lower()
            # Direction wins when supplied (v2 contract); coordinate
            # form is the legacy fallback for old linear scenarios
            # that encoded "x1,y1,x2,y2" in value.
            if direction:
                swipe_dir_fn = getattr(self.controller, "swipe_direction", None)
                if callable(swipe_dir_fn):
                    ok = await swipe_dir_fn(direction)
                    return bool(ok), None if ok else f"swipe {direction} failed"
                # Controller lacks swipe_direction — fall back to a
                # coordinate swipe derived from screen size if we can
                # introspect it; otherwise it's a configuration bug.
                ok = await self._fallback_directional_swipe(direction)
                return ok, None if ok else f"swipe {direction} unsupported"
            coords = self._parse_swipe(value)
            ok = await self.controller.swipe(*coords)
            return bool(ok), None if ok else "swipe returned False"

        if action == "scroll":
            direction = (args.get("direction") or "").strip().lower()
            scroll_fn = getattr(self.controller, "scroll", None)
            if callable(scroll_fn) and direction:
                ok = await scroll_fn(direction)
                return bool(ok), None if ok else f"scroll {direction} failed"
            # Fall back through swipe_direction with the same arg —
            # iOS treats them the same at the gesture layer.
            swipe_dir_fn = getattr(self.controller, "swipe_direction", None)
            if callable(swipe_dir_fn) and direction:
                ok = await swipe_dir_fn(direction)
                return bool(ok), None if ok else f"scroll {direction} failed"
            return False, "scroll unsupported (no scroll/swipe_direction)"

        if action == "assert":
            # Soft check: present in current elements? Lookup uses
            # the same retry loop as actions so async screens settle.
            element = await self._find_element(label, element_id=element_id)
            target = element_id or label
            return (element is not None,
                    None if element is not None else f"element {target!r} not found")

        # Below: actions that target a specific element on screen.
        element = await self._find_element(label, element_id=element_id)
        if element is None:
            target = element_id or label
            return False, (
                f"element {target!r} not found after {_LOOKUP_RETRIES} tries"
            )

        if action == "long_press":
            duration_ms = args.get("duration_ms") or 800
            long_press_fn = getattr(self.controller, "long_press", None)
            frame = element.get("frame") or {}
            try:
                cx = int(frame.get("x", 0)) + int(frame.get("width", 0)) // 2
                cy = int(frame.get("y", 0)) + int(frame.get("height", 0)) // 2
            except (TypeError, ValueError):
                cx, cy = None, None
            if callable(long_press_fn):
                ok = await long_press_fn(cx, cy, duration_ms)
                return bool(ok), None if ok else "long_press failed"
            return False, "long_press unsupported by controller"

        if action in ("input", "type"):
            test_id = element.get("test_id") or element.get("identifier")
            elem_label = element.get("label") or label or ""
            # PER-160: the user-facing path. Tap the field so iOS brings
            # up the keyboard, wait until it is on-screen, then send
            # HID keystrokes — same code path a real fingertip takes.
            # This is the only way to find keyboard-related bugs
            # (overlay covering field, broken onChange handler, missing
            # custom keyboard, anti-fraud rejecting non-native input)
            # and the only way React/iOS state updates correctly on
            # apps that listen to UIControlEventEditingChanged rather
            # than reading the field value at submit-time.
            #
            # Strict opt-out: ``action_args.bypass_keyboard=true`` keeps
            # the old set_text_in_field path for the rare cases where
            # the keyboard genuinely cannot be brought up (custom IME,
            # canvas-rendered field, headless flow).
            bypass = bool(args.get("bypass_keyboard"))
            kbd_fn = getattr(
                self.controller, "tap_field_and_type_via_keyboard", None
            )
            elem_frame = element.get("frame") if isinstance(element, dict) else None
            elem_cur_val = str(element.get("value") or "") if isinstance(element, dict) else ""
            elem_is_web = bool(element.get("web")) if isinstance(element, dict) else False
            if not bypass and callable(kbd_fn) and (test_id or elem_label or elem_frame):
                from inspect import signature as _kbd_sig
                try:
                    _kparams = _kbd_sig(kbd_fn).parameters
                    supports_frame = "frame" in _kparams
                    supports_cur = "current_value" in _kparams
                    supports_web = "is_web" in _kparams
                except (TypeError, ValueError):
                    supports_frame = False
                    supports_cur = False
                    supports_web = False
                kbd_kwargs: dict[str, Any] = {}
                if supports_frame:
                    kbd_kwargs["frame"] = elem_frame
                if supports_cur:
                    kbd_kwargs["current_value"] = elem_cur_val
                if supports_web:
                    kbd_kwargs["is_web"] = elem_is_web
                ok, reason = await kbd_fn(test_id, elem_label, value, **kbd_kwargs)
                return bool(ok), None if ok else (
                    reason or "keyboard input returned False"
                )
            # Bypass / legacy path — write the value through CDP or
            # AXe set-text. Faster, but does NOT trigger native input
            # events. See PER-160 for why this is opt-in now.
            #
            # The real AXe controller's signature is
            # set_text_in_field(test_id, label, text) — three args.
            # The test FakeController uses two (test_id, text). Resolve
            # at call time by introspecting the param count so both
            # work without forking the dispatcher.
            from inspect import signature
            try:
                params = signature(self.controller.set_text_in_field).parameters
                arity = len([
                    p for p in params.values()
                    if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
                ])
            except (TypeError, ValueError):
                arity = 2  # err on the side of the simpler signature
            if test_id or elem_label:
                if arity >= 3:
                    ok = await self.controller.set_text_in_field(
                        test_id or "", elem_label, value
                    )
                else:
                    ok = await self.controller.set_text_in_field(
                        test_id or elem_label, value
                    )
                return bool(ok), (
                    None if ok else "set_text_in_field returned False"
                )
            # No usable identifier — fall back to tap-then-type. Uses
            # the resolved element's label as the tap target so the
            # AXe controller can find it the same way.
            tapped = await self.controller.tap_by_label(elem_label)
            if not tapped or not getattr(tapped, "ok", True):
                return False, "tap before type failed"
            typed = await self.controller.type_text(value)
            return typed, None if typed else "type_text returned False"

        if action in ("tap", "click", "press"):
            test_id = (element.get("test_id") or element.get("identifier")) if isinstance(element, dict) else None
            elem_frame = element.get("frame") if isinstance(element, dict) else None
            elem_type = (element.get("type") or element.get("kind")) if isinstance(element, dict) else None
            tap_target = (element.get("label") if isinstance(element, dict) else None) or label or ""
            explicit_test_id = test_id if (test_id and test_id != tap_target) else None
            if hasattr(self.controller, "dismiss_keyboard_if_covering"):
                try:
                    if await self.controller.dismiss_keyboard_if_covering(elem_frame):
                        # Re-resolve element frame after keyboard slide-down animation
                        refreshed = await self._find_element(tap_target, element_id=element_id or test_id)
                        if isinstance(refreshed, dict) and refreshed.get("frame"):
                            elem_frame = refreshed.get("frame")
                except Exception:
                    logger.warning("dismiss_keyboard_if_covering failed", exc_info=True)
            _did_scroll = False
            if (
                isinstance(elem_frame, dict)
                and hasattr(self.controller, "needs_scroll")
                and hasattr(self.controller, "scroll_into_view")
            ):
                try:
                    if self.controller.needs_scroll(elem_type, elem_frame):
                        scrolled_frame = await self.controller.scroll_into_view(
                            elem_type, tap_target or None, test_id, elem_frame
                        )
                        if isinstance(scrolled_frame, dict):
                            elem_frame = scrolled_frame
                            _did_scroll = True
                except Exception:
                    logger.debug("scroll_into_view before tap skipped", exc_info=True)
            is_switch = _norm_kind(elem_type) == "switch"
            unique_tid = bool(element.get("_unique_test_id", True)) if isinstance(element, dict) else True
            is_axe_ctrl = isinstance(self.controller, AXeExplorerClient)
            if (
                not is_axe_ctrl
                and not is_switch
                and not _did_scroll
                and explicit_test_id
                and unique_tid
                and hasattr(self.controller, "tap_by_id")
            ):
                result = await self.controller.tap_by_id(explicit_test_id)
                if result and getattr(result, "ok", True) and getattr(result, "error", None) is None:
                    return True, None
            if (
                not is_switch
                and isinstance(elem_frame, dict)
                and (elem_frame.get("width") or 0) > 0
                and (elem_frame.get("height") or 0) > 0
                and hasattr(self.controller, "tap_at")
            ):
                cx = int(round(float(elem_frame.get("x", 0)) + float(elem_frame.get("width", 0)) / 2.0))
                cy = int(round(float(elem_frame.get("y", 0)) + float(elem_frame.get("height", 0)) / 2.0))
                sw = int(getattr(self.controller, "_width", 0) or 430)
                sh = int(getattr(self.controller, "_height", 0) or 932)
                if 0 <= cx <= sw and 0 <= cy <= sh:
                    result = await self.controller.tap_at(cx, cy)
                    if result and getattr(result, "ok", True) and getattr(result, "error", None) is None:
                        if is_axe_ctrl and explicit_test_id:
                            self.controller._last_focused_test_id = explicit_test_id
                        return True, None
            if not _did_scroll and explicit_test_id and hasattr(self.controller, "tap_by_id"):
                result = await self.controller.tap_by_id(explicit_test_id)
                if result and getattr(result, "ok", True) and getattr(result, "error", None) is None:
                    return True, None
            result = await self.controller.tap_by_label(tap_target)
            ok = bool(result and getattr(result, "ok", True) and getattr(result, "error", None) is None)
            return ok, None if ok else (getattr(result, "error", None) or "tap_by_label returned not-ok")

        # Unknown action — treat as soft failure rather than silently
        # tapping. The LLM would otherwise see "OK" for an action the
        # worker can't actually perform, which corrupts its history.
        return False, f"unsupported action {action!r}"

    async def _fallback_directional_swipe(self, direction: str) -> bool:
        """Compute a vertical/horizontal swipe from screen dimensions
        when the controller lacks a direction-aware swipe. Falls back
        on a fixed 300px swipe in the screen centre if we don't know
        the size."""
        w = getattr(self.controller, "_width", None) or 390
        h = getattr(self.controller, "_height", None) or 844
        cx, cy = w // 2, h // 2
        delta = min(w, h) // 3
        coords_by_dir = {
            "up": (cx, cy + delta, cx, cy - delta),
            "down": (cx, cy - delta, cx, cy + delta),
            "left": (cx + delta, cy, cx - delta, cy),
            "right": (cx - delta, cy, cx + delta, cy),
        }
        coords = coords_by_dir.get(direction.lower())
        if not coords:
            return False
        try:
            ok = await self.controller.swipe(*coords)
        except AttributeError:
            return False
        return bool(ok)

    async def _find_element(
        self, label: str, element_id: str | None = None
    ) -> dict | None:
        """Look the element up on the current screen, with retries to
        absorb settle-after-navigation timing.

        PER-111 v2: when ``element_id`` is provided, it takes priority
        — the LLM picks element_id from a constrained enum of stable
        AXe identifiers, so an exact id match is the most reliable
        lookup path. ``label`` is the human-readable fallback used by
        legacy scenarios that only carry text labels and by free
        exploration.
        """
        if not label and not element_id:
            return None
        from inspect import signature as _find_sig
        try:
            _find_accepts_reuse = "reuse" in _find_sig(self.controller.get_ui_elements).parameters
        except (TypeError, ValueError):
            _find_accepts_reuse = False

        def _with_uniqueness(matched: dict, all_els: list[dict]) -> dict:
            tid = matched.get("test_id") or matched.get("identifier")
            if not tid:
                return matched
            cnt = sum(
                1 for e in all_els
                if isinstance(e, dict) and (e.get("test_id") or e.get("identifier")) == tid
            )
            out = dict(matched)
            out["_unique_test_id"] = (cnt <= 1)
            return out

        for attempt in range(_LOOKUP_RETRIES):
            try:
                elements = await asyncio.wait_for(
                    self.controller.get_ui_elements(reuse=(attempt == 0))
                    if _find_accepts_reuse
                    else self.controller.get_ui_elements(),
                    timeout=10,
                )
            except (asyncio.TimeoutError, Exception) as exc:  # noqa: BLE001
                logger.warning(
                    "[scenario] get_ui_elements failed (attempt %d): %s",
                    attempt + 1, exc,
                )
                await asyncio.sleep(_LOOKUP_DELAY_SEC)
                continue
            # Pass 1: exact id-first match (stable across re-renders & disambiguated rows).
            if element_id:
                for el in elements:
                    if el.get("id") == element_id:
                        return _with_uniqueness(el, elements)
                # Pass 1b: if a coordinate-suffixed synthetic id drifted by a few points
                # between snapshots (e.g. _180 -> _182), match by prefix + closest Y.
                m_sfx = re.match(r"^(.+)_(-?\d+)$", element_id)
                if m_sfx:
                    pref, target_y_s = m_sfx.group(1), int(m_sfx.group(2))
                    pref_matches: list[tuple[int, dict]] = []
                    for el in elements:
                        eid_s = str(el.get("id") or "")
                        m_el = re.match(r"^(.+)_(-?\d+)$", eid_s)
                        if m_el and m_el.group(1) == pref:
                            pref_matches.append((abs(int(m_el.group(2)) - target_y_s), el))
                    if pref_matches:
                        pref_matches.sort(key=lambda item: item[0])
                        if pref_matches[0][0] <= 48:
                            return _with_uniqueness(pref_matches[0][1], elements)
                for el in elements:
                    if el.get("test_id") == element_id or el.get("identifier") == element_id:
                        return _with_uniqueness(el, elements)
            # Pass 2: label fallback for legacy scenarios.
            if label:
                for el in elements:
                    if (el.get("label") or "").strip().lower() == label.strip().lower():
                        return _with_uniqueness(el, elements)
                    if el.get("test_id") and el.get("test_id") == label:
                        return _with_uniqueness(el, elements)
            await asyncio.sleep(_LOOKUP_DELAY_SEC)
        return None

    @staticmethod
    def _parse_swipe(value: str) -> tuple[int, int, int, int]:
        """Parse "x1,y1,x2,y2" out of the step value, with a sensible
        default upward swipe in the middle of a typical phone."""
        parts = [p.strip() for p in (value or "").split(",")]
        if len(parts) == 4:
            try:
                return tuple(int(p) for p in parts)  # type: ignore[return-value]
            except ValueError:
                pass
        return (200, 600, 200, 200)  # default: swipe up

    async def _emit(self, event: dict) -> None:
        if self.event_callback is None:
            return
        try:
            await self.event_callback(event)
        except asyncio.CancelledError:
            # Task cancellation from above must propagate so the
            # asyncio runtime can unwind cleanly.
            raise
        except Exception as exc:
            # PER-110 follow-up: when the backend tells us the run is
            # in a terminal state (409 → RunCancelled), the worker's
            # outer loop is responsible for tearing down. If we swallow
            # the exception here, the goal loop and the rest of the
            # scenario keep spinning forever — that's what produced the
            # "stuck after cancel" hang during the demo. We don't
            # import RunCancelled to avoid a circular dep with worker.py,
            # so detect by class name.
            if type(exc).__name__ == "RunCancelled":
                raise
            logger.exception(
                "[scenario] event callback failed (event=%s)",
                event.get("type"),
            )
