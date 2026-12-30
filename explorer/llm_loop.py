"""LLM-driven exploration loop.

The LLM is the brain: it sees the screenshot + element list on every
step and decides what to do next. No PUCT formulas, no heuristics.

Flow:
    1. Capture screenshot + elements
    2. Send to LLM: "What do you see? What should we do next?"
    3. LLM returns: {action, element_index, value, reasoning}
    4. Execute the action
    5. Record the transition
    6. Repeat
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from explorer.models import (
    ActionDetail,
    ActionType,
    ElementKind,
    ElementSnapshot,
    GraphEdge,
    ScreenNode,
)

logger = logging.getLogger("explorer.llm_loop")

# Settle delay after an action (tap/input) before re-capturing the
# screen. Lets the app finish navigating / animating. Configurable
# via TA_SETTLE_DELAY env var for very slow / very fast apps.
SETTLE_DELAY = float(os.environ.get("TA_SETTLE_DELAY", "3.0"))

# AXe CLI binary — resolved via env var / PATH / Homebrew fallback in
# axe_client (single source of truth). Imported here so the few direct
# subprocess callsites in this file use the same resolved path instead
# of maintaining their own copy.
from explorer.axe_client import AXE as AXE_BIN  # noqa: E402

# Labels that classify an element as a "navigate-back" affordance.
# Used by the force-break and fallback paths to skip back buttons
# when looking for a NEW thing to poke — otherwise the agent would
# pick "Назад" as its "untried element" and walk straight out of
# the screen it was trying to explore.
#
# Curated to language-universal back labels only — anything app-
# specific belongs in workspace settings, not in code. Notable
# previous entries removed:
#   "Вход" — that's "Log in", not a back button (legacy bug)
#   "Профиль" — that's a Profile tab, not a back button (legacy bug)
NAV_BACK_LABELS: frozenset[str] = frozenset({
    "Back", "Назад",
    "<", "‹",
    "Close", "Закрыть",
    "Cancel", "Отмена",
})

# How many suspect actions to accumulate before flushing the batch to
# the defect detector. Smaller = defects appear faster; larger = fewer
# LLM calls. Override via TA_DEFECT_BATCH_SIZE.
_DEFECT_BATCH_SIZE = int(os.environ.get("TA_DEFECT_BATCH_SIZE", "5"))


def _looks_suspicious(
    *,
    action_type: str,
    moved: bool,
    element: "ElementSnapshot",
    value: str | None,
) -> bool:
    """Heuristic: is this step worth running through the defect detector?

    Skip ~80% of "happy path" actions (tap → screen changed) so the LLM
    only spends cycles on the interesting ones. Trade-off: we'll miss
    defects on screens that look fine but actually have hidden bugs.
    For a demo where ~3 steps/min was the bottleneck, that's the right
    call.
    """
    # Action didn't move us — a tap on a non-interactive button or an
    # input that the form rejected. Both are interesting.
    if not moved:
        return True
    # Input action — even when we did move, the model may have accepted
    # invalid input (PBT mode is specifically about catching this).
    if action_type == "input":
        return True
    # Long-text input is also interesting (potential overflow / XSS).
    if value and len(value) > 100:
        return True
    return False

EventCallback = Callable[[dict], None | Awaitable[None]]

SYSTEM_PROMPT = """You are an AI agent exploring a mobile app. Your goal is to discover ALL screens and features of the app by interacting with UI elements.

On each step you see:
1. A list of interactive elements on the current screen (buttons, text fields, switches, etc.)
2. The block "Available test data" (only when the workspace has configured values for this run)
3. What you already filled / already tried on this screen
4. A history of your previous actions

You must respond with a JSON object:
{
    "reasoning": "Brief explanation of what you see and why you chose this action",
    "action": "tap" or "input",
    "element_index": 0,
    "value": "text to type for input — or null to let the system pick a sensible default"
}

How to pick `value` for an input action:
- If "Available test data" lists a key that matches the field (login / email / password / phone / sms_code / pin_code / name / fio / search / etc.), use THAT exact value.
- NEVER invent or fabricate credentials, phone numbers, emails, logins, passwords, SMS codes, or PIN codes when "Available test data" does not provide a matching entry — skip filling unauthenticated credential fields rather than guessing fake values.

General exploration rules:
- If you see a login/registration form AND matching credentials exist in "Available test data", fill in the fields from "Available test data" and tap the submit button.
- If you see a system popup (Save Password, Allow Notifications, icon change notice), dismiss it by tapping "Allow" / "Not Now" / "Cancel" / "OK".
- After logging in successfully, explore ALL buttons and navigation elements.
- Prefer untapped buttons over already-explored ones.
- Go DEEPER into the app — don't stay on one screen.

Developer / test-stand panels:
- Some test-stand builds provide a debug / developer authorisation screen (e.g. opened via "Switch to test", showing "Environment type", "FT*", "Login", "x-feature-name", "idpl", "Готово").
- NEVER switch "Environment type" to "Production". Keep the test stand environment (e.g. "FT7").
- If "Available test data" contains a test user login (e.g. `login` / `test_login` / `username`), enter it into the "Login" field on that panel and tap "Готово" / "Done" / "Применить" to authenticate on the test stand. Otherwise exit the panel via "Готово" / "Назад".

Avoiding infinite loops on forms:
- Before you `input` into a text field, CHECK the "Already filled on this screen" block. If the field is already filled with the value you intended, DO NOT input again — pick a DIFFERENT empty field, or tap the submit / "Готово" / "Далее" / "Получить" button.
- Use the "stable id" of the screen as your anchor — the screen name can drift between turns even when nothing real changed. If the stable id repeats, you are on the SAME screen, even if the name looks different.
- A modal/popup that appears after you input ANYTHING is most likely a validation overlay. Close it ONCE, then proceed with the NEXT empty field — do NOT re-fill what you just entered.
- "element_index" is recomputed every step — DO NOT memorise indexes. Always re-read the element label before deciding.

IMPORTANT: Respond with ONLY the JSON object, no other text."""


class LLMExplorationLoop:
    """LLM-driven exploration: the model decides every action."""

    def __init__(
        self,
        controller: Any,
        app_bundle_id: str,
        llm_base_url: str = "http://localhost:8080",
        llm_model: str = "embeddings",
        max_steps: int = 200,
        event_callback: EventCallback | None = None,
        capture_retries: int = 5,
        capture_retry_delay: float = 2.0,
        rag_enabled: bool = False,
        rag_base_url: str = "http://localhost:8000",
        rag_token: str = "",
        test_data: dict[str, str] | None = None,
        scenarios: list[dict] | None = None,
        max_steps_per_screen: int = 20,
        defect_detection_enabled: bool = True,
        defect_llm_base_url: str | None = None,
        defect_callback: "Callable[[dict], Awaitable[None]] | None" = None,
        run_id: str | None = None,
        pbt_enabled: bool = False,
        vision_enabled: bool = True,
    ) -> None:
        self.controller = controller
        self.app_bundle_id = app_bundle_id
        self.llm_url = llm_base_url.rstrip("/")
        self.llm_model = llm_model
        self.max_steps = max_steps
        self.event_callback = event_callback
        # Whether to attach the screen's screenshot to LLM "what next"
        # calls (PER-22). Defaults to ON because both Gemma 4 and Qwen
        # 3.5 are vision-capable through llama-server's mmproj sidecar.
        # Override per-call via the TA_LLM_VISION env var.
        self.vision_enabled = vision_enabled
        self.capture_retries = capture_retries
        self.capture_retry_delay = capture_retry_delay
        self.rag_enabled = rag_enabled
        self.rag_base_url = rag_base_url.rstrip("/")
        self.rag_token = rag_token
        # Test data entries — {key: value}. The agent is told about these in
        # the system prompt and should prefer them over generic placeholders
        # when filling form fields. Example: {"email": "test@example.com"}.
        self.test_data: dict[str, str] = test_data or {}
        # Set of screen names already used in this run. Lets the
        # vision-naming step keep names unique by re-prompting or
        # appending a suffix when a duplicate is suggested.
        self._used_screen_names: set[str] = set()

        # Cycle detector: watches recent transitions and surfaces a
        # toolbox of escape strategies when the agent gets stuck.
        from explorer.loop_breaker import CycleDetector
        self._cycle_detector = CycleDetector()
        # When set, the next call to _build_system_prompt appends the
        # loop-breaking instructions ONCE, then clears itself.
        self._loop_break_addendum: str | None = None
        # Set by the cycle detector when a WARN escalated to FORCE.
        # On the next iteration we skip the LLM call entirely and
        # pick an unused element from the current screen. Cleared
        # after one forced step.
        self._force_break: bool = False
        # Per-screen set of (element_kind, element_label) we've already
        # tried. Used both for the forced-break fallback AND for the
        # "already done" hint in the user prompt so the LLM stops
        # re-tapping the same element after every popup dismissal.
        self._tried_per_screen: dict[str, set[tuple[str, str]]] = {}
        # Per-screen map of {field_label -> last value entered}. Lets
        # the user prompt remind the LLM "you already filled ФИО with
        # 'Test User'", so it doesn't re-input the same value when a
        # modal dialog pops up and gets dismissed (debug bank build
        # triggers a validation overlay on every input). The screen_id
        # is the stable structural fingerprint, not the LLM's name —
        # so 'Деньги' / 'ФИО' / 'Авторизация' that share the same
        # structural shape resolve to the same bucket.
        self._filled_per_screen: dict[str, dict[str, str]] = {}
        # FormFiller from form_filler.py — classifies a field by its
        # label/test_id and returns a sensible value (uses test_data
        # if a matching key is present). Loaded lazily so we don't
        # crash if test_data is None.
        from explorer.form_filler import FormFiller
        self._form_filler = FormFiller(test_data=test_data or {}, pbt_enabled=pbt_enabled)

        # Suspect-action queue for batched defect detection. Each entry
        # is a snapshot of the step's context that we'll pass to the
        # detector when we drain the queue. Drained every _DEFECT_BATCH_SIZE
        # entries — see _enqueue_defect_check.
        self._defect_queue: list[dict] = []
        # Background tasks spawned by the detector — kept around so we
        # can cancel them cleanly at run end if the user aborts.
        self._defect_tasks: list[asyncio.Task] = []
        # Pre-scripted scenarios to execute before free exploration. Each is
        # {id, title, steps: [{screen_name, action, element_label, value?, ...}]}.
        # The agent walks them in order (with {{test_data.key}} substitution),
        # then falls back to free exploration for remaining steps.
        self.scenarios: list[dict] = scenarios or []
        # Budget cap: if the agent spends more than this many consecutive steps
        # on the same screen_id, we force-move it away. Prevents "LLM burns all
        # tokens typing 1, 2, 3, ... into a number field" (Garri's concern at
        # the demo). Default 20 ~ enough for typical form fill + submit.
        self.max_steps_per_screen = max_steps_per_screen
        self._current_screen_step_count = 0

        # Defect detector: after each action, ask a separate LLM call whether
        # what we observed is a real defect (vs infra noise) and rank it.
        # Defects are posted to the backend and surface in the Defects tab.
        self.defect_callback = defect_callback
        self.run_id = run_id
        self._defect_detector = None
        if defect_detection_enabled and defect_llm_base_url:
            from explorer.defect_detector import DefectDetector
            self._defect_detector = DefectDetector(
                llm_base_url=defect_llm_base_url,
                model="rag-chat",
            )

        # Property-based testing: when enabled, the agent's system prompt
        # includes per-field-type variants (empty / overflow / XSS / SQL
        # injection / unicode) so the LLM systematically probes form
        # validation. The DefectDetector then catches "app accepted invalid
        # input" as a validation defect.
        self.pbt_enabled = pbt_enabled

        self.screens: dict[str, ScreenNode] = {}
        self.edges: list[GraphEdge] = []
        self.action_log: list[dict] = []
        self._history: list[str] = []  # human-readable action history for LLM context
        self._tried_fallbacks: set[str] = set()  # elements tried when LLM unavailable

        self._step = 0
        self._current_screen_id = ""
        self._consecutive_no_new = 0  # count steps with no new discoveries

    def _substitute_test_data(self, text: str) -> str:
        """Replace {{test_data.KEY}} placeholders with configured values.

        Logs ``unresolved placeholder`` warnings (PER-21) when the
        regex matches a key that isn't in ``self.test_data`` — those
        get returned as the literal placeholder string and would
        otherwise silently flow into the LLM prompt as junk text."""
        import re
        if not text or "{{" not in text:
            return text

        unresolved: list[str] = []

        def _repl(match: "re.Match[str]") -> str:
            key = match.group(1).strip()
            if key not in self.test_data:
                unresolved.append(key)
                return match.group(0)
            return self.test_data[key]

        # Supports {{test_data.email}} and shorthand {{email}}
        text = re.sub(r"\{\{\s*test_data\.(\w+)\s*\}\}", _repl, text)
        text = re.sub(r"\{\{\s*(\w+)\s*\}\}", _repl, text)
        if unresolved:
            # One log per substitution batch, not per match — keeps the
            # log readable when a long step uses several placeholders.
            logger.warning(
                "[scenario] unresolved placeholders: %s — left as literals "
                "in the prompt; add them to workspace test_data",
                ", ".join(sorted(set(unresolved))),
            )
        return text

    @staticmethod
    def _pbt_prompt_section() -> str:
        """Block of PBT instructions appended to SYSTEM_PROMPT when enabled.

        The per-type variant list is rendered from form_filler.BUILTIN_VARIANTS
        — the single source of truth for default field values across the
        explorer. Adding a new category there (e.g. a new "ddos" probe for
        password fields) makes it appear here automatically; no parallel
        copy of the variant table lives in this module.
        """
        from explorer.form_filler import BUILTIN_VARIANTS

        def _summarise(value: str) -> str:
            """Compact representation for the prompt — long strings become
            'a*N' notation, short strings get quoted."""
            if not value:
                return '""  (empty)'
            if len(value) > 40 and len(set(value)) <= 2:
                # Looks like a repeat (e.g. "a" * 1000)
                char = value[0]
                return f'"{char}"*{len(value)}'
            return f'"{value}"' if len(value) <= 60 else f'"{value[:57]}..." ({len(value)} chars)'

        type_lines: list[str] = []
        for field_type, variants in BUILTIN_VARIANTS.items():
            # Skip the "valid" variant in the prompt — that's the happy
            # path used for form fill, not a probe. Probes are the rest.
            probes = [(v, cat) for v, cat in variants if cat != "valid"]
            if not probes:
                continue
            probe_text = "; ".join(f"{cat}={_summarise(v)}" for v, cat in probes)
            type_lines.append(f"- {field_type}: {probe_text}")

        variants_block = "\n".join(type_lines)

        return f"""
## PBT (property-based testing) MODE — ENABLED

For every text field you encounter, systematically probe its validation.
After entering a valid value and successfully moving forward, COME BACK
to the form (use the back button) and try the next variant. Repeat until
you've covered the categories below.

Per-field-type variants to try:
{variants_block}

After entering each variant, click submit/proceed and observe.
DEFECTS to flag (the DefectDetector will pick these up):
- App ACCEPTED clearly invalid input (validation broken) — P1 validation defect
- App CRASHED on long input or special chars — P0 crash
- Form looks broken / fields disappear — UI defect"""

    def _build_system_prompt(self) -> str:
        """Build the system prompt, injecting test_data and scenario plans.

        When test_data is configured we tell the model about keys so it prefers
        them over generic placeholders. When scenarios are configured we list
        the upcoming scripted steps so the model anchors its actions to them
        before exploring freely. When PBT is enabled, validation-probing
        instructions are appended.
        """
        extras: list[str] = []

        if self.test_data:
            extras.append("")
            extras.append("## Available test data (prefer these over generic defaults)")
            extras.append("")
            extras.append("When filling form fields, use these values whenever the field matches:")
            extras.append("")
            for key, value in self.test_data.items():
                extras.append(f"- `{key}` = `{value}`")
            extras.append("")
            extras.append(
                "For example, if you see an email field and `email` is listed above, "
                "use THAT value instead of the fallback `test@test.com`."
            )

        if self.scenarios:
            extras.append("")
            extras.append("## Scenarios already executed before you started (context only)")
            extras.append("")
            extras.append(
                "The deterministic ScenarioRunner has already attempted these steps. "
                "Use the list as context — DO NOT repeat them. Pick up free "
                "exploration from wherever the app is right now."
            )
            for sc in self.scenarios:
                extras.append("")
                extras.append(f"### Scenario: {sc.get('title', '(untitled)')}")
                for i, step in enumerate(sc.get("steps", []), 1):
                    screen = step.get("screen_name", "")
                    action = step.get("action", "tap")
                    element = step.get("element_label", "")
                    value = self._substitute_test_data(step.get("value", "") or "")
                    expected = step.get("expected_result", "")
                    parts = [f"{i}."]
                    if screen:
                        parts.append(f"[{screen}]")
                    parts.append(f"{action}")
                    if element:
                        parts.append(f'"{element}"')
                    if value:
                        parts.append(f'with value "{value}"')
                    if expected:
                        parts.append(f"→ expect: {expected}")
                    extras.append("  " + " ".join(parts))

        if self.pbt_enabled:
            extras.append(self._pbt_prompt_section())

        # One-shot toolbox: appended only on the next prompt after the
        # cycle detector flagged a loop. Cleared immediately so the LLM
        # doesn't see it twice.
        if self._loop_break_addendum:
            extras.append(self._loop_break_addendum)
            self._loop_break_addendum = None

        if not extras:
            return SYSTEM_PROMPT
        return SYSTEM_PROMPT + "\n".join(extras)

    async def run(self) -> dict:
        await self._emit({"type": "status_change", "new_status": "running"})

        print(">>> Waiting for app to settle (2s)...", flush=True)
        await asyncio.sleep(2.0)

        screen = await self._capture()
        self._current_screen_id = screen.screen_id
        self.screens[screen.screen_id] = screen
        await self._emit_screen(screen, step=0)

        print(f">>> Initial: {screen.name!r} ({len(screen.interactive_elements)} elements)", flush=True)

        prev_screen_id = self._current_screen_id
        while self._step < self.max_steps:
            self._step += 1
            step = self._step

            screen = await self._capture()
            self.screens[screen.screen_id] = screen

            # Per-screen budget: if we've spent too many steps on the same
            # screen, force a "go back" to unstick the agent. Prevents LLM
            # from burning tokens on pathological loops (e.g. "let me try
            # entering numbers 1..1000 in this number field").
            if screen.screen_id == prev_screen_id:
                self._current_screen_step_count += 1
            else:
                self._current_screen_step_count = 1
            prev_screen_id = screen.screen_id

            if self._current_screen_step_count > self.max_steps_per_screen:
                msg = (
                    f"Лимит {self.max_steps_per_screen} шагов на одном экране "
                    f"исчерпан — принудительно возвращаемся назад"
                )
                print(f">>> [Step {step}] {msg}", flush=True)
                await self._emit({"type": "log", "step_idx": step, "message": msg})
                await self._go_back()
                self._current_screen_step_count = 0
                continue

            self._current_screen_id = screen.screen_id
            elements = screen.interactive_elements

            if not elements:
                # Screen may still be loading OR a system popup is blocking.
                # Strategy:
                #   1. Wait + retry several times
                #   2. If still 0 elements — send screenshot to LLM and ask
                #      what it sees and where to tap
                for retry in range(self.capture_retries):
                    print(
                        f"    [wait] No elements (attempt {retry + 1}/{self.capture_retries}), "
                        f"waiting {self.capture_retry_delay}s...",
                        flush=True,
                    )
                    await asyncio.sleep(self.capture_retry_delay)
                    screen = await self._capture()
                    self.screens[screen.screen_id] = screen
                    self._current_screen_id = screen.screen_id
                    elements = screen.interactive_elements
                    if elements:
                        print(f"    [wait] Found {len(elements)} elements on retry {retry + 1}", flush=True)
                        break

                if not elements:
                    # Last resort: ask LLM what it sees on the screenshot
                    print(f"    [vision] Asking LLM about blank screen...", flush=True)
                    tap_coords = await self._ask_llm_about_blank_screen()
                    if tap_coords:
                        tx, ty = tap_coords
                        print(f"    [vision] LLM says tap ({tx}, {ty})", flush=True)
                        try:
                            await asyncio.wait_for(
                                self.controller.tap_at(tx, ty), timeout=5
                            )
                            await asyncio.sleep(2)
                            screen = await self._capture()
                            self.screens[screen.screen_id] = screen
                            self._current_screen_id = screen.screen_id
                            elements = screen.interactive_elements
                            if elements:
                                print(f"    [vision] After tap: {len(elements)} elements!", flush=True)
                        except Exception:
                            pass

                if not elements:
                    print(f">>> [Step {step}] Still no elements, swiping back", flush=True)
                    await self._swipe_back()
                    continue

            # Forced cycle-break: previous iteration ESCALATED to force.
            # Skip the LLM entirely and pick an element the agent hasn't
            # tried on this screen. If everything's been tried, go back.
            decision = None
            if self._force_break:
                self._force_break = False
                tried = self._tried_per_screen.setdefault(
                    self._current_screen_id, set(),
                )
                chosen_idx: int | None = None
                for i, el in enumerate(elements):
                    label = (el.label or "").strip()
                    if label in NAV_BACK_LABELS:
                        continue
                    key = (el.kind.value if hasattr(el.kind, "value") else str(el.kind), label)
                    if key not in tried:
                        chosen_idx = i
                        break
                if chosen_idx is not None:
                    chosen_el = elements[chosen_idx]
                    is_text_field = chosen_el.kind == ElementKind.TEXT_FIELD
                    # Leave value=null so the main execution path resolves
                    # it through FormFiller (single source). Force-break
                    # used to hand-pick "test@test.com"/"password123"/None
                    # which (a) duplicated the FormFiller lookup chain in
                    # two places and (b) left every non-email/password
                    # field with None — making force-break input a no-op.
                    decision = {
                        "action": "input" if is_text_field else "tap",
                        "element_index": chosen_idx,
                        "value": None,
                        "reasoning": "Force cycle-break: picking an element I haven't tried on this screen yet.",
                    }
                    print(
                        f">>> [Step {step}] FORCE-BREAK: picking untried element {chosen_idx} ({chosen_el.label!r})",
                        flush=True,
                    )
                else:
                    # Everything tried — swipe up to reveal hidden elements,
                    # then let the next iteration resume normal behaviour.
                    print(f">>> [Step {step}] FORCE-BREAK: all tried, swiping up", flush=True)
                    try:
                        await self._swipe("up")
                    except Exception:
                        pass
                    continue

            # Ask LLM what to do (unless force-break already decided)
            if decision is None:
                decision = await self._ask_llm(screen, elements)
            if decision is None:
                # Fallback: tap first untried element, SKIPPING back buttons
                for i, el in enumerate(elements):
                    label = (el.label or "").strip()
                    # Skip back/navigation buttons in fallback
                    if label in NAV_BACK_LABELS:
                        continue
                    tkey = f"{screen.screen_id}|{el.kind}|{label}"
                    if tkey not in self._tried_fallbacks:
                        self._tried_fallbacks.add(tkey)
                        # Leave value=null. The main execution path
                        # resolves it through FormFiller so this fallback
                        # doesn't duplicate the lookup chain.
                        decision = {
                            "action": "input" if el.kind == ElementKind.TEXT_FIELD else "tap",
                            "element_index": i,
                            "value": None,
                            "reasoning": "LLM unavailable, trying next element (skip back buttons)",
                        }
                        break
                if decision is None:
                    self._consecutive_no_new += 1
                    if self._consecutive_no_new >= 15:
                        print(f">>> [Step {step}] All screens explored ({len(self.screens)} screens). Stopping.", flush=True)
                        await self._emit({
                            "type": "log", "step_idx": step,
                            "message": f"Исследование завершено: все найденные экраны ({len(self.screens)}) полностью обследованы.",
                        })
                        break
                    print(f">>> [Step {step}] No untried elements, going back", flush=True)
                    await self._go_back()
                    continue

            # LLM JSON sometimes ships `null` for fields the model
            # didn't decide on — ``dict.get(key, default)`` returns
            # the explicit None in that case, not ``default``. Coerce
            # types here so downstream comparisons (``elem_idx < 0``,
            # ``action_type.lower()``) never trip on NoneType.
            raw_action = decision.get("action") or "tap"
            action_type = str(raw_action).lower()
            raw_idx = decision.get("element_index")
            try:
                elem_idx = int(raw_idx) if raw_idx is not None else 0
            except (TypeError, ValueError):
                logger.warning(
                    "LLM returned unparseable element_index=%r — defaulting to 0",
                    raw_idx,
                )
                elem_idx = 0
            value = decision.get("value")
            reasoning = decision.get("reasoning", "")

            # Clamp index
            if elem_idx < 0 or elem_idx >= len(elements):
                elem_idx = 0

            element = elements[elem_idx]
            before = self._current_screen_id

            # If the LLM signalled an input but didn't pick a value,
            # delegate to FormFiller — the single source of truth for
            # default field values. FormFiller's lookup chain is:
            #   1. workspace test_data[field_type]
            #   2. workspace test_data alias (login/username/pwd/...)
            #   3. BUILTIN_VARIANTS[field_type] generic placeholder
            # The LLM is told explicitly in the system prompt to return
            # null rather than invent a value — this keeps the run
            # reproducible across model calls and avoids one model
            # typing "Test User" while another types "John Doe".
            if action_type == "input" and (value is None or not str(value).strip()):
                try:
                    value = self._form_filler.get_valid_value_for(element)
                    if value is not None:
                        print(
                            f"    [form_filler] resolved {element.label!r} from test_data",
                            flush=True,
                        )
                    else:
                        print(
                            f"    [form_filler] no test_data granted for {element.label!r} — skipping input",
                            flush=True,
                        )
                        action_type = "tap"
                except Exception:
                    logger.warning(
                        "FormFiller could not resolve a value for %r — skipping input",
                        element.label,
                        exc_info=True,
                    )
                    value = None
                    action_type = "tap"

            # Redact sensitive values in the step log line — passwords
            # and secret tokens must not appear in stdout or persisted
            # log lines (audit PER-104 #6). Non-sensitive values (ФИО,
            # phone, search query) stay visible for diagnostics.
            from explorer.form_filler import redact_value as _redact
            log_value = _redact(element, value) if value else None
            print(
                f"\n>>> [Step {step}/{self.max_steps}] "
                f"{screen.name!r}: {action_type} on [{elem_idx}] {element.label!r}"
                + (f" = {log_value!r}" if log_value else "")
                + f"\n    Reasoning: {reasoning}",
                flush=True,
            )

            # Execute
            if action_type == "input" and value is not None:
                await self._input_text(element, value)
            else:
                await self._tap(element)

            # Remember what we did on this screen. Two parallel buckets:
            #   _tried_per_screen[scr] = {(kind, label), ...} — so the
            #     force-break path (and the LLM, via the user prompt)
            #     can see what's already been poked.
            #   _filled_per_screen[scr] = {label: value, ...} — so the
            #     LLM stops re-inputting the same value into the same
            #     field after a modal dialog pops up and gets closed.
            try:
                el_kind = (
                    element.kind.value
                    if hasattr(element.kind, "value")
                    else str(element.kind)
                )
                el_label = (element.label or "").strip()
                self._tried_per_screen.setdefault(before, set()).add(
                    (el_kind, el_label)
                )
                if action_type == "input" and value is not None:
                    field_key = (
                        el_label
                        or element.test_id
                        or f"index_{elem_idx}"
                    )
                    self._filled_per_screen.setdefault(before, {})[
                        field_key
                    ] = value
            except Exception:  # pragma: no cover — defensive
                # Tracking is best-effort; never let it kill the run.
                logger.debug("tried/filled tracking failed", exc_info=True)

            await asyncio.sleep(SETTLE_DELAY)

            # Observe result
            new_screen = await self._capture()
            is_new = new_screen.screen_id not in self.screens
            self.screens[new_screen.screen_id] = new_screen
            self._current_screen_id = new_screen.screen_id

            # Record
            edge = GraphEdge(
                source_screen_id=before,
                target_screen_id=new_screen.screen_id,
                action=ActionDetail(
                    action_type=ActionType.INPUT if action_type == "input" else ActionType.TAP,
                    target_label=element.label,
                    target_test_id=element.test_id,
                    input_text=value,
                ),
            )
            self.edges.append(edge)

            # RAG verification (if enabled)
            rag_result = None
            if self.rag_enabled:
                rag_result = await self._check_rag(
                    source_screen=screen.name,
                    action=action_type,
                    element_label=element.label,
                    value=value,
                    target_screen=new_screen.name,
                    element=element,
                )

            # action_log persists to disk + is emitted to the backend.
            # Use the redacted form for sensitive fields; the verbatim
            # value never lives anywhere except memory + the actual
            # input_text on the GraphEdge (which the backend stores
            # but never logs verbatim either after PER-104 #6 fix).
            self.action_log.append({
                "step": step,
                "source_screen": before,
                "target_screen": new_screen.screen_id,
                "element": element.label,
                "action": action_type,
                "value": log_value,
                "reasoning": reasoning,
                "is_new_screen": is_new,
                "rag_result": rag_result,
            })

            # Update history for LLM context. The history is fed back
            # into the next prompt — the LLM doesn't need to see the
            # actual secret to make decisions (knowing "I entered a
            # password" is enough), so redact here too.
            result_desc = f"→ NEW screen '{new_screen.name}'" if is_new else \
                          f"→ screen '{new_screen.name}'" if new_screen.screen_id != before else \
                          "→ same screen (no change)"
            self._history.append(
                f"Step {step}: {action_type} '{element.label}'"
                + (f" value='{log_value}'" if log_value else "")
                + f" {result_desc}"
            )
            # Keep last 20 history items
            if len(self._history) > 20:
                self._history = self._history[-20:]

            # Emit screen event (backend uses it to track visit_count)
            await self._emit_screen(new_screen, step=step, is_new=is_new)

            if is_new:
                print(f"    → NEW: {new_screen.name!r}", flush=True)
                self._consecutive_no_new = 0  # reset — found something new
            elif new_screen.screen_id != before:
                print(f"    → Known: {new_screen.name!r}", flush=True)
                self._consecutive_no_new = 0
            else:
                print(f"    → Same screen", flush=True)

            # Timeline (PER-25): pass the before- and after-screenshots
            # plus the LLM's one-line reasoning. ``before`` is the screen
            # we captured before the action (already has screenshot_b64
            # cached on screen / ``screen``); ``after`` is new_screen.
            #
            # PER-36: also pack the RAG verdict (top match snippet +
            # distance) into a structured shape. Score is 1 - distance
            # so larger = more confident, matching how the UI labels it.
            verdict_payload: dict | None = None
            if rag_result and rag_result.get("matches"):
                top = rag_result["matches"][0]
                dist = float(top.get("distance", 1.0))
                verdict_payload = {
                    "matched": dist < 0.7,
                    "score": round(max(0.0, 1.0 - dist), 3),
                    "snippet": (top.get("text") or "")[:300],
                    "document_id": top.get("document_id"),
                    "document_title": top.get("document_title"),
                }
            await self._emit_edge(
                edge,
                step=step,
                screenshot_before_b64=screen.screenshot_b64,
                screenshot_after_b64=new_screen.screenshot_b64,
                llm_reasoning=reasoning or None,
                rag_verdict=verdict_payload,
                element=element,
            )

            # Cycle detection — two-stage:
            #   warn  → prompt gets a toolbox of strategies for next turn
            #   force → we take over, pick an unused element ourselves
            _is_form_action = str(action_type or "").lower() in ("input", "enter_text", "type", "keypad_input")
            _act_sig = f"{action_type}|{element.test_id or element.label or ''}"
            self._cycle_detector.record(
                before,
                new_screen.screen_id,
                action_sig=_act_sig,
                is_form_fill=_is_form_action,
            )
            verdict = self._cycle_detector.check(step)
            if verdict.is_stuck:
                from explorer.loop_breaker import render_toolbox_for_prompt
                # Substitute pretty screen names for the raw hashes in the
                # user-facing message. The prompt addendum for the LLM
                # keeps the analyser text as-is (it's already decent).
                pretty_ids = [
                    (self.screens[sid].name if sid in self.screens else sid[:8])
                    for sid in verdict.offending_ids
                ]
                if verdict.pattern_kind == "self_loop":
                    user_message = (
                        f"🔁 Агент застрял: уже {verdict.repeat_count} раз "
                        f"подряд не смог уйти с экрана «{pretty_ids[0]}»."
                    )
                elif verdict.pattern_kind == "ping_pong" and len(pretty_ids) == 2:
                    user_message = (
                        f"🔁 Агент застрял: {verdict.repeat_count} раз "
                        f"прыгает между «{pretty_ids[0]}» и «{pretty_ids[1]}»."
                    )
                else:
                    user_message = f"🔁 Агент застрял: {verdict.pattern_description}"
                if verdict.escalation == "force":
                    user_message += " Беру управление на себя — пробую новые элементы."
                else:
                    user_message += " Предлагаю модели выбрать стратегию выхода."
                await self._emit({
                    "type": "log",
                    "step_idx": step,
                    "message": user_message,
                })

                if verdict.escalation == "warn":
                    # Soft mode: nudge the LLM with a toolbox next turn.
                    self._loop_break_addendum = render_toolbox_for_prompt(
                        verdict.suggested_strategies,
                        verdict.pattern_description,
                    )
                else:
                    # Hard mode: the warn didn't help. Override the agent
                    # plan on the next iteration by picking an unused
                    # element from the current screen ourselves.
                    self._force_break = True

            # Defect detection — three optimisations layered on top of the
            # original "every step gets classified" approach:
            #
            # B. SUSPECT FILTER. Most steps are "fine" (LLM tap → screen
            #    changed → done). We only run the classifier when something
            #    looks worth a second look:
            #      • action=input on a screen that didn't change (validation
            #        likely rejected — could be correct OR could be a bug)
            #      • action=tap that didn't move us (broken button)
            #      • screen still on the same hash after >1 different actions
            # A. PARALLEL. We spawn create_task and return immediately;
            #    the next agent step starts without waiting for verdict.
            #    Defects appear in the UI a few seconds late but the run
            #    speeds up roughly 2x.
            # D. BATCHING. Suspect events accumulate in self._defect_queue;
            #    every N steps we drain them in one LLM call. Cuts overhead
            #    on long runs.
            if self._defect_detector is not None and self.defect_callback is not None:
                if _looks_suspicious(
                    action_type=action_type,
                    moved=is_new or new_screen.screen_id != before,
                    element=element,
                    value=value,
                ):
                    self._enqueue_defect_check(
                        step=step,
                        action_type=action_type,
                        element=element,
                        value=value,
                        screen_before=screen,
                        screen_after=new_screen,
                        rag_snippet=rag_result if self.rag_enabled else None,
                    )

            if step % 3 == 0 or is_new:
                await self._emit_stats()

        await self._emit_stats()

        # Drain any remaining suspect entries that didn't reach the
        # batch threshold. We wait for ALL background detector tasks
        # before returning so the UI gets the final defect verdicts.
        if self._defect_queue:
            tail = self._defect_queue
            self._defect_queue = []
            self._defect_tasks.append(asyncio.create_task(self._process_defect_batch(tail)))
        if self._defect_tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*self._defect_tasks, return_exceptions=True),
                    timeout=60,
                )
            except asyncio.TimeoutError:
                logger.warning("Some defect detection tasks didn't finish in 60s")

        print(f"\n>>> Done: {len(self.screens)} screens, {len(self.edges)} edges", flush=True)
        return {"screens": len(self.screens), "edges": len(self.edges), "steps": self._step}

    # ─────────────────── LLM ───────────────────

    async def _ask_llm(
        self, screen: ScreenNode, elements: list[ElementSnapshot]
    ) -> dict | None:
        """Send current screen state to LLM, get back a decision."""
        # Build element list for the prompt
        elem_lines = []
        for i, el in enumerate(elements):
            kind = el.kind.value if hasattr(el.kind, "value") else str(el.kind)
            label = el.label or "(no label)"
            test_id = f" [id={el.test_id}]" if el.test_id else ""
            # el.value can carry the previously-typed text (the a11y
            # tree often leaks it). Redact sensitive fields before the
            # value is shown to the LLM — otherwise a password we
            # filled earlier would be sent to the model on every
            # subsequent prompt.
            from explorer.form_filler import redact_value as _redact
            redacted_value = _redact(el, el.value) if el.value else ""
            value = f" value='{redacted_value}'" if redacted_value else ""
            elem_lines.append(f"  {i}. [{kind}] '{label}'{test_id}{value}")

        elements_text = "\n".join(elem_lines)

        history_text = "\n".join(self._history[-10:]) if self._history else "No previous actions"

        # Stable structural fingerprint of the current screen. The
        # LLM-assigned ``screen.name`` is unreliable (the model renames
        # the same screen between calls — 'Деньги' / 'ФИО' /
        # 'Авторизация'); ``screen_id`` is a SHA-256 of the structural
        # element list, so it stays the same even when a popup briefly
        # appeared and got dismissed. Surfacing it gives the LLM an
        # anchor independent of its own naming inconsistency.
        screen_id_short = (screen.screen_id or "")[:8] if screen.screen_id else "?"

        # What we've already done on THIS structural screen — the LLM
        # often forgets it filled a field after a popup dismissal,
        # then re-enters the same value. Render the filled-fields map
        # and the tried-elements list so it sees its own past actions
        # cleanly, not just buried in the textual history.
        filled = self._filled_per_screen.get(self._current_screen_id, {})
        tried = self._tried_per_screen.get(self._current_screen_id, set())
        already_filled_text = (
            "\n".join(f"  - '{lbl}' = '{val}'" for lbl, val in filled.items())
            if filled
            else "  (nothing yet)"
        )
        already_tried_text = (
            "\n".join(f"  - [{kind}] '{lbl}'" for kind, lbl in sorted(tried))
            if tried
            else "  (nothing yet)"
        )

        user_prompt = f"""Current screen: '{screen.name or 'unnamed'}' (stable id: {screen_id_short})
Screens discovered so far: {len(self.screens)}

Interactive elements:
{elements_text}

Already filled on this screen (do NOT re-input these unless you want to change them):
{already_filled_text}

Already tried on this screen (prefer untried elements; re-tap only if you have a clear reason):
{already_tried_text}

Recent history:
{history_text}

What should I do next? Respond with JSON only."""

        # Vision payload (PER-22): if the screen carries a screenshot
        # AND the per-loop ``vision_enabled`` flag (or the global env
        # override) is on, send the screenshot as an OpenAI vision
        # content-list. This catches visual bugs (cropped text, wrong
        # icons, contrast issues) that don't show up in the a11y tree.
        # Skipped for screens without a screenshot — the loop falls
        # back to the text-only prompt.
        import os as _os
        env_vision = _os.environ.get("TA_LLM_VISION")
        if env_vision is not None:
            vision_on = env_vision.strip().lower() in ("1", "true", "yes", "on")
        else:
            vision_on = bool(getattr(self, "vision_enabled", True))
        screenshot_b64 = screen.screenshot_b64 if vision_on else None
        if screenshot_b64:
            user_msg_content: Any = [
                {"type": "text", "text": user_prompt},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{screenshot_b64}",
                    },
                },
            ]
        else:
            user_msg_content = user_prompt

        try:
            async with httpx.AsyncClient(timeout=60.0, trust_env=False) as client:
                resp = await client.post(
                    f"{self.llm_url}/v1/chat/completions",
                    json={
                        "model": self.llm_model,
                        "messages": [
                            {"role": "system", "content": self._build_system_prompt()},
                            {"role": "user", "content": user_msg_content},
                        ],
                        "max_tokens": 256,
                        "temperature": 0.3,
                        # Force pure JSON output — no markdown fences,
                        # no thinking tags, just the JSON object
                        "response_format": {"type": "json_object"},
                    },
                )
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
                print(f"    [LLM raw] {content[:200]}", flush=True)

                # Strip thinking tags if present (Gemma 4 thinking mode)
                if "<think>" in content and "</think>" in content:
                    content = content[content.index("</think>") + len("</think>"):]

                # Parse JSON from response (handle markdown code fences)
                content = content.strip()
                if content.startswith("```"):
                    content = content.split("\n", 1)[1] if "\n" in content else content
                    content = content.rsplit("```", 1)[0]
                if "{" in content:
                    start = content.index("{")
                    # Handle truncated JSON (max_tokens cut off the closing brace)
                    try:
                        end = content.rindex("}") + 1
                    except ValueError:
                        # Force-close the JSON
                        content += '"}'
                        end = len(content)
                    json_str = content[start:end]
                    try:
                        return json.loads(json_str)
                    except json.JSONDecodeError:
                        # Try minimal extraction: just action + element_index
                        import re
                        action_m = re.search(r'"action"\s*:\s*"(\w+)"', json_str)
                        idx_m = re.search(r'"element_index"\s*:\s*(\d+)', json_str)
                        val_m = re.search(r'"value"\s*:\s*"([^"]*)"', json_str)
                        if action_m:
                            return {
                                "action": action_m.group(1),
                                "element_index": int(idx_m.group(1)) if idx_m else 0,
                                "value": val_m.group(1) if val_m else None,
                                "reasoning": "(parsed from truncated response)",
                            }
                        print(f"    [LLM] Unparseable JSON: {json_str[:100]}", flush=True)
                else:
                    print(f"    [LLM] No JSON in response: {content[:100]}", flush=True)

        except Exception as e:
            logger.warning("LLM call failed: %s", e)
            # Fallback: tap first untapped button
            return {
                "action": "tap",
                "element_index": 0,
                "reasoning": f"LLM unavailable ({e}), tapping first element",
            }

        return None

    # ─────────────────── RAG verification ───────────────────

    async def _check_rag(
        self,
        source_screen: str,
        action: str,
        element_label: str | None,
        value: str | None,
        target_screen: str,
        element: ElementSnapshot | None = None,
    ) -> dict | None:
        """Query the knowledge base to verify if the action result matches spec.

        Returns {matches: [...], violation: bool, message: str} or None on error.

        ``value`` is rendered in the prompt — redact when the element
        is sensitive (password / token). RAG can still answer "did
        the user enter a password" without the literal secret in the
        query text, which would otherwise be persisted in vector
        store request logs.
        """
        from explorer.form_filler import redact_value as _redact
        safe_value = _redact(element, value) if (element and value) else value
        query = (
            f"User performed '{action}' on '{element_label or 'element'}' "
            f"on screen '{source_screen}'. "
            f"{'Entered: ' + repr(safe_value) + '. ' if safe_value else ''}"
            f"Result: navigated to '{target_screen}'. "
            f"Is this expected behavior?"
        )
        # PER-35: collect doc allow-list across all currently-active
        # scenarios. If any scenario carries `rag_document_ids`, the
        # search is restricted to that union; if none do, we fall back
        # to whole-corpus search (legacy behaviour).
        doc_ids: list[str] = []
        for sc in self.scenarios:
            for d in (sc.get("rag_document_ids") or []):
                if d not in doc_ids:
                    doc_ids.append(str(d))
        payload = {"query": query, "top_k": 3}
        if doc_ids:
            payload["document_ids"] = doc_ids
        try:
            async with httpx.AsyncClient(timeout=15.0, trust_env=False) as client:
                resp = await client.post(
                    f"{self.rag_base_url}/api/admin/knowledge/query",
                    headers={"Authorization": f"Bearer {self.rag_token}"},
                    json=payload,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    matches = data.get("matches", [])
                    if matches:
                        # Found relevant docs — emit as log
                        top = matches[0]
                        await self._emit({
                            "type": "log",
                            "step_idx": self._step,
                            "message": f"RAG: найдено {len(matches)} совпадений в базе знаний. "
                                       f"Ближайшее: \"{top.get('text', '')[:80]}...\" "
                                       f"(расстояние: {top.get('distance', '?'):.3f})",
                        })
                        return data
        except Exception as e:
            logger.debug("RAG check failed: %s", e)
        return None

    # ─────────────────── Vision fallback ───────────────────

    async def _ask_llm_about_blank_screen(self) -> tuple[int, int] | None:
        """When AXe sees 0 elements, send screenshot to LLM and ask what to do.

        The LLM may see a system popup (Save Password, Allow Notifications)
        that's invisible to the accessibility tree. It responds with
        coordinates to tap.
        """
        # Get screenshot as base64
        screenshot_b64 = None
        try:
            screenshot_b64 = await asyncio.wait_for(
                self.controller.take_screenshot(), timeout=10
            )
        except Exception:
            pass

        prompt = (
            "The screen has 0 interactive elements detected by accessibility tools. "
            "This usually means a SYSTEM POPUP is blocking the screen. "
            "Common iOS system popups:\n"
            "- 'Save Password?' with buttons 'Not Now' (left) and 'Save' (right)\n"
            "- 'Allow Notifications?' with 'Don't Allow' and 'Allow'\n"
            "- Permission dialogs with 'OK' or 'Cancel'\n\n"
            "Based on the screenshot, tell me where to tap to dismiss the popup.\n"
            "Respond with JSON: {\"x\": 100, \"y\": 300, \"reasoning\": \"I see Save Password popup, tapping Not Now\"}\n"
            "If you don't see a popup, respond: {\"x\": 0, \"y\": 0, \"reasoning\": \"No popup visible\"}"
        )

        messages = [
            {"role": "system", "content": "You analyze mobile app screenshots. Respond with JSON only."},
            {"role": "user", "content": []}
        ]

        if screenshot_b64:
            messages[1]["content"] = [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{screenshot_b64}"}},
                {"type": "text", "text": prompt},
            ]
        else:
            messages[1]["content"] = prompt

        try:
            async with httpx.AsyncClient(timeout=60.0, trust_env=False) as client:
                resp = await client.post(
                    f"{self.llm_url}/v1/chat/completions",
                    json={
                        "model": self.llm_model,
                        "messages": messages,
                        "max_tokens": 300,
                        "temperature": 0.1,
                    },
                )
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
                # Strip thinking tags
                if "<think>" in content and "</think>" in content:
                    content = content[content.index("</think>") + len("</think>"):]
                content = content.strip()
                if content.startswith("```"):
                    content = content.split("\n", 1)[1] if "\n" in content else content
                    content = content.rsplit("```", 1)[0]
                print(f"    [vision] LLM response: {content[:300]}", flush=True)

                if "{" in content:
                    start = content.index("{")
                    end = content.rindex("}") + 1 if "}" in content else len(content)
                    json_str = content[start:end]
                    if not json_str.endswith("}"):
                        json_str += "}"
                    data = json.loads(json_str)
                    x = int(data.get("x", 0))
                    y = int(data.get("y", 0))
                    reasoning = data.get("reasoning", "")
                    print(f"    [vision] Reasoning: {reasoning}", flush=True)
                    if x > 0 and y > 0:
                        return (x, y)
        except Exception as e:
            print(f"    [vision] LLM call failed: {e}", flush=True)

        return None

    # ─────────────────── Actions ───────────────────

    async def _tap(self, element: ElementSnapshot) -> None:
        center = element.get_center()
        if center:
            x, y = center
            try:
                await asyncio.wait_for(self.controller.tap_at(x, y), timeout=10)
            except Exception as e:
                print(f"    ! Tap failed: {e}", flush=True)

    async def _input_text(self, element: ElementSnapshot, text: str) -> None:
        """Clear field and paste new text via clipboard.

        React Native controlled components DON'T see AXe HID keyboard
        input in their state — visually text appears but onChange never
        fires, so on submit the field is "empty". Clipboard paste (Cmd+V)
        DOES fire onChange, so we use: Cmd+A → pbcopy → Cmd+V.
        """
        center = element.get_center()
        if not center:
            return
        x, y = center
        udid = getattr(self.controller, '_udid', '')
        try:
            # 1. Tap to focus the field
            await asyncio.wait_for(self.controller.tap_at(x, y), timeout=5)
            await asyncio.sleep(0.5)

            # 2. Select all existing text (Cmd+A)
            if udid:
                await _axe_cmd_a(udid)
                await asyncio.sleep(0.3)

            if text:
                # 3. Copy new value to simulator clipboard
                proc = await asyncio.create_subprocess_exec(
                    "xcrun", "simctl", "pbcopy", udid,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                await proc.communicate(input=text.encode())
                await asyncio.sleep(0.2)

                # 4. Paste (Cmd+V) — this fires React's onChange
                await _axe_cmd_v(udid)
                await asyncio.sleep(0.3)
            else:
                # Empty string = test empty field: delete the selection
                if udid:
                    await _axe_key(udid, "42")  # Backspace
        except Exception as e:
            print(f"    ! Input failed: {e}", flush=True)

    async def _swipe_back(self) -> None:
        """iOS back gesture: swipe from left edge to right."""
        try:
            await asyncio.wait_for(
                self.controller.swipe(10, 400, 250, 400), timeout=5
            )
            await asyncio.sleep(SETTLE_DELAY)
            screen = await self._capture()
            self.screens[screen.screen_id] = screen
            self._current_screen_id = screen.screen_id
            print(f"    ← Swiped back to: {screen.name!r}", flush=True)
        except Exception as e:
            print(f"    ! Swipe back failed: {e}", flush=True)

    async def _go_back(self) -> None:
        """Try swipe-back gesture. Only relaunch as absolute last resort."""
        # Try swipe back 3 times
        for _ in range(3):
            before = self._current_screen_id
            await self._swipe_back()
            if self._current_screen_id != before:
                return  # successfully went back

        # Swipe didn't change screen — relaunch as last resort
        print("    ← Swipe didn't work, relaunching...", flush=True)
        try:
            await self.controller.terminate_app(self.app_bundle_id)
            await asyncio.sleep(1)
            await self.controller.launch_app(self.app_bundle_id)
            await asyncio.sleep(3)
            screen = await self._capture()
            self.screens[screen.screen_id] = screen
            self._current_screen_id = screen.screen_id
        except Exception:
            pass

    # ─────────────────── Capture ───────────────────

    async def _capture(self) -> ScreenNode:
        from explorer.analyzer import analyze_screen
        try:
            elements = await asyncio.wait_for(
                self.controller.get_ui_elements(), timeout=10
            )
            # Pavel's complaint: "у некоторых экранов нет скриншотов".
            # Root cause: a single take_screenshot() failure left the
            # screen permanently without a thumbnail. Retry up to 3
            # times with backoff before giving up — most failures are
            # transient (simctl io transient locks, etc.).
            screenshot = None
            for attempt in range(3):
                try:
                    screenshot = await asyncio.wait_for(
                        self.controller.take_screenshot(), timeout=15
                    )
                    if screenshot:
                        break
                except Exception as exc:
                    logger.warning(
                        "Screenshot attempt %d/3 failed: %s", attempt + 1, exc,
                    )
                if attempt < 2:
                    await asyncio.sleep(0.5 * (attempt + 1))
            return analyze_screen(elements=elements, screenshot_b64=screenshot)
        except Exception as e:
            return ScreenNode(screen_id=f"error_{hash(str(e))}")

    # ─────────────────── Events ───────────────────

    async def _emit(self, event: dict) -> None:
        if self.event_callback is None:
            return
        try:
            result = self.event_callback(event)
            if asyncio.iscoroutine(result):
                await result
        except Exception:
            pass

    def _enqueue_defect_check(
        self, *, step: int, action_type: str, element: ElementSnapshot,
        value: str | None, screen_before: ScreenNode, screen_after: ScreenNode,
        rag_snippet: str | None,
    ) -> None:
        """Push a suspect step into the defect queue. Drains in batches."""
        self._defect_queue.append({
            "step": step,
            "action_type": action_type,
            "element_label": element.label or "",
            "value": value,
            "screen_before_name": screen_before.name,
            "screen_after_name": screen_after.name,
            "screen_after_id": screen_after.screen_id,
            "screenshot_path": getattr(screen_after, "screenshot_path", None),
            "elements_before": len(screen_before.interactive_elements),
            "elements_after": len(screen_after.interactive_elements),
            "rag_snippet": rag_snippet,
        })
        if len(self._defect_queue) >= _DEFECT_BATCH_SIZE:
            # Spawn flush in the background; the agent loop continues
            # immediately. The task references the current snapshot of
            # the queue, then we clear it.
            batch = self._defect_queue
            self._defect_queue = []
            task = asyncio.create_task(self._process_defect_batch(batch))
            self._defect_tasks.append(task)
            # Garbage-collect finished tasks so the list doesn't grow.
            self._defect_tasks = [t for t in self._defect_tasks if not t.done()]

    async def _process_defect_batch(self, batch: list[dict]) -> None:
        """Classify each suspect entry and post defects for real findings."""
        if self._defect_detector is None or self.defect_callback is None:
            return
        for entry in batch:
            try:
                verdict = await self._defect_detector.classify(
                    action=entry["action_type"],
                    element_label=entry["element_label"],
                    value=entry["value"],
                    screen_name_before=entry["screen_before_name"],
                    screen_name_after=entry["screen_after_name"],
                    element_count_before=entry["elements_before"],
                    element_count_after=entry["elements_after"],
                    spec_snippet=entry["rag_snippet"],
                )
            except Exception:
                logger.exception("Defect classification crashed for step %s", entry["step"])
                continue
            if not verdict or not verdict.is_defect or verdict.is_infra:
                continue
            print(
                f"    ⚠ DEFECT [{verdict.priority}] {verdict.title}",
                flush=True,
            )
            try:
                await self.defect_callback({
                    "run_id": self.run_id,
                    "step_idx": entry["step"],
                    "screen_id_hash": entry["screen_after_id"],
                    "screen_name": entry["screen_after_name"],
                    "priority": verdict.priority,
                    "kind": verdict.kind,
                    "title": verdict.title,
                    "description": verdict.description,
                    "screenshot_path": entry["screenshot_path"],
                    "llm_analysis_json": {
                        "action": entry["action_type"],
                        "element": entry["element_label"],
                        "value": entry["value"],
                        "before": entry["screen_before_name"],
                        "after": entry["screen_after_name"],
                    },
                })
            except Exception:
                logger.exception("Defect post failed for step %s", entry["step"])

    async def _emit_screen(self, node: ScreenNode, *, step: int, is_new: bool = True) -> None:
        # Never use the raw hash as a fallback name — it leaks into the UI as
        # gibberish (e.g. "Обнаружил «4f53cda1»"). analyze_screen now always
        # returns a meaningful name (app_label or "Главный экран"), but if a
        # caller bypasses it we still mask the hash here.
        name = (node.name or "").strip() or "Главный экран"

        # For new screens we want a unique human-readable name. Strategy:
        #   1. Ask vision LLM (if we have a screenshot). The prompt already
        #      lists used names — the model should pick something new.
        #   2. If the model still returns a duplicate, ask AGAIN with an
        #      explicit instruction — "name X is taken, pick a different
        #      descriptor (e.g. 'ред.' vs 'просмотр')". Gives a second
        #      semantic attempt before we fall back to a counter.
        #   3. If still a dupe, append "(2)", "(3)" as last resort.
        # No-screenshot path: skip straight to step 3.
        if is_new:
            if node.screenshot_b64:
                await self._emit({
                    "type": "log",
                    "step_idx": step,
                    "message": f"🤖 Выбираю название для экрана «{name}»…",
                })
                try:
                    better = await self._name_screen_with_vision(node, fallback=name)
                    if better:
                        name = better
                    # Second pass if the first suggestion collides. Usually
                    # happens when the analyzer had already supplied a common
                    # name (e.g. "Профиль") that the vision model latched
                    # onto. Re-ask with a tougher constraint.
                    if name in self._used_screen_names:
                        retry = await self._name_screen_with_vision(
                            node,
                            fallback=name,
                            forbidden=name,
                        )
                        if retry and retry not in self._used_screen_names:
                            name = retry
                except Exception as exc:
                    logger.warning("vision naming failed: %s", exc)
            # Numeric suffix as final fallback — prefer this over a raw
            # duplicate in the list.
            name = self._make_name_unique(name)
            node.name = name
            self._used_screen_names.add(name)

        await self._emit({
            "type": "screen_discovered",
            "step_idx": step,
            "screen_id_hash": node.screen_id,
            "screen_name": name,
            "is_new": is_new,
            "screenshot_b64": node.screenshot_b64 if is_new else None,
        })

    async def _name_screen_with_vision(
        self,
        node: ScreenNode,
        *,
        fallback: str,
        forbidden: str | None = None,
    ) -> str:
        """Ask the multimodal LLM for a 1-3 word screen name in Russian.

        Sends the screenshot + the existing name list so the model
        avoids duplicates on its own. Returns fallback on any error.

        `forbidden` (optional) is the name the model just proposed that
        collided with an existing one — passed back with a stronger
        instruction so it doesn't repeat itself on the retry pass.
        """
        if not node.screenshot_b64:
            return fallback
        existing = (
            ", ".join(sorted(self._used_screen_names))
            if self._used_screen_names else "(пока ни одного)"
        )
        base_prompt = (
            "Посмотри на скриншот мобильного экрана и придумай для него "
            "ОЧЕНЬ короткое название (1-3 слова) на русском. Если на "
            "экране виден заголовок — используй его. Если нет — назови "
            "по содержимому: «Корзина», «Список товаров», «Профиль»…\n\n"
            f"Уже использованные названия (НЕ повторяй их): {existing}\n\n"
        )
        if forbidden:
            base_prompt += (
                f"ВАЖНО: название «{forbidden}» УЖЕ занято другим экраном. "
                f"Дай ДРУГОЕ название, описывающее чем этот экран "
                f"отличается. Например добавь уточнение в скобках "
                f"(«{forbidden} (ред.)», «{forbidden} (просмотр)») или "
                f"переформулируй полностью.\n\n"
            )
        prompt = base_prompt + "Ответь ТОЛЬКО названием, без пояснений и кавычек."
        try:
            async with httpx.AsyncClient(timeout=30, trust_env=False) as client:
                resp = await client.post(
                    f"{self.llm_url}/v1/chat/completions",
                    json={
                        "model": self.llm_model,
                        "messages": [{
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/png;base64,{node.screenshot_b64}",
                                    },
                                },
                            ],
                        }],
                        "max_tokens": 30,
                        "temperature": 0.2,
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                raw = (data["choices"][0]["message"].get("content") or "").strip()
                # Strip thinking tags and quotes.
                import re
                raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
                raw = raw.strip().strip('"').strip("«»").strip()
                # Take first line only — sometimes the model continues
                # with a second-line explanation.
                raw = raw.split("\n")[0].strip()
                # VALIDATION: the model occasionally echoes the prompt
                # back ("Вопрос: Посмотри на скриншот..."). Reject any
                # output that:
                #   - is empty after cleanup
                #   - is suspiciously long (> 6 words or > 40 chars)
                #   - contains phrases from the prompt itself
                if not raw:
                    return fallback
                word_count = len(raw.split())
                lowered = raw.lower()
                banned = (
                    "посмотри", "придумай", "вопрос:", "скриншот",
                    "ответь", "название", "мобильного", "экрана:",
                )
                if (
                    len(raw) > 40
                    or word_count > 6
                    or any(b in lowered for b in banned)
                ):
                    logger.warning("vision returned unusable name: %r", raw[:80])
                    return fallback
                return raw
        except Exception:
            return fallback

    def _make_name_unique(self, name: str) -> str:
        """If the name is already used, append a counter suffix."""
        if name not in self._used_screen_names:
            return name
        for i in range(2, 100):
            candidate = f"{name} ({i})"
            if candidate not in self._used_screen_names:
                return candidate
        return f"{name} ({len(self._used_screen_names) + 1})"

    async def _emit_edge(
        self,
        edge: GraphEdge,
        *,
        step: int,
        screenshot_before_b64: str | None = None,
        screenshot_after_b64: str | None = None,
        llm_reasoning: str | None = None,
        rag_verdict: dict | None = None,
        element: ElementSnapshot | None = None,
    ) -> None:
        # Bundle the per-action details into a single dict that maps
        # 1:1 to the backend's edge.action_details_json column. The UI
        # uses these fields when rendering the steps list and the
        # PathFinder result. Optional ``screenshot_*_b64`` and
        # ``llm_reasoning`` populate the per-step timeline (PER-25).
        #
        # Redact input_text for sensitive fields before persistence —
        # the backend would otherwise store the raw value in
        # action_details_json and surface it in the UI timeline.
        from explorer.form_filler import redact_value as _redact
        safe_value = (
            _redact(element, edge.action.input_text)
            if element and edge.action.input_text
            else edge.action.input_text
        )
        details = {
            "element": edge.action.target_label or edge.action.target_test_id or None,
            "value": safe_value,
        }
        payload: dict[str, Any] = {
            "type": "edge_discovered",
            "step_idx": step,
            "source_screen_hash": edge.source_screen_id,
            "target_screen_hash": edge.target_screen_id,
            "action_type": str(edge.action.action_type),
            "success": edge.source_screen_id != edge.target_screen_id,
            "action_details": details,
        }
        if screenshot_before_b64:
            payload["screenshot_before_b64"] = screenshot_before_b64
        if screenshot_after_b64:
            payload["screenshot_after_b64"] = screenshot_after_b64
        if llm_reasoning:
            payload["llm_reasoning"] = llm_reasoning
        if rag_verdict:
            payload["rag_verdict_json"] = rag_verdict
        await self._emit(payload)

    async def _emit_stats(self) -> None:
        await self._emit({
            "type": "stats_update",
            "stats": {
                "screens": len(self.screens),
                "edges": len(self.edges),
                "step": self._step,
                "max_steps": self.max_steps,
            },
        })


async def _axe_key(udid: str, key: str) -> None:
    proc = await asyncio.create_subprocess_exec(
        AXE_BIN, "key", key, "--udid", udid,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    await asyncio.wait_for(proc.communicate(), timeout=5)


async def _axe_cmd_a(udid: str) -> None:
    """Press Cmd+A (select all). Modifier 227 = Left Command, Key 4 = 'a'."""
    proc = await asyncio.create_subprocess_exec(
        AXE_BIN, "key-combo",
        "--modifiers", "227", "--key", "4", "--udid", udid,
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
    )
    await asyncio.wait_for(proc.communicate(), timeout=5)


async def _axe_cmd_v(udid: str) -> None:
    """Press Cmd+V (paste). Modifier 227 = Left Command, Key 25 = 'v'."""
    proc = await asyncio.create_subprocess_exec(
        AXE_BIN, "key-combo",
        "--modifiers", "227", "--key", "25", "--udid", udid,
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
    )
    await asyncio.wait_for(proc.communicate(), timeout=5)
