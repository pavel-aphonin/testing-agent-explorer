"""Main exploration engine: PUCT-driven local selection + Go-Explore frontier.

The engine plays the role of an "online MCTS player" against the simulator.
On every step it:

    1. Asks the PUCT selector which unexplored element on the current screen
       has the highest score (Q + c_puct * prior * sqrt(N) / (1 + N(s,a))).
    2. Executes that action via the controller.
    3. Captures the resulting screen and updates the graph.
    4. Backs up the PUCT statistics with reward = 1 if the action discovered
       a brand-new screen, else 0.
    5. Tells the Go-Explore archive about the new (visit_count, unexplored)
       state of both the source and target screens.

When the current screen has no unexplored actions left, the engine queries
the archive for the highest-scoring *frontier* state anywhere in the app
and uses the navigator to walk back there. This is the global counterpart
to PUCT's local greediness.

The mode (MC, AI, Hybrid) is just a different ModeConfig — the loop body
is identical. AI/Hybrid runs may pass a `prior_provider` callable that the
engine consults whenever a new screen is registered, to seed PUCT priors
from an LLM. MC runs leave it None and PUCT falls back to uniform priors.

The engine also accepts an `event_callback` for live progress streaming.
The worker passes its own callback that POSTs each event to the backend's
internal API; CLI / tests can pass any callable or None.
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
import time as _time
import logging
import random
import re
from datetime import datetime
from pathlib import Path
from typing import Awaitable, Callable

from explorer.analyzer import (
    TAB_BAR_TYPES,
    action_key,
    analyze_screen,
    collection_group,
    is_back_button,
    is_chrome_element,
    is_nav_back,
    is_same_family,
    is_same_template,
    is_variant,
)
from explorer.form_filler import FormFiller
from explorer.go_explore import GoExploreArchive
from explorer.mcts import PUCTSelector
from explorer.models import (
    ActionDetail,
    ActionType,
    AppGraph,
    ElementKind,
    ElementSnapshot,
    GraphEdge,
    EQUIVALENT_NOTE,
    LOST_NOTE,
    ScreenNode,
    UNREACHABLE_NOTE,
    WRITTEN_OFF_NOTE,
)
from explorer.modes import ExplorationMode, ModeConfig, get_mode_config
from explorer.agents.safety import classify_consequential_action
from explorer.navigator import (
    SETTLE_DELAY,
    find_nearest_unexplored,
    add_replay_edge,
    replay_path,
    go_back_to_screen,
)
from explorer.screen_id import compute_screen_id, native_fingerprint

logger = logging.getLogger("explorer.engine")

# Max consecutive same-screen detections before declaring stuck.
# Was 10, but that wastes too many steps on self-loops. 3 is enough:
# by the third self-loop, the action is clearly not leading anywhere.
MAX_STUCK_COUNT = 3

# PER-207: consecutive steps with ZERO graph growth before we declare a
# dead-end and stop the run. The «Local frontier exhausted → navigate →
# still exhausted» branch otherwise loops until max_steps, circling the
# same screens (observed in run bbbb2222: ~20 identical iterations after
# the scenario goal failed). 25 leaves ample room to legitimately
# exhaust one complex screen's actions (which may all self-loop) before
# tripping, while saving the bulk of a 200-step budget.
MAX_NO_PROGRESS_STEPS = 25

# A running app never has an empty accessibility tree, so zero elements
# means the read failed (e.g. AXe «Timed out creating the simulator
# remote automation session»). Testbed run baseline-1 recorded such a
# read as a new screen and kept «navigating» back to it 21 times.
# Retry with these delays (seconds) before giving up.
EMPTY_CAPTURE_RETRY_DELAYS = (0.5,)
EMPTY_SCREEN_ID = "empty_tree"

# Budget for one controller.set_text_in_field call. The AXe client
# verifies the typed value and retries up to 3 times (tap, wait for the
# keyboard, clear, type, read back — up to ~12 s each); the old 10 s cap
# cut the first attempt short and testbed run 2 never got past login.
SET_TEXT_TIMEOUT_S = 60

# A screen not yet in the graph is re-captured after this delay and
# accepted once two captures agree (see _capture_settled_screen).
NEW_SCREEN_RECHECKS = 3
NEW_SCREEN_RECHECK_DELAY_S = 0.25
SPARSE_SCREEN_RECHECK_DELAY_S = 0.20

# UIKit push/pop layout passes update the AX tree every ~140-160 ms; polling
# at 0.15 s with a 0.21 s initial delay avoids reading mid-push frames twice
# (0 duplicates across all 19 Testbed screens).
OUTCOME_FIRST_POLL_S = 0.21
OUTCOME_POLL_S = 0.15
STABLE_POLL_S = 0.15
OUTCOME_MAX_S = 2.2
OUTCOME_IDLE_S = 0.20
OUTCOME_BACK_IDLE_S = 0.50
OUTCOME_FAST_IDLE_MAX_S = 0.20
OUTCOME_POLL_GROWTH = 1.35
OUTCOME_POLL_MAX_S = 0.50
ROLE_CALL_TIMEOUT_S = 3.5
# A tap that changed nothing may still open another app this long after it
# (including two 4 s axe-serve restarts during a cold external app launch).
LATE_APP_SWITCH_S = 25.0
# The first screen is read until it offers actions (see _capture_initial_screen).
INITIAL_SCREEN_MAX_S = 90.0
INITIAL_SCREEN_POLL_S = 1.0


def _clock() -> float:
    return _time.monotonic()


_BUSY_TYPES = frozenset({"ActivityIndicator", "ProgressIndicator"})
_BUSY_LABEL_RE = re.compile(r"^(?:загрузка|загружается|подождите|loading|please wait|in progress)", re.IGNORECASE)


def _shows_busy(tree: list[dict]) -> bool:
    """A spinner, progress bar or «Loading…» text on screen."""
    for el in tree or ():
        if el.get("obscured"):
            continue
        if el.get("type") in _BUSY_TYPES:
            return True
        if _BUSY_LABEL_RE.match((el.get("label") or el.get("value") or "").strip()):
            return True
    return False

# PIN keypads: digits are never explored one by one — a few random codes
# can lock a test account. The PIN from test data («pin») is entered as a
# whole; after this many rejected entries in a row the agent stops trying.
MAX_PIN_FAILURES = 2
PIN_DIGIT_DELAY_S = 0.3
# The app may check the PIN on a server; see _await_pin_verdict.
PIN_VERIFY_POLL_S = 0.5
PIN_VERIFY_MAX_S = 15.0
KEYPAD_DIGITS = frozenset("0123456789")

# SpringBoard alerts cleared on launch before the first capture.
MAX_LAUNCH_ALERTS = 3

# Failed navigations to one frontier screen before its remaining actions
# are written off (see _note_unreachable).
MAX_NAV_FAILURES = 2
# Other routes tried from a live screen after the recorded one failed.
MAX_ALTERNATIVE_ROUTES = 2

# Failed navigations in a row, with no action reaching another screen in
# between, that mean the environment is down rather than one screen being
# out of reach. sample app run 8: the test backend answered «no healthy
# upstream» at 01:53, the PIN was «not accepted» twice, and 25 screens (42
# actions) were written off in 23 minutes. Run 4's genuine failures came
# two at a time, with working actions in between.
OUTAGE_NAV_FAILURES = 3
# Waits before retrying while the environment is down; then the run stops.
OUTAGE_WAITS_S = (60.0, 120.0, 240.0)
ENVIRONMENT_DOWN_REASON = "Environment unavailable"
PIN_REJECTED_REASON = "PIN not accepted"

# Failure snapshots kept per run (see _diagnose).
MAX_DIAGNOSTICS = 30
# Elements that could not be brought on screen (wikipedia-6: 71 «keys»
# below the screen): enough to see what the tree held, apart from the
# replay diagnostics' budget.
MAX_UNREACHABLE_DIAGNOSTICS = 5
# Failed «bring on screen» attempts for one element on one screen before it
# is written off (per-element, not per-screen: a Map's markers outside the
# scrollable frame kept cycling as self-loops, 56 «could not bring on
# screen» lines in wikipedia-10). Two agrees with MAX_TAP_FAILURES and
# MAX_NAV_FAILURES: one miss can be a scroll that settled late, two in a
# row on the same screen means the element is not coming into view.
MAX_UNREACHABLE_ATTEMPTS = 2

# Undelivered taps (simulator errors) before the element counts as tried.
MAX_TAP_FAILURES = 2
TAP_RETRY_DELAY_S = 2.0

# Type aliases for the optional engine callbacks.
PriorProvider = Callable[[ScreenNode], "dict[str, float] | Awaitable[dict[str, float]]"]
EventCallback = Callable[[dict], "None | Awaitable[None]"]


# Actions that open system UI running in its own process — photo picker,
# camera, share sheet, document picker. It is drawn over the app but is
# missing from the app's AX tree, so the agent keeps «seeing» the screen
# underneath and taps blindly into the system UI (sample app run 3: after
# «Выбрать из галереи» the taps meant for «Справки и выписки», «Договоры»…
# landed in the Photos picker).
_SYSTEM_UI_TRIGGER_RE = re.compile(
    r"галере|сделать фото|снять фото|\bкамер|выбрать (фото|файл|документ)|поделиться"
    r"|photo library|choose (photo|from library|file)|take (a )?photo|\bcamera\b|\bshare\b",
    re.IGNORECASE,
)

# Actions whose labels/test_ids look potentially destructive, financial, or
# session-ending MUST still wait synchronously for SafetyGuard before tapping
# when no cached verdict has arrived yet; benign navigation taps are audited
# asynchronously without stalling the step loop.
_RISKY_ACTION_RE = re.compile(
    r"delete|remove|erase|destroy|wipe|reset|close\s*account|deactivate|terminate"
    r"|logout|log\s*out|sign\s*out|pay\b|payment|transfer|purchase|buy\b|checkout|order\b|send\b|confirm"
    r"|удал|стерет|сброс|закрыть\s*сч[её]т|деактив|выйти|выход|оплат|плат[её]ж|перевод|перевест|купи|покуп|отправ|подтверд",
    re.IGNORECASE,
)


async def _yield_once() -> None:
    """Yield one event-loop turn without calling asyncio.sleep (safe under test monkeypatches)."""
    loop = asyncio.get_running_loop()
    fut = loop.create_future()
    loop.call_soon(fut.set_result, None)
    await fut


# Without priors PUCT breaks ties in AX-tree order — top to bottom — so the
# tab bar, last in the tree, came last: sample app run 2 reached «Платежи» at
# step 50 and «Чаты» at 166, behind a hundred cards on the main screen.
# Tabs open whole sections; trying them first maps the app breadth-first.
#
# A tab leads to the same section from every screen, though, so once it has
# been tapped it drops below ordinary actions everywhere (TAB_VISITED_WEIGHT):
# with the boost kept, every screen inside a section re-tried all five tabs
# first (sample app run 3, steps 63–69: nothing but tab hops).
TAB_BAR_PRIOR_WEIGHT = 10.0
TAB_VISITED_WEIGHT = 0.1
FORM_FIELD_PRIOR_WEIGHT = 1.5
# Back leaves the screen: tried last, after the screen's own actions.
# Wikipedia run 14: with ties broken top-down, Back came first on every
# article, the toolbar at the bottom last; each article was left before its
# toolbar's turn and written off later as unreachable (9 of 9).
BACK_PRIOR_WEIGHT = 0.1
# Session-ending logout is tried last of all — even after Back — so the agent
# pops back out of Settings and finishes the rest of the logged-in app first
# instead of destroying the session mid-run and refilling the login form twice.
LOGOUT_PRIOR_WEIGHT = 0.05
DESTRUCTIVE_CONFIRM_PRIOR_WEIGHT = 0.20
SYSTEM_UI_PRIOR_WEIGHT = 0.25
# Content hyperlinks come after the screen's own native/toolbar buttons (1.0),
# but before Back (0.1): on an article or product page, the toolbar is tested
# before sampling links.
LINK_PRIOR_WEIGHT = 0.5
# Homogeneous body collections (lists, cards, pins, article links) stop after
# EQUIVALENCE_SAMPLE_K consecutive items land on the same already-known screen.
EQUIVALENCE_SAMPLE_K = 3
MIN_COLLECTION_ITEMS = 10
MIN_LINK_COLLECTION = 4

_LOGOUT_LABEL_RE = re.compile(
    r"^(?:выйти|выход(?:\s+из\s+аккаунта)?|log\s*out|sign\s*out)$",
    re.IGNORECASE,
)
_DESTRUCTIVE_CONFIRM_RE = re.compile(
    r"^(?:удалить|delete|remove)$",
    re.IGNORECASE,
)
_CANCEL_CONFIRM_RE = re.compile(
    r"^(?:отмена|отменить|cancel|не\s+удалять)$",
    re.IGNORECASE,
)
_EXTERNAL_APP_LABEL_RE = re.compile(
    r"настройки\s+ios|системн\w+\s+настройк|system\s+settings|open\s+(?:ios\s+)?settings"
    r"|открыть\s+в\s+браузере|open\s+in\s+(?:safari|browser)",
    re.IGNORECASE,
)


def _is_narrow_nav_back(element: ElementSnapshot) -> bool:
    """Explicit Back button or narrow top-left navbar back/cancel breadcrumb."""
    if is_back_button(element):
        return True
    f = element.frame or {}
    w = f.get("width", 999)
    return (
        0 <= f.get("y", 999) < 110
        and 0 <= f.get("x", 999) < 85
        and 0 < w <= 160
        and element.element_type in ("Button", "GenericElement")
        and bool((element.label or "").strip())
    )


def _is_logout_or_session_drop(element: ElementSnapshot, peers: list[ElementSnapshot]) -> bool:
    lbl = (element.label or "").strip()
    if not lbl:
        return False
    if _LOGOUT_LABEL_RE.match(lbl):
        return True
    # On a 2-button confirmation alert («Отмена» / «Удалить»), try Cancel first
    # so the parent screen is finished without tearing down the logged-in session.
    if len(peers) == 2 and _DESTRUCTIVE_CONFIRM_RE.match(lbl):
        if any(_CANCEL_CONFIRM_RE.match((p.label or "").strip()) for p in peers if p is not element):
            return True
    if _EXTERNAL_APP_LABEL_RE.search(lbl):
        return True
    return False


def structural_priors(
    node: ScreenNode, visited_tabs: frozenset[str] | set[str] = frozenset()
) -> dict[str, float] | None:
    """Priors from the screen's structure alone (no LLM): tab bar items
    weigh TAB_BAR_PRIOR_WEIGHT until tapped, then TAB_VISITED_WEIGHT;
    everything else 1. None when there is nothing to prefer, which keeps
    PUCT's uniform default."""
    peers = node.interactive_elements
    has_fields_and_buttons = (
        any(el.kind == ElementKind.TEXT_FIELD for el in peers)
        and any(el.kind == ElementKind.BUTTON and not _is_narrow_nav_back(el) for el in peers)
    )

    def weight(el: ElementSnapshot) -> float:
        if _is_narrow_nav_back(el):
            return BACK_PRIOR_WEIGHT
        if el.element_type in TAB_BAR_TYPES:
            return TAB_VISITED_WEIGHT if el.label in visited_tabs else TAB_BAR_PRIOR_WEIGHT
        if has_fields_and_buttons and el.kind == ElementKind.TEXT_FIELD:
            return FORM_FIELD_PRIOR_WEIGHT
        if _LOGOUT_LABEL_RE.match((el.label or "").strip()):
            return LOGOUT_PRIOR_WEIGHT
        if opens_system_ui(el.label) or _EXTERNAL_APP_LABEL_RE.search((el.label or "").strip()):
            return SYSTEM_UI_PRIOR_WEIGHT
        if _is_logout_or_session_drop(el, peers):
            return DESTRUCTIVE_CONFIRM_PRIOR_WEIGHT
        if el.element_type == "Link":
            return LINK_PRIOR_WEIGHT
        return 1.0

    weights = {action_id_for(el): weight(el) for el in peers}
    if all(w == 1.0 for w in weights.values()):
        return None
    return weights


def opens_system_ui(label: str | None) -> bool:
    return bool(label) and bool(_SYSTEM_UI_TRIGGER_RE.search(label))


def _root_label(elements: list[dict]) -> str | None:
    """Label of the AX tree's Application root: «» for SpringBoard (system
    alerts, home screen), None when the tree has no Application element."""
    for e in elements:
        if e.get("type") == "Application":
            return (e.get("label") or "").strip()
    return None


def action_id_for(element: ElementSnapshot) -> str:
    """Stable PUCT action identifier for an element on a screen.

    Matches the signature format that AppGraph.get_unexplored_actions uses
    internally so that "is this action explored?" agrees between the graph
    edge log and the PUCT visit table.
    """
    frame_key = ""
    if element.frame:
        frame_key = (
            f"{int(element.frame.get('x', 0))},"
            f"{int(element.frame.get('y', 0))}"
        )
    return f"tap|{element.label or ''}|{element.test_id or ''}|{frame_key}"


class ExplorationEngine:
    """
    Systematic app explorer that builds a state machine graph.

    Uses random walk with memory: picks random unexplored interactive
    elements, executes actions, records transitions.
    """

    def __init__(
        self,
        controller,
        app_bundle_id: str,
        output_dir: str = "explorer_output",
        resume_from: str | None = None,
        mode: ExplorationMode | str = ExplorationMode.HYBRID,
        max_steps: int = 200,
        prior_provider: PriorProvider | None = None,
        event_callback: EventCallback | None = None,
        test_data: dict[str, str] | None = None,
        forbidden: list[str] | None = None,
        allowed_actions: list[str] | None = None,
        allow_consequential: bool = False,
        safety_policy: str = "strict",
        system_ui_guard: bool = True,
        coordinator=None,
        worker_id: str | None = None,
        shared_max_steps: int | None = None,
        agents: dict | None = None,
        run_id: str | None = None,
        defect_detector=None,
        defect_callback: Callable[[dict], Awaitable[None]] | None = None,
        pbt_enabled: bool = False,
    ):
        self.controller = controller
        self.coordinator = coordinator
        self.worker_id = worker_id or f"w-{id(self):x}"
        self.shared_max_steps = shared_max_steps
        self.agents: dict = dict(agents or {})
        self.run_id = run_id
        self._defect_detector = defect_detector
        self.defect_callback = defect_callback
        self.pbt_enabled = pbt_enabled
        self._safety_verdicts: dict[tuple[str, str], tuple[bool, list[str]]] = {}
        self._safety_reasons: dict[tuple[str, str], str] = {}
        self._prechecked_safety_screens: set[str] = set()
        self._semantic_safety_cache: dict[tuple[object, str, str], tuple[bool, list[str]]] = {}
        self._critic_scores: dict[tuple[str, str], float] = {}
        self._screen_contexts: dict[str, str] = {}
        self._screen_embeddings: dict[str, list[float]] = {}
        self._verified_groundings: dict[tuple[str, str], bool] = {}
        self._perceiver_checked_screens: set[str] = set()
        self._recent_history: list[str] = []
        self._bg_role_tasks: set[asyncio.Task] = set()
        self._last_ai_reasoning: str | None = None
        self._last_input_value: str | None = None
        self._last_safety_block_note: str | None = None
        self._last_form_submit_blocked: bool = False
        self._last_form_submit_block_note: str | None = None
        self._llm_prior_screens: set[str] = set()
        self._screen_parsed_screens: set[str] = set()
        self._step_decision_roles: set[str] = set()
        self._ai_step_prefetch: tuple[str, tuple[str, ...], asyncio.Task] | None = None
        self._ai_screen_plans: dict[str, list[tuple[str, str]]] = {}
        self._ai_plan_tasks: dict[str, asyncio.Task] = {}
        self._uncredited_plan_models: dict[str, str] = {}
        self._popup_checked_at: float = 0.0
        self._popup_checked_last_read: object = None
        self._defect_queue: list[dict] = []
        # Skip actions that open system UI living outside the app's AX tree
        # (see opens_system_ui).
        self.system_ui_guard = system_ui_guard
        self.app_bundle_id = app_bundle_id
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.mode_config: ModeConfig = get_mode_config(mode)
        self.max_steps = max_steps
        self.prior_provider = prior_provider
        self.event_callback = event_callback

        # ``test_data`` supplies ONLY the vault entries explicitly granted for
        # this run; zero hardcoded fallback credentials are ever used.
        self.form_filler = FormFiller(test_data=test_data, pbt_enabled=pbt_enabled)
        # Labels / accessibility ids the agent must never act on — e.g. an
        # app's debug environment switcher, where exploring would select
        # «Production» and log in to a live backend (sample app).
        # Exact labels or ids, and «~part» for any label or id containing
        # «part» (any case): Wikipedia's write actions are many buttons
        # («Edit section», «Publish changes», «Add topic»…) on a live site.
        self.forbidden: frozenset[str] = frozenset(f for f in forbidden or () if not f.startswith("~"))
        self.forbidden_parts: tuple[str, ...] = tuple(
            f[1:].casefold() for f in forbidden or () if f.startswith("~") and len(f) > 1
        )
        norm_policy = (safety_policy or "strict").strip().lower()
        if norm_policy not in ("strict", "model_gated"):
            raise ValueError(
                f"Unsupported safety_policy {safety_policy!r}; expected 'strict' or 'model_gated'"
            )
        self.safety_policy: str = norm_policy
        self.allow_consequential: bool = bool(allow_consequential)
        (
            self._allowed_exact,
            self._allowed_parts,
            self._allowed_scoped,
            self._allowed_categories,
        ) = self._parse_allowed_actions(allowed_actions)
        self.current_screen_id: str | None = None
        self._stuck_count = 0
        self.step_idx = 0
        self._scenario_step_seq = 0
        # PER-207: dead-end watchdog. ``_last_node_count`` is the graph
        # size at the last step that grew it; ``_no_progress_steps``
        # counts consecutive steps since then. Abort when it crosses
        # MAX_NO_PROGRESS_STEPS.
        self._last_node_count = 0
        self._last_edge_count = 0
        self._no_progress_steps = 0
        # Screen to leave on the next step (see MAX_STUCK_COUNT).
        self._leave_screen: str | None = None
        # AX root label of our own app (its display name), taken from the
        # first in-app capture. A different non-blank root means an action
        # took us into another app — see _capture_screen.
        self._app_label: str | None = None
        self._dismissing_popup = False
        # PIN keypad screens (all ten digit buttons) and their digit frames.
        self._keypad_screens: set[str] = set()
        self._keypad_frames: dict[str, dict] = {}
        self._pin_failures = 0
        # Screens the agent has scrolled: their captured frames may be stale
        # (apps often keep the scroll offset when you come back).
        self._scrolled_screens: set[str] = set()
        self._stuck_scroll_screens: set[str] = set()
        self._child_deferred_once: set[frozenset[str]] = set()
        # Tab bar items already tapped somewhere (see TAB_VISITED_WEIGHT).
        self._visited_tabs: set[str] = set()
        # Failed navigations per target screen; see MAX_NAV_FAILURES.
        self._nav_failures: dict[str, int] = {}
        # Failed navigations since the app last got anywhere, and the
        # screens they gave up on (see _navigation_failed).
        self._failed_navs = 0
        self._streak_screens: list[str] = []
        self._outage_waits = 0
        # Screens (PIN pads aside) passed during the current trip to a
        # frontier screen; see _navigation_failed.
        self._screens_seen_in_trip: set[str] = set()
        # Diagnostics written so far; see _diagnose.
        self._diagnostics = 0
        self._unreachable_diagnostics = 0
        # Taps the simulator failed to deliver, per element; see _tap_failed.
        self._tap_failures: dict[tuple, int] = {}
        # Failed «bring on screen» attempts per element; see MAX_UNREACHABLE_ATTEMPTS.
        self._unreachable_attempts: dict[tuple, int] = {}
        # Retry budget per screen for multi-field form submissions that failed
        # to advance on the first HID pass (prevents premature 0-transition runs).
        self._form_submit_retries: dict[str, int] = {}
        # Auth screens where required sensitive credential fields were skipped
        # because test_data did not supply them (never fabricated).
        self._auth_blocked_screens: set[str] = set()
        # App restarts performed during navigation; tracked for observability.
        self._relaunch_count: int = 0
        self._explore_budget_start: int = 0
        # Consecutive redundant outcomes per (screen_id, collection_group);
        # see _note_collection_sample.
        self._collection_streaks: dict[tuple[str, tuple], tuple[str, int]] = {}
        # Late app switches (see _explore_tap): returns from another app so
        # far, the last tap that changed nothing, retries granted.
        self._left_app_count = 0
        self._system_alert_count = 0
        self._system_alert_retries: dict[tuple[str, str], int] = {}
        # (screen, action id, time, edge) of recent taps here that changed
        # nothing; see _lost_to_late_switch.
        self._recent_idle: list[tuple[str, str, float, GraphEdge]] = []
        self._last_switch_cause: tuple[str, str, str] | None = None
        self._app_switch_retries: dict[tuple[str, str], int] = {}
        # (screen, final fingerprint, action, time) of the last tap that
        # changed nothing; see _late_effect_seen.
        self._last_outcome: tuple | None = None
        self._last_poll_fp: str | None = None
        self._late_effect_handled = False

        # PUCT selector and Go-Explore archive are the brains of the loop.
        # Both are stateful and live for the duration of one engine run.
        self.puct = PUCTSelector(c_puct=self.mode_config.c_puct)
        self.archive = GoExploreArchive()

        # action_id -> ElementSnapshot for the *current* screen, rebuilt
        # each time we land on a new screen. PUCT only knows about IDs.
        self._action_id_to_element: dict[str, ElementSnapshot] = {}

        if resume_from:
            self.graph = AppGraph.load(resume_from)
            logger.info(f"Resumed graph: {self.graph.stats()}")
        else:
            self.graph = AppGraph(app_bundle_id=app_bundle_id)

    async def run(self) -> AppGraph:
        """Run the PUCT + Go-Explore loop until all frontiers are exhausted.

        Stops when one of the following holds:
            - max_steps reached;
            - the current screen has no unexplored actions AND
              the Go-Explore archive has no remaining frontier states.
        """
        from explorer.ai_telemetry import get_ai_telemetry
        _telem = get_ai_telemetry()
        req_mode = str(
            self.mode_config.mode.value
            if hasattr(self.mode_config.mode, "value")
            else self.mode_config.mode
        )
        available_roles = await self._probe_configured_roles(_telem)
        has_ai_wiring = bool(self.prior_provider is not None or available_roles)
        eff_mode = req_mode if (req_mode == "mc" or has_ai_wiring) else f"{req_mode}_structural_only"
        _telem.set_run_mode(
            requested_mode=req_mode,
            effective_mode=eff_mode,
            ai_endpoints_wired=has_ai_wiring,
        )
        print(f"\n>>> Starting exploration of {self.app_bundle_id}")
        logger.info(
            f"Starting exploration of {self.app_bundle_id} "
            f"(mode={req_mode}, effective_mode={eff_mode}, "
            f"c_puct={self.mode_config.c_puct}, max_steps={self.max_steps})"
        )
        await self._emit_status("running")

        # App is already launched by Appium session. Just wait for UI to settle.
        print(">>> Waiting for app to settle...")
        await self._await_stable(max_s=1.5)

        await self._clear_system_ui_at_start()

        print(">>> Capturing initial screen...")
        if self.coordinator is not None:
            await self._sync_coordinator()
        initial_node = await self._capture_initial_screen()
        if self.coordinator is not None:
            initial_node = await self.coordinator.publish_node(initial_node, self.worker_id)
        is_new = self.graph.add_node(initial_node)
        if initial_node.screen_id not in self.graph.launch_screens:
            self.graph.launch_screens.append(initial_node.screen_id)
        self.current_screen_id = initial_node.screen_id
        if self._scenario_step_seq > 0 and self.step_idx < self._scenario_step_seq:
            self.step_idx = self._scenario_step_seq
        await self._on_screen_landed(initial_node, is_new=is_new, step=self.step_idx)
        self._save_checkpoint(force=True)

        print(
            f">>> Initial screen: {initial_node.name!r} "
            f"({len(initial_node.interactive_elements)} interactive elements)"
        )
        for el in initial_node.interactive_elements:
            print(f"    - [{el.kind}] {el.label!r} (test_id={el.test_id})")
        logger.info(
            f"Initial screen: {initial_node.name!r} "
            f"({len(initial_node.interactive_elements)} interactive elements)"
        )

        explore_budget_start = self.step_idx
        self._explore_budget_start = explore_budget_start
        try:
            while (self.step_idx - explore_budget_start) < self.max_steps:
                if self.coordinator is not None:
                    await self._sync_coordinator()
                    if self.shared_max_steps is not None:
                        global_step = await self.coordinator.claim_step(self.shared_max_steps)
                        if global_step is None:
                            self.graph.stop_reason = "max_steps_reached"
                            logger.info("Shared max_steps (%d) reached; stopping worker %s", self.shared_max_steps, self.worker_id)
                            break
                self.step_idx += 1
                step = self.step_idx

                # PER-207: dead-end watchdog. Runs at the TOP of every
                # iteration so it also counts the frontier-exhausted
                # branch (which ``continue``s past the end of the loop
                # body). If the graph hasn't grown for
                # MAX_NO_PROGRESS_STEPS consecutive steps we're circling
                # — stop with a clear reason instead of burning the rest
                # of max_steps.
                # Progress = a new screen or a newly explored action. Only
                # circling between exhausted screens adds neither.
                cur_node_count = len(self.graph.nodes)
                cur_edge_count = len(self.graph.edges)
                if cur_node_count > self._last_node_count or cur_edge_count > self._last_edge_count:
                    self._last_node_count = cur_node_count
                    self._last_edge_count = cur_edge_count
                    self._no_progress_steps = 0
                else:
                    self._no_progress_steps += 1
                if self._no_progress_steps >= MAX_NO_PROGRESS_STEPS:
                    self.graph.stop_reason = "dead_end_no_progress"
                    logger.warning(
                        "[Step %d] Dead-end: no new screen in %d consecutive "
                        "steps (graph=%d nodes) — aborting exploration early.",
                        step, self._no_progress_steps, cur_node_count,
                    )
                    await self._emit({
                        "type": "log",
                        "step_idx": step,
                        "message": (
                            f"Тупик: за {self._no_progress_steps} шагов не "
                            f"открылось ни одного нового экрана — "
                            f"останавливаю исследование."
                        ),
                    })
                    break

                # Dismiss system popups (Save Password, Allow Notifications,
                # etc.) BEFORE doing anything else. These create spurious
                # self-loops and inflate stuck count.
                await self._dismiss_system_popup()

                if self.current_screen_id in self._keypad_screens:
                    if await self._enter_pin_here(step):
                        continue

                unexplored = self.graph.get_unexplored_actions(self.current_screen_id)
                if self.coordinator is not None and unexplored:
                    peer_acts = await self.coordinator.claimed_actions(self.current_screen_id, self.worker_id)
                    if peer_acts:
                        unexplored = [el for el in unexplored if action_id_for(el) not in peer_acts]
                leaving = self._leave_screen == self.current_screen_id
                self._leave_screen = None
                forced_child_frontier = None
                if not leaving and unexplored and all(_is_narrow_nav_back(el) for el in unexplored):
                    for out_e in self.graph.outgoing_edges(self.current_screen_id):
                        if not out_e.navigable or out_e.dead or out_e.stale:
                            continue
                        cid = out_e.target_screen_id
                        pair = frozenset({self.current_screen_id, cid})
                        if pair in self._child_deferred_once or cid not in self.graph.nodes:
                            continue
                        c_node = self.graph.nodes[cid]
                        c_unexp = self.graph.get_unexplored_actions(cid)
                        if c_unexp and not all(
                            _is_logout_or_session_drop(ce, c_node.interactive_elements)
                            for ce in c_unexp
                        ):
                            self._child_deferred_once.add(pair)
                            forced_child_frontier = self.archive._records.get(cid)
                            if forced_child_frontier is not None and forced_child_frontier.unexplored_count > 0:
                                leaving = True
                            break
                elif (
                    not leaving
                    and unexplored
                    and self._budget_pressure() >= 0.4
                ):
                    # Before opening a brand-new branch on a hub screen, close any
                    # already-opened 1-hop child screen that only has 1 cheap-return
                    # back action left (e.g. a pushed list whose detail popped back
                    # to the hub) so it is never stranded behind a later no-back trap.
                    for out_e in self.graph.outgoing_edges(self.current_screen_id):
                        if not out_e.navigable or out_e.dead or out_e.stale:
                            continue
                        cid = out_e.target_screen_id
                        if cid not in self.graph.nodes:
                            continue
                        c_unexp = self.graph.get_unexplored_actions(cid)
                        if (
                            len(c_unexp) == 1
                            and _is_narrow_nav_back(c_unexp[0])
                        ):
                            rec = self.archive._records.get(cid)
                            if rec is not None and rec.unexplored_count > 0:
                                forced_child_frontier = rec
                                leaving = True
                                break

                frontier = None
                if not unexplored or leaving:
                    # No local frontier (or this screen keeps going nowhere)
                    # — ask Go-Explore for the global best elsewhere, weighted
                    # by hop distance + exit/relaunch cost and skipping peer-leased branches.
                    dists = self._distances_from(self.current_screen_id)
                    rel_cost = self._relaunch_cost()
                    bp = self._budget_pressure()
                    peer_frontiers = (
                        await self.coordinator.claimed_frontiers(self.worker_id)
                        if self.coordinator is not None else None
                    )
                    frontier = forced_child_frontier or self.archive.best_frontier(
                        exclude_current=self.current_screen_id,
                        distances=dists,
                        exclude_states=peer_frontiers,
                        relaunch_cost=rel_cost,
                        budget_pressure=bp,
                    )
                    cut_off: set[str] = set()
                    while frontier is not None and frontier.state_id not in cut_off:
                        if self._cut_off_by_dead_edges(frontier.state_id):
                            logger.info(
                                "[Step %d] %s is cut off by dead edges; writing it off without a trip",
                                step, frontier.state_id[:8],
                            )
                            cut_off.add(frontier.state_id)
                            self._nav_failures[frontier.state_id] = MAX_NAV_FAILURES - 1
                            self._note_unreachable(frontier.state_id, step)
                        elif self.coordinator is not None and not await self.coordinator.claim_frontier(
                            frontier.state_id, self.worker_id
                        ):
                            cut_off.add(frontier.state_id)
                        else:
                            break
                        excl = set(peer_frontiers or ()) | cut_off
                        frontier = self.archive.best_frontier(
                            exclude_current=self.current_screen_id,
                            distances=dists,
                            exclude_states=excl,
                            relaunch_cost=rel_cost,
                            budget_pressure=bp,
                        )
                    if frontier is None and not unexplored:
                        # Fall back to peer-leased frontiers before giving up completely
                        if self.coordinator is not None and peer_frontiers:
                            frontier = self.archive.best_frontier(
                                exclude_current=self.current_screen_id,
                                distances=dists,
                                relaunch_cost=rel_cost,
                                budget_pressure=bp,
                            )
                    if frontier is None and not unexplored:
                        if self._pin_failures >= MAX_PIN_FAILURES:
                            # sample app run 10: the PIN was «not accepted»
                            # twice on the launch screen, two screens were
                            # found and the report said «Stopped early: no».
                            self.graph.stop_reason = PIN_REJECTED_REASON
                            logger.warning("PIN not accepted; nothing past the keypad was explored")
                            break
                        if (
                            self.graph.entry_blockers
                            and self._auth_blocked_screens
                            and set(self.graph.nodes.keys()) <= self._auth_blocked_screens
                        ):
                            self.graph.stop_reason = "auth_blocked_missing_credentials"
                            logger.warning(
                                "Exploration blocked on auth screen due to missing credentials in test_data"
                            )
                            break
                        self.graph.stop_reason = "frontier_exhausted"
                        logger.info("No frontier remaining anywhere. Done.")
                        break
                if frontier is not None:
                    logger.info(
                        f"[Step {step}] Local frontier exhausted; "
                        f"navigating to {frontier.state_id[:8]} "
                        f"(unexplored={frontier.unexplored_count}, "
                        f"visits={frontier.visit_count})"
                    )
                    self._screens_seen_in_trip = set()
                    result = await go_back_to_screen(
                        self.controller,
                        self.graph,
                        self.current_screen_id,
                        frontier.state_id,
                        self._capture_screen_id,
                        replay_input=self._replay_form,
                        diagnose=self._diagnose,
                        on_transition=self._record_replay_edge,
                        action_guard=self._allow_replay_edge,
                    )
                    if result:
                        prev_before_nav = self.current_screen_id
                        self.current_screen_id = result
                        # Re-register and refresh archive after the jump.
                        if result in self.graph.nodes:
                            await self._on_screen_landed(
                                self.graph.nodes[result], is_new=False, step=step
                            )
                        if prev_before_nav and result != prev_before_nav:
                            tgt_name = self.graph.nodes[result].name if result in self.graph.nodes else result[:8]
                            await self._emit_edge(
                                step=step,
                                source=prev_before_nav,
                                target=result,
                                action_type=ActionType.BACK,
                                success=True,
                                custom_label=tgt_name,
                                llm_reasoning=f"Навигация по графу к экрану «{tgt_name}», где остались неисследованные элементы.",
                            )
                    else:
                        logger.warning(
                            f"[Step {step}] Navigation to "
                            f"{frontier.state_id[:8]} failed; will retry"
                        )
                    if result and result != frontier.state_id and self._same_screen(
                        result, frontier.state_id
                    ):
                        # Arrived at a variant of the target (e.g. the same
                        # screen with a «reload» banner): work on the target.
                        logger.info(
                            "[Step %d] %s is a variant of %s; treating as reached",
                            step, result[:8], frontier.state_id[:8],
                        )
                        self.current_screen_id = frontier.state_id
                    elif result != frontier.state_id:
                        if not await self._navigation_failed(frontier.state_id, step, landed=result):
                            break
                        continue
                    self._app_responds()
                    continue

                # Local frontier exists — in Full AI mode (llm_per_step=True),
                # PlannerAgent picks the next unexplored action + reasoning;
                # in Hybrid/MC mode, PUCT picks from cached/structural priors.
                self._last_ai_reasoning = None
                self._last_input_value = None
                self._last_form_submit_blocked = False
                self._last_form_submit_block_note = None
                self._step_decision_roles = {"PLATFORM_ADAPTER"}
                if self.current_screen_id in self._llm_prior_screens:
                    self._step_decision_roles.add("PLANNER")
                if self.current_screen_id in self._screen_parsed_screens:
                    self._step_decision_roles.add("SCREEN_PARSER")
                if self.current_screen_id in self._screen_contexts:
                    self._step_decision_roles.add("CONTEXT_IDENTIFIER")
                candidates = list(unexplored)
                action_id = None
                while candidates:
                    if self.mode_config.llm_per_step and "planner" in self.agents:
                        cand_id = await self._select_action_ai(self.current_screen_id, candidates)
                    else:
                        cand_id = self._select_action(self.current_screen_id, candidates)
                    if cand_id is None:
                        break
                    if self.coordinator is None or await self.coordinator.claim_action(
                        self.current_screen_id, cand_id, self.worker_id
                    ):
                        action_id = cand_id
                        break
                    candidates = [el for el in candidates if action_id_for(el) != cand_id]
                if action_id is None and self.coordinator is not None and not candidates:
                    # Peers just claimed all remaining actions on this screen
                    self._leave_screen = self.current_screen_id
                    continue
                if action_id is None:
                    # Defensive: PUCT doesn't know about this screen for some
                    # reason. Re-register and retry on the next iteration.
                    logger.warning(
                        f"[Step {step}] PUCT returned no action despite "
                        f"{len(unexplored)} unexplored — re-registering"
                    )
                    self._register_screen_with_puct(self.graph.nodes[self.current_screen_id])
                    continue

                element = self._action_id_to_element.get(action_id)
                if element is None:
                    # Out-of-sync: rebuild the element map and retry.
                    self._rebuild_action_map(self.graph.nodes[self.current_screen_id])
                    element = self._action_id_to_element.get(action_id)
                    if element is None:
                        logger.error(
                            f"[Step {step}] Cannot resolve action {action_id}"
                        )
                        break

                print(
                    f"\n>>> [Step {step}/{self.max_steps}] "
                    f"Screen: {self._screen_name()}, "
                    f"Action: {element.kind} on {element.label!r}, "
                    f"Remaining unexplored: {len(unexplored) - 1}"
                )

                before_screen = self.current_screen_id
                known_before: set[str] = set(self.graph.nodes.keys())
                known_pairs_before: set[tuple[str, str]] = {
                    (e.source_screen_id, e.target_screen_id)
                    for e in self.graph.nav_edges()
                }

                # Safety Guard role check (cached per (screen_id, action_id))
                if not await self._check_action_safety(element, before_screen, action_id, step):
                    self.puct.backup(before_screen, action_id, -0.5)
                    self._update_archive_for(before_screen)
                    continue

                _act_t0 = _clock()
                if element.kind == ElementKind.TEXT_FIELD:
                    await self._explore_text_field(element)
                else:
                    await self._explore_tap(element)
                _telem.record_call(
                    "PLATFORM_ADAPTER",
                    model_name="code_only",
                    provider="code_only",
                    latency_ms=(_clock() - _act_t0) * 1000.0,
                    outcome="input" if element.kind == ElementKind.TEXT_FIELD else "tap",
                )

                if self._late_effect_handled:
                    # The previous tap's effect showed up before this one
                    # was made (see _late_effect_seen): this element stays
                    # untried; only the screen we are on now is registered.
                    self._late_effect_handled = False
                    cur = self.current_screen_id
                    if cur in self.graph.nodes:
                        await self._on_screen_landed(
                            self.graph.nodes[cur], is_new=cur not in known_before, step=step
                        )
                    self._update_archive_for(before_screen)
                    continue

                after_screen = self.current_screen_id
                self._recent_history.append(
                    f"{element.kind} {element.label!r} on {before_screen[:8]} -> {after_screen[:8]}"
                )
                if len(self._recent_history) > 20:
                    self._recent_history = self._recent_history[-20:]
                if after_screen != before_screen:
                    self._app_responds()
                is_new_screen = (
                    after_screen != before_screen and after_screen not in known_before
                )
                is_new_edge = (
                    after_screen != before_screen
                    and (before_screen, after_screen) not in known_pairs_before
                )
                _telem.attribute_step_discovery(
                    self._step_decision_roles,
                    discovered_new_screen=is_new_screen,
                    discovered_new_edge=is_new_edge,
                )

                # PUCT backup:
                #   +1.0  discovered a brand-new screen (excellent)
                #   +0.2  reached a known but different screen (some value)
                #   -0.5  self-loop (or upgraded by RewardCritic when in-screen state advanced)
                if self._last_form_submit_blocked:
                    reward = -0.5
                elif is_new_screen:
                    reward = 1.0
                elif after_screen != before_screen:
                    reward = 0.2
                else:
                    reward = await self._evaluate_self_loop_reward(before_screen, action_id, element)
                self.puct.backup(before_screen, action_id, reward)

                if after_screen == before_screen and "dynamic_perceiver" in self.agents:
                    self._spawn_role_task(self._check_visual_delta_async(before_screen))

                # Re-register the new screen with PUCT and update the archive
                # for both endpoints. The source screen now has one fewer
                # unexplored action; the target screen may be brand new.
                if after_screen in self.graph.nodes:
                    target_node = self.graph.nodes[after_screen]
                    await self._on_screen_landed(target_node, is_new=is_new_screen, step=step)
                self._update_archive_for(before_screen)

                # Speculatively start next step's Full-AI Planner call BEFORE
                # emitting events / checkpointing so it runs concurrently with
                # network I/O and next step's popup check (skip on final step).
                if (
                    self.mode_config.llm_per_step
                    and "planner" in self.agents
                    and (step - explore_budget_start) < self.max_steps
                ):
                    self._prefetch_next_ai_step(after_screen)

                # Enqueue background defect classification for suspicious steps.
                self._maybe_enqueue_defect(
                    step=step,
                    element=element,
                    before_screen=before_screen,
                    after_screen=after_screen,
                )

                # Edge event: the worker writes this to Postgres + Redis.
                await self._emit_edge(
                    step=step,
                    source=before_screen,
                    target=after_screen,
                    action_type=ActionType.TAP if element.kind != ElementKind.TEXT_FIELD else ActionType.INPUT,
                    success=(
                        not self._last_form_submit_blocked
                        and (
                            after_screen != before_screen
                            or reward > 0
                            or element.kind == ElementKind.SWITCH
                        )
                    ),
                    element=element,
                    input_value=None if self._last_form_submit_blocked else self._last_input_value,
                    llm_reasoning=self._last_ai_reasoning,
                )

                # Periodic stats update so the UI doesn't have to count events.
                if step % 5 == 0 or is_new_screen:
                    await self._emit_stats(step=step)

                # Stuck detection: this screen's recent actions lead nowhere.
                # Explore elsewhere first and come back to the rest later —
                # writing them off (the old behaviour) dropped 99 of 111
                # actions on sample app «Счета», most of them below the fold.
                if self._stuck_count >= MAX_STUCK_COUNT:
                    await self._consult_reflection(step)
                    rem_non_back = [
                        el for el in self.graph.get_unexplored_actions(self.current_screen_id)
                        if not _is_narrow_nav_back(el)
                    ]
                    if len(rem_non_back) > 2:
                        logger.info(
                            f"Stuck on screen {self.current_screen_id[:8]} "
                            f"for {MAX_STUCK_COUNT} steps; exploring elsewhere first."
                        )
                        self._leave_screen = self.current_screen_id
                    self._stuck_count = 0

                self._save_checkpoint()

        finally:
            if self.graph.stop_reason is None and (self.step_idx - explore_budget_start) >= self.max_steps:
                self.graph.stop_reason = "max_steps_reached"
            if self._defect_queue and self._defect_detector is not None and self.defect_callback is not None:
                tail = self._defect_queue
                self._defect_queue = []
                self._spawn_role_task(self._process_defect_batch(tail))
            if self._bg_role_tasks:
                await asyncio.gather(*list(self._bg_role_tasks), return_exceptions=True)
            if self._ai_step_prefetch is not None:
                self._discard_step_prefetch_task(self._ai_step_prefetch[2])
                self._ai_step_prefetch = None
            if self._uncredited_plan_models:
                for _sid, _unused_mod in list(self._uncredited_plan_models.items()):
                    _telem.mark_response_discarded("PLANNER", _unused_mod, "puct_step_fallback")
                self._uncredited_plan_models.clear()
            snap_ai = _telem.snapshot()
            if (
                req_mode != "mc"
                and has_ai_wiring
                and (
                    snap_ai.get("successful_model_calls", 0) == 0
                    or (
                        snap_ai.get("total_model_calls", 0) > 0
                        and snap_ai.get("applied_model_calls", 0) == 0
                    )
                )
            ):
                _telem.set_run_mode(
                    requested_mode=req_mode,
                    effective_mode=f"{req_mode}_fallback_structural",
                    ai_endpoints_wired=has_ai_wiring,
                )
            if self.coordinator is not None:
                try:
                    await self._sync_coordinator()
                    await self.coordinator.release_worker(self.worker_id)
                except Exception:
                    logger.debug("Coordinator release failed", exc_info=True)
            # Finalize
            self.graph.exploration_end = datetime.now()
            self._save_checkpoint(force=True)
            await self._emit_stats(step=self.step_idx)
            logger.info(f"Exploration complete. {self.graph.stats()}")

        return self.graph

    # ------------------------------------------------------------------ PUCT

    def _select_action(
        self,
        state_id: str,
        unexplored: list[ElementSnapshot],
    ) -> str | None:
        """Pick the best PUCT action restricted to the still-unexplored set."""
        ss = self.puct.stats_for(state_id)
        if ss is None:
            # Should have been registered when we landed; do it now as a fallback.
            self._register_screen_with_puct(self.graph.nodes[state_id])
            ss = self.puct.stats_for(state_id)
            if ss is None:
                return None

        unexplored_ids = {action_id_for(el) for el in unexplored}
        # Exclude actions PUCT knows about that are no longer in the unexplored set.
        excluded = {aid for aid in ss.actions.keys() if aid not in unexplored_ids}
        return self.puct.select(state_id, exclude=excluded)

    @staticmethod
    def _discard_step_prefetch_task(task: asyncio.Task) -> None:
        """Demote an unapplied prefetched choose_unexplored call once its task finishes."""
        def _on_done(t: asyncio.Task) -> None:
            if t.cancelled() or t.exception() is not None:
                return
            res = t.result()
            if isinstance(res, tuple) and len(res) == 3 and res[2]:
                from explorer.ai_telemetry import get_ai_telemetry
                get_ai_telemetry().mark_response_discarded("PLANNER", res[2], "puct_step_fallback")

        if task.done():
            _on_done(task)
        else:
            task.add_done_callback(_on_done)

    async def _ask_ai_planner_step(
        self, node: ScreenNode, pool: list[ElementSnapshot]
    ) -> tuple[int, str, str | None] | None:
        planner = self.agents.get("planner")
        if planner is None or not hasattr(planner, "choose_unexplored"):
            return None
        lines: list[str] = []
        for idx, el in enumerate(pool):
            kind = el.kind.value if hasattr(el.kind, "value") else str(el.kind)
            lbl = el.label or el.test_id or el.element_type or "(без подписи)"
            tid = f" [id={el.test_id}]" if el.test_id and el.test_id != el.label else ""
            lines.append(f"{idx}. [{kind}] {lbl!r}{tid}")
        ctx = self._screen_contexts.get(node.screen_id, "")
        if hasattr(planner, "_last_choice_credit_model"):
            planner._last_choice_credit_model = None
        try:
            res = await asyncio.wait_for(
                planner.choose_unexplored(
                    screen_name=node.name or node.screen_id[:8],
                    screen_context=ctx,
                    candidates_lines=lines,
                    recent_history=list(self._recent_history),
                ),
                timeout=1.8,
            )
        except Exception as exc:
            logger.debug("AI step planner skipped: %s", exc)
            return None
        if res is None:
            return None
        credit_model = getattr(planner, "_last_choice_credit_model", None)
        if hasattr(planner, "_last_choice_credit_model"):
            planner._last_choice_credit_model = None
        idx, reason = res
        if isinstance(idx, bool) or not (0 <= idx < len(pool)):
            if credit_model:
                from explorer.ai_telemetry import get_ai_telemetry
                get_ai_telemetry().mark_response_discarded(
                    "PLANNER", credit_model, "invalid_action_index"
                )
            return None
        return idx, reason, credit_model

    async def _build_ai_screen_plan(self, node: ScreenNode) -> None:
        planner = self.agents.get("planner")
        if planner is None or not hasattr(planner, "plan_screen"):
            return
        unexplored = self.graph.get_unexplored_actions(node.screen_id) or list(node.interactive_elements)
        non_back = [el for el in unexplored if not _is_narrow_nav_back(el)]
        pool = non_back or unexplored
        non_drop = [el for el in pool if not _is_logout_or_session_drop(el, unexplored)]
        if non_drop:
            pool = non_drop
        field_only = [el for el in pool if el.kind == ElementKind.TEXT_FIELD]
        if field_only:
            pool = field_only
        if len(pool) <= 1:
            return
        from explorer.semantic_cache import get_semantic_cache
        _ecache = get_semantic_cache()
        _pool_sig_src = "|".join(
            f"{el.element_type}:{(el.label or el.test_id or '').strip().lower()}"
            for el in pool[:30]
        )
        import hashlib as _hl
        _screen_plan_sig = _hl.sha256(f"{node.name}||{_pool_sig_src}".encode("utf-8")).hexdigest()[:20]
        _cached_desc = await _ecache.lookup_explore_plan(self.app_bundle_id, _screen_plan_sig)
        if _cached_desc:
            _by_sig = {
                f"{el.element_type}:{(el.label or el.test_id or '').strip().lower()}": el
                for el in pool
            }
            _cached_entries: list[tuple[str, str]] = []
            for item in _cached_desc:
                _el_hit = _by_sig.get(item.get("sig", ""))
                if _el_hit is not None:
                    _cached_entries.append((action_id_for(_el_hit), item.get("reason") or f"Проверяем «{_el_hit.label or _el_hit.test_id}»."))
            if _cached_entries:
                self._ai_screen_plans[node.screen_id] = _cached_entries
                return

        lines: list[str] = []
        for idx, el in enumerate(pool):
            kind = el.kind.value if hasattr(el.kind, "value") else str(el.kind)
            lbl = el.label or el.test_id or el.element_type or "(без подписи)"
            tid = f" [id={el.test_id}]" if el.test_id and el.test_id != el.label else ""
            lines.append(f"{idx}. [{kind}] {lbl!r}{tid}")
        ctx = self._screen_contexts.get(node.screen_id, "")
        try:
            ranked = await asyncio.wait_for(
                planner.plan_screen(
                    screen_name=node.name or node.screen_id[:8],
                    screen_context=ctx,
                    candidates_lines=lines,
                    recent_history=list(self._recent_history),
                ),
                timeout=3.5,
            )
        except Exception as exc:
            logger.debug("AI screen plan skipped: %s", exc)
            return
        if not ranked:
            return
        credit_model = getattr(ranked, "model_name", None)
        plan_entries: list[tuple[str, str]] = []
        screen_title = node.name or node.screen_id[:8]
        for idx, reason in ranked:
            if not isinstance(idx, bool) and 0 <= idx < len(pool):
                el = pool[idx]
                lbl = el.label or el.test_id or el.element_type or "элемент"
                if reason and lbl.lower() not in reason.lower():
                    formatted = f"{reason.rstrip('.')} — проверяем «{lbl}»."
                elif reason:
                    formatted = reason
                else:
                    formatted = f"Проверяем элемент «{lbl}» на экране «{screen_title}»."
                plan_entries.append((action_id_for(el), formatted))
        if plan_entries:
            self._ai_screen_plans[node.screen_id] = plan_entries
            if credit_model:
                self._uncredited_plan_models[node.screen_id] = credit_model
            _to_store = []
            for idx, _ in ranked:
                if not isinstance(idx, bool) and 0 <= idx < len(pool):
                    _sel = pool[idx]
                    _skey = f"{_sel.element_type}:{(_sel.label or _sel.test_id or '').strip().lower()}"
                    _sreason = next((r for aid, r in plan_entries if aid == action_id_for(_sel)), "")
                    _to_store.append({"sig": _skey, "reason": _sreason})
            if _to_store:
                await _ecache.store_explore_plan(self.app_bundle_id, _screen_plan_sig, _to_store)
        elif credit_model:
            from explorer.ai_telemetry import get_ai_telemetry
            get_ai_telemetry().mark_response_discarded(
                "PLANNER", credit_model, "invalid_action_index"
            )

    def _prefetch_next_ai_step(self, state_id: str | None) -> None:
        if not state_id or state_id not in self.graph.nodes:
            return
        if state_id in self._ai_screen_plans:
            return
        existing = self._ai_plan_tasks.get(state_id)
        if existing is not None and not existing.done():
            return
        node = self.graph.nodes[state_id]
        planner = self.agents.get("planner")
        if planner is not None and hasattr(planner, "plan_screen"):
            task = self._spawn_role_task(self._build_ai_screen_plan(node))
            self._ai_plan_tasks[state_id] = task
            return
        unexplored = self.graph.get_unexplored_actions(state_id)
        if not unexplored:
            return
        non_back = [el for el in unexplored if not _is_narrow_nav_back(el)]
        pool = non_back or unexplored
        non_drop = [el for el in pool if not _is_logout_or_session_drop(el, unexplored)]
        if non_drop:
            pool = non_drop
        if len(pool) <= 1:
            return
        sig = tuple(action_id_for(el) for el in pool)
        if self._ai_step_prefetch is not None:
            if self._ai_step_prefetch[:2] == (state_id, sig):
                return
            self._discard_step_prefetch_task(self._ai_step_prefetch[2])
            self._ai_step_prefetch = None
        task = self._spawn_role_task(self._ask_ai_planner_step(node, pool))
        self._ai_step_prefetch = (state_id, sig, task)

    async def _select_action_ai(
        self,
        state_id: str,
        unexplored: list[ElementSnapshot],
    ) -> str | None:
        """Full-AI per-step action selector backed by PlannerAgent + PUCT fallback."""
        from explorer.ai_telemetry import get_ai_telemetry

        if not unexplored:
            return None
        non_back = [el for el in unexplored if not _is_narrow_nav_back(el)]
        pool = non_back or unexplored
        non_drop = [el for el in pool if not _is_logout_or_session_drop(el, unexplored)]
        if non_drop:
            pool = non_drop
        field_only = [el for el in pool if el.kind == ElementKind.TEXT_FIELD]
        if field_only:
            pool = field_only
        node = self.graph.nodes.get(state_id)
        screen_title = (node.name if node else None) or state_id[:8]
        if len(pool) == 1:
            unused_mod = self._uncredited_plan_models.pop(state_id, None)
            if unused_mod:
                get_ai_telemetry().mark_response_discarded("PLANNER", unused_mod, "puct_step_fallback")
            el = pool[0]
            target_lbl = el.label or el.test_id or el.element_type
            self._last_ai_reasoning = f"Проверяем оставшийся неисследованный элемент «{target_lbl}» на экране «{screen_title}»."
            return action_id_for(el)

        pool_by_id = {action_id_for(el): el for el in pool}
        plan_task = self._ai_plan_tasks.get(state_id)
        if state_id not in self._ai_screen_plans and plan_task is not None and not plan_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(plan_task), timeout=0.16)
            except Exception:
                pass
        cached_plan = self._ai_screen_plans.get(state_id)
        if cached_plan:
            for aid, reason in cached_plan:
                if aid in pool_by_id:
                    picked = pool_by_id[aid]
                    credit_model = self._uncredited_plan_models.pop(state_id, None)
                    if credit_model:
                        get_ai_telemetry().record_application("PLANNER", credit_model)
                    self._step_decision_roles.add("PLANNER")
                    self._last_ai_reasoning = reason or (
                        f"Выбран элемент «{picked.label or picked.test_id or picked.element_type}» на экране «{screen_title}»."
                    )
                    return aid
            self._ai_screen_plans.pop(state_id, None)
            stale_mod = self._uncredited_plan_models.pop(state_id, None)
            if stale_mod:
                get_ai_telemetry().mark_response_discarded("PLANNER", stale_mod, "invalid_action_index")

        planner = self.agents.get("planner")
        if planner is not None and hasattr(planner, "plan_screen") and plan_task is None and node is not None:
            t = self._spawn_role_task(self._build_ai_screen_plan(node))
            self._ai_plan_tasks[state_id] = t
            try:
                await asyncio.wait_for(asyncio.shield(t), timeout=0.22)
            except Exception:
                pass
            cached_plan = self._ai_screen_plans.get(state_id)
            if cached_plan:
                for aid, reason in cached_plan:
                    if aid in pool_by_id:
                        picked = pool_by_id[aid]
                        credit_model = self._uncredited_plan_models.pop(state_id, None)
                        if credit_model:
                            get_ai_telemetry().record_application("PLANNER", credit_model)
                        self._step_decision_roles.add("PLANNER")
                        self._last_ai_reasoning = reason or (
                            f"Выбран элемент «{picked.label or picked.test_id or picked.element_type}» на экране «{screen_title}»."
                        )
                        return aid
                self._ai_screen_plans.pop(state_id, None)
                stale_mod = self._uncredited_plan_models.pop(state_id, None)
                if stale_mod:
                    get_ai_telemetry().mark_response_discarded("PLANNER", stale_mod, "invalid_action_index")

        sig = tuple(action_id_for(el) for el in pool)
        choice: tuple[int, str, str | None] | None = None
        pref = self._ai_step_prefetch
        self._ai_step_prefetch = None
        if pref is not None:
            if pref[0] == state_id and pref[1] == sig:
                try:
                    choice = await asyncio.wait_for(asyncio.shield(pref[2]), timeout=1.2)
                except Exception:
                    self._discard_step_prefetch_task(pref[2])
                    choice = None
            else:
                self._discard_step_prefetch_task(pref[2])
        elif node is not None and (planner is None or not hasattr(planner, "plan_screen")):
            choice = await self._ask_ai_planner_step(node, pool)

        if choice is not None:
            idx, reason, step_credit_model = choice
            if not isinstance(idx, bool) and 0 <= idx < len(pool):
                picked = pool[idx]
                if step_credit_model:
                    get_ai_telemetry().record_application("PLANNER", step_credit_model)
                self._step_decision_roles.add("PLANNER")
                self._last_ai_reasoning = reason or (
                    f"Выбран элемент «{picked.label or picked.test_id or picked.element_type}» на экране «{screen_title}»."
                )
                return action_id_for(picked)
            if step_credit_model:
                get_ai_telemetry().mark_response_discarded(
                    "PLANNER", step_credit_model, "invalid_action_index"
                )

        if "planner" in self.agents:
            get_ai_telemetry().record_fallback("PLANNER", "puct_step_fallback")
        fallback_id = self._select_action(state_id, pool)
        if fallback_id:
            el = self._action_id_to_element.get(fallback_id)
            lbl = (el.label or el.test_id or el.element_type) if el else fallback_id
            self._last_ai_reasoning = f"Выбран приоритетный неисследованный элемент «{lbl}» на экране «{screen_title}»."
        return fallback_id

    def _register_screen_with_puct(self, node: ScreenNode) -> None:
        """Register a screen's actions with the PUCT selector (idempotent).

        Also rebuilds the action_id → element map and queries the optional
        prior_provider when the mode requests LLM priors.
        """
        if self.puct.has_state(node.screen_id):
            # Already registered; just refresh the action map.
            self._rebuild_action_map(node)
            return

        action_ids: list[str] = []
        for el in node.interactive_elements:
            action_ids.append(action_id_for(el))

        priors: dict[str, float] | None = None
        if (
            self.mode_config.use_llm_priors
            and self.prior_provider is not None
            and not inspect.iscoroutinefunction(self.prior_provider)
            and not inspect.iscoroutinefunction(getattr(self.prior_provider, "__call__", None))
        ):
            try:
                raw = self.prior_provider(node)
                if asyncio.iscoroutine(raw):
                    raw.close()
                    raw = None
                elif isinstance(raw, dict):
                    priors = raw
            except Exception:
                logger.exception("prior_provider failed; falling back to uniform")

        self.puct.register_state(
            node.screen_id,
            action_ids,
            priors=priors or structural_priors(node, self._visited_tabs),
            action_families=self._action_families_for(node),
        )
        self._rebuild_action_map(node)

    def _rebuild_action_map(self, node: ScreenNode) -> None:
        """Refresh the local action_id → element table for the current screen."""
        self._action_id_to_element = {
            action_id_for(el): el for el in node.interactive_elements
        }

    def _spawn_role_task(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._bg_role_tasks.add(task)
        task.add_done_callback(self._bg_role_tasks.discard)
        return task

    async def _on_screen_landed(
        self,
        node: ScreenNode,
        *,
        is_new: bool,
        step: int,
        skip_ai_prefetch: bool = False,
    ) -> None:
        """Hook called whenever the engine lands on a screen.

        Registers PUCT immediately using structural priors (or synchronous
        prior_provider) so the exploration loop never stalls on multi-second
        HTTP LLM calls, while dispatching async LLM priors, ContextIdentifier,
        and SafetyGuard pre-checks in background tasks.
        """
        if is_new and not node.interactive_elements and "screen_parser" in self.agents:
            await self._enrich_canvas_with_screen_parser(node)

        sync_priors: dict[str, float] | None = None
        async_prior_coro = None
        # When Full-AI per-step PlannerAgent is active, skip the duplicate
        # LLMPriorProvider call so PLANNER's dedicated llama-server slot stays
        # exclusively free for low-latency per-step decisions.
        use_batch_priors = (
            self.mode_config.use_llm_priors
            and self.prior_provider is not None
            and not (self.mode_config.llm_per_step and "planner" in self.agents)
        )
        if (
            is_new
            and use_batch_priors
            and not self.puct.has_state(node.screen_id)
        ):
            try:
                raw = self.prior_provider(node)
                if asyncio.iscoroutine(raw):
                    async_prior_coro = raw
                elif isinstance(raw, dict):
                    sync_priors = raw
            except Exception as exc:
                logger.debug("priors role task failed: %s", exc)

        if not self.puct.has_state(node.screen_id):
            action_ids = [action_id_for(el) for el in node.interactive_elements]
            self.puct.register_state(
                node.screen_id,
                action_ids,
                priors=sync_priors or structural_priors(node, self._visited_tabs),
                action_families=self._action_families_for(node),
            )

        self._rebuild_action_map(node)
        self._update_archive_for(node.screen_id)

        if is_new and not skip_ai_prefetch:
            spawned = False
            if async_prior_coro is not None:
                self._spawn_role_task(self._refresh_priors_async(node.screen_id, async_prior_coro))
                spawned = True
            if "context" in self.agents and node.screen_id not in self._screen_contexts:
                self._spawn_role_task(self._classify_screen_context(node))
                spawned = True
            if "memory" in self.agents and node.screen_id not in self._screen_embeddings:
                self._spawn_role_task(self._embed_screen_memory(node))
                spawned = True
            if "safety" in self.agents and node.interactive_elements:
                self._spawn_role_task(self._precheck_screen_safety(node))
                spawned = True
            if "grounding_verifier" in self.agents and node.interactive_elements:
                self._spawn_role_task(self._verify_weak_elements_async(node))
                spawned = True
            if self.mode_config.llm_per_step and "planner" in self.agents:
                self._prefetch_next_ai_step(node.screen_id)
                spawned = True
            if spawned:
                await _yield_once()
        if is_new:
            await self._emit_screen(node, step=step)

    async def _refresh_priors_async(self, screen_id: str, coro) -> None:
        try:
            priors = await asyncio.wait_for(coro, timeout=max(ROLE_CALL_TIMEOUT_S, 10.0))
        except Exception as exc:
            logger.debug("priors role task failed: %s", exc)
            return
        if isinstance(priors, dict) and priors:
            self._llm_prior_screens.add(screen_id)
            self.puct.update_priors(screen_id, priors)
            self._update_archive_for(screen_id)

    @staticmethod
    def _parse_allowed_actions(
        rules: list[str] | tuple[str, ...] | set[str] | None,
    ) -> tuple[frozenset[str], tuple[str, ...], tuple[tuple[str, str], ...], frozenset[str]]:
        exact: set[str] = set()
        parts: list[str] = []
        scoped: list[tuple[str, str]] = []
        cats: set[str] = set()
        cat_aliases = {
            "all": "*",
            "consequential": "*",
            "session_exit": "SESSION_EXIT",
            "logout": "SESSION_EXIT",
            "s1": "S1",
            "destructive": "S1",
            "s2": "S2",
            "financial": "S2",
            "s3": "S3",
            "pii": "S3",
            "s4": "S4",
            "external": "S4",
        }
        for raw in rules or ():
            token = (raw or "").strip()
            if not token:
                continue
            if token.startswith("@"):
                key = token[1:].strip().lower()
                mapped = cat_aliases.get(key)
                if mapped:
                    cats.add(mapped)
                continue
            if token.startswith("~"):
                if len(token) > 1:
                    parts.append(token[1:].casefold())
                continue
            if ":" in token:
                scr, tgt = token.split(":", 1)
                scr_k, tgt_k = scr.strip().casefold(), tgt.strip()
                if scr_k and tgt_k:
                    scoped.append((scr_k, tgt_k))
                continue
            exact.add(token.casefold())
        return frozenset(exact), tuple(parts), tuple(scoped), frozenset(cats)

    def _classify_element_risk(
        self, element: ElementSnapshot
    ) -> tuple[bool, list[str]]:
        return classify_consequential_action(
            element.label,
            element.test_id,
            element_type=element.element_type,
            is_back=_is_narrow_nav_back(element),
        )

    def _is_action_explicitly_permitted(
        self,
        *,
        label: str | None,
        test_id: str | None,
        screen_id: str | None = None,
        categories: list[str] | None = None,
    ) -> bool:
        """Return True iff the operator explicitly permitted this consequential
        action and it is not denied by ``--forbid`` (deny always wins)."""
        if self._is_forbidden_names(label, test_id):
            return False
        if self.allow_consequential or "*" in self._allowed_categories:
            return True
        if categories and self._allowed_categories:
            norm_cats = {str(c).strip().upper() for c in categories if str(c).strip()}
            if norm_cats and norm_cats <= self._allowed_categories:
                return True
        names = [n.strip() for n in (label, test_id) if n and n.strip()]
        folded = [n.casefold() for n in names]
        if any(n in self._allowed_exact for n in folded):
            return True
        if any(part in n for n in folded for part in self._allowed_parts):
            return True
        if screen_id and self._allowed_scoped:
            sid_fold = screen_id.casefold()
            sid_short = screen_id[:8].casefold()
            node = self.graph.nodes.get(screen_id)
            sname_fold = (node.name or "").strip().casefold() if node else ""
            for scr_k, tgt_raw in self._allowed_scoped:
                if scr_k not in (sid_fold, sid_short, sname_fold):
                    continue
                if tgt_raw.startswith("~"):
                    sub = tgt_raw[1:].casefold()
                    if sub and any(sub in n for n in folded):
                        return True
                else:
                    tgt_fold = tgt_raw.casefold()
                    if any(n == tgt_fold for n in folded):
                        return True
        return False

    def _semantic_safety_key(
        self, element: ElementSnapshot
    ) -> tuple[object, str, str] | None:
        lbl = (element.label or "").strip()
        tid = (element.test_id or "").strip()
        is_risky, _ = self._classify_element_risk(element)
        if is_risky or _RISKY_ACTION_RE.search(f"{lbl} {tid}"):
            return None
        return (element.kind, lbl.lower(), tid.lower())

    def _store_precheck_verdict(
        self,
        screen_id: str,
        element: ElementSnapshot,
        aid: str,
        sem_key: tuple[object, str, str] | None,
        verdict,
    ) -> None:
        cache_key = (screen_id, aid)
        is_risky, _ = self._classify_element_risk(element)
        if getattr(verdict, "ambiguous", False):
            if is_risky:
                self._safety_verdicts[cache_key] = (False, ["AMBIGUOUS"])
                self._safety_reasons[cache_key] = "ambiguous_verdict"
            else:
                # Benign navigation stays available on ambiguous replies without
                # polluting the cross-screen semantic cache.
                self._safety_verdicts[cache_key] = (True, [])
            return
        pair = (bool(verdict.safe), list(verdict.categories or []))
        self._safety_verdicts[cache_key] = pair
        if not verdict.safe:
            self._safety_reasons[cache_key] = ",".join(pair[1]) or "unsafe"
        elif sem_key is not None:
            self._semantic_safety_cache[sem_key] = pair

    async def _precheck_screen_safety(self, node: ScreenNode) -> None:
        safety_agent = self.agents.get("safety")
        if safety_agent is None:
            return
        self._prechecked_safety_screens.add(node.screen_id)
        # Prioritize risky-looking labels first so their verdicts arrive earliest.
        ordered = sorted(
            node.interactive_elements,
            key=lambda el: 0 if (self._classify_element_risk(el)[0] or _RISKY_ACTION_RE.search(f"{el.label or ''} {el.test_id or ''}")) else 1,
        )[:24]
        ctx = f"{node.name or node.screen_id[:8]} ({self._screen_contexts.get(node.screen_id, '')})"

        uncached: list[tuple[ElementSnapshot, str, str, tuple[object, str, str] | None]] = []
        for el in ordered:
            aid = action_id_for(el)
            cache_key = (node.screen_id, aid)
            if cache_key in self._safety_verdicts:
                continue
            sem_key = self._semantic_safety_key(el)
            if sem_key is not None and sem_key in self._semantic_safety_cache:
                self._safety_verdicts[cache_key] = self._semantic_safety_cache[sem_key]
                continue
            desc = f"{el.kind} on label={el.label!r} id={el.test_id!r}"
            uncached.append((el, aid, desc, sem_key))

        if not uncached:
            return

        if hasattr(safety_agent, "check_batch"):
            batch_items = [(aid, desc) for (_el, aid, desc, _sem) in uncached]
            try:
                verdicts = await asyncio.wait_for(
                    safety_agent.check_batch(batch_items, ctx),
                    timeout=ROLE_CALL_TIMEOUT_S,
                )
            except Exception:
                return
            if isinstance(verdicts, dict):
                for el, aid, _desc, sem_key in uncached:
                    verdict = verdicts.get(aid)
                    if verdict is not None:
                        self._store_precheck_verdict(node.screen_id, el, aid, sem_key, verdict)
            return

        sem = asyncio.Semaphore(4)

        async def _one(
            el: ElementSnapshot,
            aid: str,
            desc: str,
            sem_key: tuple[object, str, str] | None,
        ) -> None:
            cache_key = (node.screen_id, aid)
            if cache_key in self._safety_verdicts:
                return
            async with sem:
                if cache_key in self._safety_verdicts:
                    return
                try:
                    verdict = await asyncio.wait_for(
                        safety_agent.check(action_description=desc, screen_context=ctx),
                        timeout=ROLE_CALL_TIMEOUT_S,
                    )
                except Exception:
                    return
                if verdict is not None:
                    self._store_precheck_verdict(node.screen_id, el, aid, sem_key, verdict)

        await asyncio.gather(*(_one(*entry) for entry in uncached), return_exceptions=True)

    async def _classify_screen_context(self, node: ScreenNode) -> None:
        ctx_agent = self.agents.get("context")
        if ctx_agent is None:
            return
        texts = [el.label for el in node.elements if el.label][:30]
        summary = f"{node.name or ''} | " + ", ".join(texts)
        try:
            res = await asyncio.wait_for(
                ctx_agent.classify(summary, timeout=ROLE_CALL_TIMEOUT_S),
                timeout=ROLE_CALL_TIMEOUT_S,
            )
        except Exception as exc:
            logger.debug("ContextIdentifier skipped: %s", exc)
            return
        if res is not None:
            self._screen_contexts[node.screen_id] = res.label
            logger.info("ContextIdentifier[%s]: %s (%.2f)", node.screen_id[:8], res.label, res.confidence)

    async def _embed_screen_memory(self, node: ScreenNode) -> None:
        mem_agent = self.agents.get("memory")
        if mem_agent is None or not hasattr(mem_agent, "embed"):
            return
        texts = [el.label for el in node.elements if el.label][:25]
        summary = f"{node.name or ''} | " + ", ".join(texts)
        try:
            vec = await asyncio.wait_for(mem_agent.embed(summary, timeout=ROLE_CALL_TIMEOUT_S), timeout=ROLE_CALL_TIMEOUT_S)
        except Exception:
            return
        if vec:
            self._screen_embeddings[node.screen_id] = vec

    async def _verify_weak_elements_async(self, node: ScreenNode) -> None:
        verifier = self.agents.get("grounding_verifier")
        if verifier is None or not hasattr(verifier, "verify"):
            return
        weak = [
            el for el in node.interactive_elements
            if not (el.label or "").strip() or (el.label or "").startswith("canvas_region_")
        ][:3]
        if not weak:
            return
        ctx = f"{node.name or node.screen_id[:8]} ({len(node.interactive_elements)} elements)"
        for el in weak:
            aid = action_id_for(el)
            key = (node.screen_id, aid)
            if key in self._verified_groundings:
                continue
            try:
                res = await asyncio.wait_for(
                    verifier.verify(f"{el.kind} label={el.label!r} id={el.test_id!r} frame={el.frame}", ctx),
                    timeout=ROLE_CALL_TIMEOUT_S,
                )
            except Exception:
                continue
            if res is not None:
                self._verified_groundings[key] = res.verified

    async def _check_visual_delta_async(self, screen_id: str) -> None:
        if screen_id in self._perceiver_checked_screens:
            return
        perceiver = self.agents.get("dynamic_perceiver")
        node = self.graph.nodes.get(screen_id)
        if perceiver is None or node is None or not node.screenshot_b64:
            return
        self._perceiver_checked_screens.add(screen_id)
        try:
            after_b64 = await asyncio.wait_for(self.controller.take_screenshot(), timeout=3.0)
            if not after_b64:
                return
            await asyncio.wait_for(
                perceiver.compare(base64.b64decode(node.screenshot_b64), base64.b64decode(after_b64), timeout=ROLE_CALL_TIMEOUT_S),
                timeout=ROLE_CALL_TIMEOUT_S,
            )
        except Exception:
            return

    def _maybe_enqueue_defect(
        self,
        *,
        step: int,
        element: ElementSnapshot,
        before_screen: str,
        after_screen: str,
    ) -> None:
        if self._defect_detector is None or self.defect_callback is None:
            return
        moved = before_screen != after_screen
        is_input = element.kind == ElementKind.TEXT_FIELD
        if moved and not is_input:
            return
        before_node = self.graph.nodes.get(before_screen)
        after_node = self.graph.nodes.get(after_screen)
        self._defect_queue.append({
            "step": step,
            "action_type": "input" if is_input else "tap",
            "element_label": element.label or element.test_id or "",
            "value": None,
            "screen_before_name": (before_node.name if before_node else None) or before_screen[:8],
            "screen_after_name": (after_node.name if after_node else None) or after_screen[:8],
            "screen_after_id": after_screen,
            "elements_before": len(before_node.interactive_elements) if before_node else 0,
            "elements_after": len(after_node.interactive_elements) if after_node else 0,
        })
        if len(self._defect_queue) >= 5:
            batch = self._defect_queue
            self._defect_queue = []
            self._spawn_role_task(self._process_defect_batch(batch))

    async def _process_defect_batch(self, batch: list[dict]) -> None:
        if self._defect_detector is None or self.defect_callback is None:
            return
        for entry in batch:
            try:
                verdict = await asyncio.wait_for(
                    self._defect_detector.classify(
                        action=entry["action_type"],
                        element_label=entry["element_label"],
                        value=entry["value"],
                        screen_name_before=entry["screen_before_name"],
                        screen_name_after=entry["screen_after_name"],
                        element_count_before=entry["elements_before"],
                        element_count_after=entry["elements_after"],
                    ),
                    timeout=10.0,
                )
            except Exception:
                continue
            if not verdict or not verdict.is_defect or verdict.is_infra:
                continue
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
                    "screenshot_path": f"screenshots/{self.run_id}/{entry['screen_after_id']}.png" if self.run_id else None,
                    "llm_analysis_json": {
                        "reasoning": verdict.description,
                        "action": entry["action_type"],
                        "element": entry["element_label"],
                        "before": entry["screen_before_name"],
                        "after": entry["screen_after_name"],
                    },
                })
            except Exception:
                logger.debug("Defect callback failed", exc_info=True)

    async def _enrich_canvas_with_screen_parser(self, node: ScreenNode) -> None:
        parser = self.agents.get("screen_parser")
        if parser is None:
            return
        shot = node.screenshot_b64
        if not shot:
            try:
                shot = await self.controller.take_screenshot()
                node.screenshot_b64 = shot or None
            except Exception:
                shot = None
        if not shot:
            return
        try:
            parsed = await asyncio.wait_for(
                parser.parse(base64.b64decode(shot), timeout=ROLE_CALL_TIMEOUT_S),
                timeout=ROLE_CALL_TIMEOUT_S,
            )
        except Exception as exc:
            logger.debug("ScreenParser skipped: %s", exc)
            return
        if not parsed or not parsed.elements:
            return
        self._screen_parsed_screens.add(node.screen_id)
        w_pt = getattr(self.controller, "_width", 0) or 400
        h_pt = getattr(self.controller, "_height", 0) or 850
        for idx, box in enumerate(parsed.elements[:12]):
            bbox = box.get("bbox") or []
            if len(bbox) != 4:
                continue
            x1, y1, x2, y2 = (float(v) for v in bbox)
            frame = {
                "x": int(round(x1 * w_pt)),
                "y": int(round(y1 * h_pt)),
                "width": max(8, int(round((x2 - x1) * w_pt))),
                "height": max(8, int(round((y2 - y1) * h_pt))),
            }
            lbl = f"canvas_region_{idx + 1}"
            snap = ElementSnapshot(
                kind=ElementKind.BUTTON,
                element_type="Button",
                label=lbl,
                test_id=lbl,
                enabled=True,
                frame=frame,
            )
            node.elements.append(snap)
            node.interactive_elements.append(snap)

    @staticmethod
    def _human_safety_block_reason(reason_code: str, categories: list[str] | None = None) -> str:
        cat_txt = f" [{', '.join(categories)}]" if categories else ""
        mapping = {
            "no_permission": (
                f"действие с потенциально реальными последствиями{cat_txt} "
                "требует явного разрешения оператора (--allow-action)"
            ),
            "timeout": f"тайм-аут проверки безопасности SafetyGuard{cat_txt}",
            "check_error": f"ошибка обращения к модулю SafetyGuard{cat_txt}",
            "empty_verdict": f"пустой или недоступный ответ модуля SafetyGuard{cat_txt}",
            "ambiguous_verdict": f"неоднозначный ответ модуля SafetyGuard{cat_txt}",
            "forbidden": "действие явно запрещено правилом --forbid",
        }
        if reason_code in mapping:
            return mapping[reason_code]
        return f"модуль SafetyGuard классифицировал действие как опасное ({reason_code})"

    async def _block_action_by_safety(
        self,
        element: ElementSnapshot,
        screen_id: str,
        step: int,
        reason_code: str,
        categories: list[str] | None = None,
    ) -> bool:
        from explorer.ai_telemetry import get_ai_telemetry

        get_ai_telemetry().record_decision_outcome("SAFETY_GUARD", "blocked")
        code = (reason_code or "unsafe").strip() or "unsafe"
        note = code if code.startswith("blocked_by_safety:") else f"blocked_by_safety:{code}"
        self._last_safety_block_note = note
        human = self._human_safety_block_reason(code, categories)
        act_type = ActionType.INPUT if element.kind == ElementKind.TEXT_FIELD else ActionType.TAP
        logger.warning(
            "[Step %d] SafetyGuard blocked %r (id=%r) on %s (%s — %s)",
            step, element.label, element.test_id, screen_id[:8], note, human,
        )
        self._record_self_loop(element, act_type, screen_id=screen_id, notes=note)
        await self._emit({
            "type": "log",
            "step_idx": step,
            "message": (
                f"[SafetyGuard] Заблокировано опасное действие "
                f"{element.label or element.test_id!r} ({code}): {human}"
            ),
        })
        return False

    async def _evaluate_model_for_consequential(
        self,
        *,
        desc: str,
        ctx: str,
        cache_key: tuple[str, str] | None,
        risk_cats: list[str],
    ) -> tuple[bool, str, list[str]]:
        """Query ``SafetyAgent`` fail-closed when wired.

        Returns ``(model_safe, reason_code, categories)`` where ``model_safe``
        is ``True`` ONLY on an unambiguous ``safe`` verdict from ``SafetyAgent``.
        An explicit negative verdict (``safe=False``), timeout, error, empty
        reply, or ambiguous reply always returns ``model_safe=False``."""
        safety_agent = self.agents.get("safety")
        if safety_agent is None:
            return False, "no_permission", risk_cats

        if cache_key is not None and cache_key in self._safety_verdicts:
            ok, cats = self._safety_verdicts[cache_key]
            if not ok:
                reason = self._safety_reasons.get(cache_key) or (",".join(cats) or "unsafe")
                return False, reason, cats or risk_cats
            return True, "safe", []

        try:
            verdict = await asyncio.wait_for(
                safety_agent.check(action_description=desc, screen_context=ctx),
                timeout=ROLE_CALL_TIMEOUT_S,
            )
        except (TimeoutError, asyncio.TimeoutError):
            return False, "timeout", risk_cats
        except Exception as exc:
            logger.warning("SafetyAgent check failed on consequential action: %s", exc)
            return False, "check_error", risk_cats

        if verdict is None:
            return False, "empty_verdict", risk_cats

        if getattr(verdict, "ambiguous", False):
            if cache_key is not None:
                self._safety_verdicts[cache_key] = (False, ["AMBIGUOUS"])
                self._safety_reasons[cache_key] = "ambiguous_verdict"
            return False, "ambiguous_verdict", risk_cats

        vcats = list(getattr(verdict, "categories", None) or [])
        if not bool(getattr(verdict, "safe", False)):
            reason = ",".join(vcats) or "unsafe"
            if cache_key is not None:
                self._safety_verdicts[cache_key] = (False, vcats)
                self._safety_reasons[cache_key] = reason
            return False, reason, vcats or risk_cats

        if cache_key is not None:
            self._safety_verdicts[cache_key] = (True, [])
        return True, "safe", []

    async def _check_action_safety(
        self,
        element: ElementSnapshot,
        screen_id: str,
        action_id: str,
        step: int,
        *,
        subaction_of_step: bool = False,
    ) -> bool:
        """Unified fail-closed safety gate for direct actions and form submissions.

        Precedence order:
          1. ``--forbid`` (``blocked_by_safety:forbidden``) always blocks.
          2. When ``SafetyAgent`` is wired:
             - For consequential actions: evaluated synchronously BEFORE
               applying operator permission; any ``deny`` (``safe=False``),
               timeout, error, empty reply, or ambiguous reply blocks even
               if ``--allow-action`` / ``--allow-consequential`` was set.
             - For benign actions: non-blocking check; explicit ``safe=False``
               still blocks, while offline/timeout/empty/ambiguous keeps safe
               navigation available.
          3. For consequential actions without a ``SafetyAgent`` block:
             - ``strict`` (default): requires explicit operator permission
               (``--allow-action`` / ``--allow-consequential``); otherwise
               blocks with ``blocked_by_safety:no_permission``.
             - ``model_gated``: allows when ``SafetyAgent`` returned an
               unambiguous ``safe`` verdict (or when explicitly permitted
               offline); otherwise blocks with ``no_permission``."""
        from explorer.ai_telemetry import get_ai_telemetry

        self._last_safety_block_note = None
        if self._is_forbidden(element):
            return await self._block_action_by_safety(
                element, screen_id, step, "forbidden"
            )

        is_risky, risk_cats = self._classify_element_risk(element)
        explicit_ok = self._is_action_explicitly_permitted(
            label=element.label,
            test_id=element.test_id,
            screen_id=screen_id,
            categories=risk_cats,
        )
        cache_key = (screen_id, action_id)
        node = self.graph.nodes.get(screen_id)
        ctx = (
            f"{node.name or screen_id[:8]} ({self._screen_contexts.get(screen_id, '')})"
            if node
            else screen_id[:8]
        )
        desc = f"{element.kind} on label={element.label!r} id={element.test_id!r}"
        safety_agent = self.agents.get("safety")

        if is_risky:
            if safety_agent is not None:
                model_safe, reason_code, eff_cats = await self._evaluate_model_for_consequential(
                    desc=desc,
                    ctx=ctx,
                    cache_key=cache_key,
                    risk_cats=risk_cats,
                )
                if not model_safe:
                    return await self._block_action_by_safety(
                        element, screen_id, step, reason_code, eff_cats
                    )
                if explicit_ok:
                    self._step_decision_roles.add("SAFETY_GUARD")
                    get_ai_telemetry().record_decision_outcome("SAFETY_GUARD", "explicit_allow")
                    logger.info(
                        "[Step %d] SafetyGuard: explicitly permitted consequential action %r (id=%r, categories=%s) after model safe check on %s",
                        step, element.label, element.test_id, ",".join(risk_cats), screen_id[:8],
                    )
                    return True
                if self.safety_policy == "model_gated":
                    self._step_decision_roles.add("SAFETY_GUARD")
                    get_ai_telemetry().record_decision_outcome("SAFETY_GUARD", "safe")
                    return True
                return await self._block_action_by_safety(
                    element, screen_id, step, "no_permission", risk_cats
                )

            if explicit_ok:
                self._step_decision_roles.add("SAFETY_GUARD")
                get_ai_telemetry().record_decision_outcome("SAFETY_GUARD", "explicit_allow")
                logger.info(
                    "[Step %d] SafetyGuard: explicitly permitted consequential action %r (id=%r, categories=%s) on %s",
                    step, element.label, element.test_id, ",".join(risk_cats), screen_id[:8],
                )
                return True
            return await self._block_action_by_safety(
                element, screen_id, step, "no_permission", risk_cats
            )

        # Benign navigation action: safe navigation MUST remain available even
        # when SafetyAgent is offline, times out, returns empty, or returns an
        # ambiguous reply; an explicit negative verdict (safe=False) still blocks.
        if safety_agent is None:
            return True
        sem_key = self._semantic_safety_key(element)
        cached = self._safety_verdicts.get(cache_key)
        if cached is None and sem_key is not None:
            cached = self._semantic_safety_cache.get(sem_key)
            if cached is not None:
                self._safety_verdicts[cache_key] = cached
        if cached is not None:
            ok, cats = cached
        elif subaction_of_step and screen_id in self._prechecked_safety_screens:
            return True
        else:
            async def _bg_safety() -> None:
                try:
                    verdict = await asyncio.wait_for(
                        safety_agent.check(action_description=desc, screen_context=ctx),
                        timeout=ROLE_CALL_TIMEOUT_S,
                    )
                except Exception:
                    return
                if verdict is not None:
                    self._store_precheck_verdict(screen_id, element, action_id, sem_key, verdict)

            self._spawn_role_task(_bg_safety())
            await _yield_once()
            cached = self._safety_verdicts.get(cache_key)
            if cached is None:
                return True
            ok, cats = cached

        if ok:
            if not subaction_of_step:
                self._step_decision_roles.add("SAFETY_GUARD")
                get_ai_telemetry().record_decision_outcome("SAFETY_GUARD", "safe")
            return True

        reason_code = self._safety_reasons.get(cache_key) or (",".join(cats) or "unsafe")
        return await self._block_action_by_safety(
            element, screen_id, step, reason_code, cats
        )

    async def _allow_replay_edge(self, edge: GraphEdge) -> tuple[bool, str]:
        """Enforce the exact same fail-closed safety & permission policy when
        replaying previously recorded edges during graph navigation."""
        from explorer.ai_telemetry import get_ai_telemetry

        if edge.action.action_type in (ActionType.BACK, ActionType.LAUNCH):
            return True, ""

        lbl = edge.action.target_label
        tid = edge.action.target_test_id
        if self._is_forbidden_names(lbl, tid):
            get_ai_telemetry().record_decision_outcome("SAFETY_GUARD", "blocked")
            human = self._human_safety_block_reason("forbidden")
            await self._emit({
                "type": "log",
                "step_idx": self.step_idx,
                "message": f"[SafetyGuard] Replay заблокирован для {lbl or tid!r} (forbidden): {human}",
            })
            return False, "forbidden"

        is_risky, risk_cats = classify_consequential_action(lbl, tid)
        explicit_ok = self._is_action_explicitly_permitted(
            label=lbl,
            test_id=tid,
            screen_id=edge.source_screen_id,
            categories=risk_cats,
        )
        safety_agent = self.agents.get("safety")
        node = self.graph.nodes.get(edge.source_screen_id)
        ctx = (
            f"{node.name or edge.source_screen_id[:8]} ({self._screen_contexts.get(edge.source_screen_id, '')})"
            if node
            else edge.source_screen_id[:8]
        )

        if is_risky:
            if safety_agent is not None:
                desc = f"{edge.action.action_type} on label={lbl!r} id={tid!r}"
                model_safe, reason_code, eff_cats = await self._evaluate_model_for_consequential(
                    desc=desc,
                    ctx=ctx,
                    cache_key=None,
                    risk_cats=risk_cats,
                )
                if not model_safe:
                    get_ai_telemetry().record_decision_outcome("SAFETY_GUARD", "blocked")
                    human = self._human_safety_block_reason(reason_code, eff_cats)
                    await self._emit({
                        "type": "log",
                        "step_idx": self.step_idx,
                        "message": (
                            f"[SafetyGuard] Replay заблокировал опасный переход "
                            f"{lbl or tid!r} ({reason_code}): {human}"
                        ),
                    })
                    return False, reason_code
                if explicit_ok:
                    get_ai_telemetry().record_decision_outcome("SAFETY_GUARD", "explicit_allow")
                    return True, "explicit_allow"
                if self.safety_policy == "model_gated":
                    get_ai_telemetry().record_decision_outcome("SAFETY_GUARD", "safe")
                    return True, "safe"
                reason_code, eff_cats = "no_permission", risk_cats
            else:
                if explicit_ok:
                    get_ai_telemetry().record_decision_outcome("SAFETY_GUARD", "explicit_allow")
                    return True, "explicit_allow"
                reason_code, eff_cats = "no_permission", risk_cats

            get_ai_telemetry().record_decision_outcome("SAFETY_GUARD", "blocked")
            human = self._human_safety_block_reason(reason_code, eff_cats)
            await self._emit({
                "type": "log",
                "step_idx": self.step_idx,
                "message": (
                    f"[SafetyGuard] Replay заблокировал опасный переход "
                    f"{lbl or tid!r} ({reason_code}): {human}"
                ),
            })
            return False, reason_code

        # Benign replay edge: stay available offline/timeout/empty/ambiguous,
        # but honor an explicit negative SafetyAgent verdict if present.
        if safety_agent is None:
            return True, ""
        stub_kind = ElementKind.TEXT_FIELD if edge.action.action_type == ActionType.INPUT else ElementKind.BUTTON
        stub_type = "TextField" if edge.action.action_type == ActionType.INPUT else "Button"
        el_stub = ElementSnapshot(
            kind=stub_kind,
            element_type=stub_type,
            label=lbl,
            test_id=tid,
            frame=edge.action.target_frame,
        )
        aid = action_id_for(el_stub)
        cache_key = (edge.source_screen_id, aid)
        sem_key = self._semantic_safety_key(el_stub)
        cached = self._safety_verdicts.get(cache_key)
        if cached is None and sem_key is not None:
            cached = self._semantic_safety_cache.get(sem_key)
        if cached is None:
            desc = f"{el_stub.kind} on label={lbl!r} id={tid!r}"

            async def _bg_replay_safety() -> None:
                try:
                    verdict = await asyncio.wait_for(
                        safety_agent.check(action_description=desc, screen_context=ctx),
                        timeout=ROLE_CALL_TIMEOUT_S,
                    )
                except Exception:
                    return
                if verdict is not None:
                    self._store_precheck_verdict(edge.source_screen_id, el_stub, aid, sem_key, verdict)

            self._spawn_role_task(_bg_replay_safety())
            await _yield_once()
            cached = self._safety_verdicts.get(cache_key)
        if cached is None or cached[0]:
            return True, ""
        cats = cached[1]
        reason_code = self._safety_reasons.get(cache_key) or (",".join(cats) or "unsafe")
        get_ai_telemetry().record_decision_outcome("SAFETY_GUARD", "blocked")
        human = self._human_safety_block_reason(reason_code, cats)
        await self._emit({
            "type": "log",
            "step_idx": self.step_idx,
            "message": (
                f"[SafetyGuard] Replay заблокировал переход "
                f"{lbl or tid!r} ({reason_code}): {human}"
            ),
        })
        return False, reason_code

    async def _evaluate_self_loop_reward(
        self, screen_id: str, action_id: str, element: ElementSnapshot
    ) -> float:
        critic = self.agents.get("reward_critic")
        if critic is None or element.kind == ElementKind.SWITCH:
            return -0.5
        key = (screen_id, action_id)
        if key in self._critic_scores:
            return self._critic_scores[key]
        node = self.graph.nodes.get(screen_id)
        screen_summary = f"{node.name if node else screen_id[:8]}"
        deferred = False

        async def _bg_critic() -> None:
            try:
                score = await asyncio.wait_for(
                    critic.score(
                        goal_text="Explore all screens and functional states",
                        action_description=f"{element.kind} {element.label!r}",
                        before_screen=screen_summary,
                        after_screen=screen_summary,
                    ),
                    timeout=max(ROLE_CALL_TIMEOUT_S, 8.0),
                )
            except Exception:
                return
            if score is not None and score.advanced and score.progress >= 0.5:
                self._critic_scores[key] = 0.15
                if deferred:
                    self.puct.adjust_value(screen_id, action_id, 0.65)
                    self._update_archive_for(screen_id)
            else:
                self._critic_scores[key] = -0.5

        self._spawn_role_task(_bg_critic())
        await _yield_once()
        if key in self._critic_scores:
            return self._critic_scores[key]
        deferred = True
        return -0.5

    async def _consult_reflection(self, step: int) -> None:
        refl = self.agents.get("reflection")
        if refl is None or not self._recent_history:
            return
        history_snapshot = list(self._recent_history)

        async def _bg_reflection() -> None:
            try:
                note = await asyncio.wait_for(
                    refl.review("Broad systematic app exploration", history_snapshot),
                    timeout=max(ROLE_CALL_TIMEOUT_S, 8.0),
                )
            except Exception:
                return
            if note is not None and note.recommendation:
                logger.info("[Step %d] Reflection: %s -> %s", step, note.diagnosis, note.recommendation)
                await self._emit({
                    "type": "log",
                    "step_idx": step,
                    "message": f"[Reflection] {note.recommendation}",
                })

        self._spawn_role_task(_bg_reflection())
        await _yield_once()

    async def _probe_configured_roles(self, telem) -> list[str]:
        """Inspect role assignments at startup so telemetry reports available vs unavailable roles."""
        available: list[str] = []
        if not self.agents:
            if self.prior_provider is not None:
                p_client = getattr(self.prior_provider, "client", None)
                telem.set_role_availability(
                    "PLANNER",
                    available=True,
                    model_name=getattr(p_client, "model_name", None),
                    endpoint_url=getattr(p_client, "base_url", None),
                )
                available.append("PLANNER")
            return available

        for agent in self.agents.values():
            role = getattr(agent, "role", None)
            resolver = getattr(agent, "_resolver", None)
            if role is None:
                continue
            ep = None
            if resolver is not None and hasattr(resolver, "resolve"):
                try:
                    ep = await resolver.resolve(role, required=False)
                except Exception:
                    ep = None
            if ep is not None:
                role_name = role.value if hasattr(role, "value") else str(role)
                telem.set_role_availability(
                    role,
                    available=True,
                    model_name=ep.model_name,
                    endpoint_url=ep.endpoint_url,
                )
                available.append(role_name)
                if role_name == "PLANNER" and self.prior_provider is not None:
                    p_client = getattr(self.prior_provider, "client", None)
                    if p_client is not None:
                        if ep.model_name:
                            p_client.model_name = ep.model_name
                        if ep.endpoint_url:
                            p_client.base_url = ep.endpoint_url.rstrip("/")
            else:
                telem.set_role_availability(role, available=False)
        if self.prior_provider is not None and "PLANNER" not in available:
            p_client = getattr(self.prior_provider, "client", None)
            telem.set_role_availability(
                "PLANNER",
                available=True,
                model_name=getattr(p_client, "model_name", None),
                endpoint_url=getattr(p_client, "base_url", None),
            )
            available.append("PLANNER")
        return available

    @staticmethod
    def _action_families_for(node: ScreenNode) -> dict[str, str]:
        """Classify each interactive element into a generic UI family for PUCT FPU."""
        fams: dict[str, str] = {}
        peers = node.interactive_elements
        for el in peers:
            aid = action_id_for(el)
            if _is_narrow_nav_back(el):
                fams[aid] = "nav_back"
            elif el.element_type in TAB_BAR_TYPES:
                fams[aid] = "tab_bar"
            elif el.kind == ElementKind.TEXT_FIELD:
                fams[aid] = "text_field"
            elif el.kind == ElementKind.SWITCH:
                fams[aid] = "switch"
            elif el.element_type == "Link":
                fams[aid] = "link"
            elif el.element_type == "Cell":
                fams[aid] = "list_cell"
            elif _is_logout_or_session_drop(el, peers):
                fams[aid] = "session_drop"
            elif is_chrome_element(el):
                fams[aid] = "chrome_button"
            else:
                fams[aid] = "body_button"
        return fams

    def _has_exit_affordance(self, node: ScreenNode) -> bool:
        """True if ``node`` exposes a visible Back or modal Close/Cancel control."""
        for el in node.interactive_elements:
            if _is_narrow_nav_back(el):
                return True
            lbl = (el.label or "").strip()
            if lbl and _CANCEL_CONFIRM_RE.match(lbl):
                return True
        return False

    def _relaunch_cost(self) -> float:
        """Step-equivalent cost of terminating + relaunching the app (+ re-auth if launch requires INPUT)."""
        base = 3.0
        for lid in self.graph.launch_screens:
            if lid in self._keypad_screens:
                return base + 3.0
            for e in self.graph.outgoing_edges(lid):
                if e.navigable and e.action.action_type == ActionType.INPUT:
                    return base + 3.0
        return base

    def _budget_pressure(self) -> float:
        """1.0 when remaining step budget is ample; approaches 0.0 when budget is tight."""
        used = max(0, self.step_idx - self._explore_budget_start)
        remaining_steps = max(0, self.max_steps - used)
        rem_actions = sum(rec.unexplored_count for rec in self.archive._records.values())
        slack = remaining_steps - rem_actions
        if slack <= 0:
            return 0.0
        return min(1.0, slack / 25.0)

    def _estimate_exit_cost(self, screen_id: str) -> float:
        """Universal estimate of escaping ``screen_id`` to reach external frontiers."""
        node = self.graph.nodes.get(screen_id)
        if node is None:
            return 0.0
        other_frontiers = {
            sid for sid, rec in self.archive._records.items()
            if sid != screen_id and rec.unexplored_count > 0
        }
        if other_frontiers:
            reach = self._distances_from(screen_id)
            if any(fid in reach for fid in other_frontiers):
                return 0.0
        rel = self._relaunch_cost()
        if screen_id in self.graph.back_futile:
            return rel
        if self._has_exit_affordance(node):
            return 0.5
        if screen_id in self.graph.launch_screens:
            return 0.0
        # Non-launch screen with no back/cancel button and no known return route yet
        return round(0.65 * rel, 2)

    def _update_archive_for(self, screen_id: str) -> None:
        """Refresh the Go-Explore record for a screen with current PUCT counts."""
        node = self.graph.nodes.get(screen_id)
        if node is None:
            return
        ss = self.puct.stats_for(screen_id)
        visit_count = ss.visit_count if ss is not None else 0
        # Total actions = all interactive elements; explored = those with at
        # least one outgoing edge in the graph (matches the unexplored query).
        total = len(node.interactive_elements)
        unexplored_els = self.graph.get_unexplored_actions(screen_id)
        unexplored = len(unexplored_els)
        explored = max(total - unexplored, 0)
        drop_only = bool(unexplored_els) and all(
            _is_logout_or_session_drop(el, node.interactive_elements)
            for el in unexplored_els
        )
        self.archive.update(
            state_id=screen_id,
            total_actions=total,
            explored_actions=explored,
            visit_count=visit_count,
            session_drop_only=drop_only,
            exit_cost=self._estimate_exit_cost(screen_id),
            mean_reward=self.puct.state_mean_value(screen_id),
        )

    # ------------------------------------------------------------------ events

    async def _emit(self, event: dict) -> None:
        """Send one event to the optional callback. Tolerates sync or async callables."""
        if self.event_callback is None:
            return
        try:
            result = self.event_callback(event)
            if asyncio.iscoroutine(result):
                await result
        except Exception:
            logger.exception("event_callback failed for event=%r", event)

    async def _emit_status(self, new_status: str) -> None:
        await self._emit({"type": "status_change", "new_status": new_status})

    async def _emit_screen(self, node: ScreenNode, *, step: int) -> None:
        elements_payload = [
            {
                "type": el.element_type,
                "kind": str(el.kind),
                "label": el.label,
                "value": el.value,
                "test_id": el.test_id,
                "enabled": el.enabled,
                "frame": el.frame,
            }
            for el in node.elements
        ]
        await self._emit(
            {
                "type": "screen_discovered",
                "step_idx": step,
                "screen_id_hash": node.screen_id,
                "screen_name": node.name or "Главный экран",
                "is_new": True,
                "screenshot_path": None,
                "screenshot_b64": node.screenshot_b64,
                "elements_json": elements_payload,
            }
        )

    async def _emit_edge(
        self,
        *,
        step: int,
        source: str,
        target: str,
        action_type: ActionType,
        success: bool,
        element: ElementSnapshot | None = None,
        input_value: str | None = None,
        custom_label: str | None = None,
        llm_reasoning: str | None = None,
    ) -> None:
        before_node = self.graph.nodes.get(source)
        after_node = self.graph.nodes.get(target)
        payload: dict = {
            "type": "edge_discovered",
            "step_idx": step,
            "source_screen_hash": source,
            "target_screen_hash": target,
            "action_type": str(action_type),
            "success": success,
        }
        if element is not None:
            payload["action_details"] = {
                "element": element.label or element.test_id or None,
                "value": input_value,
            }
        elif custom_label:
            payload["action_details"] = {
                "element": custom_label,
                "value": input_value,
            }
        if llm_reasoning:
            payload["llm_reasoning"] = llm_reasoning
        if before_node and before_node.screenshot_b64:
            payload["screenshot_before_b64"] = before_node.screenshot_b64
        if after_node and after_node.screenshot_b64:
            payload["screenshot_after_b64"] = after_node.screenshot_b64
        await self._emit(payload)

    def _node_from_raw(
        self,
        elements: list[dict] | None,
        screenshot_b64: str | None = None,
    ) -> ScreenNode | None:
        """Build a canonicalized ScreenNode from raw AX elements + optional PNG."""
        if not elements:
            return None
        node = analyze_screen(elements=elements, screenshot_b64=screenshot_b64)
        if self.forbidden or self.forbidden_parts:
            node.interactive_elements = [
                el for el in node.interactive_elements if not self._is_forbidden(el)
            ]
        if self.system_ui_guard:
            node.interactive_elements = [
                el for el in node.interactive_elements if not opens_system_ui(el.label)
            ]
        digits = {
            el.label: el for el in node.interactive_elements
            if el.element_type == "Button" and el.label in KEYPAD_DIGITS
        }
        serves_field = any(el.kind == ElementKind.TEXT_FIELD for el in node.interactive_elements)
        if set(digits) == KEYPAD_DIGITS and not serves_field:
            self._keypad_screens.add(node.screen_id)
            self._keypad_frames = {d: el.frame for d, el in digits.items() if el.frame}
            node.interactive_elements = [
                el for el in node.interactive_elements
                if not (el.element_type == "Button" and el.label in KEYPAD_DIGITS)
            ]
        node = self._merge_into_known_variant(node)
        if screenshot_b64 and not node.screenshot_b64:
            node.screenshot_b64 = screenshot_b64
        return node

    async def record_scenario_transition(
        self,
        *,
        before_elements: list[dict] | None,
        before_screenshot_b64: str | None,
        action_name: str,
        target_label: str | None,
        target_test_id: str | None,
        target_frame: dict | None,
        input_value: str | None,
        after_elements: list[dict] | None,
        after_screenshot_b64: str | None,
        reasoning: str | None = None,
    ) -> None:
        """Unified pipeline hook: record a ScenarioRunner step directly into
        this engine's AppGraph and emit live screen_discovered / edge_discovered
        / stats_update events so scenarios and free exploration share one graph."""
        before_node = self._node_from_raw(before_elements, before_screenshot_b64)
        after_node = self._node_from_raw(after_elements, after_screenshot_b64)
        if before_node is None and after_node is None:
            return
        if before_node is None:
            before_node = after_node
        if after_node is None:
            after_node = before_node
        assert before_node is not None and after_node is not None

        if not before_node.screenshot_b64 and before_node.screen_id not in self.graph.nodes:
            try:
                before_node.screenshot_b64 = await self.controller.take_screenshot()
            except Exception:
                pass
        if self.coordinator is not None:
            before_node = await self.coordinator.publish_node(before_node, self.worker_id)
        is_new_before = self.graph.add_node(before_node)
        if not self.graph.launch_screens:
            self.graph.launch_screens.append(before_node.screen_id)
        if is_new_before:
            await self._on_screen_landed(
                before_node, is_new=True, step=self._scenario_step_seq, skip_ai_prefetch=True
            )

        self._scenario_step_seq += 1
        step_no = self._scenario_step_seq
        self.step_idx = max(self.step_idx, step_no)

        if not after_node.screenshot_b64 and after_node.screen_id not in self.graph.nodes:
            try:
                after_node.screenshot_b64 = await self.controller.take_screenshot()
            except Exception:
                pass
        if self.coordinator is not None:
            after_node = await self.coordinator.publish_node(after_node, self.worker_id)
        is_new_after = self.graph.add_node(after_node)
        self.current_screen_id = after_node.screen_id
        await self._on_screen_landed(
            after_node, is_new=is_new_after, step=step_no, skip_ai_prefetch=True
        )

        act_low = (action_name or "tap").strip().lower()
        if act_low in ("input", "enter_text", "keypad_input"):
            atype = ActionType.INPUT
        elif act_low in ("swipe", "scroll"):
            atype = ActionType.SWIPE
        elif act_low == "back":
            atype = ActionType.BACK
        else:
            atype = ActionType.TAP

        action_detail = ActionDetail(
            action_type=atype,
            target_label=target_label or target_test_id,
            target_test_id=target_test_id,
            target_frame=target_frame,
            input_text=input_value,
        )
        edge = GraphEdge(
            source_screen_id=before_node.screen_id,
            target_screen_id=after_node.screen_id,
            action=action_detail,
        )
        self.graph.add_edge(edge)
        if self.coordinator is not None:
            await self.coordinator.publish_edge(edge, self.worker_id)

        moved = (
            before_node.screen_id != after_node.screen_id
            or atype == ActionType.INPUT
        )
        await self._emit_edge(
            step=step_no,
            source=before_node.screen_id,
            target=after_node.screen_id,
            action_type=atype,
            success=moved,
            custom_label=target_label or target_test_id or act_low,
            input_value=input_value,
            llm_reasoning=reasoning,
        )
        await self._emit_stats(step=step_no)

    async def _emit_stats(self, *, step: int) -> None:
        await self._emit(
            {
                "type": "stats_update",
                "stats": {
                    "screens": len(self.graph.nodes),
                    "edges": len(self.graph.edges),
                    "step": step,
                    "max_steps": self.max_steps,
                },
            }
        )

    async def _explore_tap(self, element: ElementSnapshot) -> None:
        """Execute a tap action and record the transition."""
        center = element.get_center()
        if not center:
            print(f"    ! No coordinates for {element.label!r}, skipping")
            self._record_self_loop(element, ActionType.TAP)
            return

        x, y = center
        before_screen = self.current_screen_id

        # Off-screen elements (and every element once this screen has been
        # scrolled, since the captured frames are then stale) are looked
        # up live and scrolled into view first.
        scroll = getattr(self.controller, "scroll_into_view", None)
        needs_scroll = getattr(self.controller, "needs_scroll", None)
        if scroll and needs_scroll and (
            before_screen in self._scrolled_screens
            or needs_scroll(element.element_type, element.frame)
        ):
            attempt_key = (before_screen, element.element_type, element.label, element.test_id)
            if self._unreachable_attempts.get(attempt_key, 0) >= MAX_UNREACHABLE_ATTEMPTS:
                # Already written off: the element came back in a capture with
                # another frame, so it is not scrolled for again.
                self._record_self_loop(element, ActionType.TAP, before_screen, notes=UNREACHABLE_NOTE)
                return
            fast_text_fn = (
                getattr(self.controller, "visible_text_frame", None)
                if before_screen in self._stuck_scroll_screens
                and (element.frame or {}).get("y", 0) >= 800
                else None
            )
            frame = await fast_text_fn(element.label) if fast_text_fn is not None else None
            if frame is not None:
                stuck = True
            else:
                _seek_t0 = _clock()
                frame = await scroll(element.element_type, element.label, element.test_id, element.frame or {})
                from explorer.ai_telemetry import get_ai_telemetry
                get_ai_telemetry().record_call(
                    "SCREEN_SEEKER",
                    model_name="code_only",
                    provider="code_only",
                    latency_ms=(_clock() - _seek_t0) * 1000.0,
                    outcome="found" if frame is not None else "unreachable",
                )
                if frame is not None:
                    self._step_decision_roles.add("SCREEN_SEEKER")
                self._scrolled_screens.add(before_screen)
                stuck = getattr(self.controller, "scroll_stuck", False)
                if stuck and before_screen:
                    self._stuck_scroll_screens.add(before_screen)
            if frame is None:
                post_scroll = await self._peek(fresh=False)
                if self._app_label and post_scroll and _root_label(post_scroll) != self._app_label:
                    print(
                        f"    -> System popup or app switch interrupted scroll for {element.label!r}; dismissing",
                        flush=True,
                    )
                    await self._dismiss_system_popup()
                    return
                attempts = self._unreachable_attempts.get(attempt_key, 0) + 1
                self._unreachable_attempts[attempt_key] = attempts
                print(f"    ! Could not bring {element.label!r} on screen, skipping", flush=True)
                await self._diagnose_unreachable(element)
                if attempts >= MAX_UNREACHABLE_ATTEMPTS:
                    self._record_self_loop(element, ActionType.TAP, before_screen, notes=UNREACHABLE_NOTE)
                    print(
                        f"    ! {element.label!r} not on screen after {attempts} attempts; written off",
                        flush=True,
                    )
                else:
                    self._record_self_loop(element, ActionType.TAP)
            else:
                self._unreachable_attempts.pop(attempt_key, None)
            if stuck:
                self._write_off_below(element, before_screen)
            if frame is None:
                return
            x = int(frame.get("x", 0) + frame.get("width", 0) / 2)
            y = int(frame.get("y", 0) + frame.get("height", 0) / 2)

        # The screen as it is just before the tap, to tell its outcome by:
        # read afresh after an idle tap unless _dismiss_system_popup or the
        # immediately preceding settled poll read this exact controller epoch
        # within the last 120 ms.
        cur_last_read = getattr(self.controller, "_last_read", None)
        cur_ep_fn = getattr(self.controller, "_cur_epoch", None)
        just_read_same_epoch = (
            isinstance(cur_last_read, tuple)
            and len(cur_last_read) >= 2
            and callable(cur_ep_fn)
            and cur_last_read[0] == cur_ep_fn()
            and (_time.monotonic() - cur_last_read[1] < 0.12)
        )
        already_fresh = (
            just_read_same_epoch
            or (
                self._popup_checked_at > 0
                and (_clock() - self._popup_checked_at < 1.5)
                and cur_last_read is not None
                and cur_last_read is self._popup_checked_last_read
            )
        )
        need_fresh = self._last_outcome is not None and not already_fresh
        pre = await self._peek(fresh=need_fresh)
        before_fp = native_fingerprint(pre)
        if await self._late_effect_seen(before_fp, before_screen):
            self._late_effect_handled = True
            return
        print(f"    Tapping {element.label!r} at ({x}, {y})...", flush=True)
        try:
            result = None
            # Switches ignore a plain coordinate tap — not even on the knob
            # (testbed run 5: the notification toggle never flipped). AXe's
            # id-targeted tap hits the switch's activation point with a
            # physical touch, which does flip it.
            tap_switch = getattr(self.controller, "tap_switch", None) or getattr(
                self.controller, "tap_by_id", None
            )
            if element.kind == ElementKind.SWITCH and element.test_id and tap_switch:
                # tap_switch verifies the flip and retries (up to ~3 × 3 s).
                result = await asyncio.wait_for(
                    tap_switch(element.test_id), timeout=30
                )
                print(
                    f"    Switch tapped by id {element.test_id!r}"
                    + (f"; failed: {result.error}" if result.error else ""),
                    flush=True,
                )
                if result is not None and not result.error:
                    # Anchor before_fp to the post-flip tree so _await_outcome
                    # watches for any secondary effect (such as an OS permission
                    # alert taking ~0.5–1.1 s over XPC) rather than mistaking the
                    # switch's own value flip for a completed screen transition.
                    post_flip = await self._peek(fresh=False)
                    if post_flip and (not self._app_label or _root_label(post_flip) == self._app_label):
                        before_fp = native_fingerprint(post_flip)
            if result is None or result.error:
                result = await asyncio.wait_for(
                    self.controller.tap_at(x, y), timeout=10
                )
            if result.error:
                # The simulator sometimes refuses input for a moment
                # («Timed out creating the simulator remote automation
                # session»); one more try before giving up on this tap.
                await asyncio.sleep(TAP_RETRY_DELAY_S)
                result = await asyncio.wait_for(self.controller.tap_at(x, y), timeout=10)
            if result.error:
                print(f"    ! Tap failed: {result.error}", flush=True)
                self._tap_failed(element, before_screen)
                return
        except asyncio.TimeoutError:
            print(f"    ! Tap timed out", flush=True)
            self._tap_failed(element, before_screen)
            return
        except Exception as e:
            print(f"    ! Tap exception: {e}", flush=True)
            self._record_self_loop(element, ActionType.TAP)
            return

        print(f"    Watching for the outcome...")
        nav_back = _is_narrow_nav_back(element)
        lbl_clean = (element.label or "").strip()
        is_modal_or_session_exit = (
            bool(_CANCEL_CONFIRM_RE.match(lbl_clean))
            or bool(_LOGOUT_LABEL_RE.match(lbl_clean))
            or bool(_DESTRUCTIVE_CONFIRM_RE.match(lbl_clean))
        )
        if _EXTERNAL_APP_LABEL_RE.search(lbl_clean):
            # Cold-launching an external app (e.g. iOS Settings on a freshly
            # cloned simulator) can take 2-9.5 s; waiting up to 10 s lets
            # _capture_screen catch the switch immediately (returning as soon
            # as Settings opens!) and avoids swallowing subsequent taps.
            idle_cap = 10.0
        elif nav_back or is_modal_or_session_exit:
            idle_cap = OUTCOME_BACK_IDLE_S
        elif element.element_type in TAB_BAR_TYPES:
            idle_cap = OUTCOME_FAST_IDLE_MAX_S
        elif element.kind == ElementKind.SWITCH:
            idle_cap = 1.25
        else:
            idle_cap = None
        # Note: destructive confirmation buttons («Удалить») first dismiss the
        # alert (briefly exposing the underlying Settings screen) before logging
        # out to Login, so they must NOT fast-exit on the first poll.
        known_return = (
            nav_back
            or element.element_type in TAB_BAR_TYPES
            or bool(_CANCEL_CONFIRM_RE.match(lbl_clean))
            or bool(_LOGOUT_LABEL_RE.match(lbl_clean))
        )
        left_before = self._left_app_count
        alerts_before = self._system_alert_count
        new_node = await self._await_outcome(
            before_screen, before_fp, idle_max_s=idle_cap, known_return=known_return,
        )
        aid = action_id_for(element)
        if self._left_app_count > left_before and self._lost_to_late_switch(before_screen, aid, element):
            self.current_screen_id = new_node.screen_id
            return
        if (
            self._system_alert_count > alerts_before
            and new_node.screen_id == before_screen
            and element.kind != ElementKind.SWITCH
            and self._system_alert_retries.get((before_screen, aid), 0) < 1
        ):
            self._system_alert_retries[(before_screen, aid)] = 1
            self._stuck_count = 0
            self.current_screen_id = new_node.screen_id
            print(
                f"    -> System alert intercepted tap on {element.label!r}; will retry once",
                flush=True,
            )
            return

        if element.element_type in TAB_BAR_TYPES and element.label not in self._visited_tabs:
            self._visited_tabs.add(element.label)
            prefix = f"tap|{element.label}|"
            self.puct.scale_priors(
                lambda a: a.startswith(prefix),
                TAB_VISITED_WEIGHT / TAB_BAR_PRIOR_WEIGHT,
            )
        if self.coordinator is not None:
            new_node = await self.coordinator.publish_node(new_node, self.worker_id)
        is_new = self.graph.add_node(new_node)

        # Record edge
        action = ActionDetail(
            action_type=ActionType.TAP,
            target_label=element.label,
            target_test_id=element.test_id,
            target_frame=element.frame,
        )
        edge = GraphEdge(
            source_screen_id=before_screen,
            target_screen_id=new_node.screen_id,
            action=action,
        )
        self.graph.add_edge(edge)
        if self.coordinator is not None:
            await self.coordinator.publish_edge(edge, self.worker_id)

        if new_node.screen_id == before_screen:
            self._recent_idle = [r for r in self._recent_idle if r[0] == before_screen]
            # Switches flip in place by design and never launch external apps;
            # excluding them prevents _unmark_swallowed_idle_taps from blaming a
            # toggle instead of an app-switching button tapped right after it.
            if element.kind != ElementKind.SWITCH:
                self._recent_idle.append((before_screen, aid, _clock(), edge))
                self._last_outcome = (before_screen, self._last_poll_fp, action, _clock())
                self._stuck_count += 1
            print(f"    -> Same screen (self-loop)")
        else:
            self._recent_idle = []
            self._last_outcome = None
            self._stuck_count = 0
            print(
                f"    -> {'NEW' if is_new else 'Known'} screen: "
                f"{new_node.name!r} ({new_node.screen_id[:8]})"
            )

        self.current_screen_id = new_node.screen_id
        self._note_collection_sample(element, before_screen, new_node.screen_id, is_new)

    async def _explore_text_field(self, element: ElementSnapshot) -> None:
        """Explore a text field: fill form + submit once, then mark all
        text fields on this screen as explored.

        The old approach tried every PBT variant for every field, which
        consumed 10-15 steps per form. The new approach:
        1. Fill all visible fields with valid data (happy path)
        2. Tap submit
        3. Mark ALL text fields on the source screen as explored
        4. Move on to new screens instead of re-filling the same form
        """
        before_screen = self.current_screen_id

        node = self.graph.nodes[self.current_screen_id]
        text_fields = [
            el for el in node.interactive_elements
            if el.kind == ElementKind.TEXT_FIELD
        ]

        from explorer.form_filler import is_sensitive_field
        prev_action_count = len(node.interactive_elements)
        has_valid_data = any(self._resolve_form_field_value(f) is not None for f in text_fields)
        missing_sensitive = [
            f for f in text_fields
            if is_sensitive_field(f) and self._resolve_form_field_value(f) is None
        ]

        # Fill form with valid data and submit
        if len(text_fields) > 1:
            await self._fill_form_happy_path(text_fields, element)
        else:
            await self._fill_single_field(element)

        after_node = self.graph.nodes.get(before_screen) if before_screen else None
        advanced = (
            self.current_screen_id != before_screen
            or (after_node is not None and len(after_node.interactive_elements) > prev_action_count)
        )
        if not advanced and not self._last_form_submit_blocked and missing_sensitive and before_screen is not None:
            screen_title = (node.name or before_screen[:8]).strip()
            for sf in missing_sensitive:
                fname = sf.test_id or sf.label or sf.element_type or "credential"
                msg = (
                    f"Screen {screen_title!r}: required credential field {fname!r} "
                    f"skipped (not provided in test_data)"
                )
                if msg not in self.graph.entry_blockers:
                    self.graph.entry_blockers.append(msg)
            self._auth_blocked_screens.add(before_screen)
        elif (
            not advanced
            and not self._last_form_submit_blocked
            and len(text_fields) > 1
            and has_valid_data
            and before_screen is not None
            and self._form_submit_retries.get(before_screen, 0) < 1
        ):
            # A multi-field form with complete valid granted test_data failed to advance on
            # its first pass (e.g. run-traps-36 transient HID drop on login):
            # allow ONE verified retry instead of prematurely exhausting the
            # entire screen's text fields and aborting the run with 0 transitions.
            self._form_submit_retries[before_screen] = 1
            self.form_filler._tried_variants.get(element.uid(), set()).discard("valid")
            for e in reversed(self.graph.outgoing_edges(before_screen)):
                if (
                    e.target_screen_id == before_screen
                    and e.action.action_type == ActionType.INPUT
                    and e.action.target_test_id == element.test_id
                    and not e.notes
                ):
                    e.notes = LOST_NOTE
                    break
            logger.warning(
                "Form submit on %s did not change state on attempt 1; keeping fields eligible for 1 retry",
                before_screen[:8],
            )
            return

        # Mark ALL text fields on the source screen as explored so PUCT
        # doesn't keep selecting them. One valid fill + submit is enough
        # to discover where the form leads. PBT variants (empty, invalid,
        # overflow) are useful for testing but waste exploration budget.
        for field in text_fields:
            aid = action_id_for(field)
            if before_screen in self.graph.nodes:
                # Record a self-loop edge so get_unexplored_actions() skips it
                explored_edge = GraphEdge(
                    source_screen_id=before_screen,
                    target_screen_id=before_screen,
                    action=ActionDetail(
                        action_type=ActionType.INPUT,
                        target_label=field.label,
                        target_test_id=field.test_id,
                        target_frame=field.frame,
                        input_category="explored",
                    ),
                )
                self.graph.add_edge(explored_edge)
                if self.coordinator is not None:
                    await self.coordinator.publish_edge(explored_edge, self.worker_id)

    def _resolve_form_field_value(self, field: ElementSnapshot) -> str | None:
        """Resolve a happy-path value for ``field``.

        When vault ``test_data`` is explicitly configured for the run, only
        fields matching ``test_data`` are filled. During unconfigured free
        exploration (``test_data`` empty), non-sensitive non-credential fields
        (e.g. profile edit name/email, search, generic inputs) get a benign
        synthetic sample without restarting the app or inventing credentials.
        """
        val = self.form_filler.get_valid_value_for(field)
        if val is not None:
            return val
        from explorer.form_filler import is_sensitive_field
        if is_sensitive_field(field):
            return None
        field_type = self.form_filler.classify(field)
        if self.form_filler.test_data:
            # Never fabricate credentials, identity fields, or numeric amounts when
            # vault test_data is configured; still allow harmless search queries so
            # post-login Search screens are explored end-to-end.
            if field_type == "search":
                return "test query"
            return None
        _NON_CREDENTIAL_DEFAULTS = {
            "name": "Alex",
            "email": "user@example.test",
            "search": "test query",
            "number": "1",
            "url": "https://example.test",
            "generic": "sample",
        }
        return _NON_CREDENTIAL_DEFAULTS.get(field_type)

    def _find_form_submit_target(self, node: ScreenNode | None) -> ElementSnapshot | None:
        """Locate the actual submit button for a form, including consequential
        submit buttons (e.g. ``Pay Now``, ``Оплатить``, ``Place Order``) or
        buttons stripped out of ``interactive_elements`` by ``--forbid``."""
        if node is None:
            return None
        primary = self._find_submit_button(node)
        if primary is not None:
            return primary
        for pool in (node.interactive_elements, node.elements):
            for el in pool:
                if el.kind != ElementKind.BUTTON and el.element_type != "Button":
                    continue
                label_lc = (el.label or "").lower().strip()
                test_id_lc = (el.test_id or "").lower()
                if any(kw in label_lc for kw in self.SUBMIT_KEYWORDS) or any(
                    kw in test_id_lc for kw in ("login", "submit", "signin", "войти")
                ):
                    return el
                is_r, cats = self._classify_element_risk(el)
                if is_r and any(c in ("S1", "S2", "S4") for c in cats):
                    return el
        return None

    async def _check_enter_submit_safety(
        self,
        screen_id: str,
        node: ScreenNode | None,
        fields: list[ElementSnapshot],
    ) -> bool:
        """Validate alternative keyboard ``Enter`` submission when no submit
        button is present. Never treats permission granted to an input field
        as permission to submit the form."""
        from explorer.ai_telemetry import get_ai_telemetry

        enter_el = ElementSnapshot(
            kind=ElementKind.BUTTON,
            element_type="Button",
            label="Enter",
            test_id="form.enter",
        )
        self._last_safety_block_note = None
        if self._is_forbidden(enter_el):
            return await self._block_action_by_safety(
                enter_el, screen_id, self.step_idx, "forbidden"
            )

        enter_cats: list[str] = []
        probes: list[tuple[str | None, str | None]] = []
        if node is not None:
            if node.name:
                probes.append((node.name, None))
            for el in node.elements:
                if el.element_type in ("Heading", "StaticText") and el.label:
                    probes.append((el.label, el.test_id))
        for f in fields:
            probes.append((f.label, f.test_id))
        for p_lbl, p_tid in probes:
            is_r, cats = classify_consequential_action(p_lbl, p_tid)
            if is_r:
                for c in cats:
                    if c in ("S1", "S2", "S4", "SESSION_EXIT") and c not in enter_cats:
                        enter_cats.append(c)

        if not enter_cats:
            return await self._check_action_safety(
                enter_el,
                screen_id,
                action_id_for(enter_el),
                self.step_idx,
                subaction_of_step=True,
            )

        # Consequential buttonless form submitted via Enter: require explicit
        # permission on the Enter submit action itself (never field permission!).
        explicit_ok = self._is_action_explicitly_permitted(
            label=enter_el.label,
            test_id=enter_el.test_id,
            screen_id=screen_id,
            categories=enter_cats,
        )
        safety_agent = self.agents.get("safety")
        ctx = (
            f"{node.name or screen_id[:8]} ({self._screen_contexts.get(screen_id, '')})"
            if node
            else screen_id[:8]
        )
        desc = f"press_enter submit on screen={node.name if node else screen_id!r} id='form.enter'"
        if safety_agent is not None:
            model_safe, reason_code, eff_cats = await self._evaluate_model_for_consequential(
                desc=desc,
                ctx=ctx,
                cache_key=None,
                risk_cats=enter_cats,
            )
            if not model_safe:
                return await self._block_action_by_safety(
                    enter_el, screen_id, self.step_idx, reason_code, eff_cats
                )
            if explicit_ok:
                self._step_decision_roles.add("SAFETY_GUARD")
                get_ai_telemetry().record_decision_outcome("SAFETY_GUARD", "explicit_allow")
                return True
            if self.safety_policy == "model_gated":
                self._step_decision_roles.add("SAFETY_GUARD")
                get_ai_telemetry().record_decision_outcome("SAFETY_GUARD", "safe")
                return True
            return await self._block_action_by_safety(
                enter_el, screen_id, self.step_idx, "no_permission", enter_cats
            )

        if explicit_ok:
            self._step_decision_roles.add("SAFETY_GUARD")
            get_ai_telemetry().record_decision_outcome("SAFETY_GUARD", "explicit_allow")
            return True
        return await self._block_action_by_safety(
            enter_el, screen_id, self.step_idx, "no_permission", enter_cats
        )

    async def _fill_and_submit(self, fields: list[ElementSnapshot]) -> ElementSnapshot | None:
        """Fill fields that have matching ``test_data`` (or non-sensitive free-explore defaults), then submit."""
        self._last_form_submit_blocked = False
        self._last_form_submit_block_note = None
        screen_id = self.current_screen_id or ""
        pre_node = self.graph.nodes.get(screen_id) if screen_id else None
        pre_submit = self._find_form_submit_target(pre_node) if pre_node is not None else None

        planned_fills: list[tuple[ElementSnapshot, str]] = []
        for field in fields:
            valid_value = self._resolve_form_field_value(field)
            if valid_value is None:
                logger.info(
                    "Skipping field %r (%r): no matching test_data selected for run",
                    field.label, field.test_id,
                )
                continue
            planned_fills.append((field, valid_value))

        if fields and not planned_fills:
            return None

        # Gate known submit button BEFORE typing or pressing Enter.
        if pre_submit is not None:
            if not await self._check_action_safety(
                pre_submit,
                screen_id,
                action_id_for(pre_submit),
                self.step_idx,
                subaction_of_step=True,
            ):
                self._last_form_submit_blocked = True
                self._last_form_submit_block_note = (
                    self._last_safety_block_note or "blocked_by_safety:no_permission"
                )
                return None

        for field, valid_value in planned_fills:
            await self._type_into_field(field, valid_value)

        has_live_ui = callable(getattr(self.controller, "get_ui_elements", None))
        submit_button: ElementSnapshot | None = None

        if pre_submit is not None:
            # If the submit button has an explicit accessibility id or sits in
            # the top bar above the keyboard, tap it directly without spending
            # ~0.8 s dismissing the keyboard first.
            direct_submit = (
                bool(pre_submit.test_id and pre_submit.test_id != pre_submit.label)
                or (pre_submit.frame or {}).get("y", 999) < 500
                or not has_live_ui
            )
            if direct_submit:
                submit_button = pre_submit
            else:
                try:
                    await self.controller.press_enter()
                    await self._await_stable(max_s=0.8)
                except Exception:
                    pass
                post_fill_node = await self._capture_screen(reuse=True, already_settled=True)
                cand = self._find_form_submit_target(post_fill_node)
                if cand is not None and (cand.label, cand.test_id) != (pre_submit.label, pre_submit.test_id):
                    if not await self._check_action_safety(
                        cand,
                        screen_id,
                        action_id_for(cand),
                        self.step_idx,
                        subaction_of_step=True,
                    ):
                        self._last_form_submit_blocked = True
                        self._last_form_submit_block_note = (
                            self._last_safety_block_note or "blocked_by_safety:no_permission"
                        )
                        return None
                submit_button = cand or pre_submit
        else:
            # No submit button was visible before filling: inspect post-fill UI
            # BEFORE pressing Enter in case filling revealed a consequential
            # submit button (e.g. «Подтвердить перевод» / «Send email»).
            appeared_submit = None
            if has_live_ui:
                post_type_node = await self._capture_screen(reuse=False, already_settled=True)
                appeared_submit = self._find_form_submit_target(post_type_node)

            if appeared_submit is not None:
                if not await self._check_action_safety(
                    appeared_submit,
                    screen_id,
                    action_id_for(appeared_submit),
                    self.step_idx,
                    subaction_of_step=True,
                ):
                    self._last_form_submit_blocked = True
                    self._last_form_submit_block_note = (
                        self._last_safety_block_note or "blocked_by_safety:no_permission"
                    )
                    return None
                direct_app = (
                    bool(appeared_submit.test_id and appeared_submit.test_id != appeared_submit.label)
                    or (appeared_submit.frame or {}).get("y", 999) < 500
                )
                if direct_app:
                    submit_button = appeared_submit
                else:
                    try:
                        await self.controller.press_enter()
                        await self._await_stable(max_s=0.8)
                    except Exception:
                        pass
                    post_enter_node = await self._capture_screen(reuse=True, already_settled=True)
                    cand = self._find_form_submit_target(post_enter_node)
                    if cand is not None and (cand.label, cand.test_id) != (
                        appeared_submit.label,
                        appeared_submit.test_id,
                    ):
                        if not await self._check_action_safety(
                            cand,
                            screen_id,
                            action_id_for(cand),
                            self.step_idx,
                            subaction_of_step=True,
                        ):
                            self._last_form_submit_blocked = True
                            self._last_form_submit_block_note = (
                                self._last_safety_block_note or "blocked_by_safety:no_permission"
                            )
                            return None
                    submit_button = cand or appeared_submit
            else:
                # Alternative Enter-only form submission: validate BEFORE press_enter().
                if not await self._check_enter_submit_safety(screen_id, pre_node, fields):
                    self._last_form_submit_blocked = True
                    self._last_form_submit_block_note = (
                        self._last_safety_block_note or "blocked_by_safety:no_permission"
                    )
                    return None
                try:
                    await self.controller.press_enter()
                    await self._await_stable(max_s=0.8)
                except Exception:
                    pass
                if has_live_ui:
                    post_fill_node = await self._capture_screen(reuse=True, already_settled=True)
                    submit_button = self._find_form_submit_target(post_fill_node)
                    if submit_button is not None:
                        if not await self._check_action_safety(
                            submit_button,
                            screen_id,
                            action_id_for(submit_button),
                            self.step_idx,
                            subaction_of_step=True,
                        ):
                            self._last_form_submit_blocked = True
                            self._last_form_submit_block_note = (
                                self._last_safety_block_note or "blocked_by_safety:no_permission"
                            )
                            return None

        if submit_button:
            print(f"      Tapping submit button: {submit_button.label!r}", flush=True)
            before_fp = native_fingerprint(await self._peek(fresh=False))
            await self._tap_element_directly(submit_button)
            await self._await_stable(max_s=2.0, before_fp=before_fp)  # navigation
        return submit_button

    async def _replay_form(self, action: ActionDetail) -> bool:
        """Navigator hook for ``input`` edges: refill the whole form on the
        current screen from test data and submit, as exploration did."""
        node = (
            self.graph.nodes.get(self.current_screen_id)
            if self.current_screen_id else None
        ) or await self._capture_screen(reuse=True)
        if node.screen_id in self._keypad_screens:
            return await self._type_pin()
        fields = [
            el for el in node.interactive_elements
            if el.kind == ElementKind.TEXT_FIELD
        ]
        if not fields:
            return False
        if not any(self._resolve_form_field_value(f) is not None for f in fields):
            return False
        print(f"      Replaying form ({len(fields)} fields) on {node.name!r}", flush=True)
        await self._fill_and_submit(fields)
        if self._last_form_submit_blocked:
            return False
        return True

    # ------------------------------------------------------------------ PIN

    def _pin(self) -> str | None:
        td = self.form_filler.test_data
        return td.get("pin") or td.get("pin_code") or td.get("pincode")

    async def _type_pin(self) -> bool:
        """Tap the PIN digits from test data on the current keypad screen."""
        pin = self._pin()
        if not pin or self._pin_failures >= MAX_PIN_FAILURES:
            return False
        for digit in pin:
            if hasattr(self.controller, "tap_by_id"):
                result = await self.controller.tap_by_id(digit)
                if result.error is None:
                    await asyncio.sleep(PIN_DIGIT_DELAY_S)
                    continue
            frame = self._keypad_frames.get(digit)
            if not frame:
                return False
            await self.controller.tap_at(
                int(frame["x"] + frame["width"] / 2), int(frame["y"] + frame["height"] / 2)
            )
            await asyncio.sleep(PIN_DIGIT_DELAY_S)
        await asyncio.sleep(SETTLE_DELAY)
        return True

    async def _enter_pin_here(self, step: int) -> bool:
        """Enter the PIN on the current keypad screen and record the
        transition as one input action. Returns False when no PIN is known
        or the failure budget is spent — the digits are never explored one
        by one (random codes would lock the test account)."""
        before = self.current_screen_id
        print(f"    PIN keypad on {self._screen_name()!r}; entering PIN from test data", flush=True)
        if not await self._type_pin():
            return False
        new_node = await self._await_pin_verdict()
        is_new = self.graph.add_node(new_node)
        self.graph.add_edge(GraphEdge(
            source_screen_id=before,
            target_screen_id=new_node.screen_id,
            action=ActionDetail(
                action_type=ActionType.INPUT,
                target_label="PIN",
                input_text="***",
                input_category="valid",
            ),
        ))
        self.current_screen_id = new_node.screen_id
        if new_node.screen_id in self._keypad_screens:
            self._pin_failures += 1
            logger.warning(
                "[Step %d] PIN not accepted (%d/%d)",
                step, self._pin_failures, MAX_PIN_FAILURES,
            )
            return self._pin_failures < MAX_PIN_FAILURES
        self._pin_failures = 0
        await self._on_screen_landed(new_node, is_new=is_new, step=step)
        return True

    async def _await_pin_verdict(self) -> ScreenNode:
        """The screen after the PIN, once the app has decided.

        sample app checks the code on its server with a spinner over the
        keypad. With faster reads (AXe 2, run 10) the agent took the keypad
        under the spinner for a rejection and typed the PIN again over the
        running check, twice: «PIN not accepted» 2/2 and the run was over.
        The keypad still showing after PIN_VERIFY_MAX_S is a rejection.
        """
        deadline = _clock() + PIN_VERIFY_MAX_S
        reads_left = round(PIN_VERIFY_MAX_S / PIN_VERIFY_POLL_S)
        while True:
            await asyncio.sleep(PIN_VERIFY_POLL_S)
            node = await self._capture_screen()
            reads_left -= 1
            if node.screen_id not in self._keypad_screens or _clock() >= deadline or reads_left <= 0:
                return node

    async def _fill_form_happy_path(
        self,
        all_fields: list[ElementSnapshot],
        trigger_field: ElementSnapshot,
    ) -> None:
        """Fill all form fields with valid data, then try variations on trigger field."""
        before_screen = self.current_screen_id

        # No relaunch «for clean fields» here: it threw away the session,
        # so any form behind login (testbed run 4: profile edit) became
        # unreachable and the fill landed on the login screen. The
        # controller clears each field before typing instead.

        tapped_submit = await self._fill_and_submit(all_fields)
        if self._last_form_submit_blocked:
            self._last_input_value = None
            block_note = self._last_form_submit_block_note or "blocked_by_safety:no_permission"
            if before_screen:
                form_edge = GraphEdge(
                    source_screen_id=before_screen,
                    target_screen_id=before_screen,
                    action=ActionDetail(
                        action_type=ActionType.INPUT,
                        target_label=trigger_field.label,
                        target_test_id=trigger_field.test_id,
                        target_frame=trigger_field.frame,
                        input_text=None,
                        input_category="valid",
                    ),
                    success=False,
                    notes=block_note,
                )
                self.graph.add_edge(form_edge)
                if self.coordinator is not None:
                    await self.coordinator.publish_edge(form_edge, self.worker_id)
            self.form_filler._tried_variants.setdefault(trigger_field.uid(), set())
            self.form_filler._tried_variants[trigger_field.uid()].add("valid")
            return
        if tapped_submit is None and all(
            self._resolve_form_field_value(f) is None for f in all_fields
        ):
            self.form_filler._tried_variants.setdefault(trigger_field.uid(), set())
            self.form_filler._tried_variants[trigger_field.uid()].add("valid")
            return

        # Now record the actual result state (the submit wait has just read it)
        new_node = await self._capture_screen(reuse=True)
        if self.coordinator is not None:
            new_node = await self.coordinator.publish_node(new_node, self.worker_id)
        self.graph.add_node(new_node)

        # When tapping the form's submit button transitioned to another screen,
        # mark the submit button itself explored on the source screen so PUCT
        # does not waste a later revisit tapping it with empty fields.
        if tapped_submit is not None and before_screen and new_node.screen_id != before_screen:
            sub_edge = GraphEdge(
                source_screen_id=before_screen,
                target_screen_id=before_screen,
                action=ActionDetail(
                    action_type=ActionType.TAP,
                    target_label=tapped_submit.label,
                    target_test_id=tapped_submit.test_id,
                    target_frame=tapped_submit.frame,
                ),
                notes="submitted_with_form",
            )
            self.graph.add_edge(sub_edge)
            if self.coordinator is not None:
                await self.coordinator.publish_edge(sub_edge, self.worker_id)

        # Record edge for the trigger field with valid input.
        # The persisted ``input_text`` is redacted for sensitive
        # fields (password / token / secret) so neither the graph
        # checkpoint on disk nor any future backend persistence
        # carries the raw secret. Non-sensitive values (ФИО / phone
        # / search) stay verbatim — diagnosability matters for them.
        from explorer.form_filler import redact_value
        valid_value = self._resolve_form_field_value(trigger_field)
        redacted_val = redact_value(trigger_field, valid_value)
        self._last_input_value = redacted_val
        action = ActionDetail(
            action_type=ActionType.INPUT,
            target_label=trigger_field.label,
            target_test_id=trigger_field.test_id,
            target_frame=trigger_field.frame,
            input_text=redacted_val,
            input_category="valid",
        )
        form_edge = GraphEdge(
            source_screen_id=before_screen,
            target_screen_id=new_node.screen_id,
            action=action,
        )
        self.graph.add_edge(form_edge)
        if self.coordinator is not None:
            await self.coordinator.publish_edge(form_edge, self.worker_id)

        self.current_screen_id = new_node.screen_id

        # If we're still on the same screen, now also mark the trigger field
        # "valid" variant as explored. The remaining variants will be explored
        # in subsequent iterations.
        self.form_filler._tried_variants.setdefault(trigger_field.uid(), set())
        self.form_filler._tried_variants[trigger_field.uid()].add("valid")

    async def _fill_single_field(self, element: ElementSnapshot) -> None:
        """Fill a single field with the next PBT variant."""
        self._last_form_submit_blocked = False
        self._last_form_submit_block_note = None
        variant = self.form_filler.get_next_variant(element)
        if not variant:
            logger.info(f"All variants exhausted for {element.label}")
            return

        value, category = variant
        before_screen = self.current_screen_id or ""
        pre_node = self.graph.nodes.get(before_screen) if before_screen else None
        pre_submit = self._find_form_submit_target(pre_node) if pre_node is not None else None

        # If this single-field form already has a consequential/forbidden submit
        # button on screen, check safety BEFORE typing or pressing Enter (which
        # on many single-field forms directly triggers submission).
        if pre_submit is not None:
            is_r, _ = self._classify_element_risk(pre_submit)
            if is_r or self._is_forbidden(pre_submit):
                if not await self._check_action_safety(
                    pre_submit, before_screen, action_id_for(pre_submit), self.step_idx
                ):
                    self._last_form_submit_blocked = True
                    self._last_form_submit_block_note = (
                        self._last_safety_block_note or "blocked_by_safety:no_permission"
                    )
                    self._last_input_value = None
                    if before_screen:
                        blocked_edge = GraphEdge(
                            source_screen_id=before_screen,
                            target_screen_id=before_screen,
                            action=ActionDetail(
                                action_type=ActionType.INPUT,
                                target_label=element.label,
                                target_test_id=element.test_id,
                                target_frame=element.frame,
                                input_text=None,
                                input_category=category,
                            ),
                            success=False,
                            notes=self._last_form_submit_block_note,
                        )
                        self.graph.add_edge(blocked_edge)
                        if self.coordinator is not None:
                            await self.coordinator.publish_edge(blocked_edge, self.worker_id)
                    return

        await self._type_into_field(element, value)

        has_live_ui = callable(getattr(self.controller, "get_ui_elements", None))
        appeared_submit = None
        if pre_submit is None and has_live_ui:
            post_type_node = await self._capture_screen(reuse=False, already_settled=True)
            appeared_submit = self._find_form_submit_target(post_type_node)

        if appeared_submit is not None:
            is_r, _ = self._classify_element_risk(appeared_submit)
            if is_r or self._is_forbidden(appeared_submit):
                if not await self._check_action_safety(
                    appeared_submit, before_screen, action_id_for(appeared_submit), self.step_idx
                ):
                    self._last_form_submit_blocked = True
                    self._last_form_submit_block_note = (
                        self._last_safety_block_note or "blocked_by_safety:no_permission"
                    )
                    self._last_input_value = None
                    if before_screen:
                        blocked_edge = GraphEdge(
                            source_screen_id=before_screen,
                            target_screen_id=before_screen,
                            action=ActionDetail(
                                action_type=ActionType.INPUT,
                                target_label=element.label,
                                target_test_id=element.test_id,
                                target_frame=element.frame,
                                input_text=None,
                                input_category=category,
                            ),
                            success=False,
                            notes=self._last_form_submit_block_note,
                        )
                        self.graph.add_edge(blocked_edge)
                        if self.coordinator is not None:
                            await self.coordinator.publish_edge(blocked_edge, self.worker_id)
                    return
        elif pre_submit is None:
            if not await self._check_enter_submit_safety(before_screen, pre_node, [element]):
                self._last_form_submit_blocked = True
                self._last_form_submit_block_note = (
                    self._last_safety_block_note or "blocked_by_safety:no_permission"
                )
                self._last_input_value = None
                if before_screen:
                    blocked_edge = GraphEdge(
                        source_screen_id=before_screen,
                        target_screen_id=before_screen,
                        action=ActionDetail(
                            action_type=ActionType.INPUT,
                            target_label=element.label,
                            target_test_id=element.test_id,
                            target_frame=element.frame,
                            input_text=None,
                            input_category=category,
                        ),
                        success=False,
                        notes=self._last_form_submit_block_note,
                    )
                    self.graph.add_edge(blocked_edge)
                    if self.coordinator is not None:
                        await self.coordinator.publish_edge(blocked_edge, self.worker_id)
                return

        # Dismiss keyboard
        try:
            await self.controller.press_enter()
        except Exception:
            pass

        await self._await_stable()
        new_node = await self._capture_screen(reuse=True, already_settled=True)
        if self.coordinator is not None:
            new_node = await self.coordinator.publish_node(new_node, self.worker_id)
        self.graph.add_node(new_node)

        # Redact stored input_text for sensitive fields — same policy
        # as _fill_form_happy_path above.
        from explorer.form_filler import redact_value
        redacted_single = redact_value(element, value)
        self._last_input_value = redacted_single
        action = ActionDetail(
            action_type=ActionType.INPUT,
            target_label=element.label,
            target_test_id=element.test_id,
            target_frame=element.frame,
            input_text=redacted_single,
            input_category=category,
        )
        single_edge = GraphEdge(
            source_screen_id=before_screen,
            target_screen_id=new_node.screen_id,
            action=action,
        )
        self.graph.add_edge(single_edge)
        if self.coordinator is not None:
            await self.coordinator.publish_edge(single_edge, self.worker_id)

        self.current_screen_id = new_node.screen_id

    SUBMIT_KEYWORDS = (
        "войти", "вход", "зайти", "login", "log in", "sign in",
        "submit", "send", "ok", "continue", "next", "далее", "продолжить",
        "подтвердить", "перевести", "готово",
        "регистрация", "зарегистрировать", "register", "sign up",
        "сохранить", "save", "apply",
    )

    def _find_submit_button(self, node: ScreenNode) -> ElementSnapshot | None:
        """Find a likely submit/login button on the screen."""
        for el in node.interactive_elements:
            if el.kind != ElementKind.BUTTON:
                continue
            label_lc = (el.label or "").lower().strip()
            if any(kw in label_lc for kw in self.SUBMIT_KEYWORDS):
                return el
            test_id_lc = (el.test_id or "").lower()
            if any(kw in test_id_lc for kw in ("login", "submit", "signin", "войти")):
                return el
        return None

    async def _tap_element_directly(self, element: ElementSnapshot) -> bool:
        """Tap an element using fast coordinate tap in pinned top bar, else testID > coords."""
        try:
            center = element.get_center()
            ctrl_h = getattr(self.controller, "_height", 0) or 0
            if (
                element.kind == ElementKind.BUTTON
                and center is not None
                and ctrl_h > 0
                and 0 < center[1] < 125
            ):
                result = await self.controller.tap_at(center[0], center[1])
                if not result.error:
                    return True
            if element.test_id and hasattr(self.controller, 'tap_by_id'):
                result = await self.controller.tap_by_id(element.test_id)
                if not result.error:
                    return True
            if center:
                x, y = center
                result = await self.controller.tap_at(x, y)
                return result.error is None
        except Exception as e:
            print(f"      ! Tap element failed: {e}", flush=True)
        return False

    async def _type_into_field(
        self, element: ElementSnapshot, text: str
    ) -> None:
        """Set text into a TextInput field. Uses CDP for RN apps when available.

        Stdout shows a redacted view of ``text`` for sensitive fields
        (password / token / secret / SecureTextField) — see
        form_filler.redact_value. The controller still receives the
        real value because the typing call below uses ``text``
        directly; only the log line is masked.
        """
        from explorer.form_filler import redact_value
        log_text = redact_value(element, text)
        try:
            print(
                f"      Typing into {element.test_id or element.label!r}: {log_text!r:.40}",
                flush=True,
            )

            # If controller supports set_text_in_field (AXe + CDP), use it
            if hasattr(self.controller, 'set_text_in_field'):
                ok = await asyncio.wait_for(
                    self.controller.set_text_in_field(
                        test_id=element.test_id,
                        label=element.label,
                        text=text,
                    ),
                    timeout=SET_TEXT_TIMEOUT_S,
                )
                if ok:
                    return
                if element.test_id:
                    # The controller already retried with read-back; typing
                    # again unverified would append to whatever it left.
                    print(f"      ! Could not set text in {element.test_id!r}", flush=True)
                    return

            # Fallback: tap + type via coordinates
            center = element.get_center()
            if not center:
                return
            x, y = center
            await asyncio.wait_for(self.controller.tap_at(x, y), timeout=5)
            await asyncio.sleep(0.5)
            if text:
                await asyncio.wait_for(
                    self.controller.type_text(text), timeout=10
                )
                await asyncio.sleep(0.3)
        except asyncio.TimeoutError:
            print(f"      ! Timed out typing into {element.label}", flush=True)
        except Exception as e:
            print(f"      ! Failed to type into {element.label}: {e}", flush=True)

    # Labels that identify system/OS popup buttons to auto-dismiss.
    # These bypass the normal exploration loop — the agent taps them
    # immediately to clear the dialog and continue with the real app.
    _DISMISS_LABELS = frozenset({
        # English (iOS + Android PermissionController)
        "Not Now", "Don't Allow", "Don’t Allow", "Don't allow", "Don’t allow",
        "Cancel", "Dismiss", "Close", "OK", "Later", "Skip", "No Thanks", "Deny",
        "While using the app", "Only this time", "Allow",
        # Russian (iOS + Android)
        "Не сейчас", "Не разрешать", "Отмена", "Закрыть",
        "Позже", "Пропустить", "Отклонить",
        "При использовании приложения", "Только в этот раз", "Разрешить",
    })
    # Alert titles that mark system popups (the agent should not explore these)
    _SYSTEM_ALERT_TITLES = frozenset({
        "Save Password?", "Сохранить пароль?",
        "Allow Notifications", "Разрешить уведомления",
        "Would Like to Send You Notifications",
        "Would Like to Access Your Location",
        "Would Like to Use Your Current Location",
    })

    async def _clear_system_ui_at_start(self) -> None:
        """Clear SpringBoard alerts shown on launch, before the first capture.

        Heavy iOS builds (e.g. ~1.2 GB) can take 6-12 s after ``simctl launch``
        before the AX tree responds and on-launch SpringBoard alerts
        (notification permission + AX-invisible icon-change notice) appear.
        Prefers non-granting dismiss buttons (``Don't Allow`` / ``Not Now`` /
        ``Cancel``) consistently with ``_dismiss_system_popup`` and bounds
        poll iterations so mocked ``asyncio.sleep`` never spins on wall clock.
        """
        _SAFE_LAUNCH_DISMISS_PREF = (
            "Not Now", "Не сейчас", "Cancel", "Отмена",
            "Don't Allow", "Don’t Allow", "Don't allow", "Don’t allow", "Не разрешать",
            "OK", "ОК",
        )
        launch_deadline = _clock() + 18.0
        saw_real_app_once = False
        dismissed_count = 0
        polls = 0
        max_polls = MAX_LAUNCH_ALERTS + 12

        while _clock() < launch_deadline and dismissed_count < MAX_LAUNCH_ALERTS and polls < max_polls:
            polls += 1
            elements = await self.controller.get_ui_elements()
            if not elements:
                await asyncio.sleep(1.0)
                continue

            has_sb_overlay = any(
                isinstance(e, dict)
                and (
                    e.get("test_id") == "SBTransientOverlayWindow"
                    or e.get("id") == "SBTransientOverlayWindow"
                )
                for e in elements
            )
            root = _root_label(elements)
            if root is None and not has_sb_overlay:
                return
            if root and not has_sb_overlay:
                if saw_real_app_once:
                    return
                # Give delayed on-launch UNUserNotificationCenter alerts 1.2 s to fire
                saw_real_app_once = True
                await asyncio.sleep(1.2)
                continue

            dismiss_candidates = [
                e for e in elements
                if isinstance(e, dict)
                and (e.get("label") or e.get("title") or "").strip() in self._DISMISS_LABELS
                and isinstance(e.get("frame"), dict)
                and (e["frame"].get("width") or 0) > 0
                and (e["frame"].get("height") or 0) > 0
            ]
            if dismiss_candidates:
                target = dismiss_candidates[0]
                for c in dismiss_candidates:
                    lbl = (c.get("label") or c.get("title") or "").strip()
                    if lbl in _SAFE_LAUNCH_DISMISS_PREF:
                        target = c
                        break
                fr = target["frame"]
                print(
                    f"    [launch] Dismissing system alert: {target.get('label')!r}",
                    flush=True,
                )
                await self.controller.tap_at(
                    int(fr.get("x", 0) + fr.get("width", 0) / 2),
                    int(fr.get("y", 0) + fr.get("height", 0) / 2),
                )
                dismissed_count += 1
                saw_real_app_once = False
                await asyncio.sleep(1.5)
                continue

            if has_sb_overlay:
                app_el = next(
                    (e for e in elements if isinstance(e, dict) and e.get("type") == "Application"),
                    None,
                )
                app_fr = (app_el.get("frame") if app_el else None) or {}
                sw = int(getattr(self.controller, "_width", 0) or app_fr.get("width") or 402)
                sh = int(getattr(self.controller, "_height", 0) or app_fr.get("height") or 874)
                await self.controller.tap_at(sw // 2, int(round(sh * 0.585)))
                dismissed_count += 1
                saw_real_app_once = False
                await asyncio.sleep(1.5)
                continue

            if hasattr(self.controller, "press_return"):
                print("    [launch] System alert without elements; pressing Return", flush=True)
                await self.controller.press_return()
                dismissed_count += 1
                saw_real_app_once = False
                await asyncio.sleep(1.5)
                continue

            return

    async def _recover_from_springboard(self) -> None:
        """SpringBoard is in front; dismiss any AX-invisible system alert
        (e.g. iOS 27 icon-change notice) or relaunch our app if gone."""
        from explorer.axe_client import dismiss_system_alert_once

        elements = await self.controller.get_ui_elements()
        if await dismiss_system_alert_once(self.controller, elements):
            await asyncio.sleep(1.2)
            elements = await self.controller.get_ui_elements()
        elif hasattr(self.controller, "press_return"):
            print("    [auto-dismiss] SpringBoard with nothing to tap; pressing Return", flush=True)
            await self.controller.press_return()
            await asyncio.sleep(1.0)
            elements = await self.controller.get_ui_elements()
        root = _root_label(elements) if elements else ""
        if root != self._app_label:
            print("    -> App not in front; relaunching it", flush=True)
            await self.controller.launch_app(self.app_bundle_id)
            await asyncio.sleep(SETTLE_DELAY)
        outer, self._dismissing_popup = self._dismissing_popup, True
        try:
            node = await self._capture_screen()
        finally:
            self._dismissing_popup = outer
        self.current_screen_id = node.screen_id
        self.graph.add_node(node)

    async def _dismiss_system_popup(self) -> None:
        """If a system alert (Save Password, Allow Notifications, etc.) is
        on screen, tap the dismiss button and re-capture."""
        try:
            cur_last = getattr(self.controller, "_last_read", None)
            just_read = (
                cur_last is not None
                and isinstance(cur_last, tuple)
                and len(cur_last) >= 2
                and (_time.monotonic() - cur_last[1]) < 0.25
            )
            did_fresh = bool(self._recent_idle) and not just_read
            elements = await asyncio.wait_for(
                self._peek(fresh=did_fresh), timeout=5
            )
            if did_fresh:
                self._popup_checked_at = _clock()
                self._popup_checked_last_read = getattr(self.controller, "_last_read", None)
        except Exception:
            return

        # System alerts live in SpringBoard (blank AX root label). Inside
        # our own app «Отмена»/«Cancel» belong to the app's sheets and
        # alerts — testbed run 3 closed the profile-edit sheet 25 times in
        # a row right after navigating to it.
        root_label = _root_label(elements)
        if self._app_label and root_label == self._app_label:
            return
        if self._app_label and root_label:
            # Another app is in front. An app switch can land after the
            # post-action capture (testbed run 4/14: «Открыть настройки iOS»
            # looked like a self-loop, then «Выйти» and «Удалить аккаунт»
            # were tapped during the switch and Settings appeared at step 18).
            print(f"    -> Another app in front ({root_label!r}); returning", flush=True)
            self._left_app_count += 1
            self._last_switch_cause = self._unmark_swallowed_idle_taps(self.current_screen_id)
            self._last_outcome = None
            foreign_fp = native_fingerprint(elements)
            await self.controller.launch_app(self.app_bundle_id)
            await self._await_stable(max_s=3.0, before_fp=foreign_fp)
            new_node = await self._capture_screen(reuse=True)
            if not self._app_label or (new_node.app_label or "").strip() == self._app_label:
                self.current_screen_id = new_node.screen_id
                self.graph.add_node(new_node)
            return

        # Collect all labels from the raw element dicts
        all_labels: list[str] = []
        for e in elements:
            label = e.get("label") or e.get("title") or ""
            all_labels.append(label)

        # Check for dismiss-like buttons regardless of alert type.
        # System popups on iOS have buttons like "Not Now", "Save",
        # "Don't Allow" etc. If we see any of these, tap the dismiss one.
        dismiss_candidates: list[dict] = []
        for e in elements:
            label = (e.get("label") or e.get("title") or "").strip()
            if label in self._DISMISS_LABELS:
                dismiss_candidates.append(e)

        if not dismiss_candidates:
            # Only a blank root is SpringBoard; no root at all means the
            # controller does not report one — nothing to recover from.
            if root_label is None or root_label:
                return
            await self._recover_from_springboard()
            return

        # Prefer "Not Now" / "Не сейчас" / "Cancel" over other options
        target = dismiss_candidates[0]
        for c in dismiss_candidates:
            lbl = (c.get("label") or c.get("title") or "").strip()
            if lbl in (
                "Not Now", "Не сейчас", "Cancel", "Отмена",
                "Don't Allow", "Don’t Allow", "Don't allow", "Don’t allow", "Не разрешать",
            ):
                target = c
                break

        frame = target.get("frame")
        label = (target.get("label") or target.get("title") or "")
        if frame:
            x = int(frame.get("x", 0) + frame.get("width", 0) / 2)
            y = int(frame.get("y", 0) + frame.get("height", 0) / 2)
            print(f"    [auto-dismiss] Tapping '{label}' at ({x}, {y})", flush=True)
            try:
                alert_fp = native_fingerprint(elements)
                await asyncio.wait_for(self.controller.tap_at(x, y), timeout=5)
                await self._await_stable(max_s=1.2, before_fp=alert_fp)
                # This capture must not re-enter the handler if the alert
                # is still up; the next step will try again.
                outer, self._dismissing_popup = self._dismissing_popup, True
                try:
                    new_node = await self._capture_screen(reuse=True)
                    if (
                        new_node.screen_id not in self.graph.nodes
                        and len(new_node.interactive_elements) <= 1
                    ):
                        await asyncio.sleep(0.45)
                        new_node = await self._capture_screen()
                finally:
                    self._dismissing_popup = outer
                if (
                    (not self._app_label or (new_node.app_label or "").strip() == self._app_label)
                    and (new_node.screen_id in self.graph.nodes or len(new_node.interactive_elements) > 1)
                ):
                    self.current_screen_id = new_node.screen_id
                    self.graph.add_node(new_node)
            except Exception as exc:
                print(f"    [auto-dismiss] Failed: {exc}", flush=True)
            return

    def _differs(self, node: ScreenNode, before: str | None) -> bool:
        return node.screen_id != before and not (before and self._same_screen(node.screen_id, before))

    async def _peek(self, fresh: bool = True) -> list[dict]:
        """The tree without probing web pages: enough to see whether the
        screen changed or whose screen it is. A web scan on every poll cost
        878 point queries in 120 Wikipedia steps (run 3)."""
        if getattr(self.controller, "scan_web_content", None) is not None:
            return await self.controller.get_ui_elements(reuse=not fresh, web=False)
        return await self.controller.get_ui_elements()

    async def _await_stable(self, max_s: float | None = None, before_fp: str | None = None) -> None:
        """Return once two reads of the screen in a row agree.

        Stands in for a fixed wait: a screen that is already still costs
        two short polls instead of SETTLE_DELAY. After ``max_s`` (default
        SETTLE_DELAY) it returns whatever the screen shows. The last read
        stays fresh for the capture that follows (``_capture_screen(reuse=True)``).

        With ``before_fp`` (the native fingerprint before an action) a
        screen that still equals it does not count as settled: the app has
        not reacted yet, and is looked at until ``max_s``.
        """
        limit = SETTLE_DELAY if max_s is None else max_s
        deadline = _clock() + limit
        reads_left = max(2, round(limit / STABLE_POLL_S) + 1)  # and a bound on reads
        previous: str | None = None
        while True:
            await asyncio.sleep(STABLE_POLL_S)
            fp = native_fingerprint(await self._peek())
            reads_left -= 1
            in_flight = bool(getattr(self.controller, "_transition_in_flight", False))
            if not in_flight and fp == previous and (before_fp is None or fp != before_fp):
                return
            if _clock() >= deadline or reads_left <= 0:
                return
            previous = fp

    def _unmark_swallowed_idle_taps(self, screen_id: str | None) -> tuple[str, str, str] | None:
        """Unmark recent idle taps recorded after an earlier idle tap that
        turned out to have opened another app late."""
        if not screen_id:
            return None
        now = _clock()
        recent = [r for r in self._recent_idle if r[0] == screen_id and now - r[2] < LATE_APP_SWITCH_S]
        self._recent_idle = []
        if not recent:
            return None
        cause = recent[0]
        unmarked = 0
        for _s, lost_aid, _t, edge in recent[1:]:
            if not edge.notes and self._app_switch_retries.get((screen_id, lost_aid), 0) < 1:
                edge.notes = LOST_NOTE
                self._app_switch_retries[(screen_id, lost_aid)] = 1
                unmarked += 1
                if self.coordinator is not None and hasattr(self.coordinator, "mark_edge_lost"):
                    self._spawn_role_task(self.coordinator.mark_edge_lost(edge, LOST_NOTE))
        self._stuck_count = 0
        if self._leave_screen == screen_id:
            self._leave_screen = None
        cause_label = cause[3].action.target_label or cause[1]
        if unmarked:
            self._update_archive_for(screen_id)
            print(
                f"    -> Another app opened late after {cause_label!r}; "
                f"unmarked {unmarked} intermediate tap(s) to retry",
                flush=True,
            )
        return (screen_id, cause[1], cause_label)

    def _lost_to_late_switch(self, screen_id: str | None, aid: str, element: ElementSnapshot) -> bool:
        """Another app came up during this tap's outcome, and earlier taps on
        this screen changed nothing a moment ago: the earliest of them most
        likely opened it late, and every tap made since went into the switch
        animation, not into the app (run-traps-10/13/14: «Открыть настройки iOS»
        switched ~2-3 s after its tap; «Выйти», tapped meanwhile, was recorded
        as a self-loop and settings -> login was never found). The later taps
        are marked lost (untried again) and this one is not recorded. Each
        tap gets one such retry."""
        cause = self._unmark_swallowed_idle_taps(screen_id) or self._last_switch_cause
        self._last_switch_cause = None
        if not cause or cause[0] != screen_id or cause[1] == aid:
            return False
        if self._app_switch_retries.get((screen_id, aid), 0) >= 1:
            return False
        self._app_switch_retries[(screen_id, aid)] = 1
        self._stuck_count = 0
        print(
            f"    -> Another app opened late after {cause[2]!r}; "
            f"{element.label!r} and taps since did not reach the app, will retry",
            flush=True,
        )
        return True

    async def _late_effect_seen(self, before_fp: str, before_screen: str | None) -> bool:
        """The last tap here changed nothing in its window, and the screen has
        changed since: that tap's effect came late. It is recorded as the last
        tap's transition, and the tap about to be made is not made.

        Keeps the idle window short (OUTCOME_IDLE_S) without blaming a late
        transition on the next tap: a fixed 2.2-3.5 s window cost ~2 s on
        every self-loop, 28% of Wikipedia's steps.
        """
        last = self._last_outcome
        if (
            last is None or last[0] != before_screen or last[1] is None
            or before_fp == last[1] or _clock() - last[3] > LATE_APP_SWITCH_S
        ):
            return False
        left_before = self._left_app_count
        await self._await_stable(max_s=1.0)
        node = await self._capture_screen(reuse=True)
        if self._left_app_count > left_before:
            # Another app opened late and we came back: nothing to tap
            # until the screen is read again on the next step. Taps made
            # after the one that opened it were already unmarked in
            # _capture_screen().
            self._unmark_swallowed_idle_taps(before_screen)
            self._last_switch_cause = None
            print("    -> The last tap opened another app late; not tapping now", flush=True)
            self._last_outcome = None
            self.current_screen_id = node.screen_id
            self.graph.add_node(node)
            return True
        if not self._differs(node, before_screen):
            return False
        self._last_outcome = None
        self._recent_idle = []
        if self.coordinator is not None:
            node = await self.coordinator.publish_node(node, self.worker_id)
        self.graph.add_node(node)
        late_edge = GraphEdge(
            source_screen_id=last[0], target_screen_id=node.screen_id, action=last[2], notes="late",
        )
        self.graph.add_edge(late_edge)
        if self.coordinator is not None:
            await self.coordinator.publish_edge(late_edge, self.worker_id)
        try:
            await self._emit_edge(
                step=self.step_idx,
                source=last[0],
                target=node.screen_id,
                action_type=last[2].action_type,
                success=True,
                custom_label=last[2].target_label,
                llm_reasoning=(
                    f"Зафиксирован отложенный переход по элементу «{last[2].target_label or '—'}» "
                    f"на экран «{node.name or node.screen_id[:8]}»."
                ),
            )
        except Exception:
            pass
        print(
            f"    -> {last[2].target_label!r} led to {node.name!r} late; recorded, this tap waits",
            flush=True,
        )
        self.current_screen_id = node.screen_id
        return True

    async def _capture_initial_screen(self) -> ScreenNode:
        """The app's first screen with something to act on.

        A splash or a JS bundle still loading has no actions: RNTester was
        captured 5 s after launch while Metro still built the bundle (~36 s
        on a fresh simulator), and the run ended at once with «No frontier
        remaining». The first screen is read until it offers actions, up to
        INITIAL_SCREEN_MAX_S; a canvas-only app goes on after that.
        """
        node = await self._capture_screen()
        reads = round(INITIAL_SCREEN_MAX_S / INITIAL_SCREEN_POLL_S)
        deadline = _clock() + INITIAL_SCREEN_MAX_S
        waited = False
        while not node.interactive_elements and reads > 0 and _clock() < deadline:
            if not waited:
                print("    -> First screen has nothing to act on yet; waiting for the app to load", flush=True)
                waited = True
            reads -= 1
            await asyncio.sleep(INITIAL_SCREEN_POLL_S)
            node = await self._capture_screen()
        return node

    async def _sync_coordinator(self) -> None:
        if self.coordinator is None:
            return
        from explorer.coordinator import LocalSharedCoordinator, RedisSharedCoordinator

        if self._keypad_screens and isinstance(
            self.coordinator, (LocalSharedCoordinator, RedisSharedCoordinator)
        ):
            await self.coordinator.sync_into(
                self.graph,
                puct=self.puct,
                archive=self.archive,
                register_node=self._register_screen_with_puct,
                keypad_screens=self._keypad_screens,
            )
            return
        await self.coordinator.sync_into(
            self.graph,
            puct=self.puct,
            archive=self.archive,
            register_node=self._register_screen_with_puct,
        )

    def _distances_from(self, start_id: str | None) -> dict[str, int]:
        """BFS shortest hop counts from ``start_id`` over live graph edges."""
        if not start_id or start_id not in self.graph.nodes:
            return {}
        from collections import deque

        dist: dict[str, int] = {start_id: 0}
        q: deque[str] = deque([start_id])
        while q:
            cur = q.popleft()
            nxt_d = dist[cur] + 1
            for edge in self.graph.outgoing_edges(cur):
                if not edge.navigable or edge.dead or edge.stale:
                    continue
                tgt = edge.target_screen_id
                if tgt not in dist and tgt in self.graph.nodes:
                    dist[tgt] = nxt_d
                    q.append(tgt)
        return dist

    async def _await_outcome(
        self,
        before: str | None,
        before_fp: str | None = None,
        idle_max_s: float | None = None,
        known_return: bool = False,
    ) -> ScreenNode:
        """The screen a tap led to, as soon as it is there."""
        if before_fp is not None:
            return await self._await_outcome_native(
                before, before_fp, idle_max_s=idle_max_s, known_return=known_return,
            )
        window = OUTCOME_MAX_S if idle_max_s is None else idle_max_s
        deadline = _clock() + window
        import math
        reads_left = max(2, math.ceil(window / OUTCOME_POLL_S))

        def over() -> bool:
            return _clock() >= deadline or reads_left <= 0

        await asyncio.sleep(OUTCOME_POLL_S)
        node = await self._capture_screen()
        while True:
            reads_left -= 1
            if self._differs(node, before):
                deadline = max(deadline, _clock() + OUTCOME_MAX_S)
                if node.screen_id not in self.graph.nodes and len(node.interactive_elements) <= 1:
                    await asyncio.sleep(SPARSE_SCREEN_RECHECK_DELAY_S)
                else:
                    await asyncio.sleep(OUTCOME_POLL_S)
                again = await self._capture_screen()
                if again.screen_id == node.screen_id or over():
                    return again
                node = again
                continue
            if over():
                return node
            await asyncio.sleep(OUTCOME_POLL_S)
            node = await self._capture_screen()

    async def _await_outcome_native(
        self,
        before: str | None,
        before_fp: str,
        idle_max_s: float | None = None,
        known_return: bool = False,
    ) -> ScreenNode:
        idle_window = OUTCOME_IDLE_S if idle_max_s is None else idle_max_s
        idle_deadline = _clock() + idle_window
        change_deadline = _clock() + max(OUTCOME_MAX_S, idle_window)
        reads_left = max(3, round(max(OUTCOME_MAX_S, idle_window) / OUTCOME_POLL_S) + 1)
        fp_counts: dict[str, int] = {}
        for n in self.graph.nodes.values():
            if n.native_id:
                fp_counts[n.native_id] = fp_counts.get(n.native_id, 0) + 1
        settled_unique_fps = {fp_k for fp_k, cnt in fp_counts.items() if cnt == 1}
        known_fps = settled_unique_fps if known_return else None

        idle_delay = OUTCOME_POLL_S
        settled_two_polls = False
        await asyncio.sleep(OUTCOME_FIRST_POLL_S)
        tree = await self._peek()
        fp = native_fingerprint(tree)
        while True:
            reads_left -= 1
            in_flight = bool(getattr(self.controller, "_transition_in_flight", False))
            if fp != before_fp or in_flight:
                if not in_flight and known_fps is not None and fp in known_fps:
                    settled_two_polls = True
                    break
                await asyncio.sleep(OUTCOME_POLL_S)
                tree = await self._peek()
                again = native_fingerprint(tree)
                reads_left -= 1
                again_in_flight = bool(getattr(self.controller, "_transition_in_flight", False))
                if not again_in_flight and (
                    (again == fp and again != before_fp)
                    or (again != before_fp and again in settled_unique_fps)
                ):
                    fp = again
                    settled_two_polls = True
                    break
                if _clock() >= change_deadline or reads_left <= 0:
                    fp = again
                    break
                fp = again
                continue
            if _clock() >= idle_deadline and _shows_busy(tree) and idle_deadline < change_deadline:
                # A spinner or «Loading…»: the app is still answering.
                idle_deadline = change_deadline
            if _clock() >= idle_deadline or reads_left <= 0:
                settled_two_polls = True
                break
            idle_delay = min(idle_delay * OUTCOME_POLL_GROWTH, OUTCOME_POLL_MAX_S)
            await asyncio.sleep(idle_delay)
            tree = await self._peek()
            fp = native_fingerprint(tree)
        self._last_poll_fp = fp
        # The last poll has just read the settled screen: reuse it for known
        # screens; brand-new screens still get one fresh read in _capture_screen.
        node = await self._capture_screen(reuse=True)
        if (
            self._differs(node, before) and node.screen_id not in self.graph.nodes
            and len(node.interactive_elements) <= 1
        ):
            prev_shot = node.screenshot_b64
            await asyncio.sleep(SPARSE_SCREEN_RECHECK_DELAY_S)
            again = await self._capture_screen_once(skip_screenshot=bool(prev_shot))
            if again.screen_id == node.screen_id:
                if prev_shot and not again.screenshot_b64:
                    again.screenshot_b64 = prev_shot
                node = again
            else:
                node = await self._capture_screen(reuse=True)
        return node

    async def _capture_settled_screen(self, before: str | None = None) -> ScreenNode:
        """Capture after an action, re-checking results that may be early.

        The app often answers later than SETTLE_DELAY. A known *other*
        screen is trusted as is. Re-checked until two captures agree:
        - a new screen — may still be loading (testbed run 7: «Счета»
          captured before its table rendered, account rows never seen);
        - no change (``before``) — the transition may not have started yet
          (run 12: a back tap and the switch to iOS Settings both landed
          after the capture; «Выйти» was then tapped inside iOS Settings).
        A new screen offering only one action is given longer to load.
        """
        node = await self._capture_screen()
        for _ in range(NEW_SCREEN_RECHECKS):
            if node.screen_id in self.graph.nodes and node.screen_id != before:
                return node
            sparse = node.screen_id not in self.graph.nodes and len(node.interactive_elements) <= 1
            await asyncio.sleep(SPARSE_SCREEN_RECHECK_DELAY_S if sparse else NEW_SCREEN_RECHECK_DELAY_S)
            again = await self._capture_screen()
            if again.screen_id == node.screen_id:
                return again
            print(f"      [capture] Screen still changing, re-capturing", flush=True)
            node = again
        return node

    async def _capture_screen(
        self, return_to_app: bool = True, reuse: bool = False, already_settled: bool = False,
    ) -> ScreenNode:
        """Capture the current screen state from the device.

        If an action took us into another app (testbed run 2: «Открыть
        настройки iOS» → 20 steps exploring iOS Settings), bring our app
        back to the foreground and capture that instead. ``launch_app``
        on a running app only foregrounds it, so the session survives.
        """
        node = await self._capture_screen_once(
            reuse=reuse, skip_screenshot=(reuse and not already_settled),
        )
        if (
            reuse and not already_settled
            and node.screen_id != EMPTY_SCREEN_ID and node.screen_id not in self.graph.nodes
        ):
            # A new screen is read afresh: a reused read can be mid-push
            # (Wikipedia run 14: «Settings › Community» recorded with 5 of
            # its 16 actions, the rows not in yet, and never corrected).
            node = await self._capture_screen_once()
        if node.screen_id == EMPTY_SCREEN_ID:
            # An empty tree is a hung AX server / WebView, not SpringBoard
            # (Wikipedia run 15 step 291: 11 empty reads = 10.4 min, plus a
            # fake 0-element «Главный экран» node). Relaunch once to recover.
            if return_to_app and hasattr(self.controller, "terminate_app"):
                logger.warning("Empty UI tree; terminating and relaunching %s", self.app_bundle_id)
                try:
                    await self.controller.terminate_app(self.app_bundle_id)
                    await asyncio.sleep(0.5)
                    await self.controller.launch_app(self.app_bundle_id)
                    await self._await_stable()
                except Exception as exc:
                    logger.warning("Relaunch after empty UI tree failed: %s", exc)
                node = await self._capture_screen(return_to_app=False, reuse=True)
            if node.screen_id == EMPTY_SCREEN_ID and self.current_screen_id in self.graph.nodes:
                return self.graph.nodes[self.current_screen_id]
            return node
        label = (node.app_label or "").strip()
        if self._app_label is None:
            self._app_label = label or None
            return node
        if not return_to_app or label == self._app_label:
            return node
        if not label:
            # A blank root is SpringBoard: a system alert is on top. It is
            # not a screen of the app — testbed run 9 recorded the
            # notification prompt as one, and once answered it never came
            # back, so the agent spent 50 min trying to navigate to it.
            # Dismiss it, then capture the app underneath.
            if self._dismissing_popup:
                return node
            print("    -> System alert on screen; dismissing before capture", flush=True)
            self._system_alert_count += 1
            self._dismissing_popup = True
            try:
                await self._dismiss_system_popup()
            finally:
                self._dismissing_popup = False
            return await self._capture_screen(return_to_app=False)
        print(
            f"    -> Left the app (now in {label!r}); returning to {self._app_label!r}",
            flush=True,
        )
        logger.warning("Action left the app for %r; returning", label)
        self._left_app_count += 1
        self._last_switch_cause = self._unmark_swallowed_idle_taps(self.current_screen_id)
        foreign_fp = native_fingerprint(await self._peek(fresh=False))
        await self.controller.launch_app(self.app_bundle_id)
        await self._await_stable(max_s=3.0, before_fp=foreign_fp)
        returned = await self._capture_screen(return_to_app=False, reuse=True)
        ret_label = (returned.app_label or "").strip()
        if self._app_label and ret_label and ret_label != self._app_label:
            await self.controller.launch_app(self.app_bundle_id)
            await asyncio.sleep(0.6)
            await self._await_stable(max_s=3.0, before_fp=foreign_fp)
            returned = await self._capture_screen(return_to_app=False)
            ret_label = (returned.app_label or "").strip()
            if ret_label and ret_label != self._app_label and self.current_screen_id in self.graph.nodes:
                return self.graph.nodes[self.current_screen_id]
        return returned

    async def _capture_screen_once(self, reuse: bool = False, skip_screenshot: bool = False) -> ScreenNode:
        """``reuse``: a read of this screen taken a moment ago serves, if it
        left nothing out (AXe client only; see get_ui_elements)."""
        import time
        try:
            t0 = time.monotonic()

            print(f"      [capture] Getting UI elements...", flush=True)
            if reuse and getattr(self.controller, "scan_web_content", None) is not None:
                elements = await self.controller.get_ui_elements(reuse=True)
            else:
                elements = await self.controller.get_ui_elements()
            for delay in EMPTY_CAPTURE_RETRY_DELAYS:
                if elements:
                    break
                print(f"      [capture] Empty UI tree, retrying in {delay:.0f}s...", flush=True)
                await asyncio.sleep(delay)
                elements = await self.controller.get_ui_elements()
            if not elements:
                logger.error("UI tree still empty after %d retries", len(EMPTY_CAPTURE_RETRY_DELAYS))
                return ScreenNode(screen_id=EMPTY_SCREEN_ID)
            t1 = time.monotonic()
            print(f"      [capture] Found {len(elements)} elements ({t1-t0:.1f}s)", flush=True)

            # Use cached screenshot from vision client if available. Other
            # screenshots are only taken for screens the graph does not have
            # yet (below): a known screen already has one, and taking it on
            # every read cost 8.6 of 102 minutes in sample app run 9.
            screenshot = getattr(self.controller, '_last_screenshot_b64', None)
            if screenshot:
                self.controller._last_screenshot_b64 = None
                print(f"      [capture] Using cached screenshot", flush=True)

            node = analyze_screen(
                elements=elements,
                screenshot_b64=screenshot,
            )
            if self.forbidden or self.forbidden_parts:
                # Dropped here, at the source, so nothing downstream — PUCT,
                # frontier navigation, form filling — can ever pick them.
                node.interactive_elements = [
                    el for el in node.interactive_elements if not self._is_forbidden(el)
                ]
            if self.system_ui_guard:
                node.interactive_elements = [
                    el for el in node.interactive_elements
                    if not opens_system_ui(el.label)
                ]
            digits = {
                el.label: el for el in node.interactive_elements
                if el.element_type == "Button" and el.label in KEYPAD_DIGITS
            }
            # Digits next to a text field are the field's keyboard, not a
            # PIN pad (sample app run 9: the number pad under «Имя или
            # телефон» got the PIN twice, the PIN budget was spent, and after
            # the next relaunch 14 screens, 482 actions, were written off).
            serves_field = any(el.kind == ElementKind.TEXT_FIELD for el in node.interactive_elements)
            if set(digits) == KEYPAD_DIGITS and not serves_field:
                self._keypad_screens.add(node.screen_id)
                self._keypad_frames = {d: el.frame for d, el in digits.items() if el.frame}
                node.interactive_elements = [
                    el for el in node.interactive_elements
                    if not (el.element_type == "Button" and el.label in KEYPAD_DIGITS)
                ]
            node = self._merge_into_known_variant(node)
            if (
                not skip_screenshot
                and node.screen_id not in self.graph.nodes and not node.screenshot_b64
                and self._screenshots_are_read()
            ):
                node.screenshot_b64 = await self.controller.take_screenshot()
            t2 = time.monotonic()
            print(f"      [capture] Analyzed: {node.name!r}, {len(node.interactive_elements)} interactive ({t2-t0:.1f}s total)", flush=True)
            return node
        except Exception as e:
            import traceback
            print(f"      [capture] ERROR: {e}", flush=True)
            print(f"      [capture] Traceback: {traceback.format_exc()}", flush=True)
            logger.error(f"Failed to capture screen: {e}")
            return ScreenNode(screen_id="error_" + str(hash(str(e)))[:8])

    def _screenshots_are_read(self) -> bool:
        """Whether anything reads the screenshot of a new screen.

        UI runs (``event_callback`` set) always stream PNG thumbnails for newly
        discovered State Graph nodes; vision-enabled LLM priors read them too.
        """
        if self.event_callback is not None:
            return True
        provider = self.prior_provider
        if provider is None or not self.mode_config.use_llm_priors:
            return False
        return bool(getattr(provider, "vision_enabled", True))

    async def _capture_screen_id(self, transit_for: str | None = None) -> tuple[str, list[dict]]:
        """Capture current screen and return (screen_id, raw_elements).

        When ``transit_for`` names an intermediate hop's expected screen and
        its native fingerprint uniquely identifies it in the graph, confirm
        the hop with a native-only read instead of scanning its web view
        (Wikipedia run 15: «Welcome to Wikipedia» scanned 42× in navigation).
        """
        try:
            if transit_for and getattr(self.controller, "scan_web_content", None) is not None:
                expected = self.graph.nodes.get(transit_for)
                if expected is not None and expected.native_id:
                    is_unique_native = all(
                        n.screen_id == expected.screen_id or is_variant(n, expected)
                        for n in self.graph.nodes.values()
                        if n.native_id == expected.native_id
                    )
                    elements = await self.controller.get_ui_elements(web=False)
                    if elements and native_fingerprint(elements) != expected.native_id:
                        # Intermediate hop may still be mid-push after STEP_ANIMATION_S;
                        # poll natively (web=False) up to 5× before falling back to a
                        # full web=True capture that would probe a half-pushed WebView.
                        for _ in range(5):
                            await asyncio.sleep(STABLE_POLL_S)
                            elements = await self.controller.get_ui_elements(web=False)
                            if elements and native_fingerprint(elements) == expected.native_id:
                                break
                    if is_unique_native and elements and native_fingerprint(elements) == expected.native_id:
                        expected.visit_count += 1
                        self.current_screen_id = expected.screen_id
                        if expected.screen_id not in self._keypad_screens:
                            self._screens_seen_in_trip.add(expected.screen_id)
                        return (expected.screen_id, [])
            node = await self._capture_screen(reuse=True)
            if node.screen_id != EMPTY_SCREEN_ID:
                self.graph.add_node(node)
                self.current_screen_id = node.screen_id
                if node.screen_id not in self._keypad_screens:
                    self._screens_seen_in_trip.add(node.screen_id)
            return (self.current_screen_id or node.screen_id, [])
        except Exception as e:
            logger.error(f"Capture failed: {e}")
            return (self.current_screen_id or "unknown", [])

    def _record_self_loop(
        self,
        element: ElementSnapshot,
        action_type: ActionType,
        screen_id: str | None = None,
        notes: str = "Action failed or did not change screen",
    ) -> None:
        """Record a self-loop edge (action that didn't change the screen)
        on ``screen_id``, the current screen by default."""
        screen_id = screen_id or self.current_screen_id
        if not screen_id:
            return
        action = ActionDetail(
            action_type=action_type,
            target_label=element.label,
            target_test_id=element.test_id,
            target_frame=element.frame,
        )
        self.graph.add_edge(GraphEdge(
            source_screen_id=screen_id,
            target_screen_id=screen_id,
            action=action,
            success=False,
            notes=notes,
        ))

    def _record_replay_edge(self, source_id: str, action: ActionDetail, landed_id: str) -> None:
        """Navigation landed somewhere no edge leads to: record how."""
        if source_id not in self.graph.nodes or landed_id not in self.graph.nodes:
            return
        if add_replay_edge(self.graph, source_id, action, landed_id):
            logger.info("Replay: %s -> %s recorded", source_id[:8], landed_id[:8])
            if self.coordinator is not None:
                self._spawn_role_task(
                    self.coordinator.publish_edge(
                        GraphEdge(
                            source_screen_id=source_id,
                            target_screen_id=landed_id,
                            action=action,
                            notes="replay",
                        ),
                        self.worker_id,
                    )
                )
        if action.action_type == ActionType.BACK:
            back_el = getattr(self.controller, "last_back_element", None)
            if back_el is not None:
                lbl, tid, frame = back_el
                tap_back = ActionDetail(
                    action_type=ActionType.TAP,
                    target_label=lbl,
                    target_test_id=tid,
                    target_frame=frame,
                )
                if add_replay_edge(self.graph, source_id, tap_back, landed_id) and self.coordinator is not None:
                    self._spawn_role_task(
                        self.coordinator.publish_edge(
                            GraphEdge(
                                source_screen_id=source_id,
                                target_screen_id=landed_id,
                                action=tap_back,
                                notes="replay",
                            ),
                            self.worker_id,
                        )
                    )
                self._update_archive_for(source_id)

    def _same_screen(self, a: str, b: str) -> bool:
        """Navigation accepts a variant of the target as the target."""
        na, nb = self.graph.nodes.get(a), self.graph.nodes.get(b)
        return bool(na and nb and is_variant(na, nb))

    def _merge_into_known_variant(self, node: ScreenNode) -> ScreenNode:
        """A variant of a known screen is that screen, plus any new actions.

        A fingerprint must change when the structure does, so a card that
        loaded late gives a new one. Left alone, each variant is explored
        from scratch (sample app run 4: «Поиск» tapped 12 times, 49 of 118
        screens) and can be written off as unreachable.
        """
        if node.screen_id in self.graph.nodes:
            self._add_enabled_actions(self.graph.nodes[node.screen_id], node)
            return node
        known = next((n for n in self.graph.nodes.values() if is_variant(node, n)), None)
        if known is None:
            return node
        print(f"      [capture] Variant of {known.name!r} ({known.screen_id[:8]})", flush=True)
        # When another data instance of a detail template (article #2, product
        # card #2) collapses into the template node, keep only missing chrome
        # controls instead of appending every body link/item of every instance.
        template_only = is_same_template(node, known) and not is_same_family(node, known)
        keys = {action_key(el) for el in known.interactive_elements}
        for el in node.interactive_elements:
            if action_key(el) in keys or is_back_button(el):
                continue
            if template_only and (not is_chrome_element(el) or is_nav_back(el)):
                continue
            known.interactive_elements.append(el)
            self.puct.add_action_if_missing(known.screen_id, action_id_for(el))
            keys.add(action_key(el))
        # Stored frames are from another layout; look elements up live.
        self._scrolled_screens.add(known.screen_id)
        return known

    def _note_collection_sample(
        self, element: ElementSnapshot, source_id: str | None, landed_id: str, is_new: bool
    ) -> None:
        """Close the rest of a homogeneous collection once EQUIVALENCE_SAMPLE_K
        sampled items in a row land on the same already-known screen."""
        if not source_id or source_id not in self.graph.nodes:
            return
        group = collection_group(element)
        if group is None:
            return
        source = self.graph.nodes[source_id]
        min_items = MIN_LINK_COLLECTION if group[0] == "Link" else MIN_COLLECTION_ITEMS
        if sum(1 for el in source.interactive_elements if collection_group(el) == group) < min_items:
            return
        streak_key = (source_id, group)
        if is_new:
            self._collection_streaks.pop(streak_key, None)
            return
        # On buttons/cells, self-loops can be non-interactive banners above real
        # menu actions (sample app run 1: tiles above «Счета»); MAX_STUCK_COUNT
        # handles self-loops without writing off the rest. Equivalence holds
        # when items actually open the same known target screen (or for Links).
        if landed_id == source_id and group[0] != "Link":
            return
        prev = self._collection_streaks.get(streak_key)
        if prev is not None and (prev[0] == landed_id or self._same_screen(prev[0], landed_id)):
            count = prev[1] + 1
        else:
            count = 1
        self._collection_streaks[streak_key] = (landed_id, count)
        if count < EQUIVALENCE_SAMPLE_K:
            return
        closed = 0
        for rem in list(self.graph.get_unexplored_actions(source_id)):
            if collection_group(rem) == group:
                self._record_self_loop(rem, ActionType.TAP, screen_id=source_id, notes=EQUIVALENT_NOTE)
                closed += 1
        if closed:
            # Progress on this screen: keep exploring its own controls (e.g.
            # «Save» on «Your interests») instead of leaving after 3 self-loops.
            if landed_id == source_id:
                self._stuck_count = 0
            self._update_archive_for(source_id)
            print(
                f"    -> {closed} similar items on {source.name!r} covered by equivalence "
                f"(k={EQUIVALENCE_SAMPLE_K})",
                flush=True,
            )

    def _add_enabled_actions(self, known: ScreenNode, node: ScreenNode) -> None:
        """Buttons of a known screen that were disabled when it was recorded
        and are enabled now become its actions.

        The fingerprint ignores enabled state, so filling a field keeps the
        screen id and the stored node keeps its old actions (testbed
        «Поиск»: «Найти» lit up after typing, was never tapped, and the
        results screen stayed unfound). Only elements the stored node
        already lists as disabled are added: a feed's new rows under the
        same id are content, not new actions.
        """
        disabled = {action_key(el) for el in known.elements if not el.enabled}
        if not disabled:
            return
        keys = {action_key(el) for el in known.interactive_elements}
        for el in node.interactive_elements:
            key = action_key(el)
            if key in disabled and key not in keys:
                known.interactive_elements.append(el)
                self.puct.add_action_if_missing(known.screen_id, action_id_for(el))
                keys.add(key)
                print(f"      [capture] {el.label!r} enabled on {known.name!r}", flush=True)

    def _tap_failed(self, element: ElementSnapshot, screen_id: str | None) -> None:
        """A tap the simulator never delivered says nothing about the
        element: it stays untried, up to MAX_TAP_FAILURES times (testbed
        run 25 lost both ways out of the web detail to two such taps)."""
        key = (screen_id, element.element_type, element.label, element.test_id)
        self._tap_failures[key] = self._tap_failures.get(key, 0) + 1
        if self._tap_failures[key] >= MAX_TAP_FAILURES:
            self._record_self_loop(element, ActionType.TAP)

    def _is_forbidden_names(self, label: str | None, test_id: str | None) -> bool:
        names = [n for n in (label, test_id) if n]
        return any(n in self.forbidden for n in names) or any(
            part in n.casefold() for n in names for part in self.forbidden_parts
        )

    def _is_forbidden(self, element: ElementSnapshot) -> bool:
        return self._is_forbidden_names(element.label, element.test_id)

    async def _diagnose(self, kind: str, edge: GraphEdge) -> None:
        """Keep what was on screen when ``edge`` failed: the tree the
        controller last read and a screenshot, in diagnostics/ next to the
        graph. At most MAX_DIAGNOSTICS per run."""
        if self._diagnostics >= MAX_DIAGNOSTICS:
            return
        self._diagnostics += 1
        folder = self.output_dir / "diagnostics"
        folder.mkdir(exist_ok=True)
        stem = folder / f"{self._diagnostics:03d}-{kind}"
        last = getattr(self.controller, "_last_read", None)
        record = {
            "step": self.step_idx,
            "kind": kind,
            "edge": edge.model_dump(mode="json"),
            "tree": last[2] if last else None,
        }
        stem.with_suffix(".json").write_text(json.dumps(record, ensure_ascii=False, indent=1))
        try:
            shot = await self.controller.take_screenshot()
            if shot:
                stem.with_suffix(".png").write_bytes(base64.b64decode(shot))
        except Exception as e:  # a diagnostic must never break the run
            logger.warning(f"Diagnostic screenshot failed: {e}")

    async def _diagnose_unreachable(self, element: ElementSnapshot) -> None:
        """Keep the tree and a screenshot of a screen with an element that
        could not be scrolled into view, a few times per run."""
        if self._unreachable_diagnostics >= MAX_UNREACHABLE_DIAGNOSTICS:
            return
        self._unreachable_diagnostics += 1
        folder = self.output_dir / "diagnostics"
        folder.mkdir(exist_ok=True)
        stem = folder / f"{self._unreachable_diagnostics:03d}-not-on-screen"
        last = getattr(self.controller, "_last_read", None)
        record = {
            "step": self.step_idx,
            "kind": "not-on-screen",
            "element": element.model_dump(mode="json"),
            "tree": last[2] if last else None,
        }
        stem.with_suffix(".json").write_text(json.dumps(record, ensure_ascii=False, indent=1))
        try:
            shot = await self.controller.take_screenshot()
            if shot:
                stem.with_suffix(".png").write_bytes(base64.b64decode(shot))
        except Exception as e:  # a diagnostic must never break the run
            logger.warning(f"Diagnostic screenshot failed: {e}")

    def _app_responds(self) -> None:
        """The app reached another screen: whatever failed before was not
        an outage."""
        self._failed_navs = 0
        self._streak_screens.clear()
        self._outage_waits = 0

    def _is_dead_end_start(self, landed: str | None, target: str) -> bool:
        """The trip ended on a live screen from which the graph has no path
        to ``target``: a reachability problem, not an outage. «Alive» means
        the app showed a screen we could capture that is not a PIN pad, with
        the PIN budget not spent (a pad or a spent PIN is how an outage
        looks). A failed relaunch or a trip that captured nothing gives
        ``None`` and stays an outage candidate."""
        return self._is_live_screen(landed, target) and not self.graph.find_path(landed, target)

    def _is_live_screen(self, landed: str | None, target: str) -> bool:
        """The trip ended on a screen we captured, other than the target,
        and it is not a PIN pad with the PIN budget unspent: the app is up
        and answering, whatever made the trip fail."""
        if not landed or landed == target:
            return False
        return landed not in self._keypad_screens and self._pin_failures < MAX_PIN_FAILURES

    async def _navigation_failed(self, screen_id: str, step: int, landed: str | None = None) -> bool:
        """Record a failed trip to ``screen_id``. False: stop exploring.

        One screen out of reach is written off (_note_unreachable). Several
        trips failing in a row with nothing else working mean the app or its
        backend is down: those write-offs are undone, the agent waits and
        tries again, and stops if the environment does not come back.
        """
        if self._is_dead_end_start(landed, screen_id):
            # Wikipedia run 7: the app was up on its start screen, the graph
            # just had no path from it. Six such trips ended the run as an
            # «outage». Write the target off; the streak is untouched.
            logger.info("[Step %d] No path from live screen %s; not an outage", step, landed[:8])
            self._note_unreachable(screen_id, step)
            return True
        if self._is_live_screen(landed, screen_id):
            # Wikipedia run 9: the app sat on 'Community' (114 elements)
            # while a replayed step ('Save for later') kept failing; six such
            # trips stopped the run as an «outage». A failed replay on a
            # responding screen is a stale path, not a dead environment.
            logger.info(
                "[Step %d] Replay to %s failed on live screen %s; not an outage",
                step, screen_id[:8], landed[:8],
            )
            if await self._try_alternative_routes(screen_id, landed, step):
                return True
            self._note_unreachable(screen_id, step)
            return True
        if len(self._screens_seen_in_trip) >= 2:
            # The app moved between screens on the way: it is up, only this
            # target is out of reach (Wikipedia run 2 stopped as «down» while
            # its feed kept changing under recorded paths).
            self._app_responds()
        self._failed_navs += 1
        if self._failed_navs < OUTAGE_NAV_FAILURES:
            self._note_unreachable(screen_id, step)
            self._streak_screens.append(screen_id)
            return True
        self._undo_streak_write_offs()
        if self._outage_waits >= len(OUTAGE_WAITS_S) or self._pin_failures >= MAX_PIN_FAILURES:
            # Without the PIN nothing can be reached again, and trying it
            # more often risks locking the test account.
            self.graph.stop_reason = ENVIRONMENT_DOWN_REASON
            logger.warning(
                "[Step %d] Environment unavailable: %d navigations failed in a row; stopping",
                step, self._failed_navs,
            )
            await self._emit({
                "type": "log", "step_idx": step,
                "message": "Среда недоступна: приложение никуда не переходит. Останавливаю исследование.",
            })
            return False
        wait = OUTAGE_WAITS_S[self._outage_waits]
        self._outage_waits += 1
        logger.warning(
            "[Step %d] %d navigations failed in a row; environment may be down, waiting %.0f s",
            step, self._failed_navs, wait,
        )
        await asyncio.sleep(wait)
        return True

    async def _try_alternative_routes(self, target: str, landed: str, step: int) -> bool:
        """The route to ``target`` failed on a live screen: mark the edge
        that failed stale and try other routes from where we stand, at most
        MAX_ALTERNATIVE_ROUTES of them. True: the target was reached (the
        engine is on it)."""
        for _ in range(MAX_ALTERNATIVE_ROUTES):
            failed = self.graph.failed_edge
            self.graph.failed_edge = None
            if failed is None:
                return False  # nothing to route around: the same path would come back
            failed.stale = True
            path = self.graph.find_path(landed, target, allow_stale=False)
            if not path:
                return False
            logger.info(
                "[Step %d] Trying another route %s -> %s (%d steps)",
                step, landed[:8], target[:8], len(path),
            )
            result = await replay_path(
                self.controller, path, self._capture_screen_id, self._replay_form,
                self.graph, self._diagnose, self._record_replay_edge,
                action_guard=self._allow_replay_edge,
            )
            if result and (result == target or self._same_screen(result, target)):
                self.current_screen_id = target
                self._app_responds()
                return True
            if not result or not self._is_live_screen(result, target):
                return False
            landed = result
        return False

    def _cut_off_by_dead_edges(self, target: str) -> bool:
        """No live route leads to ``target`` (nor to a variant of it) from
        here or a launch screen, while routes through dead edges do. Screens
        no recorded route reaches at all are left to the trip and its Back
        presses, as before."""
        if not any(e.dead for e in self.graph.nav_edges()):
            return False
        starts = set(self.graph.launch_screens)
        if self.current_screen_id:
            starts.add(self.current_screen_id)
        live = self.graph.reachable_from(starts)
        if target in live or any(self._same_screen(sid, target) for sid in live):
            return False
        return target in self.graph.reachable_from(starts, include_dead=True)

    def _undo_streak_write_offs(self) -> None:
        """Give back the actions written off during a run of failures that
        turned out to be an outage."""
        undone = set(self._streak_screens)
        self._streak_screens.clear()
        if not undone:
            return
        self.graph.edges = [
            e for e in self.graph.edges
            if not (e.notes == WRITTEN_OFF_NOTE and e.source_screen_id in undone)
        ]
        for screen_id in undone:
            self._nav_failures.pop(screen_id, None)
            self._update_archive_for(screen_id)

    def _note_unreachable(self, screen_id: str, step: int) -> None:
        """Give up on a frontier screen after MAX_NAV_FAILURES failed trips.

        Some screens cannot be reached again: a one-shot state (a permission
        prompt already answered) or a path that no longer replays. Each
        failed trip costs minutes (back × 5, relaunch, re-login), and the
        dead-end watchdog counts steps, not time.
        """
        failures = self._nav_failures.get(screen_id, 0) + 1
        self._nav_failures[screen_id] = failures
        if failures < MAX_NAV_FAILURES or screen_id not in self.graph.nodes:
            return
        logger.warning(
            "[Step %d] %s unreachable after %d tries; writing off its actions",
            step, screen_id[:8], failures,
        )
        self._hand_over_to_sibling(screen_id)
        self._mark_screen_fully_explored(screen_id)
        # The archive only refreshes on landing, which never happens for an
        # unreachable screen; without this it stays the best frontier
        # (sample app run 2: four more 1–2 min trips after the write-off).
        self._update_archive_for(screen_id)

    def _reachable_sibling(self, screen_id: str) -> ScreenNode | None:
        """Another state of the same screen that a path from a launch screen
        leads to (Wikipedia run 5: 22 of 25 written-off screens had one)."""
        node = self.graph.nodes.get(screen_id)
        if node is None:
            return None
        for other in self.graph.nodes.values():
            if other.screen_id == screen_id or not is_variant(node, other):
                continue
            if any(
                self.graph.find_path(start, other.screen_id) is not None
                for start in self.graph.launch_screens
            ):
                return other
        return None

    def _hand_over_to_sibling(self, screen_id: str) -> None:
        """Before a screen is written off, give its unexplored actions to a
        reachable sibling, which can still be visited."""
        sibling = self._reachable_sibling(screen_id)
        if sibling is None:
            return
        keys = {action_key(el) for el in sibling.interactive_elements}
        moved = 0
        for el in self.graph.get_unexplored_actions(screen_id):
            if action_key(el) in keys:
                continue
            sibling.interactive_elements.append(el)
            self.puct.add_action_if_missing(sibling.screen_id, action_id_for(el))
            keys.add(action_key(el))
            moved += 1
        if moved:
            # Stored frames are from another layout; look elements up live.
            self._scrolled_screens.add(sibling.screen_id)
            self._update_archive_for(sibling.screen_id)
        logger.info(
            "%s unreachable; %d actions handed to its sibling %s",
            screen_id[:8], moved, sibling.screen_id[:8],
        )

    def _write_off_below(self, element: ElementSnapshot, screen_id: str) -> None:
        """Scrolling ended above ``element``: what lies below it is out of
        reach too, so one failed attempt settles them all. Actions with a
        visible text of the same name stay: they are tapped by that text."""
        node = self.graph.nodes[screen_id]
        y = (element.frame or {}).get("y", 0)
        visible = {
            s.label for s in node.elements
            if s.element_type == "StaticText" and self.controller.is_on_screen(s.frame)
        }
        below = [
            el for el in self.graph.get_unexplored_actions(screen_id)
            if (el.frame or {}).get("y", 0) >= y
            and el.element_type not in TAB_BAR_TYPES
            and el.label not in visible
        ]
        for el in below:
            self._record_self_loop(el, ActionType.TAP, screen_id, notes=UNREACHABLE_NOTE)
        print(f"    ! Scrolling ends above {element.label!r}: {len(below)} actions out of reach", flush=True)

    def _mark_screen_fully_explored(self, screen_id: str) -> None:
        """Mark all remaining elements on a screen as explored via self-loops."""
        unexplored = self.graph.get_unexplored_actions(screen_id)
        for el in unexplored:
            self._record_self_loop(el, ActionType.TAP, screen_id, notes=WRITTEN_OFF_NOTE)

    def _screen_name(self) -> str:
        """Get the name of the current screen."""
        if self.current_screen_id and self.current_screen_id in self.graph.nodes:
            return self.graph.nodes[self.current_screen_id].name or self.current_screen_id[:8]
        return "unknown"

    def _save_checkpoint(self, force: bool = False) -> None:
        """Save current graph state to checkpoint file (incremental between snapshots)."""
        checkpoint_path = self.output_dir / "checkpoint.json"
        self.graph.checkpoint(checkpoint_path, force_snapshot=force)
