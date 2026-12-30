"""
AXe CLI-based device client for the explorer.
Uses AXe for EVERYTHING: accessibility tree, tap, type, swipe, screenshot.
NO idb dependency. Commands go to one long-lived ``axe serve`` per simulator
(see axe_serve); what does not fit it runs as a separate subprocess.

AXe (cameroncooke/axe) works with React Native on iOS 26 where idb/Appium fail.
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import time
import unicodedata
from dataclasses import dataclass

from explorer import timing, web_content
from explorer.axe_serve import AxeServe

logger = logging.getLogger("explorer.axe_client")


class SimulatorDownError(RuntimeError):
    """Raised when AXe / simctl reports the simulator is no longer
    booted. Separated from generic AXe failures (parse errors,
    accidental crashes inside describe-ui) so the worker can react
    differently — repeated transient AXe glitches are worth a retry,
    but a dead simulator means the run is dead too and we should
    fail it fast instead of looping ``describe-ui`` for 18 minutes
    (PER-107). The message string is interchangeable; the type is
    the signal."""


# PER-107: substrings in stderr that mean «the simulator is gone».
# Matched case-insensitively against the captured stderr — broad
# enough to catch both axe's variant («Device * is not booted») and
# simctl's variant («Unable to find a device with state: booted /
# Booted»). Kept narrow on purpose: a generic «failed» does NOT count
# as a dead simulator, only these explicit booted-state messages.
_SIMULATOR_DOWN_MARKERS: tuple[str, ...] = (
    "is not booted",
    "unable to find a device with state",
    "no devices are booted",
    "current state: shutdown",
)


def _is_simulator_down(stderr: str) -> bool:
    if not stderr:
        return False
    low = stderr.lower()
    return any(m in low for m in _SIMULATOR_DOWN_MARKERS)


# Preferred system-alert dismissal buttons in priority order: grant/confirm
# permission dialogs first so app workflows aren't degraded, then fallback
# dismiss buttons.
_PREFERRED_SYSTEM_DISMISS_LABELS: tuple[str, ...] = (
    "Allow",
    "Разрешить",
    "While using the app",
    "При использовании приложения",
    "Only this time",
    "Только в этот раз",
    "OK",
    "ОК",
    "Not Now",
    "Не сейчас",
    "Don’t Allow",
    "Don't Allow",
    "Don’t allow",
    "Don't allow",
    "Не разрешать",
    "Cancel",
    "Отмена",
    "Dismiss",
    "Close",
    "Закрыть",
    "Later",
    "Позже",
    "Skip",
    "Пропустить",
    "No Thanks",
    "Deny",
    "Отклонить",
)
_SYSTEM_DISMISS_SET: frozenset[str] = frozenset(_PREFERRED_SYSTEM_DISMISS_LABELS)
_SYSTEM_DISMISS_RANK: dict[str, int] = {
    lbl: idx for idx, lbl in enumerate(_PREFERRED_SYSTEM_DISMISS_LABELS)
}


async def dismiss_system_alert_once(controller, elements: list[dict]) -> bool:
    """Detect and dismiss a SpringBoard / OS transient system alert if one is active.

    Handles both:
      1. Standard iOS SpringBoard alerts exposed in ``SBTransientOverlayWindow`` /
         empty-label ``Application`` root with explicit buttons (``Allow`` /
         ``Don't Allow`` / ``Разрешить`` / ``OK``).
      2. iOS 27 AX-invisible SpringBoard alerts (e.g. ``You have changed the icon
         for “…”``), where ``SBTransientOverlayWindow`` is active over an
         empty-label ``Application`` root with ZERO button nodes in the AX tree
         and hardware Return is ignored — dismissed by tapping the single-action
         iOS alert ``OK`` button center ``(screen_w // 2, int(screen_h * 0.585))``.
    """
    if not elements:
        return False

    app_el = next(
        (
            e for e in elements
            if isinstance(e, dict) and (e.get("type") == "Application" or e.get("kind") == "Application")
        ),
        None,
    )
    root_lbl = ((app_el.get("label") or "") if app_el else "").strip()
    has_sb_overlay = any(
        isinstance(e, dict)
        and (e.get("test_id") == "SBTransientOverlayWindow" or e.get("id") == "SBTransientOverlayWindow")
        for e in elements
    )
    if root_lbl and not has_sb_overlay:
        return False

    buttons = [
        e for e in elements
        if isinstance(e, dict)
        and (e.get("label") or "").strip() in _SYSTEM_DISMISS_SET
        and isinstance(e.get("frame"), dict)
        and (e["frame"].get("width") or 0) > 0
        and (e["frame"].get("height") or 0) > 0
    ]
    tap_at_fn = getattr(controller, "tap_at", None)
    if buttons and callable(tap_at_fn):
        buttons.sort(key=lambda b: _SYSTEM_DISMISS_RANK.get((b.get("label") or "").strip(), 999))
        chosen = buttons[0]
        fr = chosen["frame"]
        cx = int(fr.get("x", 0) + fr.get("width", 0) / 2)
        cy = int(fr.get("y", 0) + fr.get("height", 0) / 2)
        logger.info("[system-alert] Dismissing OS alert button %r at (%d, %d)", chosen.get("label"), cx, cy)
        await tap_at_fn(cx, cy)
        return True

    if (has_sb_overlay or root_lbl == "") and callable(tap_at_fn):
        app_fr = (app_el.get("frame") if app_el else None) or {}
        sw = int(getattr(controller, "_width", 0) or app_fr.get("width") or 402)
        sh = int(getattr(controller, "_height", 0) or app_fr.get("height") or 874)
        if has_sb_overlay:
            cx, cy = sw // 2, int(round(sh * 0.585))
            logger.info(
                "[system-alert] SBTransientOverlayWindow without AX buttons; tapping OK center (%d, %d)",
                cx, cy,
            )
            await tap_at_fn(cx, cy)
            return True
        if hasattr(controller, "press_return"):
            logger.info("[system-alert] Empty-root OS alert without buttons; pressing Return")
            await controller.press_return()
            return True

    return False


# On iOS 27, AXe reports the system keyboard as plain Group/Button nodes
# in separate top-level windows of the Application — there is no
# ``Keyboard`` type any more, so the analyzer's KEYBOARD_TYPES filter and
# ``wait_for_keyboard`` silently stopped working. Testbed run baseline-1
# tapped keys («q», «Passwords», «dictation») as app buttons, and the
# keyboard showing/hiding forked the login screen into 5 nodes.
# A top-level window containing one of these ids is the keyboard.
_KEYBOARD_WINDOW_IDS = frozenset({"SystemInputAssistantView", "inputView"})

# Type given to every element inside a keyboard window. It is part of
# KEYBOARD_TYPES, so the analyzer and the screen fingerprint skip it.
_KEYBOARD_ELEMENT_TYPE = "KeyboardKey"


def _contains_id(node: dict, ids: frozenset[str]) -> bool:
    if node.get("AXUniqueId") in ids:
        return True
    return any(
        _contains_id(child, ids)
        for child in node.get("children", [])
        if isinstance(child, dict)
    )


# PER-902: a field with predictions off (Wikipedia's Find in page) brings
# up a keyboard window with neither id above; testbed run wikipedia-6
# tapped «q»…«m», «shift», «return» lying below the screen as app
# buttons. The key layout itself is marked wherever it sits: UIKit names
# it, and lays zero-size «Padding-Left» / «Padding-Right» keys around
# each row. Only the layout is taken, not its window, so an input
# accessory bar (the Find field and its buttons) stays an action.
_KEYBOARD_LAYOUT_IDS = frozenset({"UIKeyboardLayoutStar Preview"})
_KEYBOARD_PADDING_LABELS = frozenset({"Padding-Left", "Padding-Right"})


def _is_keyboard_padding(node: dict) -> bool:
    if (node.get("AXLabel") or node.get("AXUniqueId")) not in _KEYBOARD_PADDING_LABELS:
        return False
    frame = node.get("frame") or {}
    return not frame.get("width") and not frame.get("height")


def _is_keyboard_layout(node: dict) -> bool:
    if node.get("AXUniqueId") in _KEYBOARD_LAYOUT_IDS:
        return True
    return any(
        isinstance(child, dict) and _is_keyboard_padding(child)
        for child in node.get("children", [])
    )


# On iOS 27, AXe reports UITableView / SwiftUI List rows as plain
# ``Group`` children of a ``ScrollArea`` — no ``Cell`` type — and the
# analyzer skips every Group, so testbed run 2 saw no account rows to
# tap. A ScrollArea child Group holding text and no controls of its own
# is a tappable row. Rows with their own buttons (NavigationLink rows,
# rows with switches) stay as they are: those controls are the actions.
_ROW_CONTROL_TYPES = frozenset({"Button", "TextField", "Switch", "Link", "Slider"})
# Disclosure indicator UIKit puts inside a row; decoration, not a control.
_ROW_ACCESSORY_LABELS = frozenset({"chevron"})


# Modal presentation on iOS 27: the app window holds the presenting
# screen and, as a LATER sibling container, the modal on top — a SwiftUI
# sheet, or a ``Sheet`` element for alerts. The AX tree still lists the
# controls underneath; testbed run 4 tapped those three times under the
# «Удалить аккаунт?» alert, got no change, and gave up before trying
# «Отмена»/«Удалить». Only the topmost container's controls are actions.
_MODAL_CONTROL_TYPES = frozenset({
    "Button", "TextField", "SecureTextField", "Switch", "CheckBox", "Link",
})


def _obscured_children(window: dict) -> set[int]:
    """Indices of the window's child containers covered by a later one."""
    children = window.get("children", [])
    with_controls = [
        i for i, child in enumerate(children)
        if isinstance(child, dict) and any(
            d.get("type") in _MODAL_CONTROL_TYPES for d in _descendants(child)
        )
    ]
    return set(with_controls[:-1])


def _reading_order(element: dict) -> tuple[float, float]:
    frame = element.get("frame") or {}
    return frame.get("y", 0), frame.get("x", 0)


def _descendants(node: dict):
    for child in node.get("children", []):
        if isinstance(child, dict):
            yield child
            yield from _descendants(child)


def _is_accessory(node: dict) -> bool:
    return node.get("type") == "Button" and node.get("AXLabel") in _ROW_ACCESSORY_LABELS


def _has_one_accessory(node: dict) -> bool:
    return sum(_is_accessory(d) for d in _descendants(node)) == 1


def _row_label(node: dict) -> str | None:
    """Label for a list row: None if ``node`` is not a tappable row,
    else its own label or the first text inside it."""
    if node.get("type") != "Group":
        return None
    texts = []
    for d in _descendants(node):
        if d.get("type") in _ROW_CONTROL_TYPES and not _is_accessory(d):
            return None
        if d.get("type") == "StaticText" and d.get("AXLabel"):
            texts.append(d["AXLabel"])
    if not texts:
        return None
    return node.get("AXLabel") or texts[0]


# PER-111 v2: a short, alphanumeric slug used inside synthetic
# element ids when AXUniqueId is missing. We transliterate Cyrillic
# (Готово → gotovo) so the generated id stays purely ASCII — keeps
# the LLM's response_format enum compact and predictable. Trim hard
# at 24 chars to bound the per-element enum entry size.
_SLUG_TRIM_LEN = 24
_SLUG_INVALID_RE = re.compile(r"[^a-z0-9]+")

# unicodedata.normalize("NFKD") strips Latin diacritics but not
# Cyrillic, so we explicitly transliterate the Russian alphabet —
# every screen we run goal-nodes against is bilingual (Russian app
# UI + English worker logs), and a slug like "" for the Готово
# button is useless. Lowercase only; the slug pipeline downstream
# already lower-cases the input.
_CYRILLIC_TRANSLIT: dict[str, str] = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d",
    "е": "e", "ё": "yo", "ж": "zh", "з": "z", "и": "i",
    "й": "y", "к": "k", "л": "l", "м": "m", "н": "n",
    "о": "o", "п": "p", "р": "r", "с": "s", "т": "t",
    "у": "u", "ф": "f", "х": "h", "ц": "ts", "ч": "ch",
    "ш": "sh", "щ": "sch", "ъ": "", "ы": "y", "ь": "",
    "э": "e", "ю": "yu", "я": "ya",
}


def _slug(text: str) -> str:
    """Lower-case ASCII-only slug for use inside synthetic ids."""
    if not text:
        return ""
    lowered = text.lower()
    transliterated = "".join(_CYRILLIC_TRANSLIT.get(c, c) for c in lowered)
    normalized = unicodedata.normalize("NFKD", transliterated)
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
    s = _SLUG_INVALID_RE.sub("_", ascii_text).strip("_")
    return s[:_SLUG_TRIM_LEN] if len(s) > _SLUG_TRIM_LEN else s


def _disambiguate_element_ids(elements: list[dict]) -> None:
    """Ensure every element in a flattened UI snapshot has a unique ``id``.

    Unique developer IDs (count == 1) remain untouched; shared template
    identifiers (e.g. ``GenericWrapper_DataView``, ``dataContent``, ``title``)
    are disambiguated with ``_<slug(label)>_<y>`` or ``_<x>_<y>``.
    """
    counts: dict[str, int] = {}
    for el in elements:
        frame = el.get("frame") or {}
        try:
            fx = int(frame.get("x", 0) or 0)
            fy = int(frame.get("y", 0) or 0)
        except (TypeError, ValueError):
            fx, fy = 0, 0
        kind = str(el.get("kind") or el.get("type") or "Element")
        el.setdefault("kind", kind)
        raw_id = str(el.get("id") or "").strip()
        if not raw_id:
            tid = str(el.get("test_id") or "").strip()
            lbl = str(el.get("label") or "").strip()
            if tid:
                raw_id = tid
            elif lbl:
                raw_id = f"{kind}_{_slug(lbl)}_{fy}"
            else:
                raw_id = f"{kind}_{fx}_{fy}"
            el["id"] = raw_id
        counts[raw_id] = counts.get(raw_id, 0) + 1

    used: set[str] = {rid for rid, cnt in counts.items() if cnt == 1}
    for el in elements:
        rid = str(el.get("id") or "")
        if counts.get(rid, 0) <= 1:
            continue
        frame = el.get("frame") or {}
        try:
            fx = int(frame.get("x", 0) or 0)
            fy = int(frame.get("y", 0) or 0)
        except (TypeError, ValueError):
            fx, fy = 0, 0
        lbl_slug = _slug(str(el.get("label") or ""))
        suffix = f"_{lbl_slug}_{fy}" if lbl_slug else f"_{fx}_{fy}"
        candidate = rid if rid.endswith(suffix) else f"{rid}{suffix}"
        if candidate in used:
            n = 2
            while f"{candidate}_{n}" in used:
                n += 1
            candidate = f"{candidate}_{n}"
        used.add(candidate)
        el["id"] = candidate


_COUNTDOWN_TIMER_RE = re.compile(r"\b\d{1,2}:\d{2}\b")


def screen_fingerprint(elements: list[dict]) -> str:
    """Stable SHA256 hash of an accessibility-tree snapshot.

    PER-127: used by ``_wait_for_screen_stable`` to detect when two
    consecutive snapshots describe the same screen. The hash covers
    the bits that change between screens (kind/label + position) and
    deliberately ignores volatile ones (focus state, AXValue —
    text-field contents change as the user types but the screen is
    still "the same screen", and MM:SS countdown timers on OTP screens).

    Elements are projected to ``(kind, label, x, y, w, h)`` tuples,
    sorted to make the result independent of AXe's traversal order,
    joined into one string, and hashed.
    """
    parts: list[str] = []
    for el in elements or []:
        if not isinstance(el, dict):
            continue
        kind = (el.get("kind") or el.get("type") or "") or ""
        raw_label = (el.get("label") or "") or ""
        label = _COUNTDOWN_TIMER_RE.sub("<MM:SS>", raw_label)
        frame = el.get("frame") or {}
        try:
            x = int(frame.get("x", 0) or 0)
            y = int(frame.get("y", 0) or 0)
            w = int(frame.get("width", 0) or 0)
            h = int(frame.get("height", 0) or 0)
        except (TypeError, ValueError):
            x, y, w, h = 0, 0, 0, 0
        parts.append(f"{kind}|{label}|{x}|{y}|{w}|{h}")
    # Sort so two snapshots with the same elements in different AXe
    # traversal order still match. SHA256 is overkill for what is
    # effectively a screen equality test, but it's the same primitive
    # we use elsewhere (PER-85 screen-match) and the cost is trivial
    # compared to the AXe describe-ui call we just made.
    parts.sort()
    blob = "\n".join(parts).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def screen_fingerprint_structural(elements: list[dict]) -> str:
    """PER-161: label-free structural fingerprint of a screen.

    Like :func:`screen_fingerprint` but drops every text label from
    the projection — keeps only kind + frame. Two screens that
    differ ONLY in labels (e.g. balance card showing
    «100 000 ₽» vs «200 000 ₽», a list of transactions with rolling
    timestamps, an inbox with new message counts) hash to the same
    structural id.

    Why a second function instead of always-strip in the original:

    * ``screen_fingerprint`` is the right "did the screen change"
      signal for the in-step `wait` / `OK-but-no-change` markers —
      we WANT it to notice that a counter ticked.
    * ``screen_fingerprint_structural`` is the right "is this the
      same logical screen" signal for visited_actions / plateau
      tracking — we don't want every counter-tick to look like a
      new screen and reset the agent's memory of what it's tried.

    Both stay stable across AXe traversal order (sorted) and across
    AXValue changes (already ignored).
    """
    parts: list[str] = []
    for el in elements or []:
        if not isinstance(el, dict):
            continue
        kind = (el.get("kind") or el.get("type") or "") or ""
        frame = el.get("frame") or {}
        try:
            x = int(frame.get("x", 0) or 0)
            y = int(frame.get("y", 0) or 0)
            w = int(frame.get("width", 0) or 0)
            h = int(frame.get("height", 0) or 0)
        except (TypeError, ValueError):
            x, y, w, h = 0, 0, 0, 0
        parts.append(f"{kind}|{x}|{y}|{w}|{h}")
    parts.sort()
    blob = "\n".join(parts).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def has_loading_indicator(
    elements: list[dict], keywords: list[str] | None,
) -> bool:
    """True when any element's label or value contains one of the
    workspace-configured loading keywords (case-insensitive).

    Empty ``keywords`` list disables the check entirely — the screen
    is considered loaded as long as the fingerprint has converged.
    """
    if not keywords:
        return False
    needles = [k.lower() for k in keywords if k]
    if not needles:
        return False
    for el in elements or []:
        if not isinstance(el, dict):
            continue
        haystacks = (
            (el.get("label") or "").lower(),
            (el.get("value") or "").lower(),
        )
        for h in haystacks:
            if not h:
                continue
            for n in needles:
                if n in h:
                    return True
    return False


def _resolve_axe_binary() -> str | None:
    """Locate the AXe CLI binary.

    Lookup order (first hit wins):
      1. ``TA_AXE_BIN`` environment variable — explicit override, lets
         a user point at a custom build or installed-elsewhere copy.
      2. ``shutil.which("axe")`` — the system PATH. Works on Intel
         Macs (``/usr/local/bin/axe``), Apple Silicon Macs
         (``/opt/homebrew/bin/axe``), and Linux installs alike.

    Returns ``None`` when neither is set. Callers that actually invoke
    AXe must check and fail with a clear error — no silent hardcoded
    platform default. To install on macOS: ``brew install
    cameroncooke/axe/axe``; on Linux build from source and add to PATH.
    """
    explicit = os.environ.get("TA_AXE_BIN")
    if explicit:
        return explicit
    return shutil.which("axe")


AXE = _resolve_axe_binary()
if AXE is None:
    # Don't fail at import — modules that only need types from this
    # file (e.g. tests, linting) shouldn't blow up. Log loudly so a
    # worker-mode startup notices, then let the first subprocess call
    # raise a real FileNotFoundError with the missing-binary path.
    logger.warning(
        "AXe CLI not found. Set TA_AXE_BIN or install axe on PATH "
        "(brew install cameroncooke/axe/axe). Subprocess calls will "
        "fail until one of these is in place."
    )


# PER-891: on Xcode 27, AXe 1.8.0 sends a tap before the simulator's
# dtuhidd has activated its touch service, and the event is silently
# dropped (cameroncooke/AXe#71). AXe waits this long before the first
# event; 600 ms was the smallest value that made taps land 4/4 on
# iOS 27.2 (300 ms: 0/4). Drop once AXe ships the upstream idb fix.
_AXE_HID_STABILIZATION_MS = "600"


# Verified text entry (see AXeExplorerClient.set_text_in_field).
_TYPE_ATTEMPTS = 3
# What the iOS keyboard does to typed text on its own: smart quotes,
# smart dashes, the ellipsis. Autocapitalisation is undone by casefold.
_KEYBOARD_EDITS = (
    ("\u2018", "'"), ("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"'),
    ("\u2014", "--"), ("\u2013", "-"), ("\u2026", "..."),
)


def _as_typed(text: str) -> str:
    """``text`` with the keyboard's own edits undone, for comparing a
    field's value with what was typed into it (wikipedia-5: «test query»
    read back as «Test query», «' OR 1=1 --» as «‘ OR 1=1 —»)."""
    for shown, typed in _KEYBOARD_EDITS:
        text = text.replace(shown, typed)
    return text.casefold()


# Extra wait after the keyboard is up: when moving between fields the
# keyboard is already visible, but focus has not moved yet.
_FOCUS_SETTLE_S = 0.05
# Scrolling elements into view (see AXeExplorerClient.scroll_into_view).
# Margins keep taps off the navigation bar and the tab bar; ``axe drag``
# rests the finger briefly at both ends so UIKit scroll views stop cleanly
# without momentum fling even at 0.20–0.26 s duration.
_SCROLL_TOP_MARGIN = 120
_SCROLL_BOTTOM_MARGIN = 110
_SCROLL_BOTTOM_MARGIN_NO_TAB_BAR = 40
_MAX_SCROLL_SWIPES = 14
# Horizontal drags keep this far from the edges: an edge swipe means «back».
_CAROUSEL_EDGE_PT = 40
_CAROUSEL_SWIPE_DURATION_S = "0.28"
_DRAG_STEPS = "20"
_DRAG_HOLD_S = "0.01"
# After a drag/swipe the target is read until two reads agree (see _read_until_still).
_SWIPE_STILL_POLL_S = 0.10
_SWIPE_STILL_MAX_S = 1.0
_SCROLL_SWIPE_DURATION_S = "0.22"
_SCROLL_SETTLE_S = 0.15
_MIN_SCROLL_SWIPE_PT = 60
# A swipe that moves the element less than this hit the end of the content.
_SCROLL_NO_MOVE_PT = 4
_TAB_BAR_TYPES = frozenset({"RadioButton", "Tab"})

# Navigation-bar back buttons (see AXeExplorerClient.go_back): UIKit and
# SwiftUI use the BackButton id with the previous screen's title as label.
_BACK_IDS = frozenset({"BackButton", "backButton"})
_BACK_LABELS = frozenset({"Назад", "Back"})
_BACK_BUTTON_MAX_Y = 200

# Verified switch taps (see AXeExplorerClient.tap_switch). A permission
# prompt can take ~1 s to replace the app in the AX tree.
_SWITCH_ATTEMPTS = 3
_SWITCH_SETTLE_S = 0.28
# USB HID usage ids for ``axe key`` / ``axe key-combo``.
_HID_LEFT_GUI = "227"
_HID_KEY_A = "4"
_HID_KEY_BACKSPACE = "42"
_HID_KEY_RETURN = "40"


# Simulator degradation over long runs (testbed runs 1–3): every axe
# input command opens a fresh HID connection to the simulator's dtuhidd.
# dtuhidd cancels each connection's virtual services but keeps notifying
# later connections about them — the «No matching virtual service» noise
# per connection grew linearly (27 → 717 lines in 11 min), and after
# ~200 connections taps were dropped and describe-ui timed out until the
# simulator was rebooted. Restarting only dtuhidd resets this (732 → 0
# lines per tap) and keeps the app running on the same screen, so do it
# every _DTUHIDD_RESTART_EVERY input commands.
_HID_SUBCOMMANDS = frozenset({
    "tap", "type", "swipe", "drag", "button", "key", "key-sequence",
    "key-combo", "touch", "gesture", "slider", "batch",
})
# simctl commands that change what is on screen. A screenshot does not:
# forgetting web pages on it made the cache useless (testbed run 27, 360
# point queries in 42 steps).
_SIMCTL_SCREEN_CHANGES = frozenset({"launch", "terminate", "openurl", "install", "uninstall"})


def _changes_screen(args: list[str]) -> bool:
    if args and args[0] == AXE:
        return len(args) > 1 and args[1] in _HID_SUBCOMMANDS
    return len(args) > 2 and args[1] == "simctl" and args[2] in _SIMCTL_SCREEN_CHANGES


# Counts inputs and relaunches; a tree read in the same epoch, a moment ago,
# is still the screen (see get_ui_elements). Per-UDID epochs keep parallel
# multi-simulator runs from invalidating each other's cached AX trees.
_screen_epoch = 0
_screen_epochs: dict[str, int] = {}


def _extract_udid(args: list[str]) -> str:
    if "--udid" in args:
        idx = args.index("--udid")
        if idx + 1 < len(args):
            return args[idx + 1]
    if len(args) > 3 and args[1] == "simctl" and args[2] in _SIMCTL_SCREEN_CHANGES:
        return args[3]
    return ""
# How long such a read stays usable. The screen can still change on its own
# (loading, animations), so only operations that start right after a read
# reuse it: back, scrolling to an element, reading a switch.
TREE_REUSE_S = 3.0

_DTUHIDD_RESTART_EVERY = 80
_DTUHIDD_LABEL = "system/com.apple.coredevice.dtuhidd"
_hid_connections: dict[str, int] = {}


async def _note_hid_connection(args: list[str], restart_serve: bool = True) -> None:
    try:
        udid = args[args.index("--udid") + 1]
    except (ValueError, IndexError):
        return
    count = _hid_connections.get(udid, 0) + 1
    _hid_connections[udid] = count
    if count % _DTUHIDD_RESTART_EVERY:
        return
    server = _servers.get(udid)
    if restart_serve and server is not None:
        # Its HID connection does not survive the dtuhidd restart.
        await server.restart()
    logger.info("Restarting dtuhidd on %s after %d input commands", udid, count)
    proc = await asyncio.create_subprocess_exec(
        "xcrun", "simctl", "spawn", udid, "launchctl", "kickstart", "-k", _DTUHIDD_LABEL,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        await asyncio.wait_for(proc.wait(), timeout=15)
    except asyncio.TimeoutError:
        proc.kill()
        logger.warning("dtuhidd restart timed out on %s", udid)
        return
    await asyncio.sleep(2.0)


# PER-904: TA_AXE_SERVE=0 sends every command as its own process again.
SERVE_ENABLED = os.environ.get("TA_AXE_SERVE", "1") != "0"
# A healthy describe-ui takes ~0.3 s on axe serve (~0.8 s cold); waiting 15 s
# on a hung WebView cost 35 × 15 s = 8.75 min on step 291 of Wikipedia run 15.
DESCRIBE_UI_TIMEOUT_S = 4.5
# udid -> the run's axe serve (registered by AXeExplorerClient.connect).
_servers: dict[str, AxeServe] = {}


def _server_for(args: list[str]) -> AxeServe | None:
    if not _servers or not args or args[0] != AXE or "--udid" not in args:
        return None
    i = args.index("--udid")
    server = _servers.get(args[i + 1]) if i + 1 < len(args) else None
    return server if server is not None and server.eligible(args) else None


async def _run(args: list[str], timeout: float = 15) -> tuple[int, str, str]:
    """Run a subprocess with timeout. Returns (returncode, stdout, stderr).

    Fails fast with a clear error if AXe was never resolved at import
    time — beats letting create_subprocess_exec raise an obscure
    NoneType error deep in asyncio.
    """
    if not args or args[0] is None:
        raise RuntimeError(
            "AXe CLI binary not configured. Set TA_AXE_BIN or install "
            "'axe' on PATH (brew install cameroncooke/axe/axe). "
            "Worker cannot drive iOS Simulator without it."
        )
    server = _server_for(args)
    env = None
    if args[0] == AXE and server is None:
        env = _axe_env()
        if len(args) > 1 and args[1] in _HID_SUBCOMMANDS:
            await _note_hid_connection(args)
    if _changes_screen(args):
        global _screen_epoch
        _screen_epoch += 1
        target_udid = _extract_udid(args)
        if target_udid:
            _screen_epochs[target_udid] = _screen_epochs.get(target_udid, 0) + 1
        web_content.forget(target_udid)  # input or a relaunch may change any page
    started = time.monotonic()
    if server is not None:
        result = await server.run(args, timeout)
        if result is not None:
            timing.record(timing.command_key(args) + " (serve)", time.monotonic() - started)
            return result
        # Not handed over: run it as its own process.
        env = _axe_env()
        if len(args) > 1 and args[1] in _HID_SUBCOMMANDS:
            await _note_hid_connection(args)
        started = time.monotonic()
    proc = await asyncio.create_subprocess_exec(
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        return proc.returncode, stdout.decode(), stderr.decode()
    except asyncio.TimeoutError:
        proc.kill()
        return -1, "", "TIMEOUT"
    finally:
        timing.record(timing.command_key(args), time.monotonic() - started)


def _axe_env() -> dict:
    env = dict(os.environ)
    env.setdefault("AXE_HID_STABILIZATION_MS", _AXE_HID_STABILIZATION_MS)
    return env


async def start_serve(udid: str) -> AxeServe | None:
    """Register the run's ``axe serve`` for ``udid``; it starts with the
    first command. None when disabled or AXe is missing."""
    if not SERVE_ENABLED or AXE is None or not udid:
        return None
    old = _servers.pop(udid, None)
    if old is not None:
        await old.close()

    async def counted() -> None:
        # One start is one HID connection for the whole process.
        await _note_hid_connection(["serve", "--udid", udid], restart_serve=False)

    serve_env = _axe_env()
    # A persistent ``axe serve`` keeps one open HID session across commands, so
    # subsequent key/type/tap actions do not need the 600ms cold-subprocess delay.
    serve_env["AXE_HID_STABILIZATION_MS"] = os.environ.get("TA_AXE_SERVE_HID_MS", "25")
    server = AxeServe(AXE, udid, env=serve_env, on_spawn=counted)
    _servers[udid] = server
    return server


async def stop_serve(udid: str) -> None:
    server = _servers.pop(udid, None)
    if server is not None:
        await server.close()


@dataclass
class TapResult:
    error: str | None = None


def _encode_screenshot_sync(
    path: str, width: int, height: int, max_dim: int | None,
) -> tuple[str, bytes]:
    """Decode, resize, and encode PNG + mirror JPEG in a worker thread."""
    from io import BytesIO
    from PIL import Image

    with Image.open(path) as src:
        img = src.convert("RGB") if src.mode != "RGB" else src.copy()
    if max_dim is None:
        if width > 0 and height > 0:
            img = img.resize((width, height), Image.BILINEAR)
    else:
        longest = max(img.width, img.height)
        if longest > max_dim:
            scale = max_dim / float(longest)
            new_w = int(round(img.width * scale))
            new_h = int(round(img.height * scale))
            img = img.resize((new_w, new_h), Image.BILINEAR)
    jbuf = BytesIO()
    img.save(jbuf, format="JPEG", quality=72)
    buf = BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    return base64.b64encode(buf.getvalue()).decode("utf-8"), jbuf.getvalue()


class AXeExplorerClient:
    """Pure AXe device client. No idb, no gRPC, no hangs.
    For React Native dev builds, uses Metro CDP for reliable text input."""

    def __init__(self):
        self._udid = ""
        self._width = 0
        self._height = 0
        self._cdp = None  # CDPTextInput, lazy-initialized
        self._cdp_available = False
        # Map element_uid -> test_id, used to translate clicks to CDP text input
        self._last_focused_test_id: str | None = None
        self._last_focused_label: str | None = None
        # Whether the last tree read showed an unobscured tab bar (see
        # _bottom_margin). Assume one until the first read.
        self._tab_bar_visible = True
        # The last scroll_into_view hit the end of the content going down.
        self.scroll_stuck = False
        self.last_back_was_edge_swipe = False
        self.last_back_element: tuple[str | None, str | None, dict] | None = None
        # Probe empty scroll views for web content (see web_content).
        self.scan_web_content = True
        # (epoch, time, elements, complete) of the last tree read; see get_ui_elements.
        self._last_read: tuple | None = None
        self._last_web_snap: tuple[int, float, tuple | None] | None = None
        # True when the most recent raw AX tree contained mid-transition
        # UINavigationController / NavigationStack pages displaced horizontally
        # outside the screen bounds (e.g. x <= -20 push parallax or x >= width pop).
        self._transition_in_flight: bool = False

    async def connect(self, udid: str) -> None:
        self._udid = udid
        # Get screen size from screenshot. Take it via a per-run
        # temp file rather than a shared /tmp path — two workers on
        # the same machine would otherwise race for /tmp/_axe_init.png
        # and one would read the other's bytes (audit PER-104 #10).
        import tempfile
        with tempfile.NamedTemporaryFile(
            prefix="axe_init_", suffix=".png", delete=False
        ) as tf:
            screenshot_path = tf.name
        try:
            code, _, _ = await _run([
                "xcrun", "simctl", "io", udid, "screenshot", screenshot_path,
            ])
            if code != 0:
                raise RuntimeError("Cannot take screenshot — is simulator booted?")

            from PIL import Image
            img = Image.open(screenshot_path)
            # Derive the per-pixel scale from simctl rather than
            # assuming 3x. iPhone 16/17 Pro use 3x; iPad and older
            # phones use 2x. ``simctl device-info`` exposes the
            # logical point size; ratio = pixel / point.
            point_w, point_h = await self._device_logical_size(udid)
            if point_w and point_h:
                scale_x = img.width / point_w
                scale_y = img.height / point_h
                # Round to nearest 0.5 — real scales are always 2.0,
                # 2.5 or 3.0. Drift from PNG compression / orientation
                # noise should not change the divisor.
                self._scale = round(((scale_x + scale_y) / 2) * 2) / 2
            else:
                # device-info unavailable (older simctl?) — fall back
                # to scanning common scales and picking the one that
                # makes width round to an integer.
                self._scale = 3.0 if img.width % 3 == 0 else (
                    2.0 if img.width % 2 == 0 else 1.0
                )
            self._width = int(img.width / self._scale)
            self._height = int(img.height / self._scale)
            logger.info(
                f"Connected: {self._width}x{self._height} pts @ {self._scale}x, "
                f"UDID: {udid}"
            )
        finally:
            try:
                import os
                os.unlink(screenshot_path)
            except OSError:
                pass

        # Try to connect to Metro CDP (for React Native text input)
        try:
            from explorer.cdp_text_input import CDPTextInput
            self._cdp = CDPTextInput()
            if await self._cdp.is_available():
                connected = await self._cdp.connect()
                if connected:
                    self._cdp_available = True
                    logger.info("CDP text input ready (Metro debugger connected)")
                else:
                    logger.info("Metro found but CDP connect failed")
            else:
                logger.info("Metro debugger not running, will use AXe HID for text input")
        except Exception as e:
            logger.debug(f"CDP setup skipped: {e}")

        await start_serve(udid)

    async def disconnect(self) -> None:
        await stop_serve(self._udid)
        if self._cdp:
            await self._cdp.disconnect()
            self._cdp = None

    async def tap_at(self, x: int, y: int) -> TapResult:
        code, out, err = await _run([
            AXE, "tap", "-x", str(x), "-y", str(y), "--tap-style", "simulator", "--udid", self._udid
        ])
        if code != 0:
            return TapResult(error=err.strip()[:200])
        return TapResult()

    async def tap_by_id(self, test_id: str) -> TapResult:
        """Tap element by testID (AXUniqueId) — AXe finds it automatically."""
        code, out, err = await _run([
            AXE, "tap", "--id", test_id, "--udid", self._udid
        ])
        if code != 0:
            return TapResult(error=err.strip()[:200])
        self._last_focused_test_id = test_id
        return TapResult()

    async def tap_switch(self, test_id: str) -> TapResult:
        """Flip a switch and verify it flipped.

        Switches ignore coordinate taps; ``axe tap --id`` reaches them with
        a physical touch, but that touch is sometimes silently dropped
        (testbed run 7: «success», toggle unchanged, no permission
        prompt). Read the value back; the switch counts as flipped when
        its value changed or it left the tree (a system prompt took
        over). Retry with a post-touch delay, which landed 100% in the
        tap-style measurements.
        """
        before = await self._switch_value(test_id)
        for attempt in range(1, _SWITCH_ATTEMPTS + 1):
            args = [AXE, "tap", "--id", test_id, "--udid", self._udid]
            if attempt > 1:
                args[2:2] = ["--tap-style", "physical", "--post-delay", "0.5"]
            code, _, err = await _run(args)
            if code != 0:
                return TapResult(error=err.strip()[:200])
            await asyncio.sleep(_SWITCH_SETTLE_S)
            after = await self._switch_value(test_id)
            if after != before:
                return TapResult()
            logger.warning(
                "tap_switch: %r did not flip (attempt %d/%d)",
                test_id, attempt, _SWITCH_ATTEMPTS,
            )
        return TapResult(error=f"switch {test_id!r} did not flip")

    async def _switch_value(self, test_id: str) -> str | None:
        """Current value of the switch, or None when it is not in the tree."""
        for el in await self.get_ui_elements(reuse=True):
            if el.get("test_id") == test_id:
                return el.get("value")
        return None

    async def tap_by_label(self, label: str, element_type: str | None = None) -> TapResult:
        """Tap element by accessibility label."""
        args = [AXE, "tap", "--label", label, "--udid", self._udid]
        if element_type:
            args.extend(["--element-type", element_type])
        code, out, err = await _run(args)
        if code != 0:
            return TapResult(error=err.strip()[:200])
        return TapResult()

    async def type_text(self, text: str) -> bool:
        """Type text via CDP (RN dev) or AXe HID (fallback).

        Used by the older ``input`` dispatch path and by free-form
        ``enter_text`` action. The CDP shortcut writes the value
        directly into the React tree — fast but **bypasses native
        keyboard events** (no onChange). For tests that need to
        validate the real user keyboard path use
        :meth:`type_text_via_hid` instead (see PER-160).
        """
        # Try CDP first if we know what field is focused
        if self._cdp_available and self._cdp:
            if self._last_focused_test_id:
                ok = await self._cdp.set_text_by_test_id(
                    self._last_focused_test_id, text
                )
                if ok:
                    logger.debug(f"Text set via CDP testID={self._last_focused_test_id}")
                    return True
            if self._last_focused_label:
                ok = await self._cdp.set_text_by_label(
                    self._last_focused_label, text
                )
                if ok:
                    logger.debug(f"Text set via CDP label={self._last_focused_label}")
                    return True

        # Fallback: AXe HID type (limited charset, no React state update)
        code, out, err = await _run([
            AXE, "type", text, "--udid", self._udid
        ], timeout=30)
        if code != 0:
            logger.warning(f"type_text failed: {err[:100]}")
            return False
        return True

    async def type_text_via_hid(self, text: str) -> bool:
        """PER-160: keyboard-typing path that never touches CDP.

        Always goes through AXe HID ``type`` — same hardware keyboard
        events a real user keystroke produces. Triggers React
        ``onChange``/``onInput`` and any native ``UITextField``
        delegate callbacks. Use this whenever the test needs to
        validate the **user-visible** keyboard path: ``input`` action
        defaults here so the agent finds keyboard-specific bugs
        (overlay covering field, broken handler, missing IME) that
        CDP-injection silently hides.
        """
        if not text:
            return True
        code, _, err = await _run(
            [AXE, "type", text, "--udid", self._udid], timeout=30
        )
        if code != 0:
            logger.warning("type_text_via_hid failed: %s", err[:120])
            return False
        return True

    async def wait_for_keyboard(self, timeout_ms: int = 2000) -> bool:
        """PER-160: poll the AX-tree until an on-screen keyboard appears.

        Returns True as soon as any element with ``type`` containing
        ``Keyboard`` shows up. False on timeout. Used right after
        tapping an input field to make sure the OS keyboard is up
        before we start sending HID keystrokes — otherwise the first
        few characters land on whatever was focused before.
        """
        import time as _time
        deadline = _time.monotonic() + (timeout_ms / 1000.0)
        poll_ms = 100
        while _time.monotonic() < deadline:
            # The keyboard is native: no need to probe web pages here.
            elems = await self.get_ui_elements(web=False)
            for el in elems:
                kind = (el.get("type") or el.get("kind") or "")
                if "Keyboard" in kind:
                    return True
            await asyncio.sleep(poll_ms / 1000.0)
        return False

    async def tap_field_and_type_via_keyboard(
        self,
        test_id: str | None,
        label: str | None,
        text: str,
        wait_keyboard_ms: int = 5000,
        frame: dict | None = None,
        current_value: str | None = None,
        is_web: bool = False,
    ) -> tuple[bool, str | None]:
        """PER-160: high-level «как живой пользователь» input.

        1. If ``current_value`` already equals ``text``, fold keyboard and
           return immediately so fields are never duplicated.
        2. Tap the input field (by test_id, else by exact resolved frame,
           else by label) so iOS focuses it and brings up the keyboard.
        3. Clear any stale characters via Backspace if ``current_value``
           was non-empty, then type ``text`` via AXe HID (paced per digit
           for narrow/WebView multi-cell OTP inputs) and press Return on
           standard single-line text fields.
        """
        cur_clean = (current_value or "").strip()
        lbl_clean = (label or "").strip()
        _zero_defaults = {"+7", "0", "0 ₽", "0\u2009₽", "0\u00a0₽", "0,00 ₽", "0,00\u2009₽"}
        if cur_clean and cur_clean not in _zero_defaults and cur_clean == (text or "").strip():
            logger.info(
                "[keyboard] field %r already holds target value (%d chars); dismissing keyboard",
                test_id or label,
                len(text),
            )
            await self.dismiss_keyboard_if_covering()
            return True, None

        logger.info(
            "[keyboard] tap_field_and_type_via_keyboard test_id=%r label=%r has_frame=%s is_web=%s text_len=%d",
            test_id, label, bool(frame), is_web, len(text),
        )
        if test_id:
            tap = await self.tap_by_id(test_id)
        elif (
            isinstance(frame, dict)
            and (frame.get("width") or 0) > 0
            and (frame.get("height") or 0) > 0
        ):
            cx = int(frame.get("x", 0) + frame.get("width", 0) / 2)
            cy = int(frame.get("y", 0) + frame.get("height", 0) / 2)
            tap = await self.tap_at(cx, cy)
        elif label:
            tap = await self.tap_by_label(label)
        else:
            return False, "no test_id, frame, or label to tap"
        if not getattr(tap, "ok", True):
            logger.warning(
                "[keyboard] tap failed: %s",
                getattr(tap, "error", None) or "unknown",
            )
            return False, f"tap failed: {getattr(tap, 'error', None) or 'unknown'}"
        if test_id:
            self._last_focused_test_id = test_id
        if label:
            self._last_focused_label = label
        ready = await self.wait_for_keyboard(wait_keyboard_ms)
        if not ready:
            logger.info(
                "[keyboard] no explicit Keyboard element in AX-tree after "
                "%d ms — typing anyway with 500ms animation buffer",
                wait_keyboard_ms,
            )
            await asyncio.sleep(0.5)
        else:
            logger.info("[keyboard] detected via AX-tree")

        fw = float((frame or {}).get("width") or 0) if isinstance(frame, dict) else 0.0
        is_currency_field = (
            "₽" in cur_clean
            or "₽" in lbl_clean
            or cur_clean in _zero_defaults
        )
        is_multi_cell_otp = bool(
            text
            and text.isdigit()
            and not is_currency_field
            and len(text) <= 8
            and ((0 < fw <= 84) or is_web)
        )

        # Clear any pre-existing non-placeholder text so re-entry never appends
        if cur_clean and cur_clean != lbl_clean and cur_clean not in _zero_defaults and not is_multi_cell_otp:
            await self.erase_text(min(len(cur_clean) + 4, 56))
            await asyncio.sleep(0.15)

        if is_multi_cell_otp and len(text) > 1:
            ok = True
            for ch in text:
                if not await self.type_text_via_hid(ch):
                    ok = False
                    break
                await asyncio.sleep(0.15)
        else:
            ok = await self.type_text_via_hid(text)
        if not ok:
            logger.warning("[keyboard] type_text_via_hid returned False")
        else:
            logger.info("[keyboard] type_text_via_hid OK (%d chars, otp=%s)", len(text), is_multi_cell_otp)
            if not is_multi_cell_otp:
                # Dismiss single-line UITextField keyboard so bottom buttons (e.g. Готово) are clickable
                try:
                    await self.press_return()
                    await asyncio.sleep(0.25)
                except Exception:
                    pass
        return ok, None if ok else "type_text_via_hid returned False"

    @staticmethod
    def _has_open_keyboard(elements: list[dict]) -> bool:
        for el in elements:
            if not isinstance(el, dict):
                continue
            kind = str(el.get("type") or el.get("kind") or "")
            tid = str(el.get("test_id") or el.get("id") or "")
            if "Keyboard" in kind or tid in ("inputView", "SystemInputAssistantView"):
                return True
        return False

    async def dismiss_keyboard_if_covering(
        self, target_frame: dict | None = None
    ) -> bool:
        """Fold the iOS software keyboard when it covers ``target_frame``
        (or unconditionally when ``target_frame`` is None)."""
        sh = int(self._height or 874)
        sw = int(self._width or 402)
        if isinstance(target_frame, dict):
            ty = float(target_frame.get("y", 0) or 0) + float(target_frame.get("height", 0) or 0) / 2.0
            if ty < sh * 0.58:
                return False
        elems = await self.get_ui_elements(reuse=True, web=False)
        if not self._has_open_keyboard(elems):
            return False
        logger.info("[keyboard] dismissing open keyboard covering lower screen")
        for el in elems:
            if not isinstance(el, dict):
                continue
            el_type = str(el.get("type") or el.get("kind") or "")
            el_lbl = str(el.get("label") or "").strip()
            if el_type == "Button" and el_lbl in ("Готово", "Done", "Скрыть клавиатуру", "Hide keyboard"):
                fr = el.get("frame") or {}
                if isinstance(fr, dict) and (fr.get("width") or 0) > 0:
                    await self.tap_at(
                        int(fr.get("x", 0) + fr.get("width", 0) / 2),
                        int(fr.get("y", 0) + fr.get("height", 0) / 2),
                    )
                    await asyncio.sleep(0.3)
                    elems = await self.get_ui_elements(web=False)
                    if not self._has_open_keyboard(elems):
                        return True
                break
        await self.press_return()
        await asyncio.sleep(0.3)
        elems = await self.get_ui_elements(web=False)
        if not self._has_open_keyboard(elems):
            return True
        # Interactive pull-down across keyboard boundary triggers iOS UIScrollView
        # keyboardDismissMode (.onDrag / .interactive) without tapping any control.
        await self.swipe(
            sw // 2,
            int(sh * 0.50),
            sw // 2,
            int(sh * 0.87),
            duration=0.25,
        )
        await asyncio.sleep(0.35)
        elems = await self.get_ui_elements(web=False)
        if not self._has_open_keyboard(elems):
            return True
        # Final fallback: tap neutral navigation-bar center title area (avoid row-1 content at y>=100)
        await self.tap_at(sw // 2, 72)
        await asyncio.sleep(0.3)
        return True

    async def set_text_in_field(
        self, test_id: str | None, label: str | None, text: str
    ) -> bool:
        """High-level: set text in a specific field. Uses CDP if available.

        PER-160: This is the **bypass** path — fast, but writes value
        directly through React/CDP without surfacing the keyboard.
        Used only when the caller explicitly opts in via
        ``action_args.bypass_keyboard=True``. Default ``input``
        dispatch now routes through
        :meth:`tap_field_and_type_via_keyboard` instead.
        """
        if self._cdp_available and self._cdp:
            if test_id:
                ok = await self._cdp.set_text_by_test_id(test_id, text)
                if ok:
                    return True
            if label:
                ok = await self._cdp.set_text_by_label(label, text)
                if ok:
                    return True
        if not test_id:
            return await self.type_text(text)
        if not text:
            # An empty field reports its placeholder as the AX value, so
            # there is nothing to verify — just clear it.
            await self.tap_by_id(test_id)
            await self.wait_for_keyboard(700)
            await asyncio.sleep(_FOCUS_SETTLE_S)
            await self._clear_focused_field()
            return True
        # Fallback: tap + AXe type, verified. AX trees carry no focus
        # flag, and a fixed 0.3 s sleep lost the race in testbed run
        # baseline-1: the password went into the still-focused email
        # field («test@test.compassword123»). So read the field back and
        # retry until it holds exactly ``text``.
        for attempt in range(1, _TYPE_ATTEMPTS + 1):
            was_empty = attempt == 1 and await self._field_is_empty(test_id)
            await self.tap_by_id(test_id)
            # With a hardware/HID keyboard connected, iOS hides the on-screen
            # software keyboard so wait_for_keyboard(5000) used to burn 5 s
            # and ~20 describe-ui polls per field before typing anyway.
            if attempt > 1:
                await self.wait_for_keyboard(1200)
            await asyncio.sleep(_FOCUS_SETTLE_S if attempt == 1 else 0.28)
            # Clearing costs two HID commands, 1.5 s (testbed: half of a
            # 3.4 s field). Most fields are empty when first filled, so the
            # first attempt types straight away; the read-back below catches
            # a field that already held something, and the retry clears it.
            if attempt > 1 or not was_empty:
                await self._clear_focused_field()
            await self.type_text_via_hid(text)
            if await self._field_holds_soon(test_id, text):
                return True
            logger.warning(
                "set_text_in_field: %r does not hold the typed text "
                "(attempt %d/%d)", test_id, attempt, _TYPE_ATTEMPTS,
            )
        return False

    _PLACEHOLDER_VALUES = frozenset({
        "email", "e-mail", "пароль", "password", "имя", "name",
        "запрос", "поиск", "search", "телефон", "phone", "логин", "login",
    })

    async def _field_empty_and_frame(self, test_id: str) -> tuple[bool, dict | None]:
        """(is_empty, frame) from the cached native tree before focusing ``test_id``."""
        for el in await self.get_ui_elements(reuse=True, web=False):
            if el.get("test_id") == test_id:
                frame = el.get("frame") or None
                val = (el.get("value") or "").strip()
                lbl = (el.get("label") or "").strip()
                if not val or (lbl and val == lbl) or val.casefold() in self._PLACEHOLDER_VALUES:
                    return True, frame
                if el.get("type") == "SecureTextField" and set(val) != {"•"}:
                    return True, frame
                if "email" in test_id.lower() and "@" not in val:
                    return True, frame
                return False, frame
        return False, None

    async def _field_is_empty(self, test_id: str) -> bool:
        """True when the field shows no user-entered value of its own."""
        empty, _ = await self._field_empty_and_frame(test_id)
        return empty

    async def _field_holds_soon(self, test_id: str, text: str) -> bool:
        """Read the field back until it holds ``text``, up to ~0.24 s."""
        for delay in (0.015, 0.07, 0.15):
            await asyncio.sleep(delay)
            if await self._field_holds(test_id, text):
                return True
        return False

    async def _clear_focused_field(self) -> None:
        """Select all (⌘A) and delete in the focused field."""
        await _run([
            AXE, "key-combo", "--modifiers", _HID_LEFT_GUI,
            "--key", _HID_KEY_A, "--udid", self._udid,
        ])
        await _run([AXE, "key", _HID_KEY_BACKSPACE, "--udid", self._udid])

    async def _field_holds(self, test_id: str, text: str) -> bool:
        """True iff the field's AX value equals ``text``. Secure fields
        expose one bullet per character, so only the length is checked.
        Masked numeric/phone fields (e.g. ``+7 (999) 123-45-67``) match when
        the typed digits appear verbatim as the field's trailing digits."""
        for el in await self.get_ui_elements(web=False):
            if el.get("test_id") != test_id:
                continue
            value = el.get("value") or ""
            if value and set(value) == {"•"}:
                return len(value) == len(text)
            if _as_typed(value) == _as_typed(text):
                return True
            stripped_txt = "".join(c for c in text if not c.isspace() and c not in "+()-")
            if len(stripped_txt) >= 4 and stripped_txt.isdigit():
                val_digits = "".join(c for c in value if c.isdigit())
                if val_digits.endswith(stripped_txt):
                    return True
            return False
        return False

    async def _device_logical_size(self, udid: str) -> tuple[int, int] | tuple[None, None]:
        """Placeholder safety net; connect() derives logical size directly from
        the screenshot's pixel ratio without paying ~2.5 s for ``simctl list``."""
        return None, None

    async def take_screenshot(self, max_dim: int | None = None) -> str:
        """Screenshot via simctl, return base64 PNG.

        PER-163 retry: ``max_dim`` controls the resize ceiling:

        * ``None`` (legacy) → downscale to logical-points
          ``(self._width, self._height)``. Cheap, loses detail on
          small UI controls (PIN keypad digits, app-icon grids).
        * ``int`` → downscale only if larger than ``max_dim`` on the
          longer side, preserve aspect ratio. Lets vision-precision
          models see near-native pixel detail (iPhone 17 Pro Max is
          1320×2868 — ``max_dim=1920`` keeps full height and 660px
          width, well above the 440 logical points and far below the
          context-blowing native bytes).

        Worker reads the per-model passport ``screenshot_max_dim``
        and forwards it; controller stays single-knob.

        PER-163 retry #2: when the caller does not pass ``max_dim``
        explicitly, the env var ``TA_SCREENSHOT_MAX_DIM`` provides a
        machine-wide override. That covers the legacy
        random / explore / llm-loop callers (engine.py, loop.py,
        llm_loop.py) that don't know about model passports —
        operator sets the env var when running them in
        vision-precision mode. Explicit ``max_dim`` argument always
        wins over the env var, which always wins over the legacy
        logical-points resize.
        """
        import os as _os
        import tempfile
        if max_dim is None:
            env_dim = _os.environ.get("TA_SCREENSHOT_MAX_DIM", "").strip()
            if env_dim.isdigit() and int(env_dim) > 0:
                max_dim = int(env_dim)
        with tempfile.NamedTemporaryFile(
            prefix="axe_shot_", suffix=".png", delete=False
        ) as tf:
            path = tf.name
        try:
            code, stderr = -1, ""
            if AXE is not None:
                code, _, stderr = await _run([
                    AXE, "screenshot", "--output", path, "--udid", self._udid,
                ])
            if code != 0 or not _os.path.exists(path) or _os.path.getsize(path) == 0:
                code, _, stderr = await _run([
                    "xcrun", "simctl", "io", self._udid, "screenshot", path,
                ])
            if code != 0:
                if _is_simulator_down(stderr):
                    raise SimulatorDownError(
                        f"simulator {self._udid} is no longer booted "
                        f"(screenshot: {stderr[:160]})"
                    )
                return ""

            png_b64, jpg_bytes = await asyncio.to_thread(
                _encode_screenshot_sync, path, self._width, self._height, max_dim,
            )
            try:
                from explorer.sim_mirror_fallback import push_mirror_frame
                push_mirror_frame(self._udid, jpg_bytes)
            except Exception:
                pass
            return png_b64
        finally:
            try:
                import os
                os.unlink(path)
            except OSError:
                pass

    def _cur_epoch(self) -> int:
        if self._udid:
            return _screen_epochs.get(self._udid, 0)
        return _screen_epoch

    async def get_ui_elements(self, reuse: bool = False, web: bool = True) -> list[dict]:
        """Get accessibility tree via AXe CLI.

        PER-107: a dead simulator (manual shutdown, OS sleep, memory
        pressure under heavy llama load) makes ``axe describe-ui``
        return stderr containing «is not booted» — we used to log a
        warning, return [], and retry forever from the outer loop.
        Now we surface ``SimulatorDownError`` so the worker can fail
        the run quickly instead of looping for 18 minutes.
        """
        cur_ep = self._cur_epoch()
        last = self._last_read
        if (
            reuse and last and last[0] == cur_ep and time.monotonic() - last[1] < TREE_REUSE_S
            and (last[3] or not web)
        ):
            timing.record_caller("reused by", sys._getframe(1))
            return list(last[2])
        timing.record_caller("read by", sys._getframe(1))
        epoch = cur_ep
        code, stdout, stderr = await _run([
            AXE, "describe-ui", "--minimal-keys", "--udid", self._udid
        ], timeout=DESCRIBE_UI_TIMEOUT_S)
        if code != 0:
            if _is_simulator_down(stderr):
                raise SimulatorDownError(
                    f"simulator {self._udid} is no longer booted "
                    f"(axe describe-ui: {stderr[:160]})"
                )
            logger.warning(f"AXe describe-ui failed: {stderr[:200]}")
            return []

        try:
            raw = json.loads(stdout)
            roots = raw if isinstance(raw, list) else [raw]
            if web and self.scan_web_content and self._width:
                expected, page_key = None, None
                if web_content.hollow_areas(roots, self._width, self._height):
                    snap = await self._web_snapshot()
                    if snap is not None:
                        page_key, expected = snap
                added = await web_content.fill_hollow_areas(
                    roots, self._probe_point, self._width, self._height,
                    expected=expected, page_key=page_key, udid=self._udid,
                )
                if added:
                    logger.info("Web content: %d elements found by point queries", added)
            # A read is complete when nothing is left out: the web scan ran,
            # or there is no page it would read. A native read of a screen
            # without a page then serves a full read too (Wikipedia run 10:
            # the capture after every settled tap re-read the tree it had
            # just read, 0.8 s each).
            complete = (
                web or not self.scan_web_content or not self._width
                or not web_content.hollow_areas(roots, self._width, self._height)
            )
            elements = []
            self._transition_in_flight = False
            self._flatten(roots, elements)
            _disambiguate_element_ids(elements)
            self._last_read = (epoch, time.monotonic(), elements, complete)
            self._tab_bar_visible = any(
                el["type"] in _TAB_BAR_TYPES and not el.get("obscured")
                and self.is_on_screen(el.get("frame"))
                for el in elements
            )
            return elements
        except json.JSONDecodeError as e:
            logger.warning(f"AXe JSON parse error: {e}")
            return []

    async def _web_snapshot(self) -> tuple[tuple, list[str] | None] | None:
        """Page cache key and optional web control labels from one AXe agent snapshot."""
        cur_ep = self._cur_epoch()
        cached = self._last_web_snap
        if cached is not None and cached[0] == cur_ep and time.monotonic() - cached[1] < 2.0:
            return cached[2]
        # First WKWebView open cold-boots WebKit XPC (~3.2–4.0 s); cutting off
        # at 3.0 s forced a 37-point uncached grid scan (~9.7 s) + rescan.
        code, stdout, _ = await _run(
            [AXE, "describe-ui", "--agent", "--web", "--view", "reading", "--udid", self._udid],
            timeout=max(DESCRIBE_UI_TIMEOUT_S, 7.5),
        )
        if code != 0:
            return None
        parsed = web_content.parse_agent_snapshot_with_key(stdout)
        self._last_web_snap = (self._cur_epoch(), time.monotonic(), parsed)
        return parsed

    async def _probe_point(self, x: int, y: int) -> dict | None:
        """The element at a point; reaches into web pages, which the full
        tree leaves out."""
        code, stdout, _ = await _run(
            [AXE, "describe-ui", "--point", f"{x},{y}", "--minimal-keys", "--udid", self._udid],
            timeout=DESCRIBE_UI_TIMEOUT_S,
        )
        if code != 0:
            return None
        try:
            hit = json.loads(stdout)
        except json.JSONDecodeError:
            return None
        if isinstance(hit, list):
            hit = hit[0] if hit else None
        return hit if isinstance(hit, dict) else None

    def _flatten(
        self,
        nodes: list,
        result: list[dict],
        in_keyboard: bool = False,
        parent_type: str = "",
        in_row: bool = False,
        obscured: bool = False,
        in_alert: bool = False,
        in_onscreen_scroll: bool = False,
    ) -> None:
        sw = self._width
        for node in nodes:
            if not isinstance(node, dict):
                continue
            if in_row and _is_accessory(node):
                continue
            node_type = node.get("type", "") or ""
            # iOS 27 nests an unlabeled CheckBox inside each toggle's
            # CheckBox; it is the same control, tapped twice otherwise.
            if parent_type == "CheckBox" and node_type == "CheckBox":
                continue
            # Keyboard windows are direct children of the Application.
            node_in_keyboard = in_keyboard or (
                parent_type == "Application"
                and _contains_id(node, _KEYBOARD_WINDOW_IDS)
            ) or _is_keyboard_layout(node)
            frame = node.get("frame", {}) or {}
            # Detect UINavigationController / SwiftUI NavigationStack push/pop
            # transition ghosts: during a horizontal transition UIKit translates
            # the outgoing page container/header by ~-30% parallax (x <= -0.20 * sw,
            # e.g. -105..-121 on a 402pt iPhone) or the popping page to x >= sw.
            # Distinguish outgoing containers/off-screen elements from stable
            # partially visible leaf controls (e.g. a button at x=-20, w=240 whose
            # 220pt body and center cx=+100 sit inside the screen), while keeping
            # horizontal carousels inside an on-screen ScrollArea (in_onscreen_scroll).
            if (
                sw > 0
                and not node_in_keyboard
                and not in_onscreen_scroll
                and node_type not in ("Application", "Window")
                and isinstance(frame, dict)
            ):
                try:
                    fx_f = float(frame.get("x", 0) or 0)
                    fw_f = float(frame.get("width", 0) or 0)
                except (TypeError, ValueError):
                    fx_f, fw_f = 0.0, 0.0
                if fw_f > 0:
                    parallax_x = -0.20 * float(sw)
                    is_container_or_header = (
                        node_type in ("ScrollArea", "ScrollView", "CollectionView", "Table", "Group", "Other", "Heading")
                        or bool(node.get("children"))
                    )
                    completely_offscreen = (fx_f + fw_f) <= 0.0 or fx_f >= float(sw)
                    outgoing_parallax_page = is_container_or_header and fx_f <= parallax_x
                    offscreen_center_leaf = (not is_container_or_header) and (fx_f + fw_f / 2.0) < 0.0
                    if completely_offscreen or outgoing_parallax_page or offscreen_center_leaf:
                        self._transition_in_flight = True
                        continue
            node_in_scroll = in_onscreen_scroll
            if (
                not node_in_scroll
                and node_type in ("ScrollArea", "ScrollView", "CollectionView")
                and isinstance(frame, dict)
            ):
                try:
                    sx = float(frame.get("x", 0) or 0)
                    sw_el = float(frame.get("width", 0) or 0)
                    sh_el = float(frame.get("height", 0) or 0)
                except (TypeError, ValueError):
                    sx, sw_el, sh_el = 0.0, 0.0, 0.0
                if sw_el > 0 and sh_el > 0 and (
                    sw <= 0 or (sx > -0.20 * float(sw) and sx < float(sw) and (sx + sw_el) > 0.0)
                ):
                    node_in_scroll = True
            row_label = None
            # An alert (``Sheet``) lays its title and message out in a
            # ScrollArea too; that text block is not a list row.
            # A disclosure chevron marks a row wherever it sits: the same
            # table sometimes comes without its ScrollArea (testbed run 15:
            # three accounts seen as plain text, the screen a dead end).
            if not node_in_keyboard and not in_alert and (
                parent_type == "ScrollArea" or (not in_row and _has_one_accessory(node))
            ):
                row_label = _row_label(node)
            test_id = node.get("AXUniqueId", "")
            label = node.get("AXLabel", "") or ""
            if node_in_keyboard:
                kind = _KEYBOARD_ELEMENT_TYPE
            elif row_label is not None:
                kind = "Cell"
                label = row_label
            else:
                kind = node.get("type", "") or "element"
            value = node.get("AXValue", "")
            if value is not None and not isinstance(value, str):
                # Sliders report floats (iOS Settings → Fonts: 0.555…);
                # ElementSnapshot.value is a string.
                value = str(value)
            # PER-111 v2: every element needs a stable id so the LLM
            # can refer to it from the constrained enum and the
            # worker can resolve it back to a frame. Priority is:
            #   1. AXUniqueId (developer-set accessibilityIdentifier)
            #   2. <kind>_<slug(label)>_<y>  (semantic + position)
            #   3. <kind>_<x>_<y>            (last resort)
            # The Y coordinate disambiguates duplicate labels on the
            # same screen (two "Готово" buttons in a stack) without
            # making the id meaningless. ``slug`` trims to 24 chars
            # and keeps only [a-z0-9_], so the id stays short enough
            # for llama-server to enumerate efficiently.
            try:
                fx = int(frame.get("x", 0) or 0)
                fy = int(frame.get("y", 0) or 0)
            except (TypeError, ValueError):
                fx, fy = 0, 0
            if test_id:
                synthetic_id = test_id
            elif label:
                synthetic_id = f"{kind}_{_slug(label)}_{fy}"
            else:
                synthetic_id = f"{kind}_{fx}_{fy}"
            result.append({
                "id": synthetic_id,
                "type": kind,
                "kind": kind,
                "label": label,
                "value": value,
                "test_id": test_id,
                "frame": frame,
                "enabled": node.get("enabled", True),
                "visible": True,
                "obscured": obscured,
                "web": bool(node.get("web")),
            })
            # App windows are the Application's non-keyboard children.
            covered = set()
            if parent_type == "Application" and not node_in_keyboard:
                covered = _obscured_children(node)
            for i, child in enumerate(node.get("children", [])):
                self._flatten(
                    [child], result, node_in_keyboard, node_type,
                    in_row or row_label is not None,
                    obscured or i in covered,
                    in_alert or node_type == "Sheet",
                    node_in_scroll,
                )

    # ─────────────────────────────────── PER-111 v2 action dispatchers
    # The 8 reference actions seeded by migration 20260518_per111_v2
    # — tap / input / back / type already exist above; below are the
    # ones the v2 dispatcher needs. Direction-based gestures use AXe's
    # ``gesture`` preset (full-screen scroll); long_press uses the
    # touch primitive with a delay.

    async def swipe(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration: float | None = None,
    ) -> bool:
        """Custom coordinate swipe. Used by legacy callers in llm_loop
        and by the scenario dispatcher when explicit coords are given.
        For direction-based swipes prefer :meth:`swipe_direction`."""
        cmd = [
            AXE, "swipe",
            "--start-x", str(int(x1)), "--start-y", str(int(y1)),
            "--end-x", str(int(x2)), "--end-y", str(int(y2)),
        ]
        if duration is not None:
            cmd.extend(["--duration", f"{float(duration):.2f}"])
        cmd.extend(["--udid", self._udid])
        code, _, _ = await _run(cmd)
        return code == 0

    async def swipe_direction(self, direction: str) -> bool:
        """PER-111 v2 swipe.direction handler — maps to AXe gesture
        presets. iOS gesture is a one-finger drag, so we use the
        ``swipe-from-*-edge`` presets for edge gestures and
        ``scroll-*`` for the in-screen ones."""
        preset = {
            "up": "scroll-up",
            "down": "scroll-down",
            "left": "scroll-left",
            "right": "scroll-right",
        }.get((direction or "").lower())
        if not preset:
            logger.warning("swipe_direction: unknown direction %r", direction)
            return False
        code, _, _ = await _run([
            AXE, "gesture", preset, "--udid", self._udid,
        ])
        return code == 0

    async def scroll(self, direction: str) -> bool:
        """PER-111 v2 scroll.direction handler — same AXe primitive as
        swipe_direction on iOS. Distinguishing scroll from swipe at the
        action level is useful for the LLM's reasoning, not for the
        gesture engine."""
        return await self.swipe_direction(direction)

    async def long_press(
        self, x: int | None = None, y: int | None = None,
        duration_ms: int = 800,
    ) -> bool:
        """PER-111 v2 long_press handler. With explicit coords —
        touches the point for ``duration_ms``. Without coords, falls
        back to the screen centre (e.g. for a context-menu invocation
        on the current focus); callers that target a specific element
        should pass its frame centre."""
        try:
            ms = max(100, min(int(duration_ms), 5000))
        except (TypeError, ValueError):
            ms = 800
        if x is None or y is None:
            x = self._width // 2
            y = self._height // 2
        delay = ms / 1000.0
        code, _, _ = await _run([
            AXE, "touch",
            "-x", str(int(x)), "-y", str(int(y)),
            "--down", "--up",
            "--delay", f"{delay:.3f}",
            "--udid", self._udid,
        ])
        return code == 0

    async def wait_ms(self, ms: int) -> bool:
        """PER-111 v2 wait.ms handler — plain sleep, no AXe call. Useful
        when the LLM needs the UI to settle before the next step (e.g.
        after kicking off a network request)."""
        try:
            seconds = max(0.1, min(int(ms) / 1000.0, 60.0))
        except (TypeError, ValueError):
            seconds = 0.5
        await asyncio.sleep(seconds)
        return True

    async def launch_app(self, bundle_id: str) -> bool:
        code, _, _ = await _run([
            "xcrun", "simctl", "launch", self._udid, bundle_id
        ])
        return code == 0

    async def terminate_app(self, bundle_id: str) -> bool:
        code, _, _ = await _run([
            "xcrun", "simctl", "terminate", self._udid, bundle_id
        ])
        return True  # OK even if not running

    def is_on_screen(self, frame: dict | None) -> bool:
        """Center of ``frame`` inside the screen. Navigation-bar and tab-bar
        items sit in the margins and are on screen (testbed run 11: treating
        the margins as off screen skipped every «Назад», «Отмена» and
        «Сохранить»)."""
        if not frame or not self._height:
            return True
        cx = frame.get("x", 0) + frame.get("width", 0) / 2
        cy = frame.get("y", 0) + frame.get("height", 0) / 2
        return 0 <= cx <= self._width and 0 <= cy <= self._height

    def needs_scroll(self, element_type: str | None, frame: dict | None) -> bool:
        """True when tapping ``frame`` as captured would miss: off screen,
        or content under the tab bar."""
        if not frame or not self._height:
            return False
        if not self.is_on_screen(frame):
            return True
        cy = frame.get("y", 0) + frame.get("height", 0) / 2
        return cy > self._height - self._bottom_margin() and element_type not in _TAB_BAR_TYPES

    def _bottom_margin(self) -> int:
        """Room to keep free at the bottom: the tab bar when one is visible
        (as of the last tree read), else just the home indicator. Without a
        tab bar — a sheet or alert covering it — bottom items are fine
        (sample app run 2 skipped «Сделать фото» and profile rows)."""
        return _SCROLL_BOTTOM_MARGIN if self._tab_bar_visible else _SCROLL_BOTTOM_MARGIN_NO_TAB_BAR

    def _in_scroll_band(self, frame: dict) -> bool:
        """Where a scrolled element must land: clear of the navigation bar
        and the tab bar, which would take the tap otherwise."""
        cy = frame.get("y", 0) + frame.get("height", 0) / 2
        return _SCROLL_TOP_MARGIN <= cy <= self._height - self._bottom_margin()

    async def scroll_into_view(
        self, element_type: str | None, label: str | None, test_id: str | None, frame: dict,
    ) -> dict | None:
        """Scroll until the element is on screen; return its new frame.

        The AX tree lists a whole long screen, including what lies below the
        fold (sample app run 1: 480 of 978 actions off screen). Tapping those
        coordinates hits nothing or the tab bar. Elements are re-found after
        every swipe by type/label/id and their ordinal among identical ones
        (cards repeat labels like «Кэшбэк 10%»). None when the element
        cannot be brought on screen. A card off to the side in a carousel
        is reached by swiping its row sideways, once the row is in view.

        When the content stops moving with the element still below the
        screen, ``scroll_stuck`` is set: nothing further down is reachable.
        An expanded panel locks scrolling while the page it covers stays in
        the tree (sample app «Счета»: 93 of 101 actions). A visible text with
        the element's label is then tapped instead: the panel's «Настройки»
        is only a text, the button of that name is far below.
        """
        self.scroll_stuck = False

        def same(el: dict) -> bool:
            return (
                (element_type is None or el.get("type") == element_type)
                and (el.get("label") or None) == (label or None)
                # ElementSnapshot falls back to the label when there is no
                # accessibility id (analyzer.classify_element). A live
                # element with no id at all is still the one recorded under
                # an id when type and label agree: the tree names the same
                # tab bar items only some of the time (wikipedia-7).
                and (not el.get("test_id") or el.get("test_id") == (test_id or None))
                and not el.get("obscured")
            )

        # An explicit accessibility id (one that is not just the label) names
        # the element even when its label changed: a back button is labelled
        # with the title of the screen before it, so «Back» recorded on one
        # path reads «Home» on the next (wikipedia-6: 2 of 10 failed replays,
        # wikipedia-5: ~11 of 43). Such elements are looked for by id, and by
        # label only when none carries the id.
        explicit_id = test_id if test_id and test_id != label else None

        def by_id(el: dict) -> bool:
            return (
                explicit_id is not None
                and el.get("test_id") == explicit_id
                and (element_type is None or el.get("type") == element_type)
                and not el.get("obscured")
            )

        # Look in the native tree first; probe web pages only when the
        # element is not in it (Wikipedia run 15: looking up native toolbar
        # buttons on an article scanned its web view every time).
        accepts_web = "web" in inspect.signature(self.get_ui_elements).parameters
        tree = await (
            self.get_ui_elements(reuse=True, web=False)
            if accepts_web else self.get_ui_elements(reuse=True)
        )
        if explicit_id is not None and any(by_id(el) for el in tree):
            same = by_id  # noqa: F811 — every re-read below looks up by id too
        elements = [el for el in tree if same(el)]
        need_web = False
        if not elements and accepts_web and self.scan_web_content:
            need_web = True
            tree = await self.get_ui_elements(reuse=True, web=True)
            if explicit_id is not None and any(by_id(el) for el in tree):
                same = by_id  # noqa: F811
            elements = [el for el in tree if same(el)]
        if not elements:
            return None
        elements.sort(key=_reading_order)
        ordinal = min(
            range(len(elements)),
            key=lambda i: (
                abs((elements[i].get("frame") or {}).get("y", 0) - frame.get("y", 0)),
                abs((elements[i].get("frame") or {}).get("x", 0) - frame.get("x", 0)),
            ),
        )
        x = self._width // 2
        top, bottom = _SCROLL_TOP_MARGIN, self._height - self._bottom_margin()
        no_move_seen = False
        row_in_view = False
        row_scale, last_side = 1.0, 0
        for attempt in range(_MAX_SCROLL_SWIPES):
            current = (elements[ordinal].get("frame") or {}) if ordinal < len(elements) else None
            if current is None:
                return None
            if self._in_scroll_band(current) or row_in_view:
                if self._in_width(current):
                    return current
                side = 1 if current.get("x", 0) + current.get("width", 0) / 2 > self._width else -1
                if last_side and side != last_side:
                    row_scale /= 2  # overshot: come back in shorter steps
                last_side = side
                await self._swipe_row(current, row_scale)
                tree = await self._read_until_still(
                    same, ordinal, "x", need_web, accepts_web, before_pos=current.get("x"),
                )
                elements = sorted((el for el in tree if same(el)), key=_reading_order)
                moved = (elements[ordinal].get("frame") or {}) if ordinal < len(elements) else None
                if moved is None:
                    return None
                if abs(moved.get("x", 0) - current.get("x", 0)) < _SCROLL_NO_MOVE_PT:
                    # The end of this carousel; says nothing about the page.
                    if no_move_seen:
                        return None
                    no_move_seen = True
                else:
                    no_move_seen = False
                continue
            # Bar items live in the margins and are tapped where they are:
            # the navigation bar at the top, the tab bar's own items at the
            # bottom. Content near the bottom edge is under the tab bar, so
            # it gets scrolled into the band like anything off screen.
            cy = current.get("y", 0) + current.get("height", 0) / 2
            if attempt == 0 and self.is_on_screen(current) and (
                cy < top or element_type in _TAB_BAR_TYPES
            ):
                return current
            # Swipe just far enough to bring the element to the middle of the
            # band. A fixed swipe of more than half a screen overshot short
            # distances and bounced the content up and down (sample app run 3,
            # profile rows). Positive ``needed``: move content up.
            needed = cy - (top + bottom) / 2
            dist = min(max(abs(needed), _MIN_SCROLL_SWIPE_PT), bottom - top - 80)
            start = bottom - 40 if needed > 0 else top + 40
            end = start - dist if needed > 0 else start + dist
            await _run([
                AXE, "drag", "--start-x", str(x), "--start-y", str(int(start)),
                "--end-x", str(x), "--end-y", str(int(end)),
                "--duration", _SCROLL_SWIPE_DURATION_S,
                "--steps", _DRAG_STEPS, "--hold", _DRAG_HOLD_S,
                "--udid", self._udid,
            ])
            tree = await self._read_until_still(
                same, ordinal, "y", need_web, accepts_web, before_pos=current.get("y"),
            )
            elements = sorted((el for el in tree if same(el)), key=_reading_order)
            moved = (elements[ordinal].get("frame") or {}) if ordinal < len(elements) else None
            if moved is None:
                return None
            if abs(moved.get("y", 0) - current.get("y", 0)) < _SCROLL_NO_MOVE_PT:
                # The content cannot scroll any further this way: tap the
                # element where it is if it is on screen at all, instead of
                # spending the remaining swipes on nothing. Off screen, a
                # second try first: AXe drops input, and a dropped swipe
                # looks just like the end of the content.
                if self.is_on_screen(moved):
                    return moved
                if self._in_height(moved):
                    row_in_view = True
                    no_move_seen = False
                    continue
                if not no_move_seen:
                    no_move_seen = True
                    continue
                self.scroll_stuck = needed > 0
                return self._visible_text(tree, label)
            no_move_seen = False
        return None

    def _in_width(self, frame: dict) -> bool:
        return 0 <= frame.get("x", 0) + frame.get("width", 0) / 2 <= self._width

    def _in_height(self, frame: dict) -> bool:
        return 0 <= frame.get("y", 0) + frame.get("height", 0) / 2 <= self._height

    async def _swipe_row(self, frame: dict, scale: float = 1.0) -> None:
        """Swipe the row at ``frame`` far enough to centre it horizontally."""
        needed = (frame.get("x", 0) + frame.get("width", 0) / 2 - self._width / 2) * scale
        dist = min(max(abs(needed), _MIN_SCROLL_SWIPE_PT), self._width - 2 * _CAROUSEL_EDGE_PT)
        start = self._width - _CAROUSEL_EDGE_PT if needed > 0 else _CAROUSEL_EDGE_PT
        end = start - dist if needed > 0 else start + dist
        y = str(int(frame.get("y", 0) + frame.get("height", 0) / 2))
        await _run([
            AXE, "drag", "--start-x", str(int(start)), "--start-y", y,
            "--end-x", str(int(end)), "--end-y", y,
            "--duration", _CAROUSEL_SWIPE_DURATION_S,
            "--steps", _DRAG_STEPS, "--hold", _DRAG_HOLD_S,
            "--udid", self._udid,
        ])

    async def _read_until_still(
        self, same, ordinal: int, axis: str, need_web: bool, accepts_web: bool,
        before_pos: float | None = None,
    ) -> list[dict]:
        """Read the tree after a swipe until the target stops moving.

        A fixed pause either wastes time or, if too short, returns a frame of
        content still decelerating: run-traps-9 tapped «Дальняя карта» 0.25 s
        after a carousel swipe, the tap only stopped the scroll and
        carousel_detail was never found. Two reads in a row agreeing on the
        target's position (or on its absence) mean the content is at rest.
        """

        async def read() -> list[dict]:
            return await (self.get_ui_elements(web=need_web) if accepts_web else self.get_ui_elements())

        def pos(tree: list[dict]) -> float | None:
            found = sorted((el for el in tree if same(el)), key=_reading_order)
            if ordinal >= len(found):
                return None
            return (found[ordinal].get("frame") or {}).get(axis)

        await asyncio.sleep(_SWIPE_STILL_POLL_S)
        tree = await read()
        prev = pos(tree)
        # If an inertia-free drag moved the target < 1 pt (locked panel or end
        # of scroll range), it is already still — no second read needed.
        if before_pos is not None and prev is not None and abs(prev - before_pos) < 1:
            return tree
        deadline = time.monotonic() + _SWIPE_STILL_MAX_S
        while time.monotonic() < deadline:
            await asyncio.sleep(_SWIPE_STILL_POLL_S)
            nxt = await read()
            cur = pos(nxt)
            tree = nxt
            if cur == prev or (cur is not None and prev is not None and abs(cur - prev) < 2.5):
                break
            prev = cur
        return tree

    async def visible_text_frame(self, label: str | None) -> dict | None:
        """Uncovered on-screen StaticText frame matching ``label`` from cached tree."""
        if not label:
            return None
        accepts_web = "web" in inspect.signature(self.get_ui_elements).parameters
        tree = await (
            self.get_ui_elements(reuse=True, web=False)
            if accepts_web else self.get_ui_elements(reuse=True)
        )
        return self._visible_text(tree, label)

    def _visible_text(self, tree: list[dict], label: str | None) -> dict | None:
        """Frame of an uncovered on-screen text reading ``label``."""
        for el in tree:
            frame = el.get("frame") or {}
            if (
                label and el.get("type") == "StaticText" and el.get("label") == label
                and not el.get("obscured") and self._in_scroll_band(frame)
            ):
                return frame
        return None

    async def go_back(self) -> bool:
        """iOS back: tap the visible back button, else swipe from the left edge.

        Many real screens disable the edge-swipe gesture (sample app run 1:
        11 screens where five swipes did nothing and the app was relaunched),
        but nearly all show a back button in the navigation bar.
        """
        accepts_web = "web" in inspect.signature(self.get_ui_elements).parameters
        els = await (
            self.get_ui_elements(reuse=True, web=False)
            if accepts_web else self.get_ui_elements(reuse=True)
        )
        for el in els:
            frame = el.get("frame") or {}
            if (
                el.get("type") == "Button"
                and not el.get("obscured")
                and (el.get("test_id") in _BACK_IDS or (el.get("label") or "").strip() in _BACK_LABELS)
                and 0 <= frame.get("y", -1) < _BACK_BUTTON_MAX_Y
            ):
                await self.tap_at(
                    int(frame.get("x", 0) + frame.get("width", 0) / 2),
                    int(frame.get("y", 0) + frame.get("height", 0) / 2),
                )
                lbl = (el.get("label") or "").strip() or None
                tid = (el.get("test_id") or "").strip() or lbl
                self.last_back_element = (lbl, tid, dict(frame))
                self.last_back_was_edge_swipe = False
                return True
        # SwiftUI iOS 27 NavigationStack labels the top-left navbar back button
        # with the parent screen's title without setting AXUniqueId=BackButton.
        # Match narrow top-left navbar buttons while skipping full-width headers.
        for el in els:
            frame = el.get("frame") or {}
            w = frame.get("width", 999)
            if (
                el.get("type") == "Button"
                and not el.get("obscured")
                and el.get("enabled", True)
                and bool((el.get("label") or "").strip())
                and 0 <= frame.get("y", -1) < 110
                and 0 <= frame.get("x", 999) < 55
                and 0 < w <= 150
            ):
                await self.tap_at(
                    int(frame.get("x", 0) + w / 2),
                    int(frame.get("y", 0) + frame.get("height", 0) / 2),
                )
                lbl = (el.get("label") or "").strip() or None
                tid = (el.get("test_id") or "").strip() or lbl
                self.last_back_element = (lbl, tid, dict(frame))
                self.last_back_was_edge_swipe = False
                return True
        self.last_back_element = None
        self.last_back_was_edge_swipe = True
        code, _, _ = await _run([
            AXE, "swipe",
            "--start-x", "0", "--start-y", str(self._height // 2),
            "--end-x", str(self._width // 2), "--end-y", str(self._height // 2),
            "--duration", "0.25",
            "--udid", self._udid,
        ])
        return code == 0

    async def press_return(self) -> bool:
        """Hardware Return key. Confirms the default button of SpringBoard
        alerts that are missing from the AX tree (sample app's «You have
        changed the icon» alert has no elements at all)."""
        code, _, _ = await _run([AXE, "key", _HID_KEY_RETURN, "--udid", self._udid])
        return code == 0

    async def press_enter(self) -> bool:
        # Send HID Return over ``axe serve`` (~40ms) instead of spawning a cold
        # ``axe type "\n"`` subprocess (which line-based serve rejects).
        return await self.press_return()

    async def erase_text(self, count: int = 1) -> bool:
        n = max(1, min(int(count), 64))
        keycodes = ",".join(["42"] * n)
        code, _, _ = await _run([
            AXE, "key-sequence", "--keycodes", keycodes, "--delay", "0.015", "--udid", self._udid
        ])
        return code == 0

    @property
    def ctx(self):
        return self

    @property
    def device(self):
        return self

    @property
    def device_id(self):
        return self._udid

    @property
    def device_width(self):
        return self._width * 3

    @property
    def device_height(self):
        return self._height * 3
