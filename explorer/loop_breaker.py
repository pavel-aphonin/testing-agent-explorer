"""Loop-breaking strategies for the LLM exploration agent.

When the agent gets stuck (e.g. ping-ponging between Profile and Settings
without finding a "Logout" button), we need to push it out. Five tactics
are exposed; the agent itself picks one each time it's offered:

  1. skip_step      — declare the current scenario step undoable, advance
  2. swipe_to_find  — element might be off-screen, scroll and re-look
  3. cycle_break    — pick a deliberately-untried element to break monotony
  4. fuzzy_lookup   — re-evaluate elements by intent ("logout-like") not text
  5. abandon_scenario — scenario doesn't match the app, switch to free mode

The detector here only watches the transition history and decides WHEN
to surface the toolbox to the LLM. Per-strategy execution lives in
llm_loop.py because each strategy needs the controller / current screen.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal


Strategy = Literal[
    "skip_step", "swipe_to_find", "cycle_break", "fuzzy_lookup", "abandon_scenario",
]


@dataclass
class LoopVerdict:
    """Output of CycleDetector.check.

    `is_stuck`: a pathological transition pattern detected.
    `pattern_kind`: what TYPE of loop — self_loop (A→A: action didn't
       change screen) vs ping_pong (A↔B: bouncing between two screens)
       vs repeat_edge (A→B→A→B→…: long cycle repeating).
    `offending_ids`: the screen ids involved, so the caller can look
       up pretty names before rendering.
    `pattern_description`: pre-formatted Russian text for logs. The
       caller typically replaces the ids with real screen names
       before showing it to the user.
    `suggested_strategies`: toolbox offered to the LLM.
    `escalation`:
       - "warn"  : first time in a while — soft nudge, let the LLM pick.
       - "force" : loop persisted despite the previous warn — the
                   caller should stop asking the LLM and take a
                   deterministic action (pick an unused element /
                   swipe / back-navigate).
    """

    is_stuck: bool
    pattern_description: str
    suggested_strategies: list[Strategy]
    pattern_kind: Literal["self_loop", "ping_pong", "repeat_edge"] = "repeat_edge"
    offending_ids: tuple[str, ...] = ()
    repeat_count: int = 0
    escalation: Literal["warn", "force"] = "warn"


import os as _os


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    """Read an int env var, clamp to [lo, hi]; fall back to ``default``
    on missing / unparseable / out-of-range — never crash a worker on
    a malformed config string."""
    raw = _os.environ.get(name)
    if raw is None:
        return default
    try:
        v = int(raw)
    except ValueError:
        return default
    return max(lo, min(hi, v))


# Window size = how many recent transitions we look at when deciding
# "is this a loop". Must hold at least two full periods of multi-screen
# cycles (up to 10+ screens) while staying bounded.
_WINDOW = _env_int("TA_LOOP_WINDOW", 24, 4, 60)

# How many times the SAME active directed transition (u, v) must appear in
# a contiguous periodic tail before we declare a cycle. Must be >= 2.
_REPEAT_THRESHOLD = _env_int("TA_LOOP_REPEAT_THRESHOLD", 2, 2, 10)

# Consecutive identical-screen transitions (A→A→A) required to fire the
# self-loop detector when action metadata does not already prove an identical
# non-form action repeated.
_SELF_LOOP_FAST_PATH = _env_int("TA_LOOP_SELFLOOP_FASTPATH", 3, 2, 10)
_COOLDOWN_STEPS = _env_int("TA_LOOP_COOLDOWN", 3, 1, 10)


class CycleDetector:
    """Sliding window over recent transitions, anchored strictly to contiguous tail loops.

    Detection rules:
      1. Escalation state resets automatically whenever the agent escapes the
         previously alerted cycle onto a screen outside ``_last_alerted_nodes``,
         so a loop encountered much later after real progress starts at ``warn``
         rather than jumping immediately to ``force``.
      2. ``self_loop`` (``u == v``): filling distinct form fields
         (``is_form_fill=True`` with unique ``action_sig`` per field) is forward
         progress even on long 8-15 field forms and does not trigger alerts
         unless the *same* field signature repeats ``>= threshold`` times.
      3. ``ping_pong`` (``u != v``): requires a *contiguous* alternating tail
         ``(u, v), (v, u), (u, v)...`` of length ``>= 3`` (never fires when
         intermediate steps visited other branches like ``A→B→A→C→D→A→B``).
      4. ``repeat_edge`` (``u != v``): requires a *contiguous* closed simple
         ``k``-cycle ``(u, v) -> ... -> (w, u) -> (u, v)`` (all ``k`` cycle
         vertices distinct) or an exact back-to-back repeated transition block
         at the tail, avoiding false positives on hub-and-spoke exploration.
    """

    def __init__(
        self,
        *,
        window: int | None = None,
        repeat_threshold: int | None = None,
        cooldown: int | None = None,
    ) -> None:
        win = max(4, _WINDOW if window is None else int(window))
        self._window = win
        self._custom_threshold = repeat_threshold
        self._cooldown = max(1, _COOLDOWN_STEPS if cooldown is None else int(cooldown))
        self._buffer: deque[tuple[str, str, str | None, bool]] = deque(maxlen=win)
        self._last_alerted_at: int = -100
        self._last_alerted_key: tuple[str, tuple[str, ...]] | None = None
        self._last_alerted_nodes: frozenset[str] = frozenset()

    def _effective_threshold(self) -> int:
        raw = _REPEAT_THRESHOLD if self._custom_threshold is None else int(self._custom_threshold)
        return max(2, raw)

    def record(
        self,
        source_id: str,
        target_id: str,
        *,
        action_sig: str | None = None,
        is_form_fill: bool = False,
    ) -> None:
        if source_id is None or target_id is None or source_id == "" or target_id == "":
            return
        if self._last_alerted_nodes and (
            source_id not in self._last_alerted_nodes
            or target_id not in self._last_alerted_nodes
        ):
            # Agent escaped the previously alerted cycle: reset escalation memory.
            self._last_alerted_key = None
            self._last_alerted_nodes = frozenset()
        self._buffer.append((source_id, target_id, action_sig, bool(is_form_fill)))

    def _tail_self_loops(self, screen_id: str) -> tuple[int, bool, int]:
        """Return ``(streak, all_form, last_sig_repeats_in_streak)``."""
        streak = 0
        sigs: list[str] = []
        any_form = False
        all_form = True
        last_sig = self._buffer[-1][2] if self._buffer else None
        for u, v, sig, is_form in reversed(self._buffer):
            if u == screen_id and v == screen_id:
                streak += 1
                if is_form:
                    any_form = True
                else:
                    all_form = False
                if sig is not None:
                    sigs.append(sig)
            else:
                break
        last_sig_repeats = sum(1 for s in sigs if s == last_sig) if last_sig is not None else streak
        return streak, (any_form and all_form), last_sig_repeats

    def _tail_ping_pong_streak(self, u: str, v: str) -> int:
        """Count contiguous alternating transitions strictly between ``u`` and ``v`` at the tail."""
        pair_set = {u, v}
        expected_u, expected_v = u, v
        streak = 0
        for a, b, _, _ in reversed(self._buffer):
            if {a, b} == pair_set and a == expected_u and b == expected_v:
                streak += 1
                expected_u, expected_v = expected_v, expected_u
            else:
                break
        return streak

    def _detect_contiguous_k_cycle(self, u: str, v: str) -> tuple[tuple[str, ...], int] | None:
        """Detect a contiguous simple k-cycle (k >= 3) or exact repeated block ending at (u, v)."""
        edges = [(a, b) for a, b, _, _ in self._buffer]
        n = len(edges)
        if n < 4:
            return None

        # Primary check: simple directed cycle of period k >= 3 whose entry edge (u, v)
        # immediately preceded the closed cycle [v -> ... -> u] and just repeated at edges[-1].
        chain = [u]
        visited = {u}
        cur = u
        for idx in range(n - 2, 0, -1):
            pu, pv = edges[idx]
            if pv != cur:
                break
            if pu == v:
                cycle = [v] + list(reversed(chain))  # length k = len(chain) + 1 >= 3
                k = len(cycle)
                if k >= 3 and len(set(cycle)) == k and edges[idx - 1] == (u, v):
                    # For long simple cycles (k >= 5), require 2 consecutive cycle edges
                    # to match so returning to a hub after a 12-screen tour and tapping
                    # one spoke (e.g. ABAB0123456789ABAB at step 15) is not misclassified
                    # as repeating the entire 12-screen tour.
                    if k >= 5 and (idx < 2 or edges[idx - 2] != edges[n - 2]):
                        break
                    m = min(range(k), key=lambda i: cycle[i])
                    canon = tuple(cycle[m:] + cycle[:m])
                    # Count how many contiguous repetitions of this cycle edge appear at spacing k
                    reps = 1
                    pos = n - 1
                    while pos - k >= 0 and edges[pos - k] == (u, v):
                        # Verify intermediate steps also match the cycle
                        if edges[pos - k + 1 : pos + 1] == edges[n - k : n]:
                            reps += 1
                            pos -= k
                        else:
                            break
                    if reps >= 2:
                        return canon, reps
                break
            if pu in visited:
                # Re-entered an internal hub vertex before closing at v (e.g. ABACDABEF): not a simple cycle
                break
            visited.add(pu)
            chain.append(pu)
            cur = pu

        # Secondary check: exact contiguous non-simple block repeat (e.g. figure-8 A->B->A->C repeated verbatim)
        for period in range(3, n // 2 + 1):
            if edges[n - period : n] == edges[n - 2 * period : n - period]:
                verts: list[str] = []
                for a, _ in edges[n - period : n]:
                    if a not in verts:
                        verts.append(a)
                reps = 2
                pos = n - 2 * period
                while pos - period >= 0 and edges[pos - period : pos] == edges[n - period : n]:
                    reps += 1
                    pos -= period
                return tuple(verts), reps

        return None

    def check(self, current_step: int) -> LoopVerdict:
        """Inspect the active contiguous tail of the buffer and return a loop verdict."""
        if not self._buffer:
            return LoopVerdict(False, "", [])

        if current_step - self._last_alerted_at < self._cooldown:
            return LoopVerdict(False, "", [])

        threshold = self._effective_threshold()
        u, v, last_sig, last_is_form = self._buffer[-1]

        # 1. Active self-loop (u == v)
        if u == v:
            streak, all_form, last_sig_repeats = self._tail_self_loops(u)
            if all_form and last_sig is not None:
                # Distinct form fields on one screen (even 8-15 fields) are progress;
                # only alert when the SAME field signature is filled repeatedly.
                if last_sig_repeats < threshold:
                    return LoopVerdict(False, "", [])
                eff_self_thresh = threshold
                effective_count = last_sig_repeats
            elif all_form and last_sig is None:
                # Unlabeled form inputs: allow generous multi-field headroom
                eff_self_thresh = max(threshold + 10, 12)
                effective_count = streak
            else:
                repeated_identical_action = (
                    len(self._buffer) >= 2
                    and not last_is_form
                    and last_sig is not None
                    and self._buffer[-2][:3] == (u, u, last_sig)
                )
                eff_self_thresh = threshold if repeated_identical_action else max(_SELF_LOOP_FAST_PATH, threshold + 1)
                effective_count = streak

            if effective_count < eff_self_thresh:
                return LoopVerdict(False, "", [])

            key = ("self_loop", (u,))
            escalation: Literal["warn", "force"] = (
                "force"
                if key == self._last_alerted_key or (not all_form and effective_count >= eff_self_thresh + 1)
                else "warn"
            )
            self._last_alerted_at = current_step
            self._last_alerted_key = key
            self._last_alerted_nodes = frozenset({u})
            return LoopVerdict(
                is_stuck=True,
                pattern_description=(
                    f"ты {effective_count} раз подряд оставался на одном экране — "
                    f"действие не меняет состояние приложения."
                ),
                suggested_strategies=["skip_step", "swipe_to_find", "cycle_break"],
                pattern_kind="self_loop",
                offending_ids=(u,),
                repeat_count=effective_count,
                escalation=escalation,
            )

        # 2a. Contiguous two-screen oscillation (A -> B -> A -> B...)
        pp_streak = self._tail_ping_pong_streak(u, v)
        min_pp_streak = max(3, 2 * threshold - 1)
        if pp_streak >= min_pp_streak:
            canon_pair = tuple(sorted((u, v)))
            key = ("ping_pong", canon_pair)
            escalation = "force" if key == self._last_alerted_key else "warn"
            self._last_alerted_at = current_step
            self._last_alerted_key = key
            self._last_alerted_nodes = frozenset(canon_pair)
            return LoopVerdict(
                is_stuck=True,
                pattern_description=(
                    f"ты {pp_streak} раз подряд прыгал между двумя экранами. "
                    f"Скорее всего, нужного элемента ни на одном из них нет."
                ),
                suggested_strategies=[
                    "skip_step",
                    "swipe_to_find",
                    "cycle_break",
                    "fuzzy_lookup",
                    "abandon_scenario",
                ],
                pattern_kind="ping_pong",
                offending_ids=canon_pair,
                repeat_count=pp_streak,
                escalation=escalation,
            )

        # 2b. Contiguous k-screen cycle (k >= 3, e.g. A -> B -> C -> A -> B...)
        detected = self._detect_contiguous_k_cycle(u, v)
        if detected is not None:
            cycle_nodes, reps = detected
            if reps >= threshold:
                key = ("repeat_edge", cycle_nodes)
                escalation = "force" if key == self._last_alerted_key else "warn"
                self._last_alerted_at = current_step
                self._last_alerted_key = key
                self._last_alerted_nodes = frozenset(cycle_nodes)
                description = (
                    f"обнаружен повторяющийся цикл из {len(cycle_nodes)} экранов "
                    f"(повторов перехода: {reps})."
                )
                return LoopVerdict(
                    is_stuck=True,
                    pattern_description=description,
                    suggested_strategies=[
                        "skip_step",
                        "swipe_to_find",
                        "cycle_break",
                        "fuzzy_lookup",
                        "abandon_scenario",
                    ],
                    pattern_kind="repeat_edge",
                    offending_ids=cycle_nodes,
                    repeat_count=reps,
                    escalation=escalation,
                )

        return LoopVerdict(False, "", [])


def _short(screen_id: object) -> str:
    s = str(screen_id)
    return s[:8] if len(s) > 8 else s


_STRATEGY_DESCRIPTIONS: dict[Strategy, str] = {
    "skip_step": (
        "skip_step — пропусти текущий шаг сценария и переходи к следующему. "
        "Используй, если шаг невозможно выполнить (нет нужного элемента)."
    ),
    "swipe_to_find": (
        "swipe_to_find — элемент может быть скрыт ниже видимой области. "
        "Сделай свайп вверх (action=\"swipe\", value=\"up\") и проверь снова."
    ),
    "cycle_break": (
        "cycle_break — выбери элемент, который ты ещё НЕ пробовал на этом "
        "экране, чтобы выйти из круга. Игнорируй кнопки навигации (Назад)."
    ),
    "fuzzy_lookup": (
        "fuzzy_lookup — ищи элемент по смыслу, а не по точному тексту. "
        "Например, «Выйти» может называться «Выход», «Logout», «Sign out»."
    ),
    "abandon_scenario": (
        "abandon_scenario — сценарий не подходит для этого приложения. "
        "Переключайся на свободное исследование, прекрати следовать сценарию."
    ),
}


def render_toolbox_for_prompt(strategies: list[Strategy], why: str) -> str:
    """Format the strategy toolbox as a prompt block. Returned text is
    appended to the system prompt the next time the LLM is asked for an
    action."""
    lines = [
        "",
        "## ⚠ ВНИМАНИЕ: похоже, ты застрял.",
        f"Причина: {why}",
        "",
        "Выбери ОДНУ из стратегий выхода и применяй её. Просто продолжать "
        "то же самое — не вариант:",
        "",
    ]
    for s in strategies:
        lines.append(f"- {_STRATEGY_DESCRIPTIONS[s]}")
    lines.append("")
    lines.append(
        "В поле reasoning КРАТКО объясни, какую стратегию ты выбрал и почему."
    )
    return "\n".join(lines)
