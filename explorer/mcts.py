"""PUCT (Polynomial Upper Confidence Tree) selection for the explorer.

This is the AlphaZero selection rule, adapted for app exploration where
"states" are screen IDs and "actions" are interactive elements on a screen.

    score(s, a) = Q(s, a) + c_puct * P(s, a) * sqrt(N(s)) / (1 + N(s, a))

Where:
    Q(s, a)  — exploitation: average reward from taking action a at state s.
               In our setting, reward = number of *new* screens discovered
               by the resulting transition (1 if it leads to a brand-new
               screen, 0 if it loops back to a known one).
    P(s, a)  — prior: probability that this action is worth trying. In MC
               mode this is uniform 1/n. In AI/Hybrid modes the LLM
               assigns it once when the screen is first encountered.
    N(s)     — total times state s has been visited.
    N(s, a)  — times action a has been picked from state s.
    c_puct   — exploration constant. Higher → more exploration.

Unlike full AlphaZero we do not perform tree-search rollouts inside the
selection step. The engine drives MCTS forward one real step at a time
against the simulator, and `backup()` updates Q and N after each
transition. This makes the algorithm a kind of "online MCTS" or "real
environment MCTS" — the simulator is the world model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class ActionStats:
    """Statistics for a single (state, action) pair."""

    visit_count: int = 0
    total_value: float = 0.0
    prior: float = 1.0  # set when the action is first registered
    family: str = ""  # optional UI family key for cross-screen First-Play Urgency

    @property
    def q_value(self) -> float:
        """Average value of this action so far. 0 if untried (FPU = 0)."""
        if self.visit_count == 0:
            return 0.0
        return self.total_value / self.visit_count


@dataclass
class StateStats:
    """All actions and their stats for one state."""

    visit_count: int = 0
    actions: dict[str, ActionStats] = field(default_factory=dict)


class PUCTSelector:
    """A single PUCTSelector instance lives for the duration of one exploration run.

    The engine calls:
        register_state(state_id, action_ids, priors=...)
            once per newly-encountered screen, to set up the action table
        select(state_id) -> action_id
            on every step, to pick what to try next
        backup(state_id, action_id, value)
            after each step, to update Q and N
    """

    def __init__(self, c_puct: float = 2.0, fpu_family_weight: float = 0.20):
        self.c_puct = c_puct
        self.fpu_family_weight = fpu_family_weight
        self._states: dict[str, StateStats] = {}
        # Empirical (count, total_reward) across UI action families so untried
        # actions benefit from accumulated Q via First-Play Urgency (FPU),
        # preventing PUCT from degenerating into static prior sorting when N(s,a)=0.
        self._family_stats: dict[str, list[float]] = {}

    # --- Registration --------------------------------------------------------

    def register_state(
        self,
        state_id: str,
        action_ids: list[str],
        priors: dict[str, float] | None = None,
        action_families: dict[str, str] | None = None,
    ) -> None:
        """Initialize the action table for a newly seen state.

        If `priors` is None, every action gets a uniform prior of 1/n
        (equivalent to plain UCB1). If priors are provided, missing actions
        fall back to uniform — this is forgiving when an LLM call returned
        only a subset of the elements.
        """
        if state_id in self._states:
            return  # idempotent: already registered

        n = max(len(action_ids), 1)
        uniform = 1.0 / n
        ss = StateStats()
        for action_id in action_ids:
            p = uniform
            if priors is not None and action_id in priors:
                p = max(priors[action_id], 0.0)
            fam = (action_families or {}).get(action_id, "")
            ss.actions[action_id] = ActionStats(prior=p, family=fam)

        # Normalize priors so they sum to 1 (PUCT assumes a probability dist).
        total = sum(a.prior for a in ss.actions.values())
        if total > 0:
            for a in ss.actions.values():
                a.prior /= total
        else:
            # All priors zero → fall back to uniform.
            for a in ss.actions.values():
                a.prior = uniform

        self._states[state_id] = ss

    def update_priors(
        self,
        state_id: str,
        priors: dict[str, float],
    ) -> None:
        """Update action priors on an already-registered state and renormalize.

        Allows the engine to start acting immediately with fast structural
        priors while an asynchronous LLM prior request completes in the
        background and refines future action selection on this screen.
        """
        ss = self._states.get(state_id)
        if ss is None or not ss.actions or not priors:
            return
        n = len(ss.actions)
        uniform = 1.0 / n
        for action_id, stats in ss.actions.items():
            if action_id in priors:
                stats.prior = max(priors[action_id], 0.0)
        total = sum(a.prior for a in ss.actions.values())
        if total > 0:
            for a in ss.actions.values():
                a.prior /= total
        else:
            for a in ss.actions.values():
                a.prior = uniform

    def scale_priors(self, matches, factor: float) -> None:
        """Multiply the prior of every action ``matches(action_id)`` accepts,
        in every known state, by ``factor``; renormalize each touched state.

        For priors that depend on global knowledge learned mid-run — e.g. a
        tab bar item stops being interesting everywhere once it was tapped.
        """
        for ss in self._states.values():
            hit = [a for aid, a in ss.actions.items() if matches(aid)]
            if not hit:
                continue
            for a in hit:
                a.prior *= factor
            total = sum(a.prior for a in ss.actions.values())
            if total > 0:
                for a in ss.actions.values():
                    a.prior /= total

    def add_action_if_missing(self, state_id: str, action_id: str) -> None:
        """Late-arriving action discovery (e.g., element appeared after a tap).

        Adds the action with a uniform prior derived from the current
        action set. Does not re-normalize existing priors aggressively;
        the small drift is acceptable for our purposes.
        """
        ss = self._states.get(state_id)
        if ss is None or action_id in ss.actions:
            return
        n = len(ss.actions) + 1
        new_prior = 1.0 / n
        ss.actions[action_id] = ActionStats(prior=new_prior)

    # --- Selection -----------------------------------------------------------

    def select(self, state_id: str, exclude: set[str] | None = None) -> str | None:
        """Pick the action with the highest PUCT score, breaking ties by lowest visit count.

        Returns None if the state is unknown or has no actions left to try.
        `exclude` lets the caller skip actions that are known to be unsafe
        right now (e.g., a "Logout" button on the auth screen).
        """
        ss = self._states.get(state_id)
        if ss is None or not ss.actions:
            return None

        excluded = exclude or set()
        sqrt_n = math.sqrt(max(ss.visit_count, 1))

        best_action: str | None = None
        best_score = float("-inf")
        best_visits = float("inf")

        for action_id, stats in ss.actions.items():
            if action_id in excluded:
                continue
            if stats.visit_count > 0:
                q_est = stats.q_value
            elif stats.family and stats.family in self._family_stats:
                f_cnt, f_tot = self._family_stats[stats.family]
                q_est = (f_tot / f_cnt) * self.fpu_family_weight if f_cnt > 0 else 0.0
            else:
                q_est = 0.0
            u = self.c_puct * stats.prior * sqrt_n / (1 + stats.visit_count)
            score = q_est + u

            # Tie-breaker: prefer the less-visited action.
            if score > best_score or (
                score == best_score and stats.visit_count < best_visits
            ):
                best_score = score
                best_visits = stats.visit_count
                best_action = action_id

        return best_action

    # --- Backup --------------------------------------------------------------

    def backup(self, state_id: str, action_id: str, value: float) -> None:
        """Record the outcome of taking action_id from state_id.

        `value` is the reward signal: 1.0 if the transition led to a brand-new
        screen, 0.0 if it looped back to a known screen. The engine may also
        pass partial credit for "interesting" things like a modal opening.
        """
        ss = self._states.get(state_id)
        if ss is None or action_id not in ss.actions:
            return
        ss.visit_count += 1
        action_stats = ss.actions[action_id]
        action_stats.visit_count += 1
        action_stats.total_value += value
        if action_stats.family:
            self.record_family_outcome(action_stats.family, value)

    def record_family_outcome(self, family: str, value: float) -> None:
        """Accumulate empirical discovery reward for a UI action family."""
        if not family:
            return
        entry = self._family_stats.get(family)
        if entry is None:
            self._family_stats[family] = [1.0, float(value)]
        else:
            entry[0] += 1.0
            entry[1] += float(value)

    def family_mean_value(self, family: str) -> float:
        entry = self._family_stats.get(family)
        if not entry or entry[0] <= 0:
            return 0.0
        return entry[1] / entry[0]

    def state_mean_value(self, state_id: str) -> float:
        """Empirical mean reward across executed actions on ``state_id``."""
        ss = self._states.get(state_id)
        if ss is None or ss.visit_count <= 0:
            return 0.0
        tot_visits = sum(a.visit_count for a in ss.actions.values())
        if tot_visits <= 0:
            return 0.0
        tot_val = sum(a.total_value for a in ss.actions.values())
        return tot_val / tot_visits

    def adjust_value(self, state_id: str, action_id: str, delta: float) -> None:
        """Adjust total_value of an already-recorded visit (e.g. async RewardCritic upgrade)."""
        ss = self._states.get(state_id)
        if ss is None or action_id not in ss.actions:
            return
        ss.actions[action_id].total_value += delta

    # --- Inspection ----------------------------------------------------------

    def stats_for(self, state_id: str) -> StateStats | None:
        return self._states.get(state_id)

    def has_state(self, state_id: str) -> bool:
        return state_id in self._states

    def known_states(self) -> list[str]:
        return list(self._states.keys())
