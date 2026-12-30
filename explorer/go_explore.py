"""Go-Explore frontier archive (Ecoffet et al, 2019).

The role of this archive in our PUCT loop:

    PUCT does the local exploration well — it picks the best action for
    the current screen. But it has no global memory of "screens I should
    come back to". Without that, the explorer can spend all its budget
    rummaging in one corner of the app while ignoring an obvious unopened
    Login button on the home screen.

    Go-Explore solves this by maintaining an archive of the most
    interesting *frontier* states — states with untried actions remaining,
    weighted by how rarely they have been visited so far. When the engine
    detects it has stalled (no new screens discovered for K steps), it
    asks the archive for the best frontier state and replays the known
    path to get back there before resuming PUCT exploration.

    score(s) = unexplored_action_count(s) * (1 / visit_count(s)^alpha)

The alpha controls how strongly we punish over-visited states. alpha = 0
means raw unexplored count; alpha = 1 means we strictly prefer rarely
visited states. The default 0.5 is a balance.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FrontierRecord:
    """A snapshot of one screen's frontier status.

    Updated each time the engine visits the screen, so visit_count and
    explored_actions stay in sync with the live PUCT statistics.
    """

    state_id: str
    total_actions: int
    explored_actions: int
    visit_count: int
    session_drop_only: bool = False
    # Universal exit-cost estimate (in step-equivalents) required to leave this
    # state after visiting it: 0.0 when a known graph return route exists, 0.5
    # when a live Back/Cancel button exists, higher when leaving requires app
    # relaunch (+ re-authentication).
    exit_cost: float = 0.0
    # Empirical PUCT discovery yield on this state (mean Q in [-0.5, 1.0]).
    mean_reward: float = 0.0

    @property
    def unexplored_count(self) -> int:
        return max(self.total_actions - self.explored_actions, 0)


class GoExploreArchive:
    """An online frontier archive. Updated incrementally by the engine."""

    def __init__(self, alpha: float = 0.5):
        if alpha < 0 or alpha > 1:
            raise ValueError("alpha must be in [0, 1]")
        self.alpha = alpha
        self._records: dict[str, FrontierRecord] = {}

    # --- Maintenance ---------------------------------------------------------

    def update(
        self,
        state_id: str,
        total_actions: int,
        explored_actions: int,
        visit_count: int,
        session_drop_only: bool = False,
        exit_cost: float = 0.0,
        mean_reward: float = 0.0,
    ) -> None:
        """Replace the snapshot for one state.

        Called after each engine step for the *current* screen, with the
        latest counts pulled from the PUCT selector.
        """
        self._records[state_id] = FrontierRecord(
            state_id=state_id,
            total_actions=total_actions,
            explored_actions=explored_actions,
            visit_count=max(visit_count, 1),
            session_drop_only=session_drop_only,
            exit_cost=max(0.0, float(exit_cost)),
            mean_reward=float(mean_reward),
        )

    def remove(self, state_id: str) -> None:
        """Drop a state from the archive (e.g., when it has no untried actions left)."""
        self._records.pop(state_id, None)

    def get(self, state_id: str) -> FrontierRecord | None:
        """Return the current frontier record for ``state_id``, if present."""
        return self._records.get(state_id)

    # --- Queries -------------------------------------------------------------

    def best_frontier(
        self,
        exclude_current: str | None = None,
        distances: dict[str, int] | None = None,
        exclude_states: set[str] | None = None,
        relaunch_cost: float = 6.0,
        budget_pressure: float = 1.0,
    ) -> FrontierRecord | None:
        """Return the highest-scoring frontier state (excluding `exclude_current`).

        Accounts for:
          - ``distances``: graph hops from ``exclude_current`` (unreached states
            pay ``max(relaunch_cost, 12.0)`` when no direct path exists);
          - ``exit_cost``: cost of escaping the candidate state *after* visiting
            it when other frontiers will still remain (scaled by ``budget_pressure``
            so short step budgets prioritize immediate coverage over deferral);
          - ``session_drop_only``: defers logout / destructive session-ending
            actions until cheap-return states are done, scaled by ``budget_pressure``;
          - ``mean_reward``: boosts high-yield hubs discovered by PUCT over
            screens whose prior taps mostly produced self-loops.
        """
        candidates = [
            rec for rec in self._records.values()
            if rec.state_id != exclude_current
            and (not exclude_states or rec.state_id not in exclude_states)
            and rec.unexplored_count > 0
        ]
        if not candidates:
            return None

        bp = min(1.0, max(0.0, float(budget_pressure)))
        multiple_frontiers = len(candidates) > 1
        fallback_hops = max(float(relaunch_cost) * 4.5, 28.0)

        best: FrontierRecord | None = None
        best_score = -1.0

        for record in candidates:
            score = record.unexplored_count * (1.0 / (record.visit_count**self.alpha))
            # Connect PUCT empirical Q to Go-Explore frontier ranking
            q_mult = max(0.45, min(1.45, 1.0 + 0.30 * record.mean_reward))
            score *= q_mult
            if record.session_drop_only:
                # Smoothly relax deferral when remaining step budget is tight (bp -> 0)
                drop_factor = 1.0 - 0.85 * bp
                score *= drop_factor
            effective_hops = 0.0
            if distances is not None:
                effective_hops += float(distances.get(record.state_id, fallback_hops))
            if multiple_frontiers and record.exit_cost > 0.0 and bp > 0.0:
                # Visiting a trap / no-return state while other frontiers remain
                # forces paying record.exit_cost afterwards to escape it.
                effective_hops += record.exit_cost * bp
            if effective_hops > 0.0:
                score /= 1.0 + 0.35 * effective_hops
            if score > best_score:
                best_score = score
                best = record

        return best

    def has_frontier(self) -> bool:
        return any(rec.unexplored_count > 0 for rec in self._records.values())

    def size(self) -> int:
        return len(self._records)

    def frontier_size(self) -> int:
        return sum(1 for rec in self._records.values() if rec.unexplored_count > 0)

    def snapshot(self) -> list[FrontierRecord]:
        """Return all records for inspection / serialization."""
        return list(self._records.values())
