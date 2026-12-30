"""Multi-device shared-graph coordinator for parallel exploration (PER-905).

Allows N simulators/emulators — either in one process, across local worker
processes, or across a multi-host farm via Redis — to explore ONE application
state graph simultaneously without duplicating taps, frontier trips, or
template/variant nodes:

* **Atomic action claims** (``claim_action``) prevent two devices standing on
  the same screen (e.g. Home or a Tab root) from tapping the same unexplored
  control. Claims carry a TTL lease so a crashed device never strands an action.
* **Atomic frontier claims** (``claim_frontier`` / ``claimed_frontiers``)
  spread devices across distinct branches of the Go-Explore frontier.
* **Canonical variant/template deduplication**: when Worker B discovers a
  screen instance that ``is_variant`` / ``is_same_template`` of Worker A's
  earlier node, the coordinator maps it to Worker A's canonical ``screen_id``
  so all workers converge on a single clean graph.
* **Incremental delta stream** (in-memory + optional ``jsonl`` flock log for
  ``LocalSharedCoordinator``, Redis Streams ``XADD``/``XREAD`` for
  ``RedisSharedCoordinator``) keeps per-step sync O(new deltas), scaling to
  tens of thousands of steps.
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import logging
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol, Sequence, runtime_checkable

from explorer.analyzer import is_variant
from explorer.go_explore import FrontierRecord, GoExploreArchive
from explorer.mcts import PUCTSelector
from explorer.models import ActionType, AppGraph, GraphEdge, ScreenNode

logger = logging.getLogger("explorer.coordinator")

DEFAULT_ACTION_TTL_S = 45.0
DEFAULT_FRONTIER_TTL_S = 60.0


@runtime_checkable
class SharedGraphCoordinator(Protocol):
    """Protocol implemented by local and Redis-backed graph coordinators."""

    async def claim_step(self, max_total_steps: int | None = None) -> int | None: ...
    async def sync_into(
        self,
        graph: AppGraph,
        puct: PUCTSelector | None = None,
        archive: GoExploreArchive | None = None,
        register_node: Callable[[ScreenNode], None] | None = None,
        *,
        keypad_screens: Iterable[str] = (),
    ) -> int: ...
    async def resolve_canonical_node(self, node: ScreenNode) -> ScreenNode: ...
    async def publish_node(self, node: ScreenNode, worker_id: str) -> ScreenNode: ...
    async def publish_edge(self, edge: GraphEdge, worker_id: str) -> None: ...
    async def claim_action(
        self, screen_id: str, action_id: str, worker_id: str, ttl_s: float = DEFAULT_ACTION_TTL_S
    ) -> bool: ...
    async def claimed_actions(self, screen_id: str, exclude_worker: str) -> set[str]: ...
    async def claim_frontier(
        self, screen_id: str, worker_id: str, ttl_s: float = DEFAULT_FRONTIER_TTL_S
    ) -> bool: ...
    async def claimed_frontiers(self, exclude_worker: str) -> set[str]: ...
    async def release_worker(self, worker_id: str) -> None: ...


def _edge_dedup_key(edge: GraphEdge) -> tuple[str, str, str]:
    return (edge.source_screen_id, edge.target_screen_id, edge.action.signature())


def _live_reachable_from(graph: AppGraph, start_id: str) -> set[str]:
    """Return screen IDs reachable from ``start_id`` over live non-stale navigable edges."""
    if not start_id or start_id not in graph.nodes:
        return set()
    seen: set[str] = {start_id}
    q: deque[str] = deque([start_id])
    while q:
        cur = q.popleft()
        for edge in graph.outgoing_edges(cur):
            if not edge.navigable or edge.dead or edge.stale:
                continue
            tgt = edge.target_screen_id
            if tgt not in seen and tgt in graph.nodes:
                seen.add(tgt)
                q.append(tgt)
    return seen


def _relaunch_cost_for_graph(
    graph: AppGraph,
    keypad_screens: Iterable[str] = (),
) -> float:
    """Mirror ``ExplorationEngine._relaunch_cost`` over ``graph``."""
    kp = set(keypad_screens)
    base = 3.0
    for lid in graph.launch_screens:
        if lid in kp:
            return base + 3.0
        for e in graph.outgoing_edges(lid):
            if e.navigable and e.action.action_type == ActionType.INPUT:
                return base + 3.0
    return base


def _has_exit_affordance_for_node(node: ScreenNode) -> bool:
    """Mirror ``ExplorationEngine._has_exit_affordance`` over ``node``."""
    from explorer.engine import _CANCEL_CONFIRM_RE, _is_narrow_nav_back

    for el in node.interactive_elements:
        if _is_narrow_nav_back(el):
            return True
        lbl = (el.label or "").strip()
        if lbl and _CANCEL_CONFIRM_RE.match(lbl):
            return True
    return False


def _sync_archive_for_graph(
    graph: AppGraph,
    puct: PUCTSelector | None,
    archive: GoExploreArchive,
    touched_screens: set[str],
    *,
    keypad_screens: Iterable[str] = (),
) -> None:
    """Refresh Go-Explore ``FrontierRecord``s after coordinator delta sync without
    clobbering ``exit_cost``, ``mean_reward``, or ``session_drop_only`` (W7 / A09).

    Preserves local/pre-computed values while legitimately recomputing them
    whenever newly synced graph topology or action exhaustion changes the truth
    (matching single-worker ``ExplorationEngine._update_archive_for``).
    """
    if not touched_screens:
        return
    from explorer.engine import _is_logout_or_session_drop

    prev_records: dict[str, FrontierRecord | None] = {
        sid: archive.get(sid)
        for sid in (set(archive._records.keys()) | set(touched_screens))
    }

    # Pass 1: refresh action counts, visit_count, session_drop_only, and mean_reward
    # across all touched screens so active frontier membership is exact for Pass 2.
    for sid in touched_screens:
        n = graph.nodes.get(sid)
        if n is None:
            continue
        prev = prev_records.get(sid)
        ss = puct.stats_for(sid) if puct is not None else None
        puct_state_visits = ss.visit_count if ss is not None else 0
        puct_action_visits = (
            sum(a.visit_count for a in ss.actions.values())
            if ss is not None
            else 0
        )
        visits = (
            max(puct_state_visits, prev.visit_count, 1)
            if prev is not None
            else max(puct_state_visits, 1)
        )

        raw_total = len(n.interactive_elements)
        unexplored_els = graph.get_unexplored_actions(sid)
        unexplored = len(unexplored_els)
        if raw_total == 0 and prev is not None and prev.total_actions > 0:
            total = prev.total_actions
            explored = prev.explored_actions
            has_remaining = prev.unexplored_count > 0
        else:
            total = raw_total
            explored = max(total - unexplored, 0)
            has_remaining = unexplored > 0

        computed_drop_only = bool(unexplored_els) and all(
            _is_logout_or_session_drop(el, n.interactive_elements)
            for el in unexplored_els
        )
        if not has_remaining:
            drop_only = False
        elif computed_drop_only:
            drop_only = True
        elif (
            prev is not None
            and prev.session_drop_only
            and raw_total <= prev.total_actions
        ):
            # Subset monotonicity: removing explored actions without adding new
            # controls preserves session_drop_only on any non-empty remainder.
            drop_only = True
        else:
            drop_only = False

        if (
            puct is not None
            and puct_action_visits > 0
            and (prev is None or puct_state_visits >= prev.visit_count)
        ):
            mean_reward = puct.state_mean_value(sid)
        elif prev is not None:
            mean_reward = prev.mean_reward
        else:
            mean_reward = 0.0

        archive.update(
            state_id=sid,
            total_actions=total,
            explored_actions=explored,
            visit_count=visits,
            session_drop_only=drop_only,
            exit_cost=prev.exit_cost if prev is not None else 0.0,
            mean_reward=mean_reward,
        )

    # Pass 2: refresh exit_cost across touched and active frontier records now
    # that frontier unexplored_count values reflect the newly synced graph.
    active_frontiers = {
        fid for fid, rec in archive._records.items() if rec.unexplored_count > 0
    }
    rel = _relaunch_cost_for_graph(graph, keypad_screens)
    for sid in set(touched_screens) | set(archive._records.keys()):
        n = graph.nodes.get(sid)
        rec = archive.get(sid)
        if n is None or rec is None:
            continue
        prev = prev_records.get(sid)
        other_frontiers = active_frontiers - {sid}
        has_escape_route = False
        if other_frontiers:
            reach = _live_reachable_from(graph, sid)
            has_escape_route = any(fid in reach for fid in other_frontiers)

        if has_escape_route:
            exit_cost = 0.0
        else:
            if sid in graph.back_futile:
                computed_exit = rel
            elif _has_exit_affordance_for_node(n):
                computed_exit = 0.5
            elif sid in graph.launch_screens:
                computed_exit = 0.0
            else:
                computed_exit = round(0.65 * rel, 2)
            exit_cost = (
                max(computed_exit, prev.exit_cost)
                if prev is not None
                else computed_exit
            )

        if rec.exit_cost != exit_cost:
            archive.update(
                state_id=sid,
                total_actions=rec.total_actions,
                explored_actions=rec.explored_actions,
                visit_count=rec.visit_count,
                session_drop_only=rec.session_drop_only,
                exit_cost=exit_cost,
                mean_reward=rec.mean_reward,
            )


class LocalSharedCoordinator:
    """In-memory (and optional flock JSONL file-backed) coordinator for 1..N devices."""

    def __init__(
        self,
        app_bundle_id: str = "",
        journal_path: str | Path | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.app_bundle_id = app_bundle_id
        self._journal_path = Path(journal_path) if journal_path else None
        if self._journal_path is not None:
            self._journal_path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        self._lock = asyncio.Lock()

        self._nodes: dict[str, ScreenNode] = {}
        self._aliases: dict[str, str] = {}
        self._edges: list[GraphEdge] = []
        self._edge_keys: set[tuple[str, str, str]] = set()
        self._events: list[tuple[str, Any]] = []
        self._file_offset: int = 0

        # (screen_id, action_id) -> (worker_id, expires_at)
        self._action_claims: dict[tuple[str, str], tuple[str, float]] = {}
        # screen_id -> (worker_id, expires_at)
        self._frontier_claims: dict[str, tuple[str, float]] = {}
        self._global_steps: int = 0
        # Weak/instance cursors keyed by id(graph)
        self._cursors: dict[int, int] = {}

    def _purge_expired(self, now: float) -> None:
        expired_act = [k for k, (_, exp) in self._action_claims.items() if exp <= now]
        for k in expired_act:
            self._action_claims.pop(k, None)
        expired_front = [k for k, (_, exp) in self._frontier_claims.items() if exp <= now]
        for k in expired_front:
            self._frontier_claims.pop(k, None)

    def _append_journal(self, kind: str, payload: dict[str, Any]) -> None:
        if self._journal_path is None:
            return
        line = json.dumps({"kind": kind, "data": payload}, ensure_ascii=False) + "\n"
        with self._journal_path.open("a", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                fh.write(line)
                fh.flush()
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def _pull_journal_unlocked(self) -> None:
        if self._journal_path is None or not self._journal_path.exists():
            return
        with self._journal_path.open("r", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
            try:
                fh.seek(self._file_offset)
                chunk = fh.read()
                self._file_offset = fh.tell()
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        for line in chunk.splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = rec.get("kind")
            data = rec.get("data") or {}
            if kind == "node":
                node = ScreenNode.model_validate(data)
                if node.screen_id not in self._nodes:
                    self._nodes[node.screen_id] = node
                    self._events.append(("node", node))
            elif kind == "edge":
                edge = GraphEdge.model_validate(data)
                key = _edge_dedup_key(edge)
                if key not in self._edge_keys:
                    self._edge_keys.add(key)
                    self._edges.append(edge)
                    self._events.append(("edge", edge))

    async def claim_step(self, max_total_steps: int | None = None) -> int | None:
        async with self._lock:
            if max_total_steps is not None and self._global_steps >= max_total_steps:
                return None
            self._global_steps += 1
            return self._global_steps

    def _canonical_id_unlocked(self, node: ScreenNode) -> str:
        if node.screen_id in self._nodes:
            return node.screen_id
        if node.screen_id in self._aliases:
            return self._aliases[node.screen_id]
        for existing_id, existing in self._nodes.items():
            if is_variant(node, existing):
                self._aliases[node.screen_id] = existing_id
                return existing_id
        return node.screen_id

    async def resolve_canonical_node(self, node: ScreenNode) -> ScreenNode:
        async with self._lock:
            self._pull_journal_unlocked()
            cid = self._canonical_id_unlocked(node)
            if cid != node.screen_id and cid in self._nodes:
                return self._nodes[cid]
            return node

    async def publish_node(self, node: ScreenNode, worker_id: str) -> ScreenNode:
        async with self._lock:
            self._pull_journal_unlocked()
            cid = self._canonical_id_unlocked(node)
            if cid in self._nodes:
                return self._nodes[cid]
            self._nodes[node.screen_id] = node
            self._events.append(("node", node))
            self._append_journal("node", node.model_dump(mode="json"))
            return node

    async def publish_edge(self, edge: GraphEdge, worker_id: str) -> None:
        async with self._lock:
            src = self._aliases.get(edge.source_screen_id, edge.source_screen_id)
            dst = self._aliases.get(edge.target_screen_id, edge.target_screen_id)
            if src != edge.source_screen_id or dst != edge.target_screen_id:
                edge = edge.model_copy(update={"source_screen_id": src, "target_screen_id": dst})
            # Release any matching claim on the source screen
            to_drop = [
                k for k, (owner, _) in self._action_claims.items()
                if k[0] == src and owner == worker_id
            ]
            for k in to_drop:
                self._action_claims.pop(k, None)
            key = _edge_dedup_key(edge)
            if key in self._edge_keys:
                return
            self._edge_keys.add(key)
            self._edges.append(edge)
            self._events.append(("edge", edge))
            self._append_journal("edge", edge.model_dump(mode="json"))

    async def mark_edge_lost(self, edge: GraphEdge, lost_note: str = "lost_to_app_switch") -> None:
        """Mark a previously published self-loop edge as swallowed by a late external-app switch."""
        async with self._lock:
            src = self._aliases.get(edge.source_screen_id, edge.source_screen_id)
            dst = self._aliases.get(edge.target_screen_id, edge.target_screen_id)
            key = (src, dst, edge.action.signature())
            changed = False
            for e in self._edges:
                if _edge_dedup_key(e) == key and e.notes != lost_note:
                    e.notes = lost_note
                    changed = True
            if changed:
                self._events.append(("lost_edge", (key, lost_note)))

    async def sync_into(
        self,
        graph: AppGraph,
        puct: PUCTSelector | None = None,
        archive: GoExploreArchive | None = None,
        register_node: Callable[[ScreenNode], None] | None = None,
        *,
        keypad_screens: Iterable[str] = (),
    ) -> int:
        async with self._lock:
            self._pull_journal_unlocked()
            gid = id(graph)
            cursor = self._cursors.get(gid, 0)
            deltas = self._events[cursor:]
            self._cursors[gid] = len(self._events)

        applied = 0
        touched_screens: set[str] = set()
        for kind, item in deltas:
            if kind == "node":
                node: ScreenNode = item
                if node.screen_id not in graph.nodes:
                    graph.add_node(node.model_copy(deep=True))
                    if register_node is not None:
                        register_node(graph.nodes[node.screen_id])
                    touched_screens.add(node.screen_id)
                    applied += 1
            elif kind == "edge":
                edge: GraphEdge = item
                existing = any(
                    _edge_dedup_key(e) == _edge_dedup_key(edge)
                    for e in graph.outgoing_edges(edge.source_screen_id)
                )
                if not existing:
                    graph.add_edge(edge.model_copy(deep=True))
                    touched_screens.add(edge.source_screen_id)
                    touched_screens.add(edge.target_screen_id)
                    applied += 1
            elif kind == "lost_edge":
                key, lost_note = item
                for e in graph.outgoing_edges(key[0]):
                    if _edge_dedup_key(e) == key and e.notes != lost_note:
                        e.notes = lost_note
                        touched_screens.add(key[0])
                        applied += 1

        if archive is not None:
            _sync_archive_for_graph(
                graph,
                puct,
                archive,
                touched_screens,
                keypad_screens=keypad_screens,
            )
        return applied

    async def claim_action(
        self,
        screen_id: str,
        action_id: str,
        worker_id: str,
        ttl_s: float = DEFAULT_ACTION_TTL_S,
    ) -> bool:
        async with self._lock:
            now = self._clock()
            self._purge_expired(now)
            cid = self._aliases.get(screen_id, screen_id)
            key = (cid, action_id)
            holder = self._action_claims.get(key)
            if holder is not None and holder[0] != worker_id:
                return False
            self._action_claims[key] = (worker_id, now + ttl_s)
            return True

    async def claimed_actions(self, screen_id: str, exclude_worker: str) -> set[str]:
        async with self._lock:
            now = self._clock()
            self._purge_expired(now)
            cid = self._aliases.get(screen_id, screen_id)
            return {
                act_id
                for (sid, act_id), (owner, _) in self._action_claims.items()
                if sid == cid and owner != exclude_worker
            }

    async def claim_frontier(
        self,
        screen_id: str,
        worker_id: str,
        ttl_s: float = DEFAULT_FRONTIER_TTL_S,
    ) -> bool:
        async with self._lock:
            now = self._clock()
            self._purge_expired(now)
            cid = self._aliases.get(screen_id, screen_id)
            # Release previous frontier held by this worker before claiming a new one
            prev = [s for s, (owner, _) in self._frontier_claims.items() if owner == worker_id and s != cid]
            for s in prev:
                self._frontier_claims.pop(s, None)
            holder = self._frontier_claims.get(cid)
            if holder is not None and holder[0] != worker_id:
                return False
            self._frontier_claims[cid] = (worker_id, now + ttl_s)
            return True

    async def claimed_frontiers(self, exclude_worker: str) -> set[str]:
        async with self._lock:
            now = self._clock()
            self._purge_expired(now)
            return {
                sid for sid, (owner, _) in self._frontier_claims.items() if owner != exclude_worker
            }

    async def release_worker(self, worker_id: str) -> None:
        async with self._lock:
            for k in [k for k, (w, _) in self._action_claims.items() if w == worker_id]:
                self._action_claims.pop(k, None)
            for k in [k for k, (w, _) in self._frontier_claims.items() if w == worker_id]:
                self._frontier_claims.pop(k, None)

    def merged_graph(self) -> AppGraph:
        """Build a clean snapshot AppGraph containing all canonical nodes and edges."""
        g = AppGraph(app_bundle_id=self.app_bundle_id)
        for node in self._nodes.values():
            g.add_node(node.model_copy(deep=True))
        for edge in self._edges:
            g.add_edge(edge.model_copy(deep=True))
        return g


class RedisSharedCoordinator:
    """Distributed coordinator backed by Redis Streams + NX TTL leases.

    Designed for multi-host farms (1,000+ users / 8–32 parallel devices on one
    50,000-step banking or e-commerce crawl). Works identically on-prem (local
    Redis container in ``testing-agent-infra``) and in cloud deployments.
    """

    def __init__(
        self,
        group_id: str,
        redis_url: str = "redis://localhost:6379/0",
        app_bundle_id: str = "",
        redis_client: Any = None,
    ) -> None:
        self.group_id = group_id
        self.redis_url = redis_url
        self.app_bundle_id = app_bundle_id
        self._redis = redis_client
        self._prefix = f"ta:coord:{group_id}"
        self._stream_key = f"{self._prefix}:events"
        self._steps_key = f"{self._prefix}:steps"
        self._nodes: dict[str, ScreenNode] = {}
        self._aliases: dict[str, str] = {}
        self._edge_keys: set[tuple[str, str, str]] = set()
        self._stream_cursor: str = "0-0"
        self._graph_events: list[tuple[str, Any]] = []
        self._cursors: dict[int, int] = {}

    async def _conn(self):
        if self._redis is None:
            import redis.asyncio as aioredis
            self._redis = aioredis.from_url(self.redis_url, decode_responses=True)
        return self._redis

    async def aclose(self) -> None:
        if self._redis is not None:
            await self._redis.aclose()
            self._redis = None

    async def claim_step(self, max_total_steps: int | None = None) -> int | None:
        r = await self._conn()
        val = int(await r.incr(self._steps_key))
        if max_total_steps is not None and val > max_total_steps:
            await r.decr(self._steps_key)
            return None
        return val

    async def _pull_stream(self) -> None:
        r = await self._conn()
        entries = await r.xread({self._stream_key: self._stream_cursor}, count=500)
        for _stream, rows in entries or []:
            for entry_id, fields in rows:
                self._stream_cursor = entry_id
                kind = fields.get("kind")
                raw = fields.get("payload")
                if not raw:
                    continue
                data = json.loads(raw)
                if kind == "node":
                    node = ScreenNode.model_validate(data)
                    if node.screen_id not in self._nodes:
                        cid = next(
                            (eid for eid, ex in self._nodes.items() if is_variant(node, ex)),
                            node.screen_id,
                        )
                        if cid == node.screen_id:
                            self._nodes[node.screen_id] = node
                            self._graph_events.append(("node", node))
                        else:
                            self._aliases[node.screen_id] = cid
                elif kind == "edge":
                    edge = GraphEdge.model_validate(data)
                    src = self._aliases.get(edge.source_screen_id, edge.source_screen_id)
                    dst = self._aliases.get(edge.target_screen_id, edge.target_screen_id)
                    if src != edge.source_screen_id or dst != edge.target_screen_id:
                        edge = edge.model_copy(update={"source_screen_id": src, "target_screen_id": dst})
                    key = _edge_dedup_key(edge)
                    if key not in self._edge_keys:
                        self._edge_keys.add(key)
                        self._graph_events.append(("edge", edge))

    async def resolve_canonical_node(self, node: ScreenNode) -> ScreenNode:
        await self._pull_stream()
        if node.screen_id in self._nodes:
            return self._nodes[node.screen_id]
        if node.screen_id in self._aliases:
            return self._nodes[self._aliases[node.screen_id]]
        for eid, ex in self._nodes.items():
            if is_variant(node, ex):
                self._aliases[node.screen_id] = eid
                return ex
        return node

    async def publish_node(self, node: ScreenNode, worker_id: str) -> ScreenNode:
        canonical = await self.resolve_canonical_node(node)
        if canonical.screen_id in self._nodes:
            return canonical
        r = await self._conn()
        node_key = f"{self._prefix}:node:{node.screen_id}"
        payload = json.dumps(node.model_dump(mode="json"), ensure_ascii=False)
        won = await r.set(node_key, worker_id, nx=True, ex=86400)
        if won:
            await r.xadd(self._stream_key, {"kind": "node", "payload": payload, "worker": worker_id})
            self._nodes[node.screen_id] = node
            self._graph_events.append(("node", node))
            return node
        await self._pull_stream()
        return self._nodes.get(node.screen_id, node)

    async def publish_edge(self, edge: GraphEdge, worker_id: str) -> None:
        src = self._aliases.get(edge.source_screen_id, edge.source_screen_id)
        dst = self._aliases.get(edge.target_screen_id, edge.target_screen_id)
        if src != edge.source_screen_id or dst != edge.target_screen_id:
            edge = edge.model_copy(update={"source_screen_id": src, "target_screen_id": dst})
        key = _edge_dedup_key(edge)
        if key in self._edge_keys:
            return
        r = await self._conn()
        payload = json.dumps(edge.model_dump(mode="json"), ensure_ascii=False)
        await r.xadd(self._stream_key, {"kind": "edge", "payload": payload, "worker": worker_id})
        self._edge_keys.add(key)
        self._graph_events.append(("edge", edge))

    async def sync_into(
        self,
        graph: AppGraph,
        puct: PUCTSelector | None = None,
        archive: GoExploreArchive | None = None,
        register_node: Callable[[ScreenNode], None] | None = None,
        *,
        keypad_screens: Iterable[str] = (),
    ) -> int:
        await self._pull_stream()
        gid = id(graph)
        cursor = self._cursors.get(gid, 0)
        deltas = self._graph_events[cursor:]
        self._cursors[gid] = len(self._graph_events)
        applied = 0
        touched: set[str] = set()
        for kind, item in deltas:
            if kind == "node" and item.screen_id not in graph.nodes:
                graph.add_node(item.model_copy(deep=True))
                if register_node is not None:
                    register_node(graph.nodes[item.screen_id])
                touched.add(item.screen_id)
                applied += 1
            elif kind == "edge":
                existing = any(
                    _edge_dedup_key(e) == _edge_dedup_key(item)
                    for e in graph.outgoing_edges(item.source_screen_id)
                )
                if not existing:
                    graph.add_edge(item.model_copy(deep=True))
                    touched.add(item.source_screen_id)
                    touched.add(item.target_screen_id)
                    applied += 1
        if archive is not None:
            _sync_archive_for_graph(
                graph,
                puct,
                archive,
                touched,
                keypad_screens=keypad_screens,
            )
        return applied

    async def claim_action(
        self,
        screen_id: str,
        action_id: str,
        worker_id: str,
        ttl_s: float = DEFAULT_ACTION_TTL_S,
    ) -> bool:
        r = await self._conn()
        cid = self._aliases.get(screen_id, screen_id)
        key = f"{self._prefix}:act:{cid}:{action_id}"
        cur = await r.get(key)
        if cur == worker_id:
            await r.expire(key, max(1, int(ttl_s)))
            return True
        ok = await r.set(key, worker_id, nx=True, ex=max(1, int(ttl_s)))
        return bool(ok)

    async def claimed_actions(self, screen_id: str, exclude_worker: str) -> set[str]:
        r = await self._conn()
        cid = self._aliases.get(screen_id, screen_id)
        prefix = f"{self._prefix}:act:{cid}:"
        out: set[str] = set()
        for key in await r.keys(f"{prefix}*"):
            owner = await r.get(key)
            if owner and owner != exclude_worker:
                out.add(key[len(prefix):])
        return out

    async def claim_frontier(
        self,
        screen_id: str,
        worker_id: str,
        ttl_s: float = DEFAULT_FRONTIER_TTL_S,
    ) -> bool:
        r = await self._conn()
        cid = self._aliases.get(screen_id, screen_id)
        key = f"{self._prefix}:front:{cid}"
        cur = await r.get(key)
        if cur == worker_id:
            await r.expire(key, max(1, int(ttl_s)))
            return True
        ok = await r.set(key, worker_id, nx=True, ex=max(1, int(ttl_s)))
        return bool(ok)

    async def claimed_frontiers(self, exclude_worker: str) -> set[str]:
        r = await self._conn()
        prefix = f"{self._prefix}:front:"
        out: set[str] = set()
        for key in await r.keys(f"{prefix}*"):
            owner = await r.get(key)
            if owner and owner != exclude_worker:
                out.add(key[len(prefix):])
        return out

    async def release_worker(self, worker_id: str) -> None:
        r = await self._conn()
        for pattern in (f"{self._prefix}:act:*", f"{self._prefix}:front:*"):
            for key in await r.keys(pattern):
                if await r.get(key) == worker_id:
                    await r.delete(key)


async def run_parallel_exploration(
    controllers: Sequence[Any],
    app_bundle_id: str,
    *,
    total_steps: int = 1000,
    output_dir: str | Path = "explorer_output",
    coordinator: SharedGraphCoordinator | None = None,
    **engine_kwargs: Any,
) -> AppGraph:
    """Explore ``app_bundle_id`` across ``len(controllers)`` devices in parallel
    against one shared ``AppGraph`` and ``total_steps`` combined budget."""
    from explorer.engine import ExplorationEngine

    if not controllers:
        raise ValueError("controllers must not be empty")

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    coord = coordinator or LocalSharedCoordinator(
        app_bundle_id=app_bundle_id,
        journal_path=out_root / "shared_events.jsonl",
    )

    engines: list[ExplorationEngine] = []
    for idx, ctrl in enumerate(controllers):
        wid = f"worker-{idx}-{uuid.uuid4().hex[:6]}"
        eng = ExplorationEngine(
            controller=ctrl,
            app_bundle_id=app_bundle_id,
            output_dir=str(out_root / f"slot_{idx}"),
            max_steps=total_steps,
            coordinator=coord,
            worker_id=wid,
            shared_max_steps=total_steps,
            **engine_kwargs,
        )
        engines.append(eng)

    graphs = await asyncio.gather(*(eng.run() for eng in engines))
    # Sync every worker's final deltas into slot 0's graph for export.
    merged = graphs[0]
    await coord.sync_into(merged)
    merged.save(str(out_root / "graph.json"))
    return merged
