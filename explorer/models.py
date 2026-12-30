"""Data models for the App Explorer graph."""

from __future__ import annotations

import json
import os
import uuid
from collections import deque
from datetime import datetime
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field, PrivateAttr


class ElementKind(StrEnum):
    BUTTON = "button"
    TEXT_FIELD = "text_field"
    SWITCH = "switch"
    LABEL = "label"
    IMAGE = "image"
    LINK = "link"
    OTHER = "other"


class ElementSnapshot(BaseModel):
    """Immutable snapshot of a single UI element on a screen."""

    kind: ElementKind
    element_type: str  # raw iOS type (e.g. "Button", "TextField")
    label: str | None = None
    value: str | None = None
    test_id: str | None = None  # maps to label on iOS (via accessibilityIdentifier)
    enabled: bool = True
    frame: dict | None = None  # {x, y, width, height}
    bounds_str: str | None = None  # "[x1,y1][x2,y2]"

    def get_center(self) -> tuple[int, int] | None:
        """Return (x, y) center of the element."""
        if self.frame:
            x = int(self.frame.get("x", 0) + self.frame.get("width", 0) / 2)
            y = int(self.frame.get("y", 0) + self.frame.get("height", 0) / 2)
            return (x, y)
        return None

    def uid(self) -> str:
        """Unique identifier for this element within a screen."""
        return f"{self.element_type}:{self.label or ''}:{self.test_id or ''}"


class ScreenDefect(BaseModel):
    """A sign of a defect seen on a captured screen (see screen_defects.py)."""

    kind: str  # "error_banner" | "unavailable" | "empty_with_data" | "stuck_loading"
    text: str  # the text (or element) that shows it
    severity: str = "error"  # "error" | "warning"
    screen_id: str = ""
    screen_name: str = ""


class ScreenNode(BaseModel):
    """A unique screen state in the app graph."""

    screen_id: str
    name: str = ""
    elements: list[ElementSnapshot] = Field(default_factory=list)
    interactive_elements: list[ElementSnapshot] = Field(default_factory=list)
    screenshot_b64: str | None = None
    first_seen: datetime = Field(default_factory=datetime.now)
    visit_count: int = 0
    app_label: str | None = None  # Application element's label
    is_modal: bool = False  # a sheet or alert covers the rest of the screen
    # Native-only fingerprint (without point-queried web elements), so transit
    # hops in replay_path can confirm a screen without scanning its web view.
    native_id: str = ""
    # Defect signs of this capture. The graph collects them into its own
    # ``defects`` field, so they are not saved with the node.
    defects: list[ScreenDefect] = Field(default_factory=list, exclude=True)


class ActionType(StrEnum):
    TAP = "tap"
    INPUT = "input"
    SWIPE = "swipe"
    BACK = "back"
    LAUNCH = "launch"


def _frame_key(frame: dict | None) -> str:
    if not frame:
        return ""
    return f"{int(frame.get('x', 0))},{int(frame.get('y', 0))}"


class ActionDetail(BaseModel):
    """Full description of an action that causes a transition."""

    action_type: ActionType
    target_label: str | None = None
    target_test_id: str | None = None
    target_frame: dict | None = None
    input_text: str | None = None
    input_category: str | None = None  # "valid", "empty", "overflow", "xss", etc.

    def signature(self) -> str:
        """Short string for dedup: (type, label, test_id, frame_pos, input_category)."""
        parts = [self.action_type]
        parts.append(self.target_label or "")
        parts.append(self.target_test_id or "")
        # Include frame position to disambiguate unlabeled elements
        if self.target_frame:
            parts.append(f"{int(self.target_frame.get('x',0))},{int(self.target_frame.get('y',0))}")
        if self.input_category:
            parts.append(self.input_category)
        return "|".join(parts)


# Note on the edges that close a written-off screen's actions: bookkeeping
# for "nothing left here", not taps.
WRITTEN_OFF_NOTE = "Written off untried"
UNREACHABLE_NOTE = "Below the end of scrolling"
EQUIVALENT_NOTE = "Covered by equivalence"
# A tap that went into another app's late launch animation, not into the app:
# it does not count as tried (see ExplorationEngine._lost_to_late_switch).
LOST_NOTE = "Lost to an app switch"
# Failed replays after which an edge is never used again (see GraphEdge.dead).
MAX_EDGE_FAILURES = 2
_NON_NAV_NOTES = frozenset({WRITTEN_OFF_NOTE, UNREACHABLE_NOTE, EQUIVALENT_NOTE, LOST_NOTE})


class GraphEdge(BaseModel):
    """A directed transition between two screen states."""

    edge_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    source_screen_id: str
    target_screen_id: str
    action: ActionDetail
    timestamp: datetime = Field(default_factory=datetime.now)
    success: bool = True
    notes: str = ""
    # Failed to replay: the element it taps is gone. One-shot screens leave
    # such edges behind (Wikipedia: «Enable location» answered once).
    stale: bool = False
    # Replays that failed on this edge since it last worked. At
    # MAX_EDGE_FAILURES it is dead: no path uses it, not even as the only
    # way (Wikipedia run 10: «Add some interests» was gone once the agent
    # had picked interests, and the edge failed 8 times in 4 trips).
    failures: int = 0

    @property
    def dead(self) -> bool:
        return self.failures >= MAX_EDGE_FAILURES

    @property
    def navigable(self) -> bool:
        """True iff this edge represents a confirmed cross-screen transition
        eligible for graph routing (excludes failed or bookkeeping edges)."""
        return (
            bool(self.success)
            and self.source_screen_id != self.target_screen_id
            and self.notes not in _NON_NAV_NOTES
            and not self.notes.startswith("blocked_by_safety:")
        )

    def replay_failed(self) -> None:
        self.stale = True
        self.failures += 1

    def replay_worked(self) -> None:
        self.stale = False
        self.failures = 0

class AppGraph(BaseModel):
    """Complete state machine graph of the explored app."""

    app_bundle_id: str
    nodes: dict[str, ScreenNode] = Field(default_factory=dict)
    edges: list[GraphEdge] = Field(default_factory=list)
    exploration_start: datetime = Field(default_factory=datetime.now)
    exploration_end: datetime | None = None
    total_actions: int = 0
    # Why exploration ended before the step budget, if it did.
    stop_reason: str | None = None
    # Human-readable login / authentication obstacles (e.g. required password
    # or OTP field skipped because no test_data credentials were provided).
    entry_blockers: list[str] = Field(default_factory=list)
    # Screens the app opened on after a (re)launch, oldest first.
    launch_screens: list[str] = Field(default_factory=list)
    # Screens the Back button did not leave when tried (tab roots): not
    # tried again, a trip from them goes straight to a relaunch. Per run,
    # not saved with the graph.
    back_futile: set[str] = Field(default_factory=set, exclude=True)
    # The edge the last replay failed on (its tap did not work, or the step
    # before it landed off the path), for the engine to mark stale and route
    # around. Per run, not saved.
    failed_edge: GraphEdge | None = Field(default=None, exclude=True)
    # Defect signs seen on captured screens, one per (screen, kind, text),
    # in the order they were first seen. A result of the run, like the
    # screens: they do not steer the exploration.
    defects: list[ScreenDefect] = Field(default_factory=list)
    _out_edges: dict[str, list[GraphEdge]] = PrivateAttr(default_factory=dict)
    _nav_out: dict[str, list[GraphEdge]] = PrivateAttr(default_factory=dict)
    _nav_edges: list[GraphEdge] = PrivateAttr(default_factory=list)
    _opened_pairs: set[tuple[str, str]] = PrivateAttr(default_factory=set)
    _indexed_len: int = PrivateAttr(default=-1)
    _indexed_list_id: int = PrivateAttr(default=-1)
    _journaled_edges: int = PrivateAttr(default=0)
    _journaled_nodes: dict[str, tuple[int, int]] = PrivateAttr(default_factory=dict)
    _journaled_launches: int = PrivateAttr(default=0)
    _journaled_defects: int = PrivateAttr(default=0)
    _steps_since_snapshot: int = PrivateAttr(default=0)

    def _ensure_index(self) -> None:
        """Keep per-source and non-self-loop edge indices in sync with ``self.edges``."""
        if self._indexed_list_id == id(self.edges) and self._indexed_len == len(self.edges):
            return
        out: dict[str, list[GraphEdge]] = {}
        nav_out: dict[str, list[GraphEdge]] = {}
        nav_edges: list[GraphEdge] = []
        opened: set[tuple[str, str]] = set()
        for e in self.edges:
            out.setdefault(e.source_screen_id, []).append(e)
            if e.navigable:
                opened.add((e.source_screen_id, e.target_screen_id))
                nav_out.setdefault(e.source_screen_id, []).append(e)
                nav_edges.append(e)
        self._out_edges = out
        self._nav_out = nav_out
        self._nav_edges = nav_edges
        self._opened_pairs = opened
        self._indexed_list_id = id(self.edges)
        self._indexed_len = len(self.edges)

    def invalidate_index(self) -> None:
        """Force ``_ensure_index`` to rebuild cached edge sets after an in-place edge update."""
        self._indexed_len = -1

    def outgoing_edges(self, screen_id: str) -> list[GraphEdge]:
        self._ensure_index()
        return self._out_edges.get(screen_id, [])

    def nav_edges(self) -> list[GraphEdge]:
        self._ensure_index()
        return self._nav_edges

    def record_defects(self, node: ScreenNode) -> None:
        """Keep the defect signs of a capture, once per screen and text."""
        if not node.defects:
            return
        known = self.nodes.get(node.screen_id)
        name = known.name if known and known.name else node.name
        seen = {(d.screen_id, d.kind, d.text) for d in self.defects}
        for defect in node.defects:
            key = (node.screen_id, defect.kind, defect.text)
            if key in seen:
                continue
            seen.add(key)
            self.defects.append(defect.model_copy(update={"screen_id": node.screen_id, "screen_name": name}))

    def add_node(self, node: ScreenNode) -> bool:
        """Add a node. Returns True if this is a NEW screen."""
        self.record_defects(node)
        if node.screen_id in self.nodes:
            self.nodes[node.screen_id].visit_count += 1
            return False
        self.nodes[node.screen_id] = node
        return True

    def add_edge(self, edge: GraphEdge) -> None:
        if self._indexed_list_id == id(self.edges) and self._indexed_len == len(self.edges):
            self.edges.append(edge)
            self._out_edges.setdefault(edge.source_screen_id, []).append(edge)
            if edge.navigable:
                self._opened_pairs.add((edge.source_screen_id, edge.target_screen_id))
                self._nav_out.setdefault(edge.source_screen_id, []).append(edge)
                self._nav_edges.append(edge)
            self._indexed_len += 1
        else:
            self.edges.append(edge)
        self.total_actions += 1

    @property
    def written_off_count(self) -> int:
        return sum(e.notes == WRITTEN_OFF_NOTE for e in self.edges)

    @property
    def unreachable_count(self) -> int:
        return sum(e.notes == UNREACHABLE_NOTE for e in self.edges)

    @property
    def equivalent_count(self) -> int:
        return sum(e.notes == EQUIVALENT_NOTE for e in self.edges)

    @property
    def lost_count(self) -> int:
        return sum(e.notes == LOST_NOTE for e in self.edges)

    @property
    def safety_blocked_count(self) -> int:
        return sum(e.notes.startswith("blocked_by_safety:") for e in self.edges)

    @property
    def transition_count(self) -> int:
        """Edges that stand for an action actually performed."""
        return (
            len(self.edges)
            - self.written_off_count
            - self.equivalent_count
            - self.lost_count
            - self.safety_blocked_count
        )

    @property
    def replay_count(self) -> int:
        """Navigation/backtracking edges recorded during path replay."""
        return sum(e.notes == "replay" for e in self.edges)

    @property
    def direct_transition_count(self) -> int:
        """Performed transitions excluding navigation replay edges."""
        return max(0, self.transition_count - self.replay_count)

    @property
    def direct_screen_pairs_count(self) -> int:
        """Unique confirmed (source, target) screen pairs discovered directly without replay."""
        return len({
            (e.source_screen_id, e.target_screen_id)
            for e in self.edges
            if e.navigable and not e.stale and e.notes != "replay"
        })

    @property
    def total_screen_pairs_count(self) -> int:
        """Unique confirmed (source, target) screen pairs including replay."""
        return len({
            (e.source_screen_id, e.target_screen_id)
            for e in self.edges
            if e.navigable and not e.stale
        })

    def get_explored_action_signatures(self, screen_id: str) -> set[str]:
        """Return set of action signatures already explored from this screen."""
        return {e.action.signature() for e in self.outgoing_edges(screen_id) if e.notes != LOST_NOTE}

    def get_unexplored_actions(
        self, screen_id: str
    ) -> list[ElementSnapshot]:
        """Return interactive elements on this screen that have no outgoing edge yet."""
        node = self.nodes.get(screen_id)
        if not node:
            return []

        # An element is explored once ANY action on it left this screen.
        # Matching full signatures («tap|…» against «input|…|explored»)
        # never matched for text fields, so a filled form stayed
        # «unexplored» forever — testbed run 2 refilled the login form
        # 20 steps in a row. Marker edges recorded without a frame match
        # on label + test id.
        explored: set[tuple[str, str, str]] = set()
        for e in self.outgoing_edges(screen_id):
            if e.notes == LOST_NOTE:
                continue
            a = e.action
            explored.add((a.target_label or "", a.target_test_id or "", _frame_key(a.target_frame)))
        unexplored = []
        for el in node.interactive_elements:
            # Include frame position to disambiguate elements without labels
            key = (el.label or "", el.test_id or "", _frame_key(el.frame))
            if key in explored:
                continue
            if el.test_id and (key[0], key[1], "") in explored:
                continue
            unexplored.append(el)
        return unexplored

    def has_unexplored_screens(self) -> bool:
        """Any screen with interactive elements that lack outgoing edges?"""
        for sid in self.nodes:
            if self.get_unexplored_actions(sid):
                return True
        return False

    def get_screens_with_unexplored(self) -> set[str]:
        """Return set of screen IDs that have unexplored actions."""
        return {sid for sid in self.nodes if self.get_unexplored_actions(sid)}

    def find_path(
        self, from_id: str, to_id: str, allow_stale: bool = True
    ) -> list[GraphEdge] | None:
        """BFS shortest path between two screens. Returns list of edges or None.

        Stale edges are avoided while any other way exists; with
        ``allow_stale=False`` they are never used (looking for an alternative
        to a route that just failed). Dead edges are never used."""
        path, skipped_stale = self._find_path(from_id, to_id, avoid_stale=True)
        if path is not None or not allow_stale or not skipped_stale:
            return path
        path, _ = self._find_path(from_id, to_id, avoid_stale=False)
        return path

    def reachable_from(self, starts: set[str], include_dead: bool = False) -> set[str]:
        """Screens some path of live (not dead, unless ``include_dead``)
        edges leads to from ``starts``, the starts included. Modal closing
        is not modelled: this is an upper bound, for telling apart screens
        no route can ever reach."""
        self._ensure_index()
        nav_out = self._nav_out
        seen = set(starts)
        queue = deque(starts)
        while queue:
            for e in nav_out.get(queue.popleft(), ()):
                if not e.navigable:
                    continue
                if not include_dead and e.dead:
                    continue
                target = e.target_screen_id
                if target not in seen:
                    seen.add(target)
                    queue.append(target)
        return seen

    def _find_path(
        self, from_id: str, to_id: str, avoid_stale: bool
    ) -> tuple[list[GraphEdge] | None, bool]:
        if from_id == to_id:
            return [], False
        self._ensure_index()
        nav_out = self._nav_out
        opened = self._opened_pairs
        nodes = self.nodes
        skipped_stale = False

        # Closing a modal returns to whatever opened it, and one modal can
        # open from several screens: «sheet → history» is no way to get
        # from «benefits» to «history». Only a modal we are on can be left.
        def closes_modal(source: str, target: str) -> bool:
            node = nodes.get(source)
            return source != from_id and node is not None and node.is_modal and (target, source) in opened

        visited = {from_id}
        queue: deque[tuple[str, list[GraphEdge]]] = deque([(from_id, [])])

        while queue:
            current, path = queue.popleft()
            for edge in nav_out.get(current, ()):
                if not edge.navigable or edge.dead:
                    continue
                if avoid_stale and edge.stale:
                    skipped_stale = True
                    continue
                target = edge.target_screen_id
                if target in visited or closes_modal(current, target):
                    continue
                new_path = path + [edge]
                if target == to_id:
                    return new_path, skipped_stale
                visited.add(target)
                queue.append((target, new_path))

        return None, skipped_stale  # no path found

    def save(self, path: str | Path, indent: int | None = 2) -> None:
        """Atomically serialize graph to JSON file."""
        target = Path(path)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(self.model_dump_json(indent=indent), encoding="utf-8")
        os.replace(tmp, target)

    def checkpoint(
        self, path: str | Path, force_snapshot: bool = False, snapshot_every: int = 25
    ) -> None:
        """Persist step progress without rewriting 100+ MB on every step.

        Writes a compact atomic snapshot every ``snapshot_every`` steps (and on
        ``force_snapshot``), appending per-step node/edge deltas to a sibling
        ``.jsonl`` journal in between. ``AppGraph.load`` replays any trailing
        journal if the process died between snapshots.
        """
        target = Path(path)
        journal = target.with_suffix(".jsonl")
        edges_shrunk = len(self.edges) < self._journaled_edges
        if (
            force_snapshot
            or not target.exists()
            or edges_shrunk
            or self._steps_since_snapshot + 1 >= snapshot_every
        ):
            self.save(target, indent=None)
            try:
                journal.unlink()
            except FileNotFoundError:
                pass
            self._journaled_edges = len(self.edges)
            self._journaled_nodes = {
                sid: (n.visit_count, len(n.interactive_elements)) for sid, n in self.nodes.items()
            }
            self._journaled_launches = len(self.launch_screens)
            self._journaled_defects = len(self.defects)
            self._steps_since_snapshot = 0
            return

        lines: list[str] = []
        for sid, node in self.nodes.items():
            stamp = (node.visit_count, len(node.interactive_elements))
            if self._journaled_nodes.get(sid) != stamp:
                lines.append(f'{{"op":"node","node":{node.model_dump_json()}}}\n')
                self._journaled_nodes[sid] = stamp
        for edge in self.edges[self._journaled_edges :]:
            lines.append(f'{{"op":"edge","edge":{edge.model_dump_json()}}}\n')
        self._journaled_edges = len(self.edges)
        if (
            len(self.launch_screens) != self._journaled_launches
            or len(self.defects) != self._journaled_defects
            or self.stop_reason is not None
        ):
            meta = json.dumps(
                {
                    "op": "meta",
                    "total_actions": self.total_actions,
                    "stop_reason": self.stop_reason,
                    "launch_screens": self.launch_screens,
                    "defects": [d.model_dump(mode="json") for d in self.defects],
                },
                ensure_ascii=False,
            )
            lines.append(meta + "\n")
            self._journaled_launches = len(self.launch_screens)
            self._journaled_defects = len(self.defects)
        if lines:
            with journal.open("a", encoding="utf-8") as fh:
                fh.writelines(lines)
        self._steps_since_snapshot += 1

    @classmethod
    def load(cls, path: str | Path) -> AppGraph:
        """Deserialize graph from JSON file, replaying any crash-recovery journal."""
        target = Path(path)
        graph = cls.model_validate_json(target.read_text(encoding="utf-8"))
        journal = target.with_suffix(".jsonl")
        if journal.exists():
            for raw in journal.read_text(encoding="utf-8").splitlines():
                if not raw.strip():
                    continue
                try:
                    rec = json.loads(raw)
                except json.JSONDecodeError:
                    break  # ignore a truncated final line from SIGKILL
                op = rec.get("op")
                if op == "node":
                    node = ScreenNode.model_validate(rec["node"])
                    graph.nodes[node.screen_id] = node
                elif op == "edge":
                    graph.edges.append(GraphEdge.model_validate(rec["edge"]))
                    graph.total_actions = max(graph.total_actions, len(graph.edges))
                elif op == "meta":
                    graph.total_actions = rec.get("total_actions", graph.total_actions)
                    graph.stop_reason = rec.get("stop_reason", graph.stop_reason)
                    graph.launch_screens = rec.get("launch_screens", graph.launch_screens)
                    if "defects" in rec:
                        graph.defects = [ScreenDefect.model_validate(d) for d in rec["defects"]]
            graph._indexed_len = -1  # rebuild indices on first query
        return graph

    def stats(self) -> str:
        """Return a short stats summary."""
        return (
            f"Screens: {len(self.nodes)}, "
            f"Edges: {len(self.edges)}, "
            f"Actions: {self.total_actions}"
        )
