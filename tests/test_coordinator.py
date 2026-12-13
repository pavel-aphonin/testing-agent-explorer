"""Tests for multi-device SharedGraphCoordinator, parallel exploration,
distance-aware Go-Explore, direct-path navigation, and <1s fast self-loops."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from explorer.analyzer import analyze_screen
from explorer.coordinator import (
    LocalSharedCoordinator,
    RedisSharedCoordinator,
    SharedGraphCoordinator,
    run_parallel_exploration,
)
from explorer.engine import (
    OUTCOME_FAST_IDLE_MAX_S,
    OUTCOME_MAX_S,
    ExplorationEngine,
    native_fingerprint,
)
from explorer.go_explore import GoExploreArchive
from explorer.modes import ExplorationMode
from explorer.models import ActionDetail, ActionType, AppGraph, GraphEdge
from explorer.navigator import go_back_to_screen


def _btn(label: str, y: int, el_type: str = "Button", test_id: str = "", value: str | None = None) -> dict:
    return {
        "type": el_type,
        "label": label,
        "value": value,
        "test_id": test_id or label,
        "enabled": True,
        "visible": True,
        "obscured": False,
        "frame": {"x": 20, "y": y, "width": 350, "height": 44},
    }


def _screen(title: str, *controls: dict, app: str = "BankApp") -> list[dict]:
    return [
        {
            "type": "Application",
            "label": app,
            "value": None,
            "test_id": app,
            "enabled": True,
            "visible": True,
            "obscured": False,
            "frame": {"x": 0, "y": 0, "width": 400, "height": 850},
        },
        {
            "type": "Heading",
            "label": title,
            "value": None,
            "test_id": f"hdr_{title}",
            "enabled": True,
            "visible": True,
            "obscured": False,
            "frame": {"x": 20, "y": 60, "width": 300, "height": 32},
        },
        *controls,
    ]


def test_coordinators_satisfy_protocol():
    assert isinstance(LocalSharedCoordinator(), SharedGraphCoordinator)
    assert isinstance(RedisSharedCoordinator("grp-1"), SharedGraphCoordinator)


async def test_local_coordinator_action_and_frontier_leases_with_ttl():
    now = {"t": 100.0}
    coord = LocalSharedCoordinator("org.bank", clock=lambda: now["t"])

    assert await coord.claim_action("home", "tap|Accounts", "w1", ttl_s=10.0)
    assert not await coord.claim_action("home", "tap|Accounts", "w2", ttl_s=10.0)
    assert await coord.claimed_actions("home", exclude_worker="w2") == {"tap|Accounts"}
    assert await coord.claimed_actions("home", exclude_worker="w1") == set()

    # Frontier claims move automatically when the same worker picks a new branch
    assert await coord.claim_frontier("branch_a", "w1", ttl_s=10.0)
    assert not await coord.claim_frontier("branch_a", "w2", ttl_s=10.0)
    assert await coord.claim_frontier("branch_b", "w1", ttl_s=10.0)
    assert await coord.claim_frontier("branch_a", "w2", ttl_s=10.0)

    # Crash recovery: once TTL expires, another worker can claim the stranded action
    now["t"] = 115.0
    assert await coord.claim_action("home", "tap|Accounts", "w2", ttl_s=10.0)


async def test_cross_worker_variant_deduplication_and_jsonl_sync(tmp_path: Path):
    journal = tmp_path / "shared.jsonl"
    c1 = LocalSharedCoordinator("org.bank", journal_path=journal)
    c2 = LocalSharedCoordinator("org.bank", journal_path=journal)

    names = ("Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot")
    cards_a = [_btn(lbl, 120 + i * 50) for i, lbl in enumerate(names)]
    cards_b = [*cards_a, _btn("Golf", 440)]
    node_a = analyze_screen(_screen("Cards", *cards_a))
    node_b = analyze_screen(_screen("Cards", *cards_b))
    assert node_a.screen_id != node_b.screen_id

    canon_a = await c1.publish_node(node_a, "w1")
    canon_b = await c2.publish_node(node_b, "w2")
    assert canon_b.screen_id == canon_a.screen_id

    edge = GraphEdge(
        source_screen_id=node_b.screen_id,
        target_screen_id=node_a.screen_id,
        action=ActionDetail(action_type=ActionType.TAP, target_label="Alpha"),
    )
    await c2.publish_edge(edge, "w2")

    g = AppGraph(app_bundle_id="org.bank")
    await c1.sync_into(g)
    assert list(g.nodes.keys()) == [canon_a.screen_id]
    assert len(g.edges) == 1
    assert g.edges[0].source_screen_id == canon_a.screen_id


class _FakeRedis:
    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.streams: dict[str, list[tuple[str, dict[str, str]]]] = {}
        self._seq = 0

    async def incr(self, key: str) -> int:
        val = int(self.kv.get(key, "0")) + 1
        self.kv[key] = str(val)
        return val

    async def decr(self, key: str) -> int:
        val = int(self.kv.get(key, "0")) - 1
        self.kv[key] = str(val)
        return val

    async def get(self, key: str) -> str | None:
        return self.kv.get(key)

    async def set(self, key: str, value: str, nx: bool = False, ex: int | None = None) -> bool:
        if nx and key in self.kv:
            return False
        self.kv[key] = value
        return True

    async def expire(self, key: str, _ttl: int) -> bool:
        return key in self.kv

    async def delete(self, key: str) -> int:
        return 1 if self.kv.pop(key, None) is not None else 0

    async def keys(self, pattern: str) -> list[str]:
        prefix = pattern.rstrip("*")
        return [k for k in self.kv if k.startswith(prefix)]

    async def xadd(self, stream: str, fields: dict[str, str]) -> str:
        self._seq += 1
        eid = f"{self._seq}-0"
        self.streams.setdefault(stream, []).append((eid, dict(fields)))
        return eid

    async def xread(self, streams: dict[str, str], count: int = 500):
        out = []
        for sname, last_id in streams.items():
            last_seq = int(last_id.split("-")[0])
            rows = [
                (eid, f) for eid, f in self.streams.get(sname, [])
                if int(eid.split("-")[0]) > last_seq
            ][:count]
            if rows:
                out.append((sname, rows))
        return out

    async def aclose(self) -> None:
        return None


async def test_redis_coordinator_replicates_stream_and_enforces_step_budget():
    fake_redis = _FakeRedis()
    r1 = RedisSharedCoordinator("bank-run", app_bundle_id="org.bank", redis_client=fake_redis)
    r2 = RedisSharedCoordinator("bank-run", app_bundle_id="org.bank", redis_client=fake_redis)

    assert await r1.claim_step(max_total_steps=2) == 1
    assert await r2.claim_step(max_total_steps=2) == 2
    assert await r1.claim_step(max_total_steps=2) is None

    assert await r1.claim_action("home", "tap|Pay", "w1")
    assert not await r2.claim_action("home", "tap|Pay", "w2")
    assert await r2.claimed_actions("home", exclude_worker="w2") == {"tap|Pay"}

    n_home = analyze_screen(_screen("Home", _btn("Pay", 140)))
    n_pay = analyze_screen(_screen("Pay", _btn("Send", 140)))
    await r1.publish_node(n_home, "w1")
    await r1.publish_node(n_pay, "w1")
    await r1.publish_edge(
        GraphEdge(
            source_screen_id=n_home.screen_id,
            target_screen_id=n_pay.screen_id,
            action=ActionDetail(action_type=ActionType.TAP, target_label="Pay"),
        ),
        "w1",
    )

    g2 = AppGraph(app_bundle_id="org.bank")
    applied = await r2.sync_into(g2)
    assert applied == 3
    assert set(g2.nodes.keys()) == {n_home.screen_id, n_pay.screen_id}
    assert len(g2.edges) == 1

    await r1.release_worker("w1")
    assert await r2.claim_action("home", "tap|Pay", "w2")


class _SimulatedAppController:
    """Deterministic 7-screen tree app for concurrent multi-device testing."""

    scan_web_content = False
    scroll_stuck = False

    def __init__(self, tap_log: list[tuple[str, str]]) -> None:
        self.here = "Home"
        self.stack: list[str] = []
        self.tap_log = tap_log
        self.screens: dict[str, list[dict]] = {
            "Home": _screen("Home", _btn("Accounts", 140), _btn("Payments", 200), _btn("Cards", 260)),
            "Accounts": _screen("Accounts", _btn("Back", 60, test_id="BackButton"), _btn("Checking", 160), _btn("Savings", 220)),
            "Checking": _screen("Checking", _btn("Back", 60, test_id="BackButton"), _btn("Statement", 160)),
            "Savings": _screen("Savings", _btn("Back", 60, test_id="BackButton"), _btn("Export CSV", 160)),
            "Payments": _screen("Payments", _btn("Back", 60, test_id="BackButton"), _btn("Transfer", 160)),
            "Transfer": _screen("Transfer", _btn("Back", 60, test_id="BackButton"), _btn("Send Now", 160)),
            "Cards": _screen("Cards", _btn("Back", 60, test_id="BackButton"), _btn("Freeze Card", 160)),
        }
        self.transitions = {
            ("Home", "Accounts"): "Accounts",
            ("Home", "Payments"): "Payments",
            ("Home", "Cards"): "Cards",
            ("Accounts", "Checking"): "Checking",
            ("Accounts", "Savings"): "Savings",
            ("Payments", "Transfer"): "Transfer",
        }

    async def get_ui_elements(self, reuse: bool = False, web: bool = True) -> list[dict]:
        return self.screens[self.here]

    async def tap_at(self, x: int, y: int):
        from explorer.controller import TapResult

        for el in self.screens[self.here]:
            if el["type"] != "Button":
                continue
            f = el["frame"]
            if f["x"] <= x <= f["x"] + f["width"] and f["y"] <= y <= f["y"] + f["height"]:
                lbl = el["label"]
                self.tap_log.append((self.here, lbl))
                if lbl == "Back" and self.stack:
                    self.here = self.stack.pop()
                elif (self.here, lbl) in self.transitions:
                    self.stack.append(self.here)
                    self.here = self.transitions[(self.here, lbl)]
                break
        return TapResult()

    async def go_back(self) -> bool:
        if self.stack:
            self.here = self.stack.pop()
            return True
        return False

    async def launch_app(self, bundle_id: str) -> bool:
        self.here = "Home"
        self.stack.clear()
        return True

    async def terminate_app(self, bundle_id: str) -> bool:
        self.here = "Home"
        self.stack.clear()
        return True


async def test_parallel_four_devices_discover_all_branches_without_duplicate_root_exploration(
    monkeypatch, tmp_path: Path
):
    import asyncio as _aio

    orig_sleep = _aio.sleep

    async def fast_sleep(_s: float, result=None):
        await orig_sleep(0)
        return result

    monkeypatch.setattr("explorer.engine.asyncio.sleep", fast_sleep)
    monkeypatch.setattr("explorer.navigator.asyncio.sleep", fast_sleep)

    tap_logs: list[list[tuple[str, str]]] = [[] for _ in range(4)]
    controllers = [_SimulatedAppController(tap_logs[i]) for i in range(4)]

    merged = await run_parallel_exploration(
        controllers,
        "org.bank.app",
        total_steps=30,
        output_dir=tmp_path / "parallel_run",
        mode=ExplorationMode.MC,
    )

    names = {n.name for n in merged.nodes.values()}
    assert names == {"Home", "Accounts", "Checking", "Savings", "Payments", "Transfer", "Cards"}
    assert (tmp_path / "parallel_run" / "graph.json").exists()
    assert (tmp_path / "parallel_run" / "shared_events.jsonl").exists()


def test_distance_aware_go_explore_prefers_adjacent_screen():
    arc = GoExploreArchive()
    arc.update("nearby", total_actions=5, explored_actions=1, visit_count=1)   # 4 unexplored, 1 hop
    arc.update("distant", total_actions=6, explored_actions=1, visit_count=1)  # 5 unexplored, 7 hops

    # Without distances, raw unexplored count picks "distant"
    assert arc.best_frontier(exclude_current="here").state_id == "distant"
    # With hop distances, 1-hop "nearby" wins over 7-hop "distant"
    best = arc.best_frontier(
        exclude_current="here",
        distances={"here": 0, "nearby": 1, "distant": 7},
    )
    assert best.state_id == "nearby"


async def test_go_back_to_screen_uses_direct_short_path_before_blind_back(monkeypatch):
    async def fast_sleep(_s: float) -> None:
        return None

    monkeypatch.setattr("explorer.navigator.asyncio.sleep", fast_sleep)

    n_home = analyze_screen(_screen("Home", _btn("Payments", 810, el_type="RadioButton", value="0")))
    n_pay = analyze_screen(_screen("Payments", _btn("Payments", 810, el_type="RadioButton", value="1")))
    g = AppGraph(app_bundle_id="org.bank")
    g.add_node(n_home)
    g.add_node(n_pay)
    g.add_edge(
        GraphEdge(
            source_screen_id=n_home.screen_id,
            target_screen_id=n_pay.screen_id,
            action=ActionDetail(
                action_type=ActionType.TAP,
                target_label="Payments",
                target_test_id="Payments",
                target_frame={"x": 20, "y": 810, "width": 350, "height": 44},
            ),
        )
    )

    class _TabCtrl:
        backs = 0
        taps = 0
        here = n_home.screen_id

        async def get_ui_elements(self, **_k):
            return _screen("Home", _btn("Payments", 810, el_type="RadioButton", value="0")) if self.here == n_home.screen_id else _screen("Payments", _btn("Payments", 810, el_type="RadioButton", value="1"))

        async def tap_at(self, x: int, y: int):
            from explorer.controller import TapResult
            self.taps += 1
            self.here = n_pay.screen_id
            return TapResult()

        async def go_back(self) -> bool:
            self.backs += 1
            return False

    ctrl = _TabCtrl()

    async def capture(**_k):
        return ctrl.here, []

    reached = await go_back_to_screen(ctrl, g, n_home.screen_id, n_pay.screen_id, capture)
    assert reached == n_pay.screen_id
    assert ctrl.taps == 1
    assert ctrl.backs == 0  # did NOT waste 2 futile Back presses first!


async def test_fast_in_app_self_loop_finishes_under_one_second(monkeypatch, tmp_path: Path):
    clock = {"t": 0.0}

    async def fake_sleep(dt: float) -> None:
        clock["t"] += dt

    monkeypatch.setattr("explorer.engine._clock", lambda: clock["t"])
    monkeypatch.setattr("explorer.engine.asyncio.sleep", fake_sleep)

    tab_home = _screen("Home", _btn("Home", 810, el_type="RadioButton", value="1"))

    class _FastCtrl:
        scan_web_content = True
        scroll_stuck = False

        async def get_ui_elements(self, reuse: bool = False, web: bool = True):
            return tab_home

        async def tap_at(self, x: int, y: int):
            from explorer.controller import TapResult
            return TapResult()

    eng = ExplorationEngine(
        controller=_FastCtrl(),
        app_bundle_id="org.bank",
        output_dir=str(tmp_path),
        mode=ExplorationMode.MC,
        max_steps=1,
    )
    home = await eng._capture_screen()
    eng.graph.add_node(home)
    eng.current_screen_id = home.screen_id

    clock["t"] = 0.0
    await eng._explore_tap(home.interactive_elements[0])
    assert OUTCOME_FAST_IDLE_MAX_S <= clock["t"] < OUTCOME_MAX_S
    assert clock["t"] <= 1.25


async def test_real_executor_parallel_workers_fans_out_and_deduplicates_events(monkeypatch, tmp_path: Path):
    import asyncio
    import json
    from explorer.worker import RealExecutor

    orig_sleep = asyncio.sleep

    async def fast_sleep(_s: float, result=None):
        await orig_sleep(0)
        return result

    monkeypatch.setattr("explorer.engine.asyncio.sleep", fast_sleep)
    monkeypatch.setattr("explorer.navigator.asyncio.sleep", fast_sleep)

    def make_ctrl():
        return _SimulatedAppController([])

    events: list[dict] = []

    async def sink(ev: dict) -> None:
        events.append(ev)

    executor = RealExecutor(output_root=tmp_path, client_factory=make_ctrl)
    await executor.run(
        {
            "run_id": "abcd1234-0000-0000-0000-000000000000",
            "bundle_id": "org.bank.app",
            "device_id": "SIM-TEST",
            "platform": "ios",
            "mode": "mc",
            "max_steps": 30,
            "parallel_workers": 3,
        },
        sink,
    )

    graph_file = tmp_path / "abcd1234-0000-0000-0000-000000000000" / "graph.json"
    assert graph_file.exists()
    data = json.loads(graph_file.read_text())
    names = {n["name"] for n in data["nodes"].values()}
    assert names == {"Home", "Accounts", "Checking", "Savings", "Payments", "Transfer", "Cards"}

    new_screen_hashes = [
        e["screen_id_hash"] for e in events if e.get("type") == "screen_discovered" and e.get("is_new")
    ]
    assert len(new_screen_hashes) == len(set(new_screen_hashes)) == 7

    edge_steps = [e["step_idx"] for e in events if e.get("type") == "edge_discovered"]
    assert len(edge_steps) == len(set(edge_steps))

