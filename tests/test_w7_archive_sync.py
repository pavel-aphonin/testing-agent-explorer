"""W7 (A09) regression tests: preserve and legitimately recompute
``exit_cost``, ``mean_reward``, and ``session_drop_only`` across
``LocalSharedCoordinator.sync_into`` and ``RedisSharedCoordinator.sync_into``."""

from __future__ import annotations

from pathlib import Path

import pytest

from explorer.analyzer import analyze_screen
from explorer.coordinator import LocalSharedCoordinator, RedisSharedCoordinator
from explorer.engine import ExplorationEngine, action_id_for
from explorer.models import (
    LOST_NOTE,
    ActionDetail,
    ActionType,
    ElementSnapshot,
    GraphEdge,
    ScreenNode,
)


def _ax_btn(
    label: str,
    y: int,
    *,
    x: int = 20,
    width: int = 350,
    el_type: str = "Button",
    test_id: str = "",
) -> dict:
    return {
        "type": el_type,
        "label": label,
        "value": None,
        "test_id": test_id or label,
        "enabled": True,
        "visible": True,
        "obscured": False,
        "frame": {"x": x, "y": y, "width": width, "height": 44},
    }


def _ax_screen(title: str, *controls: dict, app: str = "MarkovApp") -> list[dict]:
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


class _InMemoryRedisStreams:
    """Minimal deterministic async Redis Streams double for RedisSharedCoordinator."""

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

    async def set(
        self, key: str, value: str, nx: bool = False, ex: int | None = None
    ) -> bool:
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
                (eid, f)
                for eid, f in self.streams.get(sname, [])
                if int(eid.split("-")[0]) > last_seq
            ][:count]
            if rows:
                out.append((sname, rows))
        return out

    async def aclose(self) -> None:
        return None


def _make_coordinator_pair(kind: str):
    if kind == "local":
        c = LocalSharedCoordinator("com.markov.w7")
        return c, c
    redis_double = _InMemoryRedisStreams()
    c1 = RedisSharedCoordinator(
        "w7-grp", app_bundle_id="com.markov.w7", redis_client=redis_double
    )
    c2 = RedisSharedCoordinator(
        "w7-grp", app_bundle_id="com.markov.w7", redis_client=redis_double
    )
    return c1, c2


@pytest.mark.parametrize("coord_kind", ["local", "redis"])
async def test_w7_a09_exact_probe_preserves_exit_cost_mean_reward_and_session_drop_only(
    coord_kind: str, tmp_path: Path
) -> None:
    """Exact A09 probe: receiving a peer edge touching screen 'a' without opening
    an external frontier route or exhausting 'a' must NOT reset exit_cost=6.0,
    mean_reward=0.8, session_drop_only=True to (0.0, 0.0, False)."""
    eng = ExplorationEngine(object(), "com.markov.w7", str(tmp_path / coord_kind))
    btn = ElementSnapshot(element_type="Button", kind="button", label="Delete Account")
    node_a = ScreenNode(screen_id="a", interactive_elements=[btn], elements=[btn])
    eng.graph.add_node(node_a)

    eng.puct.register_state("a", ["one"])
    eng.puct.backup("a", "one", 1.0)
    eng.archive.update(
        state_id="a",
        total_actions=2,
        explored_actions=1,
        visit_count=3,
        session_drop_only=True,
        exit_cost=6.0,
        mean_reward=0.8,
    )

    before = eng.archive.get("a")
    assert before is not None
    assert (before.exit_cost, before.mean_reward, before.session_drop_only) == (
        6.0,
        0.8,
        True,
    )

    c_local, c_peer = _make_coordinator_pair(coord_kind)
    eng.coordinator = c_local
    await c_peer.publish_edge(
        GraphEdge(
            source_screen_id="a",
            target_screen_id="b",
            action=ActionDetail(action_type=ActionType.TAP, target_label="go"),
        ),
        "other-worker",
    )
    await eng._sync_coordinator()

    after = eng.archive.get("a")
    assert after is not None
    assert after.exit_cost == pytest.approx(6.0)
    assert after.mean_reward == pytest.approx(0.8)
    assert after.session_drop_only is True
    assert after.visit_count == 3


@pytest.mark.parametrize("coord_kind", ["local", "redis"])
async def test_w7_sync_preserves_empirical_puct_mean_reward_and_critic_adjustment(
    coord_kind: str, tmp_path: Path
) -> None:
    """Empirical PUCT mean_reward (and async RewardCritic adjust_value) on a
    locally explored hub survives incoming peer deltas."""
    eng = ExplorationEngine(object(), "com.markov.w7", str(tmp_path / coord_kind))
    hub = analyze_screen(
        _ax_screen(
            "Hub",
            _ax_btn("Accounts", 140),
            _ax_btn("Cards", 200),
            _ax_btn("Loans", 260),
            _ax_btn("Support", 320),
        )
    )
    eng.graph.add_node(hub)
    eng.graph.launch_screens.append(hub.screen_id)
    aids = [action_id_for(el) for el in hub.interactive_elements]
    eng.puct.register_state(hub.screen_id, aids)
    eng.puct.backup(hub.screen_id, aids[0], 1.0)
    eng.puct.backup(hub.screen_id, aids[1], 0.4)
    eng._update_archive_for(hub.screen_id)

    rec0 = eng.archive.get(hub.screen_id)
    assert rec0 is not None
    assert rec0.mean_reward == pytest.approx(0.7)

    # Deferred critic upgrade boosts action[1] by +0.2 -> new mean (1.0 + 0.6) / 2 = 0.8
    eng.puct.adjust_value(hub.screen_id, aids[1], 0.2)

    c_local, c_peer = _make_coordinator_pair(coord_kind)
    eng.coordinator = c_local
    peer_target = analyze_screen(_ax_screen("Loans", _ax_btn("Apply", 160)))
    await c_peer.publish_node(hub, "peer")
    await c_peer.publish_node(peer_target, "peer")
    await c_peer.publish_edge(
        GraphEdge(
            source_screen_id=hub.screen_id,
            target_screen_id=peer_target.screen_id,
            action=ActionDetail(
                action_type=ActionType.TAP,
                target_label="Loans",
                target_test_id="Loans",
                target_frame=hub.interactive_elements[2].frame,
            ),
        ),
        "peer",
    )
    await eng._sync_coordinator()

    rec1 = eng.archive.get(hub.screen_id)
    assert rec1 is not None
    assert rec1.mean_reward == pytest.approx(0.8)
    assert rec1.visit_count == 2


@pytest.mark.parametrize("coord_kind", ["local", "redis"])
async def test_w7_sync_legitimately_recomputes_session_drop_only_transitions(
    coord_kind: str, tmp_path: Path
) -> None:
    """When a peer explores the last non-logout control on Settings,
    session_drop_only flips False -> True; once Logout is also explored,
    session_drop_only flips True -> False."""
    eng = ExplorationEngine(object(), "com.markov.w7", str(tmp_path / coord_kind))
    settings = analyze_screen(
        _ax_screen("Settings", _ax_btn("Profile", 150), _ax_btn("Выйти", 220))
    )
    profile = analyze_screen(_ax_screen("Profile", _ax_btn("Edit", 150)))
    login = analyze_screen(_ax_screen("Login", _ax_btn("Войти", 200)))
    eng.graph.add_node(settings)
    eng._register_screen_with_puct(settings)
    eng._update_archive_for(settings.screen_id)

    rec_init = eng.archive.get(settings.screen_id)
    assert rec_init is not None
    assert rec_init.session_drop_only is False
    assert rec_init.unexplored_count == 2

    c_local, c_peer = _make_coordinator_pair(coord_kind)
    eng.coordinator = c_local
    await c_peer.publish_node(settings, "peer")
    await c_peer.publish_node(profile, "peer")
    await c_peer.publish_edge(
        GraphEdge(
            source_screen_id=settings.screen_id,
            target_screen_id=profile.screen_id,
            action=ActionDetail(
                action_type=ActionType.TAP,
                target_label="Profile",
                target_test_id="Profile",
                target_frame=settings.interactive_elements[0].frame,
            ),
        ),
        "peer",
    )
    await eng._sync_coordinator()

    rec_mid = eng.archive.get(settings.screen_id)
    assert rec_mid is not None
    assert rec_mid.unexplored_count == 1
    assert rec_mid.session_drop_only is True

    # Peer now explores Выйти as well -> 0 unexplored actions -> session_drop_only=False
    await c_peer.publish_node(login, "peer")
    await c_peer.publish_edge(
        GraphEdge(
            source_screen_id=settings.screen_id,
            target_screen_id=login.screen_id,
            action=ActionDetail(
                action_type=ActionType.TAP,
                target_label="Выйти",
                target_test_id="Выйти",
                target_frame=settings.interactive_elements[1].frame,
            ),
        ),
        "peer",
    )
    await eng._sync_coordinator()

    rec_done = eng.archive.get(settings.screen_id)
    assert rec_done is not None
    assert rec_done.unexplored_count == 0
    assert rec_done.session_drop_only is False


@pytest.mark.parametrize("coord_kind", ["local", "redis"])
async def test_w7_sync_legitimately_updates_exit_cost_on_escape_route_and_exhaustion(
    coord_kind: str, tmp_path: Path
) -> None:
    """New graph facts from peers legitimately update exit_cost in both directions:
    1) A newly discovered return edge trap -> home drops trap.exit_cost 6.0 -> 0.0.
    2) Exhausting the only reachable external frontier raises closed_a.exit_cost 0.0 -> 6.0."""
    eng = ExplorationEngine(object(), "com.markov.w7", str(tmp_path / coord_kind))
    login = analyze_screen(_ax_screen("Login", _ax_btn("Sign In", 200)))
    home = analyze_screen(
        _ax_screen("Home", _ax_btn("Catalog", 150), _ax_btn("Feed", 210))
    )
    trap = analyze_screen(
        _ax_screen("Trap", _ax_btn("ReturnHome", 150), _ax_btn("More", 210))
    )
    closed_a = analyze_screen(
        _ax_screen("TabsFeed", _ax_btn("OpenSaved", 150), _ax_btn("Refresh", 210))
    )
    closed_b = analyze_screen(_ax_screen("TabsSaved", _ax_btn("SyncItem", 150)))

    for n in (login, home, trap, closed_a, closed_b):
        eng.graph.add_node(n)
        eng._register_screen_with_puct(n)
    eng.graph.launch_screens.append(login.screen_id)
    # Authenticated session: relaunch_cost = 6.0
    eng.graph.add_edge(
        GraphEdge(
            source_screen_id=login.screen_id,
            target_screen_id=home.screen_id,
            action=ActionDetail(action_type=ActionType.INPUT, target_label="user"),
        )
    )
    eng.graph.back_futile.update({trap.screen_id, closed_a.screen_id})
    # closed_a -> closed_b exists, and closed_b currently has 1 unexplored action
    eng.graph.add_edge(
        GraphEdge(
            source_screen_id=closed_a.screen_id,
            target_screen_id=closed_b.screen_id,
            action=ActionDetail(
                action_type=ActionType.TAP,
                target_label="OpenSaved",
                target_test_id="OpenSaved",
                target_frame=closed_a.interactive_elements[0].frame,
            ),
        )
    )
    for n in (home, trap, closed_b, closed_a):
        eng._update_archive_for(n.screen_id)

    assert eng.archive.get(trap.screen_id).exit_cost == pytest.approx(6.0)
    assert eng.archive.get(closed_a.screen_id).exit_cost == pytest.approx(0.0)

    c_local, c_peer = _make_coordinator_pair(coord_kind)
    eng.coordinator = c_local
    for n in (login, home, trap, closed_a, closed_b):
        await c_peer.publish_node(n, "w0")

    # 1) Peer discovers trap -> home return route: trap.exit_cost legitimately drops 6.0 -> 0.0
    await c_peer.publish_edge(
        GraphEdge(
            source_screen_id=trap.screen_id,
            target_screen_id=home.screen_id,
            action=ActionDetail(
                action_type=ActionType.TAP,
                target_label="ReturnHome",
                target_test_id="ReturnHome",
                target_frame=trap.interactive_elements[0].frame,
            ),
        ),
        "peer",
    )
    await eng._sync_coordinator()
    assert eng.archive.get(trap.screen_id).exit_cost == pytest.approx(0.0)

    # 2) Peer exhausts closed_b's sole action (self-loop): closed_a can no longer
    # reach any active external frontier, so closed_a.exit_cost rises 0.0 -> 6.0!
    await c_peer.publish_edge(
        GraphEdge(
            source_screen_id=closed_b.screen_id,
            target_screen_id=closed_b.screen_id,
            action=ActionDetail(
                action_type=ActionType.TAP,
                target_label="SyncItem",
                target_test_id="SyncItem",
                target_frame=closed_b.interactive_elements[0].frame,
            ),
        ),
        "peer",
    )
    await eng._sync_coordinator()
    assert eng.archive.get(closed_b.screen_id).unexplored_count == 0
    assert eng.archive.get(closed_a.screen_id).exit_cost == pytest.approx(6.0)


@pytest.mark.parametrize("coord_kind", ["local", "redis"])
async def test_w7_single_vs_parallel_frontier_ranking_parity_on_same_snapshot(
    coord_kind: str, tmp_path: Path
) -> None:
    """Given identical graph snapshot, step budget, and PUCT stats, frontier records
    and Go-Explore best_frontier ordering match 1:1 between single-worker and
    coordinator-synced exploration."""
    login = analyze_screen(_ax_screen("Login", _ax_btn("Sign In", 200)))
    home = analyze_screen(
        _ax_screen(
            "Home",
            _ax_btn("Catalog", 140),
            _ax_btn("Tabs", 200),
            _ax_btn("Settings", 260),
        )
    )
    catalog = analyze_screen(
        _ax_screen(
            "Catalog",
            _ax_btn("Back", 60, x=16, width=70, test_id="BackButton"),
            _ax_btn("ItemA", 160),
            _ax_btn("ItemB", 220),
        )
    )
    tabs_trap = analyze_screen(
        _ax_screen("Tabs", _ax_btn("FeedItem", 160), _ax_btn("SavedTab", 220))
    )
    settings = analyze_screen(
        _ax_screen("Settings", _ax_btn("Profile", 160), _ax_btn("Log Out", 220))
    )
    profile = analyze_screen(_ax_screen("Profile", _ax_btn("Done", 160)))
    detail = analyze_screen(
        _ax_screen("ItemDetail", _ax_btn("Back", 60, x=16, width=70, test_id="BackButton"))
    )

    edges = [
        GraphEdge(
            source_screen_id=login.screen_id,
            target_screen_id=home.screen_id,
            action=ActionDetail(
                action_type=ActionType.INPUT,
                target_label="Sign In",
                target_test_id="Sign In",
                target_frame=login.interactive_elements[0].frame,
            ),
        ),
        GraphEdge(
            source_screen_id=home.screen_id,
            target_screen_id=catalog.screen_id,
            action=ActionDetail(
                action_type=ActionType.TAP,
                target_label="Catalog",
                target_test_id="Catalog",
                target_frame=home.interactive_elements[0].frame,
            ),
        ),
        GraphEdge(
            source_screen_id=home.screen_id,
            target_screen_id=tabs_trap.screen_id,
            action=ActionDetail(
                action_type=ActionType.TAP,
                target_label="Tabs",
                target_test_id="Tabs",
                target_frame=home.interactive_elements[1].frame,
            ),
        ),
        GraphEdge(
            source_screen_id=home.screen_id,
            target_screen_id=settings.screen_id,
            action=ActionDetail(
                action_type=ActionType.TAP,
                target_label="Settings",
                target_test_id="Settings",
                target_frame=home.interactive_elements[2].frame,
            ),
        ),
        GraphEdge(
            source_screen_id=catalog.screen_id,
            target_screen_id=detail.screen_id,
            action=ActionDetail(
                action_type=ActionType.TAP,
                target_label="ItemA",
                target_test_id="ItemA",
                target_frame=catalog.interactive_elements[1].frame,
            ),
        ),
        GraphEdge(
            source_screen_id=settings.screen_id,
            target_screen_id=profile.screen_id,
            action=ActionDetail(
                action_type=ActionType.TAP,
                target_label="Profile",
                target_test_id="Profile",
                target_frame=settings.interactive_elements[0].frame,
            ),
        ),
        GraphEdge(
            source_screen_id=profile.screen_id,
            target_screen_id=profile.screen_id,
            action=ActionDetail(
                action_type=ActionType.TAP,
                target_label="Done",
                target_test_id="Done",
                target_frame=profile.interactive_elements[0].frame,
            ),
        ),
        GraphEdge(
            source_screen_id=detail.screen_id,
            target_screen_id=catalog.screen_id,
            action=ActionDetail(
                action_type=ActionType.TAP,
                target_label="Back",
                target_test_id="BackButton",
                target_frame=detail.interactive_elements[0].frame,
            ),
        ),
    ]

    # Single-worker reference engine
    single = ExplorationEngine(
        object(), "com.markov.w7", str(tmp_path / "single"), max_steps=60
    )
    for n in (login, home, catalog, tabs_trap, settings, profile, detail):
        single.graph.add_node(n)
        single._register_screen_with_puct(n)
    single.graph.launch_screens.append(login.screen_id)
    for e in edges:
        single.graph.add_edge(e.model_copy(deep=True))
    single.puct.backup(catalog.screen_id, action_id_for(catalog.interactive_elements[1]), 1.0)
    for n in (login, home, catalog, tabs_trap, settings, profile, detail):
        single._update_archive_for(n.screen_id)

    # Parallel-synced worker engine: starts on login + home + catalog locally,
    # receives tabs_trap, settings, profile, detail and peer edges via coordinator
    synced = ExplorationEngine(
        object(), "com.markov.w7", str(tmp_path / f"synced_{coord_kind}"), max_steps=60
    )
    c_local, c_peer = _make_coordinator_pair(coord_kind)
    synced.coordinator = c_local
    for n in (login, home, catalog):
        synced.graph.add_node(n.model_copy(deep=True))
        synced._register_screen_with_puct(synced.graph.nodes[n.screen_id])
    synced.graph.launch_screens.append(login.screen_id)
    synced.puct.backup(catalog.screen_id, action_id_for(catalog.interactive_elements[1]), 1.0)
    synced._update_archive_for(catalog.screen_id)

    for n in (login, home, catalog, tabs_trap, settings, profile, detail):
        await c_peer.publish_node(n, "peer")
    for e in edges:
        await c_peer.publish_edge(e, "peer")
    await synced._sync_coordinator()

    for sid in (catalog.screen_id, tabs_trap.screen_id, settings.screen_id):
        r_single = single.archive.get(sid)
        r_synced = synced.archive.get(sid)
        assert r_single is not None and r_synced is not None
        assert r_synced.unexplored_count == r_single.unexplored_count
        assert r_synced.session_drop_only == r_single.session_drop_only
        assert r_synced.exit_cost == pytest.approx(r_single.exit_cost)
        assert r_synced.mean_reward == pytest.approx(r_single.mean_reward)

    def _rank_frontiers(eng: ExplorationEngine) -> list[str]:
        order: list[str] = []
        excluded: set[str] = set()
        dists = eng._distances_from(home.screen_id)
        rel = eng._relaunch_cost()
        bp = eng._budget_pressure()
        while True:
            nxt = eng.archive.best_frontier(
                exclude_current=home.screen_id,
                distances=dists,
                exclude_states=excluded,
                relaunch_cost=rel,
                budget_pressure=bp,
            )
            if nxt is None:
                break
            order.append(nxt.state_id)
            excluded.add(nxt.state_id)
        return order

    expected_order = [catalog.screen_id, tabs_trap.screen_id, settings.screen_id]
    assert _rank_frontiers(single) == expected_order
    assert _rank_frontiers(synced) == expected_order


async def test_w7_mark_edge_lost_restores_unexplored_without_resetting_metadata(
    tmp_path: Path,
) -> None:
    """Syncing a lost_edge delta restores unexplored_count without clobbering
    exit_cost, mean_reward, or session_drop_only."""
    eng = ExplorationEngine(object(), "com.markov.w7", str(tmp_path / "lost"))
    coord = LocalSharedCoordinator("com.markov.w7")
    eng.coordinator = coord

    ext_node = analyze_screen(
        _ax_screen("About", _ax_btn("Open in Safari", 180))
    )
    await coord.publish_node(ext_node, "w1")
    edge = GraphEdge(
        source_screen_id=ext_node.screen_id,
        target_screen_id=ext_node.screen_id,
        action=ActionDetail(
            action_type=ActionType.TAP,
            target_label="Open in Safari",
            target_test_id="Open in Safari",
            target_frame=ext_node.interactive_elements[0].frame,
        ),
    )
    await coord.publish_edge(edge, "w1")
    await eng._sync_coordinator()

    # Seed empirical metrics prior to late lost_edge notification from peer
    eng.archive.update(
        state_id=ext_node.screen_id,
        total_actions=1,
        explored_actions=1,
        visit_count=2,
        session_drop_only=False,
        exit_cost=4.5,
        mean_reward=0.6,
    )
    await coord.mark_edge_lost(edge, LOST_NOTE)
    await eng._sync_coordinator()

    rec = eng.archive.get(ext_node.screen_id)
    assert rec is not None
    assert rec.unexplored_count == 1
    assert rec.session_drop_only is True  # Open in Safari matches _EXTERNAL_APP_LABEL_RE
    assert rec.exit_cost == pytest.approx(4.5)
    assert rec.mean_reward == pytest.approx(0.6)
    assert rec.visit_count == 2
