"""Automated regression suite for the Wolfram One independent mathematical audits
(initial audit + 2026-12-27 pre-commit recheck).

Covers:
  1. CycleDetector false positives, contiguous ping-pong / k-cycles (k=2..9),
     escalation reset after real progress, and long multi-field forms (loop_breaker.py)
  2. Detail screen AX capture during UINavigationController / NavigationStack
     horizontal push/pop parallax vs stable partially visible controls (x=-20, w=240)
     and horizontal carousels, plus zero-area ghost filtering (axe_client.py, analyzer.py)
  3. Premature frontier termination on failed first-pass form submission, missing-credential
     entry_blockers reporting without password fabrication, and stop_reason (engine.py, visualizer.py)
  4. Graph routing contract across success=False, stale, failures, dead, allow_stale,
     and separate direct vs replay transition metrics (models.py, navigator.py, visualizer.py)
  5. Universal exit-cost / return-path / relaunch-cost / budget-pressure Go-Explore ranking
  6. Search discovery default & session-ending action deferral safety (form_filler.py)
  7. PUCT First-Play Urgency (FPU) from action-family Q & state Q propagation (mcts.py)
  8. Standalone backendless CLI role invocation (Planner HTTP call, URL/model priority,
     explicit separate perception endpoints, unavailable role handling, no-AI run)
  9. Per-run ContextVar isolation of timing + AI telemetry across concurrent tasks,
     spawned child tasks, and independent run stop, plus allowlisted outcome codes
     and strict partial-tariff cost handling (timing.py, ai_telemetry.py)
"""

from __future__ import annotations

import asyncio
import json
import os
from unittest.mock import patch

import httpx
import pytest

from explorer import timing
from explorer.ai_telemetry import (
    AITelemetryCollector,
    compute_call_cost_usd,
    get_ai_telemetry,
    sanitize_endpoint_url,
    sanitize_outcome_tag,
)
from explorer.analyzer import analyze_screen
from explorer.axe_client import AXeExplorerClient
from explorer.cli import _build_cli_ai_wiring
from explorer.engine import ExplorationEngine, structural_priors
from explorer.form_filler import FormFiller
from explorer.go_explore import GoExploreArchive
from explorer.loop_breaker import CycleDetector
from explorer.mcts import PUCTSelector
from explorer.models import (
    ActionDetail,
    ActionType,
    AppGraph,
    ElementKind,
    ElementSnapshot,
    GraphEdge,
    LOST_NOTE,
    ScreenNode,
    UNREACHABLE_NOTE,
    WRITTEN_OFF_NOTE,
)
from explorer.navigator import find_nearest_unexplored
from explorer.visualizer import generate_stats_report


# ---------------------------------------------------------------------------
# 1. CycleDetector regression tests (including 27.12.2026 edge cases)
# ---------------------------------------------------------------------------


def _run_detector(
    seq: list[str] | str, *, form: bool = False
) -> list[tuple[int, str, str, int, tuple[str, ...]]]:
    det = CycleDetector()
    alerts = []
    items = list(seq)
    for step, (src, dst) in enumerate(zip(items, items[1:]), start=1):
        sig = f"input|field_{step}" if form else None
        det.record(src, dst, action_sig=sig, is_form_fill=form)
        verdict = det.check(step)
        if verdict.is_stuck:
            alerts.append((
                step,
                verdict.pattern_kind,
                verdict.escalation,
                verdict.repeat_count,
                verdict.offending_ids,
            ))
    return alerts


def test_cycle_detector_no_false_positive_on_linear_and_hub_spoke_walks() -> None:
    assert _run_detector("ABCDEFGHIJKLM") == []
    for n in range(2, 101):
        assert _run_detector(list(range(n))) == []
    # Hub-and-spoke exploration and non-contiguous spoke revisit must NOT false-trigger
    assert _run_detector("ABACADAEAFAGA") == []
    assert _run_detector("ABACDABEF") == []


def test_cycle_detector_resets_escalation_after_real_progress() -> None:
    """After escaping A<->B across 10 new screens, returning to A<->B must warn first, not force."""
    alerts = _run_detector("ABAB0123456789ABAB")
    assert [(a[0], a[1], a[2]) for a in alerts] == [
        (3, "ping_pong", "warn"),
        (17, "ping_pong", "warn"),
    ]


def test_cycle_detector_supports_short_and_long_multifield_forms() -> None:
    assert _run_detector("AAABCDDEFG") == []
    for field_count in (4, 5, 8, 12):
        assert _run_detector("A" * (field_count + 1), form=True) == []

    # Re-entering the SAME form field repeatedly still triggers self_loop warn -> force
    det = CycleDetector()
    stuck_steps = []
    for step in range(1, 7):
        det.record("login", "login", action_sig="input|email", is_form_fill=True)
        v = det.check(step)
        if v.is_stuck:
            stuck_steps.append((step, v.pattern_kind, v.escalation))
    assert stuck_steps[0] == (2, "self_loop", "warn")
    assert stuck_steps[1] == (5, "self_loop", "force")


def test_cycle_detector_escalates_self_loop_ping_pong_and_k_cycles() -> None:
    self_alerts = _run_detector("AAAAAAAAAA")
    assert [a[1:3] for a in self_alerts[:2]] == [("self_loop", "warn"), ("self_loop", "force")]

    pp_alerts = _run_detector("ABABABABAB")
    assert [(a[1], a[2], a[4]) for a in pp_alerts[:2]] == [
        ("ping_pong", "warn", ("A", "B")),
        ("ping_pong", "force", ("A", "B")),
    ]

    for k in range(2, 10):
        for seq in (list(range(k)) * 4, [str(i) for i in range(k)] * 4):
            k_alerts = _run_detector(seq)
            assert len(k_alerts) >= 2, f"missed {k}-cycle on {seq[:k+1]}"
            expected_kind = "ping_pong" if k == 2 else "repeat_edge"
            assert k_alerts[0][1:3] == (expected_kind, "warn")
            assert k_alerts[1][1:3] == (expected_kind, "force")


# ---------------------------------------------------------------------------
# 2. AXe _flatten boundary: partially visible leaf vs outgoing container & carousel
# ---------------------------------------------------------------------------


def test_flatten_preserves_partially_visible_leaf_button_and_filters_parallax_containers() -> None:
    client = AXeExplorerClient()
    client._width = 402
    client._height = 874

    # Boundary probe: 240pt-wide button at x in (-121, -20, -19, 0, 401, 402)
    observed = []
    for x in (-121, -20, -19, 0, 401, 402):
        flat: list[dict] = []
        client._transition_in_flight = False
        client._flatten(
            [{
                "type": "Button",
                "AXLabel": "Visible",
                "AXUniqueId": "check",
                "frame": {"x": x, "y": 100, "width": 240, "height": 50},
                "children": [],
            }],
            flat,
        )
        observed.append((x, len(flat), client._transition_in_flight))

    assert observed == [
        (-121, 0, True),   # center off-screen left (cx = -1)
        (-20, 1, False),   # 220pt visible, center cx = +100 on screen
        (-19, 1, False),   # 221pt visible, center cx = +101 on screen
        (0, 1, False),
        (401, 1, False),
        (402, 0, True),    # 0pt visible past right edge
    ]

    # Mid-push NavigationStack: outgoing page container at x=-105/-121 is stripped,
    # incoming detail marker at x=86 is kept.
    mid_push_roots = [{
        "type": "Application",
        "AXLabel": "TestApp",
        "frame": {"x": 0, "y": 0, "width": 402, "height": 874},
        "children": [
            {"type": "Heading", "AXLabel": "Подробности", "frame": {"x": 144, "y": 73, "width": 112, "height": 21}, "children": []},
            {"type": "Button", "AXLabel": "Панель", "AXUniqueId": "BackButton", "frame": {"x": 8, "y": 62, "width": 80, "height": 44}, "children": []},
            {
                "type": "ScrollArea",
                "frame": {"x": -105, "y": 0, "width": 370, "height": 874},
                "children": [
                    {"type": "Heading", "AXLabel": "Панель", "AXUniqueId": "screen.panel", "frame": {"x": -105, "y": 132, "width": 80, "height": 26}, "children": []},
                    {"type": "Button", "AXLabel": "Вклады", "frame": {"x": -105, "y": 1180, "width": 60, "height": 20}, "children": []},
                ],
            },
            {"type": "Heading", "AXLabel": "Подробности панели", "AXUniqueId": "screen.panel_detail", "frame": {"x": 86, "y": 464, "width": 228, "height": 26}, "children": []},
        ],
    }]
    flat_push: list[dict] = []
    client._transition_in_flight = False
    client._flatten(mid_push_roots, flat_push)
    assert client._transition_in_flight is True
    assert "screen.panel_detail" in {e.get("test_id") for e in flat_push}
    assert "screen.panel" not in {e.get("test_id") for e in flat_push}

    # On-screen horizontal carousel keeps off-screen cards at x=832
    carousel_roots = [{
        "type": "Application",
        "AXLabel": "TestApp",
        "frame": {"x": 0, "y": 0, "width": 402, "height": 874},
        "children": [{
            "type": "ScrollArea",
            "frame": {"x": 16, "y": 182, "width": 370, "height": 120},
            "children": [
                {"type": "Button", "AXLabel": "Первая", "frame": {"x": 16, "y": 232, "width": 180, "height": 40}, "children": []},
                {"type": "Button", "AXLabel": "Дальняя карта", "frame": {"x": 832, "y": 232, "width": 180, "height": 40}, "children": []},
            ],
        }],
    }]
    c_flat: list[dict] = []
    client._transition_in_flight = False
    client._flatten(carousel_roots, c_flat)
    assert client._transition_in_flight is False
    assert [el.label for el in analyze_screen(c_flat).interactive_elements] == ["Первая", "Дальняя карта"]


def test_analyze_screen_drops_zero_area_ghost_buttons() -> None:
    raw = [
        {"type": "Application", "label": "TestApp", "frame": {"x": 0, "y": 0, "width": 402, "height": 874}},
        {"type": "Button", "label": "Карусель", "test_id": "BackButton", "frame": {"x": 8, "y": 62, "width": 84, "height": 44}},
        {"type": "Button", "label": "Первая", "frame": {"x": 0, "y": 0, "width": 0, "height": 0}},
    ]
    assert [el.label for el in analyze_screen(raw).interactive_elements] == ["Карусель"]


# ---------------------------------------------------------------------------
# 3. Form retry WITH credentials vs auth_blocked_missing_credentials WITHOUT
# ---------------------------------------------------------------------------


class _LoginMockController:
    def __init__(self, *, succeed_on_submit: int | None = 2) -> None:
        self._width = 402
        self._height = 874
        self._logged_in = False
        self._submit_taps = 0
        self._succeed_on_submit = succeed_on_submit
        self.typed_fields: list[tuple[str | None, str]] = []
        self._last_read = None

    def _cur_epoch(self) -> int:
        return self._submit_taps + len(self.typed_fields)

    async def get_ui_elements(self, reuse: bool = False, web: bool = True) -> list[dict]:
        if not self._logged_in:
            return [
                {"type": "Application", "label": "App", "frame": {"x": 0, "y": 0, "width": 402, "height": 874}},
                {"type": "Heading", "label": "Вход", "frame": {"x": 170, "y": 70, "width": 60, "height": 22}},
                {"type": "TextField", "label": "Email", "test_id": "login.email", "enabled": True, "frame": {"x": 20, "y": 200, "width": 360, "height": 44}},
                {"type": "SecureTextField", "label": "Пароль", "test_id": "login.password", "enabled": True, "frame": {"x": 20, "y": 260, "width": 360, "height": 44}},
                {"type": "Button", "label": "Войти", "test_id": "login.submit", "enabled": True, "frame": {"x": 20, "y": 330, "width": 360, "height": 44}},
            ]
        return [
            {"type": "Application", "label": "App", "frame": {"x": 0, "y": 0, "width": 402, "height": 874}},
            {"type": "Heading", "label": "Главная", "frame": {"x": 160, "y": 70, "width": 80, "height": 22}},
            {"type": "Button", "label": "Профиль", "test_id": "home.profile", "enabled": True, "frame": {"x": 20, "y": 200, "width": 360, "height": 44}},
        ]

    async def set_text_in_field(self, test_id: str | None, label: str | None, text: str) -> bool:
        self.typed_fields.append((test_id, text))
        return True

    async def press_enter(self) -> bool:
        return True

    async def tap_by_id(self, test_id: str):
        from explorer.axe_client import TapResult
        if test_id == "login.submit":
            self._submit_taps += 1
            if self._succeed_on_submit is not None and self._submit_taps >= self._succeed_on_submit:
                self._logged_in = True
        return TapResult()

    async def tap_at(self, x: int, y: int):
        from explorer.axe_client import TapResult
        return TapResult()

    async def take_screenshot(self, max_dim: int | None = None) -> str:
        return ""


@pytest.mark.asyncio
async def test_engine_retries_flaky_login_when_credentials_present(tmp_path) -> None:
    ctrl = _LoginMockController(succeed_on_submit=2)
    eng = ExplorationEngine(
        controller=ctrl,
        app_bundle_id="com.example.flakylogin",
        output_dir=str(tmp_path),
        max_steps=10,
        mode="mc",
        test_data={"email": "tester@example.test", "password": "secretPassword1"},
    )
    graph = await eng.run()
    assert len(graph.nodes) == 2
    assert graph.stop_reason == "frontier_exhausted"
    assert graph.entry_blockers == []


@pytest.mark.asyncio
async def test_engine_reports_auth_blocker_without_fabricating_password_or_retrying(tmp_path) -> None:
    ctrl = _LoginMockController(succeed_on_submit=None)
    eng = ExplorationEngine(
        controller=ctrl,
        app_bundle_id="com.example.nopassword",
        output_dir=str(tmp_path),
        max_steps=10,
        mode="mc",
        test_data={},
    )
    graph = await eng.run()
    # Password was NEVER fabricated or typed
    assert all(fid != "login.password" for fid, _ in ctrl.typed_fields)
    # Form was NOT pointlessly retried without password (email typed only once)
    assert sum(1 for fid, _ in ctrl.typed_fields if fid == "login.email") == 1
    assert graph.stop_reason == "auth_blocked_missing_credentials"
    assert len(graph.entry_blockers) == 1
    assert "login.password" in graph.entry_blockers[0]

    report_txt = generate_stats_report(graph)
    assert "Entry blocked: yes" in report_txt
    assert "--- Entry Blockers ---" in report_txt
    assert "auth_blocked_missing_credentials" in report_txt


# ---------------------------------------------------------------------------
# 4. Routing contract + separate direct vs replay transition metrics
# ---------------------------------------------------------------------------


def test_find_path_contract_and_separate_direct_vs_replay_metrics() -> None:
    g = AppGraph(app_bundle_id="com.example.routing")
    for sid in ("login", "home", "accounts", "detail"):
        g.add_node(ScreenNode(screen_id=sid, name=sid))

    g.add_edge(GraphEdge(
        source_screen_id="login",
        target_screen_id="home",
        action=ActionDetail(action_type=ActionType.TAP, target_label="Войти"),
        success=False,
    ))
    assert g.find_path("login", "home") is None

    for note in (WRITTEN_OFF_NOTE, UNREACHABLE_NOTE, LOST_NOTE):
        g.add_edge(GraphEdge(
            source_screen_id="login",
            target_screen_id="home",
            action=ActionDetail(action_type=ActionType.TAP, target_label=note),
            success=True,
            notes=note,
        ))
    assert g.find_path("login", "home") is None

    # Direct edge home -> accounts, replay-only edge accounts -> home
    direct_e = GraphEdge(
        source_screen_id="home",
        target_screen_id="accounts",
        action=ActionDetail(action_type=ActionType.TAP, target_label="Счета"),
        success=True,
    )
    replay_e = GraphEdge(
        source_screen_id="accounts",
        target_screen_id="home",
        action=ActionDetail(action_type=ActionType.BACK, target_label="Back"),
        success=True,
        notes="replay",
    )
    g.add_edge(direct_e)
    g.add_edge(replay_e)

    assert g.total_screen_pairs_count == 2
    assert g.direct_screen_pairs_count == 1
    assert g.replay_count == 1
    report_txt = generate_stats_report(g)
    assert "Confirmed screen pairs: 2 (direct: 1, replay-only: 1)" in report_txt

    # Stale fallback & dead cutoff
    stale_e = GraphEdge(
        source_screen_id="accounts",
        target_screen_id="detail",
        action=ActionDetail(action_type=ActionType.TAP, target_label="Row"),
        success=True,
    )
    stale_e.replay_failed()
    g.add_edge(stale_e)
    assert g.find_path("accounts", "detail", allow_stale=False) is None
    assert g.find_path("accounts", "detail", allow_stale=True) == [stale_e]
    stale_e.replay_failed()
    assert g.find_path("accounts", "detail", allow_stale=True) is None
    assert find_nearest_unexplored(g, "login") is None


# ---------------------------------------------------------------------------
# 5, 6 & 7. Exit-cost Go-Explore, Search default, and PUCT FPU
# ---------------------------------------------------------------------------


def test_go_explore_exit_cost_and_puct_fpu() -> None:
    arch = GoExploreArchive()
    arch.update("trap_branch", total_actions=3, explored_actions=1, visit_count=1, exit_cost=6.0)
    arch.update("cheap_branch", total_actions=3, explored_actions=1, visit_count=1, exit_cost=0.5)

    pick = arch.best_frontier(
        exclude_current="hub",
        distances={"trap_branch": 2, "cheap_branch": 2},
        relaunch_cost=6.0,
        budget_pressure=1.0,
    )
    assert pick is not None and pick.state_id == "cheap_branch"

    ff = FormFiller(test_data={"email": "u@example.test", "password": "pw"})
    search_el = ElementSnapshot(kind=ElementKind.TEXT_FIELD, element_type="TextField", label="Запрос", test_id="search.field")
    assert ff.get_valid_value_for(search_el) == "test query"

    settings_node = ScreenNode(
        screen_id="s1",
        name="Настройки",
        interactive_elements=[
            ElementSnapshot(kind=ElementKind.BUTTON, element_type="Button", label="Профиль", frame={"x": 20, "y": 200, "width": 360, "height": 44}),
            ElementSnapshot(kind=ElementKind.BUTTON, element_type="Button", label="Выйти", frame={"x": 20, "y": 400, "width": 360, "height": 44}),
        ],
    )
    priors = structural_priors(settings_node)
    assert priors is not None and list(priors.values())[0] > list(priors.values())[1]

    priors_fpu = {"act_cell": 0.45, "act_banner": 0.55}
    fams = {"act_cell": "list_cell", "act_banner": "body_button"}
    low_c = PUCTSelector(c_puct=0.05, fpu_family_weight=0.4)
    high_c = PUCTSelector(c_puct=10.0, fpu_family_weight=0.4)
    for sel in (low_c, high_c):
        sel.record_family_outcome("list_cell", 1.0)
        sel.record_family_outcome("body_button", -0.5)
        sel.register_state("screen_x", ["act_cell", "act_banner"], priors=priors_fpu, action_families=fams)
    assert low_c.select("screen_x") == "act_cell"
    assert high_c.select("screen_x") == "act_banner"


# ---------------------------------------------------------------------------
# 8. Standalone CLI role execution without backend (Blocker #1)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cli_standalone_planner_call_url_priority_and_perception_opt_in(monkeypatch) -> None:
    for k in tuple(os.environ):
        if k.startswith("TA_"):
            monkeypatch.delenv(k, raising=False)

    # 8a. Offline launch without AI URL
    mode_off, prior_off, agents_off = _build_cli_ai_wiring("hybrid", llm_url=None)
    assert mode_off.value == "hybrid" and prior_off is None and agents_off == {}

    # 8b. Explicit CLI llm_url + model_name works cleanly in BOTH clean env and TA_LOCAL_ROLE_DEFAULTS=1
    target_url = "http://127.0.0.1:49379"
    for optin_env in (False, True):
        if optin_env:
            monkeypatch.setenv("TA_LOCAL_ROLE_DEFAULTS", "1")
        for mode_str in ("hybrid", "ai"):
            _, prior, agents = _build_cli_ai_wiring(mode_str, llm_url=target_url, model_name="mock")
            assert prior is not None and "planner" in agents

            requests_seen: list[tuple[str, dict]] = []

            async def _fake_send(self, request: httpx.Request, **kwargs):
                body = json.loads(request.content.decode()) if request.content else {}
                requests_seen.append((str(request.url), body))
                return httpx.Response(
                    200,
                    request=request,
                    json={
                        "data": [{"id": "mock"}],
                        "choices": [{"message": {"content": '{"0": 0.9}'}}],
                        "usage": {"prompt_tokens": 25, "completion_tokens": 5, "total_tokens": 30},
                    },
                )

            with patch.object(httpx.AsyncClient, "send", _fake_send):
                # Unconfigured perception roles return None without error
                for perc_key in ("context", "dynamic_perceiver", "screen_parser"):
                    p_ag = agents[perc_key]
                    assert await p_ag._resolver.resolve(p_ag.role, required=False) is None

                # Planner call hits 49379 (NEVER 8080) with model='mock'
                res = await agents["planner"].call([{"role": "user", "content": "test"}])
                assert res is not None
                assert res.model_name == "mock"
                assert res.content == '{"0": 0.9}'
                prior_out = await prior.client.chat("sys", "usr")
                assert prior_out == '{"0": 0.9}'

            assert requests_seen, "expected mocked HTTP requests"
            assert all(u.startswith(target_url) for u, _ in requests_seen)
            chat_models = [b.get("model") for u, b in requests_seen if u.endswith("/v1/chat/completions")]
            assert chat_models == ["mock", "mock"]

    # 8c. Explicit separate perception_url and per-role endpoint override
    _, _, custom_agents = _build_cli_ai_wiring(
        "ai",
        llm_url="http://127.0.0.1:49379",
        model_name="mock",
        perception_url="http://127.0.0.1:49380",
        role_endpoints={"SAFETY_GUARD": "http://127.0.0.1:49381"},
        role_models={"SAFETY_GUARD": "shield-custom"},
    )
    ctx_ep = await custom_agents["context"]._resolver.resolve(custom_agents["context"].role, required=False)
    saf_ep = await custom_agents["safety"]._resolver.resolve(custom_agents["safety"].role, required=False)
    assert ctx_ep is not None and ctx_ep.endpoint_url == "http://127.0.0.1:49380"
    assert saf_ep is not None and saf_ep.endpoint_url == "http://127.0.0.1:49381"
    assert saf_ep.model_name == "shield-custom"


@pytest.mark.asyncio
async def test_cli_unavailable_endpoint_degrades_gracefully_and_reports_telemetry(monkeypatch, tmp_path) -> None:
    for k in tuple(os.environ):
        if k.startswith("TA_"):
            monkeypatch.delenv(k, raising=False)

    _, prior, agents = _build_cli_ai_wiring("hybrid", llm_url="http://127.0.0.1:49399", model_name="down-model")

    async def _failing_send(self, request: httpx.Request, **kwargs):
        raise httpx.ConnectError("connection refused", request=request)

    timing.install()
    try:
        with patch.object(httpx.AsyncClient, "send", _failing_send):
            assert await agents["planner"].call([{"role": "user", "content": "hi"}]) is None
            ctrl = _LoginMockController(succeed_on_submit=1)
            eng = ExplorationEngine(
                controller=ctrl,
                app_bundle_id="com.example.offlineai",
                output_dir=str(tmp_path),
                max_steps=4,
                mode="hybrid",
                prior_provider=prior,
                agents=agents,
                test_data={"email": "u@example.test", "password": "pw"},
            )
            graph = await eng.run()
            assert len(graph.nodes) == 2
        snap = timing.snapshot()["ai_telemetry"]
    finally:
        timing.uninstall()

    assert snap["actual_model_used"] is False
    assert snap["models_actually_used"] == []
    assert snap["effective_mode"] == "hybrid_fallback_structural"
    assert set(snap["unavailable_model_roles"]) == {
        "CONTEXT_IDENTIFIER", "DYNAMIC_PERCEIVER", "SCREEN_PARSER"
    }
    assert snap["roles"]["PLANNER"]["errors"] >= 1
    assert snap["roles"]["PLANNER"]["fallbacks"] >= 1


# ---------------------------------------------------------------------------
# 9. Concurrent run telemetry isolation & allowlisted outcomes / partial pricing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_concurrent_runs_isolate_timing_and_telemetry_across_child_tasks_and_early_stop() -> None:
    ev_a_started = asyncio.Event()
    ev_b_stopped = asyncio.Event()

    async def run_a():
        timing.install()
        get_ai_telemetry().record_call("PLANNER", model_name="gemma-4-e4b", prompt_tokens=10)
        ev_a_started.set()
        await ev_b_stopped.wait()

        # Spawned child task must inherit run_a's session and remain active after run_b uninstalled!
        async def child_of_a():
            await asyncio.sleep(0.01)
            get_ai_telemetry().record_call("PLANNER", model_name="gemma-4-e4b", prompt_tokens=1)

        await asyncio.create_task(child_of_a())
        snap_a = timing.snapshot()
        timing.uninstall()
        return snap_a

    async def run_b():
        await ev_a_started.wait()
        timing.install()
        get_ai_telemetry().record_call("GROUNDER", model_name="ministral-3-8b", prompt_tokens=20)
        snap_b_before_stop = timing.snapshot()
        # Stopping run_b early must freeze run_b and must NOT stop or clear run_a
        timing.uninstall()
        ev_b_stopped.set()
        return snap_b_before_stop, timing.snapshot()

    snap_a, (snap_b1, snap_b2) = await asyncio.gather(run_a(), run_b())
    assert asyncio.sleep is timing._real_sleep

    tel_a = snap_a["ai_telemetry"]
    tel_b = snap_b2["ai_telemetry"]
    assert tel_a["total_tokens"] == 11
    assert tel_a["active_model_roles"] == ["PLANNER"]
    assert any(r["what"].startswith("sleep ") for r in snap_a["rows"])

    assert tel_b["total_tokens"] == 20
    assert tel_b["active_model_roles"] == ["GROUNDER"]
    assert snap_b1["ai_telemetry"]["total_tokens"] == 20


def test_ai_telemetry_fixed_outcome_codes_and_partial_tariff_rules() -> None:
    for raw_secret in ("Bearer SYNTHETIC", "code 4321", "a@example.com", "password=SuperSecret123"):
        code = sanitize_outcome_tag(raw_secret)
        assert code == "redacted_outcome"

    col = AITelemetryCollector()
    col.record_call(
        "PLANNER",
        model_name="ext-model",
        provider="external_http",
        prompt_tokens=1_000_000,
        completion_tokens=1_000_000,
        outcome="Bearer SYNTHETIC",
        tariff={"input_per_1m_usd": 0.20},  # output tariff missing while completion_tokens > 0!
    )
    col.record_fallback("PLANNER", "code 4321")
    snap = col.snapshot()
    dumped = json.dumps(snap, ensure_ascii=False)
    assert "SYNTHETIC" not in dumped
    assert "4321" not in dumped
    assert snap["roles"]["PLANNER"]["outcomes"] == {"redacted_outcome": 2}
    # Partial tariff with used unpriced output tokens -> unknown (None), never 0.20!
    assert snap["roles"]["PLANNER"]["cost_usd"] is None
    assert snap["total_cost_usd"] is None

    # Distinguish missing tariff (None) from explicit zero (0.0) and unused direction (0 tokens)
    assert compute_call_cost_usd(
        model_name="m",
        provider="external_http",
        prompt_tokens=1_000_000,
        completion_tokens=1_000_000,
        tariff={"input_per_1m_usd": 0.20},
    ) is None
    assert compute_call_cost_usd(
        model_name="m",
        provider="external_http",
        prompt_tokens=1_000_000,
        completion_tokens=1_000_000,
        tariff={"input_per_1m_usd": 0.20, "output_per_1m_usd": 0.0},
    ) == pytest.approx(0.20)
    assert compute_call_cost_usd(
        model_name="embed-m",
        provider="external_http",
        prompt_tokens=1_000_000,
        completion_tokens=0,
        tariff={"input_per_1m_usd": 0.20},
    ) == pytest.approx(0.20)


# ---------------------------------------------------------------------------
# 10. Second 27.12.2026 verification: URL privacy, auto model parity, external
#     pricing, empty/mixed-model telemetry, and mac_agent env isolation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_endpoint_url_sanitization_strips_userinfo_path_query_and_fragment(
    monkeypatch, tmp_path
) -> None:
    for k in tuple(os.environ):
        if k.startswith("TA_"):
            monkeypatch.delenv(k, raising=False)

    raw_url = "https://SYNTH_USER:SYNTH_PASS@api.invalid:8443/v1/SYNTH_PATH?key=SYNTH_KEY#SYNTH_HASH"
    assert sanitize_endpoint_url(raw_url) == "https://api.invalid:8443"
    assert sanitize_endpoint_url("http://SYNTH_USER@127.0.0.1:49379/secret?x=1#frag") == "http://127.0.0.1:49379"
    assert sanitize_endpoint_url("not-a-valid-url-SYNTH_KEY") == "invalid_endpoint"

    async def _fake_get(self, request: httpx.Request, **kwargs):
        return httpx.Response(200, request=request, json={"data": [{"id": "only-model"}]})

    timing.install()
    try:
        with patch.object(httpx.AsyncClient, "send", _fake_get):
            m, pr, a = _build_cli_ai_wiring("hybrid", raw_url, "only-model")
            eng = ExplorationEngine(
                controller=object(),
                app_bundle_id="com.example.privacy",
                output_dir=str(tmp_path),
                mode=m,
                prior_provider=pr,
                agents=a,
            )
            await eng._probe_configured_roles(get_ai_telemetry())
            snap_text = json.dumps(timing.snapshot(), ensure_ascii=False)
            fn = tmp_path / "timing.json"
            timing.save(str(fn))
            file_text = fn.read_text()
    finally:
        timing.uninstall()

    for marker in ("SYNTH_USER", "SYNTH_PASS", "SYNTH_PATH", "SYNTH_KEY", "SYNTH_HASH"):
        assert marker not in snap_text
        assert marker not in file_text

    saved_roles = json.loads(file_text)["ai_telemetry"]["roles"]
    assert saved_roles["PLANNER"]["configured_endpoint"] == "https://api.invalid:8443"


@pytest.mark.asyncio
async def test_shared_auto_model_discovery_and_external_pricing_across_planner_and_prior(
    monkeypatch, tmp_path
) -> None:
    for k in tuple(os.environ):
        if k.startswith("TA_"):
            monkeypatch.delenv(k, raising=False)

    def _make_mock(expected_model: str, events: list[tuple[str, str, int]], *, empty: bool = False):
        async def _mock(self, req: httpx.Request, **kw):
            if req.method == "GET":
                return httpx.Response(200, request=req, json={"data": [{"id": expected_model}]})
            body = json.loads(req.content.decode())
            mod = body["model"]
            code = 200 if mod == expected_model else 404
            events.append((str(req.url), mod, code))
            if code != 200:
                return httpx.Response(404, request=req, json={"error": "unknown model"})
            return httpx.Response(
                200,
                request=req,
                json={
                    "model": expected_model,
                    "choices": [{"message": {"content": "" if empty else '{"0": 0.8}'}}],
                    "usage": {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500},
                },
            )
        return _mock

    # 10a. Without --model (model_name=None), both Planner and prior auto-discover 'only-model'
    events_auto: list[tuple[str, str, int]] = []
    timing.install()
    try:
        _, prior, agents = _build_cli_ai_wiring("hybrid", "http://127.0.0.1:49379", None)
        with patch.object(httpx.AsyncClient, "send", _make_mock("only-model", events_auto)):
            r = await agents["planner"].call([{"role": "user", "content": "hi"}])
            p = await prior.client.chat("sys", "usr")
        snap_auto = timing.snapshot()["ai_telemetry"]
    finally:
        timing.uninstall()

    assert r is not None and bool(p)
    assert events_auto == [
        ("http://127.0.0.1:49379/v1/chat/completions", "only-model", 200),
        ("http://127.0.0.1:49379/v1/chat/completions", "only-model", 200),
    ]
    assert snap_auto["total_cost_usd"] == 0.0  # local 127.0.0.1 free execution
    assert snap_auto["models_actually_used"] == ["only-model"]
    assert snap_auto["successful_model_calls"] == 2

    # 10b. External HTTPS provider with tariff (1 USD / 1M in, 2 USD / 1M out) -> 0.002 + 0.002 = 0.004 USD
    monkeypatch.setenv(
        "TA_MODEL_PRICING_JSON",
        json.dumps({"only-model": {"input_per_1m_usd": 1.0, "output_per_1m_usd": 2.0}}),
    )
    events_ext: list[tuple[str, str, int]] = []
    timing.install()
    try:
        _, prior_ext, agents_ext = _build_cli_ai_wiring("hybrid", "https://example.invalid", "only-model")
        with patch.object(httpx.AsyncClient, "send", _make_mock("only-model", events_ext)):
            ep = await agents_ext["planner"]._resolver.resolve(agents_ext["planner"].role, required=False)
            assert ep is not None and ep.provider == "openai_compatible"
            await agents_ext["planner"].call([{"role": "user", "content": "hi"}])
            cost_after_one = timing.snapshot()["ai_telemetry"]["total_cost_usd"]
            await prior_ext.client.chat("sys", "usr")
            cost_after_two = timing.snapshot()["ai_telemetry"]["total_cost_usd"]
    finally:
        timing.uninstall()

    assert cost_after_one == pytest.approx(0.002)
    assert cost_after_two == pytest.approx(0.004)

    # 10c. External HTTPS provider WITHOUT tariff -> None even for a single RoleAgent call (never 0.0)
    monkeypatch.delenv("TA_MODEL_PRICING_JSON", raising=False)
    timing.install()
    try:
        _, _, agents_unk = _build_cli_ai_wiring("hybrid", "https://example.invalid", "only-model")
        with patch.object(httpx.AsyncClient, "send", _make_mock("only-model", [])):
            await agents_unk["planner"].call([{"role": "user", "content": "hi"}])
            snap_unk = timing.snapshot()["ai_telemetry"]
    finally:
        timing.uninstall()

    assert snap_unk["total_cost_usd"] is None
    assert snap_unk["roles"]["PLANNER"]["cost_usd"] is None

    # 10d. --role-endpoint override from localhost to external HTTPS charges external tariff (0.004 USD)
    monkeypatch.setenv(
        "TA_MODEL_PRICING_JSON",
        json.dumps({"only-model": {"input_per_1m_usd": 1.0, "output_per_1m_usd": 2.0}}),
    )
    events_ovr: list[tuple[str, str, int]] = []
    timing.install()
    try:
        _, prior_ovr, agents_ovr = _build_cli_ai_wiring(
            "hybrid",
            "http://127.0.0.1:49379",
            "unused-global-model",
            role_endpoints={"PLANNER": "https://role.invalid"},
            role_models={"PLANNER": "only-model"},
        )
        with patch.object(httpx.AsyncClient, "send", _make_mock("only-model", events_ovr)):
            await agents_ovr["planner"].call([{"role": "user", "content": "hi"}])
            await prior_ovr.client.chat("sys", "usr")
            snap_ovr = timing.snapshot()["ai_telemetry"]
    finally:
        timing.uninstall()

    assert events_ovr == [
        ("https://role.invalid/v1/chat/completions", "only-model", 200),
        ("https://role.invalid/v1/chat/completions", "only-model", 200),
    ]
    assert snap_ovr["total_cost_usd"] == pytest.approx(0.004)


@pytest.mark.asyncio
async def test_empty_responses_and_per_model_success_separation(monkeypatch, tmp_path) -> None:
    for k in tuple(os.environ):
        if k.startswith("TA_"):
            monkeypatch.delenv(k, raising=False)

    # 1. Model A ('model-good') succeeds while Model B ('model-404') fails in the SAME role
    col = AITelemetryCollector()
    col.record_call("PLANNER", model_name="model-good", provider="llama_cpp", prompt_tokens=50, completion_tokens=10, outcome="ok")
    col.record_call("PLANNER", model_name="model-404", provider="llama_cpp", error=True, fallback=True, outcome="http_error")
    snap_mix = col.snapshot()
    assert snap_mix["models_attempted"] == ["model-404", "model-good"]
    assert snap_mix["models_actually_used"] == ["model-good"]
    assert snap_mix["total_model_calls"] == 2
    assert snap_mix["successful_model_calls"] == 1

    # 2. Full ExplorationEngine run where server returns HTTP 200 with empty content '' for every call
    async def _empty_mock(self, req: httpx.Request, **kw):
        if req.method == "GET":
            return httpx.Response(200, request=req, json={"data": [{"id": "only-model"}]})
        return httpx.Response(
            200,
            request=req,
            json={
                "model": "only-model",
                "choices": [{"message": {"content": ""}}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500},
            },
        )

    timing.install()
    try:
        m, pr, a = _build_cli_ai_wiring("hybrid", "http://127.0.0.1:49379", "only-model")
        with patch.object(httpx.AsyncClient, "send", _empty_mock):
            eng = ExplorationEngine(
                controller=_LoginMockController(succeed_on_submit=1),
                app_bundle_id="com.example.emptyllm",
                output_dir=str(tmp_path),
                mode=m,
                prior_provider=pr,
                agents=a,
                max_steps=4,
                test_data={"email": "u@example.test", "password": "pw"},
            )
            await eng.run()
        snap_emp = timing.snapshot()["ai_telemetry"]
    finally:
        timing.uninstall()

    assert snap_emp["total_model_calls"] > 0
    assert snap_emp["http_ok_model_calls"] > 0
    assert snap_emp["total_tokens"] > 0
    assert snap_emp["successful_model_calls"] == 0
    assert snap_emp["applied_model_calls"] == 0
    assert snap_emp["actual_model_used"] is False
    assert snap_emp["models_actually_used"] == []
    assert snap_emp["effective_mode"] == "hybrid_fallback_structural"


@pytest.mark.asyncio
async def test_run_mac_agent_restores_process_env_and_does_not_leak_bus_mode(
    monkeypatch, tmp_path
) -> None:
    import explorer.profiles as prof_mod
    import explorer.worker as worker_mod
    from explorer.mac_agent import run_mac_agent
    from explorer.scenario_runner import ScenarioRunner

    for k in ("TA_USE_BUS", "TA_BUS_MODE", "TA_PROFILE_MODE", "TA_LOCAL_ROLE_DEFAULTS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("TA_SKIP_SIM_STARTUP", "1")
    monkeypatch.setattr(
        prof_mod,
        "detect_host_telemetry_async",
        lambda *_a, **_kw: asyncio.sleep(
            0,
            result={
                "profile_mode": "full_ai",
                "supported_modes": ["deterministic", "hybrid", "llm_only"],
                "hostname": "mac.local",
                "os_info": "macOS 27.3",
                "chip_name": "Apple M4 Max",
                "ram_gb": 64,
                "capabilities": {
                    "xcode_available": False,
                    "ios_simulator_count": 0,
                    "android_avd_count": 0,
                    "llm_reachable": True,
                    "bus_mode": "memory",
                    "bus_runners": 13,
                },
            },
        ),
    )

    async def _fake_hb(self, payload=None) -> bool:
        return True

    async def _fake_claim(self, payload=None):
        return None

    monkeypatch.setattr(worker_mod.BackendClient, "send_heartbeat", _fake_hb)
    monkeypatch.setattr(worker_mod.BackendClient, "claim_next", _fake_claim)

    stop_ev = asyncio.Event()
    asyncio.get_running_loop().call_later(0.08, stop_ev.set)
    await run_mac_agent(
        backend_url="http://127.0.0.1:8000",
        token="mkv_live_unit",
        profile_arg="full_ai",
        cache_dir=tmp_path / "cache",
        poll_interval=0.05,
        heartbeat_interval=0.05,
        json_events=False,
        stop_event=stop_ev,
    )

    # None of the full_ai bus/profile environment variables may leak after run_mac_agent stops
    for k in ("TA_USE_BUS", "TA_BUS_MODE", "TA_PROFILE_MODE", "TA_LOCAL_ROLE_DEFAULTS"):
        assert k not in os.environ

    runner = ScenarioRunner(controller=object(), scenarios=[], llm_client=object())
    assert runner._bus_mode is False


# ---------------------------------------------------------------------------
# 11. Final 27.12.2026 acceptance regressions: partial mac_agent startup/cancel
#     & concurrent env preservation, plus Planner out-of-range index rejection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mac_agent_restores_only_owned_env_across_partial_startup_cancel_and_concurrent_mutations(
    tmp_path,
) -> None:
    from explorer import mac_agent, profiles, worker

    for stage in (
        "normal",
        "worker_error",
        "telemetry_error",
        "startup_error",
        "cancel_startup",
        "concurrent_change",
    ):
        base_env = {
            "PATH": os.environ["PATH"],
            "HOME": os.environ["HOME"],
            "TA_BACKEND_URL": "http://before.invalid",
            "TA_WORKER_TOKEN": "",  # explicit empty string must be restored as "", not deleted!
            "TA_USE_BUS": "0",
            "TA_BUS_MODE": "0",
            "OTHER": "before",
        }
        reached = asyncio.Event()

        async def _detect(*_a, **_kw):
            if stage == "telemetry_error":
                raise RuntimeError("telemetry boom")
            return {
                "profile_mode": "full_ai",
                "supported_modes": ["hybrid"],
                "capabilities": {},
                "hostname": "unit",
                "os_info": "mock",
                "chip_name": "mock",
                "ram_gb": 32,
            }

        async def _runners(*_a, **_kw):
            if stage == "startup_error":
                raise RuntimeError("runners boom")
            if stage == "cancel_startup":
                reached.set()
                await asyncio.Event().wait()
            return []

        async def _loop(**kw):
            if stage == "worker_error":
                raise RuntimeError("worker boom")
            if stage == "concurrent_change":
                reached.set()
                await kw["stop_event"].wait()

        with (
            patch.dict(os.environ, base_env, clear=True),
            patch.object(profiles, "detect_host_telemetry_async", _detect),
            patch.object(mac_agent, "start_inprocess_bus_runners", _runners),
            patch.object(worker, "worker_loop", _loop),
        ):
            stop = asyncio.Event()
            if stage == "normal":
                stop.set()
            task = asyncio.create_task(
                mac_agent.run_mac_agent(
                    backend_url="http://unit.invalid",
                    token="synthetic_token",
                    cache_dir=tmp_path / stage,
                    profile_arg="full_ai",
                    stop_event=stop,
                )
            )
            if stage in ("cancel_startup", "concurrent_change"):
                await asyncio.wait_for(reached.wait(), timeout=2.0)
                if stage == "cancel_startup":
                    task.cancel()
                else:
                    os.environ["OTHER"] = "during"
                    os.environ["NEW_EXTERNAL_KEY"] = "added"
                    stop.set()

            if stage in ("normal", "concurrent_change"):
                await task
            elif stage == "cancel_startup":
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                with pytest.raises(RuntimeError):
                    await task

            expected = dict(base_env)
            if stage == "concurrent_change":
                expected["OTHER"] = "during"
                expected["NEW_EXTERNAL_KEY"] = "added"
            assert dict(os.environ) == expected, f"env mismatch after stage={stage}"


@pytest.mark.asyncio
async def test_planner_rejects_out_of_range_indices_in_plan_screen_choose_unexplored_and_prefetch(
    monkeypatch, tmp_path
) -> None:
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    for k in tuple(os.environ):
        if k.startswith("TA_"):
            monkeypatch.delenv(k, raising=False)

    fake_cache = SimpleNamespace(
        lookup_explore_plan=AsyncMock(return_value=None),
        store_explore_plan=AsyncMock(),
    )

    # 1. Both forms of plan_screen: {"order": ...} and {"plan": [{"index": ...}]}
    cases = [
        ({"order": [0, 1]}, True),
        ({"order": [99]}, False),
        ({"order": [-1]}, False),
        ({"order": [-0.5]}, False),
        ({"order": [1.9]}, False),
        ({"order": [-0.5, 1]}, True),
        ({"plan": [{"index": -0.5}]}, False),
        ({"plan": [{"index": 1.9}]}, False),
        ({"plan": [{"index": -0.5}, {"index": 1}]}, True),
        ({"order": []}, False),
        ({"order": [0, 99]}, True),
        ({"plan": [{"index": 99, "reason": "bad"}]}, False),
        ({"plan": [{"index": -1, "reason": "neg"}]}, False),
        ({"plan": [{"index": 1, "reason": "ok"}, {"index": 99, "reason": "skip"}]}, True),
    ]
    for payload_obj, is_valid in cases:
        async def _mock_plan(self, req: httpx.Request, **kw):
            return httpx.Response(
                200,
                request=req,
                json={
                    "data": [{"id": "demo"}],
                    "choices": [{"message": {"content": json.dumps(payload_obj)}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
                },
            )

        timing.install()
        try:
            with (
                patch.object(httpx.AsyncClient, "send", _mock_plan),
                patch("explorer.semantic_cache.get_semantic_cache", return_value=fake_cache),
            ):
                m, _, a = _build_cli_ai_wiring("ai", "http://127.0.0.1:49379", "demo")
                eng = ExplorationEngine(object(), "synthetic", str(tmp_path), mode=m, agents={"planner": a["planner"]})
                els = [
                    ElementSnapshot(kind=ElementKind.BUTTON, element_type="Button", label=nm, test_id=nm)
                    for nm in ("Books", "Films")
                ]
                node = ScreenNode(screen_id="fixture", name="Test", interactive_elements=els, elements=els)
                eng.graph.add_node(node)
                with patch.object(eng, "_select_action", return_value="fallback") as fb_mock:
                    picked = await eng._select_action_ai(node.screen_id, els)
            snap = timing.snapshot()["ai_telemetry"]
        finally:
            timing.uninstall()

        assert fb_mock.called is (not is_valid), f"fallback mismatch for {payload_obj}"
        assert snap["total_model_calls"] == 1
        assert snap["http_ok_model_calls"] == 1
        assert snap["total_tokens"] == 25
        assert snap["successful_model_calls"] == int(is_valid), f"useful mismatch for {payload_obj}"
        assert snap["applied_model_calls"] == int(is_valid), f"applied mismatch for {payload_obj}"
        assert snap["actual_model_used"] is is_valid
        if not is_valid:
            assert picked == "fallback"
        elif payload_obj in ({"order": [-0.5, 1]}, {"plan": [{"index": -0.5}, {"index": 1}]}):
            from explorer.engine import action_id_for
            assert picked == action_id_for(els[1])

    # 2. choose_unexplored + prefetch path (when planner has only choose_unexplored)
    for idx_val, is_valid in ((99, False), (-1, False), (-0.5, False), (1.9, False), (1, True)):
        async def _mock_step(self, req: httpx.Request, **kw):
            return httpx.Response(
                200,
                request=req,
                json={
                    "data": [{"id": "demo"}],
                    "choices": [{"message": {"content": json.dumps({"index": idx_val, "reason": "step"})}}],
                    "usage": {"prompt_tokens": 15, "completion_tokens": 4, "total_tokens": 19},
                },
            )

        timing.install()
        try:
            with patch.object(httpx.AsyncClient, "send", _mock_step):
                m, _, a = _build_cli_ai_wiring("ai", "http://127.0.0.1:49379", "demo")
                planner_step_only = a["planner"]
                # Disable plan_screen on this instance to exercise choose_unexplored + prefetch
                monkeypatch.delattr(type(planner_step_only), "plan_screen", raising=False)
                eng = ExplorationEngine(object(), "synthetic", str(tmp_path), mode=m, agents={"planner": planner_step_only})
                els = [
                    ElementSnapshot(kind=ElementKind.BUTTON, element_type="Button", label=nm, test_id=nm)
                    for nm in ("Books", "Films")
                ]
                node = ScreenNode(screen_id="fixture_step", name="StepTest", interactive_elements=els, elements=els)
                eng.graph.add_node(node)
                eng._prefetch_next_ai_step(node.screen_id)
                if eng._ai_step_prefetch is not None:
                    await eng._ai_step_prefetch[2]
                with patch.object(eng, "_select_action", return_value="fallback") as fb_mock:
                    await eng._select_action_ai(node.screen_id, els)
            snap_s = timing.snapshot()["ai_telemetry"]
        finally:
            timing.uninstall()

        assert fb_mock.called is (not is_valid)
        assert snap_s["successful_model_calls"] == int(is_valid)
        assert snap_s["applied_model_calls"] == int(is_valid)
        assert snap_s["actual_model_used"] is is_valid

    # 3. Full ExplorationEngine run in AI mode where every Planner reply is out-of-range [99]
    async def _all_invalid_mock(self, req: httpx.Request, **kw):
        if req.method == "GET":
            return httpx.Response(200, request=req, json={"data": [{"id": "demo"}]})
        return httpx.Response(
            200,
            request=req,
            json={
                "data": [{"id": "demo"}],
                "choices": [{"message": {"content": json.dumps({"order": [99]})}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
            },
        )

    timing.install()
    try:
        with (
            patch.object(httpx.AsyncClient, "send", _all_invalid_mock),
            patch("explorer.semantic_cache.get_semantic_cache", return_value=fake_cache),
        ):
            m, _, a = _build_cli_ai_wiring("ai", "http://127.0.0.1:49379", "demo")
            eng_full = ExplorationEngine(
                controller=_LoginMockController(succeed_on_submit=1),
                app_bundle_id="com.example.invalidplan",
                output_dir=str(tmp_path / "full_invalid"),
                mode=m,
                agents={"planner": a["planner"]},
                max_steps=4,
                test_data={"email": "u@example.test", "password": "pw"},
            )
            await eng_full.run()
        snap_full = timing.snapshot()["ai_telemetry"]
    finally:
        timing.uninstall()

    assert snap_full["successful_model_calls"] == 0
    assert snap_full["applied_model_calls"] == 0
    assert snap_full["actual_model_used"] is False
    assert snap_full["effective_mode"] == "ai_fallback_structural"
