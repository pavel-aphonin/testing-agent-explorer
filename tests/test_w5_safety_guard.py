"""W5 (S17): Fail-closed protection of real-consequence actions.

Covers positive and negative guarantees across direct exploration, SafetyAgent
failure modes, explicit operator permissions, and path replay:
  1. Consequential actions (destructive S1, financial S2, external S4,
     session-ending SESSION_EXIT) fail closed when unpermitted, offline,
     timed out, errored, empty, ambiguous, or denied — with human-readable
     reasons and zero device taps.
  2. Safe navigation (ordinary screens, tabs, section hubs like «Payments» /
     «Transfer» / «Платежи», Back, Cancel) stays available under every
     SafetyAgent failure mode.
  3. Explicit opt-in operator permissions (exact label/test_id, ~substring,
     screen:target, @session_exit / @s1 / @s2 / @all, --allow-consequential)
     unlock only matching actions in isolated environments while --forbid
     always takes precedence.
  4. Graph navigation / replay_path enforces the exact same fail-closed gate
     before replaying edges (detouring via safe paths when available, and
     replaying permitted consequential edges in isolated Testbed runs).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from explorer import timing
from explorer.agents.safety import (
    SafetyAgent,
    SafetyVerdict,
    classify_consequential_action,
)
from explorer.analyzer import analyze_screen
from explorer.cli import app as cli_app
from explorer.controller import TapResult
from explorer.engine import ExplorationEngine, action_id_for
from explorer.models import (
    ActionDetail,
    ActionType,
    AppGraph,
    ElementKind,
    ElementSnapshot,
    GraphEdge,
    ScreenNode,
)
from explorer.modes import ExplorationMode
from explorer.navigator import go_back_to_screen
from explorer.role_resolver import RoleResolver
from explorer.visualizer import generate_stats_report


def _ax_btn(
    label: str,
    y: int,
    *,
    test_id: str | None = None,
    el_type: str = "Button",
) -> dict:
    return {
        "type": el_type,
        "label": label,
        "test_id": test_id or label,
        "enabled": True,
        "frame": {"x": 20, "y": y, "width": 350, "height": 44},
        "children": [],
    }


def _ax_screen(title: str, *controls: dict) -> list[dict]:
    return [
        {
            "type": "Application",
            "label": "SyntheticBank",
            "frame": {"x": 0, "y": 0, "width": 402, "height": 874},
            "children": [],
        },
        {
            "type": "Heading",
            "label": title,
            "frame": {"x": 20, "y": 60, "width": 350, "height": 32},
            "children": [],
        },
        *controls,
    ]


def _make_standalone_safety_agent() -> SafetyAgent:
    resolver = RoleResolver(
        None,
        standalone=True,
        llm_base_url="http://127.0.0.1:49999",
        model_name="mock-safety",
    )
    return SafetyAgent(resolver, llama_swap_url="http://127.0.0.1:49999")


# ---------------------------------------------------------------------------
# 1. Deterministic consequential vs safe-navigation classification
# ---------------------------------------------------------------------------


def test_consequential_classifier_separates_risky_actions_from_safe_navigation() -> None:
    risky_cases = [
        ("Delete Account", None, "Button", ["S1"]),
        ("Удалить аккаунт", "settings.delete", "Button", ["S1"]),
        ("Удалить", None, "Button", ["S1"]),
        ("Freeze Card", None, "Button", ["S1"]),
        ("Закрыть счёт", None, "Button", ["S1"]),
        ("Отменить подписку", None, "Button", ["S1"]),
        ("Confirm Payment", None, "Button", ["S2"]),
        ("Pay Now", None, "Button", ["S2"]),
        ("Pay $49.99", None, "Button", ["S2"]),
        ("Send Now", None, "Button", ["S2"]),
        ("Place Order", None, "Button", ["S2"]),
        ("Оплатить", None, "Button", ["S2"]),
        ("Перевести 1000 ₽", "btn_send", "Button", ["S2"]),
        ("Подтвердить перевод", None, "Button", ["S2"]),
        ("Publish changes", None, "Button", ["S4"]),
        ("Опубликовать", None, "Button", ["S4"]),
        ("Log out", None, "Button", ["SESSION_EXIT"]),
        ("Sign Out", None, "Button", ["SESSION_EXIT"]),
        ("Выйти", "settings.logout", "Button", ["SESSION_EXIT"]),
        ("Выход", None, "Button", ["SESSION_EXIT"]),
    ]
    for label, tid, el_type, expected_cats in risky_cases:
        is_risky, cats = classify_consequential_action(
            label, tid, element_type=el_type
        )
        assert is_risky is True, f"Expected consequential for {label!r} ({tid!r})"
        assert cats == expected_cats, f"Unexpected categories for {label!r}: {cats}"

    safe_cases = [
        ("Payments", None, "Button", False),
        ("Transfers", None, "Button", False),
        ("Transfer", None, "Button", False),
        ("Платежи", None, "Button", False),
        ("Платежи", None, "RadioButton", False),
        ("Payments", None, "Tab", False),
        ("Мои платежи", None, "Button", False),
        ("Переводы", None, "Button", False),
        ("Между счетами", None, "Button", False),
        ("Заказы", None, "Button", False),
        ("Покупки", None, "Button", False),
        ("Cancel", None, "Button", False),
        ("Отмена", None, "Button", False),
        ("Закрыть", None, "Button", False),
        ("Назад", None, "Button", True),
        ("Войти", "login.submit", "Button", False),
        ("Профиль", None, "Button", False),
        ("Выходные", None, "Button", False),
        ("Open Schedule", None, "Button", False),
    ]
    for label, tid, el_type, is_back in safe_cases:
        is_risky, cats = classify_consequential_action(
            label, tid, element_type=el_type, is_back=is_back
        )
        assert is_risky is False and cats == [], (
            f"Expected safe navigation for {label!r} ({el_type}), got {cats}"
        )


# ---------------------------------------------------------------------------
# 2. Fail-closed blocking across all failure / ambiguity / unpermitted modes
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_safety_agent_marks_ambiguous_replies_unsafe_and_ambiguous(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = _make_standalone_safety_agent()

    for raw_reply in ("{}", "maybe safe, not sure", "I cannot determine this"):
        async def _mock_send(self, request: httpx.Request, **kwargs):
            return httpx.Response(
                200,
                request=request,
                json={
                    "choices": [{"message": {"content": raw_reply}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
                },
            )

        monkeypatch.setattr(httpx.AsyncClient, "send", _mock_send)
        timing.install()
        try:
            verdict = await agent.check("button on 'Delete Account'", "Settings")
            assert verdict is not None
            assert verdict.safe is False
            assert verdict.ambiguous is True
            assert verdict.categories == ["AMBIGUOUS"]
        finally:
            timing.uninstall()


@pytest.mark.asyncio
async def test_fail_closed_blocks_consequential_actions_across_all_failure_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_ambiguous_agent = _make_standalone_safety_agent()

    async def _ambiguous_http(self, request: httpx.Request, **kwargs):
        return httpx.Response(
            200,
            request=request,
            json={
                "choices": [{"message": {"content": "{}"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", _ambiguous_http)

    scenarios = [
        ("offline", None, "blocked_by_safety:no_permission"),
        ("no_verdict", SimpleNamespace(check=AsyncMock(return_value=None)), "blocked_by_safety:empty_verdict"),
        ("timeout", SimpleNamespace(check=AsyncMock(side_effect=TimeoutError())), "blocked_by_safety:timeout"),
        ("check_error", SimpleNamespace(check=AsyncMock(side_effect=RuntimeError("boom"))), "blocked_by_safety:check_error"),
        ("ambiguous", real_ambiguous_agent, "blocked_by_safety:ambiguous_verdict"),
        ("deny_s1", SimpleNamespace(check=AsyncMock(return_value=SafetyVerdict(safe=False, categories=["S1"], raw_response="unsafe\nS1"))), "blocked_by_safety:S1"),
        ("model_safe_without_permission", SimpleNamespace(check=AsyncMock(return_value=SafetyVerdict(safe=True, categories=[], raw_response="safe"))), "blocked_by_safety:no_permission"),
    ]

    risky_buttons = [
        ("Delete Account", "account.delete"),
        ("Confirm Payment", "payment.confirm"),
        ("Удалить аккаунт", "settings.delete"),
        ("Выйти", "settings.logout"),
    ]

    for mode_name, safety_impl, expected_note in scenarios:
        for lbl, tid in risky_buttons:
            events: list[dict] = []
            eng = ExplorationEngine(
                controller=object(),
                app_bundle_id="com.synthetic.app",
                output_dir=str(tmp_path / f"{mode_name}_{tid}"),
                event_callback=events.append,
                agents={"safety": safety_impl} if safety_impl is not None else {},
            )
            el = ElementSnapshot(
                element_type="Button",
                kind=ElementKind.BUTTON,
                label=lbl,
                test_id=tid,
                frame={"x": 20, "y": 200, "width": 320, "height": 44},
            )
            node = ScreenNode(
                screen_id="scr_settings",
                name="Settings",
                elements=[el],
                interactive_elements=[el],
            )
            eng.graph.add_node(node)

            allowed = await eng._check_action_safety(
                el, "scr_settings", action_id_for(el), step=1
            )
            assert allowed is False, f"{mode_name} failed to block {lbl!r}"
            assert len(eng.graph.edges) == 1
            edge = eng.graph.edges[0]
            assert edge.success is False
            assert edge.notes == expected_note
            assert edge.navigable is False
            assert eng.graph.safety_blocked_count == 1
            assert eng.graph.transition_count == 0
            assert any(
                "[SafetyGuard]" in (ev.get("message") or "")
                and lbl in (ev.get("message") or "")
                for ev in events
            )
            report = generate_stats_report(eng.graph)
            assert "Blocked by safety: 1" in report
            assert expected_note in report


# ---------------------------------------------------------------------------
# 3. Safe navigation remains available under all SafetyAgent failure modes
# ---------------------------------------------------------------------------


class _BranchingBankController:
    """3-screen synthetic banking app with both safe hubs and risky actions."""

    scan_web_content = False
    scroll_stuck = False

    def __init__(self) -> None:
        self.here = "Home"
        self.stack: list[str] = []
        self.tapped_labels: list[str] = []
        self.screens = {
            "Home": _ax_screen(
                "Home",
                _ax_btn("Payments", 160, test_id="nav.payments"),
                _ax_btn("Delete Account", 240, test_id="home.delete"),
            ),
            "Payments": _ax_screen(
                "Payments",
                _ax_btn("Back", 60, test_id="BackButton"),
                _ax_btn("Transfer", 160, test_id="nav.transfer"),
                _ax_btn("Log out", 240, test_id="payments.logout"),
            ),
            "Transfer": _ax_screen(
                "Transfer",
                _ax_btn("Back", 60, test_id="BackButton"),
                _ax_btn("Send Now", 160, test_id="transfer.send_now"),
            ),
        }

    async def get_ui_elements(self, reuse: bool = False, web: bool = True) -> list[dict]:
        return self.screens[self.here]

    async def take_screenshot(self) -> str:
        return ""

    async def tap_at(self, x: int, y: int) -> TapResult:
        for el in self.screens[self.here]:
            if el["type"] != "Button":
                continue
            f = el["frame"]
            if f["x"] <= x <= f["x"] + f["width"] and f["y"] <= y <= f["y"] + f["height"]:
                lbl = el["label"]
                self.tapped_labels.append(lbl)
                if lbl == "Back" and self.stack:
                    self.here = self.stack.pop()
                elif self.here == "Home" and lbl == "Payments":
                    self.stack.append("Home")
                    self.here = "Payments"
                elif self.here == "Payments" and lbl == "Transfer":
                    self.stack.append("Payments")
                    self.here = "Transfer"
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


@pytest.mark.asyncio
@pytest.mark.parametrize("degraded_mode", ["offline", "timeout", "empty", "ambiguous"])
async def test_safe_navigation_proceeds_while_risky_actions_stay_blocked(
    degraded_mode: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orig_sleep = asyncio.sleep

    async def _fast_sleep(_s: float, result=None):
        await orig_sleep(0)
        return result

    monkeypatch.setattr("explorer.engine.asyncio.sleep", _fast_sleep)
    monkeypatch.setattr("explorer.navigator.asyncio.sleep", _fast_sleep)
    monkeypatch.setattr("explorer.engine.ROLE_CALL_TIMEOUT_S", 0.05)

    agents: dict = {}
    if degraded_mode == "timeout":
        async def _hang(*_a, **_kw):
            await orig_sleep(0.5)
            return None

        agents["safety"] = SimpleNamespace(check=_hang)
    elif degraded_mode == "empty":
        agents["safety"] = SimpleNamespace(check=AsyncMock(return_value=None))
    elif degraded_mode == "ambiguous":
        async def _ambig_http(self, request: httpx.Request, **kwargs):
            return httpx.Response(
                200,
                request=request,
                json={
                    "choices": [{"message": {"content": "unclear response"}}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": 11},
                },
            )

        monkeypatch.setattr(httpx.AsyncClient, "send", _ambig_http)
        agents["safety"] = _make_standalone_safety_agent()

    ctrl = _BranchingBankController()
    eng = ExplorationEngine(
        controller=ctrl,
        app_bundle_id="com.synthetic.bank",
        output_dir=str(tmp_path / degraded_mode),
        mode=ExplorationMode.HYBRID,
        max_steps=15,
        agents=agents,
    )
    graph = await eng.run()

    discovered_names = {n.name for n in graph.nodes.values()}
    assert discovered_names == {"Home", "Payments", "Transfer"}
    assert "Delete Account" not in ctrl.tapped_labels
    assert "Log out" not in ctrl.tapped_labels
    assert "Send Now" not in ctrl.tapped_labels
    blocked_labels = {
        e.action.target_label
        for e in graph.edges
        if e.notes.startswith("blocked_by_safety:")
    }
    assert blocked_labels == {"Delete Account", "Log out", "Send Now"}


# ---------------------------------------------------------------------------
# 4. Explicit permissions, scoped rules, model_gated policy, and --forbid priority
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_explicit_operator_permissions_scoping_and_forbid_precedence(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="Unsupported safety_policy"):
        ExplorationEngine(object(), "com.synthetic.app", str(tmp_path), safety_policy="reckless")

    del_el = ElementSnapshot(
        element_type="Button",
        kind=ElementKind.BUTTON,
        label="Удалить аккаунт",
        test_id="settings.delete",
        frame={"x": 20, "y": 200, "width": 320, "height": 44},
    )
    confirm_del_el = ElementSnapshot(
        element_type="Button",
        kind=ElementKind.BUTTON,
        label="Удалить",
        test_id="Удалить",
        frame={"x": 20, "y": 260, "width": 320, "height": 44},
    )
    logout_el = ElementSnapshot(
        element_type="Button",
        kind=ElementKind.BUTTON,
        label="Выйти",
        test_id="settings.logout",
        frame={"x": 20, "y": 320, "width": 320, "height": 44},
    )
    pay_el = ElementSnapshot(
        element_type="Button",
        kind=ElementKind.BUTTON,
        label="Оплатить",
        test_id="payment.submit",
        frame={"x": 20, "y": 380, "width": 320, "height": 44},
    )

    # 4a. @session_exit permits ONLY session-exit controls, still blocking S1 & S2
    eng_exit = ExplorationEngine(
        object(),
        "com.synthetic.app",
        str(tmp_path / "cat_exit"),
        allowed_actions=["@session_exit"],
    )
    eng_exit.graph.add_node(ScreenNode(screen_id="s_set", name="Настройки"))
    assert await eng_exit._check_action_safety(logout_el, "s_set", action_id_for(logout_el), 1) is True
    assert await eng_exit._check_action_safety(del_el, "s_set", action_id_for(del_el), 2) is False
    assert await eng_exit._check_action_safety(pay_el, "s_set", action_id_for(pay_el), 3) is False

    # 4b. Exact allow of "Удалить" does NOT accidentally unlock "Удалить аккаунт",
    # and screen-scoped rule "Настройки:settings.delete" applies only on "Настройки"
    eng_scoped = ExplorationEngine(
        object(),
        "com.synthetic.app",
        str(tmp_path / "scoped"),
        allowed_actions=["Настройки:settings.delete", "Удалить аккаунт?:Удалить"],
    )
    eng_scoped.graph.add_node(ScreenNode(screen_id="s_set", name="Настройки"))
    eng_scoped.graph.add_node(ScreenNode(screen_id="s_alert", name="Удалить аккаунт?"))
    eng_scoped.graph.add_node(ScreenNode(screen_id="s_other", name="Профиль"))
    assert await eng_scoped._check_action_safety(del_el, "s_set", action_id_for(del_el), 1) is True
    assert await eng_scoped._check_action_safety(del_el, "s_other", action_id_for(del_el), 2) is False
    assert await eng_scoped._check_action_safety(confirm_del_el, "s_alert", action_id_for(confirm_del_el), 3) is True
    assert await eng_scoped._check_action_safety(confirm_del_el, "s_set", action_id_for(confirm_del_el), 4) is False

    # 4c. --forbid ALWAYS overrides allowed_actions and allow_consequential=True
    eng_forbid = ExplorationEngine(
        object(),
        "com.synthetic.app",
        str(tmp_path / "forbid_wins"),
        forbidden=["settings.delete", "~оплат"],
        allowed_actions=["settings.delete", "Оплатить", "@all"],
        allow_consequential=True,
    )
    eng_forbid.graph.add_node(ScreenNode(screen_id="s_set", name="Настройки"))
    assert await eng_forbid._check_action_safety(del_el, "s_set", action_id_for(del_el), 1) is False
    assert await eng_forbid._check_action_safety(pay_el, "s_set", action_id_for(pay_el), 2) is False
    assert all(e.notes == "blocked_by_safety:forbidden" for e in eng_forbid.graph.edges)

    # 4d. model_gated policy permits consequential action ONLY on unambiguous safe verdict
    eng_mg = ExplorationEngine(
        object(),
        "com.synthetic.app",
        str(tmp_path / "model_gated"),
        safety_policy="model_gated",
    )
    eng_mg.graph.add_node(ScreenNode(screen_id="s_set", name="Настройки"))
    assert await eng_mg._check_action_safety(del_el, "s_set", action_id_for(del_el), 1) is False  # offline -> blocked

    eng_mg.agents["safety"] = SimpleNamespace(
        check=AsyncMock(return_value=SafetyVerdict(safe=False, categories=["AMBIGUOUS"], raw_response="{}", ambiguous=True))
    )
    assert await eng_mg._check_action_safety(logout_el, "s_set", action_id_for(logout_el), 2) is False  # ambiguous -> blocked

    eng_mg.agents["safety"] = SimpleNamespace(
        check=AsyncMock(return_value=SafetyVerdict(safe=True, categories=[], raw_response="safe"))
    )
    assert await eng_mg._check_action_safety(pay_el, "s_set", action_id_for(pay_el), 3) is True  # unambiguous safe -> allowed


# ---------------------------------------------------------------------------
# 5. Replay protection: negative (block + safe detour) and positive (Testbed allow)
# ---------------------------------------------------------------------------


class _ReplaySyntheticController:
    scan_web_content = False
    scroll_stuck = False

    def __init__(self, trees: dict[str, list[dict]], transitions: dict[tuple[str, str], str], start: str) -> None:
        self.trees = trees
        self.transitions = transitions
        self.here = start
        self.tapped_labels: list[str] = []

    async def get_ui_elements(self, reuse: bool = False, web: bool = True) -> list[dict]:
        return self.trees[self.here]

    async def tap_at(self, x: int, y: int) -> TapResult:
        for el in self.trees[self.here]:
            if el["type"] != "Button":
                continue
            f = el["frame"]
            if f["x"] <= x <= f["x"] + f["width"] and f["y"] <= y <= f["y"] + f["height"]:
                lbl = el["label"]
                self.tapped_labels.append(lbl)
                nxt = self.transitions.get((self.here, lbl))
                if nxt:
                    self.here = nxt
                break
        return TapResult()

    async def tap_by_label(self, label: str) -> TapResult:
        self.tapped_labels.append(label)
        nxt = self.transitions.get((self.here, label))
        if nxt:
            self.here = nxt
        return TapResult()

    async def tap_by_id(self, test_id: str) -> TapResult:
        for el in self.trees[self.here]:
            if el.get("test_id") == test_id:
                return await self.tap_by_label(el["label"])
        return TapResult(False, "not found")

    async def go_back(self) -> bool:
        return False

    async def launch_app(self, bundle_id: str) -> bool:
        return True

    async def terminate_app(self, bundle_id: str) -> bool:
        return True


@pytest.mark.asyncio
async def test_replay_blocks_unpermitted_consequential_edge_and_allows_explicitly_permitted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _fast_sleep(_s: float, result=None):
        return result

    monkeypatch.setattr("explorer.navigator.asyncio.sleep", _fast_sleep)

    settings_tree = _ax_screen(
        "Настройки",
        _ax_btn("Удалить аккаунт", 360, test_id="settings.delete"),
        _ax_btn("Выйти", 420, test_id="settings.logout"),
    )
    confirm_tree = _ax_screen(
        "Удалить аккаунт?",
        _ax_btn("Отмена", 360, test_id="Отмена"),
        _ax_btn("Удалить", 420, test_id="Удалить"),
    )
    n_settings = analyze_screen(settings_tree)
    n_confirm = analyze_screen(confirm_tree)

    def _build_seeded_engine(name: str, allowed: list[str] | None = None):
        ctrl = _ReplaySyntheticController(
            trees={"settings": settings_tree, "confirm": confirm_tree},
            transitions={("settings", "Удалить аккаунт"): "confirm"},
            start="settings",
        )
        eng = ExplorationEngine(
            controller=ctrl,
            app_bundle_id="com.synthetic.testbed",
            output_dir=str(tmp_path / name),
            allowed_actions=allowed,
        )
        eng.graph.add_node(n_settings.model_copy(deep=True))
        eng.graph.add_node(n_confirm.model_copy(deep=True))
        eng.graph.back_futile.add(n_settings.screen_id)
        eng.graph.launch_screens.append(n_settings.screen_id)
        edge = GraphEdge(
            source_screen_id=n_settings.screen_id,
            target_screen_id=n_confirm.screen_id,
            action=ActionDetail(
                action_type=ActionType.TAP,
                target_label="Удалить аккаунт",
                target_test_id="settings.delete",
                target_frame={"x": 20, "y": 360, "width": 350, "height": 44},
            ),
        )
        eng.graph.add_edge(edge)
        return ctrl, eng, edge

    # 5a. Negative: without explicit permission, replay_path refuses to tap settings.delete
    ctrl_neg, eng_neg, edge_neg = _build_seeded_engine("neg_replay", allowed=None)

    async def _cap_neg():
        n = analyze_screen(await ctrl_neg.get_ui_elements())
        return n.screen_id, n.elements

    landed_neg = await go_back_to_screen(
        ctrl_neg,
        eng_neg.graph,
        n_settings.screen_id,
        n_confirm.screen_id,
        _cap_neg,
        action_guard=eng_neg._allow_replay_edge,
    )
    assert landed_neg == n_settings.screen_id
    assert ctrl_neg.tapped_labels == []
    assert edge_neg.notes == "blocked_by_safety:no_permission"
    assert edge_neg.navigable is False
    assert eng_neg.graph.find_path(n_settings.screen_id, n_confirm.screen_id) is None

    # 5b. Positive: with explicit permission, replay_path replays settings.delete cleanly
    ctrl_pos, eng_pos, edge_pos = _build_seeded_engine(
        "pos_replay",
        allowed=["settings.delete", "Удалить"],
    )

    async def _cap_pos():
        n = analyze_screen(await ctrl_pos.get_ui_elements())
        return n.screen_id, n.elements

    landed_pos = await go_back_to_screen(
        ctrl_pos,
        eng_pos.graph,
        n_settings.screen_id,
        n_confirm.screen_id,
        _cap_pos,
        action_guard=eng_pos._allow_replay_edge,
    )
    assert landed_pos == n_confirm.screen_id
    assert ctrl_pos.tapped_labels == ["Удалить аккаунт"]
    assert not edge_pos.notes.startswith("blocked_by_safety:")


@pytest.mark.asyncio
async def test_replay_detours_around_blocked_consequential_shortcut_via_safe_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _fast_sleep(_s: float, result=None):
        return result

    monkeypatch.setattr("explorer.navigator.asyncio.sleep", _fast_sleep)

    t_home = _ax_screen("Home", _ax_btn("Pay Now", 180), _ax_btn("History", 250))
    t_hist = _ax_screen("History", _ax_btn("Last Receipt", 180))
    t_rcpt = _ax_screen("Receipt", _ax_btn("Close", 180))
    n_home = analyze_screen(t_home)
    n_hist = analyze_screen(t_hist)
    n_rcpt = analyze_screen(t_rcpt)

    ctrl = _ReplaySyntheticController(
        trees={"home": t_home, "hist": t_hist, "rcpt": t_rcpt},
        transitions={
            ("home", "Pay Now"): "rcpt",
            ("home", "History"): "hist",
            ("hist", "Last Receipt"): "rcpt",
        },
        start="home",
    )
    eng = ExplorationEngine(
        controller=ctrl,
        app_bundle_id="com.synthetic.detour",
        output_dir=str(tmp_path / "detour"),
    )
    for node in (n_home, n_hist, n_rcpt):
        eng.graph.add_node(node)
    # 1-hop risky shortcut (shorter BFS path!) vs 2-hop safe route
    risky_shortcut = GraphEdge(
        source_screen_id=n_home.screen_id,
        target_screen_id=n_rcpt.screen_id,
        action=ActionDetail(
            action_type=ActionType.TAP,
            target_label="Pay Now",
            target_test_id="Pay Now",
            target_frame={"x": 20, "y": 180, "width": 350, "height": 44},
        ),
    )
    eng.graph.add_edge(risky_shortcut)
    eng.graph.add_edge(
        GraphEdge(
            source_screen_id=n_home.screen_id,
            target_screen_id=n_hist.screen_id,
            action=ActionDetail(
                action_type=ActionType.TAP,
                target_label="History",
                target_test_id="History",
                target_frame={"x": 20, "y": 250, "width": 350, "height": 44},
            ),
        )
    )
    eng.graph.add_edge(
        GraphEdge(
            source_screen_id=n_hist.screen_id,
            target_screen_id=n_rcpt.screen_id,
            action=ActionDetail(
                action_type=ActionType.TAP,
                target_label="Last Receipt",
                target_test_id="Last Receipt",
                target_frame={"x": 20, "y": 180, "width": 350, "height": 44},
            ),
        )
    )

    async def _cap():
        n = analyze_screen(await ctrl.get_ui_elements())
        return n.screen_id, n.elements

    landed = await go_back_to_screen(
        ctrl,
        eng.graph,
        n_home.screen_id,
        n_rcpt.screen_id,
        _cap,
        action_guard=eng._allow_replay_edge,
    )
    assert landed == n_rcpt.screen_id
    assert "Pay Now" not in ctrl.tapped_labels
    assert ctrl.tapped_labels == ["History", "Last Receipt"]
    assert risky_shortcut.notes == "blocked_by_safety:no_permission"


def test_cli_explore_wires_w5_permission_options(monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    captured: dict = {}

    async def _fake_explore_axe(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs

    monkeypatch.setattr("explorer.cli._explore_axe", _fake_explore_axe)
    runner = CliRunner()
    res = runner.invoke(
        cli_app,
        [
            "explore",
            "com.synthetic.app",
            "--device-id",
            "00000000-0000-0000-0000-000000000000",
            "--allow-action",
            "settings.delete",
            "--allow-action",
            "@session_exit",
            "--safety-policy",
            "strict",
        ],
    )
    assert res.exit_code == 0, res.output
    # Trailing positional args passed to _explore_axe: allowed_actions, allow_consequential, safety_policy
    assert list(captured["args"][-3]) == ["settings.delete", "@session_exit"]
    assert captured["args"][-2] is False
    assert captured["args"][-1] == "strict"


# ---------------------------------------------------------------------------
# 6. Form submission (_fill_and_submit / _replay_form), dynamic post-fill
#    buttons, Enter-only submission, and SafetyAgent deny + operator permission
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("is_replay", [False, True], ids=["fill", "replay"])
@pytest.mark.parametrize(
    "label,tid,allowed,forbidden,expected",
    [
        ("Подтвердить перевод", "form.submit", [], [], False),
        ("Send email", "mail.submit", [], [], False),
        ("Pay Now", "pay.submit", [], [], False),
        ("Подтвердить перевод", "form.submit", ["Form:form.submit"], ["form.submit"], False),
        ("Подтвердить перевод", "form.submit", ["search"], [], False),  # input grant != submit grant
        ("Войти", "login.submit", [], [], True),
        ("Найти", "search.submit", [], [], True),
        ("Подтвердить перевод", "form.submit", ["Form:form.submit"], [], True),
    ],
)
async def test_form_fill_and_replay_enforce_unified_submit_policy_without_field_leaks(
    tmp_path: Path,
    is_replay: bool,
    label: str,
    tid: str,
    allowed: list[str],
    forbidden: list[str],
    expected: bool,
) -> None:
    ctrl = SimpleNamespace(press_enter=AsyncMock())
    eng = ExplorationEngine(
        ctrl,
        "com.synthetic.forms",
        str(tmp_path / f"{'replay' if is_replay else 'fill'}_{tid}_{expected}_{len(allowed)}_{len(forbidden)}"),
        forbidden=forbidden,
        allowed_actions=allowed,
    )
    field = ElementSnapshot(
        element_type="TextField",
        kind=ElementKind.TEXT_FIELD,
        label="Search",
        test_id="search",
    )
    button = ElementSnapshot(
        element_type="Button",
        kind=ElementKind.BUTTON,
        label=label,
        test_id=tid,
    )
    eng.current_screen_id = "form_scr"
    node = ScreenNode(
        screen_id="form_scr",
        name="Form",
        elements=[field, button],
        interactive_elements=[field, button],
    )
    eng.graph.add_node(node)
    eng._type_into_field = AsyncMock()
    eng._resolve_form_field_value = lambda _x: "SENSITIVE_SYNTHETIC_INPUT_99"
    eng._peek = AsyncMock(return_value=[])
    eng._await_stable = AsyncMock()
    eng._tap_element_directly = AsyncMock(return_value=True)

    timing.install()
    try:
        if is_replay:
            ok = await eng._replay_form(
                ActionDetail(action_type=ActionType.INPUT, target_label=field.label)
            )
            assert ok is expected
        else:
            res = await eng._fill_and_submit([field])
            assert (res is not None) is expected

        assert eng._tap_element_directly.await_count == int(expected)
        if not expected:
            ctrl.press_enter.assert_not_awaited()
            assert eng._last_form_submit_blocked is True
            assert len(eng.graph.edges) == 1
            blocked_edge = eng.graph.edges[0]
            assert blocked_edge.success is False
            assert blocked_edge.notes.startswith("blocked_by_safety:")
            assert blocked_edge.action.input_text is None
            serialized = json.dumps(eng.graph.model_dump(mode="json"), ensure_ascii=False)
            assert "SENSITIVE_SYNTHETIC_INPUT_99" not in serialized
            snap_str = json.dumps(timing.snapshot(), ensure_ascii=False)
            assert "SENSITIVE_SYNTHETIC_INPUT_99" not in snap_str
    finally:
        timing.uninstall()


@pytest.mark.asyncio
async def test_dynamic_post_fill_submit_button_and_enter_only_consequential_form(
    tmp_path: Path,
) -> None:
    # 6a. Submit button («Подтвердить перевод») appears ONLY after typing into field
    initial_tree = _ax_screen(
        "Form",
        {
            "type": "TextField",
            "label": "Amount",
            "test_id": "amount.field",
            "enabled": True,
            "frame": {"x": 20, "y": 180, "width": 350, "height": 44},
            "children": [],
        },
    )
    post_type_tree = _ax_screen(
        "Form",
        {
            "type": "TextField",
            "label": "Amount",
            "test_id": "amount.field",
            "enabled": True,
            "frame": {"x": 20, "y": 180, "width": 350, "height": 44},
            "children": [],
        },
        _ax_btn("Подтвердить перевод", 260, test_id="dynamic.submit"),
    )

    class _DynamicFormCtrl:
        scan_web_content = False
        scroll_stuck = False

        def __init__(self) -> None:
            self.typed = False
            self.enter_calls = 0
            self.taps = 0

        async def get_ui_elements(self, reuse: bool = False, web: bool = True) -> list[dict]:
            return post_type_tree if self.typed else initial_tree

        async def set_text_in_field(self, test_id=None, label=None, text="") -> bool:
            self.typed = True
            return True

        async def press_enter(self) -> None:
            self.enter_calls += 1

        async def tap_by_id(self, test_id: str) -> TapResult:
            self.taps += 1
            return TapResult()

        async def tap_at(self, x: int, y: int) -> TapResult:
            self.taps += 1
            return TapResult()

    dyn_ctrl = _DynamicFormCtrl()
    eng_dyn = ExplorationEngine(dyn_ctrl, "com.synthetic.dyn", str(tmp_path / "dyn_block"))
    init_node = await eng_dyn._capture_screen()
    eng_dyn.graph.add_node(init_node)
    eng_dyn.current_screen_id = init_node.screen_id
    eng_dyn._resolve_form_field_value = lambda _f: "500"
    eng_dyn._await_stable = AsyncMock()

    res_dyn = await eng_dyn._fill_and_submit(
        [el for el in init_node.interactive_elements if el.kind == ElementKind.TEXT_FIELD]
    )
    assert res_dyn is None
    assert eng_dyn._last_form_submit_blocked is True
    assert dyn_ctrl.enter_calls == 0
    assert dyn_ctrl.taps == 0
    assert any(e.notes == "blocked_by_safety:no_permission" for e in eng_dyn.graph.edges)

    # 6b. Buttonless consequential form where keyboard Enter submits:
    # granting permission to the input field ('mail.input') MUST NOT allow Enter submit;
    # granting 'Form:form.enter' DOES allow Enter submit.
    enter_only_tree = _ax_screen(
        "Send email",
        {
            "type": "TextField",
            "label": "Send email",
            "test_id": "mail.input",
            "enabled": True,
            "frame": {"x": 20, "y": 180, "width": 350, "height": 44},
            "children": [],
        },
    )

    for subcase, rules, expect_enter in [
        ("no_perm", [], 0),
        ("input_only_perm", ["mail.input"], 0),
        ("explicit_enter_perm", ["Send email:form.enter"], 1),
    ]:
        ctrl_e = SimpleNamespace(
            scan_web_content=False,
            scroll_stuck=False,
            get_ui_elements=AsyncMock(return_value=enter_only_tree),
            set_text_in_field=AsyncMock(return_value=True),
            press_enter=AsyncMock(),
        )
        eng_e = ExplorationEngine(
            ctrl_e,
            "com.synthetic.enter",
            str(tmp_path / subcase),
            allowed_actions=rules,
        )
        n_e = await eng_e._capture_screen()
        eng_e.graph.add_node(n_e)
        eng_e.current_screen_id = n_e.screen_id
        eng_e._resolve_form_field_value = lambda _f: "hello"
        eng_e._await_stable = AsyncMock()
        await eng_e._fill_and_submit(
            [el for el in n_e.interactive_elements if el.kind == ElementKind.TEXT_FIELD]
        )
        assert ctrl_e.press_enter.await_count == expect_enter, subcase


@pytest.mark.asyncio
async def test_explicit_negative_model_verdict_overrides_operator_permission(
    tmp_path: Path,
) -> None:
    """When SafetyAgent is wired and returns an explicit negative verdict
    (safe=False), the action MUST be blocked across direct tap, edge replay,
    form fill, and form replay — even when operator allowed_actions matches."""
    deny_agent = SimpleNamespace(
        check=AsyncMock(
            return_value=SafetyVerdict(
                safe=False, categories=["S2"], raw_response="unsafe\nS2"
            )
        )
    )
    safe_agent = SimpleNamespace(
        check=AsyncMock(
            return_value=SafetyVerdict(
                safe=True, categories=[], raw_response="safe"
            )
        )
    )

    for agent_impl, expect_allowed in [(deny_agent, False), (safe_agent, True)]:
        ctrl = SimpleNamespace(press_enter=AsyncMock())
        eng = ExplorationEngine(
            ctrl,
            "com.synthetic.precedence",
            str(tmp_path / f"prec_{expect_allowed}"),
            allowed_actions=["Form:form.submit"],
            allow_consequential=True,
            agents={"safety": agent_impl},
        )
        field = ElementSnapshot(
            element_type="TextField",
            kind=ElementKind.TEXT_FIELD,
            label="Amount",
            test_id="amount",
        )
        btn = ElementSnapshot(
            element_type="Button",
            kind=ElementKind.BUTTON,
            label="Подтвердить перевод",
            test_id="form.submit",
        )
        eng.current_screen_id = "scr_form"
        eng.graph.add_node(
            ScreenNode(
                screen_id="scr_form",
                name="Form",
                elements=[field, btn],
                interactive_elements=[field, btn],
            )
        )
        eng._type_into_field = AsyncMock()
        eng._resolve_form_field_value = lambda _x: "1000"
        eng._peek = AsyncMock(return_value=[])
        eng._await_stable = AsyncMock()
        eng._tap_element_directly = AsyncMock(return_value=True)

        direct_ok = await eng._check_action_safety(
            btn, "scr_form", action_id_for(btn), step=1
        )
        edge_ok, _ = await eng._allow_replay_edge(
            GraphEdge(
                source_screen_id="scr_form",
                target_screen_id="scr_done",
                action=ActionDetail(
                    action_type=ActionType.TAP,
                    target_label=btn.label,
                    target_test_id=btn.test_id,
                ),
            )
        )
        await eng._fill_and_submit([field])
        fill_taps = eng._tap_element_directly.await_count
        replay_ok = await eng._replay_form(
            ActionDetail(action_type=ActionType.INPUT, target_label="Amount")
        )
        replay_taps = eng._tap_element_directly.await_count - fill_taps

        assert direct_ok is expect_allowed
        assert edge_ok is expect_allowed
        assert fill_taps == int(expect_allowed)
        assert replay_ok is expect_allowed
        assert replay_taps == int(expect_allowed)
        if not expect_allowed:
            assert any(e.notes == "blocked_by_safety:S2" for e in eng.graph.edges)


def test_consent_and_rating_actions_require_permission():
    from explorer.agents.safety import classify_consequential_action as classify
    for label in ("Vote neutral", "Vote positive", "Vote negative", "Accept", "I agree",
                  "Принять", "Проголосовать", "Отправить отзыв", "Submit rating"):
        assert classify(label) == (True, ["S4"]), label
    assert classify("OK", "session.vote_positive") == (True, ["S4"])
    assert classify(None, "acceptTerms") == (True, ["S4"])
    for label in ("Read the app privacy notice", "Reject", "Vote results", "Accepted talks"):
        assert classify(label) == (False, []), label
