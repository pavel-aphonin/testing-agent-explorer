"""Tests for Stage 1A: Unified ScenarioRunner + ExplorationEngine AppGraph & SDUI hygiene."""

from __future__ import annotations

import asyncio
from pathlib import Path

from explorer.analyzer import analyze_screen
from explorer.engine import ExplorationEngine
from explorer.modes import ExplorationMode
from explorer.scenario_runner import ScenarioRunner


class _FakeUnifiedController:
    def __init__(self) -> None:
        self._state = "login"
        self._width = 402
        self._height = 874

    async def get_ui_elements(self, reuse: bool = False, web: bool = True) -> list[dict]:
        if self._state == "login":
            return [
                {"id": "app", "type": "Application", "label": "Деньги", "frame": {"x": 0, "y": 0, "width": 402, "height": 874}},
                {"id": "Heading_vhod", "type": "Heading", "label": "Вход", "frame": {"x": 20, "y": 80, "width": 200, "height": 30}},
                {"id": "loginField", "type": "TextField", "test_id": "loginField", "label": "Login", "value": "", "frame": {"x": 20, "y": 200, "width": 360, "height": 44}},
                {"id": "enterBtn", "type": "Button", "test_id": "enterBtn", "label": "Войти", "frame": {"x": 20, "y": 300, "width": 360, "height": 48}},
            ]
        if self._state == "cabinet":
            return [
                {"id": "app", "type": "Application", "label": "Деньги", "frame": {"x": 0, "y": 0, "width": 402, "height": 874}},
                {"id": "Heading_main", "type": "Heading", "label": "Главный", "frame": {"x": 20, "y": 64, "width": 160, "height": 28}},
                {"id": "profileBtn", "type": "Button", "test_id": "profileBtn", "label": "Иван, профиль", "frame": {"x": 20, "y": 110, "width": 200, "height": 44}},
                {"id": "payTab", "type": "RadioButton", "test_id": "payTab", "label": "Платежи", "value": "0", "frame": {"x": 82, "y": 792, "width": 77, "height": 48}},
            ]
        return [
            {"id": "app", "type": "Application", "label": "Деньги", "frame": {"x": 0, "y": 0, "width": 402, "height": 874}},
            {"id": "Heading_pay", "type": "Heading", "label": "Платежи", "frame": {"x": 20, "y": 64, "width": 160, "height": 28}},
            {"id": "backButton", "type": "Button", "test_id": "backButton", "label": "Назад", "frame": {"x": 8, "y": 56, "width": 49, "height": 44}},
        ]

    async def take_screenshot(self, max_dim: int | None = None) -> str:
        return "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="

    async def tap_field_and_type_via_keyboard(self, test_id, label, text, **kwargs):
        return True, None

    async def tap_by_id(self, test_id: str):
        if test_id == "enterBtn":
            self._state = "cabinet"
        elif test_id == "payTab":
            self._state = "payments"
        elif test_id == "backButton":
            self._state = "cabinet"
        return type("TapRes", (), {"ok": True, "error": None})()

    async def tap_at(self, x: int, y: int):
        if y >= 780:
            self._state = "payments"
        return type("TapRes", (), {"ok": True, "error": None})()

    async def tap_by_label(self, label: str, element_type: str | None = None):
        if "Войти" in (label or ""):
            self._state = "cabinet"
        elif "Платежи" in (label or ""):
            self._state = "payments"
        return type("TapRes", (), {"ok": True, "error": None})()


def test_sdui_generic_element_hygiene_and_button_dedup() -> None:
    elements = [
        {"type": "Application", "label": "Деньги", "frame": {"x": 0, "y": 0, "width": 402, "height": 874}},
        {"type": "Heading", "label": "Между счетами", "frame": {"x": 135, "y": 68, "width": 132, "height": 20}},
        # Duplicate button emitted twice by SDUI container
        {"type": "Button", "label": "", "frame": {"x": 20, "y": 108, "width": 362, "height": 80}},
        {"type": "Button", "label": "", "frame": {"x": 20, "y": 108, "width": 362, "height": 80}},
        # Passive full-width 18pt subtitle GenericElement — must NOT be clickable
        {"type": "GenericElement", "label": "Зачисление происходит моментально", "frame": {"x": 24, "y": 285, "width": 354, "height": 18}},
        # Multi-word status GenericElement — must NOT be clickable
        {"type": "GenericElement", "label": "Числовой код", "value": "Введите код от 4 до 8 цифр", "frame": {"x": 80, "y": 191, "width": 240, "height": 28}},
        # Unlabelled spacer GenericElement — must NOT be clickable
        {"type": "GenericElement", "label": "", "frame": {"x": 12, "y": 1345, "width": 80, "height": 80}},
        # Composite SDUI promo card: keep first line, drop trailing subtitle line
        {"type": "Group", "label": "Получите до 14%, Самая высокая ставка уже ждёт", "frame": {"x": 20, "y": 527, "width": 160, "height": 120}},
        {"type": "GenericElement", "label": "Получите до 14%", "frame": {"x": 28, "y": 543, "width": 130, "height": 36}},
        {"type": "GenericElement", "label": "Самая высокая ставка уже ждёт", "frame": {"x": 28, "y": 589, "width": 130, "height": 34}},
        # Legitimate RN GenericElement with explicit test_id — MUST remain clickable
        {"type": "GenericElement", "test_id": "rn_submit_touchable", "label": "Отправить", "frame": {"x": 20, "y": 700, "width": 362, "height": 48}},
    ]
    node = analyze_screen(elements)
    labels = [(e.element_type, e.label, e.test_id) for e in node.interactive_elements]
    # Duplicate Button(20,108) collapsed to 1; passive GenericElements dropped; card head + RN touchable kept
    assert sum(1 for t, _, _ in labels if t == "Button") == 1
    assert any(tid == "rn_submit_touchable" for _, _, tid in labels)
    assert any(lbl == "Получите до 14%" for _, lbl, _ in labels)
    assert not any(lbl == "Зачисление происходит моментально" for _, lbl, _ in labels)
    assert not any(lbl == "Числовой код" for _, lbl, _ in labels)
    assert not any(lbl == "Самая высокая ставка уже ждёт" for _, lbl, _ in labels)


def test_unified_scenario_and_exploration_share_single_app_graph(tmp_path: Path) -> None:
    events: list[dict] = []

    async def _sink(ev: dict) -> None:
        events.append(ev)

    async def _run() -> None:
        ctrl = _FakeUnifiedController()
        engine = ExplorationEngine(
            controller=ctrl,
            app_bundle_id="com.aweassist.app",
            output_dir=str(tmp_path),
            mode=ExplorationMode.MC,
            max_steps=2,
            event_callback=_sink,
            test_data={"password": "secret_val_do_not_leak"},
        )
        scenarios = [
            {
                "id": "sc1",
                "title": "Login scenario",
                "steps": [
                    {"action": "input", "element_label": "Login", "value": "{{password}}"},
                    {"action": "tap", "element_label": "Войти"},
                ],
            }
        ]
        sr = ScenarioRunner(
            controller=ctrl,
            scenarios=scenarios,
            test_data={"password": "secret_val_do_not_leak"},
            event_callback=_sink,
            settle_timeout_ms=0,
            graph_recorder=engine.record_scenario_transition,
        )
        summary = await sr.run_all()
        assert summary["completed"] == 2
        assert len(engine.graph.nodes) >= 2
        assert len(engine.graph.edges) == 2
        # Secret value must be masked in recorded graph edges and emitted events
        for edge in engine.graph.edges:
            assert edge.action.input_text != "secret_val_do_not_leak"

        final_graph = await engine.run()
        # Free exploration built directly on top of scenario nodes & edges
        assert len(final_graph.nodes) >= 3
        assert len(final_graph.edges) >= 3
        edge_events = [e for e in events if e.get("type") == "edge_discovered"]
        step_indices = [e["step_idx"] for e in edge_events]
        assert step_indices == sorted(step_indices)
        assert step_indices[0] == 1

    asyncio.run(_run())
