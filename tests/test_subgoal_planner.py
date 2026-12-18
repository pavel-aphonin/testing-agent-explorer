"""Unit tests for Step 4: hierarchical sub-goal decomposition in ScenarioRunner."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from explorer.planning.subgoals import (
    has_composite_or_conditional_clauses,
    plan_subgoals,
)
from explorer.scenario_runner import ScenarioRunner


def test_composite_goal_detection() -> None:
    assert has_composite_or_conditional_clauses("Войди в приложение") is False
    assert has_composite_or_conditional_clauses("Открой раздел Платежи") is False
    assert (
        has_composite_or_conditional_clauses(
            "Переведи 1000 рублей между любыми двумя счетами. "
            "Если второго счёта нет - создай его сам. "
            "Убедись, что перевод действительно выполнился."
        )
        is True
    )
    assert (
        has_composite_or_conditional_clauses(
            "Send an attachment to Bob; if there is no Bob in contacts, add him first."
        )
        is True
    )


def test_plan_subgoals_parses_structured_json() -> None:
    class FakeLLM:
        async def chat(self, **kwargs: Any) -> str:
            return json.dumps(
                {
                    "needs_decomposition": True,
                    "reason": "На экране Между счетами доступен только один собственный счёт.",
                    "subgoals": [
                        {
                            "title": "Открыть второй счёт",
                            "goal": "Выйти на Главный экран и создать второй рублёвый счёт",
                            "expected_outcome": "Открыт второй счёт в рублях",
                        },
                        {
                            "title": "Перевести 1000 рублей",
                            "goal": "Вернуться в Между счетами и перевести 1000 рублей между своими счетами",
                            "expected_outcome": "Перевод 1000 рублей выполнен",
                        },
                    ],
                },
                ensure_ascii=False,
            )

    sgs, reason = asyncio.run(
        plan_subgoals(
            llm_client=FakeLLM(),
            parent_goal="Переведи 1000 рублей. Если второго счёта нет - создай его сам.",
            parent_expected_outcome="Перевод 1000 рублей выполнен",
            elements=[{"id": "Heading_1", "kind": "Heading", "label": "Между счетами"}],
        )
    )
    assert len(sgs) == 2
    assert sgs[0].title == "Открыть второй счёт"
    assert sgs[1].expected_outcome == "Перевод 1000 рублей выполнен"
    assert "один собственный" in reason


def test_scenario_runner_executes_subgoals_and_revisits_hub_without_loop_abort() -> None:
    """Simulates starting on Transfer screen (1 account) -> going to Main -> creating
    2nd account -> revisiting Main -> revisiting Transfer (now 2 accounts) -> completing transfer."""
    screens: dict[str, list[dict[str, Any]]] = {
        "transfer_1acc": [
            {"test_id": "h_tr", "type": "Heading", "label": "Между счетами", "frame": {"x": 16, "y": 60, "width": 200, "height": 30}},
            {"test_id": "acc_1", "type": "Button", "label": "Текущий счёт 100 000 ₽", "frame": {"x": 16, "y": 140, "width": 340, "height": 50}},
            {"test_id": "tab_main", "type": "RadioButton", "label": "Главный", "frame": {"x": 20, "y": 790, "width": 65, "height": 44}},
        ],
        "main_1acc": [
            {"test_id": "h_main", "type": "Heading", "label": "Иван", "frame": {"x": 16, "y": 60, "width": 120, "height": 30}},
            {"test_id": "btn_new", "type": "Button", "label": "Новый продукт", "frame": {"x": 16, "y": 320, "width": 340, "height": 48}},
            {"test_id": "tab_pay", "type": "RadioButton", "label": "Платежи", "frame": {"x": 100, "y": 790, "width": 65, "height": 44}},
        ],
        "main_2acc": [
            {"test_id": "h_main", "type": "Heading", "label": "Иван", "frame": {"x": 16, "y": 60, "width": 120, "height": 30}},
            {"test_id": "acc_2_card", "type": "StaticText", "label": "Второй счёт открыт · 0 ₽", "frame": {"x": 16, "y": 240, "width": 340, "height": 30}},
            {"test_id": "tab_pay", "type": "RadioButton", "label": "Платежи", "frame": {"x": 100, "y": 790, "width": 65, "height": 44}},
        ],
        "transfer_2acc": [
            {"test_id": "h_tr", "type": "Heading", "label": "Между счетами", "frame": {"x": 16, "y": 60, "width": 200, "height": 30}},
            {"test_id": "acc_1", "type": "Button", "label": "Текущий счёт 100 000 ₽", "frame": {"x": 16, "y": 140, "width": 340, "height": 50}},
            {"test_id": "acc_2", "type": "Button", "label": "Второй счёт 0 ₽", "frame": {"x": 16, "y": 210, "width": 340, "height": 50}},
            {"test_id": "btn_send", "type": "Button", "label": "Перевести 1000 ₽", "frame": {"x": 16, "y": 500, "width": 340, "height": 50}},
        ],
        "transfer_done": [
            {"test_id": "h_ok", "type": "Heading", "label": "Перевод 1 000 ₽ выполнен", "frame": {"x": 16, "y": 120, "width": 320, "height": 40}},
            {"test_id": "bal_info", "type": "StaticText", "label": "Баланс: 99 000 ₽ / 1 000 ₽", "frame": {"x": 16, "y": 180, "width": 320, "height": 30}},
        ],
    }

    class FakeController:
        def __init__(self) -> None:
            self.state = "transfer_1acc"

        async def get_ui_elements(self) -> list[dict[str, Any]]:
            return screens[self.state]

        async def tap_element(self, label: str = "", element_id: str | None = None) -> bool:
            target = element_id or label
            if self.state == "transfer_1acc" and target in ("tab_main", "Главный"):
                self.state = "main_1acc"
                return True
            if self.state == "main_1acc" and target in ("btn_new", "Новый продукт"):
                self.state = "main_2acc"
                return True
            if self.state == "main_2acc" and target in ("tab_pay", "Платежи"):
                self.state = "transfer_2acc"
                return True
            if self.state == "transfer_2acc" and target in ("btn_send", "Перевести 1000 ₽"):
                self.state = "transfer_done"
                return True
            return False

        async def tap_by_id(self, test_id: str) -> bool:
            return await self.tap_element(element_id=test_id)

        async def tap_by_label(self, label: str) -> bool:
            return await self.tap_element(label=label)

        async def tap_at(self, x: int, y: int) -> bool:
            for el in screens[self.state]:
                fr = el["frame"]
                if fr["x"] <= x <= fr["x"] + fr["width"] and fr["y"] <= y <= fr["y"] + fr["height"]:
                    return await self.tap_element(el["label"], el["test_id"])
            return False

    class ScriptedSubgoalLLM:
        async def chat(self, **kwargs: Any) -> str:
            sys_p = str(kwargs.get("system") or "")
            usr_p = str(kwargs.get("user") or "")
            if "иерархический планировщик" in sys_p:
                return json.dumps(
                    {
                        "needs_decomposition": True,
                        "reason": "Нужно сначала создать второй счёт, затем выполнить перевод.",
                        "subgoals": [
                            {
                                "title": "Создать второй счёт",
                                "goal": "Перейти на Главный и открыть Новый продукт",
                                "expected_outcome": "Второй счёт открыт",
                            },
                            {
                                "title": "Выполнить перевод 1000 ₽",
                                "goal": "Перейти в Платежи и нажать Перевести 1000 ₽",
                                "expected_outcome": "Перевод 1 000 ₽ выполнен",
                            },
                        ],
                    },
                    ensure_ascii=False,
                )
            if "соответствует ли текущий экран" in sys_p:
                if 'Ожидаемый результат: "Второй счёт открыт"' in usr_p and "Второй счёт открыт" in usr_p.split("Ожидаемый результат:")[0]:
                    return "yes\nВторой счёт открыт на главном экране."
                if 'Ожидаемый результат: "Перевод 1 000 ₽ выполнен"' in usr_p and "Перевод 1 000 ₽ выполнен" in usr_p.split("Ожидаемый результат:")[0]:
                    return "yes\nПеревод успешно выполнен."
                return "no\nЕщё на промежуточном экране."
            # Goal decide (match live screen element rows [Kind] id=...)
            if "Подцель 1/2" in usr_p:
                if "id=btn_new" in usr_p:
                    return json.dumps(
                        {
                            "done": False,
                            "reason": "Открываем второй счёт",
                            "actions": [{"action": "tap", "element_id": "btn_new", "reasoning": "Новый продукт"}],
                        }
                    )
                if "id=tab_main" in usr_p:
                    return json.dumps(
                        {
                            "done": False,
                            "reason": "Уходим на Главный экран",
                            "actions": [{"action": "tap", "element_id": "tab_main", "reasoning": "На Главный"}],
                        }
                    )
            if "Подцель 2/2" in usr_p:
                if "id=btn_send" in usr_p:
                    return json.dumps(
                        {
                            "done": False,
                            "reason": "Подтверждаем перевод 1000 ₽",
                            "actions": [{"action": "tap", "element_id": "btn_send", "reasoning": "Перевести"}],
                        }
                    )
                if "id=tab_pay" in usr_p:
                    return json.dumps(
                        {
                            "done": False,
                            "reason": "Возвращаемся в Платежи",
                            "actions": [{"action": "tap", "element_id": "tab_pay", "reasoning": "В Платежи"}],
                        }
                    )
            return json.dumps({"done": True, "reason": "Готово", "actions": []})

    emitted: list[dict[str, Any]] = []

    async def capture_event(ev: dict[str, Any]) -> None:
        emitted.append(ev)

    ctrl = FakeController()
    scenario = {
        "id": "sc-subgoals",
        "title": "Составной перевод",
        "graph": {
            "version": 2,
            "nodes": [
                {"id": "n_start", "type": "start", "data": {}},
                {
                    "id": "n_goal",
                    "type": "goal",
                    "data": {
                        "description": (
                            "Переведи 1000 рублей между любыми двумя счетами. "
                            "Если второго счёта нет - создай его сам. "
                            "Убедись, что перевод действительно выполнился."
                        ),
                        "expected_outcome": "Перевод 1 000 ₽ выполнен",
                        "max_steps": 15,
                    },
                },
                {"id": "n_end", "type": "end", "data": {}},
            ],
            "edges": [
                {"id": "e1", "source": "n_start", "target": "n_goal"},
                {"id": "e2", "source": "n_goal", "target": "n_end"},
            ],
        },
    }
    runner = ScenarioRunner(
        controller=ctrl,
        scenarios=[scenario],
        llm_client=ScriptedSubgoalLLM(),
        event_callback=capture_event,
        actions=[{"code": "tap", "name": "Tap", "description": "Tap element", "arguments_schema": {}}],
        settle_timeout_ms=0,
    )
    summary = asyncio.run(runner.run_all())
    assert summary["completed"] == 1
    assert summary["failed"] == 0
    assert ctrl.state == "transfer_done"
    goal_actions = [e.get("action") for e in emitted if e.get("type") == "scenario.goal_action"]
    assert "subgoal_plan" in goal_actions
    assert "subgoal_completed" in goal_actions


def test_duplicate_unlabeled_buttons_deduplicated_and_landmarks_forwarded() -> None:
    from explorer.goal_schema import build_elements_block

    elements = [
        {"type": "Heading", "label": "Между счетами", "test_id": "Между счетами", "frame": {"x": 135, "y": 68, "width": 132, "height": 20}},
        {"type": "Button", "label": None, "test_id": None, "frame": {"x": 20, "y": 108.3, "width": 362, "height": 80}},
        {"type": "Button", "label": None, "test_id": None, "frame": {"x": 20, "y": 189.3, "width": 362, "height": 80}},
        {"type": "Button", "label": None, "test_id": None, "frame": {"x": 20, "y": 108.3, "width": 362, "height": 80}},
        {"type": "Button", "label": None, "test_id": None, "frame": {"x": 20, "y": 189.3, "width": 362, "height": 80}},
    ]
    block, ids = build_elements_block(elements)
    # Only 1 top card (y=108) and 1 bottom card (y=189) should be emitted, not 4 duplicates
    assert block.count("y=108") == 1
    assert block.count("y=189") == 1
    assert len(ids) == 3

    seen_prompts: list[dict[str, Any]] = []

    class InspectingLLM:
        async def chat(self, **kwargs: Any) -> str:
            seen_prompts.append(kwargs)
            return json.dumps({"needs_decomposition": False, "reason": "ok", "subgoals": []})

    asyncio.run(
        plan_subgoals(
            llm_client=InspectingLLM(),
            parent_goal="Переведи 1000 рублей. Если второго счёта нет - создай его сам.",
            parent_expected_outcome="Суммы изменились",
            elements=elements,
            screenshot_b64="ZmFrZV9wbmc=",
            known_app_screens=["Экран «Главный»: [Текущий счёт. 100 000 ₽, Новый продукт]"],
        )
    )
    assert seen_prompts
    assert seen_prompts[0].get("images") == ["ZmFrZV9wbmc="]
    assert "Новый продукт" in seen_prompts[0]["user"]
