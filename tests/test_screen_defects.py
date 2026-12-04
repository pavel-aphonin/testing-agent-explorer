"""Defects as a result of the run (PER-903).

The report listed screens and transitions but not what was wrong on them:
error banners, content the app says is unavailable («Страхование» on
aweassist), panels stuck loading. Each captured screen now carries the
signs it shows, and the graph keeps them in a separate ``defects`` field.
"""

from __future__ import annotations

import json
from pathlib import Path

from explorer.analyzer import analyze_screen
from explorer.axe_client import AXeExplorerClient
from explorer.models import AppGraph
from explorer.visualizer import generate_stats_report

FIXTURES = Path(__file__).parent / "fixtures"


def _text_node(label: str, type_: str = "StaticText", y: int = 300) -> dict:
    return {
        "type": type_,
        "AXLabel": label,
        "AXUniqueId": None,
        "AXValue": None,
        "frame": {"x": 16, "y": y, "width": 370, "height": 40},
        "enabled": True,
        "role_description": "text",
        "subrole": None,
        "children": [],
    }


def _fixture_screen(name: str, extra: list[dict] = ()):
    raw = json.loads((FIXTURES / name).read_text())
    raw[0]["children"].extend(extra)
    elements: list[dict] = []
    AXeExplorerClient()._flatten(raw, elements)
    return analyze_screen(elements)


def _el(label, type_="StaticText", y=300, **extra):
    return {"type": type_, "label": label, "frame": {"x": 0, "y": y, "width": 402, "height": 40}, **extra}


def _kinds(node) -> list[str]:
    return [d.kind for d in node.defects]


# --- capture: the fixture screens -------------------------------------------


def test_screen_with_an_error_banner_has_a_defect():
    banner = "Не удалось загрузить данные. Попробуйте позже"
    node = _fixture_screen("ios27_accounts_uikit_table.json", [_text_node(banner)])

    assert [(d.kind, d.text) for d in node.defects] == [("error_banner", banner)]
    assert node.defects[0].severity == "error"


def test_ordinary_screens_have_no_defects():
    for name in (
        "ios27_accounts_uikit_table.json",
        "ios27_settings_delete_alert.json",
        "ios27_profile_edit_sheet.json",
        "ios27_login_with_keyboard.json",
    ):
        assert _fixture_screen(name).defects == [], name


# --- the rules ----------------------------------------------------------------


def test_unavailable_content_is_a_defect():
    node = analyze_screen([_el("Страхование", "Heading", y=80), _el("Раздел временно недоступен")])

    assert _kinds(node) == ["unavailable"]
    assert node.defects[0].severity == "warning"


def test_english_error_alert_is_a_defect():
    node = analyze_screen([_el("Something went wrong", "Alert"), _el("OK", "Button", y=500)])

    assert _kinds(node) == ["error_banner"]


def test_a_button_about_errors_is_not_a_defect():
    # A menu item, not a message from the app.
    node = analyze_screen([_el("Сообщить об ошибке", "Button"), _el("Помощь", "Heading", y=80)])

    assert node.defects == []


def test_typed_text_is_not_a_defect():
    # The agent types junk into fields; the field's value is ours, not the app's.
    node = analyze_screen([_el("Имя", "TextField", value="error failed")])

    assert node.defects == []


def test_text_under_a_modal_belongs_to_the_screen_below():
    node = analyze_screen([
        _el("Ошибка сети", y=100, obscured=True),
        _el("Отмена", "Button", y=600),
        _el("Удалить аккаунт?", y=560),
    ])

    assert node.defects == []


def test_empty_state_with_a_positive_count_is_a_defect():
    node = analyze_screen([_el("Мои операции (3)", "Heading", y=80), _el("Нет операций")])

    assert _kinds(node) == ["empty_with_data"]
    assert "Нет операций" in node.defects[0].text


def test_empty_state_alone_is_not_a_defect():
    node = analyze_screen([_el("Мои операции", "Heading", y=80), _el("Нет операций")])

    assert node.defects == []


def test_spinner_still_on_screen_is_a_stuck_panel():
    node = analyze_screen([_el("Кредиты", "Heading", y=80), _el("In progress", "ActivityIndicator")])

    assert _kinds(node) == ["stuck_loading"]


def test_determinate_progress_bar_is_not_a_defect():
    node = analyze_screen([_el("Шаг 2 из 5", "ProgressIndicator", value="40%")])

    assert node.defects == []


def test_one_defect_per_text():
    node = analyze_screen([_el("Ошибка: сервис недоступен"), _el("Ошибка: сервис недоступен", y=400)])

    assert _kinds(node) == ["error_banner"]


# --- graph.json and the report -----------------------------------------------


def _banner_node():
    return analyze_screen([_el("Кредиты", "Heading", y=80), _el("Произошла ошибка")])


def test_graph_keeps_defects_in_a_separate_field(tmp_path):
    graph = AppGraph(app_bundle_id="com.example")
    banner = _banner_node()
    graph.add_node(banner)
    graph.add_node(_banner_node())  # a revisit does not repeat the defect
    graph.add_node(analyze_screen([_el("Главная", "Heading", y=80)]))

    path = tmp_path / "graph.json"
    graph.save(path)
    data = json.loads(path.read_text())

    assert [(d["kind"], d["text"], d["screen_id"], d["screen_name"]) for d in data["defects"]] == [
        ("error_banner", "Произошла ошибка", banner.screen_id, "Кредиты"),
    ]
    # Nodes stay as they were: evaluate.py reads nodes and edges only.
    assert all("defects" not in n for n in data["nodes"].values())
    assert AppGraph.load(path).defects == graph.defects


def test_defect_seen_on_a_revisit_is_recorded():
    graph = AppGraph(app_bundle_id="com.example")
    calm = analyze_screen([_el("Кредиты", "Heading", y=80), _el("Кредит наличными", "Button", y=200)])
    graph.add_node(calm)
    later = analyze_screen([_el("Кредиты", "Heading", y=80), _el("Кредит наличными", "Button", y=200),
                            _el("Нет соединения с сервером", y=400)])
    graph.add_node(later)

    assert [d.text for d in graph.defects] == ["Нет соединения с сервером"]


def test_report_lists_defects():
    graph = AppGraph(app_bundle_id="com.example")
    graph.add_node(_banner_node())

    report = generate_stats_report(graph)

    assert "Defects found: 1" in report
    assert "--- Defects ---" in report
    assert "[error] Кредиты: error_banner «Произошла ошибка»" in report


def test_report_without_defects_says_none():
    graph = AppGraph(app_bundle_id="com.example")
    graph.add_node(analyze_screen([_el("Главная", "Heading", y=80)]))

    assert "Defects found: 0" in generate_stats_report(graph)
