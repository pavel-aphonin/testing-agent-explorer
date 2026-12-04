"""Keyboard handling for iOS 27 AX trees (testbed baseline-1 findings).

The fixture is a real ``axe describe-ui`` dump of the testbed login
screen with the system keyboard up (iOS 27.2, AXe 1.8.0). iOS 27 has no
``Keyboard`` element type: the keyboard is plain Group/Button nodes in
separate top-level windows of the Application.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from explorer.analyzer import analyze_screen
from explorer.axe_client import AXeExplorerClient
from explorer.screen_id import compute_screen_id

FIXTURE = Path(__file__).parent / "fixtures" / "ios27_login_with_keyboard.json"


def _flatten(raw: list) -> list[dict]:
    elements: list[dict] = []
    AXeExplorerClient()._flatten(raw, elements)
    return elements


def _without_keyboard_windows(raw: list) -> list:
    """The same tree with the keyboard windows removed (keyboard down)."""
    app = dict(raw[0])
    app["children"] = [
        child for child in app["children"]
        if "SystemInputAssistantView" not in json.dumps(child)
        and "inputView" not in json.dumps(child)
    ]
    return [app]


def test_keyboard_keys_are_not_interactive_elements():
    node = analyze_screen(_flatten(json.loads(FIXTURE.read_text())))

    test_ids = {el.test_id for el in node.interactive_elements}
    assert test_ids == {"login.email", "login.password", "login.submit"}


def test_keyboard_does_not_change_screen_id():
    raw = json.loads(FIXTURE.read_text())

    with_keyboard = compute_screen_id(_flatten(raw))
    without_keyboard = compute_screen_id(_flatten(_without_keyboard_windows(raw)))

    assert with_keyboard == without_keyboard


def test_keyboard_elements_are_tagged_for_wait_for_keyboard():
    # wait_for_keyboard() looks for «Keyboard» in the element type.
    elements = _flatten(json.loads(FIXTURE.read_text()))

    keys = [el for el in elements if "Keyboard" in el["type"]]
    assert any(el["label"] == "q" for el in keys)
    assert not any((el["test_id"] or "").startswith("login.") for el in keys)


# PER-902, testbed run wikipedia-6 («8 tabs», Find in page): the field
# has predictions off, so the keyboard window carries neither
# ``SystemInputAssistantView`` nor ``inputView``; the layout sat below the
# screen (y ≥ 874) and the agent tapped «q»…«m», «shift», «return» as
# plain buttons. The layout itself is the marker.
def _key(label: str, x: float, y: float, w: float = 39.33, h: float = 54,
         uid: str = "") -> dict:
    return {
        "type": "Button", "AXLabel": label, "AXUniqueId": uid or None,
        "frame": {"x": x, "y": y, "width": w, "height": h}, "enabled": True,
        "children": [],
    }


def _find_in_page_tree(layout_id: str | None) -> list:
    find_bar = {
        "type": "Group", "frame": {"x": 0, "y": 820, "width": 402, "height": 54},
        "children": [
            {"type": "TextField", "AXLabel": "Find",
             "AXUniqueId": "Article Find In Page Text Field",
             "frame": {"x": 108, "y": 820, "width": 138, "height": 50},
             "enabled": True, "children": []},
            _key("Close", 10, 823, uid="Article Find In Page Close Button"),
        ],
    }
    app_window = {
        "type": "Group", "frame": {"x": 0, "y": 0, "width": 402, "height": 874},
        "children": [
            {"type": "Heading", "AXLabel": "8 tabs",
             "frame": {"x": 0, "y": 60, "width": 402, "height": 40}, "children": []},
            find_bar,
        ],
    }
    rows = [("qwertyuiop", 898), ("asdfghjkl", 952), ("zxcvbnm", 1006)]
    keys = [_key("Padding-Left", 0, 891, 0, 0)]
    for letters, y in rows:
        keys += [_key(ch, 4.67 + i * 39.5, y) for i, ch in enumerate(letters)]
    keys += [
        _key("Padding-Right", 0, 891, 0, 0),
        _key("shift", 4.67, 1006, 51.33, uid="shift"),
        _key("delete", 348, 1006, 51.67, uid="delete"),
        _key("numbers", 4.67, 1060, 49.33, uid="more"),
        _key("Emoji", 54, 1060, 49.33, uid="emoji"),
        _key("space", 103, 1060, 197, uid="space"),
        _key("return", 300.67, 1060, 99, uid="Return"),
    ]
    layout = {
        "type": "Group", "AXUniqueId": layout_id,
        "frame": {"x": 0, "y": 891, "width": 402, "height": 226},
        "children": keys,
    }
    keyboard_window = {
        "type": "Group", "frame": {"x": 0, "y": 0, "width": 402, "height": 874},
        "children": [{
            "type": "Group", "frame": {"x": 0, "y": 874, "width": 402, "height": 243},
            "children": [layout],
        }],
    }
    return [{
        "type": "Application", "AXLabel": "Wikipedia",
        "frame": {"x": 0, "y": 0, "width": 402, "height": 874},
        "children": [app_window, keyboard_window],
    }]




@pytest.mark.parametrize("layout_id", ["UIKeyboardLayoutStar Preview", None])
def test_keyboard_without_assistant_bar_is_not_actions(layout_id):
    raw = _find_in_page_tree(layout_id)
    node = analyze_screen(_flatten(raw))

    labels = {el.label for el in node.interactive_elements}
    assert labels == {"Find", "Close"}, labels

    # wait_for_keyboard still sees the keyboard.
    keys = [el for el in _flatten(raw) if "Keyboard" in el["type"]]
    assert {"v", "w", "x", "shift", "return"} <= {el["label"] for el in keys}

    # Keyboard up or down, «8 tabs» stays one screen.
    without = _find_in_page_tree(layout_id)
    without[0]["children"] = without[0]["children"][:1]
    assert compute_screen_id(_flatten(raw)) == compute_screen_id(_flatten(without))
