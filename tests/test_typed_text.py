"""Verified text entry tolerates the keyboard's own edits.

wikipedia-5: iOS turned «test query» into «Test query» and
«' OR 1=1 --» into «‘ OR 1=1 —». The text was in the field, yet the
strict comparison called 74 entries failed, three attempts each.
"""

from __future__ import annotations

import pytest

from explorer.axe_client import AXeExplorerClient


def _client(monkeypatch, value):
    client = AXeExplorerClient()

    async def tree(web=True):
        return [{"test_id": "Search Field", "value": value}]

    monkeypatch.setattr(client, "get_ui_elements", tree)
    return client


@pytest.mark.parametrize("typed, shown", [
    ("test query", "test query"),
    ("test query", "Test query"),
    ("test query", "Test Query"),
    ("' OR 1=1 --", "‘ OR 1=1 —"),
    ('say "hi"...', "Say “hi”…"),
    ("it's", "It’s"),
])
async def test_keyboard_edits_do_not_fail_the_entry(monkeypatch, typed, shown):
    assert await _client(monkeypatch, shown)._field_holds("Search Field", typed)


@pytest.mark.parametrize("typed, shown", [
    ("password123", "test@test.compassword123"),
    ("test query", "test quer"),
    ("test query", "Search Wikipedia"),
    ("test query", ""),
])
async def test_wrong_text_still_fails_the_entry(monkeypatch, typed, shown):
    assert not await _client(monkeypatch, shown)._field_holds("Search Field", typed)


async def test_secure_fields_are_checked_by_length(monkeypatch):
    assert await _client(monkeypatch, "•••")._field_holds("Search Field", "abc")
    assert not await _client(monkeypatch, "••")._field_holds("Search Field", "abc")


def _typing_client(monkeypatch, values):
    """A field showing ``values`` in turn (the last repeats); records AXe calls."""
    from explorer import axe_client

    calls = []
    state = {"i": 0}

    async def fake_run(args, timeout=15):
        calls.append(args[1])
        if args[1] == "type":
            state["i"] = min(state["i"] + 1, len(values) - 1)
        return 0, "", ""

    async def no_sleep(_s):
        return None

    client = AXeExplorerClient()
    client._udid = "SIM"

    async def tree(reuse=False, web=True):
        return [{"test_id": "login.email", "value": values[state["i"]], "type": "TextField"}]

    monkeypatch.setattr(axe_client, "_run", fake_run)
    monkeypatch.setattr(axe_client.asyncio, "sleep", no_sleep)
    monkeypatch.setattr(client, "get_ui_elements", tree)

    async def keyboard(_ms=0):
        return True

    monkeypatch.setattr(client, "wait_for_keyboard", keyboard)
    return client, calls


async def test_an_empty_field_is_typed_into_without_clearing(monkeypatch):
    # Clearing is two HID commands, 1.5 s of a 3.4 s field (testbed).
    client, calls = _typing_client(monkeypatch, ["", "a@b.c"])
    assert await client.set_text_in_field("login.email", None, "a@b.c")
    assert "key-combo" not in calls and calls.count("type") == 1


async def test_a_field_with_text_is_cleared_first(monkeypatch):
    client, calls = _typing_client(monkeypatch, ["old@x.y", "a@b.c"])
    assert await client.set_text_in_field("login.email", None, "a@b.c")
    assert "key-combo" in calls


async def test_email_and_secure_placeholders_skip_clearing(monkeypatch):
    client, calls = _typing_client(monkeypatch, ["Email", "a@b.c"])
    assert await client.set_text_in_field("login.email", None, "a@b.c")
    assert "key-combo" not in calls
