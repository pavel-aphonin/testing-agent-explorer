"""Web content (PER-898): what a WKWebView shows is missing from the full
tree; point queries reach it."""

from __future__ import annotations

import json

from explorer import axe_client, web_content
from explorer.axe_client import AXeExplorerClient

import pytest


@pytest.fixture(autouse=True)
def _fresh_cache():
    web_content.forget()
    web_content._page_cache.clear()
    yield
    web_content.forget()
    web_content._page_cache.clear()


def _node(type_, label="", children=(), frame=(0, 0, 402, 874), value=""):
    x, y, w, h = frame
    return {"type": type_, "AXLabel": label, "AXValue": value, "AXUniqueId": "",
            "frame": {"x": x, "y": y, "width": w, "height": h}, "children": list(children)}


SCROLL_BARS = [_node("Slider", "Vertical scroll bar, 1 page", frame=(369, 154, 30, 658)),
               _node("Slider", "Horizontal scroll bar, 1 page", frame=(28, 807, 346, 30))]


def _web_view(*extra):
    return _node("ScrollArea", children=[_node("Group", frame=(0, 154, 402, 686)), *SCROLL_BARS, *extra],
                 frame=(0, 154, 402, 686))


def _app(*children):
    return [_node("Application", "Testbed", children=[_node("Group", children=list(children))])]


def test_an_empty_scroll_view_is_a_web_page():
    web = _web_view()
    assert web_content.hollow_areas(_app(_node("Heading", "Веб"), web), 402, 874) == [web]


def test_a_scroll_view_with_content_is_not():
    native = _web_view(_node("Button", "Профиль", frame=(0, 200, 402, 44)))
    assert web_content.hollow_areas(_app(native), 402, 874) == []


def test_a_small_empty_scroll_view_is_not_worth_probing():
    tiny = _node("ScrollArea", children=list(SCROLL_BARS), frame=(0, 154, 402, 60))
    assert web_content.hollow_areas(_app(tiny), 402, 874) == []


def test_empty_groups_are_not_web_pages():
    # Every iOS 27 screen ends with full-screen empty Groups.
    assert web_content.hollow_areas(_app(_node("Group")), 402, 874) == []


def test_grid_stays_inside_the_area_and_the_screen():
    points = web_content.grid({"x": 0, "y": 154, "width": 2000, "height": 2000}, 402, 874)
    assert points
    assert all(0 < x < 402 and 154 < y < 874 for x, y in points)


LINK = _node("Link", "Открыть деталь", frame=(16, 227, 146, 26))
TEXT = _node("StaticText", "", value="Содержимое веб-страницы", frame=(16, 172, 223, 22))


async def test_scan_keeps_what_the_probes_find_once():
    calls = []

    async def probe(x, y):
        calls.append((x, y))
        if y < 220:
            return TEXT
        if y < 300:
            return LINK
        return _node("Group", frame=(0, 154, 402, 686))  # the page body

    found = await web_content.scan(_web_view(), probe, 402, 874)

    assert [(n["type"], n["AXLabel"]) for n in found] == [
        ("StaticText", "Содержимое веб-страницы"), ("Link", "Открыть деталь"),
    ]


async def test_points_inside_found_elements_are_skipped(monkeypatch):
    monkeypatch.setattr(web_content, "PARALLEL_PROBES", 1)
    big = _node("Button", "Большая кнопка", frame=(0, 154, 402, 686))
    calls = []

    async def probe(x, y):
        calls.append((x, y))
        return big

    await web_content.scan(_web_view(), probe, 402, 874)

    assert len(calls) == 1


async def test_scroll_bars_and_containers_are_not_elements():
    async def probe(x, y):
        return SCROLL_BARS[0] if x > 300 else _node("ScrollArea", frame=(0, 154, 402, 686))

    assert await web_content.scan(_web_view(), probe, 402, 874) == []


async def test_the_client_puts_web_elements_into_the_tree(monkeypatch):
    tree = _app(_node("Heading", "Веб-страница", frame=(16, 116, 152, 26)), _web_view())

    async def fake_run(args, timeout=15):
        if "--point" in args:
            x, y = map(int, args[args.index("--point") + 1].split(","))
            return 0, json.dumps(LINK if 220 < y < 300 else _node("Group")), ""
        return 0, json.dumps(tree), ""

    monkeypatch.setattr(axe_client, "_run", fake_run)
    client = AXeExplorerClient()
    client._udid, client._width, client._height = "SIM", 402, 874

    labels = [e["label"] for e in await client.get_ui_elements()]
    assert "Открыть деталь" in labels

    client.scan_web_content = False
    assert "Открыть деталь" not in [e["label"] for e in await client.get_ui_elements()]


def test_springboard_is_never_probed():
    # Its root label is blank; testbed run 22 explored the status bar there.
    springboard = [_node("Application", " ", children=[_web_view()])]
    assert web_content.hollow_areas(springboard, 402, 874) == []


def test_no_probes_in_the_status_bar():
    points = web_content.grid({"x": 0, "y": 0, "width": 402, "height": 874}, 402, 874)
    assert min(y for _, y in points) > web_content.STATUS_BAR_PT


async def test_status_bar_hits_are_dropped():
    clock = _node("Button", "01:54", frame=(30, 15, 50, 24))

    async def probe(x, y):
        return clock

    full = _node("ScrollArea", children=list(SCROLL_BARS), frame=(0, 0, 402, 874))
    assert await web_content.scan(full, probe, 402, 874) == []


def test_a_scroll_container_does_not_change_the_screen():
    from explorer.screen_id import compute_screen_id

    rows = [{"type": "Cell", "label": label, "frame": {"x": 0, "y": 200 + 50 * i, "width": 402, "height": 44}}
            for i, label in enumerate(["Текущий счёт", "Накопительный", "Валютный"])]
    with_container = [{"type": "ScrollArea", "label": None, "frame": {"x": 0, "y": 0, "width": 402, "height": 874}}, *rows]

    assert compute_screen_id(rows) == compute_screen_id(with_container)


async def _count_scans(monkeypatch, *, between=None, empty=False, age=0.0):
    web_content.forget()
    calls = []

    async def probe(x, y):
        calls.append((x, y))
        return None if empty else LINK

    async def read():
        await web_content.fill_hollow_areas(_app(_web_view()), probe, 402, 874)

    await read()
    first = len(calls)
    if between:
        await between()
    if age:
        monkeypatch.setattr(web_content.time, "monotonic", lambda real=web_content.time.monotonic: real() + age)
    await read()
    return first, len(calls) - first


async def test_a_page_is_reused_once_two_scans_agree(monkeypatch):
    first, second = await _count_scans(monkeypatch)
    assert second == first  # the second scan confirms the first

    calls = []

    async def probe(x, y):
        calls.append((x, y))
        return LINK

    await web_content.fill_hollow_areas(_app(_web_view()), probe, 402, 874)
    assert calls == []  # the third read is served from the cache


async def test_a_half_loaded_page_is_not_reused(monkeypatch):
    seen = []

    async def probe(x, y):
        return LINK if len(seen) < 1 else TEXT

    async def read():
        tree = _app(_web_view())
        await web_content.fill_hollow_areas(tree, probe, 402, 874)
        seen.append(1)
        return [n["AXLabel"] for n in tree[0]["children"][0]["children"][0]["children"][3:]]

    assert await read() == ["Открыть деталь"]
    assert await read() == ["Содержимое веб-страницы"]  # rescanned: the first read was not confirmed


async def test_a_screenshot_does_not_make_pages_stale(monkeypatch):
    from explorer.axe_client import _changes_screen

    assert not _changes_screen(["xcrun", "simctl", "io", "SIM", "screenshot", "-"])
    assert not _changes_screen([axe_client.AXE, "describe-ui", "--point", "1,2", "--udid", "SIM"])
    assert _changes_screen([axe_client.AXE, "tap", "-x", "1", "-y", "2", "--udid", "SIM"])
    assert _changes_screen(["xcrun", "simctl", "launch", "SIM", "com.app"])


async def test_input_makes_the_page_scanned_again(monkeypatch):
    async def tap():
        async def ok(*args, **kwargs):
            class P:
                returncode = 0
                async def communicate(self):
                    return b"", b""
            return P()
        monkeypatch.setattr(axe_client.asyncio, "create_subprocess_exec", ok)
        await axe_client._run([axe_client.AXE or "axe", "tap", "-x", "1", "-y", "1"])

    first, second = await _count_scans(monkeypatch, between=tap)
    assert second == first


async def test_an_empty_read_is_not_kept(monkeypatch):
    first, second = await _count_scans(monkeypatch, empty=True)
    assert second == first


async def test_an_old_read_is_not_kept(monkeypatch):
    first, second = await _count_scans(monkeypatch, age=web_content.CACHE_SECONDS + 1)
    assert second == first



def test_the_grid_reads_the_page_down_a_column_and_across_its_bars():
    points = web_content.grid({"x": 0, "y": 0, "width": 402, "height": 874}, 402, 874)
    left = sorted(y for x, y in points if x == web_content.LEFT_X)
    # Session rows on Ionic's schedule are ~45 pt apart: the column step
    # must be shorter (a 80 pt step lost 6 of 30 elements).
    assert max(b - a for a, b in zip(left, left[1:])) <= web_content.COLUMN_STEP_Y
    top_bar = [x for x, y in points if y == min(y for _, y in points)]
    bottom_bar = [x for x, y in points if y == max(y for _, y in points)]
    assert len(top_bar) >= 5 and len(bottom_bar) >= 5  # «Filter» at the top right, tabs at the bottom
    assert any(x == web_content.RIGHT_X for x, _ in points)


def test_an_area_too_small_for_a_grid_gets_none():
    assert web_content.grid({"x": 0, "y": 900, "width": 402, "height": 40}, 402, 874) == []


# --- agent snapshot oracle (testbed run-traps-9: 3.4-4.4 s per web read) ---------

AGENT_OK = json.dumps({"data": {"capture": {
    "screenHash": "b1335571e8e2b217", "truncated": False,
    "rows": ["e9|tap|button|Testbed|", "w1|tap|link|Открыть деталь|", "e17|swipe|scroll-view||"],
}}})


def test_agent_snapshot_gives_web_labels_and_hash():
    assert web_content.parse_agent_snapshot(AGENT_OK) == ("b1335571e8e2b217", ["Открыть деталь"])


def test_an_unreadable_truncated_or_unlabelled_snapshot_means_unknown():
    assert web_content.parse_agent_snapshot("not json") is None
    assert web_content.parse_agent_snapshot(json.dumps([{"type": "Application"}])) is None
    truncated = json.loads(AGENT_OK)
    truncated["data"]["capture"]["truncated"] = True
    assert web_content.parse_agent_snapshot(json.dumps(truncated)) is None
    unlabelled = json.loads(AGENT_OK)
    unlabelled["data"]["capture"]["rows"].append("w2|tap|button||")
    assert web_content.parse_agent_snapshot(json.dumps(unlabelled)) is None


async def test_scan_stops_once_every_listed_control_is_found(monkeypatch):
    monkeypatch.setattr(web_content, "PARALLEL_PROBES", 4)
    calls = []

    async def probe(x, y):
        calls.append((x, y))
        return LINK if 220 < y < 260 else TEXT if y < 220 else _node("Group", frame=(0, 154, 402, 686))

    full = await web_content.scan(_web_view(), probe, 402, 874)
    n_full = len(calls)
    calls.clear()
    early = await web_content.scan(_web_view(), probe, 402, 874, expected=["Открыть деталь"])

    assert ("Link", "Открыть деталь") in [(n["type"], n["AXLabel"]) for n in early]
    assert len(calls) < n_full
    assert [n["AXLabel"] for n in full if n["type"] == "Link"] == ["Открыть деталь"]


async def test_a_page_seen_before_is_reused_across_inputs_without_probing(monkeypatch):
    calls = []

    async def probe(x, y):
        calls.append((x, y))
        return LINK if 220 < y < 260 else _node("Group", frame=(0, 154, 402, 686))

    key = ("hash", ("Открыть деталь",))
    roots = _app(_web_view())
    await web_content.fill_hollow_areas(roots, probe, 402, 874, expected=["Открыть деталь"], page_key=key)
    first = len(calls)
    web_content.forget()  # a tap happened
    again = _app(_web_view())
    added = await web_content.fill_hollow_areas(again, probe, 402, 874, expected=["Открыть деталь"], page_key=key)

    assert first > 0 and len(calls) == first
    assert added == 1


async def test_another_page_behind_the_same_native_screen_is_scanned_again(monkeypatch):
    calls = []

    async def probe(x, y):
        calls.append((x, y))
        return LINK if 220 < y < 260 else _node("Group", frame=(0, 154, 402, 686))

    await web_content.fill_hollow_areas(_app(_web_view()), probe, 402, 874,
                                        expected=["Открыть деталь"], page_key=("h", ("Открыть деталь",)))
    first = len(calls)
    await web_content.fill_hollow_areas(_app(_web_view()), probe, 402, 874,
                                        expected=["К списку"], page_key=("h", ("К списку",)))
    assert len(calls) > first


async def test_agent_snapshots_go_over_serve_returning_raw_envelope():
    from explorer.axe_serve import AxeServe
    from tests.test_axe_serve import FakeServe, Spawner

    raw_line = (AGENT_OK + "\n").encode()
    proc = FakeServe({"describe-ui": raw_line})
    s = AxeServe("/bin/axe", "SIM", spawn=Spawner(proc))
    cmd = ["/bin/axe", "describe-ui", "--agent", "--web", "--view", "reading", "--udid", "SIM"]
    assert s.eligible(cmd)
    code, out, err = await s.run(cmd)
    assert code == 0 and err == ""
    assert web_content.parse_agent_snapshot(out) == ("b1335571e8e2b217", ["Открыть деталь"])


async def test_truncated_or_unlabelled_page_still_caches_full_grid_by_screen_hash():
    # Ionic schedule (unlabelled icon button) and Wikipedia articles (truncated):
    # first read probes full grid (expected=None), subsequent reads reuse _page_cache.
    unlabelled = json.loads(AGENT_OK)
    unlabelled["data"]["capture"]["rows"].append("w2|tap|button||")
    parsed = web_content.parse_agent_snapshot_with_key(json.dumps(unlabelled))
    assert parsed is not None
    page_key, expected = parsed
    assert expected is None

    calls = []

    async def probe(x, y):
        calls.append((x, y))
        return LINK if 220 < y < 260 else _node("Group", frame=(0, 154, 402, 686))

    await web_content.fill_hollow_areas(_app(_web_view()), probe, 402, 874, expected=expected, page_key=page_key)
    first = len(calls)
    web_content.forget()
    added = await web_content.fill_hollow_areas(_app(_web_view()), probe, 402, 874, expected=expected, page_key=page_key)
    assert first > 0 and len(calls) == first and added == 1


def test_modal_sheet_covering_webview_skips_background_hollow_area():
    bg_window = _node("Group", children=[_node("Button", "Next Article"), _web_view()])
    modal_sheet = _node("Sheet", children=[_node("Button", "Done")])
    roots = [_node("Application", "NetNewsWire", children=[bg_window, modal_sheet])]
    assert web_content.hollow_areas(roots, 402, 874) == []
