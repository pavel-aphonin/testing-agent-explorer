"""Stage 1 iOS AXe, ScenarioRunner, AxeServe & HeadlessSimMirror speed and bug tests."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from explorer import axe_client, axe_serve
from explorer.axe_client import AXeExplorerClient, DESCRIBE_UI_TIMEOUT_S
from explorer.axe_serve import AxeServe
from explorer.scenario_runner import ScenarioRunner
from explorer.sim_mirror_fallback import HeadlessSimMirror


def _native_tree() -> list[dict[str, Any]]:
    return [
        {
            "type": "Application",
            "AXLabel": "Деньги",
            "frame": {"x": 0, "y": 0, "width": 402, "height": 874},
            "children": [
                {
                    "type": "Group",
                    "frame": {"x": 0, "y": 0, "width": 402, "height": 874},
                    "children": [
                        {
                            "type": "Heading",
                            "AXLabel": "Главный",
                            "AXUniqueId": "main_heading",
                            "frame": {"x": 20, "y": 64, "width": 160, "height": 28},
                        },
                        {
                            "type": "Button",
                            "AXLabel": "Платежи",
                            "AXUniqueId": "pay_btn",
                            "frame": {"x": 20, "y": 200, "width": 360, "height": 48},
                        },
                    ],
                }
            ],
        }
    ]


def _webview_tree() -> list[dict[str, Any]]:
    return [
        {
            "type": "Application",
            "AXLabel": "Деньги",
            "frame": {"x": 0, "y": 0, "width": 402, "height": 874},
            "children": [
                {
                    "type": "Group",
                    "frame": {"x": 0, "y": 0, "width": 402, "height": 874},
                    "children": [
                        {
                            "type": "Heading",
                            "AXLabel": "Документы",
                            "AXUniqueId": "docs_heading",
                            "frame": {"x": 20, "y": 64, "width": 200, "height": 28},
                        },
                        {
                            "type": "ScrollArea",
                            "frame": {"x": 0, "y": 140, "width": 402, "height": 680},
                            "children": [
                                {"type": "Group", "frame": {"x": 0, "y": 140, "width": 402, "height": 680}},
                                {
                                    "type": "Slider",
                                    "AXLabel": "Vertical scroll bar, 1 page",
                                    "frame": {"x": 369, "y": 140, "width": 30, "height": 650},
                                },
                            ],
                        },
                    ],
                }
            ],
        }
    ]


@pytest.mark.asyncio
async def test_wait_for_screen_stable_skips_3rd_describe_ui_on_native_screen(monkeypatch: pytest.MonkeyPatch) -> None:
    """Native screens (no hollow WebView) set complete=True on get_ui_elements(web=False),
    so upgrading with get_ui_elements(reuse=True, web=True) costs 0 extra describe-ui calls."""
    describe_calls: list[list[str]] = []
    tree_json = json.dumps(_native_tree())

    async def fake_run(args: list[str], timeout: float = 15) -> tuple[int, str, str]:
        if "describe-ui" in args:
            describe_calls.append(list(args))
        return 0, tree_json, ""

    monkeypatch.setattr(axe_client, "_run", fake_run)
    assert DESCRIBE_UI_TIMEOUT_S <= 5.0

    client = AXeExplorerClient()
    client._udid, client._width, client._height = "SIM-NATIVE", 402, 874
    runner = ScenarioRunner(
        controller=client,
        scenarios=[],
        settle_timeout_ms=1500,
        settle_poll_ms=50,
    )

    elements, stable = await runner._wait_for_screen_stable()
    assert stable is True
    assert any(el.get("label") == "Платежи" for el in elements)
    # Exactly 2 polls to confirm stability, ZERO 3rd redundant full describe-ui!
    assert len(describe_calls) == 2


@pytest.mark.asyncio
async def test_wait_for_screen_stable_still_scans_hollow_webview(monkeypatch: pytest.MonkeyPatch) -> None:
    """When hollow_areas is present (complete=False), get_ui_elements(reuse=True, web=True)
    still runs the full WebView scan so embedded web links are discovered."""
    from explorer import web_content

    web_content.forget("SIM-WEB")
    web_content._page_cache.clear()
    tree_json = json.dumps(_webview_tree())
    link_hit = {
        "type": "Link",
        "AXLabel": "Тарифы PDF",
        "AXValue": "",
        "AXUniqueId": "",
        "frame": {"x": 20, "y": 230, "width": 180, "height": 28},
        "children": [],
    }
    point_probes = 0

    async def fake_run(args: list[str], timeout: float = 15) -> tuple[int, str, str]:
        nonlocal point_probes
        if "--agent" in args:
            snap = {
                "data": {
                    "capture": {
                        "screenHash": "webhash123",
                        "truncated": False,
                        "rows": ["w1|tap|link|Тарифы PDF|"],
                    }
                }
            }
            return 0, json.dumps(snap), ""
        if "--point" in args:
            point_probes += 1
            _, y_str = args[args.index("--point") + 1].split(",")
            y = int(y_str)
            hit = link_hit if 215 <= y <= 270 else {"type": "Group", "frame": {"x": 0, "y": 140, "width": 402, "height": 680}}
            return 0, json.dumps(hit), ""
        return 0, tree_json, ""

    monkeypatch.setattr(axe_client, "_run", fake_run)
    client = AXeExplorerClient()
    client._udid, client._width, client._height = "SIM-WEB", 402, 874
    runner = ScenarioRunner(
        controller=client,
        scenarios=[],
        settle_timeout_ms=1500,
        settle_poll_ms=50,
    )

    elements, stable = await runner._wait_for_screen_stable()
    assert stable is True
    assert point_probes > 0
    assert any(el.get("label") == "Тарифы PDF" for el in elements)


@pytest.mark.asyncio
async def test_carryover_settled_elements_across_post_batch_step_boundary() -> None:
    """When post-batch verification already settled the screen and rejected premature done=true,
    the next goal-loop iteration reuses that settled snapshot instead of polling twice more."""

    class CountingController:
        def __init__(self) -> None:
            self.reads = 0
            self.taps: list[str] = []
            self.dialog_closed = False

        async def get_ui_elements(self, reuse: bool = False, web: bool = True) -> list[dict[str, Any]]:
            self.reads += 1
            if not self.dialog_closed:
                return [
                    {"id": "send_btn", "test_id": "send_btn", "type": "Button", "label": "Перевести"},
                    {"id": "ok_btn", "test_id": "ok_btn", "type": "Button", "label": "ОК"},
                ]
            return [
                {"id": "done_hdr", "test_id": "done_hdr", "type": "Heading", "label": "Перевод выполнен"},
            ]

        async def tap_by_id(self, test_id: str) -> Any:
            self.taps.append(test_id)
            if test_id == "ok_btn":
                self.dialog_closed = True
            return type("R", (), {"ok": True, "error": None})()

        async def tap_by_label(self, label: str) -> Any:
            return await self.tap_by_id(label)

    class ScriptedLLM:
        def __init__(self) -> None:
            self.decide_calls = 0

        async def chat(self, **kwargs: Any) -> str:
            sys_p = str(kwargs.get("system") or "")
            usr_p = str(kwargs.get("user") or "")
            if "соответствует ли текущий экран" in sys_p:
                if "Перевод выполнен" in usr_p.split("Ожидаемый результат:")[0]:
                    return "yes\nЭкран подтверждения перевода открыт."
                return "no\nДиалог ещё не закрыт кнопкой ОК."
            self.decide_calls += 1
            if self.decide_calls == 1:
                # Batch claims done=True prematurely after tapping send_btn
                return json.dumps({
                    "done": True,
                    "reason": "Нажал перевести",
                    "actions": [{"action": "tap", "element_id": "send_btn", "reasoning": "Отправить"}],
                })
            return json.dumps({
                "done": True,
                "reason": "Закрыл диалог ОК",
                "actions": [{"action": "tap", "element_id": "ok_btn", "reasoning": "Подтвердить ОК"}],
            })

    ctrl = CountingController()
    runner = ScenarioRunner(
        controller=ctrl,
        scenarios=[],
        llm_client=ScriptedLLM(),
        supports_multimodal_image=False,
        settle_timeout_ms=1000,
        settle_poll_ms=50,
    )
    ok, _ = await runner._run_goal_node(
        scenario_id="sc-carryover",
        step_idx=0,
        data={
            "description": "Выполни перевод",
            "expected_outcome": "Перевод выполнен",
            "max_steps": 5,
        },
    )
    assert ok is True
    assert ctrl.taps == ["send_btn", "ok_btn"]
    # Without carryover: initial settle (3) + find_element(1) + post-batch settle (3)
    # + redundant top-of-loop settle (3) + find_element(1) + post-batch settle (3) = 14 reads.
    # With reuse + carryover: initial settle (3 on stateless fake) + find_element(1) + post-batch settle(3)
    # + carryover (0!) + find_element(1) + final post-batch settle(3) <= 11 reads!
    assert ctrl.reads <= 11


@pytest.mark.asyncio
async def test_axe_serve_consecutive_read_failures_recover_and_fast_point_fanout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """1. Transient unreadable describe-ui does NOT permanently set reads_ok=False;
       after cooldown a valid read resets _consecutive_read_failures to 0, while 3
       consecutive unreadable reads disable reads_ok permanently.
    2. Single --point query uses open AxeServe pipe, while concurrent --point queries
       see _lock.locked() and fan out immediately."""
    from tests.test_axe_serve import FakeServe, Spawner, ok

    now_val = [100.0]
    monkeypatch.setattr(axe_serve, "_clock", lambda: now_val[0])

    tree = [{"type": "Application", "AXLabel": "App", "frame": {"x": 0, "y": 0, "width": 100, "height": 100}}]
    proc = FakeServe({"describe-ui": ok({"unknown_x": 1, "unknown_y": 2}, "describe-ui")})
    s = AxeServe("/bin/axe", "SIM-1", spawn=Spawner(proc))

    # 1st transient bad read backs off briefly, but reads_ok stays True
    assert await s.run(["/bin/axe", "describe-ui", "--udid", "SIM-1"]) is None
    assert s.reads_ok is True
    assert s._consecutive_read_failures == 1
    assert not s.eligible(["/bin/axe", "describe-ui", "--udid", "SIM-1"])

    # Advance past READ_RETRY_COOLDOWN_S and return a valid tree -> counter resets to 0!
    now_val[0] += axe_serve.READ_RETRY_COOLDOWN_S + 0.1
    proc.answers["describe-ui"] = ok(tree, "describe-ui")
    assert s.eligible(["/bin/axe", "describe-ui", "--udid", "SIM-1"])
    code, out, _ = await s.run(["/bin/axe", "describe-ui", "--udid", "SIM-1"])
    assert code == 0 and json.loads(out) == tree
    assert s._consecutive_read_failures == 0

    # Empty envelope {} or {"messages": [...]} is understood as [] and does not count as failure
    proc.answers["describe-ui"] = ok({}, "describe-ui")
    code_empty, out_empty, _ = await s.run(["/bin/axe", "describe-ui", "--udid", "SIM-1"])
    assert code_empty == 0 and json.loads(out_empty) == []
    assert s._consecutive_read_failures == 0

    # Now Serve pipe is open: sequential --point query IS eligible and served directly!
    hit = {"type": "Link", "AXLabel": "FastHit", "frame": {"x": 12, "y": 80, "width": 100, "height": 24}}
    proc.answers["describe-ui"] = ok({"result": hit}, "describe-ui")
    point_cmd = ["/bin/axe", "describe-ui", "--point", "20,90", "--minimal-keys", "--udid", "SIM-1"]
    assert s.eligible(point_cmd) is True
    p_code, p_out, _ = await s.run(point_cmd)
    assert p_code == 0 and json.loads(p_out)["AXLabel"] == "FastHit"

    # Even while _lock is held, concurrent --point queries stay eligible on the
    # active ~50ms pipe instead of spawning 18 cold ~830ms subprocesses
    async with s._lock:
        assert s.eligible(point_cmd) is True

    # 3 consecutive unreadable describe-ui answers permanently disable reads_ok
    proc.answers["describe-ui"] = ok({"bad1": 1, "bad2": 2}, "describe-ui")
    for expected_cnt in (1, 2, 3):
        now_val[0] += axe_serve.READ_RETRY_COOLDOWN_S + 0.1
        assert await s.run(["/bin/axe", "describe-ui", "--udid", "SIM-1"]) is None
        assert s._consecutive_read_failures == expected_cnt
    assert s.reads_ok is False
    now_val[0] += 100.0
    assert s.eligible(["/bin/axe", "describe-ui", "--udid", "SIM-1"]) is False


@pytest.mark.asyncio
async def test_axe_serve_start_failures_recover_after_cooldown(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.test_axe_serve import FakeServe, Spawner

    now_val = [50.0]
    monkeypatch.setattr(axe_serve, "_clock", lambda: now_val[0])

    bad_procs = [FakeServe(ready=None) for _ in range(axe_serve.MAX_START_FAILURES)]
    good_proc = FakeServe()
    s = AxeServe("/bin/axe", "SIM-COOL", spawn=Spawner(*bad_procs, good_proc), ready_timeout=0.01)
    cmd = ["/bin/axe", "tap", "-x", "10", "-y", "10", "--udid", "SIM-COOL"]

    for _ in range(axe_serve.MAX_START_FAILURES):
        assert await s.run(cmd) is None
    assert s.disabled is True
    assert not s.eligible(cmd)

    # After START_RETRY_COOLDOWN_S, AxeServe recovers and serves commands again
    now_val[0] += axe_serve.START_RETRY_COOLDOWN_S + 0.5
    assert s.disabled is False
    assert s.eligible(cmd)
    assert await s.run(cmd) == (0, "", "")


@pytest.mark.asyncio
async def test_headless_sim_mirror_zero_eager_captures_until_viewer_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Headless runs with zero browser viewers must spend 0 simctl io calls;
    /health stays 0 captures, and the first /snapshot.jpg lazily captures HTTP 200."""
    monkeypatch.delenv("TA_EAGER_MIRROR_FRAME", raising=False)
    captures = 0

    async def fake_capture_once(self: HeadlessSimMirror, allow_busy_skip: bool = True) -> bytes | None:
        nonlocal captures
        captures += 1
        return b"\xff\xd8\xff\xe0FAKEJPEG"

    monkeypatch.setattr(HeadlessSimMirror, "_capture_once", fake_capture_once)
    mirror = HeadlessSimMirror(udid="SIM-IDLE", host="127.0.0.1", port=0, interval_s=0.05)
    started = await mirror.start(serve_http=True)
    assert started is True
    try:
        assert mirror._server is not None
        bound_port = mirror._server.sockets[0].getsockname()[1]
        await asyncio.sleep(0.12)
        # Zero viewers connected -> ZERO background simctl io captures!
        assert captures == 0

        # /health probe must NOT trigger simctl io capture
        reader, writer = await asyncio.open_connection("127.0.0.1", bound_port)
        writer.write(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        await writer.drain()
        raw_health = await reader.read()
        writer.close()
        await writer.wait_closed()
        assert b"200 OK" in raw_health
        assert captures == 0

        # First /snapshot.jpg request lazily captures and returns 200 OK JPEG
        reader2, writer2 = await asyncio.open_connection("127.0.0.1", bound_port)
        writer2.write(b"GET /snapshot.jpg HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        await writer2.drain()
        raw_snap = await reader2.read()
        writer2.close()
        await writer2.wait_closed()
        assert b"200 OK" in raw_snap
        assert b"\xff\xd8\xff\xe0FAKEJPEG" in raw_snap
        assert captures >= 1
    finally:
        await mirror.stop()
