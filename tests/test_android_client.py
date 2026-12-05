"""Unit tests for Android UiAutomator2 controller, Controller protocol,
emulator ADB serial isolation, and RealExecutor Android parity (PER-905)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from explorer import simulator
from explorer.analyzer import analyze_screen, is_back_button
from explorer.android_client import (
    AndroidAppiumClient,
    parse_bounds,
    parse_uiautomator_xml,
)
from explorer.axe_client import AXeExplorerClient
from explorer.controller import Controller
from explorer.engine import ExplorationEngine
from explorer.modes import ExplorationMode
from explorer.screen_id import compute_screen_id
from explorer.simulator import AndroidEmulatorManager
from explorer.worker import RealExecutor


MATERIAL_XML_HOME = """\
<?xml version='1.0' encoding='UTF-8' standalone='yes' ?>
<hierarchy index="0" class="hierarchy" rotation="0" width="1080" height="2400">
  <android.widget.FrameLayout package="org.example.bank" bounds="[0,0][1080,2400]" displayed="true">
    <com.google.android.material.appbar.MaterialToolbar
        package="org.example.bank"
        class="com.google.android.material.appbar.MaterialToolbar"
        bounds="[0,63][1080,210]" displayed="true">
      <android.widget.ImageButton
          package="org.example.bank"
          class="android.widget.ImageButton"
          content-desc="Navigate up"
          clickable="true" enabled="true"
          bounds="[0,63][147,210]" displayed="true" />
      <android.widget.TextView
          package="org.example.bank"
          class="android.widget.TextView"
          text="Accounts"
          bounds="[189,105][420,168]" displayed="true" />
    </com.google.android.material.appbar.MaterialToolbar>

    <androidx.recyclerview.widget.RecyclerView
        package="org.example.bank"
        class="androidx.recyclerview.widget.RecyclerView"
        resource-id="org.example.bank:id/accounts_list"
        bounds="[0,210][1080,2180]" displayed="true">
      <android.view.ViewGroup
          package="org.example.bank"
          class="android.view.ViewGroup"
          clickable="true" enabled="true"
          bounds="[0,240][1080,440]" displayed="true">
        <android.widget.TextView
            package="org.example.bank"
            class="android.widget.TextView"
            text="Checking •• 4412"
            bounds="[42,265][600,330]" displayed="true" />
        <android.widget.TextView
            package="org.example.bank"
            class="android.widget.TextView"
            text="$12,450.00"
            bounds="[42,340][400,400]" displayed="true" />
      </android.view.ViewGroup>
      <android.view.ViewGroup
          package="org.example.bank"
          class="android.view.ViewGroup"
          clickable="true" enabled="true"
          bounds="[0,450][1080,650]" displayed="true">
        <android.widget.TextView
            package="org.example.bank"
            class="android.widget.TextView"
            text="Savings •• 8890"
            bounds="[42,475][600,540]" displayed="true" />
      </android.view.ViewGroup>
    </androidx.recyclerview.widget.RecyclerView>

    <com.google.android.material.bottomnavigation.BottomNavigationView
        package="org.example.bank"
        class="com.google.android.material.bottomnavigation.BottomNavigationView"
        bounds="[0,2180][1080,2400]" displayed="true">
      <com.google.android.material.bottomnavigation.BottomNavigationItemView
          package="org.example.bank"
          class="com.google.android.material.bottomnavigation.BottomNavigationItemView"
          content-desc="Home"
          selected="true" clickable="true" enabled="true"
          bounds="[0,2190][360,2380]" displayed="true">
        <android.widget.TextView package="org.example.bank" class="android.widget.TextView"
            text="Home" bounds="[120,2300][240,2360]" displayed="true" />
      </com.google.android.material.bottomnavigation.BottomNavigationItemView>
      <com.google.android.material.bottomnavigation.BottomNavigationItemView
          package="org.example.bank"
          class="com.google.android.material.bottomnavigation.BottomNavigationItemView"
          content-desc="Payments"
          selected="false" clickable="true" enabled="true"
          bounds="[360,2190][720,2380]" displayed="true">
        <android.widget.TextView package="org.example.bank" class="android.widget.TextView"
            text="Payments" bounds="[450,2300][630,2360]" displayed="true" />
      </com.google.android.material.bottomnavigation.BottomNavigationItemView>
      <com.google.android.material.bottomnavigation.BottomNavigationItemView
          package="org.example.bank"
          class="com.google.android.material.bottomnavigation.BottomNavigationItemView"
          content-desc="Profile"
          selected="false" clickable="true" enabled="true"
          bounds="[720,2190][1080,2380]" displayed="true" />
    </com.google.android.material.bottomnavigation.BottomNavigationView>
  </android.widget.FrameLayout>
  <android.widget.FrameLayout package="com.android.systemui" bounds="[0,0][1080,63]" displayed="true">
    <android.widget.TextView package="com.android.systemui" class="android.widget.TextView"
        text="12:45" bounds="[40,10][160,50]" displayed="true" />
  </android.widget.FrameLayout>
</hierarchy>
"""


COMPOSE_XML = """\
<?xml version='1.0' encoding='UTF-8' standalone='yes' ?>
<hierarchy width="1080" height="2400">
  <androidx.compose.ui.platform.ComposeView package="org.jetbrains.kotlinconf" bounds="[0,0][1080,2400]">
    <android.view.View package="org.jetbrains.kotlinconf" class="android.view.View"
        resource-id="login_email" clickable="true" enabled="true"
        bounds="[80,400][1000,540]">
      <android.widget.EditText package="org.jetbrains.kotlinconf" class="android.widget.EditText"
          resource-id="email_input" text="" clickable="true" enabled="true" password="false"
          bounds="[80,400][1000,540]" />
    </android.view.View>
    <android.widget.EditText package="org.jetbrains.kotlinconf" class="android.widget.EditText"
        resource-id="org.jetbrains.kotlinconf:id/password_input"
        text="" clickable="true" enabled="true" password="true"
        bounds="[80,580][1000,720]" />
    <android.widget.Switch package="org.jetbrains.kotlinconf" class="android.widget.Switch"
        resource-id="remember_switch" text="Remember me"
        checkable="true" checked="true" clickable="true" enabled="true"
        bounds="[80,760][1000,860]" />
    <android.view.View package="org.jetbrains.kotlinconf" class="android.view.View"
        resource-id="retry_cta" clickable="true" enabled="true"
        bounds="[80,920][1000,1060]">
      <android.widget.TextView package="org.jetbrains.kotlinconf" class="android.widget.TextView"
          text="Try again" clickable="false" enabled="true"
          bounds="[400,960][680,1020]" />
    </android.view.View>
  </androidx.compose.ui.platform.ComposeView>
</hierarchy>
"""


PERMISSION_XML = """\
<?xml version='1.0' encoding='UTF-8' standalone='yes' ?>
<hierarchy width="1080" height="2400">
  <android.widget.FrameLayout package="com.google.android.permissioncontroller" bounds="[60,800][1020,1600]">
    <android.widget.TextView package="com.google.android.permissioncontroller"
        class="android.widget.TextView"
        text="Allow BankApp to send you notifications?"
        bounds="[120,880][960,1020]" />
    <android.widget.Button package="com.google.android.permissioncontroller"
        class="android.widget.Button"
        resource-id="com.android.permissioncontroller:id/permission_allow_button"
        text="Allow" clickable="true" enabled="true"
        bounds="[120,1100][960,1230]" />
    <android.widget.Button package="com.google.android.permissioncontroller"
        class="android.widget.Button"
        resource-id="com.android.permissioncontroller:id/permission_deny_button"
        text="Don't allow" clickable="true" enabled="true"
        bounds="[120,1260][960,1390]" />
  </android.widget.FrameLayout>
</hierarchy>
"""


CHROME_ESCAPE_XML = """\
<?xml version='1.0' encoding='UTF-8' standalone='yes' ?>
<hierarchy width="1080" height="2400">
  <android.widget.FrameLayout package="com.android.chrome" bounds="[0,0][1080,2400]">
    <android.widget.EditText package="com.android.chrome" class="android.widget.EditText"
        resource-id="com.android.chrome:id/url_bar" text="https://example.org"
        clickable="true" enabled="true" bounds="[120,80][960,190]" />
  </android.widget.FrameLayout>
</hierarchy>
"""


def test_both_platform_clients_satisfy_controller_protocol():
    assert isinstance(AndroidAppiumClient(), Controller)
    assert isinstance(AXeExplorerClient(), Controller)


def test_parse_bounds_scales_pixels_to_logical_points():
    assert parse_bounds("[0,2190][360,2380]", scale=2.625) == {
        "x": 0,
        "y": 834,
        "width": 137,
        "height": 72,
    }
    assert parse_bounds("", scale=2.625) == {}
    assert parse_bounds("malformed", scale=2.625) == {}


def test_material_xml_maps_toolbar_back_cells_and_tabs_for_analyzer():
    elements, w_dp, h_dp, scale = parse_uiautomator_xml(
        MATERIAL_XML_HOME, target_package="org.example.bank"
    )
    assert w_dp == 412
    assert 910 <= h_dp <= 920
    assert scale == pytest.approx(1080 / 412, rel=1e-3)

    # SystemUI clock is ignored; synthetic Application root carries package name.
    assert elements[0]["type"] == "Application"
    assert elements[0]["label"] == "org.example.bank"
    assert not any(el.get("label") == "12:45" for el in elements)

    node = analyze_screen(elements)
    assert node.app_label == "org.example.bank"
    assert node.name == "Accounts"

    back = [el for el in node.interactive_elements if is_back_button(el)]
    assert len(back) == 1
    assert back[0].test_id == "BackButton"

    cells = [el for el in node.interactive_elements if el.element_type == "Cell"]
    assert len(cells) == 2
    assert "Checking •• 4412" in (cells[0].label or "")

    tabs = [el for el in node.interactive_elements if el.element_type == "RadioButton"]
    assert [(t.label, t.value) for t in tabs] == [
        ("Home", "1"),
        ("Payments", "0"),
        ("Profile", "0"),
    ]

    # Switching the selected Material tab must produce a distinct screen_id.
    payments_xml = MATERIAL_XML_HOME.replace(
        'content-desc="Home"\n          selected="true"',
        'content-desc="Home"\n          selected="false"',
    ).replace(
        'content-desc="Payments"\n          selected="false"',
        'content-desc="Payments"\n          selected="true"',
    )
    elements_pay, _, _, _ = parse_uiautomator_xml(payments_xml, target_package="org.example.bank")
    assert compute_screen_id(elements) != compute_screen_id(elements_pay)


def test_compose_xml_preserves_test_tags_password_switch_and_avoids_false_defect():
    elements, _, _, _ = parse_uiautomator_xml(
        COMPOSE_XML, target_package="org.jetbrains.kotlinconf"
    )
    node = analyze_screen(elements)
    by_id = {el.test_id: el for el in node.interactive_elements}

    assert by_id["email_input"].element_type == "TextField"
    assert by_id["password_input"].element_type == "SecureTextField"
    assert by_id["remember_switch"].element_type == "Switch"
    assert by_id["remember_switch"].value == "1"
    assert by_id["retry_cta"].element_type == "Button"
    assert by_id["retry_cta"].label == "Try again"

    # Inner TextView "Try again" inside a clickable Compose View is a button
    # caption, NOT a standalone StaticText error banner.
    assert node.defects == []


async def test_permission_dialog_triggers_blank_root_and_engine_dismissal(tmp_path: Path):
    perm_els, _, _, _ = parse_uiautomator_xml(PERMISSION_XML, target_package="org.example.bank")
    app_els, _, _, _ = parse_uiautomator_xml(MATERIAL_XML_HOME, target_package="org.example.bank")
    assert perm_els[0]["type"] == "Application" and perm_els[0]["label"] == ""

    tapped: list[tuple[int, int]] = []
    trees = [app_els, perm_els, perm_els, app_els, app_els]

    class FakeCtrl:
        scan_web_content = False
        scroll_stuck = False

        async def get_ui_elements(self, reuse: bool = False, web: bool = True):
            return trees.pop(0) if len(trees) > 1 else trees[0]

        async def tap_at(self, x: int, y: int):
            from explorer.controller import TapResult
            tapped.append((x, y))
            return TapResult()

        async def launch_app(self, bundle_id: str) -> bool:
            return True

    engine = ExplorationEngine(
        controller=FakeCtrl(),
        app_bundle_id="org.example.bank",
        output_dir=str(tmp_path),
        mode=ExplorationMode.MC,
        max_steps=1,
    )
    first = await engine._capture_screen()
    assert first.app_label == "org.example.bank"
    engine._app_label = first.app_label

    # Next capture hits PERMISSION_XML -> engine dismisses it and returns Accounts.
    recovered = await engine._capture_screen()
    assert recovered.name == "Accounts"
    assert len(tapped) == 1  # tapped Allow / Don't allow on permission sheet


def test_foreign_package_surfaces_foreign_app_label():
    elements, _, _, _ = parse_uiautomator_xml(
        CHROME_ESCAPE_XML, target_package="org.example.bank"
    )
    node = analyze_screen(elements)
    assert node.app_label == "com.android.chrome"


class _FakeActiveElement:
    def __init__(self) -> None:
        self.typed: list[str] = []
        self.cleared = 0

    def send_keys(self, text: str) -> None:
        self.typed.append(text)

    def clear(self) -> None:
        self.cleared += 1


class _FakeSwitchTo:
    def __init__(self, active: _FakeActiveElement) -> None:
        self.active_element = active


class _FakeAndroidDriver:
    def __init__(self, pages: list[str]) -> None:
        self.pages = list(pages)
        self.scripts: list[tuple[str, dict]] = []
        self.swipes: list[tuple[int, int, int, int, int]] = []
        self.backs = 0
        self.quits = 0
        self.keyboard_shown = True
        self.keyboard_hidden = 0
        self.active = _FakeActiveElement()
        self.switch_to = _FakeSwitchTo(self.active)
        self.capabilities = {"pixelRatio": 2.625}

    @property
    def page_source(self) -> str:
        return self.pages.pop(0) if len(self.pages) > 1 else self.pages[0]

    def execute_script(self, name: str, args: dict) -> None:
        self.scripts.append((name, args))

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration: int) -> None:
        self.swipes.append((x1, y1, x2, y2, duration))

    def back(self) -> None:
        self.backs += 1

    def is_keyboard_shown(self) -> bool:
        return self.keyboard_shown

    def hide_keyboard(self) -> None:
        self.keyboard_shown = False
        self.keyboard_hidden += 1

    def get_screenshot_as_base64(self) -> str:
        return "ZmFrZV9wbmdfYjY0"

    def quit(self) -> None:
        self.quits += 1


async def test_android_client_gestures_scale_dp_to_px_and_manage_lifecycle():
    drv = _FakeAndroidDriver([COMPOSE_XML])
    client = AndroidAppiumClient(app_package="org.jetbrains.kotlinconf")
    client._driver = drv
    client._scale = 2.625
    client._width = 412
    client._height = 915

    els = await client.get_ui_elements(reuse=False)
    assert any(e.get("test_id") == "password_input" for e in els)

    # Cached read within epoch does not consume another page_source.
    drv.pages = [MATERIAL_XML_HOME]
    cached = await client.get_ui_elements(reuse=True)
    assert cached == els

    # tap_at scales logical dp -> physical px and bumps epoch.
    res = await client.tap_at(100, 200)
    assert res.error is None
    assert ("mobile: clickGesture", {"x": 262, "y": 525}) in drv.scripts

    # Next reuse=True after tap fetches fresh page_source.
    fresh = await client.get_ui_elements(reuse=True)
    assert any(e.get("label") == "Accounts" for e in fresh)

    # Field entry, Enter, Back, Activate/Terminate, Screenshot, Disconnect.
    drv.pages = [COMPOSE_XML]
    await client.get_ui_elements(reuse=False)
    assert await client.set_text_in_field("password_input", None, "s3cr3t")
    assert drv.active.cleared == 1
    assert drv.active.typed == ["s3cr3t"]
    assert drv.keyboard_hidden == 1

    assert await client.press_enter()
    assert ("mobile: pressKey", {"keycode": 66}) in drv.scripts
    assert await client.go_back() and drv.backs == 1
    assert await client.launch_app("org.example.bank")
    assert ("mobile: activateApp", {"appId": "org.example.bank"}) in drv.scripts
    assert await client.terminate_app("org.example.bank")
    assert ("mobile: terminateApp", {"appId": "org.example.bank"}) in drv.scripts
    assert await client.take_screenshot() == "ZmFrZV9wbmdfYjY0"
    await client.disconnect()
    assert drv.quits == 1


async def test_android_scroll_into_view_reveals_lazy_item_and_detects_stuck(monkeypatch):
    async def fast_sleep(_s: float) -> None:
        return None

    monkeypatch.setattr("explorer.android_client.asyncio.sleep", fast_sleep)

    revealed_xml = MATERIAL_XML_HOME.replace("Savings •• 8890", "Mortgage •• 9999")
    drv = _FakeAndroidDriver([MATERIAL_XML_HOME, revealed_xml])
    client = AndroidAppiumClient(app_package="org.example.bank")
    client._driver = drv
    client._scale = 2.625
    client._width = 412
    client._height = 915

    await client.get_ui_elements(reuse=False)
    # Bottom-bar Material tab looked up with element_type=None (navigator replay_action)
    # must return immediately without scrolling!
    tab_frame = await client.scroll_into_view(None, "Home", None, {"x": 0, "y": 834, "width": 137, "height": 72})
    assert tab_frame is not None
    assert len(drv.swipes) == 0

    frame = await client.scroll_into_view("Cell", "Mortgage •• 9999", None, {"x": 0, "y": 890, "width": 412, "height": 76})
    assert frame is not None
    assert len(drv.swipes) == 1
    assert not client.scroll_stuck

    # Unchanging tree sets scroll_stuck after 2 no-move swipes.
    drv_stuck = _FakeAndroidDriver([MATERIAL_XML_HOME] * 5)
    client._driver = drv_stuck
    await client.get_ui_elements(reuse=False)
    missing = await client.scroll_into_view("Cell", "Nonexistent", None, {"x": 0, "y": 890, "width": 412, "height": 76})
    assert missing is None
    assert client.scroll_stuck
    assert len(drv_stuck.swipes) == 2


async def test_android_emulator_manager_isolates_spawned_serial(monkeypatch, tmp_path: Path):
    calls: list[tuple[str, ...]] = []
    adb_devices_outputs = [
        "List of devices attached\nemulator-5554\tdevice\n",
        "List of devices attached\nemulator-5554\tdevice\nemulator-5556\tdevice\n",
    ]

    async def fake_exec(*args: str, timeout: float = 30.0, env=None) -> str:
        calls.append(args)
        if args[-1] == "devices":
            return adb_devices_outputs.pop(0) if len(adb_devices_outputs) > 1 else adb_devices_outputs[0]
        if "sys.boot_completed" in args:
            return "1\n"
        if "resolve-activity" in args:
            return "priority=0\norg.example.bank/.MainActivity\n"
        return ""

    class _FakeEmuProc:
        pid = 42424
        returncode = None

        def kill(self) -> None:
            self.returncode = -9

        async def wait(self) -> int:
            self.returncode = 0
            return 0

    async def fake_spawn(*args, **kwargs):
        calls.append(tuple(str(a) for a in args))
        return _FakeEmuProc()

    monkeypatch.setattr(simulator, "_exec", fake_exec)
    monkeypatch.setattr(simulator.asyncio, "create_subprocess_exec", fake_spawn)

    apk = tmp_path / "app.apk"
    apk.write_bytes(b"apk")

    mgr = AndroidEmulatorManager("pixel_9_pro_xl", "system-images;android-36;google_apis;arm64-v8a")
    avd = await mgr.create("12345678-abcd")
    assert avd == "TA-12345678"

    serial = await mgr.boot()
    assert serial == "emulator-5556"

    await mgr.install(str(apk))
    await mgr.launch("org.example.bank")
    await mgr.cleanup()

    adb_serial_calls = [c for c in calls if "-s" in c]
    assert adb_serial_calls
    assert all(c[c.index("-s") + 1] == "emulator-5556" for c in adb_serial_calls)
    assert any("install" in c for c in adb_serial_calls)
    assert any("emu" in c and "kill" in c for c in adb_serial_calls)


async def test_real_executor_routes_android_and_exports_artifacts(monkeypatch, tmp_path: Path):
    connected: list[str] = []
    disconnected = 0

    class _StubAndroidClient(AndroidAppiumClient):
        async def connect(self, udid: str = "", bundle_id: str | None = None, platform_version: str | None = None) -> None:
            connected.append(udid)
            self._driver = _FakeAndroidDriver([MATERIAL_XML_HOME])
            self._scale = 2.625

        async def disconnect(self) -> None:
            nonlocal disconnected
            disconnected += 1
            await super().disconnect()

    monkeypatch.setattr("explorer.android_client.AndroidAppiumClient", _StubAndroidClient)
    monkeypatch.setattr("explorer.resources.start", lambda _udid=None: None)
    monkeypatch.setattr("explorer.resources.stop", lambda: {})

    events: list[dict[str, Any]] = []

    async def sink(ev: dict[str, Any]) -> None:
        events.append(ev)

    executor = RealExecutor(output_root=tmp_path)
    await executor.run(
        {
            "run_id": "and-run-01",
            "bundle_id": "org.example.bank",
            "platform": "android",
            "device_id": "emulator-5556",
            "mode": "mc",
            "max_steps": 1,
        },
        sink,
    )

    assert connected == ["emulator-5556"]
    assert disconnected == 1
    out_dir = tmp_path / "and-run-01"
    assert (out_dir / "graph.json").exists()
    assert (out_dir / "report.txt").exists()
    assert (out_dir / "timing.json").exists()
    assert any("Artifacts saved:" in (e.get("message") or "") for e in events)


async def test_w3c_http_driver_zero_dependency_transport():
    import httpx
    from explorer.android_client import _W3CHttpDriver

    seen_paths: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        seen_paths.append((request.method, path))
        if request.method == "POST" and path == "/session":
            return httpx.Response(200, json={"value": {"sessionId": "sid-1", "capabilities": {"pixelRatio": 2.625}}})
        if path == "/session/sid-1/window/rect":
            return httpx.Response(200, json={"value": {"width": 1080, "height": 2400}})
        if path == "/session/sid-1/source":
            return httpx.Response(200, json={"value": MATERIAL_XML_HOME})
        if path == "/session/sid-1/screenshot":
            return httpx.Response(200, json={"value": "b64png"})
        if path == "/session/sid-1/appium/device/is_keyboard_shown":
            return httpx.Response(200, json={"value": False})
        if path == "/session/sid-1/element/active":
            return httpx.Response(200, json={"value": {"element-6066-11e4-a52e-4f735466cecf": "el-9"}})
        return httpx.Response(200, json={"value": None})

    http = httpx.Client(transport=httpx.MockTransport(handler))
    drv = _W3CHttpDriver("http://127.0.0.1:4723", {"platformName": "Android"}, http_client=http)
    assert drv.session_id == "sid-1"
    assert drv.get_window_size() == {"width": 1080, "height": 2400}
    assert "MaterialToolbar" in drv.page_source
    drv.execute_script("mobile: clickGesture", {"x": 100, "y": 200})
    drv.swipe(540, 1600, 540, 600, 280)
    drv.switch_to.active_element.send_keys("hello")
    drv.back()
    assert drv.get_screenshot_as_base64() == "b64png"
    drv.quit()
    assert ("POST", "/session/sid-1/appium/settings") in seen_paths
    assert ("DELETE", "/session/sid-1") in seen_paths

