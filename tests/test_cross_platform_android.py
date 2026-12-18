"""Cross-platform parity tests for Step 5: Android UIAutomator/ADB driver + ScenarioRunner."""

from __future__ import annotations

import asyncio
import base64
from io import BytesIO
from typing import Any

from PIL import Image

from explorer.analyzer import analyze_screen
from explorer.android_client import AndroidAppiumClient, parse_uiautomator_xml
from explorer.goal_schema import build_elements_block
from explorer.models import ElementKind
from explorer.scenario_runner import ScenarioRunner

SAMPLE_ANDROID_XML = """<?xml version='1.0' encoding='UTF-8' standalone='yes' ?>
<hierarchy rotation="0" width="1080" height="2400">
  <node index="0" text="" resource-id="" class="android.widget.FrameLayout" package="com.example.bank" content-desc="" checkable="false" checked="false" clickable="false" enabled="true" focusable="false" focused="false" scrollable="false" long-clickable="false" password="false" selected="false" bounds="[0,0][1080,2400]">
    <node index="0" text="" resource-id="com.example.bank:id/toolbar" class="com.google.android.material.appbar.MaterialToolbar" package="com.example.bank" bounds="[0,63][1080,210]">
      <node index="0" text="" content-desc="Navigate up" class="android.widget.ImageButton" package="com.example.bank" clickable="true" enabled="true" bounds="[0,63][147,210]" />
      <node index="1" text="Переводы" class="android.widget.TextView" package="com.example.bank" clickable="false" enabled="true" bounds="[189,101][480,172]" />
    </node>
    <node index="1" text="" hint="Поиск получателя" resource-id="com.example.bank:id/search_input" class="android.widget.EditText" package="com.example.bank" clickable="true" enabled="true" password="false" bounds="[42,240][1038,366]" />
    <node index="2" text="" hint="Сумма перевода" resource-id="com.example.bank:id/amount_field" class="android.widget.EditText" package="com.example.bank" clickable="true" enabled="true" password="false" bounds="[42,400][1038,530]" />
    <node index="3" text="" hint="Пароль подтверждения" resource-id="com.example.bank:id/pass_field" class="android.widget.EditText" package="com.example.bank" clickable="true" enabled="true" password="true" bounds="[42,560][1038,690]" />
    <node index="4" text="Отправить" resource-id="com.example.bank:id/submit_btn" class="android.widget.Button" package="com.example.bank" clickable="true" enabled="true" bounds="[42,740][1038,880]" />
    <node index="5" text="" class="com.google.android.material.bottomnavigation.BottomNavigationView" package="com.example.bank" bounds="[0,2190][1080,2400]">
      <node index="0" text="" content-desc="Главный" resource-id="com.example.bank:id/tab_home" class="com.google.android.material.bottomnavigation.BottomNavigationItemView" package="com.example.bank" clickable="true" selected="false" enabled="true" bounds="[0,2190][540,2400]" />
      <node index="1" text="" content-desc="Платежи" resource-id="com.example.bank:id/tab_pay" class="com.google.android.material.bottomnavigation.BottomNavigationItemView" package="com.example.bank" clickable="true" selected="true" enabled="true" bounds="[540,2190][1080,2400]" />
    </node>
  </node>
</hierarchy>
"""

PERMISSION_DIALOG_XML = """<?xml version='1.0' encoding='UTF-8' standalone='yes' ?>
<hierarchy rotation="0" width="1080" height="2400">
  <node index="0" class="android.widget.FrameLayout" package="com.google.android.permissioncontroller" bounds="[70,900][1010,1500]">
    <node index="0" text="Разрешить отправку уведомлений?" class="android.widget.TextView" package="com.google.android.permissioncontroller" bounds="[110,960][970,1080]" />
    <node index="1" text="Разрешить" resource-id="com.android.permissioncontroller:id/permission_allow_button" class="android.widget.Button" package="com.google.android.permissioncontroller" clickable="true" enabled="true" bounds="[110,1150][970,1280]" />
  </node>
</hierarchy>
"""


def test_parse_uiautomator_xml_canonical_parity() -> None:
    elements, w_dp, h_dp, scale = parse_uiautomator_xml(
        SAMPLE_ANDROID_XML, target_package="com.example.bank"
    )
    assert w_dp == 412
    assert h_dp > 850
    assert scale > 2.5

    by_id = {el.get("test_id"): el for el in elements if el.get("test_id")}
    assert by_id["BackButton"]["type"] == "Button"
    assert by_id["search_input"]["type"] == "SearchField"
    assert by_id["search_input"]["label"] == "Поиск получателя"
    assert by_id["amount_field"]["type"] == "TextField"
    assert by_id["amount_field"]["label"] == "Сумма перевода"
    assert by_id["amount_field"]["value"] == ""
    assert by_id["pass_field"]["type"] == "SecureTextField"
    assert by_id["submit_btn"]["type"] == "Button"
    assert by_id["tab_home"]["type"] == "RadioButton"
    assert by_id["tab_home"]["value"] == "0"
    assert by_id["tab_pay"]["type"] == "RadioButton"
    assert by_id["tab_pay"]["value"] == "1"

    headings = [el for el in elements if el.get("type") == "Heading"]
    assert len(headings) == 1
    assert headings[0]["label"] == "Переводы"

    # Verify analyzer.py and goal_schema.py consume Android elements identically to iOS
    node = analyze_screen(elements)
    assert node.name == "Переводы"
    kinds = {el.kind for el in node.interactive_elements}
    el_types = {el.element_type for el in node.interactive_elements}
    assert ElementKind.BUTTON in kinds
    assert ElementKind.TEXT_FIELD in kinds
    assert {"Button", "TextField", "SecureTextField", "SearchField", "RadioButton"} <= el_types

    block, valid_ids = build_elements_block(elements)
    assert "amount_field" in valid_ids
    assert "submit_btn" in valid_ids
    assert "tab_pay" in valid_ids
    assert "Переводы" in block


def test_android_system_permission_dialog_emits_blank_root_for_popup_dismisser() -> None:
    elements, _, _, _ = parse_uiautomator_xml(
        PERMISSION_DIALOG_XML, target_package="com.example.bank"
    )
    assert elements[0]["type"] == "Application"
    assert elements[0]["label"] == ""


def test_android_client_keyboard_input_gestures_screenshot_and_scenario_runner() -> None:
    class FakeAdbDriver:
        def __init__(self) -> None:
            self.capabilities = {"pixelRatio": 2.625}
            self.taps: list[tuple[int, int]] = []
            self.swipes: list[tuple[int, int, int, int, int]] = []
            self.typed: list[str] = []
            self.kbd_open = False
            self._img_b64 = self._make_large_png()

            class _Active:
                def __init__(self, outer: "FakeAdbDriver") -> None:
                    self._o = outer

                def send_keys(self, txt: str) -> None:
                    self._o.typed.append(txt)

                def clear(self) -> None:
                    pass

            class _Switch:
                def __init__(self, outer: "FakeAdbDriver") -> None:
                    self.active_element = _Active(outer)

            self.switch_to = _Switch(self)

        @staticmethod
        def _make_large_png() -> str:
            img = Image.new("RGB", (1080, 2400), color=(30, 60, 90))
            buf = BytesIO()
            img.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode("ascii")

        @property
        def page_source(self) -> str:
            return SAMPLE_ANDROID_XML

        def get_window_size(self) -> dict[str, int]:
            return {"width": 1080, "height": 2400}

        def execute_script(self, script: str, args: dict[str, Any]) -> Any:
            if script == "mobile: clickGesture":
                self.taps.append((int(args["x"]), int(args["y"])))
                self.kbd_open = True
            return None

        def is_keyboard_shown(self) -> bool:
            return self.kbd_open

        def hide_keyboard(self) -> None:
            self.kbd_open = False

        def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 280) -> None:
            self.swipes.append((x1, y1, x2, y2, duration_ms))

        def back(self) -> None:
            pass

        def get_screenshot_as_base64(self) -> str:
            return self._img_b64

        def quit(self) -> None:
            pass

    drv = FakeAdbDriver()
    client = AndroidAppiumClient(app_package="com.example.bank")
    client._driver = drv
    client._scale = 2.625

    async def _exercise() -> None:
        # 1. Screenshot max_dim downscale parity
        small_b64 = await client.take_screenshot(max_dim=768)
        with Image.open(BytesIO(base64.b64decode(small_b64))) as im:
            assert max(im.width, im.height) == 768

        # 2. Scroll & long_press gesture parity
        assert await client.scroll("down") is True
        assert await client.long_press(200, 300, 900) is True
        assert len(drv.swipes) == 2
        assert drv.swipes[-1][4] == 900

        # 3. Linear ScenarioRunner executing input + tap against AndroidAppiumClient
        scenario = {
            "id": "sc-android",
            "title": "Android Transfer Smoke",
            "steps": [
                {"action": "input", "element_label": "Сумма перевода", "value": "1500"},
                {"action": "tap", "element_label": "Отправить"},
            ],
        }
        runner = ScenarioRunner(
            controller=client,
            scenarios=[scenario],
            settle_timeout_ms=0,
        )
        summary = await runner.run_all()
        assert summary["completed"] == 2
        assert summary["failed"] == 0
        assert "1500" in drv.typed
        assert len(drv.taps) >= 2

    asyncio.run(_exercise())
