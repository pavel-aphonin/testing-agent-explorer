"""Unit tests for Stage 4 Android speed optimizations (explorer/android_client.py):

1. High-speed UiAutomator2 session settings (/appium/settings low-latency POST).
2. Raw XML deduplication & shallow-copied parse cache across epoch bumps.
3. Opt-in warm Appium session reuse pool (TA_REUSE_ANDROID_SESSION=1).
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

import explorer.android_client as android_mod
from explorer.android_client import (
    LOW_LATENCY_UIAUTOMATOR2_SETTINGS,
    AndroidAppiumClient,
    _W3CHttpDriver,
    clear_warm_android_sessions,
)
from tests.test_android_client import COMPOSE_XML, MATERIAL_XML_HOME


def test_w3c_driver_applies_low_latency_uiautomator2_settings_and_tolerates_errors():
    posted_settings: list[dict[str, Any]] = []

    def ok_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/session":
            return httpx.Response(
                200,
                json={"value": {"sessionId": "sid-fast", "capabilities": {"pixelRatio": 2.625}}},
            )
        if request.method == "POST" and request.url.path == "/session/sid-fast/appium/settings":
            posted_settings.append(json.loads(request.content))
            return httpx.Response(200, json={"value": None})
        return httpx.Response(200, json={"value": None})

    drv = _W3CHttpDriver(
        "http://127.0.0.1:4723",
        {"platformName": "Android"},
        http_client=httpx.Client(transport=httpx.MockTransport(ok_handler)),
    )
    assert len(posted_settings) == 1
    assert posted_settings[0] == {
        "settings": {
            "waitForIdleTimeout": 50,
            "actionAcknowledgmentTimeout": 40,
            "scrollAcknowledgmentTimeout": 40,
            "keyInjectionDelay": 0,
            "ignoreUnimportantViews": True,
        }
    }
    assert posted_settings[0]["settings"] == LOW_LATENCY_UIAUTOMATOR2_SETTINGS
    drv.quit()

    # Older/fake drivers that 404 or 500 on /appium/settings must never fail session init.
    def legacy_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/session":
            return httpx.Response(200, json={"value": {"sessionId": "sid-old", "capabilities": {}}})
        if request.url.path.endswith("/appium/settings"):
            return httpx.Response(404, json={"value": {"message": "unknown command"}})
        return httpx.Response(200, json={"value": None})

    legacy_drv = _W3CHttpDriver(
        "http://127.0.0.1:4723",
        {"platformName": "Android"},
        http_client=httpx.Client(transport=httpx.MockTransport(legacy_handler)),
    )
    assert legacy_drv.session_id == "sid-old"
    legacy_drv.quit()


@pytest.mark.asyncio
async def test_raw_xml_deduplication_skips_reparse_across_epoch_bumps_and_isolates_mutations(
    monkeypatch,
):
    parse_calls = 0
    real_parse = android_mod.parse_uiautomator_xml

    def counting_parse(*args, **kwargs):
        nonlocal parse_calls
        parse_calls += 1
        return real_parse(*args, **kwargs)

    monkeypatch.setattr(android_mod, "parse_uiautomator_xml", counting_parse)

    class _SeqDriver:
        capabilities = {"pixelRatio": 2.625}

        def __init__(self, xmls: list[str]) -> None:
            self.xmls = list(xmls)

        @property
        def page_source(self) -> str:
            return self.xmls.pop(0) if len(self.xmls) > 1 else self.xmls[0]

        def execute_script(self, name: str, args: dict[str, Any]) -> None:
            return None

    drv = _SeqDriver([MATERIAL_XML_HOME, MATERIAL_XML_HOME, MATERIAL_XML_HOME, COMPOSE_XML])
    client = AndroidAppiumClient(app_package="org.example.bank")
    client._driver = drv

    first = await client.get_ui_elements(reuse=False)
    assert parse_calls == 1
    assert client._last_xml_raw == MATERIAL_XML_HOME
    assert client._last_parsed_elements is not None

    # Mutate returned dicts & nested frame dicts to verify shallow-copy protection.
    first[0]["label"] = "CORRUPTED"
    first[1]["frame"]["x"] = -99999

    # Self-loop tap bumps epoch, forcing a fresh page_source read, which returns
    # identical XML -> must hit raw-XML parse cache without calling parse_uiautomator_xml!
    await client.tap_at(50, 50)
    second = await client.get_ui_elements(reuse=True)
    assert parse_calls == 1
    assert second[0]["label"] == "org.example.bank"
    assert second[1]["frame"]["x"] != -99999

    # Explicit reuse=False with identical XML also skips XML DOM parsing.
    third = await client.get_ui_elements(reuse=False)
    assert parse_calls == 1
    assert third == second

    # Changed XML triggers a fresh parse and updates cache.
    fourth = await client.get_ui_elements(reuse=False)
    assert parse_calls == 2
    assert any(e.get("test_id") == "password_input" for e in fourth)


@pytest.mark.asyncio
async def test_warm_appium_session_reuse_pool_and_stale_recovery(monkeypatch):
    clear_warm_android_sessions()
    created_drivers: list[_PoolFakeDriver] = []

    class _PoolFakeDriver:
        def __init__(self, url: str, caps: dict[str, Any]) -> None:
            self.url = url
            self.caps = caps
            self.capabilities = {"pixelRatio": 2.625}
            self.healthy = True
            self.quits = 0
            self.settings_calls = 0
            self.activated: list[str] = []
            created_drivers.append(self)

        def apply_low_latency_settings(self) -> None:
            self.settings_calls += 1
            self._low_latency_settings_applied = True

        def get_window_size(self) -> dict[str, int]:
            if not self.healthy:
                raise RuntimeError("session died")
            return {"width": 1080, "height": 2400}

        def execute_script(self, script: str, args: dict[str, Any]) -> None:
            if script == "mobile: activateApp":
                self.activated.append(str(args.get("appId") or ""))

        def quit(self) -> None:
            self.quits += 1

    monkeypatch.setattr(android_mod, "_W3CHttpDriver", _PoolFakeDriver)

    try:
        # 1. With TA_REUSE_ANDROID_SESSION=1: session stays warm across disconnect/connect.
        monkeypatch.setenv("TA_REUSE_ANDROID_SESSION", "1")
        c1 = AndroidAppiumClient(appium_url="http://127.0.0.1:4723/", app_package="org.example.bank")
        await c1.connect(udid="emulator-5554")
        assert len(created_drivers) == 1
        d1 = created_drivers[0]
        assert d1.activated == ["org.example.bank"]
        assert d1.settings_calls == 1

        await c1.disconnect()
        assert d1.quits == 0  # kept warm in pool!

        c2 = AndroidAppiumClient(appium_url="http://127.0.0.1:4723", app_package="org.example.bank")
        await c2.connect(udid="emulator-5554")
        assert len(created_drivers) == 1  # NO cold /session creation!
        assert c2._driver is d1
        assert d1.activated == ["org.example.bank", "org.example.bank"]
        await c2.disconnect()
        assert d1.quits == 0

        # 2. Stale/dead warm driver in pool is discarded and replaced cleanly.
        d1.healthy = False
        c3 = AndroidAppiumClient(appium_url="http://127.0.0.1:4723", app_package="org.example.bank")
        await c3.connect(udid="emulator-5554")
        assert d1.quits == 1
        assert len(created_drivers) == 2
        d2 = created_drivers[1]
        assert c3._driver is d2

        # 3. Default mode (without TA_REUSE_ANDROID_SESSION=1) quits on disconnect.
        monkeypatch.delenv("TA_REUSE_ANDROID_SESSION", raising=False)
        await c3.disconnect()
        assert d2.quits == 1
    finally:
        clear_warm_android_sessions()
