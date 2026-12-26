"""Android device/emulator controller via Appium UiAutomator2 (PER-905).

Maps Android View and Jetpack Compose hierarchies from ``driver.page_source``
into the engine's canonical element vocabulary and logical-point (dp)
coordinates so ``ExplorationEngine``, ``analyzer.py``, ``screen_id.py`` and
``navigator.py`` run identically across iOS and Android:

* Physical pixel ``bounds="[x1,y1][x2,y2]"`` are scaled by device density
  into ~412×915 dp points; ``tap_at`` and scroll gestures scale back to px.
* Emits a synthetic ``Application`` root whose ``label`` is the target package
  when in-app, ``""`` on Android permission/system dialogs (reviving
  ``_dismiss_system_popup``), and the foreground package when an external
  app/browser opened (reviving automatic return-to-app).
* Translates Android Views, Material ``BottomNavigation`` / ``TabLayout``
  tabs (``selected="true"`` → ``RadioButton`` with ``value="1"``), Toolbar
  titles (``Heading``), ``Navigate up`` (``BackButton``), password fields
  (``SecureTextField``), and Jetpack Compose clickable ``android.view.View``
  nodes into canonical types.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
import xml.etree.ElementTree as ET
from typing import Any

from explorer import timing
from explorer.controller import TapResult

logger = logging.getLogger("explorer.android_client")

TREE_REUSE_S = 3.0
DEFAULT_WIDTH_DP = 412
DEFAULT_HEIGHT_DP = 915
DEFAULT_SCALE = 2.625  # 420 dpi (Pixel default: 1080 px / 411.4 dp)

LOW_LATENCY_UIAUTOMATOR2_SETTINGS: dict[str, Any] = {
    "waitForIdleTimeout": 50,
    "actionAcknowledgmentTimeout": 40,
    "scrollAcknowledgmentTimeout": 40,
    "keyInjectionDelay": 0,
    "ignoreUnimportantViews": True,
}

# Opt-in warm Appium session pool keyed by (appium_url, udid, app_package)
# when TA_REUSE_ANDROID_SESSION=1.
_WARM_ANDROID_SESSIONS: dict[tuple[str, str, str], Any] = {}


def _reuse_android_session_enabled() -> bool:
    import os as _os

    return _os.environ.get("TA_REUSE_ANDROID_SESSION", "").strip() == "1"


def _session_pool_key(appium_url: str, udid: str, app_package: str) -> tuple[str, str, str]:
    return (
        (appium_url or "").rstrip("/"),
        (udid or "").strip(),
        (app_package or "").strip(),
    )


def clear_warm_android_sessions() -> int:
    """Quit and remove all warm Android drivers from the session reuse pool."""
    closed = 0
    while _WARM_ANDROID_SESSIONS:
        _, drv = _WARM_ANDROID_SESSIONS.popitem()
        closed += 1
        try:
            drv.quit()
        except Exception:
            pass
    return closed


def _clone_elements(elements: list[dict]) -> list[dict]:
    """Fast shallow copy of element dicts (and their frame dicts) so caller
    mutations never corrupt cached parse results."""
    return [
        {**el, "frame": dict(el["frame"])}
        if isinstance(el.get("frame"), dict)
        else dict(el)
        for el in elements
    ]

_SCROLL_TOP_MARGIN = 80
_SCROLL_BOTTOM_MARGIN = 90
_MAX_SCROLL_SWIPES = 6
_SCROLL_NO_MOVE_PT = 6

_BOUNDS_RE = re.compile(r"\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]")

# Foreground packages that represent OS permission sheets or system dialogs
# rather than leaving the app for another user app.
_SYSTEM_DIALOG_PACKAGES = frozenset({
    "com.android.permissioncontroller",
    "com.google.android.permissioncontroller",
    "com.android.packageinstaller",
    "com.google.android.packageinstaller",
    "android",
    "com.android.systemui",
})

_BACK_CONTENT_DESCS = frozenset({
    "navigate up",
    "back",
    "назад",
    "перейти вверх",
})

_TAB_CLASS_HINTS = (
    "TabLayout$TabView",
    "ActionBar$Tab",
    "BottomNavigationItemView",
    "NavigationBarItemView",
)

_SCROLL_CLASSES = frozenset({
    "android.widget.ScrollView",
    "android.widget.HorizontalScrollView",
    "androidx.core.widget.NestedScrollView",
    "androidx.recyclerview.widget.RecyclerView",
    "android.widget.ListView",
    "android.widget.GridView",
    "androidx.viewpager.widget.ViewPager",
    "androidx.viewpager2.widget.ViewPager2",
})

_LIST_CLASSES = frozenset({
    "androidx.recyclerview.widget.RecyclerView",
    "android.widget.ListView",
    "android.widget.GridView",
})

_TOOLBAR_CLASSES = frozenset({
    "android.widget.Toolbar",
    "androidx.appcompat.widget.Toolbar",
    "com.google.android.material.appbar.MaterialToolbar",
})


def parse_bounds(bounds_str: str | None, scale: float = 1.0) -> dict:
    """Parse Android ``"[x1,y1][x2,y2]"`` into logical-point ``{x, y, width, height}``."""
    if not bounds_str:
        return {}
    m = _BOUNDS_RE.search(bounds_str)
    if not m:
        return {}
    x1, y1, x2, y2 = (int(g) for g in m.groups())
    s = scale if scale > 0 else 1.0
    return {
        "x": round(x1 / s),
        "y": round(y1 / s),
        "width": max(0, round((x2 - x1) / s)),
        "height": max(0, round((y2 - y1) / s)),
    }


def _short_resource_id(res_id: str) -> str:
    """Strip ``package:id/`` prefix while keeping Compose testTags intact."""
    if not res_id:
        return ""
    if ":id/" in res_id:
        return res_id.split(":id/", 1)[1]
    return res_id


def _subtree_text(node: ET.Element) -> str:
    """First non-empty text or content-desc inside a clickable container."""
    parts: list[str] = []
    for sub in node.iter():
        txt = (sub.get("text") or "").strip()
        desc = (sub.get("content-desc") or "").strip()
        val = txt or desc
        if val and val not in parts:
            parts.append(val)
            if len(parts) >= 2:
                break
    return ", ".join(parts)


def _has_interactive_child(node: ET.Element) -> bool:
    for child in node:
        cls = child.get("class") or ""
        if (
            child.get("clickable") == "true"
            or child.get("checkable") == "true"
            or "EditText" in cls
            or "Button" in cls
            or "Switch" in cls
            or "CheckBox" in cls
        ):
            return True
        if _has_interactive_child(child):
            return True
    return False


def _in_bottom_bar(frame: dict, viewport_h: float) -> bool:
    y = frame.get("y", 0)
    h = frame.get("height", 0)
    return viewport_h > 0 and y >= viewport_h - 110 and 24 <= h <= 96


def parse_uiautomator_xml(
    xml_str: str,
    *,
    target_package: str = "",
    scale: float | None = None,
) -> tuple[list[dict], int, int, float]:
    """Parse UiAutomator2 XML into the explorer's flat element list.

    Returns ``(elements, width_dp, height_dp, effective_scale)``.
    """
    if not xml_str or not xml_str.strip():
        return [], DEFAULT_WIDTH_DP, DEFAULT_HEIGHT_DP, scale or DEFAULT_SCALE
    try:
        root = ET.fromstring(xml_str)
    except ET.ParseError as exc:
        logger.warning("Android XML parse error: %s", exc)
        return [], DEFAULT_WIDTH_DP, DEFAULT_HEIGHT_DP, scale or DEFAULT_SCALE

    # Infer screen pixel dimensions from root or first child with bounds.
    px_w, px_h = 0, 0
    for candidate in (root, *list(root)[:3]):
        m = _BOUNDS_RE.search(candidate.get("bounds") or "")
        if m:
            _, _, x2, y2 = (int(g) for g in m.groups())
            if x2 > px_w and y2 > px_h:
                px_w, px_h = x2, y2
                break
    if not px_w:
        px_w = int(root.get("width") or 1080)
        px_h = int(root.get("height") or 2400)

    eff_scale = scale if (scale and scale > 0) else (px_w / DEFAULT_WIDTH_DP if px_w > 600 else 1.0)
    width_dp = max(1, round(px_w / eff_scale))
    height_dp = max(1, round(px_h / eff_scale))

    # Determine foreground package (ignoring SystemUI status/nav bar overlays).
    packages: list[str] = []
    for sub in root.iter():
        pkg = (sub.get("package") or "").strip()
        if pkg and pkg != "com.android.systemui" and pkg not in packages:
            packages.append(pkg)
    fg_pkg = (
        target_package
        if target_package and target_package in packages
        else (packages[0] if packages else target_package)
    )
    if fg_pkg in _SYSTEM_DIALOG_PACKAGES:
        app_label = ""  # blank root triggers engine._dismiss_system_popup()
    else:
        app_label = fg_pkg or target_package

    elements: list[dict] = [{
        "type": "Application",
        "label": app_label,
        "value": None,
        "test_id": app_label or None,
        "enabled": True,
        "visible": True,
        "obscured": False,
        "frame": {"x": 0, "y": 0, "width": width_dp, "height": height_dp},
    }]

    def walk(node: ET.Element, parent_cls: str = "", in_toolbar: bool = False) -> None:
        tag = node.tag or ""
        cls = (node.get("class") or tag).strip()
        pkg = (node.get("package") or "").strip()
        if pkg == "com.android.systemui":
            return
        visible = node.get("displayed", "true") != "false"
        if not visible:
            return

        bounds_raw = node.get("bounds") or ""
        frame = parse_bounds(bounds_raw, eff_scale)
        text = (node.get("text") or "").strip()
        desc = (node.get("content-desc") or "").strip()
        hint = (node.get("hint") or "").strip()
        res_id = _short_resource_id((node.get("resource-id") or "").strip())
        clickable = node.get("clickable") == "true"
        checkable = node.get("checkable") == "true"
        checked = node.get("checked") == "true"
        selected = node.get("selected") == "true"
        enabled = node.get("enabled", "true") == "true"
        password = node.get("password") == "true"

        is_toolbar = cls in _TOOLBAR_CLASSES or cls.endswith(".Toolbar")
        now_in_toolbar = in_toolbar or is_toolbar

        mapped: str | None = None
        label = text or desc or hint
        value: str | None = None
        test_id: str | None = res_id or None

        if desc.lower() in _BACK_CONTENT_DESCS or res_id in ("navigate_up", "back", "BackButton"):
            mapped = "Button"
            label = label or "Back"
            test_id = "BackButton"
        elif any(h in cls for h in _TAB_CLASS_HINTS) or (
            (clickable or selected)
            and _in_bottom_bar(frame, height_dp)
            and (selected or "tab" in res_id.lower() or parent_cls.endswith(("BottomNavigationView", "NavigationBarView", "TabLayout")))
        ):
            mapped = "RadioButton"
            label = label or _subtree_text(node)
            value = "1" if selected else "0"
        elif "EditText" in cls or "AutoCompleteTextView" in cls:
            mapped = "SecureTextField" if password else (
                "SearchField" if ("search" in res_id.lower() or "поиск" in (desc or hint).lower() or "search" in (desc or hint).lower()) else "TextField"
            )
            label = desc or hint or text
            value = text if (text and text != hint) else ""
        elif checkable or any(k in cls for k in ("Switch", "CheckBox", "ToggleButton")):
            mapped = "Switch"
            label = label or _subtree_text(node)
            value = "1" if checked else "0"
        elif is_toolbar:
            mapped = "NavigationBar"
        elif cls in _SCROLL_CLASSES:
            mapped = "ScrollArea"
        elif "Button" in cls or "FloatingActionButton" in cls:
            mapped = "Button"
            label = label or _subtree_text(node)
        elif cls.endswith("WebView") or "webkit.WebView" in cls:
            mapped = "ScrollArea"
        elif "ProgressBar" in cls:
            mapped = "ProgressIndicator"
        elif "ImageView" in cls:
            mapped = "Button" if clickable and (label or res_id) else "Image"
        elif "TextView" in cls:
            if clickable:
                mapped = "Button"
            elif now_in_toolbar and label and frame.get("y", 999) < 120:
                mapped = "Heading"
            else:
                mapped = "StaticText"
        elif clickable:
            # Jetpack Compose clickable nodes (android.view.View) and list rows.
            if parent_cls in _LIST_CLASSES and not _has_interactive_child(node):
                mapped = "Cell"
                label = label or _subtree_text(node)
            elif not _has_interactive_child(node) or label or res_id:
                mapped = "Button"
                label = label or _subtree_text(node)

        if mapped and (mapped != "StaticText" or label):
            elements.append({
                "type": mapped,
                "label": label,
                "value": value,
                "test_id": test_id,
                "frame": frame,
                "bounds": bounds_raw,
                "enabled": enabled,
                "visible": True,
                "obscured": False,
            })

        # Atomic leaf controls already absorbed their child text via _subtree_text;
        # do not re-emit inner TextViews as standalone StaticTexts (which would
        # misclassify button captions like "Try again" as error banners).
        if mapped in ("RadioButton", "Switch", "TextField", "SecureTextField") or (
            mapped in ("Button", "Cell") and not _has_interactive_child(node)
        ):
            return

        for child in node:
            walk(child, parent_cls=cls, in_toolbar=now_in_toolbar)

    for child in root:
        walk(child)

    from explorer.axe_client import _disambiguate_element_ids
    _disambiguate_element_ids(elements)
    return elements, width_dp, height_dp, eff_scale


class _W3CActiveElement:
    def __init__(self, drv: "_W3CHttpDriver", element_id: str) -> None:
        self._drv = drv
        self._eid = element_id

    def send_keys(self, text: str) -> None:
        self._drv._post(f"/element/{self._eid}/value", {"text": text, "value": list(text)})

    def clear(self) -> None:
        self._drv._post(f"/element/{self._eid}/clear", {})


class _W3CSwitchTo:
    def __init__(self, drv: "_W3CHttpDriver") -> None:
        self._drv = drv

    @property
    def active_element(self) -> _W3CActiveElement | None:
        val = self._drv._post("/element/active", {})
        if isinstance(val, dict):
            eid = val.get("element-6066-11e4-a52e-4f735466cecf") or val.get("ELEMENT")
            if eid:
                return _W3CActiveElement(self._drv, str(eid))
        return None


class _W3CHttpDriver:
    """Zero-dependency W3C WebDriver + Appium 2/4 client over ``httpx`` (trust_env=False).

    Avoids requiring ``Appium-Python-Client`` / ``selenium`` in air-gapped on-prem
    environments and bypasses macOS system proxies on localhost.
    """

    def __init__(self, appium_url: str, caps: dict[str, Any], http_client: Any = None) -> None:
        import httpx

        self._base = appium_url.rstrip("/")
        self._client = http_client or httpx.Client(timeout=60.0, trust_env=False)
        payload = {"capabilities": {"alwaysMatch": caps}}
        resp = self._client.post(f"{self._base}/session", json=payload)
        if resp.status_code == 404 and not self._base.endswith("/wd/hub"):
            self._base = f"{self._base}/wd/hub"
            resp = self._client.post(f"{self._base}/session", json=payload)
        resp.raise_for_status()
        body = resp.json().get("value") or {}
        self.session_id: str = body["sessionId"]
        self.capabilities: dict[str, Any] = body.get("capabilities") or {}
        self.switch_to = _W3CSwitchTo(self)
        self._low_latency_settings_applied: bool = False
        self.apply_low_latency_settings()

    def apply_low_latency_settings(self) -> None:
        try:
            self._post(
                "/appium/settings",
                {"settings": dict(LOW_LATENCY_UIAUTOMATOR2_SETTINGS)},
            )
            self._low_latency_settings_applied = True
        except Exception:
            pass

    def _check(self, resp) -> Any:
        if resp.status_code >= 400:
            try:
                err = resp.json().get("value", {})
                msg = err.get("message") if isinstance(err, dict) else str(err)
            except Exception:
                msg = resp.text[:200]
            raise RuntimeError(f"Appium HTTP {resp.status_code}: {msg}")
        return resp.json().get("value")

    def _get(self, path: str) -> Any:
        return self._check(self._client.get(f"{self._base}/session/{self.session_id}{path}"))

    def _post(self, path: str, json_body: dict[str, Any]) -> Any:
        return self._check(
            self._client.post(f"{self._base}/session/{self.session_id}{path}", json=json_body)
        )

    @property
    def page_source(self) -> str:
        return str(self._get("/source") or "")

    def get_window_size(self) -> dict[str, int]:
        rect = self._get("/window/rect") or {}
        return {"width": int(rect.get("width", 0)), "height": int(rect.get("height", 0))}

    def execute_script(self, script: str, args: dict[str, Any]) -> Any:
        return self._post("/execute/sync", {"script": script, "args": [args]})

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 280) -> None:
        self._post(
            "/actions",
            {
                "actions": [
                    {
                        "type": "pointer",
                        "id": "finger1",
                        "parameters": {"pointerType": "touch"},
                        "actions": [
                            {"type": "pointerMove", "duration": 0, "x": int(x1), "y": int(y1)},
                            {"type": "pointerDown", "button": 0},
                            {"type": "pointerMove", "duration": int(duration_ms), "x": int(x2), "y": int(y2)},
                            {"type": "pointerUp", "button": 0},
                        ],
                    }
                ]
            },
        )

    def back(self) -> None:
        self._post("/back", {})

    def is_keyboard_shown(self) -> bool:
        return bool(self._get("/appium/device/is_keyboard_shown"))

    def hide_keyboard(self) -> None:
        self._post("/appium/device/hide_keyboard", {})

    def get_screenshot_as_base64(self) -> str:
        return str(self._get("/screenshot") or "")

    def quit(self) -> None:
        try:
            self._client.delete(f"{self._base}/session/{self.session_id}")
        finally:
            self._client.close()


class _AdbActiveElement:
    def __init__(self, drv: "_AdbDirectDriver") -> None:
        self._drv = drv

    def send_keys(self, text: str) -> None:
        if not text:
            return
        # Escape shell & Android 'input text' metacharacters (space -> %s)
        escaped = (
            text.replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("'", "\\'")
            .replace(" ", "%s")
            .replace("&", "\\&")
            .replace("|", "\\|")
            .replace(";", "\\;")
            .replace("(", "\\(")
            .replace(")", "\\)")
        )
        self._drv._shell(f'input text "{escaped}"')

    def clear(self) -> None:
        # Select-all (Ctrl+A: 113 + 29) then Delete (67) on Android 11+
        self._drv._shell("input keycombination 113 29 >/dev/null 2>&1; input keyevent 67")


class _AdbSwitchTo:
    def __init__(self, drv: "_AdbDirectDriver") -> None:
        self._drv = drv

    @property
    def active_element(self) -> _AdbActiveElement:
        return _AdbActiveElement(self._drv)


class _AdbDirectDriver:
    """Zero-Appium direct ADB driver for Android Emulators & physical devices.

    Uses built-in ``uiautomator dump``, ``input``, ``am``, ``cmd package`` and
    ``screencap`` over ``adb -s <serial>``, eliminating Node.js/Appium server
    processes and driver version mismatches across multi-emulator farms.
    """

    def __init__(self, udid: str = "", adb_bin: str | None = None) -> None:
        import base64 as _b64
        import os as _os
        import shutil as _shutil
        import subprocess as _sp
        from pathlib import Path as _Path

        self._b64 = _b64
        self._sp = _sp
        sdk = _os.environ.get("ANDROID_HOME") or _os.environ.get("ANDROID_SDK_ROOT") or str(
            _Path.home() / "Library" / "Android" / "sdk"
        )
        cand = _Path(sdk) / "platform-tools" / "adb"
        self._adb = adb_bin or (str(cand) if cand.exists() else (_shutil.which("adb") or "adb"))
        self.udid = udid if (udid and udid != "BOOTED") else self._discover_serial()
        self._width_px, self._height_px = 1080, 2400
        self.capabilities: dict[str, Any] = {}
        self.switch_to = _AdbSwitchTo(self)
        self._probe_display()

    def _cmd(self, *args: str) -> list[str]:
        return [self._adb, "-s", self.udid, *args] if self.udid else [self._adb, *args]

    def _discover_serial(self) -> str:
        out = self._sp.run([self._adb, "devices"], capture_output=True, text=True, timeout=10).stdout
        for line in out.splitlines()[1:]:
            parts = line.split()
            if len(parts) >= 2 and parts[1] == "device":
                return parts[0]
        return ""

    def _shell(self, cmd: str, timeout: float = 15.0) -> str:
        res = self._sp.run(
            self._cmd("shell", cmd),
            stdin=self._sp.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return res.stdout or ""

    def _probe_display(self) -> None:
        # Unlock keyguard and disable system/window animations so uiautomator
        # dump never blocks waiting for transition ripples or lockscreen overlays.
        self._shell(
            "wm dismiss-keyguard >/dev/null 2>&1 || true; "
            "settings put global window_animation_scale 0; "
            "settings put global transition_animation_scale 0; "
            "settings put global animator_duration_scale 0",
            timeout=10.0,
        )
        size_out = self._shell("wm size")
        m_sz = re.search(r"(\d+)x(\d+)", size_out)
        if m_sz:
            self._width_px, self._height_px = int(m_sz.group(1)), int(m_sz.group(2))
        dens_out = self._shell("wm density")
        dens_vals = re.findall(r"(\d+)", dens_out)
        if dens_vals:
            dpi = int(dens_vals[-1])
            self.capabilities["displayDensity"] = dpi
            self.capabilities["pixelRatio"] = dpi / 160.0

    def get_window_size(self) -> dict[str, int]:
        return {"width": self._width_px, "height": self._height_px}

    @property
    def page_source(self) -> str:
        # Note: AOSP /system/bin/uiautomator dump calls waitForIdle(10000).
        # Static screens return in ~0.4s; continuously animating views (live
        # clocks, video tickers) return right after the 10s idle cap, so a <10s
        # timeout kills the dump just before it completes.
        try:
            res = self._sp.run(
                self._cmd(
                    "shell",
                    "uiautomator dump --compressed /data/local/tmp/ta_uidump.xml "
                    "&& cat /data/local/tmp/ta_uidump.xml",
                ),
                stdin=self._sp.DEVNULL,
                capture_output=True,
                text=True,
                timeout=11.5,
            )
            raw = res.stdout or ""
            idx = raw.find("<hierarchy")
            end = raw.rfind("</hierarchy>")
            if idx != -1 and end != -1:
                return raw[idx : end + len("</hierarchy>")]
            logger.debug("uiautomator dump returned no hierarchy: stdout=%r stderr=%r", raw[:200], (res.stderr or "")[:200])
        except self._sp.TimeoutExpired:
            try:
                self._sp.run(
                    self._cmd("shell", "pkill -f uiautomator"),
                    capture_output=True,
                    timeout=2.0,
                )
            except Exception:
                pass
        return ""

    def execute_script(self, script: str, args: dict[str, Any]) -> Any:
        if script == "mobile: clickGesture":
            self._shell(f"input tap {int(args['x'])} {int(args['y'])}")
        elif script == "mobile: activateApp":
            pkg = str(args.get("appId") or "")
            if pkg:
                act_out = self._shell(f"cmd package resolve-activity --brief {pkg}").strip()
                lines = [ln.strip() for ln in act_out.splitlines() if "/" in ln]
                if lines:
                    self._shell(f"am start -n {lines[-1]}")
                else:
                    self._shell(f"monkey -p {pkg} -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1")
        elif script == "mobile: terminateApp":
            pkg = str(args.get("appId") or "")
            if pkg:
                self._shell(f"am force-stop {pkg}")
        elif script == "mobile: pressKey":
            self._shell(f"input keyevent {int(args['keycode'])}")
        elif script == "mobile: type":
            _AdbActiveElement(self).send_keys(str(args.get("text") or ""))
        return None

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 280) -> None:
        self._shell(f"input swipe {int(x1)} {int(y1)} {int(x2)} {int(y2)} {int(duration_ms)}")

    def back(self) -> None:
        self._shell("input keyevent 4")

    def is_keyboard_shown(self) -> bool:
        out = self._shell("dumpsys input_method | grep mInputShown")
        return "mInputShown=true" in out

    def hide_keyboard(self) -> None:
        if self.is_keyboard_shown():
            self._shell("input keyevent 111")

    def get_screenshot_as_base64(self) -> str:
        res = self._sp.run(self._cmd("exec-out", "screencap", "-p"), capture_output=True, timeout=10.0)
        if res.returncode == 0 and res.stdout:
            return self._b64.b64encode(res.stdout).decode("ascii")
        return ""

    def quit(self) -> None:
        return None


class AndroidAppiumClient:
    """Async Appium UiAutomator2 controller satisfying ``explorer.controller.Controller``."""

    def __init__(
        self,
        appium_url: str = "http://127.0.0.1:4723",
        app_package: str = "",
    ) -> None:
        self.appium_url = appium_url
        self._app_package = app_package
        self._udid: str = ""
        self._driver: Any = None
        self._width: int = DEFAULT_WIDTH_DP
        self._height: int = DEFAULT_HEIGHT_DP
        self._scale: float = DEFAULT_SCALE
        self.scan_web_content: bool = False
        self.scroll_stuck: bool = False
        self._epoch: int = 0
        self._last_read: tuple[int, float, list[dict]] | None = None
        self._last_xml_raw: str | None = None
        self._last_parsed_elements: list[dict] | None = None
        self._last_parsed_dims: tuple[int, int, float] | None = None
        self._pool_key: tuple[str, str, str] | None = None

    def _bump_epoch(self) -> None:
        self._epoch += 1
        self._last_read = None

    def _run_sync(self, fn):
        return asyncio.get_running_loop().run_in_executor(None, fn)

    async def _apply_driver_settings(self, drv: Any) -> None:
        """Apply low-latency UiAutomator2 settings safely on any Appium/W3C driver."""
        if drv is None or getattr(drv, "_low_latency_settings_applied", False):
            return

        def _apply() -> None:
            if hasattr(drv, "apply_low_latency_settings"):
                drv.apply_low_latency_settings()
            elif hasattr(drv, "update_settings"):
                drv.update_settings(dict(LOW_LATENCY_UIAUTOMATOR2_SETTINGS))
                try:
                    setattr(drv, "_low_latency_settings_applied", True)
                except Exception:
                    pass
            elif hasattr(drv, "_post"):
                drv._post(
                    "/appium/settings",
                    {"settings": dict(LOW_LATENCY_UIAUTOMATOR2_SETTINGS)},
                )
                try:
                    setattr(drv, "_low_latency_settings_applied", True)
                except Exception:
                    pass

        try:
            await self._run_sync(_apply)
        except Exception:
            pass

    async def connect(
        self,
        udid: str = "",
        bundle_id: str | None = None,
        platform_version: str | None = None,
    ) -> None:
        """Open an Appium UiAutomator2 session against ``udid`` (e.g. ``emulator-5554``)."""
        import os as _os

        if bundle_id:
            self._app_package = bundle_id
        self._udid = udid
        pool_key = _session_pool_key(self.appium_url, udid, self._app_package)
        self._pool_key = pool_key

        t0 = time.monotonic()
        reused_size: dict[str, int] | None = None
        if _reuse_android_session_enabled():
            warm_drv = _WARM_ANDROID_SESSIONS.pop(pool_key, None)
            if warm_drv is not None:
                try:
                    reused_size = await self._run_sync(warm_drv.get_window_size)
                    self._driver = warm_drv
                except Exception as exc:
                    logger.debug("Discarding stale warm Android session (%s): %s", pool_key, exc)
                    try:
                        await self._run_sync(warm_drv.quit)
                    except Exception:
                        pass

        if self._driver is None:
            caps: dict[str, Any] = {
                "platformName": "Android",
                "appium:automationName": "UiAutomator2",
                "appium:deviceName": udid if (udid and udid != "BOOTED") else "Android Emulator",
                "appium:noReset": True,
                "appium:newCommandTimeout": 300,
                "appium:uiautomator2ServerInstallTimeout": 60000,
                "appium:uiautomator2ServerLaunchTimeout": 60000,
                "appium:waitForIdleTimeout": 50,
                "appium:ignoreUnimportantViews": True,
            }
            if udid and udid != "BOOTED":
                caps["appium:udid"] = udid
            if platform_version:
                caps["appium:platformVersion"] = platform_version
            if self._app_package:
                caps["appium:appPackage"] = self._app_package

            transport = _os.environ.get("TA_ANDROID_TRANSPORT", "auto").lower()
            if transport == "adb":
                self._driver = await self._run_sync(lambda: _AdbDirectDriver(udid))
            elif transport == "selenium":
                from appium import webdriver
                from appium.options.android import UiAutomator2Options

                options = UiAutomator2Options().load_capabilities(caps)
                self._driver = await self._run_sync(
                    lambda: webdriver.Remote(self.appium_url, options=options)
                )
            else:
                try:
                    self._driver = await self._run_sync(
                        lambda: _W3CHttpDriver(self.appium_url, caps)
                    )
                except Exception as exc:
                    logger.info(
                        "Appium session unavailable (%s) — falling back to direct ADB driver on %s",
                        exc,
                        udid or "default",
                    )
                    self._driver = await self._run_sync(lambda: _AdbDirectDriver(udid))

        timing.record("appium start_session", time.monotonic() - t0)
        await self._apply_driver_settings(self._driver)

        try:
            drv_caps = self._driver.capabilities or {}
            density = drv_caps.get("pixelRatio") or (
                float(drv_caps["displayDensity"]) / 160.0 if drv_caps.get("displayDensity") else None
            )
            if density and float(density) > 0:
                self._scale = float(density)
            size = (
                reused_size
                if reused_size is not None
                else await self._run_sync(lambda: self._driver.get_window_size())
            )
            if size and size.get("width") and size.get("height"):
                self._width = max(1, round(size["width"] / self._scale))
                self._height = max(1, round(size["height"] / self._scale))
        except Exception as exc:
            logger.debug("Could not read Android display density/window size: %s", exc)

        if self._app_package:
            await self.launch_app(self._app_package)

    async def start_session(
        self, bundle_id: str, udid: str, platform_version: str | None = None
    ) -> None:
        await self.connect(udid=udid, bundle_id=bundle_id, platform_version=platform_version)

    async def disconnect(self) -> None:
        self._last_read = None
        self._last_xml_raw = None
        self._last_parsed_elements = None
        self._last_parsed_dims = None
        if self._driver is not None:
            drv, self._driver = self._driver, None
            if _reuse_android_session_enabled():
                key = self._pool_key or _session_pool_key(
                    self.appium_url, self._udid, self._app_package
                )
                prev = _WARM_ANDROID_SESSIONS.get(key)
                _WARM_ANDROID_SESSIONS[key] = drv
                if prev is not None and prev is not drv:
                    try:
                        await self._run_sync(prev.quit)
                    except Exception:
                        pass
                return
            try:
                await self._run_sync(drv.quit)
            except Exception as exc:
                logger.debug("Appium quit error: %s", exc)

    async def stop_session(self) -> None:
        await self.disconnect()

    async def get_ui_elements(self, reuse: bool = False, web: bool = True) -> list[dict]:
        last = self._last_read
        if reuse and last and last[0] == self._epoch and time.monotonic() - last[1] < TREE_REUSE_S:
            return _clone_elements(last[2])
        if self._driver is None:
            return []
        epoch = self._epoch
        t0 = time.monotonic()
        try:
            xml_str = await asyncio.wait_for(
                self._run_sync(lambda: self._driver.page_source), timeout=13.5
            )
        except Exception as exc:
            logger.warning("Android page_source failed: %s", exc)
            return []
        finally:
            timing.record("appium page_source", time.monotonic() - t0)

        if (
            xml_str
            and xml_str == self._last_xml_raw
            and self._last_parsed_elements is not None
        ):
            if self._last_parsed_dims is not None:
                self._width, self._height, self._scale = self._last_parsed_dims
            cached_elements = self._last_parsed_elements
            self._last_read = (epoch, time.monotonic(), cached_elements)
            return _clone_elements(cached_elements)

        elements, w_dp, h_dp, eff_scale = parse_uiautomator_xml(
            xml_str, target_package=self._app_package, scale=self._scale
        )
        self._width, self._height, self._scale = w_dp, h_dp, eff_scale
        if xml_str:
            self._last_xml_raw = xml_str
            self._last_parsed_elements = elements
            self._last_parsed_dims = (w_dp, h_dp, eff_scale)
        self._last_read = (epoch, time.monotonic(), elements)
        return _clone_elements(elements)

    async def tap_at(self, x: int, y: int) -> TapResult:
        self._bump_epoch()
        px_x, px_y = int(round(x * self._scale)), int(round(y * self._scale))
        t0 = time.monotonic()
        try:
            await self._run_sync(
                lambda: self._driver.execute_script(
                    "mobile: clickGesture", {"x": px_x, "y": px_y}
                )
            )
            return TapResult()
        except Exception as exc:
            return TapResult(error=str(exc))
        finally:
            timing.record("appium clickGesture", time.monotonic() - t0)

    async def tap_by_id(self, test_id: str) -> TapResult:
        for el in await self.get_ui_elements(reuse=True):
            if el.get("test_id") == test_id and el.get("frame"):
                f = el["frame"]
                return await self.tap_at(
                    int(f["x"] + f["width"] / 2), int(f["y"] + f["height"] / 2)
                )
        return TapResult(error=f"element id {test_id!r} not found")

    async def tap_by_label(self, label: str) -> TapResult:
        for el in await self.get_ui_elements(reuse=True):
            if el.get("label") == label and el.get("frame"):
                f = el["frame"]
                return await self.tap_at(
                    int(f["x"] + f["width"] / 2), int(f["y"] + f["height"] / 2)
                )
        return TapResult(error=f"element label {label!r} not found")

    async def tap_switch(self, test_id: str) -> TapResult:
        return await self.tap_by_id(test_id)

    async def type_text(self, text: str) -> bool:
        self._bump_epoch()
        t0 = time.monotonic()
        try:
            active = await self._run_sync(lambda: self._driver.switch_to.active_element)
            if active:
                await self._run_sync(lambda: active.send_keys(text))
                return True
        except Exception:
            pass
        finally:
            timing.record("appium send_keys", time.monotonic() - t0)
        try:
            await self._run_sync(
                lambda: self._driver.execute_script("mobile: type", {"text": text})
            )
            return True
        except Exception as exc:
            logger.warning("Android type_text failed: %s", exc)
            return False

    async def erase_text(self, count: int = 1) -> bool:
        self._bump_epoch()
        try:
            active = await self._run_sync(lambda: self._driver.switch_to.active_element)
            if active:
                await self._run_sync(active.clear)
                return True
        except Exception:
            pass
        return False

    async def press_enter(self) -> bool:
        self._bump_epoch()
        try:
            await self._run_sync(
                lambda: self._driver.execute_script("mobile: pressKey", {"keycode": 66})
            )
            return True
        except Exception as exc:
            logger.debug("Android pressKey 66 failed: %s", exc)
            return False

    async def press_return(self) -> bool:
        return await self.press_enter()

    async def wait_for_keyboard(self, timeout_ms: int = 2000) -> bool:
        deadline = time.monotonic() + timeout_ms / 1000.0
        while time.monotonic() < deadline:
            try:
                shown = await self._run_sync(lambda: self._driver.is_keyboard_shown())
                if shown:
                    return True
            except Exception:
                return False
            await asyncio.sleep(0.2)
        return False

    async def set_text_in_field(
        self, test_id: str | None, label: str | None, text: str
    ) -> bool:
        """Locate the target field in the current tree, focus, clear, and type."""
        ok, _ = await self.tap_field_and_type_via_keyboard(
            test_id, label, text, force_clear=True
        )
        return ok

    async def type_text_via_hid(self, text: str) -> bool:
        """Parity alias for ScenarioRunner enter_text native keystroke path."""
        if text.isdigit() and 4 <= len(text) <= 8:
            for ch in text:
                if not await self.type_text(ch):
                    return False
                await asyncio.sleep(0.12)
            return True
        return await self.type_text(text)

    async def dismiss_keyboard_if_covering(self, frame: dict | None = None) -> bool:
        """Hide the Android soft keyboard if it is open and potentially covering target frame."""
        if self._driver is None:
            return False
        try:
            shown = await self._run_sync(lambda: self._driver.is_keyboard_shown())
            if not shown:
                return False
            if frame and isinstance(frame, dict):
                fy = float(frame.get("y") or 0) + float(frame.get("height") or 0)
                if fy < self._height * 0.48:
                    return False
            await self._run_sync(lambda: self._driver.hide_keyboard())
            self._bump_epoch()
            await asyncio.sleep(0.25)
            return True
        except Exception:
            return False

    async def tap_field_and_type_via_keyboard(
        self,
        test_id: str | None,
        label: str | None,
        text: str,
        *,
        frame: dict | None = None,
        current_value: str = "",
        is_web: bool = False,
        force_clear: bool = False,
    ) -> tuple[bool, str | None]:
        """Parity with iOS AXeExplorerClient: tap field, wait for IME, clear if needed, type via IME."""
        target_frame = frame
        if not target_frame:
            for el in await self.get_ui_elements(reuse=True):
                if el.get("type") not in ("TextField", "SecureTextField", "SearchField"):
                    continue
                if (test_id and el.get("test_id") == test_id) or (label and el.get("label") == label):
                    target_frame = el.get("frame")
                    if not current_value:
                        current_value = str(el.get("value") or "")
                    break
        if target_frame:
            tap_res = await self.tap_at(
                int(target_frame["x"] + target_frame["width"] / 2),
                int(target_frame["y"] + target_frame["height"] / 2),
            )
            if tap_res.error:
                return False, f"field tap failed: {tap_res.error}"
            await self.wait_for_keyboard(1500)
        if force_clear or (current_value and current_value.strip()):
            await self.erase_text()
        is_multi_cell_otp = (
            text.isdigit()
            and 4 <= len(text) <= 8
            and (is_web or (target_frame and int(target_frame.get("width") or 999) <= 90))
        )
        if is_multi_cell_otp:
            for ch in text:
                if not await self.type_text(ch):
                    return False, "digit typing failed"
                await asyncio.sleep(0.14)
            ok = True
        else:
            ok = await self.type_text(text)
        try:
            if await self._run_sync(lambda: self._driver.is_keyboard_shown()):
                await self._run_sync(lambda: self._driver.hide_keyboard())
                self._bump_epoch()
        except Exception:
            pass
        return ok, None if ok else "Android keyboard typing returned False"

    async def swipe(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration: float = 0.28,
    ) -> bool:
        if self._driver is None:
            return False
        self._bump_epoch()
        s = self._scale
        dur_ms = max(80, int(round(duration * 1000)))
        try:
            await self._run_sync(
                lambda: self._driver.swipe(
                    int(round(x1 * s)),
                    int(round(y1 * s)),
                    int(round(x2 * s)),
                    int(round(y2 * s)),
                    dur_ms,
                )
            )
            return True
        except Exception as exc:
            logger.debug("Android swipe(%s,%s->%s,%s) failed: %s", x1, y1, x2, y2, exc)
            return False

    async def swipe_direction(self, direction: str) -> bool:
        d = (direction or "").strip().lower()
        cx, cy = self._width // 2, self._height // 2
        dx, dy = int(self._width * 0.32), int(self._height * 0.26)
        mapping = {
            "up": (cx, cy + dy, cx, cy - dy),
            "down": (cx, cy - dy, cx, cy + dy),
            "left": (cx + dx, cy, cx - dx, cy),
            "right": (cx - dx, cy, cx + dx, cy),
        }
        coords = mapping.get(d)
        if not coords:
            return False
        return await self.swipe(*coords, duration=0.28)

    async def scroll(self, direction: str) -> bool:
        # Scroll down moves viewport down (finger swipes upward)
        d = (direction or "").strip().lower()
        invert = {"down": "up", "up": "down", "left": "right", "right": "left"}
        return await self.swipe_direction(invert.get(d, d))

    async def long_press(
        self, x: int | None, y: int | None, duration_ms: int = 800
    ) -> bool:
        if self._driver is None or x is None or y is None:
            return False
        self._bump_epoch()
        px_x, px_y = int(round(x * self._scale)), int(round(y * self._scale))
        dur = max(300, int(duration_ms))
        try:
            await self._run_sync(
                lambda: self._driver.swipe(px_x, px_y, px_x, px_y, dur)
            )
            return True
        except Exception as exc:
            logger.debug("Android long_press failed: %s", exc)
            return False

    async def go_back(self) -> bool:
        self._bump_epoch()
        try:
            await self._run_sync(self._driver.back)
            return True
        except Exception:
            return False

    async def launch_app(self, bundle_id: str) -> bool:
        self._bump_epoch()
        pkg = bundle_id or self._app_package
        if pkg != self._app_package:
            self._last_xml_raw = None
            self._last_parsed_elements = None
            self._last_parsed_dims = None
        self._app_package = pkg
        try:
            await self._run_sync(
                lambda: self._driver.execute_script("mobile: activateApp", {"appId": pkg})
            )
            return True
        except Exception as exc:
            logger.warning("Android activateApp(%s) failed: %s", pkg, exc)
            return False

    async def terminate_app(self, bundle_id: str) -> bool:
        self._bump_epoch()
        pkg = bundle_id or self._app_package
        try:
            await self._run_sync(
                lambda: self._driver.execute_script("mobile: terminateApp", {"appId": pkg})
            )
            return True
        except Exception as exc:
            logger.warning("Android terminateApp(%s) failed: %s", pkg, exc)
            return False

    async def take_screenshot(self, max_dim: int | None = None) -> str:
        if self._driver is None:
            return ""
        t0 = time.monotonic()
        try:
            raw_b64 = await self._run_sync(self._driver.get_screenshot_as_base64)
            if not raw_b64 or not max_dim:
                return raw_b64

            def _downscale(b64_str: str, cap: int) -> str:
                import base64
                from io import BytesIO
                from PIL import Image

                raw_bytes = base64.b64decode(b64_str)
                with Image.open(BytesIO(raw_bytes)) as src:
                    longest = max(src.width, src.height)
                    if longest <= cap:
                        return b64_str
                    ratio = cap / float(longest)
                    img = (src.convert("RGB") if src.mode != "RGB" else src).resize(
                        (max(1, int(round(src.width * ratio))), max(1, int(round(src.height * ratio)))),
                        Image.BILINEAR,
                    )
                    out = BytesIO()
                    img.save(out, format="PNG", compress_level=1)
                    return base64.b64encode(out.getvalue()).decode("ascii")

            return await self._run_sync(lambda: _downscale(raw_b64, int(max_dim)))
        except Exception as exc:
            logger.warning("Android screenshot failed: %s", exc)
            return ""
        finally:
            timing.record("appium screenshot", time.monotonic() - t0)

    def is_on_screen(self, frame: dict | None) -> bool:
        if not frame:
            return False
        cx = frame.get("x", 0) + frame.get("width", 0) / 2
        cy = frame.get("y", 0) + frame.get("height", 0) / 2
        return 0 <= cx <= self._width and 24 <= cy <= self._height

    def _in_scroll_band(self, frame: dict | None) -> bool:
        if not frame:
            return False
        cx = frame.get("x", 0) + frame.get("width", 0) / 2
        cy = frame.get("y", 0) + frame.get("height", 0) / 2
        return 0 <= cx <= self._width and _SCROLL_TOP_MARGIN <= cy <= self._height - _SCROLL_BOTTOM_MARGIN

    def needs_scroll(self, element_type: str | None, frame: dict | None) -> bool:
        if not frame or element_type in ("RadioButton", "Tab", "NavigationBar"):
            return False
        cy = frame.get("y", 0) + frame.get("height", 0) / 2
        if cy < _SCROLL_TOP_MARGIN and self.is_on_screen(frame):
            return False
        return not self._in_scroll_band(frame)

    async def _swipe_vertical(self, upward: bool = True) -> None:
        self._bump_epoch()
        cx = int(round(self._width * 0.5 * self._scale))
        y_low = int(round(self._height * 0.28 * self._scale))
        y_high = int(round(self._height * 0.72 * self._scale))
        start_y, end_y = (y_high, y_low) if upward else (y_low, y_high)
        t0 = time.monotonic()
        try:
            await self._run_sync(
                lambda: self._driver.swipe(cx, start_y, cx, end_y, 280)
            )
        except Exception as exc:
            logger.debug("Android swipe failed: %s", exc)
        finally:
            timing.record("appium swipe", time.monotonic() - t0)

    async def scroll_into_view(
        self,
        element_type: str | None,
        label: str | None,
        test_id: str | None,
        frame: dict,
    ) -> dict | None:
        self.scroll_stuck = False
        explicit_id = test_id if test_id and test_id != label else None

        def matches(el: dict) -> bool:
            if explicit_id and el.get("test_id") == explicit_id:
                return element_type is None or el.get("type") == element_type
            return (
                (element_type is None or el.get("type") == element_type)
                and (el.get("label") or None) == (label or None)
            )

        def ready_to_tap(el: dict) -> bool:
            f = el["frame"]
            cy = f.get("y", 0) + f.get("height", 0) / 2
            if el.get("type") in ("RadioButton", "Tab", "NavigationBar"):
                return self.is_on_screen(f)
            if cy < _SCROLL_TOP_MARGIN and self.is_on_screen(f):
                return True
            return self._in_scroll_band(f)

        tree = await self.get_ui_elements(reuse=True)
        found = [el for el in tree if matches(el) and el.get("frame")]
        if found:
            best = min(found, key=lambda e: abs(e["frame"].get("y", 0) - frame.get("y", 0)))
            if ready_to_tap(best):
                return best["frame"]

        # On Android, RecyclerView/LazyColumn only materializes visible items,
        # so an off-screen target may appear only after swiping down.
        no_move = 0
        prev_sig = [(e.get("label"), (e.get("frame") or {}).get("y")) for e in tree[:15]]
        upward = frame.get("y", self._height) >= _SCROLL_TOP_MARGIN
        for _ in range(_MAX_SCROLL_SWIPES):
            await self._swipe_vertical(upward=upward)
            await asyncio.sleep(0.25)
            tree = await self.get_ui_elements(reuse=False)
            found = [el for el in tree if matches(el) and el.get("frame")]
            if found:
                best = min(found, key=lambda e: abs(e["frame"].get("y", 0) - frame.get("y", 0)))
                if ready_to_tap(best):
                    return best["frame"]
                upward = best["frame"].get("y", 0) > self._height - _SCROLL_BOTTOM_MARGIN
            cur_sig = [(e.get("label"), (e.get("frame") or {}).get("y")) for e in tree[:15]]
            if cur_sig == prev_sig:
                no_move += 1
                if found and self.is_on_screen(best["frame"]):
                    return best["frame"]
                if no_move >= 2:
                    self.scroll_stuck = True
                    return None
            else:
                no_move = 0
                prev_sig = cur_sig
        return None
