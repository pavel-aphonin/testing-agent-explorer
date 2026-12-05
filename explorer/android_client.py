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
        label = text or desc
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
            mapped = "SecureTextField" if password else "TextField"
            value = text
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

    return elements, width_dp, height_dp, eff_scale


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

    def _bump_epoch(self) -> None:
        self._epoch += 1
        self._last_read = None

    def _run_sync(self, fn):
        return asyncio.get_running_loop().run_in_executor(None, fn)

    async def connect(
        self,
        udid: str = "",
        bundle_id: str | None = None,
        platform_version: str | None = None,
    ) -> None:
        """Open an Appium UiAutomator2 session against ``udid`` (e.g. ``emulator-5554``)."""
        from appium import webdriver
        from appium.options.android import UiAutomator2Options

        if bundle_id:
            self._app_package = bundle_id
        self._udid = udid

        options = UiAutomator2Options()
        options.platform_name = "Android"
        options.automation_name = "UiAutomator2"
        if udid and udid != "BOOTED":
            options.udid = udid
            options.device_name = udid
        else:
            options.device_name = "Android Emulator"
        if platform_version:
            options.platform_version = platform_version
        if self._app_package:
            options.app_package = self._app_package
        options.no_reset = True
        options.set_capability("appium:newCommandTimeout", 300)
        options.set_capability("appium:uiautomator2ServerInstallTimeout", 60000)
        options.set_capability("appium:uiautomator2ServerLaunchTimeout", 60000)
        options.set_capability("appium:waitForIdleTimeout", 200)

        t0 = time.monotonic()
        self._driver = await self._run_sync(
            lambda: webdriver.Remote(self.appium_url, options=options)
        )
        timing.record("appium start_session", time.monotonic() - t0)

        try:
            caps = self._driver.capabilities or {}
            density = caps.get("pixelRatio") or (
                float(caps["displayDensity"]) / 160.0 if caps.get("displayDensity") else None
            )
            if density and float(density) > 0:
                self._scale = float(density)
            size = await self._run_sync(lambda: self._driver.get_window_size())
            if size and size.get("width") and size.get("height"):
                self._width = max(1, round(size["width"] / self._scale))
                self._height = max(1, round(size["height"] / self._scale))
        except Exception as exc:
            logger.debug("Could not read Android display density/window size: %s", exc)

    async def start_session(
        self, bundle_id: str, udid: str, platform_version: str | None = None
    ) -> None:
        await self.connect(udid=udid, bundle_id=bundle_id, platform_version=platform_version)

    async def disconnect(self) -> None:
        if self._driver is not None:
            drv, self._driver = self._driver, None
            try:
                await self._run_sync(drv.quit)
            except Exception as exc:
                logger.debug("Appium quit error: %s", exc)

    async def stop_session(self) -> None:
        await self.disconnect()

    async def get_ui_elements(self, reuse: bool = False, web: bool = True) -> list[dict]:
        last = self._last_read
        if reuse and last and last[0] == self._epoch and time.monotonic() - last[1] < TREE_REUSE_S:
            return list(last[2])
        if self._driver is None:
            return []
        epoch = self._epoch
        t0 = time.monotonic()
        try:
            xml_str = await asyncio.wait_for(
                self._run_sync(lambda: self._driver.page_source), timeout=5.0
            )
        except Exception as exc:
            logger.warning("Android page_source failed: %s", exc)
            return []
        finally:
            timing.record("appium page_source", time.monotonic() - t0)

        elements, w_dp, h_dp, eff_scale = parse_uiautomator_xml(
            xml_str, target_package=self._app_package, scale=self._scale
        )
        self._width, self._height, self._scale = w_dp, h_dp, eff_scale
        self._last_read = (epoch, time.monotonic(), elements)
        return elements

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
        target = None
        for el in await self.get_ui_elements(reuse=True):
            if el.get("type") not in ("TextField", "SecureTextField"):
                continue
            if (test_id and el.get("test_id") == test_id) or (label and el.get("label") == label):
                target = el
                break
        if target and target.get("frame"):
            f = target["frame"]
            await self.tap_at(int(f["x"] + f["width"] / 2), int(f["y"] + f["height"] / 2))
            await self.wait_for_keyboard(1500)
        await self.erase_text()
        ok = await self.type_text(text)
        try:
            if await self._run_sync(lambda: self._driver.is_keyboard_shown()):
                await self._run_sync(lambda: self._driver.hide_keyboard())
                self._bump_epoch()
        except Exception:
            pass
        return ok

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

    async def take_screenshot(self) -> str:
        if self._driver is None:
            return ""
        t0 = time.monotonic()
        try:
            return await self._run_sync(self._driver.get_screenshot_as_base64)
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
        return 0 <= cx <= self._width and _SCROLL_TOP_MARGIN <= cy <= self._height - _SCROLL_BOTTOM_MARGIN

    def needs_scroll(self, element_type: str | None, frame: dict | None) -> bool:
        if not frame or element_type in ("RadioButton", "Tab", "NavigationBar"):
            return False
        return not self.is_on_screen(frame)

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

        tree = await self.get_ui_elements(reuse=True)
        found = [el for el in tree if matches(el) and el.get("frame")]
        if found:
            best = min(found, key=lambda e: abs(e["frame"].get("y", 0) - frame.get("y", 0)))
            if self.is_on_screen(best["frame"]):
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
                if self.is_on_screen(best["frame"]):
                    return best["frame"]
                upward = best["frame"].get("y", 0) > self._height - _SCROLL_BOTTOM_MARGIN
            cur_sig = [(e.get("label"), (e.get("frame") or {}).get("y")) for e in tree[:15]]
            if cur_sig == prev_sig:
                no_move += 1
                if no_move >= 2:
                    self.scroll_stuck = True
                    return None
            else:
                no_move = 0
                prev_sig = cur_sig
        return None
