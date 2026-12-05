"""Unified device/browser controller protocol for the exploration engine.

Every platform backend — ``AXeExplorerClient`` (iOS Simulator via AXe),
``AndroidAppiumClient`` (Android Emulator / device via Appium UiAutomator2),
``AppiumExplorerClient`` (iOS XCUITest), and future Playwright (Web) —
adapts its native accessibility tree and gestures to this contract:

* Coordinates in ``frame`` and ``tap_at(x, y)`` are always **logical points
  (dp)** (~400×880 on phones), never raw physical pixels, so geometry rules
  in ``screen_id.py``, ``analyzer.py`` and ``engine.py`` stay platform-neutral.
* Element ``type`` names use the engine's canonical vocabulary (``Application``,
  ``Heading``, ``NavigationBar``, ``Button``, ``RadioButton``, ``Cell``,
  ``TextField``, ``SecureTextField``, ``Switch``, ``Link``, ``StaticText``,
  ``ScrollArea``).
* A synthetic or native ``Application`` root carries ``label == app_label``
  when the target app is in the foreground, ``""`` when a system permission
  sheet / OS dialog is on top, and the foreign package/app name when an
  action escaped into another app.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass
class TapResult:
    error: str | None = None


@runtime_checkable
class Controller(Protocol):
    """Runtime protocol satisfied by iOS, Android, and Web controllers."""

    scan_web_content: bool
    scroll_stuck: bool

    async def get_ui_elements(self, reuse: bool = False, web: bool = True) -> list[dict]: ...
    async def tap_at(self, x: int, y: int) -> TapResult: ...
    async def type_text(self, text: str) -> bool: ...
    async def erase_text(self, count: int = 1) -> bool: ...
    async def press_enter(self) -> bool: ...
    async def press_return(self) -> bool: ...
    async def go_back(self) -> bool: ...
    async def launch_app(self, bundle_id: str) -> bool: ...
    async def terminate_app(self, bundle_id: str) -> bool: ...
    async def take_screenshot(self) -> str: ...
    def is_on_screen(self, frame: dict | None) -> bool: ...
    def needs_scroll(self, element_type: str | None, frame: dict | None) -> bool: ...
    async def scroll_into_view(
        self,
        element_type: str | None,
        label: str | None,
        test_id: str | None,
        frame: dict,
    ) -> dict | None: ...
