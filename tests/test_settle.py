"""Settle-polling instead of fixed waits (PER-904).

A fake tree source stands in for the device: the tests count what the
engine reads and how long it sleeps, so a fixed 1.5 s wait fails them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from explorer import engine as engine_mod
from explorer.engine import ExplorationEngine
from explorer.models import ElementKind, ElementSnapshot
from explorer.modes import ExplorationMode
from explorer.screen_id import native_fingerprint


def _app(*buttons: str) -> list[dict]:
    root = {"type": "Application", "label": "Testbed", "value": None, "identifier": "",
            "enabled": True, "frame": {}, "children": []}
    return [root, *({"type": "Button", "label": b, "value": None, "identifier": b,
                     "enabled": True, "frame": {"x": 10, "y": 100 + 60 * i, "width": 100, "height": 40},
                     "children": []} for i, b in enumerate(buttons))]


@dataclass
class Device:
    """Serves a script of trees, one per read; the last one repeats."""

    script: list[list[dict]]
    reads: int = 0
    launches: int = 0
    taps: list[int] = field(default_factory=list)
    # The tree changes after the n-th read following a tap (None: not at all).
    after_tap: list[dict] | None = None
    tapped_at_read: int | None = None

    async def get_ui_elements(self) -> list[dict]:
        self.reads += 1
        if self.after_tap is not None and self.tapped_at_read is not None:
            if self.reads - self.tapped_at_read >= 2:
                return self.after_tap
        return self.script[min(self.reads - 1, len(self.script) - 1)]

    async def take_screenshot(self) -> str:
        return "<png>"

    async def tap_at(self, x, y):
        self.taps.append(y)
        self.tapped_at_read = self.reads

        class R:
            error = None

        return R()

    async def press_enter(self):
        return True

    async def launch_app(self, bundle_id):
        self.launches += 1


@pytest.fixture
def slept(monkeypatch):
    log: list[float] = []

    async def fake_sleep(seconds, result=None):
        log.append(seconds)
        return result

    monkeypatch.setattr("explorer.engine.asyncio.sleep", fake_sleep)
    return log


def make_engine(tmp_path, device) -> ExplorationEngine:
    eng = ExplorationEngine(
        controller=device, app_bundle_id="com.markov.testbed",
        output_dir=str(tmp_path), mode=ExplorationMode.MC,
    )
    eng._app_label = "Testbed"
    return eng


# --- _await_stable ---------------------------------------------------------------------


async def test_a_screen_that_holds_is_settled_after_two_reads(tmp_path, slept):
    device = Device(script=[_app("A")])
    await make_engine(tmp_path, device)._await_stable()

    assert device.reads == 2
    assert sum(slept) < engine_mod.SETTLE_DELAY  # the old fixed wait was 1.5 s


async def test_a_screen_still_changing_is_polled_until_it_holds(tmp_path, slept):
    device = Device(script=[_app("A"), _app("B"), _app("C"), _app("C")])
    await make_engine(tmp_path, device)._await_stable(max_s=10)

    assert device.reads == 4


async def test_a_screen_that_never_holds_is_given_up_on(tmp_path, slept):
    script = [_app(str(i)) for i in range(50)]
    device = Device(script=script)
    await make_engine(tmp_path, device)._await_stable(max_s=1.5)

    assert device.reads <= round(1.5 / engine_mod.STABLE_POLL_S) + 1


async def test_an_unchanged_screen_is_waited_on_while_a_change_is_expected(tmp_path, slept):
    # After a submit tap the app has not moved yet: two equal reads are no answer.
    before = native_fingerprint(_app("Form"))
    device = Device(script=[_app("Form")])
    await make_engine(tmp_path, device)._await_stable(max_s=1.5, before_fp=before)

    assert device.reads >= 4  # kept looking until the limit


async def test_a_change_is_accepted_once_it_holds(tmp_path, slept):
    before = native_fingerprint(_app("Form"))
    device = Device(script=[_app("Form"), _app("Form"), _app("Done"), _app("Done")])
    await make_engine(tmp_path, device)._await_stable(max_s=5, before_fp=before)

    assert device.reads == 4


# --- the fixed waits it replaces -----------------------------------------------------------


async def test_filling_a_field_no_longer_waits_two_fixed_seconds(tmp_path, slept, monkeypatch):
    device = Device(script=[_app("A")])
    eng = make_engine(tmp_path, device)
    field_el = ElementSnapshot(
        uid="f", element_type="TextField", kind=ElementKind.TEXT_FIELD, label="Email", test_id="email",
    )

    async def no_typing(element, text):
        return None

    monkeypatch.setattr(eng, "_type_into_field", no_typing)
    monkeypatch.setattr(eng.form_filler, "get_next_variant", lambda el: ("x@y.z", "valid"))
    eng.current_screen_id = "start"

    await eng._fill_single_field(field_el)

    assert sum(slept) < 1.5  # was 0.5 + 1.5 = 2.0 s of sleeping
    assert device.reads <= 3  # the settle's last read is the capture


async def test_returning_to_the_app_does_not_wait_a_fixed_1_5_s(tmp_path, slept):
    settings = [{"type": "Application", "label": "Settings", "value": None, "identifier": "",
                 "enabled": True, "frame": {}, "children": []}]
    device = Device(script=[settings, _app("A")])
    eng = make_engine(tmp_path, device)

    node = await eng._capture_screen()

    assert device.launches == 1
    assert node.app_label == "Testbed"
    assert sum(slept) < engine_mod.SETTLE_DELAY


async def test_submit_waits_for_the_navigation_not_two_fixed_seconds(tmp_path, slept, monkeypatch):
    form = _app("Войти")
    done = _app("Welcome")
    device = Device(script=[form], after_tap=done)
    eng = make_engine(tmp_path, device)
    monkeypatch.setattr(eng, "_type_into_field", lambda *a, **k: _noop())

    await eng._fill_and_submit([])

    assert device.taps, "the submit button was tapped"
    # The screen moved on after the tap and the wait ended once it held.
    last = native_fingerprint(await device.get_ui_elements())
    assert last == native_fingerprint(done)
    assert sum(slept) < 2.0


async def _noop():
    return None
