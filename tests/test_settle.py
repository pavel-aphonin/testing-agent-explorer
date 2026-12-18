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

    # Like the AXe client: a read of this screen taken a moment ago serves
    # ``reuse=True`` until an input or a relaunch.
    scan_web_content = True
    epoch: int = 0
    last_read: tuple | None = None

    async def get_ui_elements(self, reuse: bool = False, web: bool = True) -> list[dict]:
        if reuse and self.last_read and self.last_read[0] == self.epoch:
            return list(self.last_read[1])
        self.reads += 1
        tree = self.script[min(self.reads - 1, len(self.script) - 1)]
        if self.after_tap is not None and self.tapped_at_read is not None:
            if self.reads - self.tapped_at_read >= 2:
                tree = self.after_tap
        self.last_read = (self.epoch, tree)
        return tree

    async def take_screenshot(self) -> str:
        return "<png>"

    async def tap_at(self, x, y):
        self.taps.append(y)
        self.tapped_at_read = self.reads
        self.epoch += 1

        class R:
            error = None

        return R()

    async def press_enter(self):
        return True

    async def launch_app(self, bundle_id):
        self.launches += 1
        self.epoch += 1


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


# --- screenshots nobody reads (PER-904) -----------------------------------------------------


@dataclass
class _ShotDevice(Device):
    shots: int = 0

    async def take_screenshot(self, max_dim=None) -> str:
        self.shots += 1
        return "<png>"


class _Prior:
    def __init__(self, vision_enabled: bool):
        self.vision_enabled = vision_enabled

    async def __call__(self, node):
        return {}


async def test_a_new_screen_costs_no_screenshot_when_no_one_reads_it(tmp_path, slept):
    # MC mode has no LLM priors: the screenshot of every new screen
    # (0.56 s a simctl call, 142 in Wikipedia run 6) was never used.
    device = _ShotDevice(script=[_app("A")])
    await make_engine(tmp_path, device)._capture_screen()

    assert device.shots == 0


async def test_priors_without_vision_need_no_screenshot_either(tmp_path, slept):
    device = _ShotDevice(script=[_app("A")])
    eng = ExplorationEngine(
        controller=device, app_bundle_id="com.markov.testbed", output_dir=str(tmp_path),
        mode=ExplorationMode.AI, prior_provider=_Prior(vision_enabled=False),
    )
    eng._app_label = "Testbed"
    await eng._capture_screen()

    assert device.shots == 0


async def test_priors_with_vision_still_get_the_screenshot(tmp_path, slept):
    device = _ShotDevice(script=[_app("A")])
    eng = ExplorationEngine(
        controller=device, app_bundle_id="com.markov.testbed", output_dir=str(tmp_path),
        mode=ExplorationMode.AI, prior_provider=_Prior(vision_enabled=True),
    )
    eng._app_label = "Testbed"
    node = await eng._capture_screen()

    assert device.shots == 1
    assert node.screenshot_b64 == "<png>"


async def test_reuse_capture_on_new_screen_takes_screenshot_once_not_twice(tmp_path, slept):
    device = _ShotDevice(script=[_app("A"), _app("A")])
    eng = ExplorationEngine(
        controller=device, app_bundle_id="com.markov.testbed", output_dir=str(tmp_path),
        mode=ExplorationMode.HYBRID, prior_provider=_Prior(vision_enabled=True),
    )
    eng._app_label = "Testbed"
    node = await eng._capture_screen(reuse=True)

    assert device.shots == 1
    assert node.screenshot_b64 == "<png>"


# --- reads the decision does not need (PER-904) ---------------------------------------------


async def test_the_form_result_is_the_screen_the_submit_wait_just_read(tmp_path, slept, monkeypatch):
    form = _app("Войти")
    device = Device(script=[form], after_tap=_app("Welcome"))
    eng = make_engine(tmp_path, device)
    eng.form_filler.test_data["email"] = "u@e.test"
    eng.current_screen_id = "form"

    async def no_typing(element, text):
        return None

    monkeypatch.setattr(eng, "_type_into_field", no_typing)
    field_el = ElementSnapshot(
        uid="f", element_type="TextField", kind=ElementKind.TEXT_FIELD, label="Email", test_id="email",
    )

    await eng._fill_form_happy_path([field_el], field_el)
    reads_with_result = device.reads

    other = Device(script=[form], after_tap=_app("Welcome"))
    other_eng = make_engine(tmp_path / "b", other)
    other_eng.form_filler.test_data["email"] = "u@e.test"
    monkeypatch.setattr(other_eng, "_type_into_field", no_typing)
    await other_eng._fill_and_submit([field_el])

    # A new screen is read afresh once: a reused read can be mid-push
    # (Wikipedia run 14: «Settings › Community» with 5 of its 16 actions).
    assert reads_with_result == other.reads + 1
    assert eng.current_screen_id != "form"  # the result is a screen of its own


async def test_a_relaunched_app_that_is_up_is_not_waited_for_a_full_second(slept, monkeypatch):
    from explorer import navigator

    async def fake_sleep(seconds, result=None):
        slept.append(seconds)

    monkeypatch.setattr("explorer.navigator.asyncio.sleep", fake_sleep)
    device = Device(script=[_app("Home")])

    await navigator._await_launch(device)

    assert device.reads == 2
    assert sum(slept) < 1.5  # was LAUNCH_MIN_S 1.0 + one poll 0.5
