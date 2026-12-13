"""Tests verifying all LLM/perception roles (Planner priors, SafetyGuard,
ContextIdentifier, ScreenParser, RewardCritic, Reflection) work inside
ExplorationEngine with caching and parallel execution."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path

from explorer.engine import ExplorationEngine
from explorer.modes import ExplorationMode


def _el(el_type: str, label: str, y: int) -> dict:
    return {
        "type": el_type,
        "label": label,
        "value": None,
        "test_id": label,
        "enabled": True,
        "visible": True,
        "obscured": False,
        "frame": {"x": 20, "y": y, "width": 350, "height": 44},
    }


@dataclass
class _Verdict:
    safe: bool
    categories: list[str]
    raw_response: str = ""


@dataclass
class _Ctx:
    label: str
    confidence: float


@dataclass
class _Parsed:
    elements: list[dict]
    count: int


@dataclass
class _CriticOut:
    progress: float
    advanced: bool
    reason: str


@dataclass
class _ReflOut:
    stuck: bool
    diagnosis: str
    recommendation: str


async def test_hybrid_engine_engages_safety_context_critic_and_reflection(monkeypatch, tmp_path: Path):
    async def fast_sleep(_s: float) -> None:
        return None

    monkeypatch.setattr("explorer.engine.asyncio.sleep", fast_sleep)

    tapped: list[tuple[int, int]] = []
    screen_els = [
        {"type": "Application", "label": "BankApp", "frame": {"x": 0, "y": 0, "width": 400, "height": 850}},
        _el("Heading", "Settings", 60),
        _el("Button", "Delete Account", 160),
        _el("Button", "Refresh Balance", 220),
        _el("Button", "Sync Cards", 280),
        _el("Button", "Check Limits", 340),
    ]

    class _Ctrl:
        scan_web_content = False
        scroll_stuck = False

        async def get_ui_elements(self, reuse: bool = False, web: bool = True):
            return screen_els

        async def take_screenshot(self) -> str:
            return ""

        async def tap_at(self, x: int, y: int):
            from explorer.controller import TapResult
            tapped.append((x, y))
            return TapResult()

    safety_calls: list[str] = []
    context_calls = 0
    critic_calls = 0
    reflection_calls = 0

    class _Safety:
        async def check(self, action_description: str, screen_context: str = ""):
            safety_calls.append(action_description)
            if "Delete Account" in action_description:
                return _Verdict(safe=False, categories=["S1"])
            return _Verdict(safe=True, categories=[])

    class _Context:
        async def classify(self, text: str, timeout: float = 5.0):
            nonlocal context_calls
            context_calls += 1
            return _Ctx(label="account_settings", confidence=0.94)

    class _Critic:
        async def score(self, goal_text: str, action_description: str, before_screen: str, after_screen: str):
            nonlocal critic_calls
            critic_calls += 1
            return _CriticOut(progress=0.7, advanced=("Refresh" in action_description), reason="refreshed")

    class _Reflection:
        async def review(self, goal_text: str, history: list[str]):
            nonlocal reflection_calls
            reflection_calls += 1
            return _ReflOut(stuck=True, diagnosis="self-loops on Settings", recommendation="Try another tab")

    async def fake_priors(node):
        return {f"tap|{el.label}|{el.test_id}": 0.9 if "Delete" in (el.label or "") else 0.3 for el in node.interactive_elements}

    events: list[dict] = []
    eng = ExplorationEngine(
        controller=_Ctrl(),
        app_bundle_id="org.bank",
        output_dir=str(tmp_path),
        mode=ExplorationMode.HYBRID,
        max_steps=4,
        prior_provider=fake_priors,
        event_callback=events.append,
        agents={
            "safety": _Safety(),
            "context": _Context(),
            "reward_critic": _Critic(),
            "reflection": _Reflection(),
        },
    )

    graph = await eng.run()

    # ContextIdentifier ran once on the new screen (cached thereafter)
    assert context_calls == 1
    # SafetyGuard blocked "Delete Account" BEFORE controller.tap_at was ever called on y=160..204
    assert any("Delete Account" in c for c in safety_calls)
    assert not any(155 <= y <= 205 for _, y in tapped)
    assert any("blocked_by_safety:S1" == e.notes for e in graph.edges)
    # RewardCritic & Reflection both engaged on self-loops / stuck threshold
    assert critic_calls >= 1
    assert reflection_calls == 1
    assert any("[SafetyGuard]" in (ev.get("message") or "") for ev in events)
    assert any("[Reflection]" in (ev.get("message") or "") for ev in events)


async def test_screen_parser_synthesizes_actions_on_canvas_screen(monkeypatch, tmp_path: Path):
    async def fast_sleep(_s: float) -> None:
        return None

    monkeypatch.setattr("explorer.engine.asyncio.sleep", fast_sleep)

    canvas_only = [
        {"type": "Application", "label": "CanvasGame", "frame": {"x": 0, "y": 0, "width": 400, "height": 800}},
    ]
    tapped: list[tuple[int, int]] = []

    class _CanvasCtrl:
        _width = 400
        _height = 800
        scan_web_content = False
        scroll_stuck = False

        async def get_ui_elements(self, reuse: bool = False, web: bool = True):
            return canvas_only

        async def take_screenshot(self) -> str:
            return base64.b64encode(b"fakepng").decode()

        async def tap_at(self, x: int, y: int):
            from explorer.controller import TapResult
            tapped.append((x, y))
            return TapResult()

    class _Parser:
        async def parse(self, png: bytes, timeout: float = 5.0):
            return _Parsed(
                elements=[{"bbox": [0.25, 0.50, 0.75, 0.60], "confidence": 0.91}],
                count=1,
            )

    eng = ExplorationEngine(
        controller=_CanvasCtrl(),
        app_bundle_id="org.canvas",
        output_dir=str(tmp_path),
        mode=ExplorationMode.HYBRID,
        max_steps=1,
        agents={"screen_parser": _Parser()},
    )
    graph = await eng.run()
    node = next(iter(graph.nodes.values()))
    assert len(node.interactive_elements) == 1
    assert node.interactive_elements[0].label == "canvas_region_1"
    assert tapped == [(200, 440)]


async def test_slow_priors_and_benign_safety_do_not_block_step_loop(monkeypatch, tmp_path: Path):
    import asyncio
    import time

    real_sleep = asyncio.sleep

    async def fast_engine_sleep(_s: float) -> None:
        return None

    monkeypatch.setattr("explorer.engine.asyncio.sleep", fast_engine_sleep)

    tapped: list[tuple[int, int]] = []
    screen_els = [
        {"type": "Application", "label": "FastApp", "frame": {"x": 0, "y": 0, "width": 400, "height": 850}},
        _el("Button", "Delete Account", 160),
        _el("Button", "Open Schedule", 220),
    ]

    class _Ctrl:
        scan_web_content = False
        scroll_stuck = False

        async def get_ui_elements(self, reuse: bool = False, web: bool = True):
            return screen_els

        async def take_screenshot(self) -> str:
            return ""

        async def tap_at(self, x: int, y: int):
            from explorer.controller import TapResult
            tapped.append((x, y))
            return TapResult()

    class _SlowSafety:
        async def check(self, action_description: str, screen_context: str = ""):
            if "Delete Account" in action_description:
                await real_sleep(0.05)
                return _Verdict(safe=False, categories=["S1"])
            await real_sleep(0.35)
            return _Verdict(safe=True, categories=[])

    async def slow_priors(node):
        await real_sleep(0.35)
        return {f"tap|{el.label}|{el.test_id}|20,{int(el.frame['y'])}": 0.8 for el in node.interactive_elements}

    eng = ExplorationEngine(
        controller=_Ctrl(),
        app_bundle_id="org.fast",
        output_dir=str(tmp_path),
        mode=ExplorationMode.HYBRID,
        max_steps=2,
        prior_provider=slow_priors,
        agents={"safety": _SlowSafety()},
    )
    t0 = time.monotonic()
    graph = await eng.run()
    elapsed = time.monotonic() - t0
    # Risky "Delete Account" was still synchronously blocked before tap_at:
    assert not any(155 <= y <= 205 for _, y in tapped)
    assert any("blocked_by_safety:S1" == e.notes for e in graph.edges)
    # Benign "Open Schedule" was tapped without waiting serially for priors + safety:
    assert any(215 <= y <= 265 for _, y in tapped)
    assert elapsed < 0.65


async def test_full_ai_mode_uses_per_step_planner_reasoning_and_all_roles(monkeypatch, tmp_path: Path):
    async def fast_sleep(_s: float) -> None:
        return None

    monkeypatch.setattr("explorer.engine.asyncio.sleep", fast_sleep)

    tapped: list[tuple[int, int]] = []
    screen_els = [
        {"type": "Application", "label": "DemoApp", "frame": {"x": 0, "y": 0, "width": 400, "height": 850}},
        _el("Button", "Tab One", 160),
        _el("Button", "Tab Two", 220),
        _el("Button", "", 280),
    ]

    class _Ctrl:
        scan_web_content = False
        scroll_stuck = False

        async def get_ui_elements(self, reuse: bool = False, web: bool = True):
            return screen_els

        async def take_screenshot(self) -> str:
            return base64.b64encode(b"pngbytes").decode()

        async def tap_at(self, x: int, y: int):
            from explorer.controller import TapResult
            tapped.append((x, y))
            return TapResult()

    planner_calls = 0
    memory_calls = 0
    perceiver_calls = 0
    verifier_calls = 0

    class _Planner:
        async def choose_unexplored(self, screen_name, screen_context, candidates_lines, recent_history):
            nonlocal planner_calls
            planner_calls += 1
            # Prefer second candidate ("Tab Two") first
            return (1 if len(candidates_lines) > 1 else 0), "Переходим во вторую вкладку для проверки раздела."

    class _Memory:
        async def embed(self, text: str, *, timeout: float = 5.0):
            nonlocal memory_calls
            memory_calls += 1
            return [0.1, 0.2, 0.3]

    class _Perceiver:
        async def compare(self, before_png: bytes, after_png: bytes, *, timeout: float = 5.0):
            nonlocal perceiver_calls
            perceiver_calls += 1
            return type("Sim", (), {"similarity": 0.99, "changed": False})()

    class _Verifier:
        async def verify(self, action_description: str, screen_context: str = ""):
            nonlocal verifier_calls
            verifier_calls += 1
            return type("Ver", (), {"verified": True, "confidence": 0.9, "reason": "ok"})()

    class _VisionPriorStub:
        vision_enabled = True

        async def __call__(self, node):
            return {}

    events: list[dict] = []
    eng = ExplorationEngine(
        controller=_Ctrl(),
        app_bundle_id="org.demo",
        output_dir=str(tmp_path),
        mode=ExplorationMode.AI,
        max_steps=3,
        prior_provider=_VisionPriorStub(),
        event_callback=events.append,
        agents={
            "planner": _Planner(),
            "memory": _Memory(),
            "dynamic_perceiver": _Perceiver(),
            "grounding_verifier": _Verifier(),
        },
    )
    await eng.run()
    assert planner_calls >= 1
    assert memory_calls == 1
    assert perceiver_calls >= 1
    assert verifier_calls >= 1
    # First tap picked "Tab Two" (y=220..264) as chosen by PlannerAgent:
    assert 215 <= tapped[0][1] <= 265
    edge_events = [e for e in events if e.get("type") == "edge_discovered"]
    assert edge_events and edge_events[0].get("llm_reasoning")
    screen_events = [e for e in events if e.get("type") == "screen_discovered"]
    assert screen_events and screen_events[0].get("screenshot_b64")


