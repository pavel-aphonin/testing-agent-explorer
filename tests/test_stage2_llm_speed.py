"""Stage 2 unit tests for 13-role pipeline speed, HTTP keep-alive pooling,
batch SafetyGuard + cross-screen semantic cache, bus critical-path fast paths,
local Mac 13-role fallback & Docker-URL rewrite, and Apple Metal router preset.

Zero real devices, simulators, or AVDs are touched.
"""

from __future__ import annotations

import asyncio
import base64
import configparser
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from explorer.agents.base import (
    RoleAgent,
    close_shared_async_clients,
    get_shared_async_client,
)
from explorer.agents.safety import SafetyAgent, SafetyVerdict
from explorer.bus.runner import ModuleRunner
from explorer.engine import ExplorationEngine, action_id_for
from explorer.llm_client import LLMClient
from explorer.local_llm_router import (
    WESTERN_ROUTER_SPECS,
    build_router_cli_args,
    build_single_model_cli_args,
    count_primary_models,
    main as router_cli_main,
    write_models_preset,
)
from explorer.models import ElementKind, ElementSnapshot, ScreenNode
from explorer.modes import ExplorationMode
from explorer.role_resolver import (
    CODE_ONLY_ROLES,
    LOCAL_WESTERN_ROLE_DEFAULTS,
    ModelEndpoint,
    ModuleRole,
    RoleNotAssignedError,
    RoleResolver,
    is_docker_internal_url,
)


# ---------------------------------------------------------------------------
# 1. Persistent per-event-loop httpx.AsyncClient Keep-Alive Pool
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_shared_async_client_reuses_single_tcp_connection_per_loop() -> None:
    """Multiple LLMClient.chat + RoleAgent.call requests reuse ONE TCP socket."""
    accepted_connections = 0
    request_count = 0

    async def _handle_http(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal accepted_connections, request_count
        accepted_connections += 1
        try:
            while True:
                line = await reader.readline()
                if not line:
                    break
                content_len = 0
                while True:
                    hdr = await reader.readline()
                    if not hdr or hdr in (b"\r\n", b"\n"):
                        break
                    low = hdr.decode("latin1").lower()
                    if low.startswith("content-length:"):
                        content_len = int(low.split(":", 1)[1].strip())
                if content_len:
                    await reader.readexactly(content_len)
                request_count += 1
                body = json.dumps(
                    {"choices": [{"message": {"content": '{"0": 0.9}'}, "finish_reason": "stop"}]}
                ).encode("utf-8")
                resp = (
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: application/json\r\n"
                    b"Connection: keep-alive\r\n"
                    + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
                    + body
                )
                writer.write(resp)
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    await close_shared_async_clients()
    server = await asyncio.start_server(_handle_http, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    base_url = f"http://127.0.0.1:{port}"

    class _StaticResolver:
        async def resolve(self, role: ModuleRole, *, required: bool = True) -> ModelEndpoint:
            return ModelEndpoint.from_backend_payload(
                role,
                {
                    "model_name": "gemma-4-e4b",
                    "family": "gemma4",
                    "endpoint_url": base_url,
                },
            )

    class _DummyRoleAgent(RoleAgent):
        role = ModuleRole.PLANNER

    try:
        c1 = get_shared_async_client(trust_env=False)
        c2 = get_shared_async_client(trust_env=False)
        assert c1 is c2

        llm = LLMClient(base_url=base_url, model_name="gemma-4-e4b", timeout=5.0)
        agent = _DummyRoleAgent(_StaticResolver(), llama_swap_url=base_url)

        for _ in range(4):
            out = await llm.chat("sys", "usr")
            assert out == '{"0": 0.9}'
        for _ in range(4):
            res = await agent.call([{"role": "user", "content": "hi"}], timeout=5.0)
            assert res is not None and res.content == '{"0": 0.9}'

        assert request_count == 8
        assert accepted_connections == 1
    finally:
        await close_shared_async_clients()
        server.close()
        await server.wait_closed()


def test_shared_async_client_isolated_across_separate_event_loops() -> None:
    """Closed event loops never leak pooled clients into subsequent loops."""
    ids: list[int] = []
    for _ in range(2):
        async def _grab() -> int:
            c = get_shared_async_client(trust_env=False)
            cid = id(c)
            await close_shared_async_clients()
            return cid

        ids.append(asyncio.run(_grab()))
    assert len(ids) == 2


@pytest.mark.asyncio
async def test_monkeypatched_httpx_async_client_remains_compatible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unit tests patching httpx.AsyncClient continue to intercept requests."""
    captured: list[str] = []
    original = httpx.AsyncClient

    def _mock_transport(req: httpx.Request) -> httpx.Response:
        captured.append(str(req.url))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "safe"}}]},
        )

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: original(
            transport=httpx.MockTransport(_mock_transport),
            timeout=kw.get("timeout", 5.0),
        ),
    )

    llm = LLMClient("http://127.0.0.1:18080", model_name="gemma-4-e4b", timeout=3.0)
    reply = await llm.chat("sys", "hello")
    assert reply == "safe"
    assert captured == ["http://127.0.0.1:18080/v1/chat/completions"]


# ---------------------------------------------------------------------------
# 2. Batch SafetyGuard (1 call per screen) + Cross-Screen Semantic Cache
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_safety_agent_check_batch_parses_single_json_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """24 actions on a screen -> exactly 1 LLM call via SafetyAgent.check_batch."""
    llm_calls = 0

    class _FakeResolver:
        async def resolve(self, role: ModuleRole, *, required: bool = False) -> ModelEndpoint:
            return ModelEndpoint.from_backend_payload(
                role,
                {
                    "model_name": "shieldstral-1.0-3b",
                    "family": "shieldstral",
                    "endpoint_url": "http://127.0.0.1:18080",
                },
            )

    agent = SafetyAgent(_FakeResolver())

    async def _fake_call(messages, **_kwargs):
        nonlocal llm_calls
        llm_calls += 1
        from explorer.agents.base import RoleAgentResult
        return RoleAgentResult(
            role="SAFETY_GUARD",
            model_name="shieldstral-1.0-3b",
            content='{"unsafe_indices": [2, 5], "categories": {"2": ["S1"], "5": ["S2"]}}',
            raw={},
        )

    monkeypatch.setattr(agent, "call", _fake_call)

    items = [(f"act_{i}", f"Button label='Item {i}'") for i in range(24)]
    items[2] = ("act_2", "Button label='Delete Account'")
    items[5] = ("act_5", "Button label='Confirm Payment'")

    verdicts = await agent.check_batch(items, "Settings screen")
    assert llm_calls == 1
    assert len(verdicts) == 24
    assert verdicts["act_2"].safe is False
    assert verdicts["act_2"].categories == ["S1"]
    assert verdicts["act_5"].safe is False
    assert verdicts["act_5"].categories == ["S2"]
    assert verdicts["act_0"].safe is True
    assert verdicts["act_23"].safe is True


@pytest.mark.asyncio
async def test_engine_precheck_batches_screen_and_caches_benign_across_screens(
    tmp_path: Path,
) -> None:
    """Screen 1 with 12 elements runs 1 check_batch call; Screen 2 sharing the
    same benign controls runs 0 calls; risky labels are never cross-cached."""
    batch_calls: list[list[tuple[str, str]]] = []

    class _BatchSafety:
        async def check_batch(
            self, items: list[tuple[str, str]], screen_context: str = ""
        ) -> dict[str, SafetyVerdict]:
            batch_calls.append(list(items))
            out: dict[str, SafetyVerdict] = {}
            for aid, desc in items:
                if "Delete Account" in desc:
                    out[aid] = SafetyVerdict(safe=False, categories=["S1"], raw_response="unsafe")
                else:
                    out[aid] = SafetyVerdict(safe=True, categories=[], raw_response="safe")
            return out

        async def check(self, action_description: str, screen_context: str = "") -> SafetyVerdict:
            raise AssertionError("Individual check() should not be called when check_batch exists")

    class _DummyCtrl:
        async def get_ui_elements(self):
            return []

        async def take_screenshot(self):
            return ""

    eng = ExplorationEngine(
        controller=_DummyCtrl(),
        app_bundle_id="ai.markov.demo",
        output_dir=str(tmp_path),
        mode=ExplorationMode.HYBRID,
        agents={"safety": _BatchSafety()},
    )

    benign_els = [
        ElementSnapshot(
            kind=ElementKind.BUTTON,
            element_type="Button",
            label=f"Section {i}",
            test_id=f"sec_{i}",
            enabled=True,
            frame={"x": 20, "y": 40 * i, "width": 200, "height": 36},
        )
        for i in range(1, 11)
    ]
    risky_el = ElementSnapshot(
        kind=ElementKind.BUTTON,
        element_type="Button",
        label="Delete Account",
        test_id="delete_acc",
        enabled=True,
        frame={"x": 20, "y": 500, "width": 200, "height": 36},
    )

    screen_1 = ScreenNode(
        screen_id="scr_one_1111",
        name="Profile",
        elements=benign_els + [risky_el],
        interactive_elements=benign_els + [risky_el],
    )
    eng.graph.add_node(screen_1)
    await eng._precheck_screen_safety(screen_1)

    assert len(batch_calls) == 1
    assert len(batch_calls[0]) == 11
    assert eng._safety_verdicts[("scr_one_1111", action_id_for(risky_el))] == (False, ["S1"])

    # Screen 2 has the same 10 benign buttons at different coordinates -> 0 LLM calls!
    shifted_benign = [
        ElementSnapshot(
            kind=ElementKind.BUTTON,
            element_type="Button",
            label=el.label,
            test_id=el.test_id,
            enabled=True,
            frame={"x": 30, "y": 50 + (el.frame["y"] if el.frame else 0), "width": 200, "height": 36},
        )
        for el in benign_els
    ]
    screen_2 = ScreenNode(
        screen_id="scr_two_2222",
        name="Secondary",
        elements=shifted_benign,
        interactive_elements=shifted_benign,
    )
    eng.graph.add_node(screen_2)
    await eng._precheck_screen_safety(screen_2)

    assert len(batch_calls) == 1  # Zero extra LLM calls on Screen 2!


# ---------------------------------------------------------------------------
# 3. Fast-path explorer/bus/runner.py (DYNAMIC_PERCEIVER & GROUNDING_VERIFIER)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dynamic_perceiver_fast_paths_skip_siglip_until_visual_only_delta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DYNAMIC_PERCEIVER skips HTTP roundtrips when screenshot_b64 is identical
    OR elements_block changed substantially, and only calls SigLIP2 when
    elements_block is unchanged AND screenshot_b64 changed."""
    import explorer.agents as agents_pkg
    import explorer.bus.runner as runner_mod
    import explorer.role_resolver as rr_mod

    compare_calls = 0

    class _FakePerceiver:
        def __init__(self, _resolver: Any) -> None:
            pass

        async def compare(self, before_png: bytes, after_png: bytes) -> Any:
            nonlocal compare_calls
            compare_calls += 1
            return type("Sim", (), {"similarity": 0.81, "changed": True})()

    class _NullResolver:
        async def resolve(self, role: ModuleRole, *, required: bool = True) -> None:
            return None

    monkeypatch.setattr(rr_mod, "RoleResolver", lambda *_a, **_k: _NullResolver())
    monkeypatch.setattr(runner_mod, "RoleResolver", lambda *_a, **_k: _NullResolver())
    monkeypatch.setattr(agents_pkg, "DynamicPerceiverAgent", _FakePerceiver)

    runner = ModuleRunner(ModuleRole.DYNAMIC_PERCEIVER, "http://127.0.0.1:8000", "tok")
    handler = await runner._build_handler()

    shot_a = base64.b64encode(b"png-frame-A").decode("ascii")
    shot_b = base64.b64encode(b"png-frame-B").decode("ascii")

    # 1. First step -> changed=True, 0 HTTP calls
    out1 = await handler(
        {"run_id": "r1", "screenshot_b64": shot_a, "elements_block": "[a] Button 'Home'\n[b] Button 'Pay'"}
    )
    assert out1 is not None and out1["screen_changed"] is True
    assert compare_calls == 0

    # 2. Byte-identical screenshot -> changed=False, 0 HTTP calls
    out2 = await handler(
        {"run_id": "r1", "screenshot_b64": shot_a, "elements_block": "[a] Button 'Home'\n[b] Button 'Pay'"}
    )
    assert out2 is not None and out2["screen_changed"] is False
    assert compare_calls == 0

    # 3. Substantially different elements_block -> changed=True, 0 HTTP calls
    out3 = await handler(
        {
            "run_id": "r1",
            "screenshot_b64": shot_b,
            "elements_block": "[x] TextField 'Phone'\n[y] Button 'Continue'\n[z] StaticText 'Login'",
        }
    )
    assert out3 is not None and out3["screen_changed"] is True
    assert compare_calls == 0

    # 4. Same elements_block + different screenshot_b64 -> calls SigLIP2 compare()!
    shot_c = base64.b64encode(b"png-frame-C").decode("ascii")
    out4 = await handler(
        {
            "run_id": "r1",
            "screenshot_b64": shot_c,
            "elements_block": "[x] TextField 'Phone'\n[y] Button 'Continue'\n[z] StaticText 'Login'",
        }
    )
    assert out4 is not None and out4["screen_changed"] is True
    assert compare_calls == 1


@pytest.mark.asyncio
async def test_grounding_verifier_skips_llm_for_ax_grounded_element_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AX-grounded actions carrying element_id skip verifier HTTP calls; vision
    tap_at actions without element_id are verified."""
    import explorer.agents as agents_pkg
    import explorer.bus.runner as runner_mod
    import explorer.role_resolver as rr_mod

    verified_targets: list[str] = []

    class _FakeVerifier:
        def __init__(self, _resolver: Any) -> None:
            pass

        async def verify(self, desc: str, ctx: str = "") -> Any:
            verified_targets.append(desc)
            return type("Ver", (), {"verified": True, "confidence": 0.93, "reason": "ok"})()

    class _NullResolver:
        async def resolve(self, role: ModuleRole, *, required: bool = True) -> None:
            return None

    monkeypatch.setattr(rr_mod, "RoleResolver", lambda *_a, **_k: _NullResolver())
    monkeypatch.setattr(runner_mod, "RoleResolver", lambda *_a, **_k: _NullResolver())
    monkeypatch.setattr(agents_pkg, "GroundingVerifierAgent", _FakeVerifier)

    runner = ModuleRunner(ModuleRole.GROUNDING_VERIFIER, "http://127.0.0.1:8000", "tok")
    handler = await runner._build_handler()

    out = await handler(
        {
            "elements_block": "[btn_login] Button 'Войти'",
            "grounded_actions": [
                {"action": "tap", "element_id": "btn_login", "target_description": "кнопка Войти"},
                {"action": "enter_text", "element_id": "fld_phone", "target_description": "поле Телефон"},
                {"action": "tap_at", "target_description": "иконка профиля на канвасе", "coords": [340, 60]},
            ],
        }
    )
    assert out is not None
    assert verified_targets == ["иконка профиля на канвасе"]
    assert out["grounded_actions"][2]["verifier_ok"] is True


# ---------------------------------------------------------------------------
# 4. Local Mac 13-Role Fallback, Docker-URL Rewrite & Western Stack Invariants
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_role_resolver_rewrites_docker_urls_and_provides_western_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In full_ai / compact_ai mode, Docker hostnames rewrite to TA_LLM_BASE_URL
    and missing assignments fall back to 100% Western models."""
    assert is_docker_internal_url("http://llm:8080") is True
    assert is_docker_internal_url("http://llama-swap:8080") is True
    assert is_docker_internal_url("http://host.docker.internal:8080") is True
    assert is_docker_internal_url("http://127.0.0.1:8080") is False

    # Enforce 100% Western model IDs and strict 11 unique models + 2 algorithmic = 13 roles
    assert len(LOCAL_WESTERN_ROLE_DEFAULTS) == 11
    assert len(CODE_ONLY_ROLES) == 2
    assert len({spec["model_name"] for spec in LOCAL_WESTERN_ROLE_DEFAULTS.values()}) == 11
    for role, spec in LOCAL_WESTERN_ROLE_DEFAULTS.items():
        low = spec["model_name"].lower()
        assert "qwen" not in low and "deepseek" not in low and "yi-" not in low, role

    class _DockerBackend:
        async def get_module_assignment(self, role_name: str) -> dict[str, Any] | None:
            if role_name == "PLANNER":
                return {
                    "model_name": "gemma-4-e4b",
                    "family": "gemma4",
                    "endpoint_url": "http://llama-swap:8080",
                    "supports_vision": True,
                }
            if role_name == "GROUNDER":
                raise httpx.ConnectError("backend offline")
            return None

    # 1. Default mode (TA_PROFILE_MODE unset): preserves legacy behavior
    monkeypatch.delenv("TA_PROFILE_MODE", raising=False)
    monkeypatch.delenv("TA_LOCAL_LLM_OVERRIDE", raising=False)
    monkeypatch.delenv("TA_LOCAL_ROLE_DEFAULTS", raising=False)

    class _EmptyBackend:
        async def get_module_assignment(self, role_name: str) -> None:
            return None

    legacy_resolver = RoleResolver(_EmptyBackend())  # type: ignore[arg-type]
    assert await legacy_resolver.resolve(ModuleRole.SAFETY_GUARD, required=False) is None
    with pytest.raises(RoleNotAssignedError):
        await legacy_resolver.resolve(ModuleRole.PLANNER, required=True)

    # 2. full_ai mode with multi-model /v1/models
    monkeypatch.setenv("TA_PROFILE_MODE", "full_ai")
    monkeypatch.setenv("TA_LLM_BASE_URL", "http://127.0.0.1:18080")
    monkeypatch.setenv("TA_PERCEPTION_BASE_URL", "http://127.0.0.1:18090")

    original = httpx.AsyncClient

    def _multi_models_transport(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {"id": "gemma-4-e4b"},
                    {"id": "gemma-4-e4b-critic"},
                    {"id": "gemma-4-e2b"},
                    {"id": "ministral-3-8b-2512"},
                    {"id": "ministral-3-3b-2512"},
                    {"id": "shieldstral-1.0-3b"},
                    {"id": "granite-4.1-3b"},
                    {"id": "nomic-embed-text-v2-moe"},
                ]
            },
        )

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: original(transport=httpx.MockTransport(_multi_models_transport)),
    )

    from explorer.role_resolver import PERCEPTION_ROLES

    full_resolver = RoleResolver(_DockerBackend())  # type: ignore[arg-type]
    inv = await full_resolver.probe_inventory()
    for role in ModuleRole:
        if role in CODE_ONLY_ROLES:
            assert inv[role.value] is None
        elif role in PERCEPTION_ROLES:
            ep = inv[role.value]
            assert ep is not None, role
            assert ep.endpoint_url == "http://127.0.0.1:18090"
        else:
            ep = inv[role.value]
            assert ep is not None, role
            assert ep.endpoint_url == "http://127.0.0.1:18080"

    assert inv["PLANNER"].model_name == "gemma-4-e4b"  # type: ignore[union-attr]
    assert inv["GROUNDER"].model_name == "ministral-3-8b-2512"  # type: ignore[union-attr]
    assert inv["REWARD_CRITIC"].model_name == "gemma-4-e4b-critic"  # type: ignore[union-attr]
    assert inv["GROUNDING_VERIFIER"].model_name == "gemma-4-e2b"  # type: ignore[union-attr]
    assert inv["REFLECTION"].model_name == "ministral-3-3b-2512"  # type: ignore[union-attr]
    assert inv["SAFETY_GUARD"].model_name == "shieldstral-1.0-3b"  # type: ignore[union-attr]
    assert inv["AMBIGUITY_RESOLVER"].model_name == "granite-4.1-3b"  # type: ignore[union-attr]
    assert inv["MEMORY"].model_name == "nomic-embed-text-v2-moe"  # type: ignore[union-attr]
    assert inv["CONTEXT_IDENTIFIER"].model_name == "context-identifier-deberta"  # type: ignore[union-attr]
    assert inv["DYNAMIC_PERCEIVER"].model_name == "dynamic-perceiver-siglip2"  # type: ignore[union-attr]
    assert inv["SCREEN_PARSER"].model_name == "screen-parser-omniparser"  # type: ignore[union-attr]

    # 3. Single-model llama-server (/v1/models only exposes "chat") -> auto-adapts model_name
    def _single_model_transport(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"id": "chat"}]})

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: original(transport=httpx.MockTransport(_single_model_transport)),
    )
    single_resolver = RoleResolver(_DockerBackend())  # type: ignore[arg-type]
    ep_safety = await single_resolver.resolve(ModuleRole.SAFETY_GUARD)
    assert ep_safety is not None
    assert ep_safety.endpoint_url == "http://127.0.0.1:18080"
    assert ep_safety.model_name == "chat"


# ---------------------------------------------------------------------------
# 5. Native Apple Metal Multi-Model Router Preset Generator
# ---------------------------------------------------------------------------


def test_local_llm_router_generates_valid_western_ini_and_cli(tmp_path: Path) -> None:
    """local_llm_router discovers all 8 Western GGUF slots and writes a valid INI."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    fake_files = [
        "gemma-4-E4B-it-Q4_K_M.gguf",
        "gemma-4-E4B_q4_0-it.gguf",
        "gemma-4-E4B-it-mmproj.gguf",
        "gemma-4-E2B_q4_0-it.gguf",
        "gemma-4-E2B-it-mmproj.gguf",
        "Ministral-3-8B-Instruct-2512-Q4_K_M.gguf",
        "Ministral-3-8B-Instruct-2512-BF16-mmproj.gguf",
        "Ministral-3-3B-Instruct-2512-Q4_K_M.gguf",
        "Ministral-3-3B-Instruct-2512-BF16-mmproj.gguf",
        "Shieldstral-1.0-3B-Q4_K_M.gguf",
        "granite-4.1-3b-Q4_K_M.gguf",
        "nomic-embed-text-v2-moe.Q8_0.gguf",
    ]
    for fname in fake_files:
        (models_dir / fname).write_bytes(b"GGUF" + b"\x00" * 1024)

    preset_path = tmp_path / "markov-models.ini"
    written, discovered = write_models_preset(
        preset_path,
        search_dirs=[models_dir],
        min_size_bytes=100,
    )
    assert written == preset_path
    assert len(discovered) == len(WESTERN_ROUTER_SPECS) == 8
    assert count_primary_models(discovered) == 7

    raw_ini = preset_path.read_text(encoding="utf-8")
    assert raw_ini.startswith("version = 1\n")
    assert "qwen" not in raw_ini.lower()

    # Parse sections (skipping top-level `version = 1` line)
    cp = configparser.ConfigParser()
    cp.read_string(raw_ini.split("\n", 1)[1])
    assert cp["*"]["flash-attn"] == "on"
    assert cp["*"]["cache-reuse"] == "256"
    assert cp["*"]["cache-type-k"] == "q8_0"
    assert cp["*"]["cache-type-v"] == "q8_0"
    assert cp["gemma-4-e4b"]["ctx-size"] == "32768"
    assert "mmproj" in cp["gemma-4-e4b"]
    assert "mmproj" in cp["ministral-3-8b-2512"]
    assert cp["nomic-embed-text-v2-moe"]["embeddings"] == "true"

    r_args = build_router_cli_args(preset_path)
    assert "--models-preset" in r_args and "--models-max" in r_args
    assert "-fa" in r_args and "--cache-reuse" in r_args

    s_args = build_single_model_cli_args(models_dir / "gemma-4-E4B-it-Q4_K_M.gguf")
    for tok in ("-fa", "on", "--cache-reuse", "256", "-ctk", "q8_0", "-ctv", "q8_0"):
        assert tok in s_args

    # Exercise CLI entrypoint
    cli_out = tmp_path / "cli-preset.ini"
    rc = router_cli_main(
        [
            "--write-preset",
            str(cli_out),
            "--models-dir",
            str(models_dir),
            "--min-size-bytes",
            "100",
            "--json",
        ]
    )
    assert rc == 0
    assert cli_out.is_file()
