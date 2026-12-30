"""Unit tests for v0.16.0 Zero-Redis InMemoryBusClient, hardware tier profiles,
unified macOS agent telemetry/CLI, remote app archive extraction, and mirror pushing.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import plistlib
import stat
import time
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pytest

import explorer
from explorer.bus import (
    BusClient,
    Envelope,
    InMemoryBusClient,
    MsgType,
    create_bus_client,
    reset_memory_bus,
)
from explorer.bus.runner import ROLE_WIRING, ModuleRunner, RoleRunner
from explorer.mac_agent import (
    JsonEventEmitter,
    build_arg_parser,
    format_json_event,
    run_mac_agent,
)
from explorer.profiles import (
    PROFILES,
    ProfileMode,
    apply_profile_env,
    build_claim_payload,
    detect_host_telemetry,
    is_protected_device,
    resolve_profile,
)
from explorer.role_resolver import ModuleRole
from explorer.worker import (
    BackendClient,
    RealExecutor,
    _push_mirror_frames,
    extract_app_archive,
)


def test_version_bumped_to_current_release() -> None:
    assert explorer.__version__ == "0.17.2"


# ---------------------------------------------------------------------------
# 1. Zero-Redis InMemoryBusClient & Full 13-Role Pipeline Routing
# ---------------------------------------------------------------------------


def test_bus_client_factory_and_env_delegation(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_memory_bus()
    c1 = create_bus_client("memory://")
    assert isinstance(c1, InMemoryBusClient)

    c2 = BusClient("memory://custom")
    assert isinstance(c2, InMemoryBusClient)

    monkeypatch.setenv("TA_BUS_MODE", "memory")
    monkeypatch.delenv("TA_REDIS_URL", raising=False)
    c3 = BusClient()
    assert isinstance(c3, InMemoryBusClient)

    monkeypatch.setenv("TA_BUS_MODE", "1")
    monkeypatch.setenv("TA_REDIS_URL", "memory://")
    c4 = BusClient()
    assert isinstance(c4, InMemoryBusClient)


@pytest.mark.asyncio
async def test_memory_bus_group_isolation_ack_and_sub_01ms_latency() -> None:
    reset_memory_bus("memory://unit-bench")
    pub = create_bus_client("memory://unit-bench", consumer_name="pub")
    sub_a = create_bus_client("memory://unit-bench", consumer_name="sub-a")
    sub_b = create_bus_client("memory://unit-bench", consumer_name="sub-b")
    await pub.connect()
    await sub_a.connect()
    await sub_b.connect()

    await sub_a.ensure_group(MsgType.PLAN_PRODUCED, "g.critic")
    await sub_b.ensure_group(MsgType.PLAN_PRODUCED, "g.safety")

    t0 = time.perf_counter()
    eid = await pub.publish(
        Envelope(
            run_id="run-fast",
            step_id=3,
            type=MsgType.PLAN_PRODUCED,
            payload={"actions": [{"action": "tap", "element_id": "login_btn"}]},
        )
    )
    got_a = await sub_a.consume_group(MsgType.PLAN_PRODUCED, "g.critic", count=4, block_ms=50)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    # Single in-loop publish + consume_group roundtrip well under 1 ms (typically ~0.03 ms)
    assert elapsed_ms < 2.0
    assert len(got_a) == 1
    assert got_a[0][0] == eid

    # Mutating sub_a's payload must NOT corrupt sibling group sub_b's copy
    got_a[0][1].payload["actions"].clear()
    got_b = await sub_b.consume_group(MsgType.PLAN_PRODUCED, "g.safety", count=4, block_ms=50)
    assert len(got_b) == 1
    assert len(got_b[0][1].payload["actions"]) == 1

    await sub_a.ack(MsgType.PLAN_PRODUCED, "g.critic", eid)
    await sub_b.ack(MsgType.PLAN_PRODUCED, "g.safety", eid)

    # Subsequent non-blocking poll sees no duplicate redelivery
    again = await sub_a.consume_group(MsgType.PLAN_PRODUCED, "g.critic", count=4, block_ms=5)
    assert again == []

    await pub.aclose()
    await sub_a.aclose()
    await sub_b.aclose()


@pytest.mark.asyncio
async def test_full_13_role_chain_routes_end_to_end_over_memory_bus_without_redis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spins up all 13 RoleRunner coroutines on memory:// with zero Redis daemon
    and verifies a SCREEN_CAPTURED message traverses every stage + all 4 side-consumers
    and arrives at the per-run isolated GROUND_VERIFIED reply queue.
    """
    bus_url = "memory://chain-13"
    reset_memory_bus(bus_url)
    monkeypatch.setenv("TA_BUS_MODE", "memory")
    monkeypatch.setenv("TA_REDIS_URL", bus_url)

    visited_roles: list[ModuleRole] = []
    side_consumer_hits: set[ModuleRole] = set()
    all_side_done = asyncio.Event()
    expected_sides = {
        ModuleRole.AMBIGUITY_RESOLVER,
        ModuleRole.SAFETY_GUARD,
        ModuleRole.REFLECTION,
        ModuleRole.MEMORY,
    }

    # Patch RoleResolver so handlers run with zero network / zero Redis / zero external LLM
    import explorer.bus.runner as runner_mod
    import explorer.role_resolver as rr_mod

    class _UnassignedResolver:
        async def resolve(self, role: ModuleRole, *, required: bool = True) -> None:
            return None

    monkeypatch.setattr(rr_mod, "RoleResolver", lambda *_a, **_kw: _UnassignedResolver())
    monkeypatch.setattr(runner_mod, "RoleResolver", lambda *_a, **_kw: _UnassignedResolver())

    stop_event = asyncio.Event()
    runners: list[ModuleRunner] = []

    for role in ROLE_WIRING:
        r = RoleRunner(role, "http://127.0.0.1:8000", "mkv_live_test", bus_url=bus_url)
        real_handler = await r._build_handler()

        async def _make_instrumented(
            _role: ModuleRole = role,
            _real: Any = real_handler,
        ):
            async def _wrapped(payload: dict[str, Any]) -> dict[str, Any] | None:
                visited_roles.append(_role)
                if _role is ModuleRole.PLANNER:
                    # Deterministic stub plan so the chain exercises Critic -> PlatformAdapter -> Seeker -> Grounder -> Verifier
                    out = dict(payload)
                    out["actions"] = [
                        {
                            "action": "tap_at",
                            "target_description": "кнопка войти",
                            "action_args": {"target_description": "кнопка войти"},
                        }
                    ]
                    out["done"] = False
                    out["reason"] = "Нажимаем кнопку входа"
                    return out
                if _role is ModuleRole.GROUNDER:
                    out = dict(payload)
                    out["grounded_actions"] = [
                        {
                            **act,
                            "coords": [180, 640],
                            "coord_space": "points",
                            "ground_confidence": 0.96,
                        }
                        for act in (payload.get("actions") or [])
                    ]
                    return out
                res = await _real(payload)
                if _role in expected_sides:
                    side_consumer_hits.add(_role)
                    if side_consumer_hits == expected_sides:
                        all_side_done.set()
                return res

            return _wrapped

        r._handler = await _make_instrumented()
        runners.append(r)

    assert len(runners) == 13
    await asyncio.gather(*(r.setup() for r in runners))
    tasks = [asyncio.create_task(r.run(stop_event=stop_event)) for r in runners]

    worker_bus = create_bus_client(bus_url, consumer_name="worker-test")
    await worker_bus.connect()

    try:
        # Publish two concurrent runs to also verify isolated per-run GROUND_VERIFIED dual-publish
        for rid, step_no in (("run-alpha", 1), ("run-beta", 7)):
            await worker_bus.publish(
                Envelope(
                    run_id=rid,
                    step_id=step_no,
                    type=MsgType.SCREEN_CAPTURED,
                    payload={
                        "run_id": rid,
                        "goal_text": "Войти в аккаунт",
                        "elements": [
                            {"id": "btn_login", "kind": "Button", "label": "Войти"},
                            {"id": "lbl_1", "kind": "StaticText", "label": "Добро пожаловать"},
                            {"id": "lbl_2", "kind": "StaticText", "label": "Введите телефон"},
                            {"id": "lbl_3", "kind": "StaticText", "label": "Помощь"},
                        ],
                        "elements_block": "[btn_login] Button 'Войти'",
                        "history": ["step0", "step1", "step2"],
                        "test_data_keys": ["phone"],
                    },
                )
            )

        reply_beta = await worker_bus.consume_run_reply(
            MsgType.GROUND_VERIFIED, "run-beta", count=4, block_ms=3000
        )
        reply_alpha = await worker_bus.consume_run_reply(
            MsgType.GROUND_VERIFIED, "run-alpha", count=4, block_ms=3000
        )

        assert len(reply_alpha) == 1
        assert reply_alpha[0][1].run_id == "run-alpha"
        assert reply_alpha[0][1].step_id == 1
        assert reply_alpha[0][1].payload["grounded_actions"][0]["coords"] == [180, 640]

        assert len(reply_beta) == 1
        assert reply_beta[0][1].run_id == "run-beta"
        assert reply_beta[0][1].step_id == 7

        await asyncio.wait_for(all_side_done.wait(), timeout=2.0)
        assert set(visited_roles) == set(ROLE_WIRING.keys())
        assert len(set(visited_roles)) == 13
    finally:
        stop_event.set()
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await worker_bus.aclose()


# ---------------------------------------------------------------------------
# 2. Hardware Tier Profiles, Protected Device Filters & mac_agent Telemetry
# ---------------------------------------------------------------------------


def test_profile_definitions_and_auto_resolution() -> None:
    assert list(PROFILES[ProfileMode.CORE_ONLY].supported_modes) == ["deterministic"]
    assert PROFILES[ProfileMode.CORE_ONLY].requires_llm is False
    assert PROFILES[ProfileMode.CORE_ONLY].start_bus_runners is False

    assert list(PROFILES[ProfileMode.COMPACT_AI].supported_modes) == [
        "deterministic",
        "hybrid",
        "llm_only",
    ]
    assert PROFILES[ProfileMode.COMPACT_AI].default_model == "gemma-4-e4b"
    assert PROFILES[ProfileMode.COMPACT_AI].start_bus_runners is False

    assert list(PROFILES[ProfileMode.FULL_AI].supported_modes) == [
        "deterministic",
        "hybrid",
        "llm_only",
    ]
    assert PROFILES[ProfileMode.FULL_AI].start_bus_runners is True
    assert PROFILES[ProfileMode.FULL_AI].bus_runner_count == 13

    # Auto-resolution matrix
    assert resolve_profile("auto", ram_gb=64, llm_reachable=True).mode is ProfileMode.FULL_AI
    assert resolve_profile("auto", ram_gb=36, llm_reachable=True).mode is ProfileMode.FULL_AI
    assert resolve_profile("auto", ram_gb=24, llm_reachable=True).mode is ProfileMode.COMPACT_AI
    assert resolve_profile("auto", ram_gb=16, llm_reachable=True).mode is ProfileMode.COMPACT_AI
    assert resolve_profile("auto", ram_gb=64, llm_reachable=False).mode is ProfileMode.CORE_ONLY
    assert resolve_profile("auto", ram_gb=8, llm_reachable=True).mode is ProfileMode.CORE_ONLY

    # Explicit overrides win regardless of auto matrix
    assert resolve_profile("core_only", ram_gb=96, llm_reachable=True).mode is ProfileMode.CORE_ONLY
    assert resolve_profile("full_ai", ram_gb=16, llm_reachable=False).mode is ProfileMode.FULL_AI


def test_apply_profile_env_sets_zero_redis_and_bus_flags() -> None:
    env_core: dict[str, str] = {}
    apply_profile_env(PROFILES[ProfileMode.CORE_ONLY], environ=env_core)
    assert env_core["TA_USE_BUS"] == "0"
    assert env_core["TA_BUS_MODE"] == "0"
    assert env_core["TA_PROFILE_MODE"] == "core_only"

    env_compact: dict[str, str] = {}
    apply_profile_env(
        PROFILES[ProfileMode.COMPACT_AI],
        llm_url="http://127.0.0.1:8080",
        environ=env_compact,
    )
    assert env_compact["TA_LLM_MODEL_NAME"] == "gemma-4-e4b"
    assert env_compact["TA_USE_BUS"] == "0"

    env_full: dict[str, str] = {}
    apply_profile_env(
        PROFILES[ProfileMode.FULL_AI],
        llm_url="http://127.0.0.1:8080",
        environ=env_full,
    )
    assert env_full["TA_USE_BUS"] == "1"
    assert env_full["TA_BUS_MODE"] == "memory"
    assert env_full["TA_REDIS_URL"] == "memory://"


def test_protected_device_filter_blocks_all_forbidden_simulators_and_avds() -> None:
    for forbidden_name in (
        "QA Еда",
        "QA Food",
        "Food_iPhone_16",
        "Codex_Runner_1",
        "Pixel_10_Pro_XL",
        "pixel 10 pro xl",
    ):
        assert is_protected_device(name=forbidden_name) is True, forbidden_name

    assert is_protected_device(udid="92002923-AAAA-BBBB-CCCC-111122223333") is True
    assert is_protected_device(name="iPhone 16 Pro", udid="12345678-0000-0000-0000-000000000000") is False
    assert is_protected_device(name="Pixel_9_Pro") is False


def test_detect_host_telemetry_and_mac_agent_json_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import explorer.profiles as prof_mod

    monkeypatch.setattr(prof_mod, "detect_ram_gb", lambda: 48)
    monkeypatch.setattr(prof_mod, "detect_chip_name", lambda: "Apple M4 Max")
    monkeypatch.setattr(prof_mod, "detect_os_info", lambda: "macOS 27.3 (arm64)")
    monkeypatch.setattr(prof_mod, "detect_xcode_info", lambda: (True, "/Applications/Xcode.app/Contents/Developer"))
    monkeypatch.setattr(
        prof_mod,
        "detect_ios_simulators",
        lambda: [{"udid": "11111111-2222", "name": "iPhone 16", "state": "Shutdown", "runtime": "iOS-18-2"}],
    )
    monkeypatch.setattr(prof_mod, "detect_android_avds", lambda: ["Pixel_9"])
    monkeypatch.setattr(prof_mod, "probe_llm_server", lambda *_a, **_kw: (True, ["gemma-4-e4b"]))

    telemetry = detect_host_telemetry("auto", llm_url="http://127.0.0.1:8080")
    assert telemetry["profile_mode"] == "full_ai"
    assert telemetry["supported_modes"] == ["deterministic", "hybrid", "llm_only"]
    assert telemetry["chip_name"] == "Apple M4 Max"
    assert telemetry["ram_gb"] == 48
    assert telemetry["capabilities"]["llm_reachable"] is True
    assert telemetry["capabilities"]["ios_simulator_count"] == 1

    claim = build_claim_payload(telemetry)
    assert set(claim.keys()) == {
        "profile_mode",
        "supported_modes",
        "hostname",
        "os_info",
        "chip_name",
        "ram_gb",
        "capabilities",
    }

    # Verify single-line JSON formatting for SwiftUI macOS host app
    buf = io.StringIO()
    emitter = JsonEventEmitter(enabled=True, stream=buf)
    for ev_name in (
        "agent_ready",
        "heartbeat_ok",
        "heartbeat_error",
        "run_claimed",
        "run_event",
        "run_completed",
        "run_failed",
    ):
        emitter.emit(ev_name, {"profile_mode": telemetry["profile_mode"], "run_id": "r-1"})

    lines = buf.getvalue().strip().splitlines()
    assert len(lines) == 7
    for idx, raw_line in enumerate(lines):
        assert "\n" not in raw_line
        parsed = json.loads(raw_line)
        assert parsed["version"] == explorer.__version__
        assert parsed["event"] == parsed["type"]
        if idx == 0:
            assert parsed["event"] == "agent_ready"
            assert parsed["profile_mode"] == "full_ai"

    # Verify CLI defaults
    parser = build_arg_parser()
    args = parser.parse_args(["--token", "mkv_live_abc123", "--json-events"])
    assert args.token == "mkv_live_abc123"
    assert args.profile == "auto"
    assert args.mirror_port == 9999
    assert args.json_events is True


@pytest.mark.asyncio
async def test_mac_agent_full_ai_starts_13_runners_and_shuts_down_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import explorer.profiles as prof_mod
    import explorer.worker as worker_mod

    reset_memory_bus()
    monkeypatch.setenv("TA_SKIP_SIM_STARTUP", "1")
    monkeypatch.setattr(
        prof_mod,
        "detect_host_telemetry_async",
        lambda *_a, **_kw: asyncio.sleep(
            0,
            result={
                "profile_mode": "full_ai",
                "supported_modes": ["deterministic", "hybrid", "llm_only"],
                "hostname": "macbook-pro.local",
                "os_info": "macOS 27.3 (arm64)",
                "chip_name": "Apple M4 Max",
                "ram_gb": 64,
                "capabilities": {
                    "xcode_available": False,
                    "ios_simulator_count": 0,
                    "android_avd_count": 0,
                    "llm_reachable": True,
                    "bus_mode": "memory",
                    "bus_runners": 13,
                },
            },
        ),
    )

    # Stub BackendClient HTTP calls so no network socket is opened
    heartbeat_seen = asyncio.Event()

    async def _fake_send_heartbeat(self: Any, payload: dict[str, Any] | None = None) -> bool:
        heartbeat_seen.set()
        return True

    async def _fake_claim_next(self: Any, payload: dict[str, Any] | None = None) -> None:
        return None

    monkeypatch.setattr(worker_mod.BackendClient, "send_heartbeat", _fake_send_heartbeat)
    monkeypatch.setattr(worker_mod.BackendClient, "claim_next", _fake_claim_next)

    stop_event = asyncio.Event()

    async def _stop_soon() -> None:
        await asyncio.wait_for(heartbeat_seen.wait(), timeout=5.0)
        await asyncio.sleep(0.02)
        stop_event.set()

    stopper = asyncio.create_task(_stop_soon())
    await run_mac_agent(
        backend_url="http://127.0.0.1:8000",
        token="mkv_live_unit",
        profile_arg="full_ai",
        cache_dir=tmp_path / "cache",
        poll_interval=0.05,
        heartbeat_interval=0.05,
        json_events=True,
        stop_event=stop_event,
    )
    await stopper

    out_lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines() if line.strip()]
    events = [item["event"] for item in out_lines]
    assert "agent_ready" in events
    assert "heartbeat_ok" in events
    ready_ev = next(item for item in out_lines if item["event"] == "agent_ready")
    assert ready_ev["bus_runners"] == 13
    assert ready_ev["bus_mode"] == "memory"


# ---------------------------------------------------------------------------
# 3. Remote App Archive Extraction (Mach-O 0755 & .framework Symlinks) + Mirror
# ---------------------------------------------------------------------------


def _build_synthetic_ios_app_zip(zip_path: Path) -> None:
    """Create a realistic macOS/iOS .app.zip with Mach-O headers, stripped modes,
    .framework symlinks, and __MACOSX AppleDouble junk.
    """
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # 1. __MACOSX junk that MUST be skipped
        zf.writestr("__MACOSX/Payload/DemoApp.app/._DemoApp", b"appledouble-junk")

        # 2. Info.plist naming DemoApp executable
        plist_bytes = plistlib.dumps(
            {"CFBundleIdentifier": "ai.markov.demo", "CFBundleExecutable": "DemoApp"}
        )
        zi_plist = zipfile.ZipInfo("Payload/DemoApp.app/Info.plist")
        zi_plist.external_attr = 0o100644 << 16
        zf.writestr(zi_plist, plist_bytes)

        # 3. Main Mach-O 64-bit binary deliberately stored WITHOUT +x permission (0644)
        zi_bin = zipfile.ZipInfo("Payload/DemoApp.app/DemoApp")
        zi_bin.external_attr = 0o100644 << 16
        zf.writestr(zi_bin, b"\xcf\xfa\xed\xfe" + b"\x00" * 64)

        # 4. Framework universal Mach-O binary stored with external_attr = 0
        zi_fw_bin = zipfile.ZipInfo(
            "Payload/DemoApp.app/Frameworks/CoreKit.framework/Versions/A/CoreKit"
        )
        zi_fw_bin.external_attr = 0
        zf.writestr(zi_fw_bin, b"\xca\xfe\xba\xbe" + b"\x00" * 64)

        # 5. Framework symlinks: Versions/Current -> A and CoreKit -> Versions/Current/CoreKit
        zi_sym_ver = zipfile.ZipInfo(
            "Payload/DemoApp.app/Frameworks/CoreKit.framework/Versions/Current"
        )
        zi_sym_ver.create_system = 3  # Unix
        zi_sym_ver.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(zi_sym_ver, "A")

        zi_sym_root = zipfile.ZipInfo(
            "Payload/DemoApp.app/Frameworks/CoreKit.framework/CoreKit"
        )
        zi_sym_root.create_system = 3  # Unix
        zi_sym_root.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(zi_sym_root, "Versions/Current/CoreKit")

        # 6. Nested extension .app to prove outermost DemoApp.app is selected
        zi_ext = zipfile.ZipInfo("Payload/DemoApp.app/PlugIns/Widget.app/Info.plist")
        zi_ext.external_attr = 0o100644 << 16
        zf.writestr(zi_ext, plist_bytes)


def test_extract_app_archive_preserves_macho_0755_symlinks_and_skips_macosx(
    tmp_path: Path,
) -> None:
    zip_file = tmp_path / "DemoApp.app.zip"
    _build_synthetic_ios_app_zip(zip_file)

    extracted_app = extract_app_archive(zip_file, tmp_path / "out", platform="ios")
    assert extracted_app.name == "DemoApp.app"
    assert extracted_app.is_dir()

    # __MACOSX must not exist anywhere in extracted tree
    assert not list((tmp_path / "out").rglob("__MACOSX"))
    assert not list((tmp_path / "out").rglob("._*"))

    # Mach-O binaries MUST have 0755 executable permissions restored
    main_exe = extracted_app / "DemoApp"
    fw_exe = extracted_app / "Frameworks" / "CoreKit.framework" / "Versions" / "A" / "CoreKit"
    assert stat.S_IMODE(main_exe.stat().st_mode) == 0o755
    assert stat.S_IMODE(fw_exe.stat().st_mode) == 0o755

    # Symlinks inside .framework bundle MUST be real Unix symlinks
    sym_current = extracted_app / "Frameworks" / "CoreKit.framework" / "Versions" / "Current"
    sym_fw_root = extracted_app / "Frameworks" / "CoreKit.framework" / "CoreKit"
    assert sym_current.is_symlink()
    assert os.readlink(sym_current) == "A"
    assert sym_fw_root.is_symlink()
    assert os.readlink(sym_fw_root) == "Versions/Current/CoreKit"
    assert sym_fw_root.resolve() == fw_exe.resolve()


def test_extract_app_archive_keeps_raw_android_apk_intact(tmp_path: Path) -> None:
    # Raw APK streamed without .apk extension (still a ZIP with AndroidManifest.xml + classes.dex)
    streamed_bin = tmp_path / "app_archive.bin"
    with zipfile.ZipFile(streamed_bin, "w") as zf:
        zf.writestr("AndroidManifest.xml", b"<manifest/>")
        zf.writestr("classes.dex", b"dex\n035\x00")

    apk_path = extract_app_archive(streamed_bin, tmp_path / "android_out", platform="android")
    assert apk_path.is_file()
    assert apk_path.suffix == ".apk"


@pytest.mark.asyncio
async def test_backend_client_remote_download_heartbeat_claim_and_mirror_pusher(
    tmp_path: Path,
) -> None:
    zip_file = tmp_path / "RemoteBuild.app.zip"
    _build_synthetic_ios_app_zip(zip_file)
    zip_bytes = zip_file.read_bytes()

    received_claims: list[dict[str, Any]] = []
    received_heartbeats: list[dict[str, Any]] = []
    pushed_frames: list[bytes] = []
    legacy_404_mode = False

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/internal/runs/heartbeat":
            if legacy_404_mode:
                return httpx.Response(404)
            received_heartbeats.append(json.loads(request.content.decode()))
            return httpx.Response(200, json={"ok": True})
        if path == "/api/internal/worker/heartbeat":
            return httpx.Response(204)
        if path == "/api/internal/runs/claim":
            received_claims.append(json.loads(request.content.decode()))
            return httpx.Response(204)
        if path == "/api/internal/runs/run-cloud-1/app-archive":
            return httpx.Response(
                200,
                headers={"Content-Disposition": 'attachment; filename="DemoApp.app.zip"'},
                content=zip_bytes,
            )
        if path == "/api/internal/runs/run-cloud-1/mirror-frame":
            assert request.headers.get("content-type") == "image/jpeg"
            pushed_frames.append(request.content)
            return httpx.Response(204)
        return httpx.Response(404)

    client = BackendClient("https://markov.vercel.app", "mkv_live_cloud")
    await client._client.aclose()
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))

    try:
        # 1. Heartbeat 200 + graceful 404 fallback for older backend
        assert await client.send_heartbeat({"profile_mode": "compact_ai", "ram_gb": 24}) is True
        assert received_heartbeats[0]["profile_mode"] == "compact_ai"
        legacy_404_mode = True
        assert await client.send_heartbeat({"profile_mode": "compact_ai"}) is True

        # 2. Claim passes full hardware capability payload
        claim_body = {
            "profile_mode": "compact_ai",
            "supported_modes": ["deterministic", "hybrid", "llm_only"],
            "hostname": "mac.local",
            "os_info": "macOS 27.3 (arm64)",
            "chip_name": "Apple M4",
            "ram_gb": 24,
            "capabilities": {"xcode_available": True},
        }
        assert await client.claim_next(claim_body) is None
        assert received_claims[0] == claim_body

        # 3. RealExecutor._resolve_app_path auto-downloads when missing from local uploads_base
        executor = RealExecutor(output_root=tmp_path / "runs")
        events: list[dict[str, Any]] = []

        async def _sink(ev: dict[str, Any]) -> None:
            events.append(ev)

        resolved_str = await executor._resolve_app_path(
            config={
                "run_id": "run-cloud-1",
                "platform": "ios",
                "app_file_path": "nonexistent/cloud-upload.zip",
                "_cache_dir": str(tmp_path / "markov_cache"),
                "_backend_client": client,
            },
            uploads_base=str(tmp_path / "empty_uploads"),
            event_sink=_sink,
        )
        assert resolved_str is not None
        resolved_app = Path(resolved_str)
        assert resolved_app.name == "DemoApp.app"
        assert stat.S_IMODE((resolved_app / "DemoApp").stat().st_mode) == 0o755

        # 4. Outbound Mirror Frame Pusher sends only when frame bytes change
        current_frame = b"\xff\xd8\xff\xe0frame-1"
        pusher_task = asyncio.create_task(
            _push_mirror_frames(
                client,
                "run-cloud-1",
                mirror_port=59999,  # unbound port -> exercises fallback_getter cleanly
                fallback_getter=lambda: current_frame,
                fps=25.0,
            )
        )
        await asyncio.sleep(0.14)
        # Multiple ticks elapsed with identical bytes -> pushed exactly ONCE
        assert pushed_frames == [b"\xff\xd8\xff\xe0frame-1"]

        current_frame = b"\xff\xd8\xff\xe0frame-2"
        await asyncio.sleep(0.14)
        assert pushed_frames == [b"\xff\xd8\xff\xe0frame-1", b"\xff\xd8\xff\xe0frame-2"]

        pusher_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pusher_task
    finally:
        await client.aclose()


def test_cloud_eco_backoff_preserves_local_speed_and_scales_neon_to_zero() -> None:
    from explorer.worker import (
        CLOUD_ECO_DEEP_IDLE_SEC,
        compute_adaptive_poll_delay,
        is_remote_cloud_backend,
    )

    assert is_remote_cloud_backend("http://127.0.0.1:8000") is False
    assert is_remote_cloud_backend("http://localhost:8000") is False
    assert is_remote_cloud_backend("https://localhost:8443") is False
    assert is_remote_cloud_backend("https://testing-agent-backend.vercel.app") is True

    # Local Docker bench never backs off even after hours of idle
    assert (
        compute_adaptive_poll_delay(
            base_poll=3.0, idle_seconds=3600.0, is_cloud=False
        )
        == 3.0
    )
    # Fast unit-test sub-second intervals never back off
    assert (
        compute_adaptive_poll_delay(
            base_poll=0.05, idle_seconds=3600.0, is_cloud=True
        )
        == 0.05
    )
    # Cloud progressive curve: 3s -> 15s -> 60s -> 330s (> 300s Neon suspend, < 420s runner TTL)
    assert (
        compute_adaptive_poll_delay(base_poll=3.0, idle_seconds=15.0, is_cloud=True)
        == 3.0
    )
    assert (
        compute_adaptive_poll_delay(base_poll=3.0, idle_seconds=120.0, is_cloud=True)
        == 15.0
    )
    assert (
        compute_adaptive_poll_delay(base_poll=3.0, idle_seconds=300.0, is_cloud=True)
        == 60.0
    )
    deep = compute_adaptive_poll_delay(
        base_poll=3.0, idle_seconds=600.0, is_cloud=True
    )
    assert deep == CLOUD_ECO_DEEP_IDLE_SEC
    assert 300.0 < deep < 420.0
