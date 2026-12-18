"""Unit tests for Step 3: baseline session snapshots, protected UDID guard, and PIN unlock."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from explorer.simulator import IOSSimulatorManager, _is_protected_udid


def test_protected_udid_guard() -> None:
    assert _is_protected_udid("92002923-AAAA-BBBB-CCCC-000000000000") is True
    assert _is_protected_udid("9202A70D-1111-2222-3333-444444444444") is True
    assert _is_protected_udid("00505E35-1111-2222-3333-444444444444") is True
    assert _is_protected_udid("E8293292-1111-2222-3333-444444444444") is True
    assert _is_protected_udid("F1234567-89AB-CDEF-0123-456789ABCDEF") is False


def test_clone_from_rejects_protected_simulator() -> None:
    mgr = IOSSimulatorManager("com.apple.CoreSimulator.SimDeviceType.iPhone-16", "com.apple.CoreSimulator.SimRuntime.iOS-18-2")
    with pytest.raises(RuntimeError, match="protected simulator"):
        asyncio.run(mgr.clone_from("92002923-AAAA-BBBB-CCCC-000000000000", "run-12345678"))


def test_save_baseline_clone_shuts_down_and_clones() -> None:
    mgr = IOSSimulatorManager("com.apple.CoreSimulator.SimDeviceType.iPhone-16", "com.apple.CoreSimulator.SimRuntime.iOS-18-2")
    mgr.udid = "11111111-2222-3333-4444-555555555555"

    calls: list[tuple[str, ...]] = []

    async def fake_exec(*args: str, timeout: float = 30.0, env=None) -> str:
        calls.append(args)
        if args[:3] == ("xcrun", "simctl", "clone"):
            return "AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE"
        return ""

    with patch("explorer.simulator._exec", new=AsyncMock(side_effect=fake_exec)):
        snap_udid = asyncio.run(mgr.save_baseline_clone("abcd1234-ef56"))

    assert snap_udid == "AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE"
    assert ("xcrun", "simctl", "shutdown", "11111111-2222-3333-4444-555555555555") in calls
    assert (
        "xcrun",
        "simctl",
        "clone",
        "11111111-2222-3333-4444-555555555555",
        "Markov-baseline-abcd1234",
    ) in calls


def test_clear_stale_launch_services_cache_and_fast_standby_claim(tmp_path) -> None:
    from explorer.simulator import _clear_stale_launch_services_cache

    fake_udid = "12345678-9999-AAAA-BBBB-CCCCCCCCCCCC"
    lsd_dir = (
        tmp_path
        / "Library"
        / "Developer"
        / "CoreSimulator"
        / "Devices"
        / fake_udid
        / "data"
        / "var"
        / "db"
        / "lsd"
    )
    lsd_dir.mkdir(parents=True)
    cs1 = lsd_dir / "com.apple.LaunchServices-35651614-v2.csstore"
    cs2 = lsd_dir / "SystemDataOnly-com.apple.LaunchServices-35651614-v2.csstore"
    keep = lsd_dir / "com.apple.LaunchServicesAppProtectionStore.plist"
    cs1.write_bytes(b"old-udid-path")
    cs2.write_bytes(b"old-sys-path")
    keep.write_text("plist")

    with patch("explorer.simulator.Path.home", return_value=tmp_path):
        removed = _clear_stale_launch_services_cache(fake_udid)
        assert removed == 2
        assert not cs1.exists()
        assert not cs2.exists()
        assert keep.exists()
        # Protected UDIDs must never be touched
        assert _clear_stale_launch_services_cache("92002923-0000-0000-0000-000000000000") == 0

    # Verify clone_from claims pre-booted warm snapshot standby in 1 rename without cold clone
    mgr = IOSSimulatorManager(
        "com.apple.CoreSimulator.SimDeviceType.iPhone-17-Pro",
        "com.apple.CoreSimulator.SimRuntime.iOS-26-2",
    )
    calls: list[tuple[str, ...]] = []

    async def fake_exec_standby(*args: str, timeout: float = 30.0, env=None) -> str:
        calls.append(args)
        if args[:4] == ("xcrun", "simctl", "list", "devices"):
            return (
                '{"devices":{"com.apple.CoreSimulator.SimRuntime.iOS-26-2":['
                '{"udid":"BBBB0001-0000-0000-0000-000000000001",'
                '"name":"TA-warm-snap-ed145476-0-999",'
                '"state":"Booted","isAvailable":true}]}}'
            )
        return ""

    with patch("explorer.simulator._exec", new=AsyncMock(side_effect=fake_exec_standby)):
        claimed = asyncio.run(mgr.clone_from("ED145476-DEEF-4AD5-B44D-FDFDF546C186", "run98765432"))

    assert claimed == "BBBB0001-0000-0000-0000-000000000001"
    assert mgr._already_booted is True
    assert ("xcrun", "simctl", "rename", "BBBB0001-0000-0000-0000-000000000001", "TA-run98765") in calls
    assert not any(c[:3] == ("xcrun", "simctl", "clone") for c in calls)
