"""Unit tests for persistent dictionary devices, side-by-side coexisting app builds,
per-build app data & Keychain reset, and protected QA device safety guards."""

from __future__ import annotations

import asyncio
import plistlib
import sqlite3
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from explorer.device_builds import (
    _wipe_ios_container_and_keychain_sync,
    list_ios_installed_apps_sync,
    prepare_ios_side_by_side_bundle,
)
from explorer.simulator import (
    IOSSimulatorManager,
    _clear_stale_launch_services_cache,
    _is_protected_udid,
)


def test_protected_udid_guard() -> None:
    assert _is_protected_udid("92002923-AAAA-BBBB-CCCC-000000000000") is True
    assert _is_protected_udid("9202A70D-1111-2222-3333-444444444444") is True
    assert _is_protected_udid("00505E35-1111-2222-3333-444444444444") is True
    assert _is_protected_udid("E8293292-1111-2222-3333-444444444444") is True
    assert _is_protected_udid("F1234567-89AB-CDEF-0123-456789ABCDEF") is False


def test_attach_existing_marks_persistent_and_skips_delete_on_cleanup() -> None:
    mgr = IOSSimulatorManager(
        "com.apple.CoreSimulator.SimDeviceType.iPhone-17-Pro",
        "com.apple.CoreSimulator.SimRuntime.iOS-27-2",
    )
    devices_json = (
        '{"devices":{"com.apple.CoreSimulator.SimRuntime.iOS-27-2":['
        '{"udid":"36534F23-F92D-48F8-A8BF-28AADD9596E8","name":"Markov AWeassist",'
        '"state":"Booted","isAvailable":true}]}}'
    )
    calls: list[tuple[str, ...]] = []

    async def fake_exec(*args: str, timeout: float = 30.0, env=None) -> str:
        calls.append(args)
        if args[:4] == ("xcrun", "simctl", "list", "devices"):
            return devices_json
        return ""

    with patch("explorer.simulator._exec", new=AsyncMock(side_effect=fake_exec)):
        udid = asyncio.run(mgr.attach_existing("36534F23-F92D-48F8-A8BF-28AADD9596E8"))
        assert udid == "36534F23-F92D-48F8-A8BF-28AADD9596E8"
        assert mgr.persistent is True
        assert mgr._already_booted is True
        asyncio.run(mgr.cleanup())

    assert not any(c[:3] == ("xcrun", "simctl", "delete") for c in calls)
    assert not any(c[:3] == ("xcrun", "simctl", "shutdown") for c in calls)


def test_attach_existing_rejects_protected_simulator() -> None:
    mgr = IOSSimulatorManager(
        "com.apple.CoreSimulator.SimDeviceType.iPhone-16",
        "com.apple.CoreSimulator.SimRuntime.iOS-18-2",
    )
    with pytest.raises(RuntimeError, match="protected simulator"):
        asyncio.run(mgr.attach_existing("92002923-AAAA-BBBB-CCCC-000000000000"))


def test_side_by_side_ios_builds_coexist_with_rewritten_plugins(tmp_path: Path) -> None:
    src_app = tmp_path / "AWeassist.app"
    (src_app / "PlugIns" / "WidgetExtension.appex").mkdir(parents=True)
    with open(src_app / "Info.plist", "wb") as fh:
        plistlib.dump(
            {
                "CFBundleIdentifier": "com.aweassist.app",
                "CFBundleDisplayName": "Деньги",
                "CFBundleShortVersionString": "17.1",
                "CFBundleVersion": "42",
            },
            fh,
        )
    with open(src_app / "PlugIns" / "WidgetExtension.appex" / "Info.plist", "wb") as fh:
        plistlib.dump(
            {
                "CFBundleIdentifier": "com.aweassist.app.WidgetExtension",
            },
            fh,
        )

    # First install when simulator is empty -> uses native bundle_id without cloning
    path1, bid1, created1 = asyncio.run(
        prepare_ios_side_by_side_bundle(str(src_app), set(), tmp_path / "cache")
    )
    assert path1 == str(src_app)
    assert bid1 == "com.aweassist.app"
    assert created1 is False

    # Second install when com.aweassist.app already exists -> creates .sbs2 slot
    async def fake_run_cmd(*args: str, timeout: float = 30.0, env=None):
        if args[0] == "cp":
            return (1, "", "fallback to copytree")
        return (0, "", "")

    with patch("explorer.device_builds._run_cmd", new=AsyncMock(side_effect=fake_run_cmd)):
        path2, bid2, created2 = asyncio.run(
            prepare_ios_side_by_side_bundle(
                str(src_app),
                {"com.aweassist.app"},
                tmp_path / "cache",
                upload_id="upload-v17-1",
            )
        )

    assert created2 is True
    assert bid2 == "com.aweassist.app.sbs2"
    cloned_path = Path(path2)
    with open(cloned_path / "Info.plist", "rb") as fh:
        root_info = plistlib.load(fh)
    assert root_info["CFBundleIdentifier"] == "com.aweassist.app.sbs2"
    assert root_info["CFBundleDisplayName"] == "Деньги #2"
    assert root_info["MarkovBaseBundleIdentifier"] == "com.aweassist.app"
    assert root_info["MarkovUploadId"] == "upload-v17-1"

    with open(cloned_path / "PlugIns" / "WidgetExtension.appex" / "Info.plist", "rb") as fh:
        ext_info = plistlib.load(fh)
    assert ext_info["CFBundleIdentifier"] == "com.aweassist.app.sbs2.WidgetExtension"


def test_list_installed_apps_and_surgical_per_build_reset(tmp_path: Path) -> None:
    fake_udid = "11112222-3333-4444-5555-666677778888"
    sim_root = (
        tmp_path
        / "Library"
        / "Developer"
        / "CoreSimulator"
        / "Devices"
        / fake_udid
        / "data"
    )

    # Create two coexisting bundle containers: com.aweassist.app and com.aweassist.app.sbs2
    for idx, (bid, disp) in enumerate(
        [("com.aweassist.app", "Деньги"), ("com.aweassist.app.sbs2", "Деньги #2")],
        start=1,
    ):
        bdir = sim_root / "Containers" / "Bundle" / "Application" / f"B{idx}" / "AWeassist.app"
        bdir.mkdir(parents=True)
        with open(bdir / "Info.plist", "wb") as fh:
            plistlib.dump(
                {
                    "CFBundleIdentifier": bid,
                    "CFBundleDisplayName": disp,
                    "CFBundleShortVersionString": f"17.{idx - 1}",
                },
                fh,
            )

        ddir = sim_root / "Containers" / "Data" / "Application" / f"D{idx}"
        (ddir / "Documents").mkdir(parents=True)
        (ddir / "Library" / "Preferences").mkdir(parents=True)
        (ddir / "Documents" / "session.json").write_text('{"token":"abc"}')
        (ddir / "Library" / "Preferences" / f"{bid}.plist").write_text("prefs")
        with open(ddir / ".com.apple.mobile_container_manager.metadata.plist", "wb") as fh:
            plistlib.dump({"MCMMetadataIdentifier": bid}, fh)

    # Populate keychain-2.db for both builds
    kc_dir = sim_root / "Library" / "Keychains"
    kc_dir.mkdir(parents=True)
    conn = sqlite3.connect(str(kc_dir / "keychain-2.db"))
    conn.execute("CREATE TABLE genp (agrp TEXT, acct TEXT)")
    conn.execute("INSERT INTO genp VALUES ('TEAM123.com.aweassist.app', 'auth_token')")
    conn.execute("INSERT INTO genp VALUES ('TEAM123.com.aweassist.app.sbs2', 'auth_token_sbs2')")
    conn.commit()
    conn.close()

    with patch("explorer.device_builds.Path.home", return_value=tmp_path):
        apps = list_ios_installed_apps_sync(fake_udid)
        assert [a["bundle_id"] for a in apps] == [
            "com.aweassist.app",
            "com.aweassist.app.sbs2",
        ]
        assert apps[1]["base_bundle_id"] == "com.aweassist.app"

        # Reset ONLY primary com.aweassist.app — .sbs2 data & Keychain must remain untouched!
        removed = _wipe_ios_container_and_keychain_sync(fake_udid, "com.aweassist.app")
        assert removed >= 3

    d1 = sim_root / "Containers" / "Data" / "Application" / "D1"
    d2 = sim_root / "Containers" / "Data" / "Application" / "D2"
    assert not (d1 / "Documents" / "session.json").exists()
    assert not (d1 / "Library" / "Preferences" / "com.aweassist.app.plist").exists()
    assert (d2 / "Documents" / "session.json").exists()
    assert (d2 / "Library" / "Preferences" / "com.aweassist.app.sbs2.plist").exists()

    conn = sqlite3.connect(str(kc_dir / "keychain-2.db"))
    remaining = [r[0] for r in conn.execute("SELECT agrp FROM genp").fetchall()]
    conn.close()
    assert remaining == ["TEAM123.com.aweassist.app.sbs2"]


def test_clear_stale_launch_services_cache_skips_protected(tmp_path: Path) -> None:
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
    (lsd_dir / "com.apple.LaunchServices-1.csstore").write_bytes(b"x")
    with patch("explorer.simulator.Path.home", return_value=tmp_path):
        assert _clear_stale_launch_services_cache(fake_udid) == 1
        assert _clear_stale_launch_services_cache("92002923-0000-0000-0000-000000000000") == 0
