"""Simulator / emulator lifecycle managers.

IOSSimulatorManager wraps ``xcrun simctl`` to create, boot, install,
launch, and tear down iOS Simulators on demand.

AndroidEmulatorManager wraps ``avdmanager``, ``emulator``, and ``adb``
to do the same for Android Virtual Devices.

Both classes follow the same interface so the worker can treat them
polymorphically:

    manager = IOSSimulatorManager(...) | AndroidEmulatorManager(...)
    udid = await manager.create(run_id)
    await manager.boot()
    await manager.install(app_path)
    await manager.launch(bundle_id)
    ...
    await manager.cleanup()   # always in a finally block

Each created simulator/AVD is named ``TA-<run_id[:8]>`` so orphans
are easy to spot and clean up.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path

logger = logging.getLogger("explorer.simulator")

ANDROID_SDK = os.environ.get(
    "ANDROID_HOME",
    os.path.expanduser("~/Library/Android/sdk"),
)


# ─────────────────────────────────────────────────── helpers ──

async def _exec(
    *args: str,
    timeout: float = 30.0,
    env: dict[str, str] | None = None,
) -> str:
    """Run a subprocess, raise on non-zero exit, return stdout."""
    merged_env = {**os.environ, **(env or {})}
    proc = await asyncio.create_subprocess_exec(
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=merged_env,
    )
    stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    if proc.returncode != 0:
        cmd = " ".join(args[:3])
        raise RuntimeError(f"{cmd} failed (rc={proc.returncode}): {stderr.decode().strip()}")
    return stdout.decode().strip()


# ───────────────────────────────────────────── iOS Simulator ──

_STANDBY_CLAIM_LOCK = asyncio.Lock()
_WARMING_STANDBY_UDIDS: set[str] = set()
_BG_SIM_TASKS: set[asyncio.Task] = set()
_STANDBY_POOL_ACTIVE: bool = False
_REFILL_LOCKS: dict[tuple[str, str], asyncio.Lock] = {}
_REFILL_PENDING: set[tuple[str, str]] = set()


def _track_bg_task(coro) -> asyncio.Task:
    task = asyncio.create_task(coro)
    _BG_SIM_TASKS.add(task)
    task.add_done_callback(_BG_SIM_TASKS.discard)
    return task


async def _ensure_warmup_stub_app() -> Path | None:
    """Build a tiny iOS-simulator arm64 stub .app once so standby warm-up
    runs a real ``simctl install + uninstall``, priming ``installd`` so
    subsequent user app installs finish in ~0.8 s instead of ~90 s."""
    stub_dir = Path("/tmp/ta-warmup-stub")
    app_dir = stub_dir / "TAWarmup.app"
    exe_path = app_dir / "TAWarmup"
    plist_path = app_dir / "Info.plist"
    if exe_path.exists() and plist_path.exists():
        return app_dir
    try:
        import plistlib

        app_dir.mkdir(parents=True, exist_ok=True)
        src_c = stub_dir / "main.c"
        src_c.write_text("int main(void) { return 0; }\n", encoding="utf-8")
        await _exec(
            "xcrun", "--sdk", "iphonesimulator", "clang",
            "-arch", "arm64", str(src_c), "-o", str(exe_path),
            timeout=20.0,
        )
        os.chmod(exe_path, 0o755)
        plist_data = {
            "CFBundleIdentifier": "com.ta.warmup.stub",
            "CFBundleExecutable": "TAWarmup",
            "CFBundleName": "TAWarmup",
            "CFBundlePackageType": "APPL",
            "CFBundleShortVersionString": "1.0",
            "CFBundleVersion": "1",
            "MinimumOSVersion": "17.0",
            "UIDeviceFamily": [1, 2],
        }
        with plist_path.open("wb") as fh:
            plistlib.dump(plist_data, fh)
        await _exec("codesign", "-f", "-s", "-", str(app_dir), timeout=10.0)
        return app_dir
    except Exception as exc:
        logger.debug("Could not build warmup stub .app: %s", exc)
        return None


class IOSSimulatorManager:
    """Lifecycle manager for a single iOS Simulator instance."""

    def __init__(self, device_identifier: str, runtime_identifier: str) -> None:
        self.device_identifier = device_identifier
        self.runtime_identifier = runtime_identifier
        self.udid: str | None = None
        self._name: str | None = None
        self._already_booted: bool = False

    def warm_template_name(self) -> str:
        dev_slug = self.device_identifier.rsplit(".", 1)[-1]
        rt_slug = self.runtime_identifier.rsplit(".", 1)[-1]
        return f"Markov-warm-{dev_slug}-{rt_slug}"

    def standby_prefix(self) -> str:
        dev_slug = self.device_identifier.rsplit(".", 1)[-1]
        rt_slug = self.runtime_identifier.rsplit(".", 1)[-1]
        return f"TA-warm-standby-{dev_slug}-{rt_slug}-"

    async def _inspect_pool_and_template(self) -> tuple[str | None, str | None]:
        if os.environ.get("TA_USE_WARM_SIM_TEMPLATE", "1").strip().lower() in ("0", "false", "no", "off"):
            return None, None
        try:
            raw = await _exec("xcrun", "simctl", "list", "devices", "-j", timeout=15.0)
            data = json.loads(raw)
        except Exception:
            return None, None
        rt_devices = data.get("devices", {}).get(self.runtime_identifier, [])
        sb_prefix = self.standby_prefix()
        standby_udid: str | None = None
        for d in rt_devices:
            uid = d.get("udid")
            if (
                uid
                and (d.get("name") or "").startswith(sb_prefix)
                and d.get("state") == "Booted"
                and d.get("isAvailable", True)
                and uid not in _WARMING_STANDBY_UDIDS
            ):
                standby_udid = uid
                break
        want_name = self.warm_template_name()
        warm_udid: str | None = None
        for d in rt_devices:
            if d.get("name") == want_name and d.get("state") == "Shutdown" and d.get("isAvailable", True):
                warm_udid = d.get("udid")
                break
        return standby_udid, warm_udid

    async def create(self, run_id: str, suffix: str = "") -> str:
        self._name = f"TA-{run_id[:8]}{suffix}"
        self._already_booted = False
        async with _STANDBY_CLAIM_LOCK:
            standby_udid, warm_udid = await self._inspect_pool_and_template()
            if standby_udid:
                try:
                    await _exec(
                        "xcrun", "simctl", "rename", standby_udid, self._name,
                        timeout=10.0,
                    )
                    self.udid = standby_udid
                    self._already_booted = True
                    logger.info(
                        "Claimed pre-booted standby simulator %s -> %s",
                        standby_udid, self._name,
                    )
                    if _STANDBY_POOL_ACTIVE:
                        self.ensure_standby_pool(self.device_identifier, self.runtime_identifier)
                    return self.udid
                except Exception as exc:
                    logger.warning("Standby simulator claim failed (%s), falling back", exc)
        if warm_udid:
            try:
                self.udid = await _exec(
                    "xcrun", "simctl", "clone", warm_udid, self._name,
                    timeout=45.0,
                )
                logger.info(
                    "Cloned warm template %s -> %s (udid=%s)",
                    warm_udid, self._name, self.udid,
                )
                if _STANDBY_POOL_ACTIVE:
                    self.ensure_standby_pool(self.device_identifier, self.runtime_identifier)
                return self.udid
            except Exception as exc:
                logger.warning("Warm template clone failed (%s), falling back to simctl create", exc)
        self.udid = await _exec(
            "xcrun", "simctl", "create",
            self._name, self.device_identifier, self.runtime_identifier,
            timeout=30.0,
        )
        logger.info("Created iOS simulator %s (udid=%s)", self._name, self.udid)
        if _STANDBY_POOL_ACTIVE:
            self.ensure_standby_pool(self.device_identifier, self.runtime_identifier)
        return self.udid

    @classmethod
    def ensure_standby_pool(
        cls,
        device_identifier: str,
        runtime_identifier: str,
        pool_size: int | None = None,
    ) -> None:
        """Maintain ``pool_size`` pre-booted, installd-warmed standby simulators in the background."""
        global _STANDBY_POOL_ACTIVE
        if not device_identifier or not runtime_identifier:
            return
        target = pool_size if pool_size is not None else int(os.environ.get("TA_WARM_STANDBY_POOL_SIZE", "2"))
        if target <= 0:
            return
        _STANDBY_POOL_ACTIVE = True
        _track_bg_task(cls._refill_standby_pool(device_identifier, runtime_identifier, target))

    @classmethod
    async def warm_default_pool(cls, pool_size: int | None = None) -> int:
        """Pre-boot standby simulators for every ``Markov-warm-*`` template on this host."""
        if os.environ.get("TA_USE_WARM_SIM_TEMPLATE", "1").strip().lower() in ("0", "false", "no", "off"):
            return 0
        try:
            raw = await _exec("xcrun", "simctl", "list", "devices", "-j", timeout=15.0)
            data = json.loads(raw)
        except Exception:
            return 0
        warmed = 0
        for rt_id, devices in data.get("devices", {}).items():
            for d in devices:
                nm = d.get("name") or ""
                dt_id = d.get("deviceTypeIdentifier") or ""
                if (
                    nm.startswith("Markov-warm-")
                    and d.get("state") == "Shutdown"
                    and d.get("isAvailable", True)
                    and dt_id
                    and rt_id
                ):
                    cls.ensure_standby_pool(dt_id, rt_id, pool_size=pool_size)
                    warmed += 1
        return warmed

    @classmethod
    async def _refill_standby_pool(
        cls,
        device_identifier: str,
        runtime_identifier: str,
        pool_size: int,
    ) -> None:
        key = (device_identifier, runtime_identifier)
        _REFILL_PENDING.add(key)
        lock = _REFILL_LOCKS.setdefault(key, asyncio.Lock())
        if lock.locked():
            return
        async with lock:
            while key in _REFILL_PENDING:
                _REFILL_PENDING.discard(key)
                await cls._refill_standby_pool_once(device_identifier, runtime_identifier, pool_size)

    @classmethod
    async def _refill_standby_pool_once(
        cls,
        device_identifier: str,
        runtime_identifier: str,
        pool_size: int,
    ) -> None:
        if True:
            helper = cls(device_identifier, runtime_identifier)
            sb_prefix = helper.standby_prefix()
            want_tpl = helper.warm_template_name()
            try:
                raw = await _exec("xcrun", "simctl", "list", "devices", "-j", timeout=15.0)
                data = json.loads(raw)
            except Exception:
                return
            rt_devices = data.get("devices", {}).get(runtime_identifier, [])
            existing_standbys = [
                d for d in rt_devices
                if (d.get("name") or "").startswith(sb_prefix) and d.get("isAvailable", True)
            ]
            warm_tpl_udid = next(
                (
                    d.get("udid") for d in rt_devices
                    if d.get("name") == want_tpl and d.get("state") == "Shutdown" and d.get("isAvailable", True)
                ),
                None,
            )

            async def _warm_one(udid: str, name: str, already_booted: bool) -> None:
                _WARMING_STANDBY_UDIDS.add(udid)
                try:
                    if not already_booted:
                        await _exec("xcrun", "simctl", "boot", udid, timeout=30.0)
                    await _exec("xcrun", "simctl", "bootstatus", udid, "-b", timeout=120.0)
                    # Pre-warm installd's real staging/signing pipeline so user app install takes <1 s instead of ~90 s.
                    stub_app = await _ensure_warmup_stub_app()
                    if stub_app is not None:
                        await _exec("xcrun", "simctl", "install", udid, str(stub_app), timeout=180.0)
                        try:
                            await _exec("xcrun", "simctl", "uninstall", udid, "com.ta.warmup.stub", timeout=30.0)
                        except Exception:
                            pass
                    else:
                        await _exec("xcrun", "simctl", "listapps", udid, timeout=120.0)
                    logger.info("Standby simulator ready and warm: %s (%s)", name, udid)
                except Exception as exc:
                    logger.warning("Standby simulator warm-up failed for %s (%s): %s", name, udid, exc)
                finally:
                    _WARMING_STANDBY_UDIDS.discard(udid)

            # Boot & warm any existing Shutdown standby devices first
            ready_or_warming = 0
            for d in existing_standbys:
                uid = d.get("udid")
                nm = d.get("name") or sb_prefix
                if not uid:
                    continue
                ready_or_warming += 1
                if d.get("state") != "Booted":
                    await _warm_one(uid, nm, already_booted=False)

            # Create missing standby slots up to pool_size
            slot_idx = len(existing_standbys)
            while ready_or_warming < pool_size:
                nm = f"{sb_prefix}{slot_idx}-{os.getpid()}"
                slot_idx += 1
                ready_or_warming += 1
                try:
                    if warm_tpl_udid:
                        new_udid = await _exec("xcrun", "simctl", "clone", warm_tpl_udid, nm, timeout=45.0)
                    else:
                        new_udid = await _exec(
                            "xcrun", "simctl", "create", nm, device_identifier, runtime_identifier, timeout=30.0,
                        )
                    await _warm_one(new_udid, nm, already_booted=False)
                except Exception as exc:
                    logger.warning("Could not provision standby simulator %s: %s", nm, exc)
                    break

    async def clone_from(self, baseline_udid: str, run_id: str) -> str:
        """PER-162: clone a pre-configured baseline simulator.

        ``xcrun simctl clone`` produces a brand-new simulator with a
        fresh UDID but copies the source's keychain, NSUserDefaults
        and Application Support tree — including the installed app
        and any session it had open. The operator pre-configures the
        baseline manually (boots a sim, installs the app, taps
        through onboarding, logs in, grants permissions), then every
        clone starts in the authorised zone. No fresh login flow per
        run, no anti-fraud bans on banking apps that lock devices
        after N failed login attempts, and post-login scenarios
        (transfers, history, profile) actually reach the screens
        they're supposed to test.

        Requires the source UDID to be **shut down** (simctl
        requirement). Worker pre-shuts it via the simulator-bridge
        before issuing claim_next; we double-check here so a
        forgotten ``simctl boot baseline`` doesn't surface as a
        cryptic Cocoa error.
        """
        self._name = f"TA-{run_id[:8]}"
        # Belt-and-suspenders: shutdown is idempotent on
        # already-stopped sims, so this is safe even when the source
        # is cold.
        try:
            await _exec(
                "xcrun", "simctl", "shutdown", baseline_udid, timeout=10.0,
            )
        except Exception:
            pass
        self.udid = await _exec(
            "xcrun", "simctl", "clone", baseline_udid, self._name,
            timeout=120.0,  # cloning a 3-5 GB sim takes a while
        )
        logger.info(
            "Cloned baseline %s → %s (udid=%s)",
            baseline_udid, self._name, self.udid,
        )
        return self.udid

    async def boot(self) -> str | None:
        assert self.udid
        if not self._already_booted:
            await _exec("xcrun", "simctl", "boot", self.udid, timeout=30.0)
            # Wait for full boot (bootstatus -b blocks until ready)
            await _exec(
                "xcrun", "simctl", "bootstatus", self.udid, "-b",
                timeout=120.0,
            )
        # Open Simulator.app GUI so the window is visible for SimMirror
        # and the user can see what's happening. Without this, simctl boot
        # runs headless and ScreenCaptureKit can't find the window.
        try:
            await _exec("open", "-g", "-a", "Simulator", timeout=2.5)
            if not self._already_booted:
                await asyncio.sleep(0.3)
        except Exception:
            logger.debug("Simulator.app GUI open skipped (HeadlessSimMirror handles headless capture)")
        logger.info("Simulator %s booted (pre_booted=%s)", self.udid, self._already_booted)
        return self.udid

    async def install(self, app_path: str) -> None:
        assert self.udid
        if not Path(app_path).exists():
            raise FileNotFoundError(f"App not found: {app_path}")
        await _exec(
            "xcrun", "simctl", "install", self.udid, app_path,
            timeout=180.0,
        )
        logger.info("Installed %s on %s", Path(app_path).name, self.udid)

    async def launch(self, bundle_id: str) -> None:
        assert self.udid
        result = await _exec(
            "xcrun", "simctl", "launch", self.udid, bundle_id,
            timeout=15.0,
        )
        logger.info("Launched %s: %s", bundle_id, result)

    async def shutdown(self) -> None:
        if not self.udid:
            return
        try:
            await _exec("xcrun", "simctl", "shutdown", self.udid, timeout=15.0)
            logger.info("Simulator %s shut down", self.udid)
        except Exception:
            logger.debug("shutdown failed for %s (may already be off)", self.udid)

    async def delete(self) -> None:
        if not self.udid:
            return
        try:
            await _exec("xcrun", "simctl", "delete", self.udid, timeout=15.0)
            logger.info("Simulator %s deleted", self.udid)
        except Exception:
            logger.warning("Failed to delete simulator %s", self.udid)

    async def cleanup(self) -> None:
        """Shutdown + delete, swallowing errors. Call from finally blocks."""
        await self.shutdown()
        await self.delete()

    def schedule_cleanup(self) -> asyncio.Task:
        """Non-blocking background teardown so run completion is not delayed by ~13 s."""
        return _track_bg_task(self.cleanup())

    # ── static discovery ──

    @staticmethod
    async def list_runtimes() -> list[dict[str, str]]:
        raw = await _exec("xcrun", "simctl", "list", "runtimes", "-j", timeout=30.0)
        data = json.loads(raw)
        return [
            {
                "name": r["name"],
                "identifier": r["identifier"],
                "platform": "ios",
            }
            for r in data.get("runtimes", [])
            if r.get("platform") == "iOS" and r.get("isAvailable", False)
        ]

    @staticmethod
    async def list_device_types() -> list[dict[str, str]]:
        raw = await _exec("xcrun", "simctl", "list", "devicetypes", "-j", timeout=30.0)
        data = json.loads(raw)
        return [
            {
                "name": dt["name"],
                "identifier": dt["identifier"],
                "platform": "ios",
            }
            for dt in data.get("devicetypes", [])
            if "iPhone" in dt.get("name", "") or "iPad" in dt.get("name", "")
        ]

    @staticmethod
    async def cleanup_orphans() -> int:
        """Delete any TA-* simulators left from crashed runs."""
        raw = await _exec("xcrun", "simctl", "list", "devices", "-j", timeout=30.0)
        data = json.loads(raw)
        count = 0
        for runtime, devices in data.get("devices", {}).items():
            for d in devices:
                name = d.get("name", "")
                if name.startswith("TA-") and not name.startswith("TA-warm-"):
                    try:
                        udid = d["udid"]
                        if d.get("state") == "Booted":
                            await _exec("xcrun", "simctl", "shutdown", udid, timeout=10.0)
                        await _exec("xcrun", "simctl", "delete", udid, timeout=10.0)
                        count += 1
                        logger.info("Cleaned up orphan simulator %s (%s)", d["name"], udid)
                    except Exception:
                        logger.warning("Failed to clean orphan %s", d.get("name"))
        return count


# ──────────────────────────────────── Android Emulator ──

class AndroidEmulatorManager:
    """Lifecycle manager for a single Android Virtual Device."""

    def __init__(self, device_name: str, system_image: str) -> None:
        self.device_name = device_name      # e.g. "pixel_9_pro_xl"
        self.system_image = system_image    # e.g. "system-images;android-36;google_apis_playstore;arm64-v8a"
        self.avd_name: str | None = None
        self.serial: str | None = None      # e.g. "emulator-5554"
        self._emulator_proc: asyncio.subprocess.Process | None = None

    def _adb_cmd(self, *args: str) -> list[str]:
        adb = self._sdk_tool("adb")
        return [adb, "-s", self.serial, *args] if self.serial else [adb, *args]

    async def _list_adb_serials(self) -> set[str]:
        adb = self._sdk_tool("adb")
        try:
            out = await _exec(adb, "devices", timeout=10.0)
        except Exception:
            return set()
        serials: set[str] = set()
        for line in out.splitlines()[1:]:
            parts = line.split()
            if len(parts) >= 2 and parts[1] in ("device", "offline", "bootloader"):
                serials.add(parts[0])
        return serials

    def _sdk_tool(self, name: str) -> str:
        """Resolve path to an Android SDK tool."""
        candidates = [
            f"{ANDROID_SDK}/cmdline-tools/latest/bin/{name}",
            f"{ANDROID_SDK}/tools/bin/{name}",
            f"{ANDROID_SDK}/platform-tools/{name}",
            f"{ANDROID_SDK}/emulator/{name}",
        ]
        for c in candidates:
            if Path(c).exists():
                return c
        return name  # hope it's on PATH

    async def create(self, run_id: str) -> str:
        self.avd_name = f"TA-{run_id[:8]}"
        avdmanager = self._sdk_tool("avdmanager")
        await _exec(
            avdmanager, "create", "avd",
            "-n", self.avd_name,
            "-k", self.system_image,
            "-d", self.device_name,
            "--force",
            timeout=60.0,
            env={"ANDROID_HOME": ANDROID_SDK, "ANDROID_SDK_ROOT": ANDROID_SDK},
        )
        logger.info("Created AVD %s (device=%s, image=%s)", self.avd_name, self.device_name, self.system_image)
        return self.avd_name

    async def boot(self) -> str:
        assert self.avd_name
        import sys as _sys

        before_serials = await self._list_adb_serials()
        # API 35–37 require GLES 3.1, while macOS -gpu host exposes only GLES 3.0
        # and deadlocks SurfaceFlinger; swiftshader_indirect provides GLES 3.1
        # reliably on both macOS and headless Linux servers.
        gpu_mode = os.environ.get("TA_ANDROID_GPU", "swiftshader_indirect")
        emulator = self._sdk_tool("emulator")
        self._emulator_proc = await asyncio.create_subprocess_exec(
            emulator,
            "-avd", self.avd_name,
            "-no-window",
            "-no-audio",
            "-no-boot-anim",
            "-gpu", gpu_mode,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            env={**os.environ, "ANDROID_HOME": ANDROID_SDK, "ANDROID_SDK_ROOT": ANDROID_SDK},
        )
        logger.info("Emulator process started (pid=%s, gpu=%s)", self._emulator_proc.pid, gpu_mode)

        # Discover the newly spawned emulator-55xx serial so parallel emulators never collide.
        for _ in range(30):
            now_serials = await self._list_adb_serials()
            diff = sorted(s for s in (now_serials - before_serials) if s.startswith("emulator-"))
            if diff:
                self.serial = diff[0]
                break
            await asyncio.sleep(1.0)
        if not self.serial:
            now_serials = sorted(s for s in await self._list_adb_serials() if s.startswith("emulator-"))
            if len(now_serials) == 1:
                self.serial = now_serials[0]

        await _exec(*self._adb_cmd("wait-for-device"), timeout=120.0)

        # Poll sys.boot_completed
        for _ in range(60):
            try:
                result = await _exec(
                    *self._adb_cmd("shell", "getprop", "sys.boot_completed"),
                    timeout=5.0,
                )
                if result.strip() == "1":
                    logger.info("AVD %s fully booted on %s", self.avd_name, self.serial or "default")
                    return self.serial or self.avd_name
            except Exception:
                pass
            await asyncio.sleep(2)
        raise RuntimeError(f"AVD {self.avd_name} did not finish booting within 120s")

    async def install(self, apk_path: str) -> None:
        if not Path(apk_path).exists():
            raise FileNotFoundError(f"APK not found: {apk_path}")
        await _exec(*self._adb_cmd("install", "-r", apk_path), timeout=60.0)
        logger.info("Installed %s on %s", Path(apk_path).name, self.serial or self.avd_name)

    async def launch(self, package: str) -> None:
        # Find the launcher activity
        try:
            dump = await _exec(
                *self._adb_cmd("shell", "cmd", "package", "resolve-activity", "--brief", package),
                timeout=10.0,
            )
            # Output format: "priority=0 preferredOrder=0 ...\ncom.example/.MainActivity"
            activity = dump.strip().split("\n")[-1].strip()
        except Exception:
            # Fallback: launch via monkey
            await _exec(
                *self._adb_cmd("shell", "monkey", "-p", package, "-c", "android.intent.category.LAUNCHER", "1"),
                timeout=10.0,
            )
            logger.info("Launched %s via monkey", package)
            return
        await _exec(
            *self._adb_cmd("shell", "am", "start", "-n", activity),
            timeout=10.0,
        )
        logger.info("Launched %s (%s)", package, activity)

    async def shutdown(self) -> None:
        if self._emulator_proc and self._emulator_proc.returncode is None:
            try:
                await _exec(*self._adb_cmd("emu", "kill"), timeout=10.0)
            except Exception:
                try:
                    self._emulator_proc.kill()
                except Exception:
                    pass
            try:
                await asyncio.wait_for(self._emulator_proc.wait(), timeout=10.0)
            except asyncio.TimeoutError:
                pass
            logger.info("Emulator process stopped")

    async def delete(self) -> None:
        if not self.avd_name:
            return
        try:
            avdmanager = self._sdk_tool("avdmanager")
            await _exec(
                avdmanager, "delete", "avd", "-n", self.avd_name,
                timeout=15.0,
                env={"ANDROID_HOME": ANDROID_SDK, "ANDROID_SDK_ROOT": ANDROID_SDK},
            )
            logger.info("AVD %s deleted", self.avd_name)
        except Exception:
            logger.warning("Failed to delete AVD %s", self.avd_name)

    async def cleanup(self) -> None:
        """Shutdown + delete, swallowing errors. Call from finally blocks."""
        await self.shutdown()
        await self.delete()

    def schedule_cleanup(self) -> asyncio.Task:
        """Non-blocking background teardown so run completion is not delayed by ~13 s."""
        return _track_bg_task(self.cleanup())

    # ── static discovery ──

    @staticmethod
    async def list_system_images() -> list[dict[str, str]]:
        """List installed Android system images (for admin device config)."""
        sdkmanager = f"{ANDROID_SDK}/cmdline-tools/latest/bin/sdkmanager"
        if not Path(sdkmanager).exists():
            return []
        try:
            raw = await _exec(sdkmanager, "--list", timeout=30.0)
        except Exception:
            return []

        images: list[dict[str, str]] = []
        for line in raw.splitlines():
            line = line.strip()
            if line.startswith("system-images;") and "google" in line.lower():
                parts = line.split("|")
                identifier = parts[0].strip()
                # Parse "system-images;android-36;google_apis_playstore;arm64-v8a"
                segments = identifier.split(";")
                if len(segments) >= 2:
                    api = segments[1].replace("android-", "Android ")
                    images.append({
                        "name": api,
                        "identifier": identifier,
                        "platform": "android",
                    })
        return images

    @staticmethod
    async def list_device_types() -> list[dict[str, str]]:
        """List available Android device definitions."""
        avdmanager = f"{ANDROID_SDK}/cmdline-tools/latest/bin/avdmanager"
        if not Path(avdmanager).exists():
            return []
        try:
            raw = await _exec(
                avdmanager, "list", "device", "-c",
                timeout=15.0,
                env={"ANDROID_HOME": ANDROID_SDK, "ANDROID_SDK_ROOT": ANDROID_SDK},
            )
        except Exception:
            return []

        devices: list[dict[str, str]] = []
        for line in raw.splitlines():
            name = line.strip()
            if name:
                # avdmanager outputs device identifiers like "pixel_9_pro_xl"
                friendly = name.replace("_", " ").title()
                devices.append({
                    "name": friendly,
                    "identifier": name,
                    "platform": "android",
                })
        return devices

    @staticmethod
    async def cleanup_orphans() -> int:
        """Delete any TA-* AVDs left from crashed runs."""
        avdmanager = f"{ANDROID_SDK}/cmdline-tools/latest/bin/avdmanager"
        if not Path(avdmanager).exists():
            return 0
        try:
            raw = await _exec(
                avdmanager, "list", "avd", "-c",
                timeout=15.0,
                env={"ANDROID_HOME": ANDROID_SDK, "ANDROID_SDK_ROOT": ANDROID_SDK},
            )
        except Exception:
            return 0

        count = 0
        for line in raw.splitlines():
            name = line.strip()
            if name.startswith("TA-"):
                try:
                    await _exec(
                        avdmanager, "delete", "avd", "-n", name,
                        timeout=15.0,
                        env={"ANDROID_HOME": ANDROID_SDK, "ANDROID_SDK_ROOT": ANDROID_SDK},
                    )
                    count += 1
                    logger.info("Cleaned up orphan AVD %s", name)
                except Exception:
                    logger.warning("Failed to clean orphan AVD %s", name)
        return count
