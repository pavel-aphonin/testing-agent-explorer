"""Hardware tier profiles & macOS capability telemetry for local execution.

Defines the three v0.16.0 local Mac runtime profiles:
  * ``core_only``  («Только ядро · 16+ ГБ»)         — deterministic PUCT + Go-Explore, 0 LLM, <250 MB RAM
  * ``compact_ai`` («Компактный AI · 16–24 ГБ»)     — single compact multimodal model (gemma-4-e4b)
  * ``full_ai``    («Только AI · 13 ролей · 36+ ГБ») — all 13 bus roles in-process over memory://
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import platform
import shutil
import socket
import subprocess
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import httpx

from explorer import __version__

logger = logging.getLogger("explorer.profiles")

DEFAULT_LLM_URL = "http://127.0.0.1:8080"

PROTECTED_UDID_PREFIXES: tuple[str, ...] = (
    "92002923-",
    "9202a70d-",
    "00505e35-",
    "e8293292-",
)

PROTECTED_NAME_PREFIXES: tuple[str, ...] = (
    "food_",
    "food-",
    "codex_",
    "codex-",
)

PROTECTED_NAME_SUBSTRINGS: tuple[str, ...] = (
    "qa еда",
    "qa_еда",
    "qa-еда",
    "еда qa",
    "qa food",
    "qa_food",
    "qa-food",
    "food qa",
    "food_qa",
    "food-qa",
    "pixel_10_pro_xl",
    "pixel 10 pro xl",
    "pixel-10-pro-xl",
)


class ProfileMode(StrEnum):
    CORE_ONLY = "core_only"
    COMPACT_AI = "compact_ai"
    FULL_AI = "full_ai"


@dataclass(frozen=True)
class HardwareProfile:
    """Execution parameters and capability contract for a hardware tier."""

    mode: ProfileMode
    label_ru: str
    supported_modes: tuple[str, ...]
    min_ram_gb: int
    requires_llm: bool
    start_bus_runners: bool
    use_bus: bool
    default_model: str | None = None
    bus_runner_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_mode": self.mode.value,
            "label_ru": self.label_ru,
            "supported_modes": list(self.supported_modes),
            "min_ram_gb": self.min_ram_gb,
            "requires_llm": self.requires_llm,
            "start_bus_runners": self.start_bus_runners,
            "use_bus": self.use_bus,
            "default_model": self.default_model,
            "bus_runner_count": self.bus_runner_count,
        }


PROFILES: dict[ProfileMode, HardwareProfile] = {
    ProfileMode.CORE_ONLY: HardwareProfile(
        mode=ProfileMode.CORE_ONLY,
        label_ru="Только ядро · 16+ ГБ",
        supported_modes=("deterministic",),
        min_ram_gb=16,
        requires_llm=False,
        start_bus_runners=False,
        use_bus=False,
        default_model=None,
        bus_runner_count=0,
    ),
    ProfileMode.COMPACT_AI: HardwareProfile(
        mode=ProfileMode.COMPACT_AI,
        label_ru="Компактный AI · 16–24 ГБ",
        supported_modes=("deterministic", "hybrid", "llm_only"),
        min_ram_gb=16,
        requires_llm=True,
        start_bus_runners=False,
        use_bus=False,
        default_model="gemma-4-e4b",
        bus_runner_count=0,
    ),
    ProfileMode.FULL_AI: HardwareProfile(
        mode=ProfileMode.FULL_AI,
        label_ru="Только AI · 13 ролей · 36+ ГБ",
        supported_modes=("deterministic", "hybrid", "llm_only"),
        min_ram_gb=36,
        requires_llm=True,
        start_bus_runners=True,
        use_bus=True,
        default_model="gemma-4-e4b",
        bus_runner_count=13,
    ),
}


def is_protected_device(name: str | None = None, udid: str | None = None) -> bool:
    """Return True if a Simulator or AVD is protected and must NEVER be touched or booted."""
    if udid:
        low_udid = udid.strip().lower()
        if any(low_udid.startswith(pref) for pref in PROTECTED_UDID_PREFIXES):
            return True
    if name:
        low_name = name.strip().lower()
        if any(low_name.startswith(pref) for pref in PROTECTED_NAME_PREFIXES):
            return True
        if any(token in low_name for token in PROTECTED_NAME_SUBSTRINGS):
            return True
    return False


def get_profile(profile_mode: str | ProfileMode) -> HardwareProfile:
    """Return the ``HardwareProfile`` for an explicit profile mode name."""
    if isinstance(profile_mode, ProfileMode):
        return PROFILES[profile_mode]
    norm = str(profile_mode).strip().lower()
    return PROFILES[ProfileMode(norm)]


def resolve_profile(
    requested: str | ProfileMode | None = "auto",
    *,
    ram_gb: int | float = 0,
    llm_reachable: bool = False,
) -> HardwareProfile:
    """Resolve ``requested`` profile (or ``auto`` based on host RAM & LLM reachability)."""
    if isinstance(requested, ProfileMode):
        return PROFILES[requested]
    norm = (requested or "auto").strip().lower()
    if norm and norm != "auto":
        return PROFILES[ProfileMode(norm)]

    if ram_gb >= 36 and llm_reachable:
        return PROFILES[ProfileMode.FULL_AI]
    if ram_gb >= 16 and llm_reachable:
        return PROFILES[ProfileMode.COMPACT_AI]
    return PROFILES[ProfileMode.CORE_ONLY]


def apply_profile_env(
    profile: HardwareProfile,
    *,
    llm_url: str = DEFAULT_LLM_URL,
    environ: dict[str, str] | None = None,
) -> dict[str, str]:
    """Apply environment flags required by ``profile`` (returns updated vars)."""
    target_env = os.environ if environ is None else environ
    applied: dict[str, str] = {"TA_PROFILE_MODE": profile.mode.value}

    if profile.mode is ProfileMode.CORE_ONLY:
        applied["TA_USE_BUS"] = "0"
        applied["TA_BUS_MODE"] = "0"
        applied["TA_EPISODIC_MEMORY"] = "0"
    elif profile.mode is ProfileMode.COMPACT_AI:
        applied["TA_LLM_BASE_URL"] = llm_url
        if not target_env.get("TA_LLM_MODEL_NAME") and profile.default_model:
            applied["TA_LLM_MODEL_NAME"] = profile.default_model
        # Compact AI uses the direct loop by default, or lightweight memory bus if explicitly requested
        existing_bus = target_env.get("TA_BUS_MODE", "").strip().lower()
        existing_redis = target_env.get("TA_REDIS_URL", "").strip()
        if existing_bus == "memory":
            applied["TA_USE_BUS"] = "1"
            applied["TA_BUS_MODE"] = "memory"
            if not existing_redis:
                applied["TA_REDIS_URL"] = "memory://"
        else:
            applied["TA_USE_BUS"] = "0"
            applied["TA_BUS_MODE"] = "0"
        if "TA_EPISODIC_MEMORY" not in target_env:
            applied["TA_EPISODIC_MEMORY"] = "0"
    else:  # FULL_AI
        applied["TA_LLM_BASE_URL"] = llm_url
        if not target_env.get("TA_LLM_MODEL_NAME") and profile.default_model:
            applied["TA_LLM_MODEL_NAME"] = profile.default_model
        applied["TA_USE_BUS"] = "1"
        existing_bus = target_env.get("TA_BUS_MODE", "").strip().lower()
        existing_redis = target_env.get("TA_REDIS_URL", "").strip()
        has_real_redis_url = existing_redis.startswith(("redis://", "rediss://", "unix://"))
        if existing_bus in ("redis", "1") and (has_real_redis_url or not existing_redis):
            applied["TA_BUS_MODE"] = "1"
        elif has_real_redis_url and existing_bus != "memory":
            applied["TA_BUS_MODE"] = "1"
        else:
            applied["TA_BUS_MODE"] = "memory"
            if not existing_redis:
                applied["TA_REDIS_URL"] = "memory://"
        if "TA_EPISODIC_MEMORY" not in target_env:
            applied["TA_EPISODIC_MEMORY"] = "0"

    target_env.update(applied)
    return applied


def _run_cmd_quiet(*args: str, timeout: float = 5.0) -> str | None:
    try:
        res = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        pass
    return None


def detect_os_info() -> str:
    mac_release, _, mac_arch = platform.mac_ver()
    if mac_release:
        arch = mac_arch or platform.machine() or "arm64"
        return f"macOS {mac_release} ({arch})"
    return f"{platform.system()} {platform.release()} ({platform.machine()})"


def detect_chip_name() -> str:
    brand = _run_cmd_quiet("sysctl", "-n", "machdep.cpu.brand_string", timeout=2.0)
    if brand:
        return brand
    return platform.processor() or platform.machine() or "Apple Silicon"


def detect_ram_gb() -> int:
    raw = _run_cmd_quiet("sysctl", "-n", "hw.memsize", timeout=2.0)
    if raw:
        try:
            mem_bytes = int(raw)
            if mem_bytes > 0:
                return max(1, int(round(mem_bytes / (1024**3))))
        except ValueError:
            pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if isinstance(pages, int) and isinstance(page_size, int) and pages > 0 and page_size > 0:
            return max(1, int(round((pages * page_size) / (1024**3))))
    except (AttributeError, ValueError, OSError):
        pass
    return 16


def detect_xcode_info() -> tuple[bool, str | None]:
    xcode_path = _run_cmd_quiet("xcode-select", "-p", timeout=3.0)
    if xcode_path and Path(xcode_path).exists():
        return True, xcode_path
    app_bundle = Path("/Applications/Xcode.app/Contents/Developer")
    if app_bundle.exists():
        return True, str(app_bundle)
    return False, None


def detect_ios_simulators() -> list[dict[str, Any]]:
    """Read-only discovery of available iOS Simulators, excluding all protected devices."""
    raw = _run_cmd_quiet("xcrun", "simctl", "list", "devices", "available", "-j", timeout=8.0)
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return []

    simulators: list[dict[str, Any]] = []
    for runtime_id, devices in (data.get("devices") or {}).items():
        if "iOS" not in runtime_id and "ios" not in runtime_id.lower():
            continue
        for dev in devices or []:
            if not dev.get("isAvailable", True):
                continue
            name = str(dev.get("name") or "")
            udid = str(dev.get("udid") or "")
            if not udid or is_protected_device(name=name, udid=udid):
                continue
            # Also exclude internal warm-pool temporary standbys from user-facing inventory
            if name.startswith("TA-warm-"):
                continue
            simulators.append(
                {
                    "udid": udid,
                    "name": name,
                    "state": str(dev.get("state") or "Shutdown"),
                    "runtime": runtime_id,
                    "device_type": str(dev.get("deviceTypeIdentifier") or ""),
                }
            )
    return simulators


def detect_android_avds() -> list[str]:
    """Read-only discovery of Android AVDs, excluding all protected devices."""
    names: list[str] = []
    avd_dir = Path(os.environ.get("ANDROID_AVD_HOME", Path.home() / ".android" / "avd"))
    if avd_dir.is_dir():
        for ini_path in sorted(avd_dir.glob("*.ini")):
            avd_name = ini_path.stem
            if avd_name and not avd_name.startswith("TA-") and not is_protected_device(name=avd_name):
                names.append(avd_name)
        if names:
            return names

    sdk = os.environ.get("ANDROID_HOME") or os.environ.get(
        "ANDROID_SDK_ROOT", os.path.expanduser("~/Library/Android/sdk")
    )
    candidates = [
        str(Path(sdk) / "emulator" / "emulator"),
        shutil.which("emulator") or "",
    ]
    for emu_bin in candidates:
        if not emu_bin or not Path(emu_bin).exists():
            continue
        out = _run_cmd_quiet(emu_bin, "-list-avds", timeout=5.0)
        if out:
            for line in out.splitlines():
                avd_name = line.strip()
                if (
                    avd_name
                    and not avd_name.startswith(("INFO", "WARNING", "TA-"))
                    and not is_protected_device(name=avd_name)
                ):
                    names.append(avd_name)
            break
    return names


def probe_llm_server(llm_url: str = DEFAULT_LLM_URL, timeout: float = 1.2) -> tuple[bool, list[str]]:
    """Probe local ``llama-server`` (/health and /v1/models) without system proxy interference."""
    base = (llm_url or DEFAULT_LLM_URL).rstrip("/")
    models: list[str] = []
    reachable = False
    try:
        with httpx.Client(timeout=timeout, trust_env=False) as client:
            try:
                resp = client.get(f"{base}/v1/models")
                if resp.status_code == 200:
                    reachable = True
                    body = resp.json()
                    for item in body.get("data") or []:
                        mid = item.get("id") if isinstance(item, dict) else None
                        if mid:
                            models.append(str(mid))
                    return True, models
            except Exception:
                pass
            resp_h = client.get(f"{base}/health")
            if resp_h.status_code < 500:
                reachable = True
    except Exception:
        reachable = False
    return reachable, models


def detect_host_telemetry(
    profile_mode: str | ProfileMode = "auto",
    *,
    llm_url: str | None = None,
) -> dict[str, Any]:
    """Detect Mac hardware specs, safe Simulator/AVD inventory, LLM status, and resolved profile."""
    effective_llm_url = (
        llm_url
        or os.environ.get("TA_LLM_BASE_URL")
        or DEFAULT_LLM_URL
    ).rstrip("/")

    hostname = socket.gethostname()
    os_info = detect_os_info()
    chip_name = detect_chip_name()
    ram_gb = detect_ram_gb()
    xcode_ok, xcode_path = detect_xcode_info()
    ios_sims = detect_ios_simulators() if xcode_ok else []
    android_avds = detect_android_avds()
    llm_ok, llm_models = probe_llm_server(effective_llm_url)

    profile = resolve_profile(
        profile_mode,
        ram_gb=ram_gb,
        llm_reachable=llm_ok,
    )

    bus_mode = (
        "memory"
        if profile.start_bus_runners
        and os.environ.get("TA_BUS_MODE", "memory").strip().lower() != "redis"
        else ("redis" if profile.start_bus_runners else "none")
    )

    capabilities: dict[str, Any] = {
        "agent_version": __version__,
        "profile_label": profile.label_ru,
        "xcode_available": xcode_ok,
        "xcode_path": xcode_path,
        "ios_simulators": ios_sims,
        "ios_simulator_count": len(ios_sims),
        "android_avds": android_avds,
        "android_avd_count": len(android_avds),
        "llm_reachable": llm_ok,
        "llm_url": effective_llm_url,
        "llm_models": llm_models,
        "bus_mode": bus_mode,
        "bus_runners": profile.bus_runner_count,
    }

    return {
        "profile_mode": profile.mode.value,
        "supported_modes": list(profile.supported_modes),
        "hostname": hostname,
        "os_info": os_info,
        "chip_name": chip_name,
        "ram_gb": ram_gb,
        "capabilities": capabilities,
    }


async def detect_host_telemetry_async(
    profile_mode: str | ProfileMode = "auto",
    *,
    llm_url: str | None = None,
) -> dict[str, Any]:
    """Non-blocking async wrapper around ``detect_host_telemetry``."""
    return await asyncio.to_thread(
        detect_host_telemetry,
        profile_mode,
        llm_url=llm_url,
    )


def build_claim_payload(telemetry: dict[str, Any]) -> dict[str, Any]:
    """Extract the canonical ``POST /api/internal/runs/claim`` payload from host telemetry."""
    return {
        "profile_mode": telemetry["profile_mode"],
        "supported_modes": list(telemetry["supported_modes"]),
        "hostname": telemetry["hostname"],
        "os_info": telemetry["os_info"],
        "chip_name": telemetry["chip_name"],
        "ram_gb": int(telemetry["ram_gb"]),
        "capabilities": dict(telemetry.get("capabilities") or {}),
    }
