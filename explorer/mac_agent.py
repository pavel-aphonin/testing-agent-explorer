"""Unified single-process macOS Agent Daemon CLI (`python3 -m explorer.mac_agent`).

Lightweight local execution runtime spawned by the SwiftUI macOS Liquid Glass app:
  * Zero Docker & Zero Redis required (`memory://` in-process event bus)
  * Auto-detects Apple Silicon hardware tier (`core_only` | `compact_ai` | `full_ai`)
  * Spins up all 13 `RoleRunner` coroutines in-process when `full_ai` is active
  * Streams structured single-line JSON telemetry events (`--json-events`) to stdout
  * Runs 10-second telemetry heartbeats + simulator inventory + claim/execute loop
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, TextIO

import explorer.profiles as _profiles
from explorer import __version__
from explorer.profiles import (
    DEFAULT_LLM_URL,
    HardwareProfile,
    ProfileMode,
    apply_profile_env,
    build_claim_payload,
    get_profile,
)

logger = logging.getLogger("explorer.mac_agent")

DEFAULT_MAC_BACKEND_URL = "http://127.0.0.1:8000"
DEFAULT_MAC_CACHE_DIR = "~/Library/Application Support/Markov/cache"
DEFAULT_HEARTBEAT_INTERVAL_SEC = 10.0
DEFAULT_POLL_INTERVAL_SEC = 3.0

VALID_JSON_EVENTS: frozenset[str] = frozenset(
    {
        "agent_ready",
        "heartbeat_ok",
        "heartbeat_error",
        "run_claimed",
        "run_event",
        "run_completed",
        "run_failed",
    }
)


def format_json_event(event_name: str, payload: dict[str, Any] | None = None) -> str:
    """Format a single-line JSON telemetry event for the SwiftUI macOS host app."""
    record: dict[str, Any] = {
        "event": event_name,
        "type": event_name,
        "ts": round(time.time(), 3),
        "version": __version__,
    }
    if payload:
        for k, v in payload.items():
            if k not in ("event", "ts", "version"):
                record[k] = v
    return json.dumps(record, ensure_ascii=False, separators=(",", ":"))


class JsonEventEmitter:
    """Writes single-line JSON status events to ``stdout`` with ``flush=True``."""

    def __init__(self, enabled: bool = False, stream: TextIO | None = None) -> None:
        self.enabled = enabled
        self._stream = stream if stream is not None else sys.stdout

    def emit(self, event_name: str, payload: dict[str, Any] | None = None) -> str:
        line = format_json_event(event_name, payload)
        if self.enabled:
            print(line, file=self._stream, flush=True)
        return line


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m explorer.mac_agent",
        description="Markov v0.16.0 unified macOS local execution agent (Zero-Docker / Zero-Redis)",
    )
    parser.add_argument(
        "--backend-url",
        default=os.environ.get("TA_BACKEND_URL", DEFAULT_MAC_BACKEND_URL),
        help="Backend URL (Vercel Cloud or local server; default: %(default)s)",
    )
    parser.add_argument(
        "--token",
        "--worker-token",
        dest="token",
        default=os.environ.get("TA_WORKER_TOKEN", ""),
        help="Agent authentication token (mkv_live_... or legacy worker token)",
    )
    parser.add_argument(
        "--profile",
        choices=("auto", "core_only", "compact_ai", "full_ai"),
        default=os.environ.get("TA_PROFILE", "auto"),
        help="Hardware execution tier (default: %(default)s)",
    )
    parser.add_argument(
        "--llm-url",
        default=os.environ.get("TA_LLM_BASE_URL", DEFAULT_LLM_URL),
        help="Local llama-server base URL (default: %(default)s)",
    )
    parser.add_argument(
        "--mirror-port",
        type=int,
        default=int(os.environ.get("TA_SIM_MIRROR_PORT", "9999")),
        help="Local SimMirror HTTP port (default: %(default)s)",
    )
    parser.add_argument(
        "--cache-dir",
        default=os.environ.get("TA_CACHE_DIR", DEFAULT_MAC_CACHE_DIR),
        help="Local cache directory for downloaded app archives (default: %(default)s)",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=DEFAULT_POLL_INTERVAL_SEC,
        help="Seconds between run claim polls when idle (default: %(default)s)",
    )
    parser.add_argument(
        "--heartbeat-interval",
        type=float,
        default=DEFAULT_HEARTBEAT_INTERVAL_SEC,
        help="Seconds between telemetry heartbeats (default: %(default)s)",
    )
    parser.add_argument(
        "--json-events",
        action="store_true",
        help="Emit single-line JSON telemetry events to stdout with flush=True",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging on stderr",
    )
    return parser


def _configure_logging(verbose: bool = False) -> None:
    """Route all human/diagnostic logs to stderr so stdout stays pure for --json-events."""
    for noisy in ("httpcore", "httpx", "asyncio", "PIL", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    level = logging.DEBUG if verbose else logging.INFO
    handler = logging.StreamHandler(stream=sys.stderr)
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    root = logging.getLogger()
    for existing in list(root.handlers):
        root.removeHandler(existing)
    root.addHandler(handler)
    root.setLevel(level)


async def start_inprocess_bus_runners(
    backend_url: str,
    worker_token: str,
    stop_event: asyncio.Event,
    *,
    bus_url: str | None = None,
) -> list[asyncio.Task[None]]:
    """Spin up all 13 ``RoleRunner`` coroutines inside the active asyncio loop."""
    from explorer.bus.runner import ROLE_WIRING, RoleRunner

    runners = [
        RoleRunner(
            role,
            backend_url=backend_url,
            worker_token=worker_token,
            bus_url=bus_url,
        )
        for role in ROLE_WIRING
    ]
    tasks: list[asyncio.Task[None]] = []
    try:
        # Register all 13 consumer groups before starting consume loops so no message races startup.
        await asyncio.gather(*(r.setup() for r in runners))
        for r in runners:
            tasks.append(
                asyncio.create_task(
                    r.run(stop_event=stop_event),
                    name=f"role-runner-{r.role.value.lower()}",
                )
            )
    except BaseException:
        for t in tasks:
            if not t.done():
                t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        for r in runners:
            bus_inst = getattr(r, "_bus", None) or getattr(r, "bus", None)
            close_fn = getattr(bus_inst, "aclose", None) or getattr(bus_inst, "close", None)
            if callable(close_fn):
                try:
                    res = close_fn()
                    if asyncio.iscoroutine(res):
                        await res
                except Exception:
                    pass
        raise
    from explorer.bus.streams import _redact_redis_url

    logger.info(
        "Started %d in-process RoleRunner tasks on %s",
        len(tasks),
        _redact_redis_url(bus_url) or "memory://",
    )
    return tasks


async def run_mac_agent(
    *,
    backend_url: str,
    token: str,
    profile_arg: str = "auto",
    llm_url: str = DEFAULT_LLM_URL,
    mirror_port: int = 9999,
    cache_dir: str | Path = DEFAULT_MAC_CACHE_DIR,
    poll_interval: float = DEFAULT_POLL_INTERVAL_SEC,
    heartbeat_interval: float = DEFAULT_HEARTBEAT_INTERVAL_SEC,
    json_events: bool = False,
    stop_event: asyncio.Event | None = None,
    executor: Any | None = None,
) -> None:
    """Boot the unified macOS agent daemon and run until ``stop_event`` is set."""
    from explorer.worker import _install_signal_handlers, worker_loop

    emitter = JsonEventEmitter(enabled=json_events)
    resolved_cache_dir = Path(cache_dir).expanduser()
    resolved_cache_dir.mkdir(parents=True, exist_ok=True)

    _missing = object()
    _owned_prev_env: dict[str, str | object] = {}

    def _set_owned_env(key: str, val: str) -> None:
        if key not in _owned_prev_env:
            _owned_prev_env[key] = os.environ.get(key, _missing)
        os.environ[key] = val

    def _restore_owned_env() -> None:
        for k, prev_val in _owned_prev_env.items():
            if prev_val is _missing:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(prev_val)

    runner_tasks: list[asyncio.Task[None]] = []
    bus_memory_used = False
    try:
        _set_owned_env("TA_BACKEND_URL", backend_url)
        _set_owned_env("TA_WORKER_TOKEN", token)
        _set_owned_env("TA_SIM_MIRROR_PORT", str(mirror_port))
        _set_owned_env("TA_CACHE_DIR", str(resolved_cache_dir))

        if os.environ.get("TA_LOCAL_DEMO_ONLY") == "1":
            profile_arg = "core_only"
        initial_telemetry = await _profiles.detect_host_telemetry_async(
            profile_arg, llm_url=llm_url
        )
        active_profile: HardwareProfile = get_profile(initial_telemetry["profile_mode"])
        staged_env = dict(os.environ)
        applied_env = apply_profile_env(active_profile, llm_url=llm_url, environ=staged_env)
        for env_k, env_v in applied_env.items():
            _set_owned_env(env_k, env_v)

        # Refresh telemetry capabilities.bus_mode after apply_profile_env finalized TA_BUS_MODE
        initial_telemetry["capabilities"]["bus_mode"] = (
            os.environ.get("TA_BUS_MODE", "none")
            if active_profile.start_bus_runners
            else "none"
        )
        latest_telemetry: dict[str, Any] = initial_telemetry

        own_stop_event = stop_event is None
        if stop_event is None:
            stop_event = asyncio.Event()
        if own_stop_event:
            _install_signal_handlers(stop_event)

        if active_profile.mode is ProfileMode.FULL_AI and active_profile.start_bus_runners:
            bus_url = (
                os.environ.get("TA_REDIS_URL")
                if os.environ.get("TA_BUS_MODE") == "1"
                else "memory://"
            )
            bus_memory_used = bus_url == "memory://"
            runner_tasks = await start_inprocess_bus_runners(
                backend_url=backend_url,
                worker_token=token,
                stop_event=stop_event,
                bus_url=bus_url,
            )

        emitter.emit(
            "agent_ready",
            {
                "profile_mode": active_profile.mode.value,
                "profile_label": active_profile.label_ru,
                "supported_modes": list(active_profile.supported_modes),
                "backend_url": backend_url,
                "llm_url": llm_url,
                "mirror_port": int(mirror_port),
                "cache_dir": str(resolved_cache_dir),
                "bus_mode": initial_telemetry["capabilities"]["bus_mode"],
                "bus_runners": len(runner_tasks),
                "hostname": initial_telemetry["hostname"],
                "os_info": initial_telemetry["os_info"],
                "chip_name": initial_telemetry["chip_name"],
                "ram_gb": initial_telemetry["ram_gb"],
                "capabilities": initial_telemetry["capabilities"],
            },
        )

        async def _refresh_telemetry() -> dict[str, Any]:
            nonlocal latest_telemetry
            # Keep the locked profile chosen at startup while refreshing live LLM & Simulator state
            latest_telemetry = await _profiles.detect_host_telemetry_async(
                active_profile.mode, llm_url=llm_url
            )
            return latest_telemetry

        def _handle_lifecycle_event(kind: str, payload: dict[str, Any]) -> None:
            if kind == "heartbeat_ok":
                caps = payload.get("capabilities") or {}
                emitter.emit(
                    "heartbeat_ok",
                    {
                        "profile_mode": payload.get("profile_mode", active_profile.mode.value),
                        "supported_modes": payload.get(
                            "supported_modes", list(active_profile.supported_modes)
                        ),
                        "ram_gb": payload.get("ram_gb", latest_telemetry["ram_gb"]),
                        "llm_reachable": bool(caps.get("llm_reachable", False)),
                        "ios_simulator_count": int(caps.get("ios_simulator_count", 0)),
                        "android_avd_count": int(caps.get("android_avd_count", 0)),
                    },
                )
            elif kind in VALID_JSON_EVENTS:
                emitter.emit(kind, payload)

        await worker_loop(
            backend_url=backend_url,
            worker_token=token,
            poll_interval=poll_interval,
            stop_event=stop_event,
            executor=executor,
            concurrency=1,
            claim_payload_getter=lambda: build_claim_payload(latest_telemetry),
            telemetry_getter=_refresh_telemetry,
            heartbeat_interval=heartbeat_interval,
            on_lifecycle_event=_handle_lifecycle_event,
            mirror_port=mirror_port,
            cache_dir=resolved_cache_dir,
            profile_mode=active_profile.mode.value,
            enable_local_demo=True,
        )
    finally:
        try:
            if stop_event is not None:
                stop_event.set()
            for task in runner_tasks:
                if not task.done():
                    task.cancel()
            if runner_tasks:
                await asyncio.gather(*runner_tasks, return_exceptions=True)
            if bus_memory_used:
                try:
                    from explorer.bus.memory_bus import reset_memory_bus
                    reset_memory_bus()
                except Exception:
                    pass
        finally:
            _restore_owned_env()


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    _configure_logging(verbose=args.verbose)

    if not args.token:
        parser.error(
            "Agent token is required: pass --token mkv_live_... or set TA_WORKER_TOKEN."
        )

    asyncio.run(
        run_mac_agent(
            backend_url=args.backend_url,
            token=args.token,
            profile_arg=args.profile,
            llm_url=args.llm_url,
            mirror_port=args.mirror_port,
            cache_dir=args.cache_dir,
            poll_interval=args.poll_interval,
            heartbeat_interval=args.heartbeat_interval,
            json_events=args.json_events,
        )
    )


if __name__ == "__main__":
    main()
