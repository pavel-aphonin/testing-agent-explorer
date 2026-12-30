"""Where a run's time goes (PER-899), isolated per concurrent run via ContextVar.

sample app run 9 took 17.4 s a step, and its log accounted for 40 of 102
minutes (tree reads, screenshots, settle waits). This records every
subprocess (AXe, simctl) by command and every ``asyncio.sleep`` by the
function that slept, so the rest has a name too.

Each ``install()`` binds a fresh ``TimingSession`` (with its own sleep/command
counters, start/stop timestamps, resource sampler link, and ``AITelemetryCollector``)
to a ``contextvars.ContextVar`` so concurrent runs and their spawned child tasks
never mix or reset each other's measurements.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from explorer.ai_telemetry import AITelemetryCollector

_real_sleep = asyncio.sleep


@dataclass
class TimingSession:
    """Per-run isolated timing + AI telemetry state."""

    started: float = field(default_factory=time.monotonic)
    ended: float | None = None
    active: bool = True
    totals: dict[str, list[float]] = field(
        default_factory=lambda: defaultdict(lambda: [0, 0.0])
    )
    owner_task: asyncio.Task[Any] | None = None
    ai_telemetry: "AITelemetryCollector" = field(init=False)
    resource_samples: list[dict] = field(default_factory=list)
    resource_task: asyncio.Task[Any] | None = None

    def __post_init__(self) -> None:
        from explorer.ai_telemetry import AITelemetryCollector
        self.ai_telemetry = AITelemetryCollector()

    def stop(self) -> None:
        if self.active:
            self.ended = time.monotonic()
            self.active = False
            self.ai_telemetry.freeze()
        if self.resource_task is not None:
            self.resource_task.cancel()
            self.resource_task = None

    @property
    def elapsed_seconds(self) -> float:
        end_t = self.ended if self.ended is not None else time.monotonic()
        return max(0.0, end_t - self.started)


_SESSION_VAR: contextvars.ContextVar[TimingSession | None] = contextvars.ContextVar(
    "markov_timing_session",
    default=None,
)
_ACTIVE_SESSIONS: dict[int, TimingSession] = {}
_FALLBACK_SESSION: TimingSession | None = None


def current_session() -> TimingSession | None:
    return _SESSION_VAR.get()


def _session_for_write() -> TimingSession | None:
    sess = _SESSION_VAR.get()
    if sess is not None:
        return sess if sess.active else None
    if _FALLBACK_SESSION is not None and _FALLBACK_SESSION.active and len(_ACTIVE_SESSIONS) <= 1:
        return _FALLBACK_SESSION
    return None


def _session_for_read() -> TimingSession:
    sess = _SESSION_VAR.get()
    if sess is not None:
        return sess
    if _FALLBACK_SESSION is not None:
        return _FALLBACK_SESSION
    fresh = TimingSession()
    _SESSION_VAR.set(fresh)
    return fresh


def _prune_finished_sessions() -> None:
    done_ids = [
        sid
        for sid, s in list(_ACTIVE_SESSIONS.items())
        if not s.active or (s.owner_task is not None and s.owner_task.done())
    ]
    for sid in done_ids:
        sess = _ACTIVE_SESSIONS.pop(sid, None)
        if sess is not None and sess.active:
            sess.stop()


def record(key: str, seconds: float) -> None:
    sess = _session_for_write()
    if sess is None:
        return
    entry = sess.totals[key]
    entry[0] += 1
    entry[1] += seconds


def record_caller(prefix: str, frame) -> None:
    """Count one call under «<prefix> <module>.<function>» of ``frame``."""
    sess = _session_for_write()
    if sess is None:
        return
    module = frame.f_globals.get("__name__", "?").rsplit(".", 1)[-1]
    entry = sess.totals[f"{prefix} {module}.{frame.f_code.co_name}"]
    entry[0] += 1


def command_key(args: list[str]) -> str:
    """«axe describe-ui», «axe describe-ui --point», «simctl io», …"""
    name = Path(args[0]).name if args and args[0] else "?"
    if name == "xcrun" and len(args) > 2:
        return f"{args[1]} {args[2]}"
    sub = args[1] if len(args) > 1 else ""
    if "--point" in args:
        sub += " --point"
    return f"{name} {sub}".strip()


async def _timed_sleep(delay, result=None):
    sess = _session_for_write()
    if sess is None:
        return await _real_sleep(delay, result)
    frame = sys._getframe(1)
    module = frame.f_globals.get("__name__", "?").rsplit(".", 1)[-1]
    started = time.monotonic()
    try:
        return await _real_sleep(delay, result)
    finally:
        if sess.active:
            entry = sess.totals[f"sleep {module}.{frame.f_code.co_name}"]
            entry[0] += 1
            entry[1] += time.monotonic() - started


def install() -> TimingSession:
    """Start an isolated timing + telemetry session in the current context."""
    global _FALLBACK_SESSION
    _prune_finished_sessions()
    prev = _SESSION_VAR.get()
    if prev is not None and prev.active and prev.owner_task is _current_task_or_none():
        prev.stop()
        _ACTIVE_SESSIONS.pop(id(prev), None)

    sess = TimingSession(owner_task=_current_task_or_none())
    _SESSION_VAR.set(sess)
    _ACTIVE_SESSIONS[id(sess)] = sess
    if len(_ACTIVE_SESSIONS) == 1:
        _FALLBACK_SESSION = sess
    try:
        from explorer.ai_telemetry import bind_ai_telemetry
        bind_ai_telemetry(sess.ai_telemetry)
    except Exception:
        pass
    if asyncio.sleep is not _timed_sleep:
        asyncio.sleep = _timed_sleep
    return sess


def _current_task_or_none() -> asyncio.Task[Any] | None:
    try:
        return asyncio.current_task()
    except RuntimeError:
        return None


def uninstall() -> None:
    """Stop the current context's timing session without disturbing active sibling runs."""
    sess = _SESSION_VAR.get()
    if sess is not None:
        sess.stop()
        _ACTIVE_SESSIONS.pop(id(sess), None)
    else:
        _prune_finished_sessions()
        if len(_ACTIVE_SESSIONS) == 1 and _FALLBACK_SESSION is not None:
            only = next(iter(_ACTIVE_SESSIONS.values()))
            if only is _FALLBACK_SESSION and (only.owner_task is None or only.owner_task is _current_task_or_none()):
                only.stop()
                _ACTIVE_SESSIONS.pop(id(only), None)
    _prune_finished_sessions()
    if not _ACTIVE_SESSIONS and asyncio.sleep is _timed_sleep:
        asyncio.sleep = _real_sleep


def snapshot() -> dict:
    sess = _session_for_read()
    wall = sess.elapsed_seconds
    rows = sorted(
        ({"what": k, "count": int(n), "seconds": round(s, 1)} for k, (n, s) in sess.totals.items()),
        key=lambda r: -r["seconds"],
    )
    data: dict[str, Any] = {"wall_seconds": round(wall, 1), "rows": rows}
    from explorer import resources  # imports timing; loaded late

    used = resources.summary(samples_override=sess.resource_samples if sess.resource_samples else None)
    if used:
        data["resources"] = used
    try:
        data["ai_telemetry"] = sess.ai_telemetry.snapshot()
    except Exception:
        pass
    return data


def report() -> str:
    data = snapshot()
    wall = data["wall_seconds"] or 1
    lines = [f"--- Time ({data['wall_seconds'] / 60:.1f} min wall) ---"]
    for row in data["rows"][:25]:
        lines.append(
            f"{row['seconds'] / 60:6.1f} min {100 * row['seconds'] / wall:5.1f}%  "
            f"{row['count']:6d}×  {row['what']}"
        )
    used = data.get("resources")
    if used:
        lines.append(
            f"--- Resources (peak / mean of {used['samples']} samples) ---\n"
            f"  agent      {used['agent_mb_peak']:7.0f} / {used['agent_mb_mean']:7.0f} MB  "
            f"CPU {used['agent_cpu_peak']:5.0f} / {used['agent_cpu_mean']:5.0f} %\n"
            f"  children   {used['children_mb_peak']:7.0f} / {used['children_mb_mean']:7.0f} MB  "
            f"CPU {used['children_cpu_peak']:5.0f} / {used['children_cpu_mean']:5.0f} %  "
            f"processes ≤ {used['children_peak']}\n"
            f"  simulator  {used['simulator_mb_peak']:7.0f} / {used['simulator_mb_mean']:7.0f} MB  "
            f"CPU {used['simulator_cpu_peak']:5.0f} / {used['simulator_cpu_mean']:5.0f} %  "
            f"processes ≤ {used['simulator_processes_peak']}\n"
            f"  open files ≤ {used['open_files_peak']}"
        )
    ai_t = data.get("ai_telemetry")
    if isinstance(ai_t, dict):
        used_models = ",".join(ai_t.get("models_actually_used") or []) or "-"
        unavail = ",".join(ai_t.get("unavailable_model_roles") or []) or "-"
        lines.append(
            f"--- AI Modules (requested={ai_t.get('requested_mode')}, "
            f"effective={ai_t.get('effective_mode')}, "
            f"actual_model_used={ai_t.get('actual_model_used')}, "
            f"models_used={used_models}, "
            f"unavailable_roles={unavail}, "
            f"model_calls={ai_t.get('total_model_calls')}, "
            f"tokens={ai_t.get('total_tokens')}) ---"
        )
        for rname, rstat in (ai_t.get("roles") or {}).items():
            if rstat.get("calls", 0) > 0 or rstat.get("fallbacks", 0) > 0 or rstat.get("available") is False:
                models_str = ",".join(rstat.get("models", {}).keys()) or (
                    "unavailable" if rstat.get("available") is False else "-"
                )
                lines.append(
                    f"  {rname:20s} avail={str(rstat.get('available')):5s}  "
                    f"calls={rstat['calls']:4d}  "
                    f"models={models_str:24s} tok={rstat['total_tokens']:6d}  "
                    f"lat={rstat['latency_ms_mean']:6.1f}ms  err={rstat['errors']}  "
                    f"fb={rstat['fallbacks']}  +scr={rstat['new_screens_attributed']}  "
                    f"+edg={rstat['new_edges_attributed']}"
                )
    return "\n".join(lines)


def save(path: str | Path) -> None:
    Path(path).write_text(json.dumps(snapshot(), ensure_ascii=False, indent=2))
