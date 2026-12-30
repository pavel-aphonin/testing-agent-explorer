"""What a run costs the machine (PER-905).

Every SAMPLE_S seconds one ``ps`` lists all processes; three groups are
summed: the agent itself, its child processes (``axe serve`` and other
helpers), and the simulator the run drives (every process whose command
line holds its device directory). Peak and mean memory and CPU of each,
the most child processes and open files seen, go into ``timing.json`` under
``resources``. Without these numbers «how many runs fit on one Mac» and
«does memory grow from run to run» cannot be answered.

No dependency: ``ps`` ships with macOS and Linux. A sample costs ~20 ms.
"""

from __future__ import annotations

import asyncio
import os
import resource
import sys

from explorer import timing

SAMPLE_S = 10.0

_task: asyncio.Task | None = None
_samples: list[dict] = []


def _children(table: dict[int, tuple[int, int, float, str]], root: int) -> set[int]:
    kids: dict[int, list[int]] = {}
    for pid, (ppid, *_rest) in table.items():
        kids.setdefault(ppid, []).append(pid)
    found, stack = set(), [root]
    while stack:
        for child in kids.get(stack.pop(), []):
            if child not in found:
                found.add(child)
                stack.append(child)
    return found


def parse_ps(text: str) -> dict[int, tuple[int, int, float, str]]:
    """``ps -A -o pid=,ppid=,rss=,%cpu=,command=`` → pid: (ppid, rss KB, cpu %, command)."""
    table: dict[int, tuple[int, int, float, str]] = {}
    for line in text.splitlines():
        parts = line.split(None, 4)
        if len(parts) < 5:
            continue
        try:
            table[int(parts[0])] = (int(parts[1]), int(parts[2]), float(parts[3].replace(",", ".")), parts[4])
        except ValueError:
            continue
    return table


def summarize_sample(table: dict[int, tuple[int, int, float, str]], me: int, device: str | None) -> dict:
    """One sample: memory (MB) and CPU (%) of the agent, its children and the simulator."""
    kids = _children(table, me)
    emu_port = device.split("-", 1)[1] if device and device.startswith("emulator-") else None
    sim = {
        pid for pid, (_p, _r, _c, cmd) in table.items()
        if device
        and (device in cmd or (emu_port and f"-port {emu_port}" in cmd))
        and pid != me
        and pid not in kids
    }

    def total(pids: set[int]) -> tuple[float, float]:
        rss = sum(table[p][1] for p in pids if p in table) / 1024
        cpu = sum(table[p][2] for p in pids if p in table)
        return round(rss, 1), round(cpu, 1)

    agent_mb, agent_cpu = total({me})
    kids_mb, kids_cpu = total(kids)
    sim_mb, sim_cpu = total(sim)
    return {
        "agent_mb": agent_mb, "agent_cpu": agent_cpu,
        "children_mb": kids_mb, "children_cpu": kids_cpu, "children": len(kids),
        "simulator_mb": sim_mb, "simulator_cpu": sim_cpu, "simulator_processes": len(sim),
    }


def _open_files() -> int:
    try:
        return len(os.listdir("/dev/fd"))
    except OSError:
        return -1


async def _sample(device: str | None, target_samples: list[dict] | None = None) -> None:
    me = os.getpid()
    sink = target_samples if target_samples is not None else _samples
    while True:
        try:
            proc = await asyncio.create_subprocess_exec(
                "ps", "-A", "-o", "pid=,ppid=,rss=,%cpu=,command=",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            )
            out, _ = await proc.communicate()
            sample = summarize_sample(parse_ps(out.decode(errors="replace")), me, device)
            sample["open_files"] = _open_files()
            sink.append(sample)
        except Exception:  # measuring must never break a run
            pass
        await timing._real_sleep(SAMPLE_S)  # not counted as the run's own sleep


def start(device_id: str | None) -> None:
    """Start sampling; ``device_id`` is the simulator UDID (its directory
    name appears in every process of that simulator)."""
    global _task
    sess = timing.current_session()
    if sess is not None:
        if sess.resource_task is not None:
            sess.resource_task.cancel()
        sess.resource_samples.clear()
        sess.resource_task = asyncio.get_running_loop().create_task(
            _sample(device_id, sess.resource_samples)
        )
        return
    _samples.clear()
    stop()
    _task = asyncio.get_running_loop().create_task(_sample(device_id))


def stop() -> None:
    global _task
    sess = timing.current_session()
    if sess is not None and sess.resource_task is not None:
        sess.resource_task.cancel()
        sess.resource_task = None
        return
    if _task is not None:
        _task.cancel()
        _task = None


def summary(samples_override: list[dict] | None = None) -> dict | None:
    sess = timing.current_session()
    active_samples = (
        samples_override
        if samples_override is not None
        else (sess.resource_samples if (sess is not None and sess.resource_samples) else _samples)
    )
    if not active_samples:
        return None
    out: dict = {"samples": len(active_samples), "sample_s": SAMPLE_S}
    for key in active_samples[0]:
        values = [s[key] for s in active_samples if key in s]
        out[f"{key}_peak"] = max(values)
        out[f"{key}_mean"] = round(sum(values) / len(values), 1)
    # The OS's own count of the agent's peak memory (bytes on macOS, KB on Linux).
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out["agent_maxrss_mb"] = round(peak / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)
    return out
