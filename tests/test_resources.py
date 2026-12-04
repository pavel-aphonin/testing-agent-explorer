"""What a run costs the machine: agent, its children, the simulator (PER-905)."""

from __future__ import annotations

import asyncio
import os

from explorer import resources, timing

PS = """\
  100     1  204800  12.5 /usr/bin/python -m explorer.cli explore org.wikimedia.wikipedia
  101   100   51200   3.0 /usr/local/bin/axe serve --udid ABC
  102   101    1024   0,5 helper
  200     1  307200  40.0 /Library/Developer/CoreSimulator/Devices/ABC/data/launchd_sim
  201   200  102400  20.0 /Library/Developer/CoreSimulator/Devices/ABC/data/Containers/Wikipedia
  300     1  999999  99.0 /Library/Developer/CoreSimulator/Devices/OTHER/launchd_sim
garbage line
"""


def test_a_sample_splits_agent_children_and_its_own_simulator():
    sample = resources.summarize_sample(resources.parse_ps(PS), me=100, device="ABC")

    assert sample["agent_mb"] == 200.0 and sample["agent_cpu"] == 12.5
    assert sample["children"] == 2 and sample["children_mb"] == 51.0  # 50 + 1 MB
    assert sample["simulator_processes"] == 2  # another simulator is not ours
    assert sample["simulator_mb"] == 400.0 and sample["simulator_cpu"] == 60.0


def test_the_summary_keeps_peaks_and_means():
    resources._samples[:] = [
        {"agent_mb": 100.0, "open_files": 10},
        {"agent_mb": 300.0, "open_files": 30},
    ]
    try:
        out = resources.summary()
    finally:
        resources._samples.clear()

    assert out["agent_mb_peak"] == 300.0 and out["agent_mb_mean"] == 200.0
    assert out["open_files_peak"] == 30
    assert out["agent_maxrss_mb"] > 0


async def test_a_live_sample_sees_this_process(monkeypatch):
    async def once(seconds):
        raise asyncio.CancelledError

    monkeypatch.setattr(timing, "_real_sleep", once)
    resources._samples.clear()
    try:
        await resources._sample(device=None)
    except asyncio.CancelledError:
        pass
    sample = resources._samples.pop()

    assert sample["agent_mb"] > 0
    assert sample["open_files"] > 0
    assert os.getpid()  # sampled ourselves, no crash
