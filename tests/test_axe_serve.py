"""The run's one ``axe serve`` process (PER-904), driven by a fake process."""

from __future__ import annotations

import asyncio
import json

import pytest

from explorer import axe_client, axe_serve
from explorer.axe_serve import AxeServe

UDID = "SIM-1"
TREE = [{"type": "Application", "AXLabel": "App", "frame": {"x": 0, "y": 0, "width": 10, "height": 10}}]


def ok(data=None, command="tap") -> bytes:
    return (json.dumps({"command": command, "data": data or {}, "didError": False}) + "\n").encode()


def failed(message: str) -> bytes:
    return (json.dumps({"didError": True, "error": {"code": "x", "message": message}}) + "\n").encode()


class _Stdout:
    def __init__(self, proc):
        self.proc = proc

    async def readline(self):
        return await self.proc.lines.get()


class _Stdin:
    def __init__(self, proc):
        self.proc = proc

    def write(self, data: bytes):
        if self.proc.returncode is not None:
            raise BrokenPipeError("closed")
        self.proc.written.append(data.decode())
        self.proc.on_line(data.decode())

    async def drain(self):
        return None

    def close(self):
        self.proc.returncode = 0


class FakeServe:
    """``axe serve``: a ready line, then one answer per command line.

    ``answers`` maps a subcommand to the bytes to answer (None = never
    answer, b"" = exit)."""

    def __init__(self, answers=None, ready=b'{"ready":true}\n'):
        self.answers = answers or {}
        self.lines: asyncio.Queue = asyncio.Queue()
        self.written: list[str] = []
        self.returncode = None
        self.killed = False
        self.stdin = _Stdin(self)
        self.stdout = _Stdout(self)
        if ready is not None:
            self.lines.put_nowait(ready)

    def on_line(self, line: str):
        sub = line.split()[0]
        answer = self.answers.get(sub, ok(command=sub))
        if answer is None:
            return
        if answer == b"":
            self.returncode = 1
        self.lines.put_nowait(answer)

    def kill(self):
        self.killed = True
        self.returncode = -9
        self.lines.put_nowait(b"")

    async def wait(self):
        return self.returncode


class Spawner:
    def __init__(self, *procs):
        self.procs = list(procs)
        self.calls: list[tuple] = []

    async def __call__(self, *args, **kwargs):
        self.calls.append(args)
        if not self.procs:
            raise OSError("no more fakes")
        return self.procs.pop(0)


def server(spawner, **kw) -> AxeServe:
    return AxeServe("/bin/axe", UDID, spawn=spawner, **kw)


async def test_one_process_serves_many_commands():
    proc = FakeServe()
    spawner = Spawner(proc)
    s = server(spawner)
    for _ in range(5):
        assert await s.run(["/bin/axe", "tap", "-x", "1", "-y", "2", "--udid", UDID]) == (0, "", "")
    assert len(spawner.calls) == 1
    assert spawner.calls[0] == ("/bin/axe", "serve", "--udid", UDID)
    assert proc.written == ["tap -x 1 -y 2\n"] * 5


async def test_describe_ui_returns_the_tree_as_plain_axe_prints_it():
    proc = FakeServe({"describe-ui": ok(TREE, "describe-ui")})
    s = server(Spawner(proc))
    code, out, err = await s.run(["/bin/axe", "describe-ui", "--udid", UDID])
    assert code == 0 and err == ""
    assert json.loads(out) == TREE


async def test_describe_ui_tree_wrapped_in_an_object_is_unwrapped():
    proc = FakeServe({"describe-ui": ok({"elements": TREE}, "describe-ui")})
    s = server(Spawner(proc))
    code, out, _ = await s.run(["/bin/axe", "describe-ui", "--udid", UDID])
    assert code == 0 and json.loads(out) == TREE


async def test_describe_ui_json_string_result_with_messages_keeps_reads_ok():
    # Observed in wikipedia-16 at 17s: axe serve returned {"messages": [...], "result": "<json>"}
    # (or null on an empty frame). Neither may disable reads_ok for the rest of the run.
    payload = {"messages": ["info"], "result": json.dumps(TREE)}
    proc = FakeServe({"describe-ui": ok(payload, "describe-ui")})
    s = server(Spawner(proc))
    code, out, _ = await s.run(["/bin/axe", "describe-ui", "--udid", UDID])
    assert code == 0 and json.loads(out) == TREE
    assert s.reads_ok

    empty_proc = FakeServe({"describe-ui": ok({"messages": ["empty"], "result": None}, "describe-ui")})
    s2 = server(Spawner(empty_proc))
    code2, out2, _ = await s2.run(["/bin/axe", "describe-ui", "--udid", UDID])
    assert code2 == 0 and json.loads(out2) == []
    assert s2.reads_ok


async def test_unreadable_tree_falls_back_and_stops_serving_reads():
    proc = FakeServe({"describe-ui": ok({"a": 1, "b": 2}, "describe-ui")})
    s = server(Spawner(proc))
    assert await s.run(["/bin/axe", "describe-ui", "--udid", UDID]) is None
    assert not s.eligible(["/bin/axe", "describe-ui", "--udid", UDID])
    # Input still goes over serve.
    assert s.eligible(["/bin/axe", "tap", "--id", "x", "--udid", UDID])


async def test_error_envelope_is_a_failed_command_with_its_message():
    proc = FakeServe({"tap": failed("No element with id x")})
    s = server(Spawner(proc))
    code, out, err = await s.run(["/bin/axe", "tap", "--id", "x", "--udid", UDID])
    assert code == 1 and "No element with id x" in err


async def test_timeout_kills_the_process_and_the_next_command_starts_a_new_one():
    hung = FakeServe({"tap": None})
    fresh = FakeServe()
    spawner = Spawner(hung, fresh)
    s = server(spawner)
    assert await s.run(["/bin/axe", "tap", "-x", "1", "-y", "1", "--udid", UDID], timeout=0.05) == (-1, "", "TIMEOUT")
    assert hung.killed
    # The timed-out tap is not sent again; the next command is.
    assert await s.run(["/bin/axe", "swipe", "--start-x", "1", "--udid", UDID]) == (0, "", "")
    assert len(spawner.calls) == 2
    assert fresh.written == ["swipe --start-x 1\n"]


async def test_a_crash_mid_command_is_reported_and_the_process_restarted():
    crashing = FakeServe({"tap": b""})
    fresh = FakeServe()
    s = server(Spawner(crashing, fresh))
    code, _, err = await s.run(["/bin/axe", "tap", "-x", "1", "-y", "1", "--udid", UDID])
    assert code == -1 and "exited" in err
    assert await s.run(["/bin/axe", "tap", "-x", "1", "-y", "1", "--udid", UDID]) == (0, "", "")


async def test_a_dead_process_between_commands_is_replaced_before_sending():
    first = FakeServe()
    second = FakeServe()
    s = server(Spawner(first, second))
    await s.run(["/bin/axe", "tap", "-x", "1", "-y", "1", "--udid", UDID])
    first.returncode = 1  # died while idle
    assert await s.run(["/bin/axe", "tap", "-x", "2", "-y", "2", "--udid", UDID]) == (0, "", "")
    assert second.written == ["tap -x 2 -y 2\n"]


async def test_no_ready_line_means_not_delivered_and_repeated_failures_disable_serve():
    procs = [FakeServe(ready=None) for _ in range(axe_serve.MAX_START_FAILURES)]
    s = server(Spawner(*procs), ready_timeout=0.01)
    args = ["/bin/axe", "tap", "-x", "1", "-y", "1", "--udid", UDID]
    for _ in range(axe_serve.MAX_START_FAILURES):
        assert await s.run(args) is None
    assert s.disabled and not s.eligible(args)
    assert all(p.written == [] for p in procs)


async def test_refused_start_is_not_delivered():
    s = server(Spawner(FakeServe(ready=failed("No simulator has UDID SIM-1"))))
    assert await s.run(["/bin/axe", "tap", "-x", "1", "-y", "1", "--udid", UDID]) is None


async def test_what_does_not_fit_the_line_protocol_is_not_served():
    s = server(Spawner())
    assert not s.eligible(["/bin/axe", "type", "\n", "--udid", UDID])
    assert not s.eligible(["/bin/axe", "describe-ui", "--point", "1,2", "--udid", UDID])
    assert not s.eligible(["/bin/axe", "tap", "-x", "1", "--udid", "OTHER"])
    assert not s.eligible(["xcrun", "simctl", "io", UDID, "screenshot", "x.png"])
    assert s.eligible(["/bin/axe", "type", "John O'Hara", "--udid", UDID])


def test_point_hit_unwraps_hit_and_empty_envelopes():
    hit = {"type": "Link", "AXLabel": "Session 1", "frame": {"x": 10, "y": 80, "width": 200, "height": 30}}
    assert axe_serve._point_hit({"result": hit}) == (True, hit)
    assert axe_serve._point_hit({"result": None}) == (True, None)
    assert axe_serve._point_hit({}) == (True, None)


async def test_text_with_spaces_and_quotes_is_quoted_as_one_word():
    line = AxeServe.line_for(["/bin/axe", "type", "John O'Hara", "--udid", UDID])
    assert line == "type 'John O'\"'\"'Hara'\n"


async def test_commands_are_sent_one_at_a_time_in_order():
    proc = FakeServe()
    s = server(Spawner(proc))
    await asyncio.gather(*(
        s.run(["/bin/axe", "tap", "-x", str(i), "-y", "0", "--udid", UDID]) for i in range(4)
    ))
    assert len(proc.written) == 4


async def test_close_ends_the_process_by_closing_stdin():
    proc = FakeServe()
    s = server(Spawner(proc))
    await s.run(["/bin/axe", "tap", "-x", "1", "-y", "1", "--udid", UDID])
    await s.close()
    assert proc.returncode == 0 and not proc.killed


# --- axe_client._run routes through the registered serve -----------------------------


@pytest.fixture
def routed(monkeypatch):
    spawned: list[tuple] = []

    class _Proc:
        returncode = 0

        async def communicate(self):
            return b"[]", b""

        async def wait(self):
            return 0

    async def fake_exec(*args, **kwargs):
        spawned.append(args)
        return _Proc()

    async def no_sleep(_s):
        return None

    monkeypatch.setattr(axe_client.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(axe_client.asyncio, "sleep", no_sleep)
    monkeypatch.setattr(axe_client, "AXE", "/bin/axe")
    monkeypatch.setattr(axe_client, "_hid_connections", {})
    monkeypatch.setattr(axe_client, "_servers", {})
    return spawned


async def test_run_sends_input_over_serve_instead_of_a_process_each(routed):
    proc = FakeServe()
    spawner = Spawner(proc)
    axe_client._servers[UDID] = AxeServe("/bin/axe", UDID, spawn=spawner)
    for _ in range(10):
        assert await axe_client._run(["/bin/axe", "tap", "-x", "1", "-y", "1", "--udid", UDID]) == (0, "", "")
    assert routed == []  # no per-command process
    assert len(spawner.calls) == 1


async def test_run_falls_back_to_a_process_when_serve_cannot_start(routed):
    spawner = Spawner(FakeServe(ready=None))
    axe_client._servers[UDID] = AxeServe("/bin/axe", UDID, spawn=spawner, ready_timeout=0.01)
    code, _, _ = await axe_client._run(["/bin/axe", "tap", "-x", "1", "-y", "1", "--udid", UDID])
    assert code == 0
    assert routed == [("/bin/axe", "tap", "-x", "1", "-y", "1", "--udid", UDID)]


async def test_served_input_still_moves_the_screen_epoch(routed):
    axe_client._servers[UDID] = AxeServe("/bin/axe", UDID, spawn=Spawner(FakeServe()))
    before = axe_client._screen_epoch
    await axe_client._run(["/bin/axe", "tap", "-x", "1", "-y", "1", "--udid", UDID])
    assert axe_client._screen_epoch == before + 1


async def test_served_input_counts_one_hid_connection_per_process(routed, monkeypatch):
    async def counted():
        await axe_client._note_hid_connection(["serve", "--udid", UDID], restart_serve=False)

    axe_client._servers[UDID] = AxeServe("/bin/axe", UDID, spawn=Spawner(FakeServe()), on_spawn=counted)
    for _ in range(2 * axe_client._DTUHIDD_RESTART_EVERY):
        await axe_client._run(["/bin/axe", "tap", "-x", "1", "-y", "1", "--udid", UDID])
    assert axe_client._hid_connections[UDID] == 1
    assert not any("kickstart" in c for c in routed)


async def test_a_dtuhidd_restart_restarts_serve(routed):
    first, second = FakeServe(), FakeServe()
    spawner = Spawner(first, second)
    axe_client._servers[UDID] = AxeServe("/bin/axe", UDID, spawn=spawner)
    await axe_client._run(["/bin/axe", "tap", "-x", "1", "-y", "1", "--udid", UDID])
    axe_client._hid_connections[UDID] = axe_client._DTUHIDD_RESTART_EVERY - 1
    # A typed newline cannot go over serve: its own process, which
    # reaches the restart threshold.
    await axe_client._run(["/bin/axe", "type", "\n", "--udid", UDID])
    assert any("kickstart" in c for c in routed)
    assert first.killed
    await axe_client._run(["/bin/axe", "tap", "-x", "1", "-y", "1", "--udid", UDID])
    assert len(spawner.calls) == 2


async def test_start_serve_respects_the_switch(monkeypatch, routed):
    monkeypatch.setattr(axe_client, "SERVE_ENABLED", False)
    assert await axe_client.start_serve(UDID) is None
    assert UDID not in axe_client._servers
    monkeypatch.setattr(axe_client, "SERVE_ENABLED", True)
    assert await axe_client.start_serve(UDID) is not None
    assert UDID in axe_client._servers
    await axe_client.stop_serve(UDID)
    assert UDID not in axe_client._servers


async def test_per_udid_screen_epochs_isolate_parallel_simulators(routed):
    udid_a, udid_b = "SIM-A", "SIM-B"
    axe_client._servers[udid_a] = AxeServe("/bin/axe", udid_a, spawn=Spawner(FakeServe()))
    axe_client._servers[udid_b] = AxeServe("/bin/axe", udid_b, spawn=Spawner(FakeServe()))

    cli_a = axe_client.AXeExplorerClient()
    cli_a._udid = udid_a
    cli_b = axe_client.AXeExplorerClient()
    cli_b._udid = udid_b

    ep_a0 = cli_a._cur_epoch()
    ep_b0 = cli_b._cur_epoch()
    await axe_client._run(["/bin/axe", "tap", "-x", "10", "-y", "10", "--udid", udid_a])

    assert cli_a._cur_epoch() == ep_a0 + 1
    assert cli_b._cur_epoch() == ep_b0  # Simulator B's cached AX tree stays valid!
    await axe_client.stop_serve(udid_a)
    await axe_client.stop_serve(udid_b)

