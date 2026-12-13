"""One AXe process per simulator for the whole run (PER-904).

Every ``axe`` command used to be its own process: start-up, the simulator
lookup and, for input, a fresh HID connection each time. Wikipedia run 6
spent 3659 commands this way — 0.47 s a tree read, 0.31 s a tap, 1.2 s a
swipe or a typed string. ``axe serve --udid <UDID>`` does the set-up once
and then reads one command per line on stdin, answering each with one JSON
line on stdout (the ``axe --output json`` envelope).

``AxeServe.run`` answers like ``axe_client._run`` — (returncode, stdout,
stderr) — so callers do not change. It returns ``None`` when the command
was never handed to the process (it could not start, or the command does
not fit the line protocol); the caller then runs it as its own process.
A command that was handed over is never re-sent: a tap that timed out may
still have landed.

Commands are sent one at a time (the protocol answers in order), so
point queries, which the web scan runs 16 at a time, stay separate
processes (see ``eligible``).
"""

from __future__ import annotations

import asyncio
import json
import logging
import shlex
import time

logger = logging.getLogger("explorer.axe_serve")

# What serve accepts and the explorer sends (``axe help serve``).
SERVE_COMMANDS = frozenset({
    "describe-ui", "screenshot", "tap", "swipe", "drag", "type", "button", "key",
    "key-sequence", "key-combo", "touch", "gesture", "slider",
})
READY_TIMEOUT_S = 20.0
# Failed starts in a row before serve is given up for the run.
MAX_START_FAILURES = 3
# Bytes of one answer line; a describe-ui of a long page is a few MB.
LINE_LIMIT = 64 * 1024 * 1024


class _Unusable(Exception):
    """The process is gone or never got going."""


def _tree(data):
    """The accessibility tree inside a describe-ui envelope's ``data``, as
    plain ``axe describe-ui`` prints it (a list of roots), or None."""
    if isinstance(data, list):
        return data
    if not isinstance(data, dict) or not data:
        return None
    if "frame" in data and ("type" in data or "role" in data):
        return [data]
    for key in ("elements", "tree", "roots", "root", "nodes", "children", "result", "ui"):
        if key not in data:
            continue
        value = data.get(key)
        if isinstance(value, list):
            return value
        if isinstance(value, dict) and value:
            return _tree(value)
        if isinstance(value, str) and value.strip():
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError:
                parsed = None
            if parsed is not None:
                return _tree(parsed)
    # An explicit {"messages": [...], "result": null/""} envelope is an empty
    # read on one frame, not an unknown protocol that should kill serve forever.
    if "result" in data and data.get("result") in (None, ""):
        return []
    if len(data) == 1:
        return _tree(next(iter(data.values())))
    return None


def _point_hit(data) -> tuple[bool, dict | None]:
    """Unwrap a ``describe-ui --point`` envelope's ``data`` into ``(understood, hit)``."""
    if data is None or data == "" or data == [] or data == {}:
        return True, None
    if isinstance(data, list):
        if not data:
            return True, None
        first = data[0]
        if isinstance(first, dict) and ("frame" in first or "type" in first or "role" in first):
            return True, first
        return False, None
    if not isinstance(data, dict):
        return False, None
    if "frame" in data and ("type" in data or "role" in data):
        return True, data
    for key in ("result", "element", "hit", "node", "elements", "tree", "roots", "ui"):
        if key not in data:
            continue
        val = data.get(key)
        if val in (None, "", [], {}):
            return True, None
        if isinstance(val, str):
            try:
                parsed = json.loads(val)
            except json.JSONDecodeError:
                return False, None
            return _point_hit(parsed)
        return _point_hit(val)
    return False, None


class AxeServe:
    """A long-lived ``axe serve`` for one simulator."""

    def __init__(
        self,
        binary: str,
        udid: str,
        env: dict | None = None,
        spawn=None,
        on_spawn=None,
        ready_timeout: float = READY_TIMEOUT_S,
    ):
        self.binary = binary
        self.udid = udid
        self.env = env
        self._spawn = spawn or asyncio.create_subprocess_exec
        # Called before every start: each start is one HID connection
        # (see axe_client._note_hid_connection).
        self._on_spawn = on_spawn
        self.ready_timeout = ready_timeout
        self._proc = None
        self._lock = asyncio.Lock()
        self.start_failures = 0
        self.starts = 0
        # describe-ui answers we could not read: tree reads go back to
        # separate processes for the rest of the run.
        self.reads_ok = True
        self.point_reads_ok = True

    @property
    def disabled(self) -> bool:
        return self.start_failures >= MAX_START_FAILURES

    def eligible(self, args: list[str]) -> bool:
        if self.disabled or len(args) < 2 or args[0] != self.binary:
            return False
        sub = args[1]
        if sub not in SERVE_COMMANDS:
            return False
        # describe-ui --point runs 16-wide in web_content.scan; queueing 38
        # point queries behind one stdin lock took 9.6s vs 2.8s in parallel.
        # --agent commands run 1 at a time and return raw JSON envelopes in ~320ms
        # over serve vs ~2.2-3.7s cold subprocesses.
        if sub == "describe-ui" and (not self.reads_ok or "--point" in args):
            return False
        if (sub != "screenshot" and "--output" in args) or "--udid" not in args:
            return False
        i = args.index("--udid")
        if i + 1 >= len(args) or args[i + 1] != self.udid:
            return False
        # One command per line: a typed newline cannot go over it.
        return not any(("\n" in a or "\r" in a) for a in args)

    @staticmethod
    def line_for(args: list[str]) -> str:
        """The serve line for an ``axe ... --udid X`` argument list."""
        i = args.index("--udid")
        rest = args[1:i] + args[i + 2:]
        return shlex.join(rest) + "\n"

    async def run(self, args: list[str], timeout: float = 15) -> tuple[int, str, str] | None:
        if not self.eligible(args):
            return None
        line = self.line_for(args)
        async with self._lock:
            try:
                await self._ensure_started()
            except _Unusable as e:
                self.start_failures += 1
                logger.warning(
                    "axe serve unavailable (%s; %d/%d)", e, self.start_failures, MAX_START_FAILURES,
                )
                await self._kill()
                return None
            proc = self._proc
            try:
                proc.stdin.write(line.encode())
                await proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError, RuntimeError) as e:
                # Not delivered: the process died since the last command.
                logger.warning("axe serve gone before %r: %s", args[1], e)
                await self._kill()
                return None
            try:
                raw = await asyncio.wait_for(proc.stdout.readline(), timeout=timeout)
            except asyncio.TimeoutError:
                logger.warning("axe serve: %r timed out after %.0f s; restarting it", args[1], timeout)
                await self._kill()
                return -1, "", "TIMEOUT"
            except (ValueError, asyncio.LimitOverrunError) as e:
                await self._kill()
                return -1, "", f"axe serve: answer unreadable ({e})"
            if not raw:
                await self._kill()
                return -1, "", "axe serve exited"
        return self._answer(args, raw)

    def _answer(self, args: list[str], raw: bytes) -> tuple[int, str, str] | None:
        try:
            envelope = json.loads(raw)
        except json.JSONDecodeError:
            return 1, "", f"axe serve: not JSON: {raw[:160]!r}"
        if not isinstance(envelope, dict):
            return 1, "", f"axe serve: unexpected answer: {raw[:160]!r}"
        if envelope.get("didError"):
            error = envelope.get("error") or {}
            message = error.get("message") if isinstance(error, dict) else str(error)
            return 1, "", f"Error: {message or 'axe serve command failed'}"
        if "--agent" in args:
            return 0, raw.decode("utf-8", errors="replace").strip(), ""
        if args[1] != "describe-ui":
            return 0, "", ""
        if "--point" in args:
            ok_point, hit = _point_hit(envelope.get("data"))
            if not ok_point:
                logger.warning("axe serve: describe-ui --point answer not understood; falling back")
                self.point_reads_ok = False
                return None
            return 0, json.dumps(hit), ""
        tree = _tree(envelope.get("data"))
        if tree is None:
            # A read has no side effects: let the caller read it again the
            # old way, and stop asking serve for trees.
            logger.warning(
                "axe serve: describe-ui answer not understood (data keys %s); "
                "tree reads use separate processes",
                sorted((envelope.get("data") or {}).keys()) if isinstance(envelope.get("data"), dict) else "?",
            )
            self.reads_ok = False
            return None
        return 0, json.dumps(tree), ""

    async def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.returncode is None:
            return
        self._proc = None
        if self._on_spawn is not None:
            await self._on_spawn()
        started = time.monotonic()
        try:
            self._proc = await self._spawn(
                self.binary, "serve", "--udid", self.udid,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                env=self.env,
                limit=LINE_LIMIT,
            )
        except OSError as e:
            raise _Unusable(f"cannot start: {e}") from e
        self.starts += 1
        try:
            ready = await asyncio.wait_for(self._proc.stdout.readline(), timeout=self.ready_timeout)
        except asyncio.TimeoutError as e:
            raise _Unusable(f"no ready line in {self.ready_timeout:.0f} s") from e
        if not ready:
            raise _Unusable("exited before its ready line")
        try:
            hello = json.loads(ready)
        except json.JSONDecodeError:
            hello = None
        if isinstance(hello, dict) and hello.get("didError"):
            raise _Unusable(f"refused: {ready[:200]!r}")
        self.start_failures = 0
        logger.info("axe serve ready for %s in %.1f s", self.udid, time.monotonic() - started)

    async def _kill(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None or proc.returncode is not None:
            return
        try:
            proc.kill()
        except ProcessLookupError:
            return
        try:
            await asyncio.wait_for(proc.wait(), timeout=5)
        except asyncio.TimeoutError:
            logger.warning("axe serve did not exit after kill")

    async def restart(self) -> None:
        """Drop the process; the next command starts a new one."""
        async with self._lock:
            await self._kill()

    async def close(self) -> None:
        async with self._lock:
            proc, self._proc = self._proc, None
            if proc is None or proc.returncode is not None:
                return
            try:
                proc.stdin.close()
                await asyncio.wait_for(proc.wait(), timeout=3)
            except (asyncio.TimeoutError, BrokenPipeError, ConnectionResetError):
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
