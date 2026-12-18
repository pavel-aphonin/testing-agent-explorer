"""Zero-Redis in-process event bus for local macOS single-process execution.

Implements ``InMemoryBusClient`` with the exact async surface of
``explorer.bus.streams.BusClient`` so all 13 ``ModuleRunner`` stages and
``ScenarioRunner`` communicate inside one Python ``asyncio`` event loop in
sub-0.1 ms with zero external Redis or Docker dependency.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import os
import time
import weakref
from collections import deque
from dataclasses import dataclass, field

from explorer.bus.envelope import Envelope, MsgType

logger = logging.getLogger("explorer.bus.memory")

STREAM_PREFIX = "ta:"
DEFAULT_STREAM_MAXLEN = int(os.environ.get("TA_BUS_STREAM_MAXLEN", "8192"))
RUN_REPLY_MAXLEN = 64
RUN_REPLY_TTL_SEC = int(os.environ.get("TA_BUS_REPLY_TTL_SEC", "3600"))


def _stream_for(msg_type: MsgType) -> str:
    return f"{STREAM_PREFIX}{msg_type.value}"


def _run_reply_stream_for(msg_type: MsgType, run_id: str) -> str:
    return f"{STREAM_PREFIX}{msg_type.value}:run:{run_id}"


def _normalize_namespace(url: str | None) -> str:
    if not url:
        return "default"
    raw = url.strip()
    if raw.startswith("memory://"):
        rest = raw[len("memory://") :].strip("/")
        return rest or "default"
    return "default"


def _clone_envelope(env: Envelope) -> Envelope:
    """Isolate mutable payload dicts across sibling consumer groups."""
    return Envelope(
        run_id=env.run_id,
        step_id=env.step_id,
        type=env.type,
        payload=copy.deepcopy(env.payload),
        msg_id=env.msg_id,
        ts=env.ts,
    )


@dataclass(slots=True)
class _StreamEntry:
    seq: int
    entry_id: str
    envelope: Envelope


@dataclass
class _GroupState:
    last_delivered_seq: int = 0
    pending: dict[str, tuple[str, float]] = field(default_factory=dict)


class _InMemoryBusHub:
    """Process-wide shared state for one ``memory://`` namespace."""

    def __init__(self, maxlen: int = DEFAULT_STREAM_MAXLEN) -> None:
        self._maxlen = maxlen
        self._seq: int = 0
        self._streams: dict[str, deque[_StreamEntry]] = {}
        self._reply_streams: dict[str, deque[_StreamEntry]] = {}
        self._reply_updated_at: dict[str, float] = {}
        self._groups: dict[tuple[str, str], _GroupState] = {}
        # Conditions are bound per active event loop so repeated asyncio.run()
        # calls in tests never collide across closed event loops.
        self._loop_conditions: weakref.WeakKeyDictionary[
            asyncio.AbstractEventLoop, dict[str, asyncio.Condition]
        ] = weakref.WeakKeyDictionary()

    def next_entry(self, env: Envelope) -> _StreamEntry:
        self._seq += 1
        entry_id = f"{int(time.time() * 1000)}-{self._seq}"
        return _StreamEntry(seq=self._seq, entry_id=entry_id, envelope=_clone_envelope(env))

    def condition_for(self, stream_key: str) -> asyncio.Condition:
        loop = asyncio.get_running_loop()
        conds = self._loop_conditions.get(loop)
        if conds is None:
            conds = {}
            self._loop_conditions[loop] = conds
        cond = conds.get(stream_key)
        if cond is None:
            cond = asyncio.Condition()
            conds[stream_key] = cond
        return cond

    def stream_deque(self, stream_key: str) -> deque[_StreamEntry]:
        dq = self._streams.get(stream_key)
        if dq is None:
            dq = deque(maxlen=self._maxlen)
            self._streams[stream_key] = dq
        return dq

    def reply_deque(self, reply_key: str) -> deque[_StreamEntry]:
        self._evict_expired_replies()
        dq = self._reply_streams.get(reply_key)
        if dq is None:
            dq = deque(maxlen=RUN_REPLY_MAXLEN)
            self._reply_streams[reply_key] = dq
        self._reply_updated_at[reply_key] = time.monotonic()
        return dq

    def ensure_group(self, stream_key: str, group: str) -> _GroupState:
        self.stream_deque(stream_key)
        key = (stream_key, group)
        state = self._groups.get(key)
        if state is None:
            state = _GroupState(last_delivered_seq=0)
            self._groups[key] = state
        return state

    def _evict_expired_replies(self) -> None:
        if len(self._reply_updated_at) < 256:
            return
        cutoff = time.monotonic() - RUN_REPLY_TTL_SEC
        stale = [k for k, ts in self._reply_updated_at.items() if ts < cutoff]
        for k in stale:
            self._reply_updated_at.pop(k, None)
            self._reply_streams.pop(k, None)


_HUBS: dict[str, _InMemoryBusHub] = {}


def _get_hub(namespace: str) -> _InMemoryBusHub:
    hub = _HUBS.get(namespace)
    if hub is None:
        hub = _InMemoryBusHub()
        _HUBS[namespace] = hub
    return hub


def reset_memory_bus(url: str | None = None) -> None:
    """Clear in-memory streams/groups (all namespaces when ``url`` is None)."""
    if url is None:
        _HUBS.clear()
    else:
        _HUBS.pop(_normalize_namespace(url), None)


class InMemoryBusClient:
    """Zero-Redis async publish/consume/ack client backed by process memory."""

    def __init__(self, url: str | None = None, *, consumer_name: str | None = None):
        self._url = url or "memory://"
        self._namespace = _normalize_namespace(self._url)
        self._consumer = consumer_name or f"c-{os.getpid()}"
        self._hub: _InMemoryBusHub | None = None
        self._run_cursors: dict[str, int] = {}

    async def connect(self) -> None:
        if self._hub is None:
            self._hub = _get_hub(self._namespace)
            logger.info(
                "InMemoryBusClient connected to memory://%s (consumer=%s)",
                self._namespace,
                self._consumer,
            )

    async def aclose(self) -> None:
        self._hub = None

    async def publish(self, env: Envelope) -> str:
        """Append ``env`` to its stream and dual-publish GROUND_VERIFIED per-run replies."""
        assert self._hub is not None, "call connect() first"
        hub = self._hub
        stream_key = _stream_for(env.type)
        entry = hub.next_entry(env)

        cond = hub.condition_for(stream_key)
        async with cond:
            hub.stream_deque(stream_key).append(entry)
            cond.notify_all()

        if env.type is MsgType.GROUND_VERIFIED and env.run_id:
            reply_key = _run_reply_stream_for(env.type, str(env.run_id))
            reply_cond = hub.condition_for(reply_key)
            async with reply_cond:
                hub.reply_deque(reply_key).append(entry)
                reply_cond.notify_all()

        return entry.entry_id

    async def consume_run_reply(
        self,
        msg_type: MsgType,
        run_id: str,
        *,
        count: int = 8,
        block_ms: int = 5000,
    ) -> list[tuple[str, Envelope]]:
        """Read envelopes dedicated to ``run_id`` without consumer-group contention."""
        assert self._hub is not None, "call connect() first"
        hub = self._hub
        reply_key = _run_reply_stream_for(msg_type, run_id)
        last_seq = self._run_cursors.get(reply_key, 0)
        limit = max(1, int(count))
        deadline = time.monotonic() + max(0.0, block_ms / 1000.0)

        cond = hub.condition_for(reply_key)
        async with cond:
            while True:
                dq = hub._reply_streams.get(reply_key)
                if dq:
                    ready = [e for e in dq if e.seq > last_seq]
                    if ready:
                        batch = ready[:limit]
                        self._run_cursors[reply_key] = batch[-1].seq
                        return [(e.entry_id, _clone_envelope(e.envelope)) for e in batch]

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return []
                try:
                    await asyncio.wait_for(cond.wait(), timeout=remaining)
                except TimeoutError:
                    return []

    async def ensure_group(self, msg_type: MsgType, group: str) -> None:
        """Idempotently register consumer ``group`` on ``msg_type``'s stream."""
        assert self._hub is not None, "call connect() first"
        stream_key = _stream_for(msg_type)
        cond = self._hub.condition_for(stream_key)
        async with cond:
            self._hub.ensure_group(stream_key, group)

    async def consume_group(
        self,
        msg_type: MsgType,
        group: str,
        *,
        count: int = 4,
        block_ms: int = 2000,
    ) -> list[tuple[str, Envelope]]:
        """Consume up to ``count`` undelivered messages for ``group``."""
        assert self._hub is not None, "call connect() first"
        hub = self._hub
        stream_key = _stream_for(msg_type)
        limit = max(1, int(count))
        deadline = time.monotonic() + max(0.0, block_ms / 1000.0)

        cond = hub.condition_for(stream_key)
        async with cond:
            state = hub.ensure_group(stream_key, group)
            while True:
                dq = hub.stream_deque(stream_key)
                ready = [e for e in dq if e.seq > state.last_delivered_seq]
                if ready:
                    batch = ready[:limit]
                    state.last_delivered_seq = batch[-1].seq
                    now = time.monotonic()
                    out: list[tuple[str, Envelope]] = []
                    for entry in batch:
                        state.pending[entry.entry_id] = (self._consumer, now)
                        out.append((entry.entry_id, _clone_envelope(entry.envelope)))
                    return out

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return []
                try:
                    await asyncio.wait_for(cond.wait(), timeout=remaining)
                except TimeoutError:
                    return []

    async def consume(
        self,
        msg_type: MsgType,
        group: str,
        *,
        count: int = 1,
        block_ms: int = 5000,
    ) -> list[tuple[str, Envelope]]:
        """Alias matching ``BusClient.consume`` used by ``ModuleRunner``."""
        return await self.consume_group(
            msg_type, group, count=count, block_ms=block_ms
        )

    async def ack(self, msg_type: MsgType, group: str, *entry_ids: str) -> None:
        """Mark one or more entry IDs acknowledged in ``group``."""
        assert self._hub is not None, "call connect() first"
        if not entry_ids:
            return
        stream_key = _stream_for(msg_type)
        cond = self._hub.condition_for(stream_key)
        async with cond:
            state = self._hub._groups.get((stream_key, group))
            if state is not None:
                for eid in entry_ids:
                    state.pending.pop(eid, None)
