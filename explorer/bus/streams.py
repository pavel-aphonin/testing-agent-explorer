"""PER-203: Redis Streams client for the bus.

Thin async wrapper over redis-py's stream commands. One ``BusClient``
per process (worker or a module-runner). Consumer groups give us
at-least-once delivery + load-balancing if we ever run >1 instance of
a module; XACK marks a message done; un-acked messages are reclaimable
(dead-letter handling is Phase 6, not here).

Stream naming: ``ta:<msg-type>`` e.g. ``ta:plan.produced``. The ``ta:``
prefix keeps our streams clear of the backend's existing run-event
pub/sub channels on the same Redis.
"""

from __future__ import annotations

import logging
import os

import redis.asyncio as aioredis

from explorer.bus.envelope import Envelope, MsgType

logger = logging.getLogger("explorer.bus")

STREAM_PREFIX = "ta:"
DEFAULT_STREAM_MAXLEN = int(os.environ.get("TA_BUS_STREAM_MAXLEN", "8192"))
RUN_REPLY_TTL_SEC = int(os.environ.get("TA_BUS_REPLY_TTL_SEC", "3600"))


def stream_for(msg_type: MsgType) -> str:
    """Stream key for a message type."""
    return f"{STREAM_PREFIX}{msg_type.value}"


def run_reply_stream_for(msg_type: MsgType, run_id: str) -> str:
    """Per-run isolated reply stream key — prevents cross-worker XREADGROUP stealing."""
    return f"{STREAM_PREFIX}{msg_type.value}:run:{run_id}"


def _redis_url() -> str:
    # Worker is a host process; Redis is exposed by docker on localhost.
    # Overridable for container / remote deploys.
    return os.environ.get("TA_REDIS_URL", "redis://localhost:6379/0")


class BusClient:
    """Async publish/consume/ack over Redis Streams."""

    def __init__(self, url: str | None = None, *, consumer_name: str | None = None):
        self._url = url or _redis_url()
        self._consumer = consumer_name or f"c-{os.getpid()}"
        self._redis: aioredis.Redis | None = None
        self._run_cursors: dict[str, str] = {}

    async def connect(self) -> None:
        if self._redis is None:
            # decode_responses=False — Envelope.from_fields tolerates
            # bytes; keeping raw avoids a decode pass on the payload.
            self._redis = aioredis.from_url(self._url)
            await self._redis.ping()
            logger.info("BusClient connected to %s (consumer=%s)", self._url, self._consumer)

    async def aclose(self) -> None:
        if self._redis is not None:
            await self._redis.aclose()
            self._redis = None

    async def publish(self, env: Envelope) -> str:
        """XADD the envelope to its type's stream (bounded MAXLEN).

        For terminal GROUND_VERIFIED envelopes, also dual-publishes to an
        isolated per-run reply stream ``ta:ground.verified:run:<run_id>``
        with TTL so N concurrent workers never steal each other's replies.
        """
        assert self._redis is not None, "call connect() first"
        stream = stream_for(env.type)
        fields = env.to_fields()
        if env.type is MsgType.GROUND_VERIFIED and env.run_id:
            reply_stream = run_reply_stream_for(env.type, str(env.run_id))
            pipe = self._redis.pipeline(transaction=False)
            pipe.xadd(stream, fields, maxlen=DEFAULT_STREAM_MAXLEN, approximate=True)
            pipe.xadd(reply_stream, fields, maxlen=64, approximate=True)
            pipe.expire(reply_stream, RUN_REPLY_TTL_SEC)
            res = await pipe.execute()
            entry_id = res[0]
        else:
            entry_id = await self._redis.xadd(
                stream, fields, maxlen=DEFAULT_STREAM_MAXLEN, approximate=True
            )
        return entry_id.decode() if isinstance(entry_id, bytes) else str(entry_id)

    async def consume_run_reply(
        self,
        msg_type: MsgType,
        run_id: str,
        *,
        count: int = 8,
        block_ms: int = 5000,
    ) -> list[tuple[str, Envelope]]:
        """Read envelopes dedicated to ``run_id`` without consumer-group contention."""
        assert self._redis is not None, "call connect() first"
        reply_stream = run_reply_stream_for(msg_type, run_id)
        last_id = self._run_cursors.get(reply_stream, "0-0")
        resp = await self._redis.xread(
            {reply_stream: last_id}, count=count, block=block_ms
        )
        out: list[tuple[str, Envelope]] = []
        if not resp:
            return out
        for _stream, entries in resp:
            for entry_id, fields in entries:
                eid = entry_id.decode() if isinstance(entry_id, bytes) else str(entry_id)
                self._run_cursors[reply_stream] = eid
                try:
                    out.append((eid, Envelope.from_fields(fields)))
                except Exception as exc:
                    logger.warning("undecodable run reply %s: %s", eid, exc)
        return out

    async def ensure_group(self, msg_type: MsgType, group: str) -> None:
        """Create the consumer group (and the stream) if absent.

        MKSTREAM creates the stream so a consumer can subscribe before
        any producer has published. BUSYGROUP (group already exists) is
        swallowed — idempotent bootstrap.
        """
        assert self._redis is not None, "call connect() first"
        stream = stream_for(msg_type)
        try:
            await self._redis.xgroup_create(stream, group, id="0", mkstream=True)
            logger.info("created consumer group %s on %s", group, stream)
        except aioredis.ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    async def consume(
        self,
        msg_type: MsgType,
        group: str,
        *,
        count: int = 1,
        block_ms: int = 5000,
    ) -> list[tuple[str, Envelope]]:
        """XREADGROUP one batch. Returns [(entry_id, Envelope)].

        ``entry_id`` is Redis's native stream id — pass it back to
        ``ack()``. Empty list on timeout (block_ms elapsed with nothing
        new), so callers loop.
        """
        assert self._redis is not None, "call connect() first"
        stream = stream_for(msg_type)
        resp = await self._redis.xreadgroup(
            group, self._consumer, {stream: ">"}, count=count, block=block_ms,
        )
        out: list[tuple[str, Envelope]] = []
        if not resp:
            return out
        # resp: [(stream, [(entry_id, {field:val}), ...])]
        for _stream, entries in resp:
            for entry_id, fields in entries:
                eid = entry_id.decode() if isinstance(entry_id, bytes) else str(entry_id)
                try:
                    out.append((eid, Envelope.from_fields(fields)))
                except Exception as exc:
                    logger.warning("undecodable bus message %s: %s — acking to skip", eid, exc)
                    await self.ack(msg_type, group, eid)
        return out

    async def ack(self, msg_type: MsgType, group: str, entry_id: str) -> None:
        assert self._redis is not None, "call connect() first"
        await self._redis.xack(stream_for(msg_type), group, entry_id)
