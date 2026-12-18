"""PER-203: message-bus layer for the 12-module pipeline (Redis Streams).

Built ALONGSIDE the synchronous path and gated by ``TA_BUS_MODE=1`` — the
worker keeps its existing synchronous orchestration when the flag is off,
so the system stays runnable at every step of the migration.

Public surface:
    Envelope          — the message shape on every stream
    BusClient         — async publish / consume / ack over Redis Streams
    stream_for / GROUP — naming helpers + the message-type constants
"""

from explorer.bus.envelope import Envelope, MsgType
from explorer.bus.memory_bus import InMemoryBusClient, reset_memory_bus
from explorer.bus.streams import BusClient, create_bus_client, is_memory_bus_url, stream_for

__all__ = [
    "BusClient",
    "Envelope",
    "InMemoryBusClient",
    "MsgType",
    "create_bus_client",
    "is_memory_bus_url",
    "reset_memory_bus",
    "stream_for",
]
