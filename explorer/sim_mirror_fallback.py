"""Headless iOS Simulator live mirror fallback server.

When macOS ScreenCaptureKit cannot capture a visible Simulator.app GUI window
(e.g. headless ``simctl boot`` or background desktop session), this lightweight
asyncio HTTP server listens on the configured SimMirror port (default 9999) and
serves both ``/snapshot.jpg`` and ``/stream.mjpg`` directly from
``xcrun simctl io <udid> screenshot --type=jpeg`` frames cached at ~1.5 FPS.
"""

from __future__ import annotations

import asyncio
import logging
import tempfile
from pathlib import Path

logger = logging.getLogger("explorer.sim_mirror_fallback")


class HeadlessSimMirror:
    def __init__(self, udid: str, host: str = "0.0.0.0", port: int = 9999, interval_s: float = 1.2) -> None:
        self.udid = udid
        self.host = host
        self.port = int(port)
        self.interval_s = interval_s
        self._latest_jpg: bytes | None = None
        self._last_viewer_at: float = 0.0
        self._server: asyncio.AbstractServer | None = None
        self._capture_task: asyncio.Task | None = None
        self._running = False

    async def start(self) -> bool:
        try:
            self._server = await asyncio.start_server(self._handle_client, self.host, self.port)
        except OSError as exc:
            logger.warning("HeadlessSimMirror could not bind %s:%d (%s)", self.host, self.port, exc)
            return False
        self._running = True
        self._capture_task = asyncio.create_task(self._capture_loop())
        logger.info("HeadlessSimMirror serving live frames for %s on %s:%d", self.udid, self.host, self.port)
        return True

    async def stop(self) -> None:
        self._running = False
        if self._capture_task is not None:
            self._capture_task.cancel()
            try:
                await self._capture_task
            except (asyncio.CancelledError, Exception):
                pass
            self._capture_task = None
        if self._server is not None:
            self._server.close()
            try:
                await self._server.wait_closed()
            except Exception:
                pass
            self._server = None

    async def _capture_once(self) -> bytes | None:
        with tempfile.NamedTemporaryFile(prefix="ta_mirror_", suffix=".jpg", delete=False) as tf:
            tmp_path = Path(tf.name)
        try:
            proc = await asyncio.create_subprocess_exec(
                "xcrun", "simctl", "io", self.udid, "screenshot", "--type=jpeg", str(tmp_path),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.wait_for(proc.wait(), timeout=3.0)
            if proc.returncode == 0 and tmp_path.exists():
                data = tmp_path.read_bytes()
                if data:
                    return data
        except Exception:
            pass
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        return None

    async def _capture_loop(self) -> None:
        import time

        # Capture one initial frame so the first viewer probe gets HTTP 200 immediately,
        # then only poll simctl io while an active viewer has requested frames recently.
        first = await self._capture_once()
        if first:
            self._latest_jpg = first
        while self._running:
            if time.monotonic() - self._last_viewer_at <= 4.0:
                frame = await self._capture_once()
                if frame:
                    self._latest_jpg = frame
                await asyncio.sleep(self.interval_s)
            else:
                await asyncio.sleep(0.5)

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        import time

        try:
            self._last_viewer_at = time.monotonic()
            req_line = await asyncio.wait_for(reader.readline(), timeout=5.0)
            if not req_line:
                return
            parts = req_line.decode("latin-1", errors="replace").split()
            path = parts[1].split("?", 1)[0] if len(parts) >= 2 else "/"
            while True:
                hdr = await asyncio.wait_for(reader.readline(), timeout=5.0)
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break

            if self._latest_jpg is None:
                frame = await self._capture_once()
                if frame:
                    self._latest_jpg = frame

            if path in ("/health", "/status"):
                body = b'{"status":"ok"}'
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
                    + body
                )
                await writer.drain()
                return

            if path == "/snapshot.jpg":
                jpg = self._latest_jpg
                if not jpg:
                    writer.write(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                    await writer.drain()
                    return
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: image/jpeg\r\nCache-Control: no-cache\r\n"
                    + f"Content-Length: {len(jpg)}\r\nConnection: close\r\n\r\n".encode()
                    + jpg
                )
                await writer.drain()
                return

            if path == "/stream.mjpg":
                writer.write(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: multipart/x-mixed-replace; boundary=frame\r\n"
                    b"Cache-Control: no-cache, no-store, must-revalidate\r\n"
                    b"Connection: close\r\n\r\n"
                )
                await writer.drain()
                while self._running and not writer.is_closing():
                    jpg = self._latest_jpg
                    if jpg:
                        chunk = (
                            b"--frame\r\nContent-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpg)}\r\n\r\n".encode()
                            + jpg
                            + b"\r\n"
                        )
                        writer.write(chunk)
                        await writer.drain()
                    await asyncio.sleep(self.interval_s)
                return

            writer.write(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            await writer.drain()
        except Exception:
            pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass
