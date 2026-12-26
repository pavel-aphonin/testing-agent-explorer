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

_ACTIVE_MIRRORS: dict[str, "HeadlessSimMirror"] = {}


def push_mirror_frame(udid: str, jpg_bytes: bytes) -> None:
    """Feed a freshly captured JPEG frame into an active mirror without an extra XPC call."""
    import time

    mirror = _ACTIVE_MIRRORS.get(udid)
    if mirror is not None and jpg_bytes:
        mirror._latest_jpg = jpg_bytes
        mirror._last_pushed_at = time.monotonic()


def _png_to_jpeg_sync(path: Path) -> bytes | None:
    from io import BytesIO
    from PIL import Image

    with Image.open(path) as src:
        img = src.convert("RGB") if src.mode != "RGB" else src.copy()
    # Downscale mirror frames to ~360px wide so browser streaming is crisp and tiny
    if img.width > 420:
        scale = 420.0 / float(img.width)
        img = img.resize((420, int(round(img.height * scale))), Image.BILINEAR)
    jbuf = BytesIO()
    img.save(jbuf, format="JPEG", quality=68)
    return jbuf.getvalue()


def _png_bytes_to_jpeg_sync(raw_png: bytes) -> bytes | None:
    from io import BytesIO
    from PIL import Image

    with Image.open(BytesIO(raw_png)) as src:
        img = src.convert("RGB") if src.mode != "RGB" else src.copy()
    if img.width > 420:
        scale = 420.0 / float(img.width)
        img = img.resize((420, int(round(img.height * scale))), Image.BILINEAR)
    jbuf = BytesIO()
    img.save(jbuf, format="JPEG", quality=68)
    return jbuf.getvalue()


class HeadlessSimMirror:
    def __init__(
        self,
        udid: str,
        host: str = "0.0.0.0",
        port: int = 9999,
        interval_s: float = 0.20,
        platform: str = "ios",
    ) -> None:
        self.udid = udid
        self.host = host
        self.port = int(port)
        self.interval_s = interval_s
        self.platform = (platform or "ios").lower()
        self._latest_jpg: bytes | None = None
        self._last_viewer_at: float | None = None
        self._last_pushed_at: float = 0.0
        self._server: asyncio.AbstractServer | None = None
        self._capture_task: asyncio.Task | None = None
        self._boot_serve = None
        self._running = False

    async def start(self, *, serve_http: bool = True) -> bool:
        if serve_http:
            try:
                self._server = await asyncio.start_server(self._handle_client, self.host, self.port)
            except OSError as exc:
                logger.warning("HeadlessSimMirror could not bind %s:%d (%s)", self.host, self.port, exc)
                return False
        self._running = True
        _ACTIVE_MIRRORS[self.udid] = self
        if self.platform == "ios":
            try:
                from explorer import axe_client
                from explorer.axe_serve import AxeServe
                if axe_client.AXE and axe_client.SERVE_ENABLED and self.udid not in axe_client._servers:
                    env = axe_client._axe_env()
                    env["AXE_HID_STABILIZATION_MS"] = "25"
                    self._boot_serve = AxeServe(axe_client.AXE, self.udid, env=env)
            except Exception:
                self._boot_serve = None
        self._capture_task = asyncio.create_task(self._capture_loop())
        logger.info("HeadlessSimMirror serving live frames for %s on %s:%d", self.udid, self.host, self.port)
        return True

    async def stop(self) -> None:
        self._running = False
        _ACTIVE_MIRRORS.pop(self.udid, None)
        if self._capture_task is not None:
            self._capture_task.cancel()
            try:
                await self._capture_task
            except (asyncio.CancelledError, Exception):
                pass
            self._capture_task = None
        if self._boot_serve is not None:
            try:
                await self._boot_serve.close()
            except Exception:
                pass
            self._boot_serve = None
        if self._server is not None:
            self._server.close()
            try:
                await self._server.wait_closed()
            except Exception:
                pass
            self._server = None

    async def _capture_once(self, allow_busy_skip: bool = True) -> bytes | None:
        if self.platform == "android":
            import os
            import shutil

            sdk = os.environ.get("ANDROID_HOME") or os.environ.get(
                "ANDROID_SDK_ROOT", os.path.expanduser("~/Library/Android/sdk")
            )
            adb_cand = Path(sdk) / "platform-tools" / "adb"
            adb_bin = str(adb_cand) if adb_cand.exists() else (shutil.which("adb") or "adb")
            cmd = [adb_bin, "-s", self.udid, "exec-out", "screencap", "-p"] if self.udid else [adb_bin, "exec-out", "screencap", "-p"]
            try:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=3.5)
                if proc.returncode == 0 and stdout:
                    return await asyncio.to_thread(_png_bytes_to_jpeg_sync, stdout)
            except Exception:
                pass
            return None

        from explorer import axe_client

        main_srv = axe_client._servers.get(self.udid)
        # CRITICAL: Never keep two AxeServe processes connected to the same
        # simulator UDID at once, and NEVER send background mirror screenshot
        # commands over main_srv while the explorer owns main_srv (doing so
        # contends with describe-ui/tap and triggers 3s timeouts + 7s restarts).
        if main_srv is not None and self._boot_serve is not None:
            bs, self._boot_serve = self._boot_serve, None
            try:
                await bs.close()
            except Exception:
                pass
        boot_srv = self._boot_serve if main_srv is None else None
        if boot_srv is not None and allow_busy_skip and boot_srv._lock.locked():
            return None

        with tempfile.NamedTemporaryFile(prefix="ta_mirror_", suffix=".jpg", delete=False) as tf:
            tmp_path = Path(tf.name)
        try:
            if boot_srv is not None:
                res = await boot_srv.run(
                    [boot_srv.binary, "screenshot", "--output", str(tmp_path), "--udid", self.udid],
                    timeout=3.0,
                )
                if res is not None and res[0] == 0 and tmp_path.exists() and tmp_path.stat().st_size > 0:
                    return await asyncio.to_thread(_png_to_jpeg_sync, tmp_path)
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
        import os
        import time

        # Do not run simctl io eagerly on startup when no viewer is connected
        # unless TA_EAGER_MIRROR_FRAME=1; /snapshot.jpg and /stream.mjpg lazily
        # capture on first viewer request so headless runs spend 0.0s on simctl io.
        if os.environ.get("TA_EAGER_MIRROR_FRAME", "").strip() == "1":
            first = await self._capture_once(allow_busy_skip=False)
            if first:
                self._latest_jpg = first
        while self._running:
            now = time.monotonic()
            if self._last_viewer_at is not None and (now - self._last_viewer_at) <= 4.0:
                if now - self._last_pushed_at >= self.interval_s * 0.8:
                    frame = await self._capture_once(allow_busy_skip=True)
                    if frame:
                        self._latest_jpg = frame
                        await asyncio.sleep(self.interval_s)
                    else:
                        # Explorer's AxeServe was mid-command; retry right after it finishes
                        await asyncio.sleep(0.05)
                else:
                    await asyncio.sleep(self.interval_s)
            else:
                await asyncio.sleep(0.6)

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        import time

        try:
            req_line = await asyncio.wait_for(reader.readline(), timeout=5.0)
            if not req_line:
                return
            parts = req_line.decode("latin-1", errors="replace").split()
            path = parts[1].split("?", 1)[0] if len(parts) >= 2 else "/"
            while True:
                hdr = await asyncio.wait_for(reader.readline(), timeout=5.0)
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break

            if path in ("/health", "/status"):
                body = b'{"status":"ok"}'
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
                    + body
                )
                await writer.drain()
                return

            if path in ("/snapshot.jpg", "/stream.mjpg"):
                self._last_viewer_at = time.monotonic()
                if self._latest_jpg is None:
                    frame = await self._capture_once(allow_busy_skip=False)
                    if frame:
                        self._latest_jpg = frame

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
