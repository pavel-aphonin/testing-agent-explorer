"""Private Mac demo: file picker, local mirror and batched report transport."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import logging
import os
import plistlib
import re
import secrets
import shutil
import subprocess
import time
import uuid
from pathlib import Path

import httpx
from PIL import Image

log = logging.getLogger(__name__)
PORT = 48937
FIELDS = ("screenshot_b64", "screenshot_before_b64", "screenshot_after_b64")


def preview(encoded: str) -> str | None:
    """Resize only the copy sent to the report. Keep simulator pixels intact."""
    try:
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
            if image.width * image.height > 20_000_000:
                return None
            for size, quality in ((960, 78), (720, 68), (480, 55)):
                image.thumbnail((size, size), Image.Resampling.LANCZOS)
                output = io.BytesIO()
                image.convert("RGB").save(output, format="JPEG", quality=quality, optimize=True)
                if output.tell() <= 100_000:
                    return base64.b64encode(output.getvalue()).decode("ascii")
    except (OSError, ValueError, Image.DecompressionBombError):
        log.warning("Skipped invalid demo preview")
    return None


class ReportBatch:
    """One in-flight ordered batch, including retries after an ambiguous response."""
    def __init__(self, client, run_id, cancelled):
        self.client, self.run_id, self.cancelled = client, run_id, cancelled
        self.pending = []
        self.sequence = 1
        self.lock = asyncio.Lock()
        self.timer = None
        self.failure = None
        self.references = {}
        self.remaining = 2_000_000

    async def add(self, event):
        event = dict(event)
        event.pop("screenshot_path", None)
        if event["type"] == "error":
            # CLI exceptions can contain the local build path.
            event["message"] = "Local demo failed. See the paired Mac for details."
        async with self.lock:
            if self.failure:
                raise self.failure
            # A node can occur again on both sides of many edges. Only transfer
            # its JPEG once. References always follow their first use in order.
            for field in FIELDS:
                raw = event.get(field)
                if not raw:
                    continue
                digest = hashlib.sha256(raw.encode()).digest()
                if digest in self.references:
                    event[field] = self.references[digest]
                    continue
                encoded = await asyncio.to_thread(preview, raw) if self.remaining else None
                jpeg = base64.b64decode(encoded) if encoded else None
                if not jpeg or len(jpeg) > self.remaining:
                    event[field] = None
                    continue
                self.remaining -= len(jpeg)
                event[field] = encoded
                self.references[digest] = "preview:" + hashlib.sha256(jpeg).hexdigest()
            if self.pending and len(json.dumps([*self.pending, event])) > 2_500_000:
                await self._flush()
            self.pending.append(event)
            if len(self.pending) >= 12 or event["type"] in ("error", "status_change"):
                await self._flush()
            elif self.timer is None:
                self.timer = asyncio.create_task(self._deadline())

    async def _deadline(self):
        await asyncio.sleep(4)
        async with self.lock:
            try:
                await self._flush()
            except Exception as exc:
                self.failure = exc

    async def _flush(self):
        if self.timer and self.timer is not asyncio.current_task():
            self.timer.cancel()
        self.timer = None
        if not self.pending:
            return
        url = f"{self.client._base_url}/api/internal/runs/{self.run_id}/events"
        body = {"sequence": self.sequence, "events": self.pending}
        for attempt in range(3):
            try:
                response = await self.client._client.post(url, headers=self.client._headers, json=body)
                if response.status_code == 409:
                    self.failure = self.cancelled(self.run_id, "Demo ended")
                    raise self.failure
                response.raise_for_status()
                self.sequence += 1
                self.pending = []
                return
            except httpx.HTTPError as exc:
                if attempt == 2 or (isinstance(exc, httpx.HTTPStatusError)
                                    and exc.response.status_code < 500 and exc.response.status_code != 429):
                    self.failure = exc
                    raise
                await asyncio.sleep(.3 * (attempt + 1))

    async def close(self):
        async with self.lock:
            if self.timer:
                self.timer.cancel()
            if not self.failure:
                await self._flush()


def choose_build():
    """Only a native file chooser can select a path. Never accept paths from HTTP."""
    prompt = 'POSIX path of (choose file with prompt "Markov · .app / .apk" of type {"com.apple.application-bundle", "apk"})'
    result = subprocess.run(["/usr/bin/osascript", "-e", prompt], capture_output=True,
                            text=True, timeout=90)
    if result.returncode:
        # Only errAEUserCanceled is a normal dismissal. A broken picker must
        # surface as a failed request, without disclosing local paths to the web.
        code = re.search(r"\((-?\d+)\)\s*$", result.stderr)
        if code and code[1] == "-128":
            log.debug("Native file picker cancelled")
            return None
        log.warning("Native file picker failed (OS error %s)", code[1] if code else "unknown")
        raise ValueError("Native file picker unavailable")
    if not result.stdout.strip():
        raise ValueError("Empty file picker result")
    path = Path(result.stdout.rstrip("\n")).resolve(strict=True)
    return identify_build(path)


def identify_build(path):
    if path.suffix.lower() == ".app" and path.is_dir():
        info = plistlib.loads((path / "Info.plist").read_bytes())
        bundle = info["CFBundleIdentifier"]
        platform = "ios"
    elif path.suffix.lower() == ".apk" and path.is_file():
        sdk = Path(os.environ.get("ANDROID_HOME") or Path.home() / "Library/Android/sdk")
        tools = sorted((sdk / "build-tools").glob("*/aapt"), reverse=True)
        binary = shutil.which("aapt") or (str(tools[0]) if tools else None)
        if not binary:
            raise ValueError("Android SDK build-tools required")
        result = subprocess.run([binary, "dump", "badging", str(path)], capture_output=True,
                                timeout=15, text=True, check=True)
        bundle = re.search(r"package: name='([^']+)'", result.stdout)[1]
        platform = "android"
    else:
        raise ValueError("Unsupported app")
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,200}", bundle):
        raise ValueError("Invalid package identifier")
    return path, bundle, platform


class LocalBridge:
    """Loopback only. The cloud sees the build handle, never the view capability."""
    def __init__(self, client):
        self.client = client
        self.wake = asyncio.Event()
        self.selection = None
        self.active = None
        self.choosing = False
        self.server = None
        self.only = os.getenv("TA_LOCAL_DEMO_ONLY") == "1"
        self.origin = os.getenv("TA_DEMO_WEB_ORIGIN", "https://app.markovagent.app")

    async def start(self):
        self.server = await asyncio.start_server(self._handle, "127.0.0.1", PORT, limit=8192)

    async def close(self):
        if self.server:
            self.server.close()
            await self.server.wait_closed()

    def activate(self, config):
        ref = config.get("app_file_path") or ""
        if not ref.startswith("local:"):
            return
        s = self.selection
        if (not s or s["ref"] != ref or s["bundle"] != config["bundle_id"]
                or s["platform"] != config["platform"] or time.monotonic() > s["expires"]):
            raise ValueError("Please select this build again on the paired Mac")
        config["_local_path"] = s["path"]
        if scorer := s.get("byok"):
            if scorer.selection and scorer.selection == config.get("byok_selection"):
                async def authorize():
                    response = await self.client._client.post(
                        self.client._base_url + "/api/internal/runs/" + str(uuid.UUID(str(config["run_id"]))) + "/byok",
                        headers=self.client._headers)
                    return response.status_code == 200 and response.json().get("selection") == scorer.selection
                scorer.authorize = authorize
                config["_personal_priors"] = scorer
            else:
                scorer.close()
                if config.get("byok_selection"):
                    raise ValueError("Personal model selection changed")
        elif config.get("byok_selection"):
            raise ValueError("Choose the build and confirm the personal model again")
        self.active = (s["key"], config)
        self.selection = None

    async def dispatch(self, method, path, key, language=None):
        if method == "POST" and path == "/choose" and key == "choose":
            if self.choosing or self.active:
                return 409, {}
            self.choosing = True
            try:
                response = await self.client._client.post(
                    self.client._base_url + "/api/internal/runs/heartbeat",
                    headers=self.client._headers, json={})
                response.raise_for_status()
                identity = response.json()
                if not identity.get("workspace_id") or not identity.get("node_id"):
                    return 403, {}
                chosen = await asyncio.to_thread(choose_build)
                if not chosen:
                    return 204, {}
                selected, bundle, platform = chosen
                from explorer.personal_keys import select_planner
                byok = await select_planner(self.client, language=language)
                ref = f"local:{identity['node_id']}:{uuid.uuid4().hex}"
                key = secrets.token_urlsafe(32)
                self.selection = dict(ref=ref, key=key, path=selected, bundle=bundle, byok=byok,
                                      platform=platform, expires=time.monotonic()+900)
                return 200, dict(upload_id=ref, bundle_id=bundle, app_name=selected.stem, byok=bool(byok),
                                 selection=byok.selection if byok else None,
                                 platform=platform, workspace=identity["workspace_id"], key=key)
            finally:
                self.choosing = False
        if method == "POST" and path == "/wake" and self.selection and key == self.selection["key"]:
            self.wake.set()
            return 204, {}
        if method == "GET" and self.active and key == self.active[0]:
            config = self.active[1]
            if path == "/frame/" + str(config["run_id"]):
                mirror = config.get("_demo_mirror")
                frame = (mirror and mirror._latest_jpg) or config.get("_latest_mirror_jpeg")
                return (200, frame) if frame else (204, {})
        return 404, {}

    async def _handle(self, reader, writer):
        try:
            raw = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 3)
            first, *lines = raw.decode("ascii").strip().split("\r\n")
            method, path, _ = first.split()
            headers = {k.lower(): v.strip() for k, v in (line.split(":", 1) for line in lines)}
            if (headers.get("host") != f"127.0.0.1:{PORT}" or headers.get("origin") != self.origin
                    or "transfer-encoding" in headers):
                return
            try:
                length = int(headers.get("content-length", "0"))
                if (method == "POST" and path == "/keys" and headers.get("x-markov-local") == "manage"
                        and 0 < length <= 8192):
                    from explorer.personal_keys import manage
                    data = json.loads(await asyncio.wait_for(reader.readexactly(length), 3))
                    status, value = await manage(self.client, data)
                elif length:
                    return
                else:
                    status, value = (204, {}) if method == "OPTIONS" else await self.dispatch(
                        method, path, headers.get("x-markov-local", ""),
                        language=headers.get("accept-language"),
                    )
            except Exception:
                status, value = 422, {}
            jpeg = isinstance(value, bytes)
            body = value if jpeg else (json.dumps(value).encode() if value else b"")
            writer.write((
                f"HTTP/1.1 {status} Local\r\nConnection: close\r\nCache-Control: no-store\r\n"
                f"Access-Control-Allow-Origin: {self.origin}\r\nAccess-Control-Allow-Methods: GET, POST\r\n"
                "Access-Control-Allow-Headers: X-Markov-Local\r\nAccess-Control-Max-Age: 600\r\n"
                "Access-Control-Allow-Private-Network: true\r\n"
                f"Content-Type: {'image/jpeg' if jpeg else 'application/json'}\r\n"
                f"Content-Length: {len(body)}\r\n\r\n"
            ).encode() + body)
            await writer.drain()
        except (asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError,
                ConnectionError, ValueError):
            pass
        finally:
            writer.close()
