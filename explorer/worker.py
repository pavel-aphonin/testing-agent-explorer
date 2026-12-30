"""Explorer worker daemon — runs on the host, executes pending runs.

This worker connects an OUT-OF-PROCESS backend (running in Docker) to
host-side simulator tools (xcrun, AXe, Appium, Metro CDP). It cannot
live inside the backend container because the backend container has
no access to /Applications/Xcode or to a running iOS Simulator.

The worker loop:
    1. Poll POST /api/internal/runs/claim every POLL_INTERVAL seconds.
       The endpoint atomically transitions the oldest pending run to
       running and returns its config.
    2. If a run was claimed, execute it. The worker streams events
       (screen_discovered, edge_discovered, log, error, stats_update,
       status_change) back to POST /api/internal/runs/{id}/event.
    3. On success, post a final status_change to "completed".
       On exception, post status_change to "failed" with error message.

Worker uses a single execution backend — RealExecutor — that drives the
PUCT + Go-Explore engine against a real iOS simulator / Android emulator
through xcrun / Appium / AXe. The synthetic executor that previously
generated fake screens for pipe-validation was removed in PER-48: it
silently swallowed real-app uploads when accidentally left enabled and
confused users about whether their build had actually been explored.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import plistlib
import re
import shutil
import signal
import stat
import time
from urllib.parse import urlsplit
import zipfile
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

DEFAULT_BACKEND_URL = "http://localhost:8000"
DEFAULT_POLL_INTERVAL = 3.0  # seconds between claim attempts when idle
CLOUD_ECO_DEEP_IDLE_SEC = 330.0  # 5.5 min > Neon 300s auto-suspend, < backend 420s freshness
DEFAULT_CACHE_DIR = Path("~/Library/Application Support/Markov/cache")
MIRROR_PUSH_FPS = 6.0
MIRROR_HTTP_TIMEOUT_SEC = 1.5


def is_remote_cloud_backend(backend_url: str) -> bool:
    """Return True when connected to a remote HTTPS cloud deployment (e.g. Vercel)
    where idle query backoff enables serverless DB scale-to-zero ($0/mo)."""
    if os.environ.get("TA_ECO_BACKOFF", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    parts = urlsplit((backend_url or "").strip())
    if parts.scheme.lower() != "https":
        return False
    host = (parts.hostname or "").lower()
    if not host or host in (
        "localhost",
        "127.0.0.1",
        "::1",
        "host.docker.internal",
    ):
        return False
    return True


def compute_adaptive_poll_delay(
    *,
    base_poll: float,
    idle_seconds: float,
    is_cloud: bool,
) -> float:
    """Compute progressive idle poll delay.

    * Local Docker / custom sub-second test intervals: always ``base_poll``.
    * Remote HTTPS cloud (Vercel + Neon Free Tier):
        - ``0 .. 90s``   warm window: ``base_poll`` (3s) for instant run pickup
        - ``90 .. 240s`` light idle:  15s
        - ``240 .. 420s`` pre-sleep:  60s
        - ``>= 420s``    eco-sleep:   330s (5.5 min -> lets Neon suspend after 300s
                                      while keeping runner Online inside 420s TTL)
    """
    if not is_cloud or base_poll < 1.0:
        return base_poll
    if idle_seconds < 90.0:
        return base_poll
    if idle_seconds < 240.0:
        return max(base_poll, 15.0)
    if idle_seconds < 420.0:
        return max(base_poll, 60.0)
    return max(base_poll, CLOUD_ECO_DEEP_IDLE_SEC)

_MACHO_MAGICS: frozenset[bytes] = frozenset(
    {
        b"\xfe\xed\xfa\xce",  # MH_MAGIC (32-bit)
        b"\xce\xfa\xed\xfe",  # MH_CIGAM (32-bit, byte-swapped)
        b"\xfe\xed\xfa\xcf",  # MH_MAGIC_64 (64-bit)
        b"\xcf\xfa\xed\xfe",  # MH_CIGAM_64 (64-bit, byte-swapped)
        b"\xca\xfe\xba\xbe",  # FAT_MAGIC (Universal)
        b"\xbe\xba\xfe\xca",  # FAT_CIGAM
        b"\xca\xfe\xba\xbf",  # FAT_MAGIC_64
        b"\xbf\xba\xfe\xca",  # FAT_CIGAM_64
    }
)

EventSink = Callable[[dict[str, Any]], Awaitable[None]]


def _is_executable_header(header: bytes) -> bool:
    """Return True if ``header`` starts with a Mach-O magic number or shebang."""
    if len(header) >= 4 and header[:4] in _MACHO_MAGICS:
        return True
    return header.startswith(b"#!")


def _safe_zip_relpath(member_name: str) -> Path | None:
    """Return sanitized relative Path inside archive, or None for __MACOSX / unsafe entries."""
    norm = member_name.replace("\\", "/").lstrip("/")
    if not norm:
        return None
    parts = Path(norm).parts
    if not parts or any(p in ("..", ".") for p in parts):
        return None
    if "__MACOSX" in parts or parts[-1].startswith("._"):
        return None
    return Path(*parts)


def _ensure_bundle_executables_chmod(root: Path) -> None:
    """Ensure CFBundleExecutable targets in *.app and *.framework bundles have 0755."""
    for bundle_dir in list(root.rglob("*.app")) + list(root.rglob("*.framework")):
        if not bundle_dir.is_dir():
            continue
        plist_candidates = [
            bundle_dir / "Info.plist",
            bundle_dir / "Resources" / "Info.plist",
            bundle_dir / "Versions" / "Current" / "Resources" / "Info.plist",
        ]
        for plist_path in plist_candidates:
            if not plist_path.is_file():
                continue
            try:
                info = plistlib.loads(plist_path.read_bytes())
            except Exception:
                continue
            exe_name = info.get("CFBundleExecutable") if isinstance(info, dict) else None
            if not exe_name or not isinstance(exe_name, str):
                continue
            for exe_candidate in (
                bundle_dir / exe_name,
                bundle_dir / "Versions" / "Current" / exe_name,
                bundle_dir / "Versions" / "A" / exe_name,
            ):
                try:
                    if exe_candidate.is_symlink():
                        resolved = exe_candidate.resolve()
                        if resolved.is_file() and str(resolved).startswith(str(root.resolve())):
                            os.chmod(resolved, 0o755)
                    elif exe_candidate.is_file():
                        os.chmod(exe_candidate, 0o755)
                except OSError:
                    pass


def extract_app_archive(
    archive_path: str | Path,
    dest_dir: str | Path,
    *,
    platform: str = "ios",
) -> Path:
    """Extract or locate an installable ``*.app`` (iOS) or ``*.apk`` (Android) from ``archive_path``.

    Preserves:
      * Unix ``0755`` executable bits on all Mach-O binaries, ``#!`` scripts,
        and ``CFBundleExecutable`` targets (even when zip external_attr was stripped)
      * Symbolic links inside ``.framework`` bundles (``S_IFLNK`` zip entries)
      * Skips ``__MACOSX`` metadata and AppleDouble ``._*`` files
      * Detects raw ``.apk`` archives (which are themselves ZIP files containing
        ``AndroidManifest.xml``) so they are kept intact for ``adb install``.
    """
    src = Path(archive_path)
    out_root = Path(dest_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    plat = (platform or "ios").strip().lower()

    if src.is_dir() and src.suffix.lower() == ".app":
        _ensure_bundle_executables_chmod(src.parent)
        return src

    if src.suffix.lower() == ".apk":
        if src.parent.resolve() != out_root.resolve():
            target_apk = out_root / src.name
            shutil.copy2(src, target_apk)
            return target_apk
        return src

    if not zipfile.is_zipfile(src):
        raise ValueError(f"Unsupported or corrupt app archive: {src}")

    with zipfile.ZipFile(src, "r") as zf:
        names_set = set(zf.namelist())
        # An APK is a ZIP archive with AndroidManifest.xml at its root — keep intact!
        if "AndroidManifest.xml" in names_set and ("classes.dex" in names_set or plat == "android"):
            apk_dest = src if src.suffix.lower() == ".apk" else out_root / f"{src.stem}.apk"
            if src.resolve() != apk_dest.resolve():
                shutil.copy2(src, apk_dest)
            return apk_dest

        extract_dir = out_root / "extracted"
        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        extract_dir.mkdir(parents=True, exist_ok=True)

        for zi in zf.infolist():
            rel = _safe_zip_relpath(zi.filename)
            if rel is None:
                continue
            target_path = extract_dir / rel
            unix_mode = (zi.external_attr >> 16) & 0xFFFF

            if stat.S_ISLNK(unix_mode):
                link_target = zf.read(zi).decode("utf-8", errors="surrogateescape")
                target_path.parent.mkdir(parents=True, exist_ok=True)
                if target_path.exists() or target_path.is_symlink():
                    target_path.unlink()
                os.symlink(link_target, target_path)
                continue

            if zi.is_dir() or stat.S_ISDIR(unix_mode):
                target_path.mkdir(parents=True, exist_ok=True)
                continue

            target_path.parent.mkdir(parents=True, exist_ok=True)
            header = b""
            with zf.open(zi, "r") as reader, open(target_path, "wb") as writer:
                while True:
                    chunk = reader.read(262144)
                    if not chunk:
                        break
                    if len(header) < 4:
                        header += chunk[: 4 - len(header)]
                    writer.write(chunk)

            perm_bits = unix_mode & 0o777
            if _is_executable_header(header) or (perm_bits & 0o111):
                os.chmod(target_path, (perm_bits | 0o755) if perm_bits else 0o755)
            elif perm_bits:
                os.chmod(target_path, perm_bits)
            else:
                os.chmod(target_path, 0o644)

    _ensure_bundle_executables_chmod(extract_dir)

    if plat == "android":
        apks = sorted(
            (p for p in extract_dir.rglob("*.apk") if p.is_file() and "__MACOSX" not in p.parts),
            key=lambda p: (len(p.parts), p.name),
        )
        if apks:
            return apks[0]

    apps = sorted(
        (p for p in extract_dir.rglob("*.app") if p.is_dir() and "__MACOSX" not in p.parts),
        key=lambda p: (len(p.parts), p.name),
    )
    if apps:
        return apps[0]

    apks = sorted(
        (p for p in extract_dir.rglob("*.apk") if p.is_file() and "__MACOSX" not in p.parts),
        key=lambda p: (len(p.parts), p.name),
    )
    if apks:
        return apks[0]

    raise FileNotFoundError(
        f"No installable *.app or *.apk bundle found inside archive {src}"
    )


# ----------------------------------------------------------------------------
# Backend client
# ----------------------------------------------------------------------------


class BackendClient:
    """Tiny async HTTP client wrapping the worker's view of the backend.

    PER-51: ``trust_env=False`` is critical on corporate macs with security
    suites (Norton 360, McAfee, Symantec, etc.) that set up a system-wide
    HTTP proxy via ``scutil --proxy`` — even when the proxy env vars are
    cleared, httpx with default ``trust_env=True`` reads the macOS system
    proxy config and routes localhost requests through 127.0.0.1:1082
    (Norton's inline inspector), which then 503s our internal endpoints.

    Setting ``trust_env=False`` makes httpx ignore both env vars AND the
    system proxy config, talking directly to the backend over loopback.
    Confirmed via diagnostic test: with trust_env=True we get 403/503
    from Norton; with trust_env=False we get 200 from FastAPI.

    Optional UDS fallback: if ``TA_BACKEND_UDS`` is set and points at a
    Unix socket on the host (e.g. via socat bridge), the client uses
    that. Useful as defense-in-depth in case some future security suite
    intercepts even direct localhost TCP — UDS is filesystem IPC and
    invisible to network filters.
    """

    def __init__(self, base_url: str, worker_token: str):
        self._base_url = base_url.rstrip("/")
        # ``worker_token`` is exposed on the instance so downstream
        # components (e.g. ScenarioRunner for RAG verification) can
        # reuse the same auth header without re-fetching from CLI/env.
        self.worker_token = worker_token
        self._headers = {"Authorization": f"Bearer {worker_token}"}

        backend_uds = os.environ.get("TA_BACKEND_UDS")
        if backend_uds and Path(backend_uds).exists():
            logger.info("Using UDS transport for backend: %s", backend_uds)
            transport = httpx.AsyncHTTPTransport(uds=backend_uds)
            self._client = httpx.AsyncClient(
                transport=transport,
                timeout=15.0,
                trust_env=False,  # ← bypass macOS system proxy too
            )
            # Override base_url for actual requests — httpx ignores host
            # when transport is UDS, but the URL must still be well-formed.
            self._base_url = "http://backend"
        else:
            # PER-51: trust_env=False is the actual fix for Norton on dev macs.
            self._client = httpx.AsyncClient(timeout=15.0, trust_env=False)

    async def claim_next(
        self, claim_payload: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        """Try to claim the oldest pending run. Returns None if nothing available."""
        try:
            kwargs: dict[str, Any] = {"headers": self._headers}
            if claim_payload is not None:
                kwargs["json"] = claim_payload
            resp = await self._client.post(
                f"{self._base_url}/api/internal/runs/claim",
                **kwargs,
            )
        except httpx.HTTPError as exc:
            logger.warning("claim request failed: %s", exc)
            return None
        if resp.status_code == 401:
            raise RuntimeError("Worker token rejected by backend")
        if resp.status_code in (200, 204) and not resp.content:
            return None
        if resp.status_code == 200:
            data = resp.json()
            if data is None:
                return None
            return data
        logger.warning("unexpected claim status: %s %s", resp.status_code, resp.text)
        return None

    async def send_heartbeat(
        self, telemetry_dict: dict[str, Any] | None = None
    ) -> bool:
        """Send capability telemetry heartbeat to ``POST /api/internal/runs/heartbeat``.

        Gracefully tolerates 404 when connected to an older backend (falling back
        best-effort to ``/api/internal/worker/heartbeat``).
        """
        try:
            resp = await self._client.post(
                f"{self._base_url}/api/internal/runs/heartbeat",
                headers=self._headers,
                json=telemetry_dict or {},
            )
        except httpx.HTTPError as exc:
            logger.warning("send_heartbeat failed: %s", exc)
            return False
        if resp.status_code == 404:
            await self.post_heartbeat()
            return True
        if 200 <= resp.status_code < 300:
            try:
                body = resp.json()
                if isinstance(body, dict) and body.get("pending_device_ops"):
                    await self.process_pending_device_ops(body["pending_device_ops"])
            except Exception:
                logger.debug("pending_device_ops handling skipped", exc_info=True)
            return True
        logger.warning(
            "send_heartbeat rejected: %s %s", resp.status_code, resp.text[:200]
        )
        return False

    async def process_pending_device_ops(self, ops: list[dict[str, Any]]) -> None:
        """Execute pending dictionary emulator create/delete ops requested by backend."""
        from explorer.device_builds import execute_pending_device_op

        for op in ops:
            dc_id = str(op.get("device_config_id") or "").strip()
            if not dc_id:
                continue
            try:
                outcome = await execute_pending_device_op(op)
            except Exception as exc:
                outcome = {"status": "error", "state_detail": str(exc)[:300]}
            await self.complete_device_op(dc_id, outcome)

    async def complete_device_op(
        self, device_config_id: str, payload: dict[str, Any]
    ) -> dict[str, Any] | None:
        try:
            resp = await self._client.post(
                f"{self._base_url}/api/internal/runs/device-ops/{device_config_id}/complete",
                headers=self._headers,
                json=payload,
            )
            if 200 <= resp.status_code < 300:
                return resp.json()
        except httpx.HTTPError as exc:
            logger.warning("complete_device_op(%s) failed: %s", device_config_id, exc)
        return None

    async def update_device_installed_apps(
        self,
        device_config_id: str,
        *,
        target_udid: str | None,
        state_detail: str | None,
        installed_apps: list[dict[str, Any]],
    ) -> None:
        try:
            await self._client.post(
                f"{self._base_url}/api/internal/runs/devices/{device_config_id}/installed-apps",
                headers=self._headers,
                json={
                    "target_udid": target_udid,
                    "state_detail": state_detail,
                    "installed_apps": installed_apps,
                },
            )
        except httpx.HTTPError as exc:
            logger.debug("update_device_installed_apps failed: %s", exc)

    async def download_app_archive(
        self,
        run_id: str,
        dest_dir: str | Path,
        *,
        platform: str = "ios",
    ) -> Path:
        """Download ``GET /api/internal/runs/{run_id}/app-archive`` into ``dest_dir`` and extract if needed."""
        dest_path = Path(dest_dir)
        dest_path.mkdir(parents=True, exist_ok=True)
        url = f"{self._base_url}/api/internal/runs/{run_id}/app-archive"
        download_timeout = httpx.Timeout(300.0, connect=15.0)

        filename = "app_archive.zip" if (platform or "ios").lower() != "android" else "app_archive.bin"
        async with self._client.stream(
            "GET", url, headers=self._headers, timeout=download_timeout
        ) as resp:
            if resp.status_code == 404:
                raise FileNotFoundError(
                    f"Remote app archive not found on backend for run {run_id}"
                )
            if resp.status_code >= 400:
                body = (await resp.aread()).decode("utf-8", errors="replace")[:240]
                raise RuntimeError(
                    f"download_app_archive failed ({resp.status_code}): {body}"
                )
            disp = resp.headers.get("content-disposition") or ""
            m = re.search(r'filename="?([^";\r\n]+)"?', disp)
            if m:
                cand_name = Path(m.group(1).strip()).name
                if cand_name:
                    filename = cand_name

            raw_file = dest_path / filename
            tmp_file = dest_path / f".{filename}.part"
            with open(tmp_file, "wb") as f:
                async for chunk in resp.aiter_bytes(chunk_size=262144):
                    if chunk:
                        f.write(chunk)
            tmp_file.replace(raw_file)

        return await asyncio.to_thread(
            extract_app_archive, raw_file, dest_path, platform=platform
        )

    async def post_mirror_frame(self, run_id: str, jpeg_bytes: bytes) -> bool:
        """Push one live ``image/jpeg`` mirror frame to the backend (1.5s timeout, silent on failure)."""
        if not jpeg_bytes:
            return False
        try:
            resp = await self._client.post(
                f"{self._base_url}/api/internal/runs/{run_id}/mirror-frame",
                headers={**self._headers, "Content-Type": "image/jpeg"},
                content=jpeg_bytes,
                timeout=MIRROR_HTTP_TIMEOUT_SEC,
            )
            return 200 <= resp.status_code < 300
        except httpx.HTTPError:
            return False

    async def post_event(self, run_id: str, event: dict[str, Any]) -> None:
        """Send an event to the backend.

        Raises RunCancelled when the backend reports 409 with a terminal
        status — the run was deleted / cancelled while we were running.
        The outer loop catches this and stops the executor cleanly.
        """
        try:
            resp = await self._client.post(
                f"{self._base_url}/api/internal/runs/{run_id}/event",
                headers=self._headers,
                json=event,
            )
        except httpx.HTTPError as exc:
            logger.warning("post_event failed: %s", exc)
            return
        if resp.status_code == 409:
            # Run is in a terminal state (CANCELLED / DELETED). Stop cleanly.
            raise RunCancelled(run_id, resp.text)
        if resp.status_code >= 300:
            logger.warning(
                "post_event for run %s rejected: %s %s",
                run_id,
                resp.status_code,
                resp.text,
            )

    async def post_heartbeat(self) -> None:
        """Best-effort liveness ping. Backend uses it for the UI's
        "Connected" indicator. Failure is silent — never blocks the loop.
        """
        try:
            await self._client.post(
                f"{self._base_url}/api/internal/worker/heartbeat",
                headers=self._headers,
            )
        except httpx.HTTPError:
            pass

    async def post_defect(self, payload: dict[str, Any]) -> None:
        """Send a detected defect. Best-effort — a failed post shouldn't kill the run."""
        try:
            resp = await self._client.post(
                f"{self._base_url}/api/internal/defects",
                headers=self._headers,
                json=payload,
            )
        except httpx.HTTPError as exc:
            logger.warning("post_defect failed: %s", exc)
            return
        if resp.status_code >= 300:
            logger.warning(
                "post_defect rejected: %s %s", resp.status_code, resp.text,
            )

    async def get_module_assignment(self, role: str) -> dict[str, Any] | None:
        """PER-195: resolve a ModuleRole to its assigned LLM passport.

        Returns the flat passport dict (model_name, endpoint_url,
        sampling defaults, vision flag, …) or ``None`` when the role
        is unassigned (backend 404) or unreachable. Caller (the role
        resolver) decides if None is fatal — PLANNER missing is, but
        GROUNDING_VERIFIER missing is the supported logprobs-only mode.
        """
        try:
            resp = await self._client.get(
                f"{self._base_url}/api/internal/module-assignments/{role}",
                headers=self._headers,
            )
        except httpx.HTTPError as exc:
            logger.warning("get_module_assignment(%s) failed: %s", role, exc)
            return None
        if resp.status_code == 404:
            return None
        if resp.status_code >= 300:
            logger.warning(
                "get_module_assignment(%s) rejected: %s %s",
                role, resp.status_code, resp.text,
            )
            return None
        return resp.json()

    async def aclose(self) -> None:
        await self._client.aclose()


class RunCancelled(Exception):
    """Raised when the backend reports the run was cancelled mid-flight."""

    def __init__(self, run_id: str, detail: str = "") -> None:
        super().__init__(f"Run {run_id} was cancelled: {detail}")
        self.run_id = run_id


# ----------------------------------------------------------------------------
# Real executor — drives the PUCT + Go-Explore engine against iOS/Android.
# Synthetic executor was removed in PER-48: it generated fake trajectories
# that silently swallowed real-app uploads and confused users.
# ----------------------------------------------------------------------------


class RealExecutor:
    """Drives the real PUCT + Go-Explore engine against an iOS simulator.

    The engine emits live progress events (screen_discovered, edge_discovered,
    stats_update, etc.) through its event_callback; we wire that callback
    straight to the worker's event_sink so each event is POSTed to the
    backend's internal API and reaches the browser via Redis + WebSocket.

    Output (graph.json, mermaid diagram, screenshots) is written to
    ./worker_runs/<run_id>/ on the host where the worker is running.
    """

    DEFAULT_OUTPUT_ROOT = Path("./worker_runs")

    def __init__(
        self,
        output_root: str | Path | None = None,
        client_factory: Callable[[], Any] | None = None,
    ) -> None:
        # output_root is overridable for tests; default lives next to the worker.
        self._output_root = Path(output_root) if output_root else self.DEFAULT_OUTPUT_ROOT
        # client_factory is overridable so a test can inject a fake controller
        # without spinning up AXe.
        self._client_factory = client_factory

    async def _resolve_app_path(
        self,
        config: dict[str, Any],
        uploads_base: str,
        event_sink: EventSink,
    ) -> str | None:
        """Resolve local ``*.app`` / ``*.apk`` path, auto-downloading from backend when remote."""
        app_file_path = config.get("app_file_path")
        if not app_file_path:
            return None

        run_id = str(config["run_id"])
        platform = str(config.get("platform") or "ios").lower()
        cache_root = Path(
            config.get("_cache_dir")
            or os.environ.get("TA_CACHE_DIR")
            or DEFAULT_CACHE_DIR
        ).expanduser()
        run_cache_dir = cache_root / "apps" / run_id

        if str(app_file_path).startswith("local:"):
            if "_local_path" not in config:
                raise ValueError("No local selection for this run")
            return str(config["_local_path"])
        raw_path = Path(str(app_file_path))
        local_candidate = raw_path if raw_path.is_absolute() else (Path(uploads_base) / raw_path)
        if local_candidate.exists():
            if local_candidate.is_file() and local_candidate.suffix.lower() == ".zip":
                extracted = await asyncio.to_thread(
                    extract_app_archive, local_candidate, run_cache_dir, platform=platform
                )
                return str(extracted)
            return str(local_candidate)

        backend_client: BackendClient | None = config.get("_backend_client")
        owns_client = False
        if backend_client is None:
            b_url = config.get("_backend_url") or os.environ.get("TA_BACKEND_URL")
            w_tok = config.get("_worker_token") or os.environ.get("TA_WORKER_TOKEN")
            if b_url and w_tok:
                backend_client = BackendClient(str(b_url), str(w_tok))
                owns_client = True

        if backend_client is None:
            # No backend handle configured — fall back to nominal path so caller surfaces FileNotFoundError
            return str(local_candidate)

        try:
            await event_sink(
                {
                    "type": "log",
                    "step_idx": 0,
                    "message": "Загрузка архива приложения с удалённого сервера…",
                }
            )
            resolved = await backend_client.download_app_archive(
                run_id, run_cache_dir, platform=platform
            )
            await event_sink(
                {
                    "type": "log",
                    "step_idx": 0,
                    "message": f"Архив приложения готов: {resolved.name}",
                }
            )
            return str(resolved)
        finally:
            if owns_client:
                await backend_client.aclose()

    async def run(self, config: dict[str, Any], event_sink: EventSink) -> None:
        from explorer.engine import ExplorationEngine
        from explorer.modes import MODE_CONFIGS, ExplorationMode

        run_id = str(config["run_id"])
        bundle_id = config["bundle_id"]
        device_id = config.get("device_id") or "BOOTED"
        # Default mode is AI — most capable for demo / first-run scenarios,
        # unless running under the core_only hardware profile (pure deterministic).
        profile_mode = (
            str(config.get("_profile_mode") or os.environ.get("TA_PROFILE_MODE") or "")
            .strip()
            .lower()
        )
        raw_mode = (config.get("mode") or ("mc" if profile_mode == "core_only" else "ai")).lower()
        _MODE_ALIASES = {
            "deterministic": "mc",
            "llm_only": "ai",
        }
        mode_name = _MODE_ALIASES.get(raw_mode, raw_mode)
        if profile_mode == "core_only":
            mode_name = "mc"
        max_steps = int(config.get("max_steps") or 200)
        platform = config.get("platform", "ios")

        try:
            mode = ExplorationMode(mode_name)
        except ValueError:
            logger.warning("Unknown mode %r — falling back to AI", mode_name)
            mode = ExplorationMode.AI

        # ── LLM prior provider ──
        prior_provider = None
        mode_config = MODE_CONFIGS[mode]
        if mode_config.use_llm_priors:
            # PER-196: resolve PLANNER role first. If an assignment
            # exists, use its endpoint+model; otherwise fall back to
            # the legacy env var (back-compat for ops who haven't
            # rolled onto the 12-module config).
            llm_url, llm_model = await _resolve_planner_endpoint(config)
            try:
                from explorer.llm_client import LLMClient, LLMPriorProvider

                llm = LLMClient(base_url=llm_url, model_name=llm_model)
                # In HYBRID mode the AX tree already supplies structured labels
                # and ScreenParser handles 0-element canvases on demand; skipping
                # full-screen PNG attachments on every new screen avoids ~0.7s
                # simctl screenshot overhead + 1000-token vision prefill stalls.
                use_vision = (
                    mode_config.vision_enabled
                    if mode is ExplorationMode.AI
                    else os.environ.get("TA_HYBRID_VISION", "0").strip().lower() in ("1", "true", "yes", "on")
                )
                prior_provider = LLMPriorProvider(
                    llm, vision_enabled=use_vision
                )
                logger.info(
                    "LLM prior provider enabled (mode=%s, vision=%s, url=%s, model=%s)",
                    mode.value, use_vision, llm_url, llm_model,
                )
            except Exception:
                logger.exception("LLM prior provider failed — uniform priors")

        # ── V2: auto-provision simulator/emulator (supports 1..4 parallel workers) ──
        sim_manager = None
        extra_sim_managers: list[Any] = []
        extra_clients: list[tuple[Any, Any]] = []  # (client_k, disconnect_fn_k)
        device_type = config.get("device_type")
        os_version = config.get("os_version")
        app_file_path = config.get("app_file_path")
        parallel_workers = max(1, min(4, int(config.get("parallel_workers") or 1)))
        device_config_id = str(config.get("device_config_id") or "").strip() or None
        device_name = str(config.get("device_name") or "").strip() or None
        device_kind = str(config.get("device_kind") or "emulator").strip().lower()
        target_udid = str(config.get("target_udid") or "").strip() or None
        install_mode = str(config.get("install_mode") or ("side_by_side" if app_file_path else "use_installed")).strip().lower()
        reset_app_data = bool(config.get("reset_app_data", False))

        uploads_base = os.environ.get(
            "TA_APP_UPLOADS_DIR",
            str(
                Path(__file__).resolve().parent.parent.parent
                / "testing-agent-infra" / "volumes" / "app-uploads"
            ),
        )

        mirror_proc = None
        headless_mirror = None
        mirror_init_task: asyncio.Task | None = None

        async def _stop_live_mirror() -> None:
            nonlocal mirror_proc, headless_mirror, mirror_init_task
            if mirror_init_task is not None and not mirror_init_task.done():
                mirror_init_task.cancel()
                try:
                    await mirror_init_task
                except (asyncio.CancelledError, Exception):
                    pass
            mirror_init_task = None
            if headless_mirror is not None:
                try:
                    await headless_mirror.stop()
                except Exception:
                    pass
                headless_mirror = None
            if mirror_proc is not None and mirror_proc.returncode is None:
                try:
                    mirror_proc.send_signal(signal.SIGINT)
                    await asyncio.wait_for(mirror_proc.wait(), timeout=2.0)
                except (asyncio.TimeoutError, ProcessLookupError):
                    try:
                        mirror_proc.kill()
                    except Exception:
                        pass
            mirror_proc = None

        def _launch_live_mirror_now(target_udid: str) -> None:
            """Start HeadlessSimMirror immediately once a simulator UDID is booted,
            so /progress streams live frames during app install, launch, and exploration."""
            nonlocal mirror_init_task
            if (
                self._client_factory is not None
                or platform not in ("ios", "android")
                or not target_udid
                or target_udid == "BOOTED"
                or mirror_init_task is not None
            ):
                return

            async def _init_mirror_bg() -> None:
                nonlocal headless_mirror
                mirror_port = int(
                    config.get("_mirror_port")
                    or os.environ.get("TA_SIM_MIRROR_PORT", "9999")
                )
                mirror_bind = "127.0.0.1" if "_local_path" in config else os.environ.get("TA_SIM_MIRROR_BIND", "0.0.0.0")
                try:
                    from explorer.sim_mirror_fallback import HeadlessSimMirror

                    hm = HeadlessSimMirror(
                        udid=target_udid,
                        host=mirror_bind,
                        port=mirror_port,
                        platform=platform,
                    )
                    if await hm.start(serve_http="_local_path" not in config):
                        headless_mirror = hm
                        if "_local_path" in config:
                            config["_demo_mirror"] = hm
                except Exception:
                    logger.warning("HeadlessSimMirror could not start", exc_info=True)

            mirror_init_task = asyncio.create_task(_init_mirror_bg())

        if device_config_id or target_udid:
            from explorer.device_builds import (
                execute_pending_device_op,
                list_android_installed_apps,
                list_ios_installed_apps_sync,
                prepare_android_side_by_side_apk,
                prepare_ios_side_by_side_bundle,
                reset_installed_app_data,
            )
            from explorer.simulator import (
                AndroidEmulatorManager,
                IOSSimulatorManager,
            )

            try:
                backend_cli: BackendClient | None = config.get("_backend_client")
                cache_root = Path(
                    config.get("_cache_dir")
                    or os.environ.get("TA_CACHE_DIR")
                    or DEFAULT_CACHE_DIR
                ).expanduser()
                sbs_cache_dir = cache_root / "sbs-builds" / run_id

                if device_kind == "physical":
                    if not target_udid:
                        raise RuntimeError("Для физического устройства не задан UDID / серийный номер")
                    device_id = target_udid
                    _launch_live_mirror_now(device_id)
                    if install_mode in ("side_by_side", "replace") and app_file_path:
                        full_app_path = await self._resolve_app_path(config, uploads_base, event_sink)
                        if full_app_path:
                            await event_sink({"type": "log", "step_idx": 0, "message": "Установка сборки на физическое устройство…"})
                            if platform == "android":
                                mgr_tmp = AndroidEmulatorManager(device_type or "", os_version or "")
                                mgr_tmp.serial = device_id
                                if install_mode == "side_by_side":
                                    existing_apps = await list_android_installed_apps(device_id)
                                    existing_ids = {a["bundle_id"] for a in existing_apps}
                                    full_app_path, bundle_id, created_sbs = await prepare_android_side_by_side_apk(
                                        full_app_path, bundle_id, existing_ids, sbs_cache_dir
                                    )
                                    config["bundle_id"] = bundle_id
                                await mgr_tmp.install(full_app_path)
                            else:
                                from explorer.device_builds import _run_cmd
                                rc, _, err = await _run_cmd(
                                    "xcrun", "devicectl", "device", "install", "app",
                                    "--device", device_id, full_app_path, timeout=180.0
                                )
                                if rc != 0:
                                    raise RuntimeError(f"Ошибка установки на iOS-устройство: {err}")
                    if reset_app_data:
                        await reset_installed_app_data(platform, target_udid=device_id, bundle_id=bundle_id, serial=device_id)
                        await event_sink({"type": "log", "step_idx": 0, "message": "🧹 Данные предыдущего прогона приложения очищены"})
                    if platform == "android":
                        mgr_tmp = AndroidEmulatorManager(device_type or "", os_version or "")
                        mgr_tmp.serial = device_id
                        await mgr_tmp.launch(bundle_id)
                    else:
                        from explorer.device_builds import _run_cmd
                        await _run_cmd("xcrun", "devicectl", "device", "process", "launch", "--device", device_id, bundle_id, timeout=30.0)
                    peer_udids = []
                else:
                    # Persistent dictionary emulator (iOS Simulator or Android AVD)
                    if not target_udid:
                        await event_sink({
                            "type": "log",
                            "step_idx": 0,
                            "message": f"Создание эмулятора «{device_name or device_type}» из справочника…",
                        })
                        created_op = await execute_pending_device_op(
                            {
                                "op": "create",
                                "device_config_id": device_config_id or run_id,
                                "name": device_name or f"Markov {device_type}",
                                "platform": platform,
                                "device_identifier": device_type or "",
                                "os_identifier": os_version or "",
                            }
                        )
                        if created_op.get("status") != "ready" or not created_op.get("target_udid"):
                            raise RuntimeError(
                                f"Не удалось создать эмулятор: {created_op.get('state_detail') or 'unknown error'}"
                            )
                        target_udid = str(created_op["target_udid"])
                        if backend_cli is not None and device_config_id:
                            await backend_cli.complete_device_op(device_config_id, created_op)

                    if platform == "android":
                        sim_manager = AndroidEmulatorManager(device_type or "", os_version or "")
                        await sim_manager.attach_existing(target_udid)
                        await event_sink({
                            "type": "log",
                            "step_idx": 0,
                            "message": f"Подготовка Android-эмулятора «{device_name or target_udid}»…",
                        })
                        device_id = await sim_manager.boot()
                    else:
                        sim_manager = IOSSimulatorManager(device_type or "", os_version or "")
                        await sim_manager.attach_existing(target_udid)
                        if not getattr(sim_manager, "_already_booted", False):
                            await event_sink({
                                "type": "log",
                                "step_idx": 0,
                                "message": f"Запуск эмулятора «{device_name or target_udid[:8]}»…",
                            })
                        booted_id = await sim_manager.boot()
                        device_id = booted_id or target_udid

                    _launch_live_mirror_now(device_id)

                    if platform == "android":
                        existing_apps = await list_android_installed_apps(device_id)
                    else:
                        existing_apps = await asyncio.to_thread(list_ios_installed_apps_sync, device_id)
                    existing_ids = {a["bundle_id"] for a in existing_apps}

                    if install_mode == "use_installed":
                        if bundle_id not in existing_ids:
                            raise RuntimeError(
                                f"Сборка «{bundle_id}» не установлена на выбранном эмуляторе. "
                                "Загрузите сборку или выберите другое установленное приложение."
                            )
                        await event_sink({
                            "type": "log",
                            "step_idx": 0,
                            "message": f"Запуск уже установленной сборки «{bundle_id}»…",
                        })
                    else:
                        full_app_path = await self._resolve_app_path(config, uploads_base, event_sink)
                        if not full_app_path:
                            raise RuntimeError("Файл сборки не найден для установки на эмулятор")
                        created_sbs = False
                        if install_mode == "side_by_side":
                            upload_slug = str(app_file_path or "").split("/", 1)[0] or None
                            if platform == "android":
                                full_app_path, bundle_id, created_sbs = await prepare_android_side_by_side_apk(
                                    full_app_path, bundle_id, existing_ids, sbs_cache_dir
                                )
                            else:
                                full_app_path, bundle_id, created_sbs = await prepare_ios_side_by_side_bundle(
                                    full_app_path, existing_ids, sbs_cache_dir, upload_id=upload_slug
                                )
                            config["bundle_id"] = bundle_id

                        await event_sink({
                            "type": "log",
                            "step_idx": 0,
                            "message": (
                                f"📦 Установка новой сборки «{bundle_id}» рядом с существующими…"
                                if created_sbs
                                else f"Установка сборки «{bundle_id}» на эмулятор…"
                            ),
                        })
                        await sim_manager.install(full_app_path)

                    if reset_app_data:
                        await reset_installed_app_data(
                            platform,
                            target_udid=target_udid,
                            bundle_id=bundle_id,
                            serial=device_id,
                        )
                        await event_sink({
                            "type": "log",
                            "step_idx": 0,
                            "message": "🧹 Данные предыдущего прогона приложения очищены",
                        })

                    if backend_cli is not None and device_config_id:
                        updated_apps = (
                            await list_android_installed_apps(device_id)
                            if platform == "android"
                            else await asyncio.to_thread(list_ios_installed_apps_sync, device_id)
                        )
                        await backend_cli.update_device_installed_apps(
                            device_config_id,
                            target_udid=target_udid,
                            state_detail="Booted",
                            installed_apps=updated_apps,
                        )

                    await sim_manager.launch(bundle_id)
                    peer_udids = []
                    await event_sink({
                        "type": "log",
                        "step_idx": 0,
                        "message": f"Приложение «{bundle_id}» запущено, начинаем прогон…",
                    })
            except Exception as exc:
                logger.exception("Persistent target setup failed for run %s", run_id)
                await _stop_live_mirror()
                for mgr in list(extra_sim_managers):
                    try:
                        await mgr.cleanup()
                    except Exception:
                        pass
                raise RuntimeError(f"Ошибка подготовки устройства: {exc}") from exc

        elif device_type and os_version:
            from explorer.simulator import (
                AndroidEmulatorManager,
                IOSSimulatorManager,
            )

            try:
                await event_sink({"type": "log", "step_idx": 0, "message": "Подготовка симулятора…"})

                if platform == "android":
                    sim_manager = AndroidEmulatorManager(device_type, os_version)
                else:
                    sim_manager = IOSSimulatorManager(device_type, os_version)

                device_id = await sim_manager.create(run_id)
                if getattr(sim_manager, "_already_booted", False):
                    await event_sink({
                        "type": "log", "step_idx": 0,
                        "message": f"Подключён готовый прогретый симулятор {device_id[:8]}…",
                    })
                else:
                    await event_sink({
                        "type": "log", "step_idx": 0,
                        "message": f"Запуск симулятора {device_id[:8]}…",
                    })
                booted_id = await sim_manager.boot()
                if booted_id:
                    device_id = booted_id
                # Start live mirror immediately so browser sees SpringBoard + install + launch in real time!
                _launch_live_mirror_now(device_id)

                full_app_path = await self._resolve_app_path(config, uploads_base, event_sink)
                want_peers = (
                    parallel_workers > 1
                    and platform == "ios"
                    and not (config.get("scenarios") or [])
                    and not (config.get("replay_actions") or [])
                )

                async def _install_and_launch_primary() -> None:
                    if full_app_path:
                        await event_sink({"type": "log", "step_idx": 0, "message": "Установка приложения…"})
                        await sim_manager.install(full_app_path)
                    await event_sink({"type": "log", "step_idx": 0, "message": "Запуск приложения…"})
                    await sim_manager.launch(bundle_id)

                if want_peers:
                    await event_sink({
                        "type": "log", "step_idx": 0,
                        "message": f"Параллельная подготовка {parallel_workers} симуляторов…",
                    })

                    async def _provision_peer(idx: int) -> tuple[Any, str]:
                        mgr = IOSSimulatorManager(device_type, os_version)
                        extra_sim_managers.append(mgr)
                        uid = await mgr.create(run_id, suffix=f"-w{idx}")
                        b_uid = await mgr.boot()
                        if b_uid:
                            uid = b_uid
                        if full_app_path:
                            await mgr.install(full_app_path)
                        await mgr.launch(bundle_id)
                        return mgr, uid

                    all_setup = await asyncio.gather(
                        _install_and_launch_primary(),
                        *(_provision_peer(i) for i in range(1, parallel_workers)),
                        return_exceptions=True,
                    )
                    if isinstance(all_setup[0], Exception):
                        raise all_setup[0]
                    peer_udids = []
                    for pr in all_setup[1:]:
                        if isinstance(pr, Exception):
                            logger.warning("Parallel peer provisioning skipped: %s", pr)
                        else:
                            peer_udids.append(pr[1])
                else:
                    await _install_and_launch_primary()
                    peer_udids = []

                await event_sink({"type": "log", "step_idx": 0, "message": "Приложение запущено, начинаем исследование…"})
            except Exception as exc:
                # Setup failed. Clean up the simulator (best effort)
                # and propagate so execute_one_run's exception handler
                # emits the single error event + skips the misleading
                # "completed" status_change. Before this fix the local
                # error event was sent and then execute_one_run posted
                # status_change=completed because run() returned cleanly
                # — backend's runs state-machine then saw an error-then-
                # completed sequence and either rejected the second
                # event with 409 or, worse, marked the run completed
                # despite the upstream error.
                logger.exception("Simulator setup failed for run %s", run_id)
                await _stop_live_mirror()
                for mgr in ([sim_manager] if sim_manager else []) + list(extra_sim_managers):
                    try:
                        await mgr.cleanup()
                    except Exception:
                        logger.exception(
                            "Simulator cleanup also failed for run %s",
                            run_id,
                        )
                raise RuntimeError(f"Simulator setup failed: {exc}") from exc

        # ── Platform controller ──
        def _ensure_controller_defaults(ctrl: Any) -> Any:
            if not hasattr(ctrl, "take_screenshot"):
                async def _noop_screenshot(max_dim: int | None = None) -> str:
                    return ""

                try:
                    setattr(ctrl, "take_screenshot", _noop_screenshot)
                except Exception:
                    pass
            return ctrl

        if self._client_factory is not None:
            client = _ensure_controller_defaults(self._client_factory())
            connect_fn = getattr(client, "connect", None)
            disconnect_fn = getattr(client, "disconnect", None)
        elif platform == "android":
            from explorer.android_client import AndroidAppiumClient

            appium_url = os.environ.get("TA_APPIUM_URL", "http://127.0.0.1:4723")
            client = AndroidAppiumClient(appium_url=appium_url, app_package=bundle_id)
            connect_fn = client.connect
            disconnect_fn = client.disconnect
        else:
            from explorer.axe_client import AXeExplorerClient

            client = AXeExplorerClient()
            connect_fn = client.connect
            disconnect_fn = client.disconnect

        output_dir = self._output_root / run_id
        output_dir.mkdir(parents=True, exist_ok=True)

        from explorer import resources, timing
        from explorer.models import AppGraph
        from explorer.visualizer import export_all

        if sim_manager is None:
            peer_udids = []

        timing.install()
        result = None
        try:
            if connect_fn is not None:
                await connect_fn(udid=device_id)
            _launch_live_mirror_now(device_id)
            if "peer_udids" in locals() and peer_udids:
                for p_udid in peer_udids:
                    if self._client_factory is not None:
                        p_cli = _ensure_controller_defaults(self._client_factory())
                        p_conn = getattr(p_cli, "connect", None)
                        p_disc = getattr(p_cli, "disconnect", None)
                    else:
                        from explorer.axe_client import AXeExplorerClient
                        p_cli = AXeExplorerClient()
                        p_conn = p_cli.connect
                        p_disc = p_cli.disconnect
                    if p_conn is not None:
                        await p_conn(udid=p_udid)
                    extra_clients.append((p_cli, p_disc))
            elif (
                parallel_workers > 1
                and self._client_factory is not None
                and not (config.get("scenarios") or [])
                and not (config.get("replay_actions") or [])
            ):
                for idx in range(1, parallel_workers):
                    p_cli = _ensure_controller_defaults(self._client_factory())
                    p_conn = getattr(p_cli, "connect", None)
                    p_disc = getattr(p_cli, "disconnect", None)
                    if p_conn is not None:
                        await p_conn(udid=f"{device_id}-w{idx}")
                    extra_clients.append((p_cli, p_disc))
            resources.start(device_id if device_id != "BOOTED" else None)

            # V1 legacy: launch app via simctl on iOS if not using V2 auto-provisioning
            if (
                sim_manager is None
                and self._client_factory is None
                and platform == "ios"
                and device_id
                and bundle_id
            ):
                try:
                    proc = await asyncio.create_subprocess_exec(
                        "xcrun", "simctl", "launch", device_id, bundle_id,
                        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                    )
                    stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=15.0)
                    if proc.returncode == 0:
                        logger.info("Launched %s on %s: %s", bundle_id, device_id, stdout.decode().strip())
                except (asyncio.TimeoutError, FileNotFoundError) as exc:
                    logger.warning("simctl launch failed: %s", exc)

            # ── Exploration runtime ──
            # Three modes, three execution paths. Each one is the
            # documented runtime for that mode (see modes.py). No
            # silent aliasing.
            # PER-196: PLANNER assignment drives the AI / Hybrid loop URL too —
            # same resolution path as the prior_provider branch above. Stays
            # env-var-compatible when no PER-175 assignment exists.
            llm_url, llm_model_name = await _resolve_planner_endpoint(config)

            # Optional shared-graph coordinator for multi-device parallel runs
            shared_coord = config.get("_coordinator")
            if shared_coord is None and config.get("shared_group_id"):
                redis_url = config.get("redis_url") or os.environ.get("TA_REDIS_URL")
                if redis_url and not str(redis_url).strip().lower().startswith("memory://"):
                    from explorer.coordinator import RedisSharedCoordinator

                    shared_coord = RedisSharedCoordinator(
                        group_id=str(config["shared_group_id"]),
                        redis_url=redis_url,
                        app_bundle_id=bundle_id,
                    )
                else:
                    from explorer.coordinator import LocalSharedCoordinator

                    shared_coord = LocalSharedCoordinator(
                        app_bundle_id=bundle_id,
                        journal_path=self._output_root / f"shared_{config['shared_group_id']}.jsonl",
                    )

            if shared_coord is None and extra_clients:
                from explorer.coordinator import LocalSharedCoordinator

                shared_coord = LocalSharedCoordinator(app_bundle_id=bundle_id)
            effective_shared_max_steps = (
                config.get("shared_max_steps")
                or (max_steps if extra_clients else None)
            )

            event_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
            seen_new_screens: set[str] = set()
            edge_step_seq = 0

            async def _drain_events() -> None:
                while True:
                    ev = await event_queue.get()
                    if ev is None:
                        event_queue.task_done()
                        break
                    try:
                        await event_sink(ev)
                    except RunCancelled:
                        event_queue.task_done()
                        raise
                    except Exception:
                        logger.debug("Non-fatal background event_sink error", exc_info=True)
                    event_queue.task_done()

            event_drainer = asyncio.create_task(_drain_events())

            async def fast_event_sink(ev: dict[str, Any]) -> None:
                nonlocal edge_step_seq
                if extra_clients:
                    ev = dict(ev)
                    aliases = getattr(shared_coord, "_aliases", None) or {}
                    ev_type = ev.get("type")
                    if ev_type == "screen_discovered":
                        sh = ev.get("screen_id_hash")
                        if sh:
                            sh = aliases.get(sh, sh)
                            ev["screen_id_hash"] = sh
                            if ev.get("is_new"):
                                if sh in seen_new_screens:
                                    return
                                seen_new_screens.add(sh)
                    elif ev_type == "edge_discovered":
                        src_h = ev.get("source_screen_hash")
                        tgt_h = ev.get("target_screen_hash")
                        if src_h:
                            ev["source_screen_hash"] = aliases.get(src_h, src_h)
                        if tgt_h:
                            ev["target_screen_hash"] = aliases.get(tgt_h, tgt_h)
                        edge_step_seq += 1
                        ev["step_idx"] = edge_step_seq
                    elif ev_type == "stats_update" and isinstance(ev.get("stats"), dict):
                        st = dict(ev["stats"])
                        c_nodes = getattr(shared_coord, "_nodes", None)
                        c_edges = getattr(shared_coord, "_edges", None)
                        c_steps = getattr(shared_coord, "_global_steps", None)
                        if c_nodes is not None:
                            st["total_screens"] = max(int(st.get("total_screens") or 0), len(c_nodes))
                        if c_edges is not None:
                            st["total_transitions"] = max(int(st.get("total_transitions") or 0), len(c_edges))
                        if c_steps is not None:
                            st["steps_completed"] = max(int(st.get("steps_completed") or 0), int(c_steps))
                            ev["step_idx"] = st["steps_completed"]
                        ev["stats"] = st
                event_queue.put_nowait(ev)

            if mode is ExplorationMode.AI and os.environ.get("TA_LEGACY_LLM_LOOP") == "1":
                from explorer.llm_loop import LLMExplorationLoop

                rag_llm_url = os.environ.get(
                    "TA_RAG_LLM_BASE_URL",
                    os.environ.get("TA_LLM_BASE_URL", "http://localhost:8083"),
                )
                _post_defect = (
                    config.get("_post_defect")
                    or (lambda _payload: asyncio.sleep(0))
                )
                loop = LLMExplorationLoop(
                    controller=client,
                    app_bundle_id=bundle_id,
                    llm_base_url=llm_url,
                    llm_model=llm_model_name,
                    max_steps=max_steps,
                    event_callback=event_sink,
                    test_data=config.get("test_data") or {},
                    scenarios=config.get("scenarios") or [],
                    defect_detection_enabled=True,
                    defect_llm_base_url=rag_llm_url,
                    defect_callback=_post_defect,
                    run_id=run_id,
                    pbt_enabled=bool(config.get("pbt_enabled", False)),
                    vision_enabled=mode_config.vision_enabled,
                )

            elif mode in (ExplorationMode.AI, ExplorationMode.HYBRID):
                # Full AI (priority mode) & HYBRID both run on the hardened
                # ExplorationEngine (Go-Explore + AXe 2 + all 13 dedicated
                # role agents). In Full AI (mode_config.llm_per_step=True),
                # PlannerAgent makes per-step decisions with speculative
                # prefetch, russian llm_reasoning, screen thumbnails, and
                # background DefectDetector.
                from explorer.engine import ExplorationEngine

                defect_det = None
                _post_defect = config.get("_post_defect")
                if mode is ExplorationMode.AI and _post_defect is not None:
                    try:
                        from explorer.defect_detector import DefectDetector
                        from explorer.role_resolver import ModuleRole

                        det_url = os.environ.get("TA_RAG_LLM_BASE_URL")
                        det_model = "granite-4.1-3b"
                        resolver = config.get("_role_resolver")
                        if resolver is not None:
                            ep = await resolver.resolve(ModuleRole.AMBIGUITY_RESOLVER, required=False)
                            if ep is not None and ep.endpoint_url:
                                det_url = ep.endpoint_url
                                det_model = ep.model_name
                        if det_url:
                            defect_det = DefectDetector(llm_base_url=det_url, model=det_model, timeout=15.0)
                    except Exception:
                        logger.debug("DefectDetector init skipped", exc_info=True)

                def _build_engine(ctrl: Any, wid: str, out_sub: Path) -> ExplorationEngine:
                    out_sub.mkdir(parents=True, exist_ok=True)
                    return ExplorationEngine(
                        controller=ctrl,
                        app_bundle_id=bundle_id,
                        output_dir=str(out_sub),
                        resume_from=config.get("resume_from"),
                        mode=mode,
                        max_steps=max_steps,
                        prior_provider=prior_provider,
                        event_callback=fast_event_sink,
                        test_data=config.get("test_data") or {},
                        forbidden=config.get("forbidden") or [],
                        allowed_actions=config.get("allowed_actions") or [],
                        allow_consequential=bool(config.get("allow_consequential", False)),
                        safety_policy=str(config.get("safety_policy") or "strict"),
                        coordinator=shared_coord,
                        worker_id=wid,
                        shared_max_steps=effective_shared_max_steps,
                        agents=config.get("_agents"),
                        run_id=run_id,
                        defect_detector=defect_det,
                        defect_callback=_post_defect,
                        pbt_enabled=bool(config.get("pbt_enabled", False)),
                    )

                loop = _build_engine(client, f"worker-{run_id[:8]}-0", output_dir)
                peer_loops = [
                    _build_engine(p_cli, f"worker-{run_id[:8]}-{idx}", output_dir / f"peer_{idx}")
                    for idx, (p_cli, _) in enumerate(extra_clients, start=1)
                ]

            else:
                # MC: no LLM. PUCT with uniform priors + Monte-Carlo
                # rollouts. Same ExplorationEngine as HYBRID — the
                # mode_config controls c_puct, rollout depth, and the
                # "skip LLM priors" branch. Keeping MC on the engine
                # path (instead of the legacy explorer/loop.py) means
                # form fill, screen identification, event emission,
                # and scenario runner behave identically across modes.
                from explorer.engine import ExplorationEngine

                def _build_mc_engine(ctrl: Any, wid: str, out_sub: Path) -> ExplorationEngine:
                    out_sub.mkdir(parents=True, exist_ok=True)
                    return ExplorationEngine(
                        controller=ctrl,
                        app_bundle_id=bundle_id,
                        output_dir=str(out_sub),
                        resume_from=config.get("resume_from"),
                        mode=mode,
                        max_steps=max_steps,
                        prior_provider=config.get("_personal_priors"),
                        event_callback=fast_event_sink,
                        test_data=config.get("test_data") or {},
                        forbidden=config.get("forbidden") or [],
                        allowed_actions=config.get("allowed_actions") or [],
                        allow_consequential=bool(config.get("allow_consequential", False)),
                        safety_policy=str(config.get("safety_policy") or "strict"),
                        coordinator=shared_coord,
                        worker_id=wid,
                        shared_max_steps=effective_shared_max_steps,
                    )

                loop = _build_mc_engine(client, f"worker-{run_id[:8]}-0", output_dir)
                if config.get("_personal_priors"):
                    from dataclasses import replace
                    loop.mode_config = replace(loop.mode_config, use_llm_priors=True)
                peer_loops = [
                    _build_mc_engine(p_cli, f"worker-{run_id[:8]}-{idx}", output_dir / f"peer_{idx}")
                    for idx, (p_cli, _) in enumerate(extra_clients, start=1)
                ]

            # PER-18: explicit scenario runner walks the configured
            # scenario steps deterministically before handing off to
            # free exploration. Runs in HYBRID/AI/MC alike — works
            # purely off the controller and emits scenario.* events.
            scenarios_cfg = list(config.get("scenarios") or [])
            auth_scenario_id = (config.get("auth_scenario_id") or "").strip()

            if scenarios_cfg:
                try:
                    # Dismiss any SpringBoard launch alerts (push-notification
                    # permission, sample app icon-change notice) BEFORE handing
                    # control to ScenarioRunner, so step 1 sees the real app UI.
                    if hasattr(loop, "_clear_system_ui_at_start") and not _ran_initial_pin_check:
                        await asyncio.sleep(1.5)
                        await loop._clear_system_ui_at_start()

                    async def _scenario_event_sink(ev: dict[str, Any]) -> None:
                        await event_sink(ev)
                        et = str(ev.get("type") or "")
                        if et == "scenario.started":
                            msg = ev.get("message") or "Запуск пользовательского сценария…"
                            await event_sink({"type": "log", "step_idx": 0, "message": f"▶ Сценарий: {msg}"})
                        elif et == "scenario.goal_action":
                            act = ev.get("action") or "действие"
                            lbl = ev.get("element_label")
                            rsn = ev.get("reasoning") or ""
                            istep = ev.get("inner_step")
                            prefix = f"Сценарий (шаг {istep})" if istep is not None else "Сценарий"
                            target_part = f" «{lbl}»" if lbl else ""
                            reason_part = f" — {rsn}" if rsn else ""
                            await event_sink({
                                "type": "log",
                                "step_idx": 0,
                                "message": f"🎯 {prefix}: {act}{target_part}{reason_part}"[:500],
                            })
                        elif et == "scenario.finished":
                            msg = ev.get("message") or "Сценарий завершён, переходим к свободному обходу"
                            await event_sink({"type": "log", "step_idx": 0, "message": f"✓ {msg}"})

                    from explorer.scenario_runner import ScenarioRunner
                    # PER-37: pass RAG endpoint + token + defect callback
                    # so the runner can auto-verify expected_result against
                    # scenario.rag_document_ids and emit spec_mismatch
                    # defects without waiting for the LLM detector.
                    # Backend URL + worker token are injected into config
                    # by execute_one_run from the BackendClient before the
                    # executor runs. We don't have direct access to
                    # BackendClient in this scope — `client` here is the
                    # AXeExplorerClient that drives the simulator.
                    sr = ScenarioRunner(
                        controller=client,
                        scenarios=scenarios_cfg,
                        # PER-86: linked-only library for sub_scenario
                        # resolution; worker doesn't run these on its own.
                        linked_scenarios=config.get("linked_scenarios") or [],
                        test_data=config.get("test_data") or {},
                        event_callback=_scenario_event_sink,
                        rag_base_url=config.get("_backend_url") or os.environ.get(
                            "TA_BACKEND_URL", "http://localhost:8000"
                        ),
                        rag_token=config.get("_worker_token") or os.environ.get(
                            "TA_WORKER_TOKEN", ""
                        ),
                        defect_callback=config.get("_post_defect"),
                        run_id=run_id,
                        # PER-85: pass the same LLM client we already
                        # wired up for free-exploration priors. None
                        # is fine — semantic checks just no-op when
                        # the LLM isn't available.
                        llm_client=llm if "llm" in locals() else None,
                        # PER-111 v2: workspace-enabled action dictionary
                        # shipped by /api/internal/runs/claim. The runner
                        # uses it inside goal nodes to build the LLM's
                        # constrained-decode schema and the actions_block
                        # in the user prompt. Empty list = degraded mode
                        # (operator should seed RefActionType + enable
                        # them per workspace).
                        actions=config.get("actions") or [],
                        # PER-127: per-workspace screen-stability tuning
                        # shipped by claim_next; fall back to None when
                        # the backend pre-dates the migration, so the
                        # ScenarioRunner uses its own conservative defaults.
                        settle_timeout_ms=config.get("settle_timeout_ms") or 5000,
                        settle_poll_ms=config.get("settle_poll_ms") or 200,
                        loading_indicator_keywords=(
                            config.get("loading_indicator_keywords") or []
                        ),
                        # PER-131-lite: thinking-mode passport pulled
                        # off the run's LLMModel row. ``False`` here
                        # collapses the goal-decide call to its old
                        # single-pass shape — same behaviour the
                        # worker had before the passport landed.
                        supports_thinking=bool(config.get("supports_thinking")),
                        thinking_activation=config.get("thinking_activation"),
                        thinking_extract_regex=config.get("thinking_extract_regex"),
                        # PER-138 transport capabilities. Defaults
                        # preserve the legacy llama_cpp + vision +
                        # json_schema behaviour when the backend
                        # ships no override (e.g. legacy runs).
                        supports_json_schema=bool(
                            config.get("supports_json_schema", True)
                        ),
                        supports_multimodal_image=bool(
                            config.get("supports_multimodal_image", True)
                        ),
                        # PER-145 L1: coordinate space the model emits
                        # for tap_at. Worker scales (x, y) into AXe
                        # screen points using the device dimensions
                        # captured at controller connect-time.
                        # PER-163 retry: per-model screenshot ceiling.
                        screenshot_max_dim=config.get("screenshot_max_dim"),
                        tap_at_coord_space=str(
                            config.get("tap_at_coord_space", "points")
                        ),
                        # PER-164: dedicated UI-grounder client.
                        # Pulled lazily from backend on first use,
                        # silently falls back to chat-LLM coords if
                        # no active grounder is configured in
                        # ``grounder_models``. Pass it unconditionally
                        # — the client itself handles the "no grounder"
                        # case so the worker has nothing to gate on.
                        grounder=_make_grounder_client(
                            config.get("_backend_url") or os.environ.get(
                                "TA_BACKEND_URL", "http://localhost:8000"
                            ),
                            config.get("_worker_token") or os.environ.get(
                                "TA_WORKER_TOKEN", ""
                            ),
                        ),
                        # PER-164 followup: per-model sampling profile.
                        # Backend's claim_next ships these from the
                        # LLMModel row. Without them llm_client.chat()
                        # hardcoded T=0.2 for every model, which fights
                        # the Google-recommended T=0.65 for Gemma 4
                        # and causes "impulsive back-tap" on loading
                        # screens. Defaults below match the LLMModel
                        # column defaults so legacy runs (no model
                        # attached) keep the pre-PER-164 behaviour.
                        sampling_temperature=float(
                            config.get("default_temperature", 0.7)
                        ),
                        sampling_top_p=float(
                            config.get("default_top_p", 0.9)
                        ),
                        sampling_top_k=config.get("default_top_k"),
                        sampling_min_p=config.get("default_min_p"),
                        # PER-169: episodic memory layer (Graphiti +
                        # FalkorDB). Constructed once per worker
                        # process (`_episodic_memory` instance attr),
                        # shared across runs — group_id scoping
                        # inside the wrapper isolates each run+goal.
                        # None means no FalkorDB / no graphiti-core
                        # → ScenarioRunner falls back to legacy
                        # history_block + visited hints.
                        memory=_get_episodic_memory(),
                        app_bundle_id=bundle_id,
                        graph_recorder=getattr(loop, "record_scenario_transition", None),
                    )
                    # PER-198: hand the Context Identifier agent to the
                    # runner so goal decisions get the PIN-screen hint.
                    # PER-200: + Reflection agent for stuck-escalation.
                    _ag = config.get("_agents") or {}
                    sr.context_agent = _ag.get("context")
                    sr.reflection_agent = _ag.get("reflection")

                    sr_summary = await sr.run_all()

                    logger.info("[scenario] summary: %s", sr_summary)
                    if (
                        isinstance(sr_summary, dict)
                        and int(sr_summary.get("failed") or 0) > 0
                        and int(sr_summary.get("completed") or 0) == 0
                    ):
                        err_msg = (
                            "Входной сценарий завершился с ошибкой (авторизация/предусловие не пройдено) — "
                            "свободный обход остановлен, чтобы не тратить шаги на неавторизованном экране."
                        )
                        await event_sink({
                            "type": "log",
                            "step_idx": 0,
                            "message": f"⛔ {err_msg}",
                        })
                        raise RuntimeError(err_msg)
                except RunCancelled:
                    # PER-110 follow-up: when the run is cancelled
                    # while scenarios are still running, propagate
                    # straight to the outer handler (around loop.run()
                    # below) so we don't fall through into free
                    # exploration on a cancelled run.
                    raise
                except RuntimeError:
                    raise
                except Exception:
                    logger.exception("Scenario runner crashed — continuing to free exploration")

            # PER-40 / PER-41: replay a recorded action chain BEFORE
            # free exploration. ``replay_actions`` arrives serialised
            # by app/services/path_finder.py::serialize_action; we
            # rebuild ActionDetail and call navigator.replay_action()
            # one step at a time so each can emit its own log event.
            replay_actions = config.get("replay_actions") or []
            if replay_actions:
                from explorer.models import ActionDetail, ActionType
                from explorer.navigator import replay_action
                logger.info(
                    "[replay] playing %d recorded actions before exploration",
                    len(replay_actions),
                )
                _ALLOWED_ATYPES = {at.value for at in ActionType}
                for i, ra in enumerate(replay_actions):
                    raw_type = (ra.get("action_type") or "tap").lower()
                    atype = ActionType(raw_type) if raw_type in _ALLOWED_ATYPES else ActionType.TAP
                    # Propagate every field path_finder.serialize_action
                    # may have emitted. target_test_id is the most
                    # stable handle (test_id rarely changes between
                    # builds); target_frame lets the controller tap by
                    # coordinate when neither id nor label resolve.
                    # Previous code only carried target_label → the
                    # AXe replay path raised AttributeError (no
                    # tap_element method) every time a frame was
                    # missing.
                    action = ActionDetail(
                        action_type=atype,
                        target_label=ra.get("target_label"),
                        target_test_id=ra.get("target_test_id"),
                        target_frame=ra.get("target_frame"),
                        input_text=ra.get("input_text"),
                    )
                    ok = False
                    try:
                        ok = await asyncio.wait_for(
                            replay_action(client, action), timeout=30
                        )
                    except Exception:
                        logger.exception("[replay] action %d crashed", i)
                    await event_sink({
                        "type": "log",
                        "step_idx": i,
                        "message": (
                            f"Воспроизведение {i + 1}/{len(replay_actions)}: "
                            f"{atype.value if hasattr(atype, 'value') else atype} "
                            f"«{action.target_label or '—'}» "
                            f"→ {'успешно' if ok else 'ошибка'}"
                        ),
                    })
                    # Settle between actions so each gets its own
                    # screen capture later in the exploration loop.
                    await asyncio.sleep(1.2)
                logger.info("[replay] done — switching to free exploration")
                # If max_steps == 0 the caller asked for replay-only
                # mode (PER-40 with continue_after_replay=False).
                # Skip the main loop in that case.
                if max_steps <= 0:
                    logger.info("[replay] max_steps=0 → stopping after replay")
                    return

            try:
                if "peer_loops" in locals() and peer_loops:
                    await event_sink({
                        "type": "log",
                        "step_idx": 0,
                        "message": f"Запущен роевой обход приложения на {1 + len(peer_loops)} параллельных симуляторах",
                    })
                    await asyncio.gather(loop.run(), *(pl.run() for pl in peer_loops))
                    if hasattr(loop, "_sync_coordinator"):
                        await loop._sync_coordinator()
                    result = loop.graph
                else:
                    result = await loop.run()
                await event_queue.put(None)
                await event_drainer
                logger.info(
                    "Loop result: %s",
                    result.stats() if hasattr(result, "stats") else type(result).__name__,
                )
                if isinstance(result, AppGraph):
                    export_all(result, str(output_dir))
                    snap = timing.snapshot()
                    res = snap.get("resources") or {}
                    await event_sink({
                        "type": "log",
                        "step_idx": getattr(loop, "step_idx", 0),
                        "message": (
                            f"Artifacts saved: screens={len(result.nodes)}, "
                            f"transitions={result.transition_count}, "
                            f"equivalent={result.equivalent_count}, "
                            f"defects={len(result.defects)}, "
                            f"peak_ram_mb={res.get('agent_mb_peak', 0)}"
                        ),
                    })
            except RunCancelled as exc:
                # User deleted or cancelled the run — stop cleanly, don't mark failed.
                logger.info("Run %s cancelled by user, stopping loop", exc.run_id)
        finally:
            if "event_drainer" in locals() and not event_drainer.done():
                try:
                    event_queue.put_nowait(None)
                    await asyncio.wait_for(event_drainer, timeout=5.0)
                except Exception:
                    event_drainer.cancel()
            resources.stop()
            try:
                timing.save(output_dir / "timing.json")
            except Exception:
                logger.debug("timing.save failed", exc_info=True)
            timing.uninstall()
            # Controller disconnect
            if disconnect_fn is not None:
                try:
                    await disconnect_fn()
                except Exception:
                    logger.exception("controller disconnect failed")
            for _, p_disc in extra_clients:
                if p_disc is not None:
                    try:
                        await p_disc()
                    except Exception:
                        logger.debug("peer controller disconnect failed", exc_info=True)
            # SimMirror teardown
            await _stop_live_mirror()
            # V2: tear down auto-provisioned simulator(s) in background so run completion is instant
            all_sim_managers = ([sim_manager] if sim_manager is not None else []) + list(extra_sim_managers)
            for mgr in all_sim_managers:
                if hasattr(mgr, "schedule_cleanup"):
                    mgr.schedule_cleanup()
                else:
                    await mgr.cleanup()


# ----------------------------------------------------------------------------
# Worker loop
# ----------------------------------------------------------------------------


def _decode_screenshot_to_jpeg(b64_data: str) -> bytes | None:
    """Convert a base64 PNG/JPEG screenshot payload into compact JPEG bytes."""
    import base64

    try:
        raw = base64.b64decode(b64_data)
    except Exception:
        return None
    if not raw:
        return None
    if raw[:2] == b"\xff\xd8":
        return raw
    try:
        from explorer.sim_mirror_fallback import _png_bytes_to_jpeg_sync

        return _png_bytes_to_jpeg_sync(raw)
    except Exception:
        return None


async def _push_mirror_frames(
    client: BackendClient,
    run_id: str,
    *,
    mirror_port: int = 9999,
    fallback_getter: Callable[[], bytes | None] | None = None,
    fps: float = MIRROR_PUSH_FPS,
) -> None:
    """Poll local SimMirror (~6 fps) and push changed JPEG frames to the backend."""
    interval_s = 1.0 / max(0.5, float(fps))
    snapshot_url = f"http://127.0.0.1:{int(mirror_port)}/snapshot.jpg"
    last_sig: tuple[int, bytes] | None = None

    async with httpx.AsyncClient(
        timeout=MIRROR_HTTP_TIMEOUT_SEC, trust_env=False
    ) as mirror_http:
        while True:
            t0 = asyncio.get_running_loop().time()
            frame: bytes | None = None
            try:
                resp = await mirror_http.get(snapshot_url)
                if resp.status_code == 200 and resp.content:
                    frame = resp.content
            except httpx.HTTPError:
                frame = None

            if not frame:
                try:
                    from explorer.sim_mirror_fallback import _ACTIVE_MIRRORS

                    for hm in list(_ACTIVE_MIRRORS.values()):
                        if hm._latest_jpg:
                            frame = hm._latest_jpg
                            break
                except Exception:
                    pass

            if not frame and fallback_getter is not None:
                try:
                    frame = fallback_getter()
                except Exception:
                    frame = None

            if frame:
                sig = (len(frame), hashlib.blake2b(frame, digest_size=16).digest())
                if sig != last_sig:
                    if await client.post_mirror_frame(run_id, frame):
                        last_sig = sig

            elapsed = asyncio.get_running_loop().time() - t0
            sleep_for = max(0.02, interval_s - elapsed)
            await asyncio.sleep(sleep_for)


def _make_event_sink(
    client: BackendClient,
    run_id: str,
    *,
    config: dict[str, Any] | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> EventSink:
    """Bind a run_id into a post_event callback for an executor to use."""

    async def sink(event: dict[str, Any]) -> None:
        if config is not None:
            shot_b64 = (
                event.get("screenshot_base64")
                or event.get("screenshot_b64")
                or event.get("thumbnail_base64")
            )
            if isinstance(shot_b64, str) and shot_b64:
                jpg = await asyncio.to_thread(_decode_screenshot_to_jpeg, shot_b64)
                if jpg:
                    config["_latest_mirror_jpeg"] = jpg
        if on_event is not None:
            try:
                on_event(event)
            except Exception:
                pass
        if config is not None and "_demo_batch" in config:
            await config["_demo_batch"].add(event)
        else:
            await client.post_event(run_id, event)

    return sink


_EPISODIC_MEMORY_SINGLETON: Any | None = None


def _get_episodic_memory() -> Any | None:
    """PER-169: lazy-construct a shared EpisodicMemory instance.

    One per worker process; reused across runs. ``None`` is
    returned when ``graphiti-core`` isn't installed or when the
    operator opts out via ``TA_EPISODIC_MEMORY=0``. The instance
    itself lazy-connects on first use, so the only cost of
    "always-on" is one import + one object — no FalkorDB
    handshake at import time.

    Environment overrides for FalkorDB location (defaults match
    the docker-compose ports):

    * ``TA_FALKORDB_HOST`` (default ``localhost``)
    * ``TA_FALKORDB_PORT`` (default ``6380``)
    * ``TA_FALKORDB_PASSWORD`` (optional; empty/unset connects without auth)
    * ``TA_EPISODIC_EXTRACTION_URL`` (default ``http://localhost:8083/v1``)
    * ``TA_EPISODIC_EXTRACTION_MODEL`` (default ``rag-chat``)
    * ``TA_EPISODIC_EMBED_URL`` (default ``http://localhost:8082/v1``)
    * ``TA_EPISODIC_EMBED_MODEL`` (default ``embeddings``)
    """
    global _EPISODIC_MEMORY_SINGLETON
    if _EPISODIC_MEMORY_SINGLETON is not None:
        return _EPISODIC_MEMORY_SINGLETON
    if os.environ.get("TA_EPISODIC_MEMORY", "1") == "0":
        return None
    try:
        from explorer.episodic_memory import EpisodicMemory, EpisodicMemoryConfig
    except ImportError:
        logger.warning(
            "explorer.episodic_memory unavailable — PER-169 disabled"
        )
        return None
    cfg = EpisodicMemoryConfig(
        falkordb_host=os.environ.get("TA_FALKORDB_HOST", "localhost"),
        falkordb_port=int(os.environ.get("TA_FALKORDB_PORT", "6380")),
        falkordb_password=os.environ.get("TA_FALKORDB_PASSWORD") or None,
        extraction_endpoint=os.environ.get(
            "TA_EPISODIC_EXTRACTION_URL", "http://localhost:8083/v1"
        ),
        extraction_model=os.environ.get(
            "TA_EPISODIC_EXTRACTION_MODEL", "rag-chat"
        ),
        embedding_endpoint=os.environ.get(
            "TA_EPISODIC_EMBED_URL", "http://localhost:8082/v1"
        ),
        embedding_model=os.environ.get(
            "TA_EPISODIC_EMBED_MODEL", "embeddings"
        ),
    )
    _EPISODIC_MEMORY_SINGLETON = EpisodicMemory(cfg)
    logger.info(
        "Episodic memory factory: FalkorDB %s:%d, extraction=%s, embed=%s",
        cfg.falkordb_host, cfg.falkordb_port,
        cfg.extraction_endpoint, cfg.embedding_endpoint,
    )
    return _EPISODIC_MEMORY_SINGLETON


async def _resolve_planner_endpoint(config: dict[str, Any]) -> tuple[str, str]:
    """PER-196: figure out which (url, model_name) the legacy
    LLMClient / LLMExplorationLoop should hit for the PLANNER role.

    Resolution order (first hit wins):
      1. ``config["_role_resolver"]``.resolve(PLANNER) → use its
         endpoint_url + model_name. Requires PER-193+PER-195 wiring.
      2. ``config["llm_model_name"]`` from the claim payload combined
         with ``TA_LLM_BASE_URL`` env. The legacy per-run override.
      3. Pure env-var defaults — last-resort backward compat.

    Returns ``(base_url, model_name)`` ready to pass straight to
    ``LLMClient(base_url=..., model_name=...)``.
    """
    resolver = config.get("_role_resolver")
    if resolver is not None:
        try:
            from explorer.role_resolver import ModuleRole
            endpoint = await resolver.resolve(ModuleRole.PLANNER, required=False)
        except Exception as exc:
            logger.warning("PLANNER resolve failed (will fall back to env): %s", exc)
            endpoint = None
        if endpoint is not None and endpoint.endpoint_url:
            return endpoint.endpoint_url, endpoint.model_name

    # Legacy paths
    llm_url = os.environ.get("TA_LLM_BASE_URL", "http://localhost:8080")
    llm_model = (
        config.get("llm_model_name")
        or os.environ.get("TA_LLM_MODEL_NAME", "embeddings")
    )
    return llm_url, llm_model


def _make_grounder_client(backend_url: str, worker_token: str) -> Any:
    """PER-164: build a GrounderClient if both backend_url + token are present.

    Returns ``None`` when prerequisites are missing so the runner
    silently uses chat-LLM coords (pre-PER-164 path). The client
    itself handles the "no active grounder in DB" case by returning
    ``None`` from ``locate()``, so this factory does not pre-check
    /api/internal/grounder/dispatch.

    Imported here (not at module top) to keep the worker bootable
    on installs that pre-date the PER-164 module.
    """
    if not backend_url or not worker_token:
        return None
    try:
        from explorer.grounder_client import GrounderClient
    except ImportError:
        logger.warning(
            "explorer.grounder_client unavailable — PER-164 grounder disabled "
            "(tap_at will use chat-LLM coords)"
        )
        return None
    return GrounderClient(backend_url=backend_url, worker_token=worker_token)


async def execute_one_run(
    client: BackendClient,
    config: dict[str, Any],
    executor: RealExecutor,
    *,
    on_lifecycle_event: Callable[[str, dict[str, Any]], None] | None = None,
) -> None:
    run_id = str(config["run_id"])
    bundle_id = str(config.get("bundle_id") or "")
    logger.info("Executing run %s (%s)", run_id, bundle_id)

    def _emit_lifecycle(kind: str, payload: dict[str, Any]) -> None:
        if on_lifecycle_event is not None:
            try:
                on_lifecycle_event(kind, payload)
            except Exception:
                pass

    demo = str(config.get("app_file_path") or "").startswith("local:")
    bridge = getattr(client, "demo_bridge", None)
    if demo:
        from explorer.local_demo import ReportBatch
        config["_demo_batch"] = ReportBatch(client, run_id, RunCancelled)
        config["_profile_mode"] = "core_only"

    sink = _make_event_sink(
        client,
        run_id,
        config=config,
        on_event=(
            (
                lambda ev: _emit_lifecycle(
                    "run_event",
                    {
                        "run_id": run_id,
                        "event_type": str(ev.get("type") or "unknown"),
                        "step_idx": int(ev.get("step_idx") or 0),
                        "message": ev.get("message"),
                    },
                )
            )
            if on_lifecycle_event is not None
            else None
        ),
    )

    # Inject the BackendClient's defect poster into the config so the
    # executor can forward it to LLMExplorationLoop. Done at this layer
    # because RealExecutor.run() already creates its own AXe client and
    # we don't want to confuse the two — the AXe client talks to AXe,
    # the BackendClient talks to our backend.
    config["_backend_client"] = client
    config["_post_defect"] = client.post_defect
    # Same idea for the worker token — ScenarioRunner uses it to call
    # the backend's RAG endpoint to verify expected_result against
    # linked spec documents. Inject so the executor doesn't have to
    # rediscover it from CLI/env (which fails when neither is set,
    # because the Authorization header becomes `Bearer ` and the
    # backend rejects with 401 - silently dropping all RAG checks).
    config["_backend_url"] = client._base_url
    config["_worker_token"] = client.worker_token

    profile_mode = (
        str(config.get("_profile_mode") or os.environ.get("TA_PROFILE_MODE") or "")
        .strip()
        .lower()
    )

    # PER-195: build a per-run role resolver and probe the inventory
    # of role → model assignments (skipped in core_only deterministic profile).
    from explorer.role_resolver import RoleResolver, format_inventory
    role_resolver = RoleResolver(client)
    config["_role_resolver"] = role_resolver

    from explorer.agents import (
        AmbiguityAgent, ContextIdentifierAgent, DynamicPerceiverAgent,
        GrounderAgent, GroundingVerifierAgent, MemoryAgent, PlannerAgent,
        ReflectionAgent, RewardCriticAgent, ScreenParserAgent, SafetyAgent,
    )
    agents = {
        "planner": PlannerAgent(role_resolver),
        "grounder": GrounderAgent(role_resolver),
        "grounding_verifier": GroundingVerifierAgent(role_resolver),
        "safety": SafetyAgent(role_resolver),
        "ambiguity": AmbiguityAgent(role_resolver),
        "memory": MemoryAgent(role_resolver),
        # PER-198 perception agents
        "context": ContextIdentifierAgent(role_resolver),
        "dynamic_perceiver": DynamicPerceiverAgent(role_resolver),
        "screen_parser": ScreenParserAgent(role_resolver),
        # PER-200 critic/reflection (multiplex on PLANNER model)
        "reflection": ReflectionAgent(role_resolver),
        "reward_critic": RewardCriticAgent(role_resolver),
    }
    config["_agents"] = agents

    if profile_mode != "core_only":
        inventory = await role_resolver.probe_inventory()
        logger.info("%s", format_inventory(inventory))
        logger.info("PER-196 agents ready: %s", sorted(agents.keys()))

        task_desc = (
            config.get("scenario_title")
            or config.get("title")
            or f"Free exploration of {config.get('bundle_id', 'app')}"
        )
        try:
            canonical = await agents["ambiguity"].resolve(
                task_description=task_desc,
                screen_description="(launch — screen not yet captured)",
            )
            if canonical is None:
                logger.info(
                    "PER-196 Ambiguity probe: role unassigned or model error — "
                    "scenario proceeds with raw goal.",
                )
            else:
                logger.info(
                    "PER-196 Ambiguity → ambiguous=%s confidence=%.2f canonical=%r",
                    canonical.is_ambiguous, canonical.confidence, canonical.canonical_path[:120],
                )
                config["_canonical_path"] = canonical.canonical_path
        except Exception as exc:
            logger.warning("PER-196 Ambiguity probe errored (non-fatal): %s", exc)

    mirror_port = int(
        config.get("_mirror_port")
        or os.environ.get("TA_SIM_MIRROR_PORT", "9999")
    )
    enable_mirror_push = os.environ.get("TA_PUSH_MIRROR_FRAMES", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    mirror_push_task: asyncio.Task | None = None
    if enable_mirror_push and not demo:
        mirror_push_task = asyncio.create_task(
            _push_mirror_frames(
                client,
                run_id,
                mirror_port=mirror_port,
                fallback_getter=lambda: config.get("_latest_mirror_jpeg"),
            )
        )

    try:
        if demo:
            if not bridge:
                raise ValueError("Local agent unavailable")
            bridge.activate(config)
        await executor.run(config, sink)
        await sink(
            {
                "type": "status_change",
                "step_idx": int(config.get("max_steps", 0)),
                "new_status": "completed",
            }
        )
        _emit_lifecycle("run_completed", {"run_id": run_id, "bundle_id": bundle_id})
        logger.info("Run %s completed", run_id)
    except NotImplementedError as exc:
        logger.error("Executor not implemented: %s", exc)
        await sink(
            {"type": "error", "step_idx": 0, "message": str(exc)},
        )
        _emit_lifecycle(
            "run_failed",
            {"run_id": run_id, "bundle_id": bundle_id, "error": str(exc)},
        )
    except RunCancelled as exc:
        # PER-110 follow-up: cancellation is not a failure. The backend
        # already moved the run into the terminal state — sending an
        # `error` event back would 409 anyway, and worse, it would
        # show up in the UI as "Run failed" which is misleading. Just
        # log and exit cleanly so the claim loop picks up the next run.
        logger.info("Run %s cancelled mid-execution: %s", run_id, exc)
    except Exception as exc:
        # PER-107: dead-simulator detection. axe_client raises
        # SimulatorDownError specifically when AXe / simctl report
        # «is not booted»; without this branch the previous behaviour
        # was to keep calling describe-ui for 18+ minutes before a
        # human killed the worker. Surface a distinct error_message
        # so the run shows up in the UI as «simulator died» rather
        # than a generic «Run failed: ... is not booted».
        from explorer.axe_client import SimulatorDownError
        if isinstance(exc, SimulatorDownError):
            logger.warning(
                "Run %s aborted — simulator down: %s", run_id, exc,
            )
            err_msg = (
                "Симулятор завершил работу до конца run'а "
                f"({exc}). Перезапустите симулятор и run."
            )
            await sink(
                {
                    "type": "error",
                    "step_idx": 0,
                    "message": err_msg,
                },
            )
            _emit_lifecycle(
                "run_failed",
                {"run_id": run_id, "bundle_id": bundle_id, "error": err_msg},
            )
        else:
            logger.exception("Run %s failed", run_id)
            await sink(
                {"type": "error", "step_idx": 0, "message": str(exc)},
            )
            _emit_lifecycle(
                "run_failed",
                {"run_id": run_id, "bundle_id": bundle_id, "error": str(exc)},
            )
    finally:
        if demo:
            if bridge:
                bridge.active = None
            if config.get("_personal_priors"):
                config.pop("_personal_priors").close()
            await config["_demo_batch"].close()
        if mirror_push_task is not None and not mirror_push_task.done():
            mirror_push_task.cancel()
            try:
                await mirror_push_task
            except (asyncio.CancelledError, Exception):
                pass


async def worker_loop(
    backend_url: str,
    worker_token: str,
    poll_interval: float,
    stop_event: asyncio.Event,
    executor: RealExecutor | None = None,
    concurrency: int = 1,
    *,
    claim_payload_getter: Callable[[], dict[str, Any] | None] | None = None,
    telemetry_getter: Callable[[], Awaitable[dict[str, Any] | None]] | None = None,
    heartbeat_interval: float = 5.0,
    on_lifecycle_event: Callable[[str, dict[str, Any]], None] | None = None,
    mirror_port: int | None = None,
    cache_dir: str | Path | None = None,
    profile_mode: str | None = None,
    enable_local_demo: bool = False,
) -> None:
    # `executor` is an injection hook for integration tests: pass a
    # pre-built RealExecutor(client_factory=<fake controller>) and the
    # loop will use it instead of constructing a fresh one. Production
    # (main()) never passes this.
    client = BackendClient(backend_url, worker_token)
    bridge = None
    if enable_local_demo and concurrency == 1:
        from explorer.local_demo import LocalBridge
        bridge = LocalBridge(client)
        try:
            await bridge.start()
            client.demo_bridge = bridge
        except OSError:
            if bridge.only:
                await client.aclose()
                raise
            logger.warning("Local picker unavailable, continuing normal jobs")
            bridge = None

    async def wait_for_job(seconds):
        if not bridge:
            try:
                await asyncio.wait_for(stop_event.wait(), seconds)
            except asyncio.TimeoutError:
                pass
            return
        tasks = [asyncio.create_task(e.wait()) for e in (stop_event, bridge.wake)]
        try:
            await asyncio.wait(tasks, timeout=seconds, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    if executor is None:
        executor = RealExecutor()

    def _emit_lifecycle(kind: str, payload: dict[str, Any]) -> None:
        if on_lifecycle_event is not None:
            try:
                on_lifecycle_event(kind, payload)
            except Exception:
                pass

    max_slots = max(1, int(concurrency))
    logger.info(
        "Worker started (backend=%s, poll=%ss, concurrency=%d)",
        backend_url,
        poll_interval,
        max_slots,
    )

    # Report available simulator/emulator configs to the backend so the
    # admin UI can show them in the device management page.
    async def _report_simulator_config() -> bool:
        """Report once. Returns True on success.

        Cached in Redis with 300s TTL on the backend side, so this needs
        to be re-called periodically — see refresh in _heartbeat_loop
        below. Otherwise the admin "Add device" page 503s a few minutes
        after worker startup.
        """
        try:
            from explorer.device_builds import discover_host_targets
            from explorer.simulator import (
                AndroidEmulatorManager,
                IOSSimulatorManager,
            )

            ios_runtimes = await IOSSimulatorManager.list_runtimes()
            ios_devices = await IOSSimulatorManager.list_device_types()
            android_images = await AndroidEmulatorManager.list_system_images()
            android_devices = await AndroidEmulatorManager.list_device_types()
            discovered_devices = await discover_host_targets()

            config_payload = {
                "runtimes": ios_runtimes + android_images,
                "device_types": ios_devices + android_devices,
                "discovered_devices": discovered_devices,
            }
            resp = await client._client.post(
                f"{backend_url}/api/internal/runs/config",
                headers={"Authorization": f"Bearer {worker_token}"},
                json=config_payload,
            )
            if 200 <= resp.status_code < 300:
                try:
                    data = resp.json()
                    if isinstance(data, dict) and data.get("pending_device_ops"):
                        await client.process_pending_device_ops(data["pending_device_ops"])
                except Exception:
                    pass
            return True
        except Exception:
            logger.exception("Failed to report simulator config")
            return False

    async def _startup_sim_housekeeping() -> None:
        if os.environ.get("TA_SKIP_SIM_STARTUP", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        ):
            return
        if await _report_simulator_config():
            logger.info("Reported simulator config to backend (initial)")

        # Clean up orphan TA-* simulators/AVDs from crashed runs (one-shot
        # at startup; not part of the periodic loop).
        try:
            from explorer.simulator import (
                AndroidEmulatorManager,
                IOSSimulatorManager,
            )
            ios_cleaned = await IOSSimulatorManager.cleanup_orphans()
            android_cleaned = await AndroidEmulatorManager.cleanup_orphans()
            if ios_cleaned or android_cleaned:
                logger.info(
                    "Cleaned up %d iOS + %d Android orphan simulators",
                    ios_cleaned, android_cleaned,
                )
            warmed_pools = await IOSSimulatorManager.warm_default_pool()
            if warmed_pools:
                logger.info("Warming standby simulator pool for %d template(s)", warmed_pools)
        except Exception:
            logger.exception("Failed to clean up orphan simulators")

    # Heartbeat runs in its own task so the "Connected" indicator stays
    # green even while a run is executing. Previously it was inline in the
    # claim loop, which meant heartbeats stopped flowing for the entire
    # duration of execute_one_run() — runs take minutes to hours, so the
    # 60s Redis TTL would expire and the UI would show "Не подключено"
    # despite the worker doing real work right at that moment.
    #
    # Also refreshes the simulator-config Redis cache every ~3 minutes
    # (well under its 300s TTL) so the admin UI's "Add device" page
    # keeps working long after worker startup.
    is_cloud_backend = is_remote_cloud_backend(backend_url) and poll_interval >= 1.0
    last_active_mono = time.monotonic()
    executing_runs_count = 0
    SIMCONFIG_REFRESH_EVERY = max(1, int(round(180.0 / max(1.0, heartbeat_interval))))

    async def _send_one_heartbeat() -> None:
        if telemetry_getter is not None:
            try:
                telemetry = await telemetry_getter()
                ok = await client.send_heartbeat(telemetry)
                if ok:
                    _emit_lifecycle("heartbeat_ok", telemetry or {})
                else:
                    _emit_lifecycle(
                        "heartbeat_error",
                        {
                            "profile_mode": (telemetry or {}).get("profile_mode") or profile_mode,
                            "error": "Backend rejected or failed heartbeat",
                        },
                    )
            except Exception as hb_exc:
                _emit_lifecycle(
                    "heartbeat_error",
                    {
                        "profile_mode": profile_mode,
                        "error": str(hb_exc),
                    },
                )
        else:
            await client.post_heartbeat()

    async def _heartbeat_loop() -> None:
        tick = 0
        while not stop_event.is_set():
            # On remote cloud backends, skip out-of-band heartbeats while idle
            # after the initial registration tick: `claim_next(claim_payload)`
            # updates `RunnerNode.last_heartbeat_at` atomically in the same
            # query, keeping the 330s eco-sleep window completely quiet so Neon
            # Postgres suspends after 300s of zero SQL queries.
            should_ping = (
                (not is_cloud_backend and not (bridge and bridge.only))
                or tick == 0
                or executing_runs_count > 0
            )
            if should_ping:
                await _send_one_heartbeat()
                tick += 1
                if not is_cloud_backend and tick % SIMCONFIG_REFRESH_EVERY == 0:
                    asyncio.create_task(_report_simulator_config())
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=30.0 if bridge and bridge.active else heartbeat_interval)
            except asyncio.TimeoutError:
                pass

    heartbeat_task = asyncio.create_task(_heartbeat_loop())
    sim_startup_task = asyncio.create_task(_startup_sim_housekeeping())

    active_run_tasks: set[asyncio.Task] = set()
    base_mirror_port = (
        int(mirror_port)
        if mirror_port is not None
        else int(os.environ.get("TA_SIM_MIRROR_PORT", "9999"))
    )
    free_slot_ids: asyncio.Queue[int] = asyncio.Queue()
    for slot_i in range(max_slots):
        free_slot_ids.put_nowait(slot_i)

    def _decorate_claimed_config(cfg: dict[str, Any], slot_offset: int = 0) -> None:
        cfg["_mirror_port"] = base_mirror_port + slot_offset
        if cache_dir is not None:
            cfg["_cache_dir"] = str(cache_dir)
        if profile_mode is not None:
            cfg["_profile_mode"] = profile_mode
        _emit_lifecycle(
            "run_claimed",
            {
                "run_id": str(cfg.get("run_id") or ""),
                "bundle_id": str(cfg.get("bundle_id") or ""),
                "platform": str(cfg.get("platform") or "ios"),
                "mode": str(cfg.get("mode") or ""),
            },
        )

    try:
        while not stop_event.is_set():
            if is_cloud_backend and telemetry_getter is not None and (time.monotonic() - last_active_mono) >= 90.0:
                try:
                    await telemetry_getter()
                except Exception:
                    pass
            claim_payload = claim_payload_getter() if claim_payload_getter is not None else None
            if bridge:
                if bridge.only and not bridge.wake.is_set():
                    await wait_for_job(None)
                    if stop_event.is_set():
                        break
                bridge.wake.clear()
                claim_payload = {**(claim_payload or {}), "local_demo_v1": True,
                                 "local_demo_only": bridge.only}
            if max_slots == 1:
                try:
                    config = await client.claim_next(claim_payload)
                except RuntimeError as exc:
                    logger.error("Fatal: %s", exc)
                    _emit_lifecycle(
                        "heartbeat_error",
                        {"profile_mode": profile_mode, "error": str(exc)},
                    )
                    return

                if config is None:
                    if is_cloud_backend and claim_payload is not None:
                        _emit_lifecycle("heartbeat_ok", claim_payload)
                    idle_sec = max(0.0, time.monotonic() - last_active_mono)
                    sleep_sec = compute_adaptive_poll_delay(
                        base_poll=poll_interval,
                        idle_seconds=idle_sec,
                        is_cloud=is_cloud_backend,
                    )
                    if bridge and bridge.only and bridge.selection and bridge.selection.get("attempts", 0) < 2:
                        bridge.selection["attempts"] = bridge.selection.get("attempts", 0) + 1
                        await wait_for_job(3)
                        bridge.wake.set()
                    elif not (bridge and bridge.only):
                        await wait_for_job(sleep_sec)
                    continue

                last_active_mono = time.monotonic()
                _decorate_claimed_config(config, 0)
                executing_runs_count += 1
                try:
                    await execute_one_run(
                        client,
                        config,
                        executor,
                        on_lifecycle_event=on_lifecycle_event,
                    )
                except (httpx.HTTPError, RunCancelled) as exc:
                    if "_demo_batch" not in config:
                        raise
                    logger.error("Demo report delivery stopped: %s", exc)
                    _emit_lifecycle("run_failed", {"run_id": str(config["run_id"]),
                                                   "error": "Demo report delivery stopped"})
                finally:
                    executing_runs_count = max(0, executing_runs_count - 1)
                    last_active_mono = time.monotonic()
            else:
                slot_id = await free_slot_ids.get()
                try:
                    config = await client.claim_next(claim_payload)
                except RuntimeError as exc:
                    free_slot_ids.put_nowait(slot_id)
                    logger.error("Fatal: %s", exc)
                    _emit_lifecycle(
                        "heartbeat_error",
                        {"profile_mode": profile_mode, "error": str(exc)},
                    )
                    return

                if config is None:
                    free_slot_ids.put_nowait(slot_id)
                    if is_cloud_backend and claim_payload is not None:
                        _emit_lifecycle("heartbeat_ok", claim_payload)
                    idle_sec = (
                        0.0
                        if executing_runs_count > 0
                        else max(0.0, time.monotonic() - last_active_mono)
                    )
                    sleep_sec = compute_adaptive_poll_delay(
                        base_poll=poll_interval,
                        idle_seconds=idle_sec,
                        is_cloud=is_cloud_backend,
                    )
                    try:
                        await asyncio.wait_for(stop_event.wait(), timeout=sleep_sec)
                    except asyncio.TimeoutError:
                        pass
                    continue

                last_active_mono = time.monotonic()
                _decorate_claimed_config(config, slot_id)
                executing_runs_count += 1

                async def _run_slot(cfg: dict[str, Any], sid: int) -> None:
                    nonlocal executing_runs_count, last_active_mono
                    try:
                        await execute_one_run(
                            client,
                            cfg,
                            executor,
                            on_lifecycle_event=on_lifecycle_event,
                        )
                    finally:
                        executing_runs_count = max(0, executing_runs_count - 1)
                        last_active_mono = time.monotonic()
                        free_slot_ids.put_nowait(sid)

                t = asyncio.create_task(_run_slot(config, slot_id))
                active_run_tasks.add(t)
                t.add_done_callback(active_run_tasks.discard)
    finally:
        if active_run_tasks:
            await asyncio.gather(*active_run_tasks, return_exceptions=True)
        for bg_task in (sim_startup_task, heartbeat_task):
            bg_task.cancel()
            try:
                await bg_task
            except (asyncio.CancelledError, Exception):
                pass
        if bridge:
            await bridge.close()
        await client.aclose()
        logger.info("Worker stopped.")


def _install_signal_handlers(stop_event: asyncio.Event) -> None:
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            # Windows doesn't support add_signal_handler
            pass


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Testing Agent explorer worker")
    parser.add_argument(
        "--backend-url",
        default=os.environ.get("TA_BACKEND_URL", DEFAULT_BACKEND_URL),
        help="Backend base URL (default: %(default)s)",
    )
    parser.add_argument(
        "--worker-token",
        default=os.environ.get("TA_WORKER_TOKEN"),
        help=(
            "Worker token for /api/internal/* (required). "
            "Set via env TA_WORKER_TOKEN or pass --worker-token. "
            "There is no default — a public placeholder token was a "
            "P1 security finding (PER-104) because internal endpoints "
            "would have been protected by a known string in env-less runs."
        ),
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=DEFAULT_POLL_INTERVAL,
        help="Seconds between claim attempts when idle (default: %(default)s)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=int(os.environ.get("TA_WORKER_CONCURRENCY", "1")),
        help="Number of concurrent runs executed by this worker node (default: %(default)s)",
    )
    # PER-48: --executor flag removed. Worker has only one mode now (real).
    parser.add_argument("-v", "--verbose", action="store_true")

    args = parser.parse_args()

    # PER-118: switch to JSON output when the operator opted in to the
    # centralised log stack via LOGGING_BACKEND. Plain text otherwise
    # so `tail -f /tmp/ta-worker.log` stays human-readable on dev.
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging_backend = (os.environ.get("LOGGING_BACKEND") or "none").strip().lower()

    # Quiet the noisiest 3rd-party loggers regardless of mode. Without
    # this, ``-v`` blows the Elasticsearch index up with hundreds of
    # httpcore handshake DEBUG lines per second — useless for
    # diagnosing the agent, ruinous for disk usage. WARNING still
    # surfaces real transport problems (timeouts, refused connections).
    for noisy in ("httpcore", "httpx", "asyncio", "PIL", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if logging_backend not in ("", "none"):
        try:
            from pythonjsonlogger import jsonlogger
            handler = logging.StreamHandler()
            handler.setFormatter(
                jsonlogger.JsonFormatter(
                    "%(asctime)s %(levelname)s %(name)s %(message)s",
                    rename_fields={
                        "asctime": "@timestamp",
                        "levelname": "log.level",
                        "name": "logger",
                    },
                    json_ensure_ascii=False,
                )
            )
            # Tag every record with service=worker so Filebeat's index
            # routing (markov-<service>-<date>) lands them with the
            # backend rows correctly.
            class _ServiceFilter(logging.Filter):
                def filter(self, record):  # noqa: D401
                    record.service = "worker"
                    return True
            handler.addFilter(_ServiceFilter())
            root = logging.getLogger()
            for h in list(root.handlers):
                root.removeHandler(h)
            root.addHandler(handler)
            root.setLevel(log_level)
        except ImportError:
            # python-json-logger not installed in this venv — fall back
            # to plain text. Don't crash the worker over logging config.
            logging.basicConfig(
                level=log_level,
                format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            )
            logging.getLogger(__name__).warning(
                "python-json-logger not installed; LOGGING_BACKEND=%s ignored",
                logging_backend,
            )
    else:
        logging.basicConfig(
            level=log_level,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )

    if not args.worker_token:
        parser.error(
            "Worker token is required. Set TA_WORKER_TOKEN environment "
            "variable or pass --worker-token. Worker refuses to start "
            "with no token rather than fall back to a public default."
        )

    async def _run() -> None:
        stop_event = asyncio.Event()
        _install_signal_handlers(stop_event)
        await worker_loop(
            backend_url=args.backend_url,
            worker_token=args.worker_token,
            poll_interval=args.poll_interval,
            stop_event=stop_event,
            concurrency=args.concurrency,
        )

    asyncio.run(_run())


if __name__ == "__main__":
    main()
