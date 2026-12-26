"""Persistent emulator & physical device discovery, side-by-side coexisting
app build installation, and surgical per-build app data reset.

Hard safety rule: every function checks ``is_protected_device`` before reading
or mutating any simulator, AVD, or connected device.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import plistlib
import re
import shutil
import sqlite3
import struct
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from explorer.profiles import is_protected_device

logger = logging.getLogger("explorer.device_builds")

ANDROID_SDK = os.environ.get(
    "ANDROID_HOME",
    os.path.expanduser("~/Library/Android/sdk"),
)

_EPHEMERAL_SIM_PREFIXES: tuple[str, ...] = (
    "TA-",
    "Markov-warm-",
    "Markov-baseline-",
)


async def _run_cmd(
    *args: str,
    timeout: float = 30.0,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    merged_env = {**os.environ, **(env or {})}
    proc = await asyncio.create_subprocess_exec(
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=merged_env,
    )
    out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    return (
        proc.returncode or 0,
        out.decode("utf-8", errors="replace").strip(),
        err.decode("utf-8", errors="replace").strip(),
    )


def _strip_sbs_suffix(bundle_id: str) -> str:
    return re.sub(r"\.sbs\d+$", "", bundle_id or "")


def _ios_sim_root(udid: str) -> Path:
    return (
        Path.home()
        / "Library"
        / "Developer"
        / "CoreSimulator"
        / "Devices"
        / udid.strip()
    )


def list_ios_installed_apps_sync(udid: str) -> list[dict[str, Any]]:
    """Inspect installed User ``*.app`` bundles on an iOS Simulator directly
    from its CoreSimulator bundle container (works while Booted OR Shutdown in ~2 ms)."""
    if not udid or is_protected_device(udid=udid):
        return []
    apps_root = _ios_sim_root(udid) / "data" / "Containers" / "Bundle" / "Application"
    if not apps_root.is_dir():
        return []

    results: list[dict[str, Any]] = []
    seen_bundles: set[str] = set()
    for container_dir in apps_root.iterdir():
        if not container_dir.is_dir():
            continue
        for candidate in container_dir.glob("*.app"):
            plist_file = candidate / "Info.plist"
            if not plist_file.is_file():
                continue
            try:
                with open(plist_file, "rb") as fh:
                    info = plistlib.load(fh)
            except Exception:
                continue
            bid = str(info.get("CFBundleIdentifier") or "").strip()
            if not bid or bid.startswith("com.apple.") or bid in seen_bundles:
                continue
            seen_bundles.add(bid)
            base_bid = str(
                info.get("MarkovBaseBundleIdentifier") or _strip_sbs_suffix(bid)
            ).strip()
            app_name = str(
                info.get("CFBundleDisplayName")
                or info.get("CFBundleName")
                or candidate.stem
            ).strip()
            version = str(info.get("CFBundleShortVersionString") or "").strip() or None
            build_no = str(info.get("CFBundleVersion") or "").strip() or None
            upload_id = str(info.get("MarkovUploadId") or "").strip() or None
            try:
                mtime = datetime.fromtimestamp(
                    plist_file.stat().st_mtime, tz=timezone.utc
                ).isoformat()
            except OSError:
                mtime = None
            results.append(
                {
                    "bundle_id": bid,
                    "base_bundle_id": base_bid,
                    "app_name": app_name,
                    "version": version,
                    "build_number": build_no,
                    "upload_id": upload_id,
                    "installed_at": mtime,
                }
            )

    results.sort(key=lambda x: ((x.get("app_name") or "").lower(), x["bundle_id"]))
    return results


async def list_android_installed_apps(serial: str) -> list[dict[str, Any]]:
    """List 3rd-party packages installed on a running Android emulator or USB device."""
    if not serial or is_protected_device(name=serial, udid=serial):
        return []
    adb = _resolve_android_tool("adb")
    rc, out, _ = await _run_cmd(
        adb, "-s", serial, "shell", "pm", "list", "packages", "-3", timeout=8.0
    )
    if rc != 0 or not out:
        return []
    apps: list[dict[str, Any]] = []
    for line in out.splitlines():
        line = line.strip()
        if not line.startswith("package:"):
            continue
        pkg = line[len("package:") :].strip()
        if not pkg or pkg.startswith(("io.appium.", "androidx.test.")):
            continue
        apps.append(
            {
                "bundle_id": pkg,
                "base_bundle_id": _strip_sbs_suffix(pkg),
                "app_name": pkg,
                "version": None,
                "build_number": None,
                "upload_id": None,
                "installed_at": None,
            }
        )
    apps.sort(key=lambda x: x["bundle_id"])
    return apps


def _resolve_android_tool(name: str) -> str:
    candidates = [
        f"{ANDROID_SDK}/platform-tools/{name}",
        f"{ANDROID_SDK}/cmdline-tools/latest/bin/{name}",
        f"{ANDROID_SDK}/emulator/{name}",
    ]
    build_tools_root = Path(ANDROID_SDK) / "build-tools"
    if build_tools_root.is_dir():
        for bt_dir in sorted(build_tools_root.iterdir(), reverse=True):
            cand = bt_dir / name
            if cand.exists():
                return str(cand)
    for c in candidates:
        if Path(c).exists():
            return c
    return name


# ─────────────────────────── Side-by-side build preparation (A1) ──


async def prepare_ios_side_by_side_bundle(
    app_path: str,
    existing_bundle_ids: set[str],
    cache_dir: Path,
    *,
    upload_id: str | None = None,
) -> tuple[str, str, bool]:
    """Prepare an iOS ``.app`` bundle so it coexists alongside any already-installed
    builds on the target simulator.

    Returns ``(install_app_path, effective_bundle_id, created_new_slot)``.
    If ``base_bundle_id`` is not yet installed on the simulator, installs as primary
    slot #1 under its native ``CFBundleIdentifier``. Otherwise clones via APFS CoW,
    assigns ``<base_bundle_id>.sbs<N>``, updates nested ``*.appex`` identifiers,
    and ad-hoc signs the modified plists so both builds coexist independently.
    """
    src = Path(app_path)
    plist_path = src / "Info.plist"
    if not plist_path.is_file():
        raise FileNotFoundError(f"Info.plist missing in {src}")

    with open(plist_path, "rb") as fh:
        info = plistlib.load(fh)
    base_id = str(
        info.get("MarkovBaseBundleIdentifier")
        or _strip_sbs_suffix(str(info.get("CFBundleIdentifier") or ""))
    ).strip()
    if not base_id:
        raise ValueError(f"Missing CFBundleIdentifier in {plist_path}")

    if base_id not in existing_bundle_ids:
        return str(src), base_id, False

    slot = 2
    while f"{base_id}.sbs{slot}" in existing_bundle_ids:
        slot += 1
    new_bundle_id = f"{base_id}.sbs{slot}"

    cache_dir.mkdir(parents=True, exist_ok=True)
    cloned_app = cache_dir / f"sbs{slot}-{src.name}"
    if cloned_app.exists():
        shutil.rmtree(cloned_app)

    # APFS copy-on-write clone takes ~50 ms even for 1.2 GB bundles
    rc, _, _ = await _run_cmd("cp", "-cR", str(src), str(cloned_app), timeout=60.0)
    if rc != 0 or not cloned_app.exists():
        await asyncio.to_thread(shutil.copytree, src, cloned_app, symlinks=True)

    orig_display = str(
        info.get("CFBundleDisplayName") or info.get("CFBundleName") or src.stem
    ).strip()
    info["CFBundleIdentifier"] = new_bundle_id
    info["CFBundleDisplayName"] = f"{orig_display} #{slot}"
    info["MarkovBaseBundleIdentifier"] = base_id
    if upload_id:
        info["MarkovUploadId"] = upload_id
    with open(cloned_app / "Info.plist", "wb") as fh:
        plistlib.dump(info, fh)

    # Update nested PlugIns/*.appex and Watch/*.app so installd accepts prefix invariant
    modified_subbundles: list[Path] = []
    for sub_dir_name in ("PlugIns", "Extensions", "Watch"):
        sub_root = cloned_app / sub_dir_name
        if not sub_root.is_dir():
            continue
        for nested in sorted(sub_root.rglob("*"), reverse=True):
            if nested.suffix not in (".appex", ".app") or not nested.is_dir():
                continue
            sub_plist = nested / "Info.plist"
            if not sub_plist.is_file():
                continue
            try:
                with open(sub_plist, "rb") as fh:
                    sub_info = plistlib.load(fh)
            except Exception:
                continue
            sub_bid = str(sub_info.get("CFBundleIdentifier") or "")
            changed = False
            if sub_bid.startswith(f"{base_id}."):
                suffix = sub_bid[len(base_id) :]
                sub_info["CFBundleIdentifier"] = f"{new_bundle_id}{suffix}"
                changed = True
            if sub_info.get("WKCompanionAppBundleIdentifier") == base_id:
                sub_info["WKCompanionAppBundleIdentifier"] = new_bundle_id
                changed = True
            ns_ext = sub_info.get("NSExtension")
            if isinstance(ns_ext, dict):
                ext_attrs = ns_ext.get("NSExtensionAttributes")
                if isinstance(ext_attrs, dict) and ext_attrs.get("WKAppBundleIdentifier") == base_id:
                    ext_attrs["WKAppBundleIdentifier"] = new_bundle_id
                    changed = True
            if changed:
                with open(sub_plist, "wb") as fh:
                    plistlib.dump(sub_info, fh)
                modified_subbundles.append(nested)

    for nested in modified_subbundles:
        await _run_cmd("codesign", "--force", "--sign", "-", str(nested), timeout=30.0)
    await _run_cmd("codesign", "--force", "--sign", "-", str(cloned_app), timeout=45.0)
    logger.info(
        "Prepared side-by-side iOS bundle %s -> %s (%s)",
        base_id,
        new_bundle_id,
        cloned_app,
    )
    return str(cloned_app), new_bundle_id, True


def _patch_axml_package_name(axml: bytes, old_pkg: str, new_pkg: str) -> bytes:
    """Rewrite UTF-16LE / UTF-8 string pool entries in compiled AndroidManifest.xml
    so ``old_pkg`` and ``old_pkg.*`` provider authorities become ``new_pkg`` / ``new_pkg.*``."""
    if len(axml) < 16:
        return axml
    magic, _total_size = struct.unpack_from("<II", axml, 0)
    if magic != 0x00080003:
        return axml
    sp_type, sp_header_size, sp_chunk_size = struct.unpack_from("<HHI", axml, 8)
    if sp_type != 0x0001:
        return axml
    str_count, style_count, flags, strings_start, styles_start = struct.unpack_from(
        "<IIIII", axml, 16
    )
    if style_count != 0:
        # Styles offset relocation skipped when style pool present
        return axml
    is_utf8 = bool(flags & (1 << 8))
    offsets_pos = 8 + sp_header_size
    offsets = [
        struct.unpack_from("<I", axml, offsets_pos + 4 * i)[0]
        for i in range(str_count)
    ]
    pool_base = 8 + strings_start

    strings: list[str] = []
    for off in offsets:
        pos = pool_base + off
        if is_utf8:
            # UTF-8 AXML: u16len (1-2 bytes), u8len (1-2 bytes), utf8 bytes, 0x00
            c1 = axml[pos]
            pos += 2 if (c1 & 0x80) else 1
            b1 = axml[pos]
            if b1 & 0x80:
                blen = ((b1 & 0x7F) << 8) | axml[pos + 1]
                pos += 2
            else:
                blen = b1
                pos += 1
            s = axml[pos : pos + blen].decode("utf-8", errors="surrogatepass")
        else:
            u1 = struct.unpack_from("<H", axml, pos)[0]
            if u1 & 0x8000:
                ulen = ((u1 & 0x7FFF) << 16) | struct.unpack_from("<H", axml, pos + 2)[0]
                pos += 4
            else:
                ulen = u1
                pos += 2
            s = axml[pos : pos + ulen * 2].decode("utf-16le", errors="surrogatepass")
        if s == old_pkg:
            s = new_pkg
        elif s.startswith(f"{old_pkg}.") and "/" not in s:
            # Rewrite provider authorities / custom permission prefixes while leaving class names
            tail = s[len(old_pkg) + 1 :]
            if tail and not tail[0].isupper():
                s = f"{new_pkg}.{tail}"
        strings.append(s)

    new_offsets: list[int] = []
    pool_buf = bytearray()
    for s in strings:
        new_offsets.append(len(pool_buf))
        if is_utf8:
            u16_len = len(s.encode("utf-16le", errors="surrogatepass")) // 2
            raw_b = s.encode("utf-8", errors="surrogatepass")
            u8_len = len(raw_b)
            if u16_len > 0x7F:
                pool_buf.extend(((u16_len >> 8) | 0x80, u16_len & 0xFF))
            else:
                pool_buf.append(u16_len)
            if u8_len > 0x7F:
                pool_buf.extend(((u8_len >> 8) | 0x80, u8_len & 0xFF))
            else:
                pool_buf.append(u8_len)
            pool_buf.extend(raw_b)
            pool_buf.append(0)
        else:
            raw_b = s.encode("utf-16le", errors="surrogatepass")
            u16_len = len(raw_b) // 2
            if u16_len > 0x7FFF:
                pool_buf.extend(
                    struct.pack("<HH", (u16_len >> 16) | 0x8000, u16_len & 0xFFFF)
                )
            else:
                pool_buf.extend(struct.pack("<H", u16_len))
            pool_buf.extend(raw_b)
            pool_buf.extend(b"\x00\x00")

    while len(pool_buf) % 4 != 0:
        pool_buf.append(0)

    new_sp_header = bytearray(axml[8 : 8 + sp_header_size])
    new_sp_chunk_size = sp_header_size + 4 * str_count + len(pool_buf)
    new_strings_start = sp_header_size + 4 * str_count
    struct.pack_into("<I", new_sp_header, 4, new_sp_chunk_size)
    struct.pack_into("<I", new_sp_header, 12, new_strings_start)
    struct.pack_into("<I", new_sp_header, 16, 0)

    rest = axml[8 + sp_chunk_size :]
    out = bytearray()
    out.extend(struct.pack("<II", magic, 8 + new_sp_chunk_size + len(rest)))
    out.extend(new_sp_header)
    for off in new_offsets:
        out.extend(struct.pack("<I", off))
    out.extend(pool_buf)
    out.extend(rest)
    return bytes(out)


async def prepare_android_side_by_side_apk(
    apk_path: str,
    base_pkg: str,
    existing_pkgs: set[str],
    cache_dir: Path,
) -> tuple[str, str, bool]:
    """Prepare a side-by-side Android APK if ``base_pkg`` is already installed."""
    clean_base = _strip_sbs_suffix(base_pkg)
    if clean_base not in existing_pkgs:
        return apk_path, clean_base, False

    slot = 2
    while f"{clean_base}.sbs{slot}" in existing_pkgs:
        slot += 1
    new_pkg = f"{clean_base}.sbs{slot}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    unsigned_apk = cache_dir / f"sbs{slot}-unsigned.apk"
    aligned_apk = cache_dir / f"sbs{slot}-aligned.apk"
    signed_apk = cache_dir / f"sbs{slot}-{Path(apk_path).name}"

    def _repack() -> None:
        with zipfile.ZipFile(apk_path, "r") as zin, zipfile.ZipFile(
            unsigned_apk, "w"
        ) as zout:
            for item in zin.infolist():
                fn_up = item.filename.upper()
                if fn_up.startswith("META-INF/") and (
                    fn_up.endswith((".RSA", ".DSA", ".EC", ".SF"))
                    or fn_up == "META-INF/MANIFEST.MF"
                ):
                    continue
                data = zin.read(item.filename)
                if item.filename == "AndroidManifest.xml":
                    data = _patch_axml_package_name(data, clean_base, new_pkg)
                zi = zipfile.ZipInfo(item.filename, date_time=item.date_time)
                zi.compress_type = item.compress_type
                zi.external_attr = item.external_attr
                zout.writestr(zi, data)

    await asyncio.to_thread(_repack)
    zipalign = _resolve_android_tool("zipalign")
    rc, _, _ = await _run_cmd(
        zipalign, "-f", "4", str(unsigned_apk), str(aligned_apk), timeout=30.0
    )
    target_to_sign = aligned_apk if rc == 0 and aligned_apk.exists() else unsigned_apk

    ks_dir = Path.home() / ".markov-agent"
    ks_dir.mkdir(parents=True, exist_ok=True)
    ks_path = ks_dir / "sbs-debug.keystore"
    if not ks_path.is_file():
        await _run_cmd(
            "keytool",
            "-genkeypair",
            "-v",
            "-keystore",
            str(ks_path),
            "-storepass",
            "android",
            "-alias",
            "androiddebugkey",
            "-keypass",
            "android",
            "-keyalg",
            "RSA",
            "-keysize",
            "2048",
            "-validity",
            "10000",
            "-dname",
            "CN=Markov Debug,O=Markov,C=US",
            timeout=20.0,
        )

    apksigner = _resolve_android_tool("apksigner")
    rc, _, err = await _run_cmd(
        apksigner,
        "sign",
        "--ks",
        str(ks_path),
        "--ks-pass",
        "pass:android",
        "--key-pass",
        "pass:android",
        "--out",
        str(signed_apk),
        str(target_to_sign),
        timeout=30.0,
    )
    if rc != 0:
        raise RuntimeError(f"Failed to sign side-by-side APK ({new_pkg}): {err}")
    return str(signed_apk), new_pkg, True


# ─────────────────────── Surgical per-build app data reset (A3) ──


def _find_ios_data_container_sync(udid: str, bundle_id: str) -> Path | None:
    data_apps_root = (
        _ios_sim_root(udid) / "data" / "Containers" / "Data" / "Application"
    )
    if not data_apps_root.is_dir():
        return None
    for container in data_apps_root.iterdir():
        meta_plist = container / ".com.apple.mobile_container_manager.metadata.plist"
        if not meta_plist.is_file():
            continue
        try:
            with open(meta_plist, "rb") as fh:
                meta = plistlib.load(fh)
            if str(meta.get("MCMMetadataIdentifier") or "") == bundle_id:
                return container
        except Exception:
            continue
    return None


def _wipe_ios_container_and_keychain_sync(udid: str, bundle_id: str) -> int:
    """Clear sandbox data container AND simulator Keychain rows strictly for ``bundle_id``
    (leaving every other app and coexisting ``.sbs<N>`` build untouched)."""
    if is_protected_device(udid=udid):
        raise RuntimeError(f"Refusing to reset data on protected simulator {udid}")

    removed_items = 0
    container = _find_ios_data_container_sync(udid, bundle_id)
    if container and container.is_dir():
        for sub in ("Documents", "tmp", "Library"):
            sub_dir = container / sub
            if not sub_dir.is_dir():
                continue
            for child in list(sub_dir.iterdir()):
                if sub == "Library" and child.name in ("Preferences", "Caches"):
                    for grandchild in list(child.iterdir()):
                        if grandchild.is_dir() and not grandchild.is_symlink():
                            shutil.rmtree(grandchild, ignore_errors=True)
                        else:
                            grandchild.unlink(missing_ok=True)
                        removed_items += 1
                else:
                    if child.is_dir() and not child.is_symlink():
                        shutil.rmtree(child, ignore_errors=True)
                    else:
                        child.unlink(missing_ok=True)
                    removed_items += 1

    kc_db = _ios_sim_root(udid) / "data" / "Library" / "Keychains" / "keychain-2.db"
    if kc_db.is_file():
        try:
            conn = sqlite3.connect(str(kc_db), timeout=5.0)
            try:
                cur = conn.cursor()
                for tbl in ("genp", "inet", "cert", "keys"):
                    try:
                        cur.execute(
                            f"DELETE FROM {tbl} WHERE agrp = ? OR agrp LIKE ?",
                            (bundle_id, f"%.{bundle_id}"),
                        )
                        removed_items += max(0, cur.rowcount or 0)
                    except sqlite3.OperationalError:
                        pass
                conn.commit()
            finally:
                conn.close()
        except Exception as exc:
            logger.warning("Keychain wipe warning for %s on %s: %s", bundle_id, udid, exc)

    return removed_items


async def reset_installed_app_data(
    platform: str,
    target_udid: str,
    bundle_id: str,
    *,
    serial: str | None = None,
) -> bool:
    """Reset previous-run state (sandbox files, preferences, Keychain) for ``bundle_id``."""
    if is_protected_device(name=target_udid, udid=target_udid):
        raise RuntimeError(f"Refusing to touch protected device {target_udid}")

    plat = (platform or "ios").lower()
    if plat == "android":
        adb = _resolve_android_tool("adb")
        target = serial or target_udid
        rc, _, _ = await _run_cmd(
            adb, "-s", target, "shell", "pm", "clear", bundle_id, timeout=15.0
        )
        return rc == 0

    # iOS Simulator: terminate running process, clear cfprefsd + container + Keychain + securityd cache
    await _run_cmd(
        "xcrun", "simctl", "terminate", target_udid, bundle_id, timeout=10.0
    )
    await _run_cmd(
        "xcrun",
        "simctl",
        "spawn",
        target_udid,
        "defaults",
        "delete",
        bundle_id,
        timeout=8.0,
    )
    await asyncio.to_thread(_wipe_ios_container_and_keychain_sync, target_udid, bundle_id)
    await _run_cmd(
        "xcrun",
        "simctl",
        "spawn",
        target_udid,
        "launchctl",
        "stop",
        "com.apple.securityd",
        timeout=5.0,
    )
    return True


# ─────────────── Host discovery & dictionary provisioning ops (A2) ──


async def discover_host_targets() -> list[dict[str, Any]]:
    """Discover all non-protected persistent emulators/simulators and connected physical
    iOS/Android devices on this host, along with their installed builds."""
    discovered: list[dict[str, Any]] = []

    # 1. iOS Simulators
    rc, sim_raw, _ = await _run_cmd(
        "xcrun", "simctl", "list", "devices", "available", "-j", timeout=15.0
    )
    dt_names: dict[str, str] = {}
    rt_names: dict[str, str] = {}
    rc_dt, dt_raw, _ = await _run_cmd(
        "xcrun", "simctl", "list", "devicetypes", "-j", timeout=10.0
    )
    if rc_dt == 0 and dt_raw:
        try:
            for dt in json.loads(dt_raw).get("devicetypes", []):
                if dt.get("identifier") and dt.get("name"):
                    dt_names[dt["identifier"]] = dt["name"]
        except Exception:
            pass
    rc_rt, rt_raw, _ = await _run_cmd(
        "xcrun", "simctl", "list", "runtimes", "-j", timeout=10.0
    )
    if rc_rt == 0 and rt_raw:
        try:
            for rt in json.loads(rt_raw).get("runtimes", []):
                if rt.get("identifier") and rt.get("name"):
                    rt_names[rt["identifier"]] = rt["name"]
        except Exception:
            pass

    if rc == 0 and sim_raw:
        try:
            sim_data = json.loads(sim_raw)
        except Exception:
            sim_data = {}
        for rt_id, entries in (sim_data.get("devices") or {}).items():
            if "iOS" not in rt_id:
                continue
            os_label = rt_names.get(rt_id) or (
                rt_id.replace("com.apple.CoreSimulator.SimRuntime.", "")
                .replace("iOS-", "iOS ")
                .replace("-", ".")
            )
            for item in entries:
                if not item.get("isAvailable", True):
                    continue
                udid = str(item.get("udid") or "").strip()
                name = str(item.get("name") or "").strip()
                if not udid or not name:
                    continue
                if is_protected_device(name=name, udid=udid):
                    continue
                if name.startswith(_EPHEMERAL_SIM_PREFIXES):
                    continue
                dt_id = str(item.get("deviceTypeIdentifier") or "")
                dt_label = dt_names.get(dt_id) or dt_id.rsplit(".", 1)[-1].replace("-", " ")
                state = str(item.get("state") or "Shutdown")
                apps = await asyncio.to_thread(list_ios_installed_apps_sync, udid)
                discovered.append(
                    {
                        "target_udid": udid,
                        "name": name,
                        "platform": "ios",
                        "device_kind": "emulator",
                        "device_type": dt_label,
                        "device_identifier": dt_id,
                        "os_version": os_label,
                        "os_identifier": rt_id,
                        "state": state,
                        "installed_apps": apps,
                    }
                )

    # 2. Physical iOS Devices via devicectl (if Xcode 15+ devicectl is present)
    try:
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
            tmp_json = Path(tf.name)
        try:
            rc_p, _, _ = await _run_cmd(
                "xcrun",
                "devicectl",
                "list",
                "devices",
                "--json-output",
                str(tmp_json),
                timeout=8.0,
            )
            if rc_p == 0 and tmp_json.is_file():
                pdata = json.loads(tmp_json.read_text("utf-8", errors="replace"))
                for d in (pdata.get("result") or {}).get("devices") or []:
                    props = d.get("deviceProperties") or {}
                    hw = d.get("hardwareProperties") or {}
                    conn = d.get("connectionProperties") or {}
                    if (hw.get("platform") or "") not in ("iOS", "iPadOS"):
                        continue
                    t_state = str(conn.get("tunnelState") or conn.get("pairingState") or "")
                    if t_state.lower() in ("unavailable", "unpaired"):
                        continue
                    udid = str(hw.get("udid") or d.get("identifier") or "").strip()
                    name = str(props.get("name") or hw.get("marketingName") or "iPhone").strip()
                    if not udid or is_protected_device(name=name, udid=udid):
                        continue
                    os_ver = f"iOS {props.get('osVersionNumber') or ''}".strip()
                    model_name = str(hw.get("marketingName") or hw.get("productType") or "iPhone")
                    discovered.append(
                        {
                            "target_udid": udid,
                            "name": name,
                            "platform": "ios",
                            "device_kind": "physical",
                            "device_type": model_name,
                            "device_identifier": str(hw.get("productType") or model_name),
                            "os_version": os_ver,
                            "os_identifier": os_ver,
                            "state": "Connected",
                            "installed_apps": [],
                        }
                    )
        finally:
            tmp_json.unlink(missing_ok=True)
    except Exception:
        pass

    # 3. Android Running Emulators + Physical USB/Wi-Fi Devices via adb
    adb = _resolve_android_tool("adb")
    running_avds: dict[str, str] = {}  # avd_name -> emulator-55xx serial
    try:
        rc_a, adb_out, _ = await _run_cmd(adb, "devices", "-l", timeout=6.0)
        if rc_a == 0 and adb_out:
            for line in adb_out.splitlines()[1:]:
                parts = line.split()
                if len(parts) < 2 or parts[1] != "device":
                    continue
                serial = parts[0]
                if serial.startswith("emulator-"):
                    rc_n, avd_nm, _ = await _run_cmd(
                        adb, "-s", serial, "emu", "avd", "name", timeout=4.0
                    )
                    if rc_n == 0 and avd_nm:
                        clean_avd = avd_nm.splitlines()[0].strip()
                        if clean_avd and not is_protected_device(name=clean_avd, udid=serial):
                            running_avds[clean_avd] = serial
                else:
                    if is_protected_device(name=serial, udid=serial):
                        continue
                    model_tok = next(
                        (p.split(":", 1)[1] for p in parts[2:] if p.startswith("model:")),
                        "Android Device",
                    ).replace("_", " ")
                    rc_rel, rel, _ = await _run_cmd(
                        adb,
                        "-s",
                        serial,
                        "shell",
                        "getprop",
                        "ro.build.version.release",
                        timeout=4.0,
                    )
                    os_lbl = f"Android {rel.strip()}" if rc_rel == 0 and rel.strip() else "Android"
                    apps = await list_android_installed_apps(serial)
                    discovered.append(
                        {
                            "target_udid": serial,
                            "name": f"{model_tok} ({serial[:8]})",
                            "platform": "android",
                            "device_kind": "physical",
                            "device_type": model_tok,
                            "device_identifier": model_tok,
                            "os_version": os_lbl,
                            "os_identifier": os_lbl,
                            "state": "Connected",
                            "installed_apps": apps,
                        }
                    )
    except Exception:
        pass

    # 4. Android AVDs on disk
    avd_dir = Path.home() / ".android" / "avd"
    if avd_dir.is_dir():
        for ini_file in sorted(avd_dir.glob("*.ini")):
            avd_name = ini_file.stem
            if avd_name.startswith("TA-") or is_protected_device(name=avd_name, udid=avd_name):
                continue
            cfg_file = avd_dir / f"{avd_name}.avd" / "config.ini"
            dev_name = avd_name.replace("_", " ")
            sys_img = "Android"
            os_lbl = "Android"
            if cfg_file.is_file():
                try:
                    for raw_ln in cfg_file.read_text("utf-8", errors="replace").splitlines():
                        if "=" not in raw_ln:
                            continue
                        k, v = [x.strip() for x in raw_ln.split("=", 1)]
                        if k == "hw.device.name" and v:
                            dev_name = v
                        elif k == "image.sysdir.1" and v:
                            sys_img = v.strip("/").replace("/", ";")
                            m = re.search(r"android-(\d+)", sys_img)
                            if m:
                                os_lbl = f"Android {m.group(1)}"
                except Exception:
                    pass
            serial = running_avds.get(avd_name)
            apps = await list_android_installed_apps(serial) if serial else []
            discovered.append(
                {
                    "target_udid": avd_name,
                    "name": avd_name.replace("_", " "),
                    "platform": "android",
                    "device_kind": "emulator",
                    "device_type": dev_name.replace("_", " ").title(),
                    "device_identifier": dev_name,
                    "os_version": os_lbl,
                    "os_identifier": sys_img,
                    "state": "Booted" if serial else "Shutdown",
                    "installed_apps": apps,
                }
            )

    return discovered


def _sanitize_avd_name(raw_name: str, fallback_suffix: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_name.strip()).strip("_")
    return cleaned[:60] if cleaned else f"Markov_AVD_{fallback_suffix}"


async def execute_pending_device_op(op: dict[str, Any]) -> dict[str, Any]:
    """Execute one dictionary emulator ``create`` or ``delete`` operation on this host."""
    action = str(op.get("op") or "").lower()
    platform = str(op.get("platform") or "ios").lower()
    name = str(op.get("name") or "Markov Emulator").strip()
    target_udid = str(op.get("target_udid") or "").strip() or None
    dev_id = str(op.get("device_identifier") or "").strip()
    os_id = str(op.get("os_identifier") or "").strip()
    dc_id = str(op.get("device_config_id") or "")[:8]

    if is_protected_device(name=name, udid=target_udid):
        return {
            "status": "error",
            "state_detail": "Protected QA device cannot be modified",
        }

    if action == "delete":
        if not target_udid:
            return {"status": "deleted"}
        if platform == "android":
            avdmanager = _resolve_android_tool("avdmanager")
            await _run_cmd(
                avdmanager,
                "delete",
                "avd",
                "-n",
                target_udid,
                timeout=20.0,
                env={"ANDROID_HOME": ANDROID_SDK, "ANDROID_SDK_ROOT": ANDROID_SDK},
            )
        else:
            await _run_cmd("xcrun", "simctl", "shutdown", target_udid, timeout=10.0)
            await _run_cmd("xcrun", "simctl", "delete", target_udid, timeout=15.0)
        return {"status": "deleted"}

    # action == "create"
    if platform == "android":
        avd_name = _sanitize_avd_name(name, dc_id)
        if is_protected_device(name=avd_name):
            return {"status": "error", "state_detail": "Protected AVD name"}
        avdmanager = _resolve_android_tool("avdmanager")
        rc, _, err = await _run_cmd(
            avdmanager,
            "create",
            "avd",
            "-n",
            avd_name,
            "-k",
            os_id,
            "-d",
            dev_id,
            "--force",
            timeout=60.0,
            env={"ANDROID_HOME": ANDROID_SDK, "ANDROID_SDK_ROOT": ANDROID_SDK},
        )
        if rc != 0:
            return {"status": "error", "state_detail": err[:300] or "avdmanager create failed"}
        return {
            "status": "ready",
            "target_udid": avd_name,
            "state_detail": "Shutdown",
            "installed_apps": [],
        }

    rc, udid_out, err = await _run_cmd(
        "xcrun", "simctl", "create", name, dev_id, os_id, timeout=30.0
    )
    if rc != 0 or not udid_out:
        return {"status": "error", "state_detail": err[:300] or "simctl create failed"}
    new_udid = udid_out.splitlines()[-1].strip()
    return {
        "status": "ready",
        "target_udid": new_udid,
        "state_detail": "Shutdown",
        "installed_apps": [],
    }
