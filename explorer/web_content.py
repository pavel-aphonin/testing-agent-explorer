"""Web content the accessibility tree leaves out (PER-898).

What a WKWebView shows lives in a separate WebContent process, and
``axe describe-ui`` lists only the empty scroll view around it: Ionic
Conference gave 18 nodes for a screen with a button, a title and a
paragraph. A point query (``describe-ui --point``) does reach into the web
page, so the empty area is probed with a grid of them and what they find is
put back into the tree as children of that scroll view.

A point query takes about 0.25 s with AXe 2; sixteen run in parallel.
Points that fall inside an element already found are skipped; see grid for
the layout.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable

from explorer import timing

# A scroll view at least this share of the screen with nothing in it but
# its scroll bars is taken for a web page.
MIN_AREA_SHARE = 0.15
# Probe layout. Web pages are mostly full-width rows, so the page is read
# down one column at the left with a short step, plus a row across the top
# and the bottom (bars: «Filter», tabs) and a sparse column at the right
# (two cards side by side). On Ionic's schedule this found 29 of the 30
# elements a 50×40 grid finds (the miss: an unlabelled button), with 37
# queries in 1.6 s; the old 100×80 grid took 44 queries and 2.5 s and lost
# 6 session titles — the very items to tap.
LEFT_X = 100
RIGHT_X = 300
COLUMN_STEP_Y = 30
RIGHT_STEP_Y = 60
BAR_STEP_X = 60
BAR_BAND = 50   # the top and bottom bands read across
GRID_MARGIN = 16
PARALLEL_PROBES = 16
# The status bar: probes there hit SpringBoard's clock, signal and battery
# (testbed run 22 tapped «01:54», «Cellular», «100% battery power»).
STATUS_BAR_PT = 54

# Point queries also hit the native frame around the page: its scroll bars
# and empty containers carry no action or text.
_SKIP_TYPES = frozenset({"Slider", "ScrollArea", "Group", "Application", "Window"})
_SCROLL_BAR_TYPES = frozenset({"Slider"})

Probe = Callable[[int, int], Awaitable["dict | None"]]

# A page read stays valid until the next input or this many seconds. The
# testbed's web screen was scanned 9 times in 42 steps (404 point queries):
# every capture, every settle re-check, every scroll lookup read it again.
# A read is reused only once two scans in a row agree: the first scan of a
# page still loading found 1 of its 2 elements (testbed run 27), and reusing
# it would make the next read «agree» with a half-loaded page.
CACHE_SECONDS = 10.0
_cache: dict[tuple, tuple[float, list[dict], bool]] = {}
# Scans keyed by page content (see fill_hollow_areas): valid across inputs.
PAGE_CACHE_SECONDS = 120.0
_page_cache: dict[tuple, tuple[float, list[dict]]] = {}


def parse_agent_snapshot_with_key(stdout: str) -> tuple[tuple, list[str] | None] | None:
    """((screenHash, len(rows), head_rows), expected_labels_or_None) from
    ``axe describe-ui --agent --web`` output.

    Even when the agent snapshot is truncated (long Wikipedia/NetNewsWire
    articles) or has an unlabelled web icon button (Ionic schedule), its
    ``screenHash`` + row prefix uniquely identifies the page for ``_page_cache``
    while ``expected=None`` tells ``scan`` to probe the full grid once on the
    first visit so nothing is missed.
    """
    import json

    try:
        data = json.loads(stdout)
    except (json.JSONDecodeError, TypeError):
        return None
    cap = ((data if isinstance(data, dict) else {}).get("data") or {})
    cap = cap.get("capture") if isinstance(cap, dict) else None
    if not isinstance(cap, dict):
        return None
    rows = cap.get("rows") or cap.get("targets")
    if not isinstance(rows, list):
        return None
    screen_hash = str(cap.get("screenHash") or "")
    complete = not bool(cap.get("truncated"))
    labels: list[str] = []
    w_rows: list[str] = []
    for row in rows:
        row_s = str(row)
        parts = row_s.split("|")
        if parts and parts[0].startswith("w") and len(parts) >= 4:
            w_rows.append(row_s)
            if not parts[3].strip():
                complete = False
            else:
                labels.append(parts[3])
    if not complete and not screen_hash:
        return None
    page_key = (
        screen_hash,
        len(rows),
        tuple(str(r) for r in rows[:32]),
        tuple(w_rows) if complete and w_rows else (),
    )
    return page_key, (labels if complete else None)


def parse_agent_snapshot(stdout: str) -> tuple[str, list[str]] | None:
    """(screen hash, web control labels) from ``axe describe-ui --agent --web``
    output; None when incomplete or unreadable."""
    parsed = parse_agent_snapshot_with_key(stdout)
    if parsed is None or parsed[1] is None:
        return None
    return str(parsed[0][0]), parsed[1]


def forget(udid: str = "") -> None:
    """Something was tapped, typed or swiped: pages may have changed."""
    if not udid:
        _cache.clear()
        return
    stale = [k for k in _cache if len(k) == 5 and k[0] == udid]
    for k in stale:
        _cache.pop(k, None)


def _frame(node: dict) -> dict:
    return node.get("frame") or {}


def _has_content(node: dict) -> bool:
    """Anything labelled or a control below ``node``, scroll bars aside."""
    for child in node.get("children", []):
        if not isinstance(child, dict) or child.get("type") in _SCROLL_BAR_TYPES:
            continue
        if child.get("AXLabel") or child.get("AXValue") or child.get("type") not in ("Group", "ScrollArea", ""):
            return True
        if _has_content(child):
            return True
    return False


_MODAL_CONTROL_TYPES = frozenset({
    "Button", "TextField", "SecureTextField", "Switch", "CheckBox", "Link",
})
_KEYBOARD_IDS = frozenset({"SystemInputAssistantView", "inputView", "UIKeyboardLayoutStar Preview"})


def _iter_desc(node: dict):
    for ch in node.get("children", []):
        if isinstance(ch, dict):
            yield ch
            yield from _iter_desc(ch)


def _is_kb_window(node: dict) -> bool:
    if node.get("AXUniqueId") in _KEYBOARD_IDS:
        return True
    return any(d.get("AXUniqueId") in _KEYBOARD_IDS for d in _iter_desc(node))


def hollow_areas(roots: list, width: float, height: float) -> list[dict]:
    """Scroll views covering a fair part of the screen with no content."""
    found: list[dict] = []

    def _collect_native_content_rects(node: dict, skip_node: dict, acc: list[dict]) -> None:
        if node is skip_node:
            return
        ntype = node.get("type") or ""
        if ntype not in _SKIP_TYPES and (
            ntype in _MODAL_CONTROL_TYPES
            or (node.get("AXLabel") or "").strip()
            or (node.get("AXValue") or "").strip()
        ):
            fr = _frame(node)
            if fr.get("width", 0) > 0 and fr.get("height", 0) > 0:
                acc.append(fr)
        for ch in node.get("children", []):
            if isinstance(ch, dict):
                _collect_native_content_rects(ch, skip_node, acc)

    def _covered_by_native_siblings(scroll_node: dict, scope_root: dict) -> bool:
        """True when >= 4 native controls/labels already sit inside scroll_node's interior
        (e.g. a native PIN keypad or overlay rendered over a background ScrollArea)."""
        sfr = _frame(scroll_node)
        sx0 = sfr.get("x", 0) + 8
        sy0 = max(STATUS_BAR_PT, sfr.get("y", 0) + 8)
        sx1 = sfr.get("x", 0) + sfr.get("width", 0) - 8
        sy1 = sfr.get("y", 0) + sfr.get("height", 0) - 8
        if sx1 <= sx0 or sy1 <= sy0:
            return False
        rects: list[dict] = []
        _collect_native_content_rects(scope_root, scroll_node, rects)
        inside = 0
        for r in rects:
            cx = r.get("x", 0) + r.get("width", 0) * 0.5
            cy = r.get("y", 0) + r.get("height", 0) * 0.5
            if sx0 <= cx <= sx1 and sy0 <= cy <= sy1:
                inside += 1
                if inside >= 4:
                    return True
        return False

    def walk(node: dict, scope_root: dict) -> None:
        frame = _frame(node)
        area = max(0.0, frame.get("width", 0)) * max(0.0, frame.get("height", 0))
        if (
            node.get("type") == "ScrollArea"
            and area >= MIN_AREA_SHARE * width * height
            and not _has_content(node)
            and not _covered_by_native_siblings(node, scope_root)
        ):
            found.append(node)
            return
        for child in node.get("children", []):
            if isinstance(child, dict):
                walk(child, scope_root)

    for root in roots:
        # SpringBoard (home screen, system alerts) has a blank root label;
        # outside the app there is no page of the app's to read.
        if not (isinstance(root, dict) and (root.get("AXLabel") or "").strip()):
            continue
        if root.get("type") == "Application":
            children = [c for c in root.get("children", []) if isinstance(c, dict) and not _is_kb_window(c)]
            with_controls = [
                i for i, c in enumerate(children)
                if any(d.get("type") in _MODAL_CONTROL_TYPES for d in _iter_desc(c))
            ]
            covered = set(with_controls[:-1])
            for i, c in enumerate(children):
                if i not in covered:
                    walk(c, c)
        else:
            walk(root, root)
    return found


def grid(frame: dict, width: float, height: float) -> list[tuple[int, int]]:
    """Probe points inside ``frame`` clipped to the screen, in the order they
    are probed: top bar, left column, bottom bar, right column. Later points
    falling inside elements found earlier are skipped (see scan)."""
    left = max(0.0, frame.get("x", 0)) + GRID_MARGIN
    top = max(STATUS_BAR_PT, frame.get("y", 0)) + GRID_MARGIN / 2
    right = min(width, frame.get("x", 0) + frame.get("width", 0)) - GRID_MARGIN
    bottom = min(height, frame.get("y", 0) + frame.get("height", 0)) - GRID_MARGIN / 2
    if right < left or bottom < top:
        return []

    def across(y: float) -> list[tuple[int, int]]:
        return [(int(x), int(y)) for x in _steps(left, right, BAR_STEP_X)]

    def down(x: float, step: float, start: float, stop: float) -> list[tuple[int, int]]:
        x = min(max(x, left), right)
        return [(int(x), int(y)) for y in _steps(start, stop, step)]

    body_top = min(top + BAR_BAND, bottom)
    body_bottom = max(bottom - BAR_BAND, body_top)
    points = across(top + BAR_BAND / 2)
    points += down(frame.get("x", 0) + LEFT_X, COLUMN_STEP_Y, body_top, body_bottom)
    if body_bottom > body_top:
        points += across(bottom - BAR_BAND / 2)
    points += down(frame.get("x", 0) + RIGHT_X, RIGHT_STEP_Y, body_top, body_bottom)
    return points


def _steps(start: float, stop: float, step: float) -> list[float]:
    values = []
    value = start
    while value <= stop:
        values.append(value)
        value += step
    return values


def _inside(point: tuple[int, int], frame: dict) -> bool:
    x, y = point
    return (
        frame.get("x", 0) <= x <= frame.get("x", 0) + frame.get("width", 0)
        and frame.get("y", 0) <= y <= frame.get("y", 0) + frame.get("height", 0)
    )


def _as_node(hit: dict) -> dict:
    """A probe result as a tree node. Web text often has its words in the
    value, not the label."""
    label = hit.get("AXLabel") or ""
    if not label and hit.get("type") == "StaticText":
        label = hit.get("AXValue") or ""
    return {
        "type": hit.get("type", ""),
        "AXLabel": label,
        "AXValue": hit.get("AXValue", ""),
        "AXUniqueId": hit.get("AXUniqueId") or "",
        "frame": _frame(hit),
        "enabled": hit.get("enabled", True),
        "children": [],
        "web": True,  # found by a point query, not in the full tree
    }


def _labels_found(found: list[dict], expected: list[str]) -> bool:
    seen = {(n.get("AXLabel") or "").strip() for n in found} | {
        (n.get("AXValue") or "").strip() for n in found
    }
    return all(lbl.strip() in seen for lbl in expected if lbl.strip())


async def scan(
    area: dict, probe: Probe, width: float, height: float, expected: list[str] | None = None,
) -> list[dict]:
    """Elements a grid of point queries finds inside ``area``.

    ``expected``: labels of the page's controls as AXe's agent snapshot lists
    them (one 0.35 s call). Probing stops once every one of them is found,
    after the first batch at least (it covers the top of the page: titles,
    error banners). ``None``: unknown, the whole grid is probed.
    """
    found: list[dict] = []
    seen: set[tuple] = set()
    pending = grid(_frame(area), width, height)
    first_batch = True
    while pending:
        # When AXe's agent snapshot lists only 1-2 web controls (e.g. a top link),
        # probe the top band + upper left column (10 points) first instead of 16
        # subprocesses at once; if not all found, continue at full 16-wide width.
        width_now = (
            min(10, PARALLEL_PROBES)
            if first_batch and expected is not None and 0 < len(expected) <= 2
            else PARALLEL_PROBES
        )
        first_batch = False
        batch, pending = pending[:width_now], pending[width_now:]
        hits = await asyncio.gather(*(probe(x, y) for x, y in batch))
        for hit in hits:
            if not hit or hit.get("type") in _SKIP_TYPES:
                continue
            frame = _frame(hit)
            if frame.get("y", 0) + frame.get("height", 0) <= STATUS_BAR_PT:
                continue
            key = (hit.get("type"), hit.get("AXLabel"), *(round(frame.get(k, 0)) for k in ("x", "y", "width", "height")))
            if key in seen:
                continue
            seen.add(key)
            found.append(_as_node(hit))
        if expected is not None and _labels_found(found, expected):
            break
        pending = [p for p in pending if not any(_inside(p, n["frame"]) for n in found)]
    found.sort(key=lambda n: (_frame(n).get("y", 0), _frame(n).get("x", 0)))
    return found


async def fill_hollow_areas(
    roots: list, probe: Probe, width: float, height: float,
    expected: list[str] | None = None, page_key: tuple | None = None,
    udid: str = "",
) -> int:
    """Put what the probes find into each hollow scroll view; returns the
    number of elements added.

    ``page_key`` identifies the page content (AXe's screen hash plus the web
    control labels): a scan made for the same key is reused as is, with no
    second confirming scan and across inputs that did not change the page
    (testbed run-traps-9: the same web screen scanned 2-4 times per step).
    """
    added = 0
    for area in hollow_areas(roots, width, height):
        rect_key = tuple(round(_frame(area).get(k, 0)) for k in ("x", "y", "width", "height"))
        cache_key = (udid, *rect_key) if udid else rect_key
        if page_key is not None:
            w_only_key = (
                (("w_rows", page_key[3]), rect_key)
                if isinstance(page_key, tuple) and len(page_key) >= 4 and page_key[3]
                else None
            )
            hit = _page_cache.get((page_key, rect_key)) or (
                _page_cache.get(w_only_key) if w_only_key is not None else None
            )
            if hit is not None and time.monotonic() - hit[0] < PAGE_CACHE_SECONDS:
                elements = [dict(e, children=[]) for e in hit[1]]
                area.setdefault("children", []).extend(elements)
                added += len(elements)
                continue
        cached = _cache.get(cache_key)
        fresh = cached is not None and time.monotonic() - cached[0] < CACHE_SECONDS
        if page_key is None and fresh and cached[2]:
            elements = cached[1]
        else:
            started = time.monotonic()
            elements = await scan(area, probe, width, height, expected)
            # Point queries run in parallel: their summed time overstates
            # what a scan costs; this is the wall time.
            timing.record("web scan (wall)", time.monotonic() - started)
            # An empty read may be a page still loading: read it again.
            if elements:
                confirmed = fresh and cached[1] == elements
                _cache[cache_key] = (time.monotonic(), elements, confirmed)
                if page_key is not None and (expected is None or _labels_found(elements, expected)):
                    now_ts = time.monotonic()
                    _page_cache[(page_key, rect_key)] = (now_ts, elements)
                    if isinstance(page_key, tuple) and len(page_key) >= 4 and page_key[3]:
                        _page_cache[(("w_rows", page_key[3]), rect_key)] = (now_ts, elements)
        area.setdefault("children", []).extend(elements)
        added += len(elements)
    return added
