"""Element classification: convert raw accessibility elements to typed snapshots."""

import re
from dataclasses import dataclass

from explorer.models import ElementKind, ElementSnapshot, ScreenNode
from explorer.screen_defects import detect_defects
from explorer.screen_id import (
    KEYBOARD_TYPES, SKIP_TYPES, compute_screen_id, native_fingerprint, normalize_label,
)

# Mapping from iOS accessibility types to ElementKind
IOS_TYPE_MAP: dict[str, ElementKind] = {
    "Button": ElementKind.BUTTON,
    "TextField": ElementKind.TEXT_FIELD,
    "SecureTextField": ElementKind.TEXT_FIELD,
    "SearchField": ElementKind.TEXT_FIELD,
    "TextArea": ElementKind.TEXT_FIELD,
    "Switch": ElementKind.SWITCH,
    "Toggle": ElementKind.SWITCH,
    # iOS 27: SwiftUI Toggle / UISwitch come as CheckBox (subrole AXSwitch).
    # Unmapped, the testbed's notification toggle was never tapped.
    "CheckBox": ElementKind.SWITCH,
    "StaticText": ElementKind.LABEL,
    "Heading": ElementKind.LABEL,
    "Image": ElementKind.IMAGE,
    "Link": ElementKind.LINK,
    "Cell": ElementKind.BUTTON,  # table/collection cells are tappable
    "Tab": ElementKind.BUTTON,
    # iOS 27 tab bar items (sample app: «Главный / Платежи / Выгода /
    # История / Чаты»). Unmapped, the whole bottom menu was invisible.
    "RadioButton": ElementKind.BUTTON,
    "GenericElement": ElementKind.BUTTON,  # RN TouchableOpacity without accessibilityRole
}

# Kinds that represent interactive elements
INTERACTIVE_KINDS = {
    ElementKind.BUTTON,
    ElementKind.TEXT_FIELD,
    ElementKind.SWITCH,
    ElementKind.LINK,
}

# Element types to skip entirely (containers, non-interactive)
SKIP_TYPES = {
    "Application",
    "Window",
    "Group",
    "ScrollView",
    "Table",
    "CollectionView",
    "NavigationBar",
    "TabBar",
    "Toolbar",
    "StatusBar",
    "Other",
}


def classify_element(raw: dict) -> ElementSnapshot:
    """Convert a raw accessibility element dict to an ElementSnapshot."""
    el_type = raw.get("type", "")
    kind = IOS_TYPE_MAP.get(el_type, ElementKind.OTHER)

    label = raw.get("label") or None
    value = raw.get("value") or None
    frame = raw.get("frame") or None
    bounds = raw.get("bounds") or None
    enabled = raw.get("enabled", True)
    raw_test_id = raw.get("test_id") or None

    # SDUI / UIKit hygiene: GenericElement is only an interactive RN button
    # when it carries a meaningful label or explicit developer test_id and
    # non-trivial hit area, and is not a passive multi-word status indicator.
    if el_type == "GenericElement":
        lbl_str = (label or "").strip()
        val_str = str(value or "").strip()
        if not lbl_str and not raw_test_id:
            kind = ElementKind.OTHER
        elif isinstance(frame, dict) and (
            (frame.get("width", 99) or 0) <= 4 or (frame.get("height", 99) or 0) <= 4
        ):
            kind = ElementKind.OTHER
        elif val_str and val_str not in ("0", "1", lbl_str) and len(val_str.split()) >= 2:
            kind = ElementKind.LABEL

    # AXe provides test_id directly; other sources may have it in label
    test_id = raw_test_id
    if not test_id and label and not label.startswith(" "):
        test_id = label

    return ElementSnapshot(
        kind=kind,
        element_type=el_type,
        label=label,
        value=value,
        test_id=test_id,
        enabled=enabled,
        frame=frame,
        bounds_str=bounds,
    )


# Tab bar items; RadioButton is how iOS 27 reports them.
TAB_BAR_TYPES = frozenset({"RadioButton", "Tab"})

# Pushed screens show a back button; see _name_from_content.
_BACK_IDS = {"BackButton", "backButton"}
_BACK_LABELS = {"Назад", "Back"}
_TITLE_TOP_Y, _TITLE_BOTTOM_Y = 50, 320
_TITLE_MAX_LEN = 40


# Action overlap above which two nodes can be one screen (see is_variant).
VARIANT_JACCARD = 0.85
# Below this many actions a card more or less is a different screen.
MIN_VARIANT_ACTIONS = 5
# Fewer actions are one screen only when all of them agree (is_same_family).
MIN_SAME_ACTIONS = 3
# Top navigation bar and bottom toolbar bands (points) for template chrome.
CHROME_TOP_Y = 120
CHROME_BOTTOM_MIN_Y, CHROME_BOTTOM_MAX_Y = 780, 860
MIN_TEMPLATE_CHROME = 5
TEMPLATE_CHROME_JACCARD = 0.8


def is_back_button(element: ElementSnapshot) -> bool:
    return element.test_id in _BACK_IDS or (element.label or "").strip() in _BACK_LABELS


def is_nav_back(element: ElementSnapshot) -> bool:
    """Back or top-left breadcrumb («Home», «Wikipedia, return to Saved»)
    whose caption names the caller screen rather than this template."""
    if is_back_button(element):
        return True
    f = element.frame or {}
    if (
        0 <= f.get("y", 999) < 110 and f.get("x", 999) < 90
        and element.element_type in ("Button", "GenericElement")
    ):
        return True
    return "return to " in (element.label or "").lower()


def is_chrome_element(element: ElementSnapshot) -> bool:
    """A button in the top navigation bar or bottom toolbar (tab bar aside)."""
    if element.element_type in TAB_BAR_TYPES or element.element_type == "Link":
        return False
    f = element.frame or {}
    y = f.get("y", -1)
    return (0 <= y < CHROME_TOP_Y) or (CHROME_BOTTOM_MIN_Y <= y <= CHROME_BOTTOM_MAX_Y and f.get("height", 0) < 60)


def _chrome_buttons(node: ScreenNode) -> set[str]:
    """Fixed toolbar/navbar buttons of a pushed detail template."""
    out: set[str] = set()
    for s in node.interactive_elements:
        if s.element_type != "Button" or not (s.label or "").strip() or is_nav_back(s):
            continue
        if is_chrome_element(s):
            lbl = s.label.strip()
            out.add("Save for later" if "unsave" in lbl.lower() else normalize_label(lbl))
    return out


def collection_group(element: ElementSnapshot) -> tuple[str, int] | None:
    """Equivalence group for homogeneous body items (links, rows, cards, pins).
    None for chrome controls, tabs, back buttons, switches and text fields."""
    if element.element_type == "Link":
        return ("Link", 0)
    if (
        element.element_type not in ("Button", "Cell")
        or element.element_type in TAB_BAR_TYPES
        or is_nav_back(element)
        or is_chrome_element(element)
    ):
        return None
    h = (element.frame or {}).get("height", 0)
    return (element.element_type, round(h / 16))


def _without_back(node: ScreenNode) -> set[tuple[str, str]]:
    return {
        action_key(s) for s in node.interactive_elements
        if s.element_type not in TAB_BAR_TYPES and (s.label or "").strip() and not is_back_button(s)
    }


def _has_back(node: ScreenNode) -> bool:
    return any(is_back_button(s) for s in node.interactive_elements)


def _title(node: ScreenNode) -> str | None:
    return next((s.label for s in node.elements if s.element_type == "Heading" and s.label), None)


def action_key(element: ElementSnapshot) -> tuple[str, str]:
    return element.element_type, normalize_label(element.label or "")


def _content_actions(node: ScreenNode) -> set[tuple[str, str]]:
    """The screen's own labelled actions; the tab bar is on every screen."""
    return {
        action_key(s) for s in node.interactive_elements
        if s.element_type not in TAB_BAR_TYPES and (s.label or "").strip()
    }


# Fields whose presence is structure, not content.
_INPUT_TYPES = frozenset({"TextField", "SecureTextField", "TextArea", "SearchField"})
# A tab bar this big is a fixed frame of the app, not a segmented control.
MIN_FAMILY_TABS = 3
# Overlap of two same-named screens without a tab bar.
FAMILY_JACCARD = 0.5


def _tab_bar(node: ScreenNode) -> frozenset[tuple[str, str]]:
    return frozenset(
        action_key(s) for s in node.interactive_elements
        if s.element_type in TAB_BAR_TYPES and (s.label or "").strip()
    )


def _selected_tabs(node: ScreenNode) -> frozenset[str]:
    return frozenset(
        normalize_label(s.label or "") for s in node.elements
        if s.element_type in TAB_BAR_TYPES and s.value == "1"
    )


def _has_input(node: ScreenNode) -> bool:
    return any(s.element_type in _INPUT_TYPES for s in node.interactive_elements)


_COUNTED_NOUN_RE = re.compile(r"#\s+(\w+?)s\b")


def _name_key(name: str) -> str:
    """A name with its counts and their plural left out: «1 tab» and
    «2 tabs» are one sheet (Wikipedia run 13: 5 refused replays)."""
    return _COUNTED_NOUN_RE.sub(r"# \1", normalize_label(name))


@dataclass(frozen=True, slots=True)
class _NodeSig:
    name_key: str
    title: str | None
    tabs: frozenset[tuple[str, str]]
    selected_tabs: frozenset[str]
    has_back: bool
    has_nav_back: bool
    has_input: bool
    content: frozenset[tuple[str, str]]
    without_back: frozenset[tuple[str, str]]
    chrome: frozenset[str]


_SIG_CACHE_LIMIT = 8192
_sig_cache: dict[int, tuple] = {}


def _sig(node: ScreenNode) -> _NodeSig:
    """Cached structural sets of ``node`` (invalidated if elements/fields mutate)."""
    key = id(node)
    entry = _sig_cache.get(key)
    ni, ne = len(node.interactive_elements), len(node.elements)
    if (
        entry is not None
        and entry[0] is node
        and entry[1] == ni
        and entry[2] == ne
        and entry[3] == node.name
        and entry[4] == node.app_label
        and entry[5] == node.is_modal
    ):
        return entry[6]
    sig = _NodeSig(
        name_key=_name_key(node.name) if node.name else "",
        title=_title(node),
        tabs=_tab_bar(node),
        selected_tabs=_selected_tabs(node),
        has_back=_has_back(node),
        has_nav_back=any(is_nav_back(s) for s in node.interactive_elements),
        has_input=_has_input(node),
        content=frozenset(_content_actions(node)),
        without_back=frozenset(_without_back(node)),
        chrome=frozenset(_chrome_buttons(node)),
    )
    if len(_sig_cache) >= _SIG_CACHE_LIMIT:
        _sig_cache.pop(next(iter(_sig_cache)))
    _sig_cache[key] = (node, ni, ne, node.name, node.app_label, node.is_modal, sig)
    return sig


def _same_tab_root(a: ScreenNode, b: ScreenNode, sa: _NodeSig | None = None, sb: _NodeSig | None = None) -> bool:
    """Two reads of one tab's root: the same tab bar with the same tab
    selected, no back button, no sheet, an input on both or neither. Its
    name may come from content (Wikipedia run 14: the Search tab read as
    «Today» after a heading of its history list; 4 replays refused)."""
    sa = sa or _sig(a)
    sb = sb or _sig(b)
    return (
        len(sa.tabs) >= MIN_FAMILY_TABS and sa.tabs == sb.tabs
        and bool(sa.selected_tabs) and sa.selected_tabs == sb.selected_tabs
        and not a.is_modal and not b.is_modal
        and not sa.has_back and not sb.has_back
        and sa.has_input == sb.has_input
    )


def is_same_family(a: ScreenNode, b: ScreenNode) -> bool:
    """Two states of one live screen (a feed, a map, a search page)."""
    sa, sb = _sig(a), _sig(b)
    if _same_tab_root(a, b, sa, sb):
        return True
    if not a.name or a.name == a.app_label or sa.name_key != sb.name_key:
        return False
    if a.is_modal != b.is_modal or sa.has_back != sb.has_back or sa.has_input != sb.has_input:
        return False
    if len(sa.tabs) >= MIN_FAMILY_TABS:
        return sa.tabs == sb.tabs and sa.selected_tabs == sb.selected_tabs
    ka, kb = sa.content, sb.content
    if a.name != b.name and len(ka & kb) >= MIN_SAME_ACTIONS and len(ka & kb) / len(ka | kb) >= FAMILY_JACCARD:
        return True
    if len(ka) >= MIN_SAME_ACTIONS and ka == kb:
        return True
    if min(len(ka), len(kb)) < MIN_VARIANT_ACTIONS:
        return False
    return len(ka & kb) / len(ka | kb) >= FAMILY_JACCARD


def is_same_template(a: ScreenNode, b: ScreenNode) -> bool:
    """Two instances of one pushed detail template (articles, talk pages,
    product cards)."""
    sa, sb = _sig(a), _sig(b)
    if a.is_modal != b.is_modal or sa.has_input != sb.has_input:
        return False
    if sa.tabs or sb.tabs or not sa.has_nav_back or not sb.has_nav_back:
        return False
    ca, cb = sa.chrome, sb.chrome
    if min(len(ca), len(cb)) >= MIN_TEMPLATE_CHROME and len(ca & cb) / len(ca | cb) >= TEMPLATE_CHROME_JACCARD:
        return True
    if (
        a.name and a.name != a.app_label and sa.name_key == sb.name_key
        and len(ca) >= MIN_SAME_ACTIONS and ca == cb
    ):
        return True
    return False


def is_variant(a: ScreenNode, b: ScreenNode) -> bool:
    """Two fingerprints of one screen: a card more, a banner, a title that
    collapsed on scroll, an error with a «reload» button, or another data
    instance of the same detail template."""
    if is_same_family(a, b) or is_same_template(a, b):
        return True
    sa, sb = _sig(a), _sig(b)
    ka, kb = sa.content, sb.content
    if min(len(ka), len(kb)) < MIN_VARIANT_ACTIONS:
        return False
    if sa.has_back != sb.has_back:
        return a.is_modal == b.is_modal and sa.without_back == sb.without_back
    if sa.title and sb.title and sa.title != sb.title:
        return False
    return len(ka & kb) / len(ka | kb) >= VARIANT_JACCARD


def _name_from_content(snapshots: list[ElementSnapshot]) -> str | None:
    """A readable name for a screen with no Heading.

    Without one, sample app named 24 of 66 screens after the app («Деньги»).
    A pushed screen (it has a back button) is named by the first text below
    the navigation bar, skipping amounts, dates and button captions. A root
    screen is named by its selected tab, the topmost one when a segmented
    control sits above the tab bar.
    """
    has_back = any(
        s.test_id in _BACK_IDS or (s.label or "").strip() in _BACK_LABELS for s in snapshots
    )
    if has_back:
        controls = {s.label for s in snapshots if s.element_type == "Button"}
        texts = [
            s for s in snapshots
            if s.element_type in ("StaticText", "GenericElement") and s.label and s.frame
            and _TITLE_TOP_Y <= s.frame.get("y", 0) <= _TITLE_BOTTOM_Y
            and s.label not in controls
            and len(s.label) <= _TITLE_MAX_LEN
            and not any(ch.isdigit() for ch in s.label)
        ]
        if texts:
            return min(texts, key=lambda s: s.frame.get("y", 0)).label
    selected = [
        s for s in snapshots
        if s.element_type == "RadioButton" and s.value == "1" and s.label and s.frame
    ]
    if selected:
        return min(selected, key=lambda s: s.frame.get("y", 0)).label
    return None


def analyze_screen(
    elements: list[dict],
    screenshot_b64: str | None = None,
) -> ScreenNode:
    """
    Analyze raw accessibility elements into a ScreenNode.

    Filters keyboard elements, classifies types, separates interactive elements.
    """
    # Filter out keyboard and skip types
    filtered = [
        el for el in elements
        if el.get("type", "") not in KEYBOARD_TYPES
        and el.get("type", "") not in SKIP_TYPES
    ]

    all_snapshots = [classify_element(el) for el in filtered]
    _PLACEHOLDER_LABELS = frozenset({
        "",
        "введите значение",
        "введите текст",
        "enter value",
        "enter text",
        "value",
        "значение",
    })
    last_caption = ""
    for snap in all_snapshots:
        if snap.element_type in ("StaticText", "Heading") and snap.label:
            cap = snap.label.strip()
            if cap.lower() not in ("optional", "необязательно") and len(cap) <= 60:
                last_caption = cap
        elif snap.kind == ElementKind.TEXT_FIELD:
            cur_lbl = (snap.label or "").strip().lower()
            if cur_lbl in _PLACEHOLDER_LABELS and last_caption:
                snap.label = last_caption
    # Controls covered by a modal stay in the screen (and its fingerprint)
    # but are not actions — see axe_client._obscured_children.
    has_native_controls = any(
        s.element_type in (
            "Button", "RadioButton", "Tab", "Cell",
            "TextField", "SecureTextField", "SearchField",
            "Switch", "CheckBox", "Link",
        )
        and s.enabled
        and not el.get("obscured")
        for s, el in zip(all_snapshots, filtered)
    )
    # Collect multi-part card Group labels (e.g. SDUI banner «Получите до 14%, Самая высокая ставка уже ждёт»)
    # so we keep at most the first tappable sub-element of each composite card instead of tapping every
    # passive subtitle line inside the same card.
    composite_group_parts: set[str] = set()
    for raw_el in elements:
        if raw_el.get("type") == "Group" and not raw_el.get("obscured"):
            glbl = (raw_el.get("label") or "").strip()
            if "," in glbl:
                parts = [p.strip() for p in glbl.split(",") if p.strip()]
                if len(parts) >= 2:
                    # Keep parts[0] tappable if needed; mark trailing subtitle parts as redundant copy
                    for sub_part in parts[1:]:
                        composite_group_parts.add(sub_part)

    interactive: list[ElementSnapshot] = []
    seen_interactive_keys: set[tuple] = set()
    for s, el in zip(all_snapshots, filtered):
        if s.kind not in INTERACTIVE_KINDS or not s.enabled or el.get("obscured"):
            continue
        sfr = s.frame or {}
        if (
            isinstance(s.frame, dict)
            and "width" in s.frame
            and "height" in s.frame
            and (float(sfr.get("width") or 0) <= 0 or float(sfr.get("height") or 0) <= 0)
        ):
            # Unmounted / mid-transition zero-area control ({x:0, y:0, width:0, height:0}):
            # never expose as a tappable action at (0, 0).
            continue
        if s.element_type == "GenericElement" and has_native_controls and not el.get("test_id"):
            slbl = (s.label or "").strip()
            sw = float(sfr.get("width", 0) or 0)
            sh = float(sfr.get("height", 0) or 0)
            # Filter passive single-line full-width SDUI captions and trailing card subtitle lines
            if (0 < sh <= 22 and sw >= 220) or slbl in composite_group_parts:
                continue
        dedup_key = (
            s.kind,
            (s.label or "").strip(),
            (s.test_id or "").strip(),
            round(float(sfr.get("x", 0) or 0)),
            round(float(sfr.get("y", 0) or 0)),
            round(float(sfr.get("width", 0) or 0)),
            round(float(sfr.get("height", 0) or 0)),
        )
        if dedup_key in seen_interactive_keys:
            continue
        seen_interactive_keys.add(dedup_key)
        interactive.append(s)

    screen_id = compute_screen_id(elements)

    # Try to extract app label from Application element
    app_label = None
    for el in elements:
        if el.get("type") == "Application":
            app_label = el.get("label")
            break

    # Auto-generate name: prefer Heading (usually the screen title), then app label
    name = ""
    for s in all_snapshots:
        if s.element_type == "Heading" and s.label:
            name = s.label
            break
    if not name:
        # Look for a StaticText right after NavigationBar in raw elements
        for i, el in enumerate(elements):
            if el.get("type") == "NavigationBar" and i + 1 < len(elements):
                next_el = elements[i + 1]
                if next_el.get("type") == "StaticText" and next_el.get("label"):
                    name = next_el["label"]
                    break
    if not name:
        name = _name_from_content(all_snapshots) or ""
    if not name:
        # Fallback chain: app label → bundle-id-derived → generic.
        # We never want a raw hex hash to leak into the UI as the screen
        # name (Pavel's feedback: "Обнаружил «4f53cda1»" is unreadable).
        name = app_label or "Главный экран"

    # Improve naming for popup/alert screens:
    # If we have few interactive elements (1-3) and the name is just the
    # app label, this is likely a popup/alert. Use button labels to make
    # the name more descriptive: "TestApp" → "Диалог: OK" or
    # "Диалог: Удалить / Отмена"
    if name == app_label and 0 < len(interactive) <= 3:
        btn_labels = [s.label for s in interactive if s.label]
        if btn_labels:
            name = f"Диалог: {' / '.join(btn_labels)}"

    # NOTE: a previous version appended " (ред.)" to the name whenever
    # a screen had at least one text field AND a Save/Cancel/Apply
    # button. That fragmented the dedup state: the same structural
    # screen would oscillate between "Деньги" and "Деньги (ред.)"
    # depending on whether the keyboard / save button happened to be
    # visible, so ``_filled_per_screen[name]`` ended up split across
    # two buckets and the agent re-typed fields after every popup
    # dismiss. Removing the suffix here costs us a small bit of
    # human-readable disambiguation; the gain is stable identity for
    # forms across keyboard / button visibility changes. If view-vs-
    # edit mode genuinely needs a distinct identity, the structural
    # hash (screen_id) already captures it — the name doesn't have to.

    return ScreenNode(
        screen_id=screen_id,
        name=name,
        elements=all_snapshots,
        interactive_elements=interactive,
        screenshot_b64=screenshot_b64,
        app_label=app_label,
        is_modal=any(el.get("obscured") for el in elements),
        native_id=native_fingerprint(elements),
        defects=detect_defects(all_snapshots, [bool(el.get("obscured")) for el in filtered]),
    )
