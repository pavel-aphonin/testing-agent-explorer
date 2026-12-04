"""Element classification: convert raw accessibility elements to typed snapshots."""

import re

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
    # iOS 27 tab bar items (aweassist: «Главный / Платежи / Выгода /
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

    # AXe provides test_id directly; other sources may have it in label
    test_id = raw.get("test_id") or None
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


def _same_tab_root(a: ScreenNode, b: ScreenNode) -> bool:
    """Two reads of one tab's root: the same tab bar with the same tab
    selected, no back button, no sheet, an input on both or neither. Its
    name may come from content (Wikipedia run 14: the Search tab read as
    «Today» after a heading of its history list; 4 replays refused)."""
    tabs = _tab_bar(a)
    selected = _selected_tabs(a)
    return (
        len(tabs) >= MIN_FAMILY_TABS and tabs == _tab_bar(b)
        and bool(selected) and selected == _selected_tabs(b)
        and not a.is_modal and not b.is_modal
        and not _has_back(a) and not _has_back(b)
        and _has_input(a) == _has_input(b)
    )


def is_same_family(a: ScreenNode, b: ScreenNode) -> bool:
    """Two states of one live screen (a feed, a map, a search page).

    Their content (cards, article lists) differs on every visit, so the
    action overlap of is_variant says nothing. What stays is the frame:
    the same name, the same tab bar with the same tab selected, the same
    depth (back button or not), both or neither a sheet, and an input
    field on both or neither. Wikipedia run 5 had «Community» as 21 nodes
    and wrote off 22 of 25 unreachable screens that had a reachable
    sibling. Without a tab bar the name is weak evidence (testbed screens
    with one name are different screens), so half of the actions must
    agree as well.
    """
    if _same_tab_root(a, b):
        return True
    if not a.name or a.name == a.app_label or _name_key(a.name) != _name_key(b.name):
        return False
    if a.is_modal != b.is_modal or _has_back(a) != _has_back(b) or _has_input(a) != _has_input(b):
        return False
    tabs = _tab_bar(a)
    if len(tabs) >= MIN_FAMILY_TABS:
        return tabs == _tab_bar(b) and _selected_tabs(a) == _selected_tabs(b)
    # No tab bar (a sheet, a pushed page): the name alone is weak, so the
    # actions must still half agree. A list of topics gains and loses rows.
    ka, kb = _content_actions(a), _content_actions(b)
    if a.name != b.name and len(ka & kb) >= MIN_SAME_ACTIONS and len(ka & kb) / len(ka | kb) >= FAMILY_JACCARD:
        # Names that differ only by a count («0 tabs» / «1 tab»): the count
        # is content, and so is the row it changes (Wikipedia run 14: the
        # empty sheet's «Your tabs will show up here»; 3 replays refused).
        return True
    if len(ka) >= MIN_SAME_ACTIONS and ka == kb:
        # A small sheet with the very same actions (Wikipedia run 11:
        # «Activity», 4 actions, two ids by its text): too few actions for
        # the overlap rule, so a replay refused to tap on it 7 times. Not
        # one or two: a sheet's name often comes from the tab under it, and
        # two alerts with one «Close» each are not one screen.
        return True
    if min(len(ka), len(kb)) < MIN_VARIANT_ACTIONS:
        return False
    return len(ka & kb) / len(ka | kb) >= FAMILY_JACCARD


def is_same_template(a: ScreenNode, b: ScreenNode) -> bool:
    """Two instances of one pushed detail template (articles, talk pages,
    product cards).

    Wikipedia run 15 created 26 article nodes and 24 Talk nodes because each
    instance carries its own heading and body hyperlinks. Pushed detail pages
    without a tab bar are one template when they share rich top/bottom chrome
    (>=5 buttons, >=0.8 overlap) or share a non-generic screen name and at
    least 3 identical chrome buttons.
    """
    if a.is_modal != b.is_modal or _has_input(a) != _has_input(b):
        return False
    if _tab_bar(a) or _tab_bar(b):
        return False
    if not any(is_nav_back(s) for s in a.interactive_elements) or not any(
        is_nav_back(s) for s in b.interactive_elements
    ):
        return False
    ca, cb = _chrome_buttons(a), _chrome_buttons(b)
    if min(len(ca), len(cb)) >= MIN_TEMPLATE_CHROME and len(ca & cb) / len(ca | cb) >= TEMPLATE_CHROME_JACCARD:
        return True
    if (
        a.name and a.name != a.app_label and _name_key(a.name) == _name_key(b.name)
        and len(ca) >= MIN_SAME_ACTIONS and ca == cb
    ):
        return True
    return False


def is_variant(a: ScreenNode, b: ScreenNode) -> bool:
    """Two fingerprints of one screen: a card more, a banner, a title that
    collapsed on scroll, an error with a «reload» button, or another data
    instance of the same detail template.

    Overlap alone is not enough. The expanded panel on aweassist's main
    screen shares 97 of 101 actions with it, because what it covers stays
    in the tree; its back button is what gives it away. Two sheets can
    offer the same buttons under different titles.
    """
    if is_same_family(a, b) or is_same_template(a, b):
        return True
    ka, kb = _content_actions(a), _content_actions(b)
    if min(len(ka), len(kb)) < MIN_VARIANT_ACTIONS:
        return False
    # A root read while a pushed screen is still sliding off keeps that
    # screen's back button and nav-bar heading for a moment (testbed traps-6:
    # «home» four times, three named after the sliding screen). Exactly the
    # same non-back actions on two non-modal screens is that root.
    if _has_back(a) != _has_back(b):
        return a.is_modal == b.is_modal and _without_back(a) == _without_back(b)
    ta, tb = _title(a), _title(b)
    if ta and tb and ta != tb:
        return False
    return len(ka & kb) / len(ka | kb) >= VARIANT_JACCARD


def _name_from_content(snapshots: list[ElementSnapshot]) -> str | None:
    """A readable name for a screen with no Heading.

    Without one, aweassist named 24 of 66 screens after the app («Деньги»).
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
    # Controls covered by a modal stay in the screen (and its fingerprint)
    # but are not actions — see axe_client._obscured_children.
    interactive = [
        s for s, el in zip(all_snapshots, filtered)
        if s.kind in INTERACTIVE_KINDS and s.enabled and not el.get("obscured")
    ]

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
