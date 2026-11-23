"""Defect signs on a captured screen (PER-903).

Plain text rules over the accessibility elements of one capture, no LLM:

- ``error_banner`` (error): a message from the app that something failed —
  «Не удалось загрузить», «Ошибка сети», «Something went wrong».
- ``unavailable`` (warning): content the app says it cannot show —
  «Раздел временно недоступен», «Скоро появится», «Not available».
- ``empty_with_data`` (warning): an empty state («Нет операций») on a screen
  whose own counter says there is data («Мои операции (3)», «Найдено: 5»).
  An empty state alone is a valid screen and is not reported.
- ``stuck_loading`` (warning): a spinner or «Загрузка…» still on screen. The
  engine captures after the screen has settled, so it did not go away.

Only what the app says counts: controls (a «Сообщить об ошибке» button),
field values (text the agent typed) and elements under a modal (they
belong to the screen below and are reported when it is captured) are
skipped. Long texts are article or help content, not banners.
"""

from __future__ import annotations

import re

from explorer.models import ElementKind, ElementSnapshot, ScreenDefect

# Kinds whose text is the app's message rather than a control or input.
_ACTION_KINDS = frozenset({ElementKind.BUTTON, ElementKind.TEXT_FIELD, ElementKind.SWITCH, ElementKind.LINK})

# Banners and alerts are short; longer text is content (articles, FAQ).
MAX_MESSAGE_LEN = 160

_ERROR_RE = re.compile(
    r"ошибк|не удалось|не получилось|что-то пошло не так|\bсбой|"
    r"нет (?:подключения|соединения|связи|интернета|сети)|попробуйте (?:позже|еще раз|снова)|"
    r"превышено время|"
    r"\berror\b|\bfailed\b|\bfailure\b|went wrong|try again|no internet|no connection|"
    r"connection (?:lost|failed)|timed out|could ?n[o']t|unable to",
)
_UNAVAILABLE_RE = re.compile(
    r"недоступ|не доступ|временно не работает|в разработке|скоро появится|"
    r"unavailable|not available|coming soon",
)
_EMPTY_RE = re.compile(
    r"^(?:нет \w+|пока (?:пусто|ничего нет)|здесь пока ничего нет|список пуст|ничего не найдено|"
    r"no \w+(?: yet)?|nothing (?:here|found)(?: yet)?|list is empty)[.!]?$",
)
# A counter that says the screen has data: «(3)», «Найдено: 5», «3 операции».
_COUNT_RE = re.compile(
    r"\(\s*[1-9]\d*\s*\)|(?:найдено|всего|total|found)\s*:?\s*[1-9]|"
    r"\b[1-9]\d*\s+(?:запис|операц|элемент|результат|позици|item|result|record)",
)
_LOADING_TEXT_RE = re.compile(r"^(?:загрузка|загружается|подождите|loading|please wait)\b")
_BUSY_RE = re.compile(r"in progress|выполняется|загрузк|loading")

_SPINNER_TYPES = frozenset({"ActivityIndicator"})
_PROGRESS_TYPES = frozenset({"ProgressIndicator"})


def _norm(text: str) -> str:
    return " ".join(text.lower().replace("ё", "е").split())


def _texts(el: ElementSnapshot) -> list[str]:
    return [t for t in (el.label, el.value) if t and t.strip()]


def detect_defects(snapshots: list[ElementSnapshot], obscured: list[bool] | None = None) -> list[ScreenDefect]:
    """Defect signs of one capture, in screen order, one per (kind, text)."""
    obscured = obscured or [False] * len(snapshots)
    visible = [el for el, hidden in zip(snapshots, obscured) if not hidden]

    has_count = any(_COUNT_RE.search(_norm(t)) for el in visible for t in _texts(el))

    found: list[ScreenDefect] = []
    seen: set[tuple[str, str]] = set()

    def add(kind: str, text: str, severity: str) -> None:
        if (kind, text) not in seen:
            seen.add((kind, text))
            found.append(ScreenDefect(kind=kind, text=text, severity=severity))

    for el in visible:
        texts = _texts(el)
        busy = any(_BUSY_RE.search(_norm(t)) for t in texts)
        if el.element_type in _SPINNER_TYPES or (el.element_type in _PROGRESS_TYPES and busy):
            add("stuck_loading", el.label or el.element_type, "warning")
            continue
        if el.kind in _ACTION_KINDS:
            continue
        for raw in texts:
            text = raw.strip()
            if len(text) > MAX_MESSAGE_LEN:
                continue
            norm = _norm(text)
            if _ERROR_RE.search(norm):
                add("error_banner", text, "error")
            elif _UNAVAILABLE_RE.search(norm):
                add("unavailable", text, "warning")
            elif _LOADING_TEXT_RE.search(norm):
                add("stuck_loading", text, "warning")
            elif has_count and _EMPTY_RE.search(norm):
                add("empty_with_data", text, "warning")
    return found
