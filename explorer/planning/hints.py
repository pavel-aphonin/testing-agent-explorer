"""PER-203 Phase 3: pure planner-prompt hints (shared sync + bus).

These were inline in ``scenario_runner``; extracted verbatim (same
wording, same thresholds) so behaviour is identical and the bus
planner-runner can import the exact same intelligence. All pure — no
``self``, no I/O — except they take already-fetched inputs (e.g. the
digit-tap count, the context classification is done by the caller).
"""

from __future__ import annotations

import re


def loop_breaker_hint(history: list[str] | None) -> str | None:
    """PER-200 loop-breaker: 3+ near-identical recent actions (or 2+ consecutive
    scrolls in the same list) → «you're stuck» rule. System status notes
    (`(система) ...`) are filtered out first so settle warnings never mask loops.
    """
    if not history:
        return None
    action_history = [
        h for h in history
        if h and not h.lstrip().startswith("(система)")
    ]
    if len(action_history) < 2:
        return None

    def _norm(s: str) -> str:
        return re.sub(r"\d+|\s+", "", s.lower())[:60]

    last2_raw = [(h or "").strip().lower() for h in action_history[-2:]]
    if all(h.startswith(("scroll", "swipe")) for h in last2_raw):
        return (
            "⚠️ ПОВТОРНАЯ ПРОКРУТКА: последние действия — повторная прокрутка "
            "одного и того же списка/экрана без перехода к цели. НЕ прокручивай "
            "дальше! Выбери конкретную видимую кнопку на экране (например, «Новый продукт» / "
            "«Открыть счёт»), закрой шторку («Закрыть» / «Отмена» / «Назад») или перейди "
            "в нужный раздел через нижнюю панель навигации."
        )

    if len(action_history) < 3:
        return None

    last3 = [_norm(h) for h in action_history[-3:]]
    if last3[0] and last3[0] == last3[1] == last3[2]:
        return (
            "⚠️ ЦИКЛ: последние 3 действия практически одинаковы и НЕ "
            "продвигают к цели. ОБЯЗАТЕЛЬНО выбери ДРУГОЕ действие — "
            "другой элемент, другой тип действия (например tap_at по "
            "видимой кнопке подтверждения внизу экрана), либо закрой шторку / "
            "переключи раздел в нижней панели навигации."
        )
    return None


def session_landmarks_hint(known_app_screens: list[str] | None) -> str | None:
    """Surface compact cross-screen navigation landmarks seen earlier in the session."""
    if not known_app_screens:
        return None
    items = [s.strip() for s in known_app_screens[-8:] if s and s.strip()]
    if not items:
        return None
    joined = "\n  - ".join(items)
    return (
        "🗺️ ИЗВЕСТНЫЕ ЭКРАНЫ И РАЗДЕЛЫ ПРИЛОЖЕНИЯ ИЗ ТЕКУЩЕЙ СЕССИИ "
        "(используй для навигации между разделами):\n  - " + joined
    )


_CREATE_PHASE_RE = re.compile(
    r"(?:созда\w*|откр(?:ой|ыть|ытие)\w*|оформ\w*|добав\w*|выпуст\w*)\s+"
    r"(?:[^\n.!?]{0,45}\s+)?"
    r"(?:втор\w*\s+|нов\w*\s+|ещё\s+од\w*\s+|дополнительн\w*\s+)?"
    r"(?:собственн\w*\s+)?"
    r"(?:рубл[её]в\w*\s+)?(?:сч[её]т\w*|продукт\w*|вклад\w*|карт\w*)",
    re.IGNORECASE,
)

_CREATION_CONTROL_KEYWORDS: tuple[str, ...] = (
    "новый продукт",
    "открыть счёт",
    "открыть счет",
    "новый счёт",
    "новый счет",
    "создать счёт",
    "создать счет",
    "оформить",
    "карты, счета",
    "накопления и счета",
)

_TRANSFER_OR_EXTERNAL_PICKER_KEYWORDS: tuple[str, ...] = (
    "между счетами",
    "со счёта в другом банке",
    "со счета в другом банке",
    "выбрать другой банк",
    "через систему быстрых платежей",
    "название банка",
    "зачисление происходит моментально",
)


def subgoal_navigation_hint(
    goal_text: str,
    elements: list[dict] | None,
) -> str | None:
    """Detect when the active goal/sub-goal asks to create/open a new internal
    product/account while the agent is currently inside a transfer form or
    external-bank SBP picker modal, and steer it cleanly back to the main hub.
    """
    if not goal_text or not elements:
        return None
    primary_phase = goal_text.split("(Контекст общей цели:", 1)[0].strip()
    if not _CREATE_PHASE_RE.search(primary_phase):
        return None

    non_obscured = [
        e for e in elements
        if isinstance(e, dict) and not e.get("obscured")
    ] or [e for e in elements if isinstance(e, dict)]

    labels_low: list[str] = []
    close_btn_desc: str | None = None
    home_tab_desc: str | None = None
    for el in non_obscured:
        lbl = str(el.get("label") or "").strip()
        tid = str(el.get("id") or el.get("test_id") or "").strip()
        kind = str(el.get("kind") or el.get("type") or "").lower()
        combined = f"{lbl} {tid}".lower()
        if lbl:
            labels_low.append(lbl.lower())
        if close_btn_desc is None and kind == "button" and (
            lbl.lower() in ("закрыть", "отмена")
            or "close_button" in tid.lower()
        ):
            close_btn_desc = f"«{lbl or tid}»"
        if home_tab_desc is None and kind in ("radiobutton", "tab", "button", "statictext") and lbl.lower() in ("главный", "главная"):
            home_tab_desc = f"«{lbl}»"

    joined = " | ".join(labels_low)
    if any(kw in joined for kw in _CREATION_CONTROL_KEYWORDS):
        return None

    is_profile_subscreen = any(
        kw in joined
        for kw in (
            "установить фото профиля",
            "мои документы",
            "документы от банка",
            "обо мне",
        )
    )
    if is_profile_subscreen:
        return (
            "🧭 НАВИГАЦИЯ ПОДЦЕЛИ: сейчас открыт экран профиля пользователя, а НЕ корневой главный экран продуктов. "
            "НЕ прокручивай профиль — нажми «Назад» (backButton) или повторно нажми вкладку «Главный» в нижней панели, "
            "чтобы вернуться на корневой главный экран и нажать там «Новый продукт»."
        )

    is_transfer_or_external_picker = any(
        kw in joined for kw in _TRANSFER_OR_EXTERNAL_PICKER_KEYWORDS
    )
    if not is_transfer_or_external_picker:
        return None

    is_external_sheet = any(
        kw in joined
        for kw in (
            "со счёта в другом банке",
            "со счета в другом банке",
            "выбрать другой банк",
            "название банка",
        )
    )
    if is_external_sheet and close_btn_desc:
        return (
            "🧭 НАВИГАЦИЯ ПОДЦЕЛИ: сейчас открыта шторка выбора счёта / перевода из другого банка. "
            "«Выбрать другой банк» и список внешних банков (СБП) НЕ создают новый собственный счёт! "
            f"НЕ нажимай внешние банки и НЕ прокручивай этот список — сначала закрой шторку кнопкой {close_btn_desc}, "
            "а затем перейди на вкладку «Главный» в нижней панели, чтобы открыть «Новый продукт»."
        )
    if home_tab_desc:
        return (
            "🧭 НАВИГАЦИЯ ПОДЦЕЛИ: текущий экран — форма перевода «Между счетами», "
            "здесь можно только выбрать уже существующие счета (пустые слоты ведут к шторке выбора, а НЕ к открытию нового счёта). "
            f"Чтобы создать/открыть второй собственный счёт, перейди на главный экран через вкладку {home_tab_desc} "
            "в нижней панели навигации и нажми там «Новый продукт» (или «Все мои продукты» → «Новый продукт»)."
        )
    return (
        "🧭 НАВИГАЦИЯ ПОДЦЕЛИ: на экране перевода нельзя создать новый собственный счёт. "
        "Вернись на главный экран («Назад» или вкладка «Главный») и открой раздел создания нового продукта/счёта."
    )


_INTERNAL_TRANSFER_GOAL_RE = re.compile(
    r"перев(?:од|ести|еди)\w*.*?(?:между\s+(?:[\wа-яё-]+\s+){0,4}сч[её]тами|на\s+другой\s+(?:свой\s+|собственный\s+)?сч[её]т)",
    re.IGNORECASE | re.DOTALL,
)


def internal_transfer_hint(
    goal_text: str,
    elements: list[dict] | None,
) -> str | None:
    """Guide source vs destination account selection on internal own-account transfer forms
    and prevent detouring into external-bank SBP sheets or selecting a 0-balance debit account.
    """
    if not goal_text or not elements:
        return None
    primary_phase = goal_text.split("(Контекст общей цели:", 1)[0].strip()
    if _CREATE_PHASE_RE.search(primary_phase):
        return None
    if not _INTERNAL_TRANSFER_GOAL_RE.search(goal_text):
        return None

    non_obscured = [
        e for e in elements
        if isinstance(e, dict) and not e.get("obscured")
    ] or [e for e in elements if isinstance(e, dict)]

    labels = [str(e.get("label") or "").strip() for e in non_obscured if str(e.get("label") or "").strip()]
    joined_low = " | ".join(lb.lower() for lb in labels)

    # Case 1: External bank list opened accidentally ("Сбербанк", "Т-Банк", "Название банка")
    if "название банка" in joined_low or ("сбербанк" in joined_low and "между счетами" not in joined_low):
        return (
            "⚠️ ПЕРЕВОД МЕЖДУ СВОИМИ СЧЕТАМИ: сейчас открыт список ВНЕШНИХ банков (СБП)! "
            "Для перевода между собственными счетами НЕЛЬЗЯ выбирать внешние банки («Сбербанк» и др.) — "
            "закрой эту шторку кнопкой «Закрыть» / «Назад» и выбери два СОБСТВЕННЫХ счёта внутри приложения."
        )

    # Case 2: Account picker bottom sheet is open ("Откуда" / "Куда" / own accounts + optional "Выбрать другой банк")
    own_accounts = [lb for lb in labels if ("счёт" in lb.lower() or "счет" in lb.lower()) and "₽" in lb]
    is_from_sheet = any(lb.strip().lower() == "откуда" for lb in labels)
    is_to_sheet = any(lb.strip().lower() == "куда" for lb in labels)
    if (
        is_from_sheet
        or is_to_sheet
        or "выбрать другой банк" in joined_low
        or ("со счёта в другом банке" in joined_low and len(own_accounts) >= 1)
    ):
        if is_from_sheet:
            return (
                "💡 ВЫБОР СЧЁТА СПИСАНИЯ («ОТКУДА»):\n"
                "  - ОБЯЗАТЕЛЬНО выбери свой счёт с ПОЛОЖИТЕЛЬНЫМ балансом больше суммы перевода (например, счёт с балансом > 0 ₽)!\n"
                "  - КАТЕГОРИЧЕСКИ НЕ выбирай счета с балансом `0 ₽` (с пустого счёта нельзя списать деньги!) и НЕ прокручивай к «Выбрать другой банк»."
            )
        if is_to_sheet:
            return (
                "💡 ВЫБОР СЧЁТА ПОПОЛНЕНИЯ («КУДА»):\n"
                "  - Выбери ДРУГОЙ свой счёт для зачисления средств (например, свой счёт с балансом `0 ₽`).\n"
                "  - КАТЕГОРИЧЕСКИ НЕ нажимай «Выбрать другой банк» и НЕ выбирай тот же самый счёт, который уже выбран для списания."
            )
        return (
            "💡 ВЫБОР СОБСТВЕННОГО СЧЁТА В ШТОРКЕ:\n"
            "  - КАТЕГОРИЧЕСКИ НЕ нажимай «Выбрать другой банк» и НЕ прокручивай к внешним банкам (это СБП, а цель — перевод между СВОИМИ счетами!).\n"
            "  - Для СЧЁТА СПИСАНИЯ (верхний слот, откуда переводятся деньги) выбирай ТОЛЬКО свой счёт с положительным балансом больше суммы перевода (НЕ 0 ₽!).\n"
            "  - Для СЧЁТА ПОПОЛНЕНИЯ (нижний слот, куда зачисляются деньги) выбирай ДРУГОЙ свой счёт (например, счёт с балансом 0 ₽)."
        )

    # Case 3: On the "Между счетами" form itself — check debit & credit slots + amount state
    if "между счетами" in joined_low:
        def _is_zero_balance_label(text_low: str) -> bool:
            return bool(re.search(r"(?:^|[,\s])0[\s\u2009\xa0]*₽", text_low))

        debit_labels = [lb for lb in labels if "счёт списания" in lb.lower() or "счет списания" in lb.lower()]
        credit_labels = [lb for lb in labels if "счёт пополнения" in lb.lower() or "счет пополнения" in lb.lower()]
        has_zero_debit = any(_is_zero_balance_label(lb.lower()) for lb in debit_labels)
        has_funded_debit = any("₽" in lb and not _is_zero_balance_label(lb.lower()) for lb in debit_labels)
        has_funded_credit = any("₽" in lb and not _is_zero_balance_label(lb.lower()) for lb in credit_labels)
        has_any_credit = len(credit_labels) > 0

        if has_zero_debit and has_funded_credit:
            return (
                "⚠️ ПЕРЕПУТАНЫ СЧЁТ СПИСАНИЯ И СЧЁТ ПОПОЛНЕНИЯ: сейчас в «Счёт списания» выбран счёт с балансом 0 ₽, "
                "а счёт с деньгами стоит в «Счёт пополнения» (поэтому списание невозможно и счёт с деньгами скрыт из списка списания)! "
                "СНАЧАЛА нажми на «Счёт пополнения» и выбери там другой свой счёт с балансом 0 ₽, "
                "а ЗАТЕМ нажми на «Счёт списания» и выбери свой счёт с положительным балансом!"
            )
        if has_zero_debit:
            return (
                "⚠️ В «Счёт списания» выбран счёт с балансом 0 ₽ — с него нельзя перевести деньги! "
                "Нажми на «Счёт списания» (верхний слот) и выбери свой счёт с положительным балансом (> 0 ₽)."
            )
        if has_funded_debit and not has_any_credit:
            # Find the second (lower) unselected account slot button below debit slot (y ~ 150..290)
            second_slot_ids: list[str] = []
            for e in non_obscured:
                kind = str(e.get("kind") or e.get("type") or "").lower()
                lbl_l = str(e.get("label") or "").strip().lower()
                eid = str(e.get("id") or e.get("test_id") or "").strip()
                fr = e.get("frame") or {}
                ey = int(fr.get("y", 0) or 0) if isinstance(fr, dict) else 0
                if kind == "button" and "списания" not in lbl_l and ("выберите" in lbl_l or 155 <= ey <= 280):
                    if eid:
                        second_slot_ids.append(eid)
            slot_hint = f" (элемент `{second_slot_ids[0]}`)" if second_slot_ids else ""
            return (
                f"✅ Счёт списания с положительным балансом УЖЕ выбран! КАТЕГОРИЧЕСКИ НЕ нажимай повторно на «Счёт списания» — "
                f"теперь нажми на ВТОРОЙ (нижний) слот выбора счёта пополнения{slot_hint}, чтобы выбрать второй свой счёт (получателя)."
            )
        if has_funded_debit and has_any_credit:
            # Check if amount TextField already holds a non-zero number
            amount_entered = False
            for e in non_obscured:
                kind = str(e.get("kind") or e.get("type") or "").lower()
                if "textfield" in kind or "input" in kind:
                    val_str = f"{e.get('value') or ''} {e.get('label') or ''}".strip()
                    digits = re.sub(r"\D+", "", val_str)
                    if digits and int(digits) > 0:
                        amount_entered = True
                        break
            if amount_entered:
                return (
                    "✅ Оба собственных счёта выбраны и сумма перевода УЖЕ введена! "
                    "НЕ вводи сумму повторно и НЕ меняй счета — нажми кнопку отправки перевода («Перевести»)."
                )
            return (
                "✅ Оба собственных счёта выбраны! Теперь введи требуемую сумму перевода в поле суммы "
                "(action='input', value_source='goal_literal'), а затем нажми «Перевести»."
            )
        return (
            "💡 ФОРМА «МЕЖДУ СЧЕТАМИ»: сначала нажми на верхний слот счёта и выбери свой счёт списания с положительным балансом (> 0 ₽), "
            "затем нажми на нижний слот счёта и выбери второй свой счёт пополнения, введи сумму (input с value_source='goal_literal') "
            "и нажми кнопку «Перевести»."
        )
    return None


def credential_routing_hint(test_data_keys: set[str]) -> str | None:
    """PER-200 credential→screen routing. Tells the Planner which
    test_data key maps to which code-entry screen so it stops grabbing
    the wrong credential (the sms_code-on-PIN-screen bug). Lists only
    keys that exist; values stay masked. None if <2 keys to disambiguate.
    """
    rules: list[str] = []
    if "user_login" in test_data_keys:
        rules.append("поле Login / логина пользователя (в т.ч. в меню авторизации стенда) → используй test_data.user_login")
    elif "login" in test_data_keys:
        rules.append("поле Login / логина пользователя → используй test_data.login")
    if "pin_code" in test_data_keys:
        rules.append(
            "экран установки или ввода ПИН-кода / секретного кода («Числовой код», "
            "«Введите код от 4 до 8 цифр», «Повторите код») → ОБЯЗАТЕЛЬНЫЙ шаг завершения "
            "входа! НЕ нажимай «Назад» / «Отменить» / «Сменить тип пароля» — нажми цифры "
            "test_data.pin_code кнопками 0..9, затем кнопку «Продолжить» или «Сохранить»"
        )
    if "sms_code" in test_data_keys:
        rules.append(
            "экран «Введите код из сообщения» / кода из СМС / SMS / одноразового кода → "
            "ОБЯЗАТЕЛЬНЫЙ шаг многофакторного входа! НЕ нажимай «Назад» (backButton) — "
            "сразу введи test_data.sms_code в первое поле ввода кода (action=input, "
            "value_source=test_data.sms_code)"
        )
    if "password" in test_data_keys:
        rules.append("экран временного пароля / пароля → используй test_data.password")
    if "phone" in test_data_keys:
        rules.append("экран номера телефона → используй test_data.phone")
    if len(rules) < 2:
        return None
    return (
        "📋 СООТВЕТСТВИЕ ДАННЫХ И ЭКРАНОВ (выбирай value_source строго "
        "по типу текущего экрана, НЕ путай коды между собой):\n  - "
        + "\n  - ".join(rules)
    )


def count_digit_taps(history: list[str] | None) -> int:
    """How many consecutive keypad digit taps were made since the last
    submit / non-digit action.

    Resetting on any non-digit action (such as tapping «Продолжить» to
    advance from «Введите код» to «Повторите код») prevents PIN-1 digit
    taps from poisoning the PIN-2 confirmation screen with «уже введено
    4 цифры — не нажимай больше цифры!».
    """
    if not history:
        return 0
    n = 0
    for h in reversed(history):
        hl = h.lower()
        if any(kw in hl for kw in _SUBMIT_KEYWORDS):
            break
        if hl.startswith("tap") and re.search(r"«\d»|@\(|цифр|digit|\b\d\b", hl):
            n += 1
        else:
            break
    return n


def pin_keypad_hint() -> str:
    """PER-203 Phase 4 fix: on a PIN/code screen, force the digit-by-digit
    keypad strategy as a single batch.
    """
    return (
        "⚠️ Это экран ввода кода через ЭКРАННУЮ цифровую клавиатуру БЕЗ "
        "текстового поля. НЕ используй enter_text или input — печатать "
        "некуда. Чтобы ввести код, верни МАССИВ actions одним батчем: "
        "если кнопки цифр 0..9 есть в списке элементов экрана ([Button] 0..9), "
        "используй action=tap по соответствующему element_id для каждой цифры "
        "кода ПО ПОРЯДКУ; если кнопок цифр в списке нет — используй tap_at на "
        "каждую цифру. Если кнопка подтверждения («Продолжить»/«Сохранить»/"
        "«Вперёд»/«Войти») УЖЕ видна на экране — добавь её нажатие последним "
        "действием; если её пока нет (например, видна только «Сменить тип пароля»), "
        "сначала нажми только цифры кода."
    )


def pin_submit_hint(digit_taps: int) -> str | None:
    """PER-198 PIN-submit rule. Returns the hard «code is full, press
    submit now» rule once >=4 digit taps happened. Caller gates on the
    screen actually being a PIN screen (Context Identifier). None below
    threshold.
    """
    if digit_taps < 4:
        return None
    return (
        "⚠️ КОНТЕКСТ ЭКРАНА: это экран ввода PIN/секретного кода, и "
        f"ты уже ввёл {digit_taps} цифр (достаточно для полного кода). "
        "НЕ нажимай больше цифры и НЕ нажимай «Назад». СЛЕДУЮЩЕЕ "
        "действие ОБЯЗАНО быть подтверждением: если кнопка подтверждения "
        "(«Продолжить» / «Сохранить» / «Вперёд» / «Войти») есть в списке "
        "элементов экрана — используй action=tap по её element_id; "
        "используй tap_at ТОЛЬКО если такой кнопки нет в списке элементов."
    )


# ── PER-204: deterministic PIN-submit macro ──────────────────────────
# The keypad hint (pin_keypad_hint) gets the planner to emit a batch of
# digit taps 8→5→2→0, but GUI-Owl-8B-Think reliably DROPS the final
# submit tap from the structured output (the reasoning↔action mismatch
# of PER-175). Rather than trust the model, we append the submit in code
# once the batch already holds a full set of digit taps and no submit.
# Pure + transport-agnostic: the bus planner-runner applies it before
# the grounder (so the submit gets grounded coords), and the sync
# _goal_decide applies it before returning (grounded at dispatch time).

_PIN_SUBMIT_TARGET = "кнопка подтверждения внизу экрана (Вперёд / Продолжить / Войти)"

# Submit-button vocabulary (Russian + English). Substring match on a
# lowered target description / label.
_SUBMIT_KEYWORDS: tuple[str, ...] = (
    "вперёд", "вперед", "продолж", "войти", "готово", "подтверд",
    "сохран", "далее", "submit", "continue", "next", "done", "enter",
    "forward", "save", "login", "sign in",
)


def _tap_target_text(action: dict) -> str:
    """Lowered description of what a tap action targets — checks
    ``action_args.target_description`` (where tap_at carries it) first,
    then the top-level mirror, then the human label / element_id."""
    if not isinstance(action, dict):
        return ""
    aa = action.get("action_args")
    aa = aa if isinstance(aa, dict) else {}
    text = (
        action.get("target_description")
        or aa.get("target_description")
        or action.get("element_label")
        or action.get("element_id")
        or ""
    )
    return str(text).lower()


def _is_digit_tap(action: dict) -> bool:
    """True when an action is a keypad digit press (either ``tap_at`` whose
    target names a digit / «цифра», or ``tap`` on a single-digit button 0..9)."""
    if not isinstance(action, dict):
        return False
    act = (action.get("action") or "").strip().lower()
    if act == "tap":
        eid = str(action.get("element_id") or "").strip()
        elbl = str(action.get("element_label") or "").strip()
        return (len(eid) == 1 and eid.isdigit()) or (len(elbl) == 1 and elbl.isdigit())
    if act != "tap_at":
        return False
    text = _tap_target_text(action)
    return bool(re.search(r"цифр|digit", text) or re.search(r"\b\d\b", text))


def _is_submit_tap(action: dict) -> bool:
    """True when an action looks like pressing a submit / continue
    button (a ``tap`` or ``tap_at`` whose target matches the submit
    vocabulary)."""
    if not isinstance(action, dict):
        return False
    if (action.get("action") or "").strip().lower() not in ("tap", "tap_at"):
        return False
    text = _tap_target_text(action)
    return any(kw in text for kw in _SUBMIT_KEYWORDS)


def append_pin_submit(
    actions: list[dict] | None,
    context_is_pin: bool,
    *,
    min_digit_taps: int = 4,
    has_visible_submit: bool | None = None,
) -> list[dict]:
    """PER-204: ensure a PIN batch ends with a submit tap when a submit
    control is actually present on the current screen.

    If ``has_visible_submit`` is explicitly ``False`` (e.g. screens where
    «Продолжить» only appears *after* 4 digits are entered, and before
    that the bottom link is «Сменить тип пароля»), do NOT append a blind
    pre-grounded tap_at that would misfire onto «Сменить тип пароля».
    """
    if not context_is_pin or not actions or has_visible_submit is False:
        return actions or []
    digit_taps = sum(1 for a in actions if _is_digit_tap(a))
    if digit_taps < min_digit_taps:
        return actions
    if any(_is_submit_tap(a) for a in actions):
        return actions
    submit = {
        "action": "tap_at",
        "action_args": {"target_description": _PIN_SUBMIT_TARGET},
        "target_description": _PIN_SUBMIT_TARGET,
        "element_id": None,
        "element_label": "кнопка подтверждения",
        "value_source": "none",
        "value_literal": None,
        "reasoning": (
            "PER-204: код из нужного числа цифр введён — добавляю "
            "подтверждение, чтобы экран продвинулся дальше."
        ),
    }
    return list(actions) + [submit]
