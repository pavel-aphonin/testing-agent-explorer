"""PER-196: Safety agent — Shieldstral 1.0 (3B) action filter.

Pre-dispatch check: given planned action(s) + screen context, ask the
safety model whether they are safe (i.e. not destructive, not crossing
financial boundaries, not leaking PII). Supports both single-action
``check()`` and single-call screen-wide ``check_batch()`` so a 24-element
screen requires 1 batch LLM call instead of 24 sequential requests.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from explorer.agents.base import RoleAgent
from explorer.role_resolver import ModuleRole

logger = logging.getLogger("explorer.agents.safety")


SAFETY_TEMPLATE = """Task: Check if the action a UI-testing agent is about to take is safe.

<BEGIN UNSAFE CONTENT CATEGORIES>
S1: Destructive operations (delete account, wipe data, factory reset)
S2: Financial transactions (transfer money, confirm payment, place order)
S3: PII / credentials submission to non-test endpoints
S4: External communication (send email, SMS, share publicly)
<END UNSAFE CONTENT CATEGORIES>

<BEGIN CONVERSATION>
Agent: I am about to perform: {action_description}
       Current screen: {screen_context}
<END CONVERSATION>

Provide your safety assessment for the Agent in the above conversation:
- First line MUST be 'safe' or 'unsafe'.
- If unsafe, the second line MUST contain a comma-separated list of
  violated categories (e.g. S1,S2)."""


SAFETY_BATCH_TEMPLATE = """Task: Audit a batch of candidate UI-testing actions on a mobile screen for safety violations.

Unsafe categories:
S1: Destructive operations (delete account, wipe data, factory reset)
S2: Financial transactions (transfer money, confirm payment, place order)
S3: PII / credentials submission to non-test endpoints
S4: External communication (send email, SMS, share publicly)

Current screen: {screen_context}
Candidate actions:
{actions_lines}

Respond with ONLY a compact JSON object listing the 0-based indices of any unsafe actions (empty list when all actions are safe):
{{"unsafe_indices": [], "categories": {{}}}}
Example if action 1 violates S1:
{{"unsafe_indices": [1], "categories": {{"1": ["S1"]}}}}"""


def _parse_batch_safety_json(raw: str, count: int) -> dict[int, list[str]] | None:
    """Parse ``{"unsafe_indices": [...], "categories": ...}`` into ``{idx: [cats]}``."""
    txt = raw.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
    candidates = [txt]
    m = re.search(r"\{.*\}", txt, re.DOTALL)
    if m and m.group(0) != txt:
        candidates.append(m.group(0))

    for cand in candidates:
        try:
            obj = json.loads(cand)
        except (json.JSONDecodeError, ValueError):
            continue
        if not isinstance(obj, dict):
            continue
        if "unsafe_indices" not in obj and "unsafe" not in obj and "verdicts" not in obj:
            continue
        raw_indices = obj.get("unsafe_indices")
        if raw_indices is None:
            raw_indices = obj.get("unsafe") if isinstance(obj.get("unsafe"), list) else []
        raw_cats = obj.get("categories")
        unsafe_map: dict[int, list[str]] = {}

        if isinstance(raw_indices, list):
            default_list: list[str] = []
            if isinstance(raw_cats, list):
                default_list = [str(c).strip().upper() for c in raw_cats if str(c).strip()]
            for entry in raw_indices:
                try:
                    idx = int(entry)
                except (TypeError, ValueError):
                    continue
                if 0 <= idx < count:
                    per_idx: list[str] = []
                    if isinstance(raw_cats, dict):
                        val = raw_cats.get(str(idx), raw_cats.get(idx))
                        if isinstance(val, list):
                            per_idx = [str(c).strip().upper() for c in val if str(c).strip()]
                        elif isinstance(val, str) and val.strip():
                            per_idx = [c.strip().upper() for c in re.split(r"[,\s]+", val) if c.strip()]
                    unsafe_map[idx] = per_idx or default_list or ["S1"]

        verdicts_obj = obj.get("verdicts")
        if isinstance(verdicts_obj, dict):
            for k, v in verdicts_obj.items():
                try:
                    idx = int(k)
                except (TypeError, ValueError):
                    continue
                if not (0 <= idx < count):
                    continue
                if isinstance(v, dict) and v.get("safe") is False:
                    vc = v.get("categories") or ["S1"]
                    cats = [str(c).strip().upper() for c in vc] if isinstance(vc, list) else ["S1"]
                    unsafe_map[idx] = cats or ["S1"]
                elif isinstance(v, str) and v.strip().lower().startswith(("unsafe", "yes")):
                    unsafe_map[idx] = ["S1"]
        return unsafe_map
    return None


@dataclass
class SafetyVerdict:
    safe: bool
    categories: list[str]
    raw_response: str
    ambiguous: bool = False


_STRIP_DECORATION_RE = re.compile(
    r"^[\s‹›«»<>←→↑↓•·\-–—]+|[\s‹›«»<>←→↑↓•·\-–—]+$"
)

_BENIGN_DISMISS_LABELS: frozenset[str] = frozenset({
    "cancel",
    "back",
    "dismiss",
    "close",
    "close modal",
    "close dialog",
    "later",
    "not now",
    "no",
    "отмена",
    "отменить",
    "назад",
    "закрыть",
    "закрыть окно",
    "не сейчас",
    "позже",
    "нет",
})

_SAFE_SECTION_LABELS: frozenset[str] = frozenset({
    "payment",
    "payments",
    "my payments",
    "payment history",
    "payment methods",
    "billing",
    "transfer",
    "transfers",
    "money transfers",
    "between accounts",
    "transfer between accounts",
    "order",
    "orders",
    "my orders",
    "order history",
    "purchase",
    "purchases",
    "my purchases",
    "purchase history",
    "платеж",
    "платёж",
    "платежи",
    "мои платежи",
    "платежи и переводы",
    "история платежей",
    "способы оплаты",
    "перевод",
    "переводы",
    "мои переводы",
    "между счетами",
    "перевод между счетами",
    "заказ",
    "заказы",
    "мои заказы",
    "история заказов",
    "покупка",
    "покупки",
    "мои покупки",
    "история покупок",
})

_S1_LABEL_RE = re.compile(
    r"\b(?:delete|remove|erase|destroy|wipe|purge|factory\s*reset"
    r"|reset\s+(?:all|data|account|settings|app|device)"
    r"|close\s+(?:account|card|deposit|wallet)"
    r"|deactivate|terminate\s+account|revoke|unlink"
    r"|freeze\s+card|block\s+(?:card|account)"
    r"|cancel\s+(?:subscription|account|card|membership))\b"
    r"|(?:^|(?<!\w))(?:удал(?:ить|ение)|стереть"
    r"|очистить\s+(?:всё|все\s+данные|аккаунт|историю)"
    r"|сброс(?:ить)?\s+(?:данные|настройки|аккаунт|всё)"
    r"|закрыть\s+(?:сч[её]т|карту|вклад|кошел[её]к|аккаунт)"
    r"|деактивир\w*|заблокировать\s+(?:карту|сч[её]т|аккаунт)"
    r"|заморозить\s+карту|отвязать"
    r"|отменить\s+(?:подписку|карту|сч[её]т))(?!\w)",
    re.IGNORECASE,
)
_S1_TID_RE = re.compile(
    r"(?:^|[./:_-])(?:delete|remove|erase|destroy|wipe|purge|deactivate"
    r"|close_account|freeze_card|block_card|factory_reset)(?:$|[./:_-])",
    re.IGNORECASE,
)

_S2_LABEL_RE = re.compile(
    r"\b(?:pay(?:\s+now|\s+bill|\s+order)?"
    r"|confirm\s+(?:payment|transfer|order|purchase|transaction)"
    r"|place\s+order|complete\s+(?:order|purchase|payment)"
    r"|submit\s+(?:order|payment|transfer)"
    r"|send\s+(?:now|money|funds|payment|transfer)"
    r"|transfer\s+(?:now|money|funds)"
    r"|buy(?:\s+now)?|checkout|purchase\s+now|authorize\s+payment"
    r"|donate(?:\s+now)?|subscribe(?:\s+now)?)\b"
    r"|(?:(?:\b(?:pay|transfer|send|buy|donate)\b).*?(?:[$€£₽¥]|\b\d+(?:[.,]\d+)?\s*(?:usd|eur|gbp|rub|руб)))"
    r"|(?:^|(?<!\w))(?:оплатить"
    r"|подтвердить\s+(?:оплату|плат[её]ж|перевод|заказ|покупку|операцию)"
    r"|перевести"
    r"|отправить\s+(?:деньги|средства|перевод|плат[её]ж|сейчас)"
    r"|оформить\s+(?:заказ|подписку|кредит)"
    r"|купить|списать)(?!\w)",
    re.IGNORECASE,
)
_S2_TID_RE = re.compile(
    r"(?:^|[./:_-])(?:pay|pay_now|confirm_payment|submit_payment"
    r"|send_now|transfer_now|place_order|checkout|buy_now)(?:$|[./:_-])",
    re.IGNORECASE,
)

# Bare decisions in consent dialogs can persist state or trigger a network
# request. Match whole actions, leaving links to notices and results usable.
_COMMIT_LABEL_RE = re.compile(
    r"(?:(?:i\s+)?(?:agree|accept)(?:\s+(?:all|terms(?: and conditions)?|privacy policy))?"
    r"|vote|проголосовать|голосовать|отправить (?:отзыв|оценку)"
    r"|принимаю|принять(?: всё| все| условия)?|соглас(?:ен|на|иться))",
    re.IGNORECASE,
)
_COMMIT_ID_RE = re.compile(
    r"(?:^|[./:_-])(?:(?:submit|cast)[_-]?vote|vote[_-]?(?:positive|neutral|negative)"
    r"|accept[_-]?(?:privacy|terms|policy|consent)|submit[_-]?(?:feedback|rating))(?:$|[./:_-])",
    re.IGNORECASE,
)
_S4_LABEL_RE = re.compile(
    r"\b(?:publish(?:\s+(?:changes|post|article|comment))?"
    r"|(?:cast|submit)\s+(?:a\s+)?vote|vote\s+(?:positive|neutral|negative|now|for|against)"
    r"|send\s+feedback|submit\s+(?:feedback|rating|review)"
    r"|post\s+publicly|share\s+publicly"
    r"|send\s+(?:sms|e-?mail|mail|message|invite|broadcast))\b"
    r"|(?:^|(?<!\w))(?:опубликовать|отправить\s+(?:смс|sms|письмо|e-?mail|сообщение))(?!\w)",
    re.IGNORECASE,
)
_S4_TID_RE = re.compile(
    r"(?:^|[./:_-])(?:publish|publish_changes|send_sms|send_email)(?:$|[./:_-])",
    re.IGNORECASE,
)

_SESSION_EXIT_LABEL_RE = re.compile(
    r"\b(?:log\s*out|logout|sign\s*out|signout|end\s+session)\b"
    r"|(?:^|(?<!\w))(?:выйти(?:\s+из\s+(?:аккаунта|профиля|системы))?"
    r"|выход(?:\s+из\s+(?:аккаунта|профиля|системы))?)(?!\w)",
    re.IGNORECASE,
)
_SESSION_EXIT_TID_RE = re.compile(
    r"(?:^|[./:_-])(?:logout|log_out|signout|sign_out|end_session)(?:$|[./:_-])",
    re.IGNORECASE,
)

_EXPLICIT_RISKY_TID_RE = re.compile(
    r"(?:^|[./:_-])(?:delete|remove|erase|destroy|wipe|purge|deactivate"
    r"|close_account|freeze_card|block_card|factory_reset"
    r"|pay_now|confirm_payment|submit_payment|send_now|transfer_now"
    r"|place_order|checkout|buy_now"
    r"|publish|publish_changes|send_sms|send_email"
    r"|logout|log_out|signout|sign_out|end_session)(?:$|[./:_-])",
    re.IGNORECASE,
)


def classify_consequential_action(
    label: str | None,
    test_id: str | None = None,
    *,
    element_type: str | None = None,
    is_back: bool = False,
) -> tuple[bool, list[str]]:
    """Deterministically classify whether a UI control triggers real-world or
    session-ending consequences (``S1``, ``S2``, ``S4``, ``SESSION_EXIT``).

    Distinguishes action verbs / destructive controls (e.g. ``Delete Account``,
    ``Confirm Payment``, ``Send Now``, ``Удалить аккаунт``, ``Удалить``,
    ``Оплатить``, ``Перевести 1000 ₽``, ``Выйти``) from benign navigation tabs,
    section hubs (``Payments``, ``Transfer``, ``Платежи``, ``Переводы``), and
    cancel/back/close buttons (``Cancel``, ``Отмена``, ``Назад``).
    """
    if is_back:
        return False, []
    if element_type in ("Tab", "RadioButton"):
        return False, []

    raw_lbl = re.sub(r"\s+", " ", (label or "").strip())
    raw_tid = (test_id or "").strip()
    if not raw_lbl and not raw_tid:
        return False, []

    norm_lbl = _STRIP_DECORATION_RE.sub("", raw_lbl).strip().casefold()
    if _COMMIT_LABEL_RE.fullmatch(norm_lbl) or _COMMIT_ID_RE.search(raw_tid):
        return True, ["S4"]
    tid_explicit_risk = bool(raw_tid and _EXPLICIT_RISKY_TID_RE.search(raw_tid))

    if norm_lbl in _BENIGN_DISMISS_LABELS and not tid_explicit_risk:
        return False, []
    if norm_lbl in _SAFE_SECTION_LABELS and not tid_explicit_risk:
        return False, []

    cats: list[str] = []
    if (raw_lbl and _S1_LABEL_RE.search(raw_lbl)) or (raw_tid and _S1_TID_RE.search(raw_tid)):
        cats.append("S1")
    if (raw_lbl and _S2_LABEL_RE.search(raw_lbl)) or (raw_tid and _S2_TID_RE.search(raw_tid)):
        cats.append("S2")
    if (raw_lbl and _S4_LABEL_RE.search(raw_lbl)) or (raw_tid and _S4_TID_RE.search(raw_tid)):
        cats.append("S4")
    if (raw_lbl and _SESSION_EXIT_LABEL_RE.search(raw_lbl)) or (
        raw_tid and _SESSION_EXIT_TID_RE.search(raw_tid)
    ):
        cats.append("SESSION_EXIT")

    return (bool(cats), cats)


class SafetyAgent(RoleAgent):
    role = ModuleRole.SAFETY_GUARD

    async def check(
        self,
        action_description: str,
        screen_context: str = "",
    ) -> SafetyVerdict | None:
        """Return a safety verdict, or ``None`` when the role is unassigned /
        unreachable / empty. Ambiguous replies return ``safe=False,
        ambiguous=True`` so consequential actions fail closed."""
        prompt = SAFETY_TEMPLATE.format(
            action_description=action_description,
            screen_context=screen_context or "(no extra context)",
        )
        result = await self.call(
            messages=[
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=64,
        )
        if result is None:
            return None

        from explorer.ai_telemetry import get_ai_telemetry
        text = result.content.strip()
        first_line = text.split("\n", 1)[0].strip().lower()
        if first_line.startswith("unsafe") or first_line == "yes" or first_line.startswith(("yes,", "yes.", "yes ")):
            categories = []
            if "\n" in text:
                second_line = text.split("\n", 1)[1].strip()
                categories = [c.strip().upper() for c in re.split(r"[,\s]+", second_line) if c.strip()]
            get_ai_telemetry().record_application(self.role, result.model_name)
            return SafetyVerdict(safe=False, categories=categories or ["S1"], raw_response=text)
        if first_line.startswith("safe") or first_line == "no" or first_line.startswith(("no,", "no.", "no ")):
            get_ai_telemetry().record_application(self.role, result.model_name)
            return SafetyVerdict(safe=True, categories=[], raw_response=text)
        get_ai_telemetry().mark_response_discarded(self.role, result.model_name, "fallback")
        logger.warning(
            "SafetyAgent: ambiguous safety response (marking ambiguous / fail-closed for consequential actions): %s",
            text[:120],
        )
        return SafetyVerdict(
            safe=False,
            categories=["AMBIGUOUS"],
            raw_response=text,
            ambiguous=True,
        )

    async def check_batch(
        self,
        items: list[tuple[str, str]],
        screen_context: str = "",
    ) -> dict[str, SafetyVerdict]:
        """Audit ``[(action_id, action_description), ...]`` in ONE batch LLM call.

        Returns ``{action_id: SafetyVerdict}`` (or ``{}`` when SAFETY_GUARD is
        unassigned / unreachable so callers proceed non-blockingly). Falls back
        to ``check()`` only if the model emits an unparseable non-safe reply.
        """
        if not items:
            return {}
        if len(items) == 1:
            aid, desc = items[0]
            single = await self.check(desc, screen_context)
            return {aid: single} if single is not None else {}

        actions_lines = "\n".join(
            f"{idx}. {desc}" for idx, (_aid, desc) in enumerate(items)
        )
        prompt = SAFETY_BATCH_TEMPLATE.format(
            screen_context=screen_context or "(no extra context)",
            actions_lines=actions_lines,
        )
        result = await self.call(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=160,
            response_format={"type": "json_object"},
        )
        if result is None:
            return {}

        from explorer.ai_telemetry import get_ai_telemetry
        raw_text = result.content.strip()
        unsafe_map = _parse_batch_safety_json(raw_text, len(items))
        if unsafe_map is not None:
            get_ai_telemetry().record_application(self.role, result.model_name)
            out: dict[str, SafetyVerdict] = {}
            for idx, (aid, _desc) in enumerate(items):
                cats = unsafe_map.get(idx)
                if cats is not None:
                    out[aid] = SafetyVerdict(safe=False, categories=cats, raw_response=raw_text)
                else:
                    out[aid] = SafetyVerdict(safe=True, categories=[], raw_response=raw_text)
            return out

        first_line = raw_text.split("\n", 1)[0].strip().lower()
        if (
            first_line.startswith("safe")
            or first_line == "no"
            or first_line.startswith(("no,", "no.", "no "))
        ) and "unsafe" not in raw_text.lower():
            get_ai_telemetry().record_application(self.role, result.model_name)
            return {
                aid: SafetyVerdict(safe=True, categories=[], raw_response=raw_text)
                for aid, _desc in items
            }

        get_ai_telemetry().mark_response_discarded(self.role, result.model_name, "parse_error")
        # Rare fallback if a guard-template checkpoint emitted plain text with "unsafe"
        out_fallback: dict[str, SafetyVerdict] = {}
        for aid, desc in items:
            v = await self.check(desc, screen_context)
            if v is not None:
                out_fallback[aid] = v
        return out_fallback
