"""Form filling with Property-Based Testing strategies using Hypothesis."""

from __future__ import annotations

import logging
import re
import string

from hypothesis import strategies as st

from explorer.models import ElementSnapshot

logger = logging.getLogger(__name__)

# When ``test_data`` is supplied for the run, look up these key aliases
# per field type. Never fall back to hardcoded fake credentials or
# placeholder user data — if the operator did not grant a matching entry
# from the vault for this run, form filling returns ``None``.
_TEST_DATA_ALIASES: dict[str, tuple[str, ...]] = {
    "login":    ("user_login", "login", "test_login", "username", "user", "email"),
    "email":    ("email", "user_login", "login", "username"),
    "password": ("password", "pass", "pwd"),
    "phone":    ("phone", "tel", "mobile"),
    "otp":      ("sms_code", "otp", "sms", "verification_code"),
    "name":     ("name", "fullname", "fio", "user"),
    "search":   ("search", "query", "q"),
    "number":   ("number", "amount", "sum", "value"),
    "url":      ("url", "link", "website"),
}

# Field type classification by label/testID keywords. Single source of
# truth across the explorer — anything else that needs to map field
# labels to types must call `classify_field()` rather than maintain its
# own regex table. Patterns are ordered first-match-wins.
FIELD_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("email", re.compile(r"email|mail|e-mail|почта", re.IGNORECASE)),
    ("password", re.compile(r"password|pass|пароль", re.IGNORECASE)),
    ("otp", re.compile(r"sms|смс|код\s+(?:из|подтвержд)|otp|verif\w*\s*code|одноразов", re.IGNORECASE)),
    ("phone", re.compile(r"phone|tel\b|тел\b|телефон|мобильный", re.IGNORECASE)),
    ("login", re.compile(r"\blogin\b|логин|уч[её]тн\w*\s*запис", re.IGNORECASE)),
    ("name", re.compile(r"name|имя|фамилия|фио|lastname|firstname|user.?name", re.IGNORECASE)),
    ("search", re.compile(r"search|поиск|найти|query", re.IGNORECASE)),
    ("number", re.compile(r"number|amount|сумма|количество|число|age|возраст", re.IGNORECASE)),
    ("url", re.compile(r"url|link|ссылка|адрес|website", re.IGNORECASE)),
]


# Field-type categories whose values must never appear unmasked in
# logs or persisted run events. Audit (PER-104 #6) flagged the prior
# behaviour where input values were logged verbatim — exposing the
# workspace's password / API token to anyone with log access.
SENSITIVE_FIELD_TYPES: frozenset[str] = frozenset({"password", "otp"})

# Substring tokens (case-insensitive) that mark a field as sensitive
# even when its classification is "generic". Catches custom labels
# like "API key" or "auth token" that don't hit FIELD_PATTERNS.
_SENSITIVE_LABEL_TOKENS: tuple[str, ...] = (
    "secret", "token", "api_key", "api-key", "apikey",
    "auth", "credential",
    "пароль", "секрет", "токен",
)


def is_sensitive_field(element: ElementSnapshot) -> bool:
    """True if values for this element should be masked in logs.

    Decision order:
      1. classify_field() returns a type from SENSITIVE_FIELD_TYPES
         (today: ``password``).
      2. The element's label or test_id contains any sensitive token
         (``secret``, ``token``, ``api_key`` and friends). Whitespace
         and hyphen/underscore separators are stripped from the
         haystack so "API Key", "api-key", "api_key" all match the
         same ``apikey`` token.
      3. The element exposes itself as a ``SecureTextField`` — iOS's
         own signal that the value is sensitive.
    """
    if classify_field(element) in SENSITIVE_FIELD_TYPES:
        return True
    raw = " ".join(
        filter(None, [element.label, element.test_id])
    ).lower()
    # Normalise separators so "API Key" / "api-key" / "api_key" all
    # collapse to "apikey".
    normalised = "".join(c for c in raw if c.isalnum())
    haystack = normalised + " " + raw  # match both forms
    if any(tok.replace("_", "").replace("-", "") in normalised for tok in _SENSITIVE_LABEL_TOKENS):
        return True
    if any(tok in haystack for tok in _SENSITIVE_LABEL_TOKENS):
        return True
    if element.element_type == "SecureTextField":
        return True
    return False


def redact_value(element: ElementSnapshot, value: str | None) -> str:
    """Return a safe representation of ``value`` for logs / persistence.

    For sensitive fields returns a mask preserving only the length
    (e.g. ``***<8>``) so an operator can still tell "I typed 8
    characters" without leaking the secret. For non-sensitive fields
    returns the value as-is (so log diagnostics stay useful for
    ФИО / phone / search / etc.).
    """
    if value is None:
        return ""
    if not is_sensitive_field(element):
        return value
    return f"***<{len(value)}>"


def classify_field(element: ElementSnapshot) -> str:
    """Classify a text field by its label/testID using heuristics."""
    text_to_check = " ".join(
        filter(None, [element.label, element.test_id, element.value])
    )
    if not text_to_check:
        return "generic"

    for field_type, pattern in FIELD_PATTERNS:
        if pattern.search(text_to_check):
            return field_type

    # Check element type
    if element.element_type == "SecureTextField":
        return "password"

    return "generic"


# Negative / boundary validation probes used ONLY when Property-Based
# Testing (``pbt_enabled=True``) is explicitly turned on by the user.
# Contains ZERO hardcoded fake "valid" credentials or placeholder user
# data — valid/happy-path values come exclusively from the vault
# ``test_data`` entries explicitly selected for the run.
BUILTIN_VARIANTS: dict[str, list[tuple[str, str]]] = {
    "login": [
        ("", "empty"),
        ("a" * 500, "overflow"),
        ("<script>alert(1)</script>", "xss"),
        ("' OR 1=1 --", "sql_injection"),
    ],
    "email": [
        ("", "empty"),
        ("not-an-email", "invalid_format"),
        ("a" * 500 + "@invalid", "overflow"),
        ("<script>alert(1)</script>", "xss"),
        ("' OR 1=1 --", "sql_injection"),
    ],
    "password": [
        ("", "empty"),
        ("ab", "too_short"),
        ("a" * 1000, "overflow"),
        ("<script>alert(1)</script>", "xss"),
        ("' OR 1=1 --", "sql_injection"),
    ],
    "phone": [
        ("", "empty"),
        ("abc", "non_numeric"),
        ("12", "too_short"),
        ("9" * 200, "overflow"),
    ],
    "otp": [
        ("", "empty"),
        ("12", "too_short"),
    ],
    "name": [
        ("", "empty"),
        ("  ", "whitespace_only"),
        ("A", "too_short"),
        ("A" * 1000, "overflow"),
        ("<script>alert(1)</script>", "xss"),
    ],
    "search": [
        ("", "empty"),
        ("<script>alert(1)</script>", "xss"),
        ("' OR 1=1 --", "sql_injection"),
    ],
    "number": [
        ("", "empty"),
        ("abc", "non_numeric"),
        ("-1", "negative"),
        ("0", "zero"),
    ],
    "url": [
        ("", "empty"),
        ("not a url", "invalid_format"),
    ],
    "generic": [
        ("", "empty"),
        ("a" * 1000, "overflow"),
        ("<script>alert(1)</script>", "xss"),
    ],
}


def _norm_key(raw: str) -> str:
    return re.sub(r"[^a-z0-9а-яё]+", "_", raw.strip().lower()).strip("_")


def get_valid_value(
    field_type: str,
    test_data: dict[str, str] | None = None,
    raw_key_hints: tuple[str, ...] = (),
) -> str | None:
    """Resolve the value for a field exclusively from the run's ``test_data``.

    Lookup chain (first match wins):
      1. Direct match on any ``raw_key_hints`` (element ``test_id`` / ``label``)
         against ``test_data`` keys (case- and separator-insensitive).
      2. ``test_data[field_type]`` — exact category match (e.g. ``phone``, ``login``).
      3. ``test_data[alias]`` for each alias in ``_TEST_DATA_ALIASES``.
      4. ``None`` — NEVER invent hardcoded fake logins, phones, emails, or PINs.
    """
    is_secret = field_type in SENSITIVE_FIELD_TYPES

    def _log_value(v: str) -> str:
        return f"***<{len(v)}>" if is_secret else repr(v)

    if test_data:
        norm_map: dict[str, tuple[str, str]] = {
            _norm_key(k): (k, v) for k, v in test_data.items() if k and v is not None
        }
        # 1. Exact/normalized match against explicit element id/label hints.
        for hint in raw_key_hints:
            nh = _norm_key(hint)
            if nh and nh in norm_map:
                orig_k, value = norm_map[nh]
                logger.info(
                    "[form_filler] field=%s source=test_data:%s (hint) value=%s",
                    field_type, orig_k, _log_value(value),
                )
                return value
        # 2. Exact field_type match.
        if field_type in test_data:
            value = test_data[field_type]
            logger.info(
                "[form_filler] field=%s source=test_data:%s value=%s",
                field_type, field_type, _log_value(value),
            )
            return value
        # 3. Alias chain.
        for alias in _TEST_DATA_ALIASES.get(field_type, ()):
            if alias in test_data and alias != field_type:
                value = test_data[alias]
                logger.info(
                    "[form_filler] field=%s source=test_data:%s (alias) value=%s",
                    field_type, alias, _log_value(value),
                )
                return value
        if field_type == "search":
            # Non-credential search bars can use a harmless discovery query even
            # when vault test_data only grants login credentials.
            logger.info(
                "[form_filler] field=search source=discovery_default value='test query'",
            )
            return "test query"
    logger.info(
        "[form_filler] field=%s source=none (no matching test_data granted for this run)",
        field_type,
    )
    return None


def get_test_variants(field_type: str) -> list[tuple[str, str]]:
    """Get all test variants for a field type."""
    return BUILTIN_VARIANTS.get(field_type, BUILTIN_VARIANTS["generic"])


def get_hypothesis_strategy(field_type: str) -> st.SearchStrategy:
    """Return a Hypothesis strategy for generating random test data."""
    match field_type:
        case "email":
            # Generate random valid-ish emails
            return st.builds(
                lambda user, domain: f"{user}@{domain}.com",
                st.text(
                    alphabet=string.ascii_lowercase + string.digits,
                    min_size=1,
                    max_size=20,
                ),
                st.text(
                    alphabet=string.ascii_lowercase,
                    min_size=2,
                    max_size=10,
                ),
            )
        case "password":
            return st.text(min_size=0, max_size=50)
        case "phone":
            return st.builds(
                lambda digits: "+" + digits,
                st.text(alphabet=string.digits, min_size=7, max_size=15),
            )
        case "name":
            return st.text(
                alphabet=string.ascii_letters + " ",
                min_size=0,
                max_size=50,
            )
        case "number":
            return st.integers(min_value=-1000, max_value=10000).map(str)
        case _:
            return st.text(min_size=0, max_size=100)


class FormFiller:
    """Manages test data generation for form fields.

    ``test_data`` (workspace-supplied dict of key→value) is consulted
    by ``get_valid_value_for`` before falling back to BUILTIN_VARIANTS.
    Pass an empty dict (default) to get the legacy behaviour.
    """

    def __init__(
        self,
        test_data: dict[str, str] | None = None,
        pbt_enabled: bool = False,
    ):
        # Cache: element_uid -> field_type
        self._field_types: dict[str, str] = {}
        # Cache: element_uid -> list of variants already tried
        self._tried_variants: dict[str, set[str]] = {}
        # Run-scoped test_data explicitly selected by the user from the vault.
        self.test_data: dict[str, str] = dict(test_data or {})
        self.pbt_enabled: bool = bool(pbt_enabled)

    def classify(self, element: ElementSnapshot) -> str:
        """Classify a field and cache the result."""
        uid = element.uid()
        if uid not in self._field_types:
            self._field_types[uid] = classify_field(element)
        return self._field_types[uid]

    def get_next_variant(
        self, element: ElementSnapshot
    ) -> tuple[str, str] | None:
        """
        Get the next untried variant for this field.
        Valid values come exclusively from ``self.test_data``; negative/boundary
        variants are returned only when ``self.pbt_enabled`` is True.
        """
        uid = element.uid()
        field_type = self.classify(element)

        if uid not in self._tried_variants:
            self._tried_variants[uid] = set()

        if "valid" not in self._tried_variants[uid]:
            self._tried_variants[uid].add("valid")
            valid_val = self.get_valid_value_for(element)
            if valid_val is not None:
                return (valid_val, "valid")

        if not self.pbt_enabled:
            return None

        for value, category in get_test_variants(field_type):
            if category not in self._tried_variants[uid]:
                self._tried_variants[uid].add(category)
                return (value, category)

        return None  # All variants tried

    def get_valid_value_for(self, element: ElementSnapshot) -> str | None:
        """Resolve the happy-path value for ``element`` from ``self.test_data``
        only. Returns ``None`` if no matching vault entry was selected."""
        field_type = self.classify(element)
        hints = tuple(filter(None, (element.test_id, element.label)))
        return get_valid_value(field_type, self.test_data, raw_key_hints=hints)

    def has_untried_variants(self, element: ElementSnapshot) -> bool:
        """Check if there are untried variants for this field."""
        uid = element.uid()
        tried = self._tried_variants.get(uid, set())
        if "valid" not in tried and self.get_valid_value_for(element) is not None:
            return True
        if not self.pbt_enabled:
            return False
        field_type = self.classify(element)
        variants = get_test_variants(field_type)
        return any(cat not in tried for _, cat in variants)
