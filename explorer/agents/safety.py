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


class SafetyAgent(RoleAgent):
    role = ModuleRole.SAFETY_GUARD

    async def check(
        self,
        action_description: str,
        screen_context: str = "",
    ) -> SafetyVerdict | None:
        """Returns a verdict, or ``None`` when the role is unassigned
        (caller proceeds without a safety check — current behaviour
        in environments where safety is intentionally disabled).
        """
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

        text = result.content.strip()
        first_line = text.split("\n", 1)[0].strip().lower()
        if first_line.startswith("unsafe") or first_line == "yes" or first_line.startswith(("yes,", "yes.", "yes ")):
            categories = []
            if "\n" in text:
                second_line = text.split("\n", 1)[1].strip()
                categories = [c.strip().upper() for c in re.split(r"[,\s]+", second_line) if c.strip()]
            return SafetyVerdict(safe=False, categories=categories or ["S1"], raw_response=text)
        if first_line.startswith("safe") or first_line == "no" or first_line.startswith(("no,", "no.", "no ")):
            return SafetyVerdict(safe=True, categories=[], raw_response=text)
        logger.warning(
            "SafetyAgent: ambiguous safety response (defaulting to safe): %s",
            text[:120],
        )
        return SafetyVerdict(safe=True, categories=[], raw_response=text)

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

        raw_text = result.content.strip()
        unsafe_map = _parse_batch_safety_json(raw_text, len(items))
        if unsafe_map is not None:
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
            return {
                aid: SafetyVerdict(safe=True, categories=[], raw_response=raw_text)
                for aid, _desc in items
            }

        # Rare fallback if a guard-template checkpoint emitted plain text with "unsafe"
        out_fallback: dict[str, SafetyVerdict] = {}
        for aid, desc in items:
            v = await self.check(desc, screen_context)
            if v is not None:
                out_fallback[aid] = v
        return out_fallback
