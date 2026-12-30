"""Dedicated Grounding Verifier role agent (ModuleRole.GROUNDING_VERIFIER).

Validates candidate UI grounding actions against screen context using its
own assigned model endpoint (strict 1-role-1-agent isolation).
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from explorer.agents.base import RoleAgent
from explorer.role_resolver import ModuleRole

logger = logging.getLogger("explorer.agents.verifier")

VERIFIER_SYSTEM = """Ты — верификатор заземления действий UI-агента.
Проверь, соответствует ли действие и целевое описание элемента текущему экрану.
Верни строго JSON:
{
  "verified": true | false,
  "confidence": 0.0-1.0,
  "reason": "<кратко>"
}"""


@dataclass
class VerificationVerdict:
    verified: bool
    confidence: float
    reason: str


class GroundingVerifierAgent(RoleAgent):
    role = ModuleRole.GROUNDING_VERIFIER

    async def verify(
        self,
        action_description: str,
        screen_context: str = "",
    ) -> VerificationVerdict | None:
        user_msg = (
            f"Действие для проверки: {action_description}\n"
            f"Контекст экрана:\n{screen_context[:1500]}"
        )
        result = await self.call(
            messages=[
                {"role": "system", "content": VERIFIER_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
            max_tokens=128,
            response_format={"type": "json_object"},
        )
        if result is None:
            return None
        from explorer.ai_telemetry import get_ai_telemetry
        txt = re.sub(r"^```(?:json)?\s*", "", result.content.strip())
        txt = re.sub(r"\s*```$", "", txt)
        try:
            parsed = json.loads(txt)
            if not isinstance(parsed, dict):
                get_ai_telemetry().mark_response_discarded(self.role, result.model_name, "parse_error")
                return None
        except json.JSONDecodeError:
            get_ai_telemetry().mark_response_discarded(self.role, result.model_name, "parse_error")
            return None
        get_ai_telemetry().record_application(self.role, result.model_name)
        return VerificationVerdict(
            verified=bool(parsed.get("verified", True)),
            confidence=float(parsed.get("confidence", 0.8)),
            reason=str(parsed.get("reason", "")),
        )
