"""PER-196: Planner agent.

Ranks UI elements on a screen and suggests the next action. Used by
the hot path inside ``llm_loop`` (formerly the inline llm_client
call). The system prompt and JSON schema match what
``goal_decide`` expects so downstream parsers don't have to change.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from explorer.agents.base import RoleAgent, RoleAgentResult
from explorer.role_resolver import ModuleRole

logger = logging.getLogger("explorer.agents.planner")


SYSTEM_PROMPT = """Ты — автоматизированный тестировщик мобильных приложений.
На каждом шаге получаешь скрин и список элементов экрана. Выбери ОДИН
элемент, который имеет смысл тапнуть прямо сейчас для прохождения сценария.

Отвечай строго JSON:
{
  "action": "tap" | "tap_at" | "input" | "wait",
  "element_id": "<id из списка элементов>" | null,
  "target_description": "<краткое описание для grounder если action=tap_at>" | null,
  "value": "<текст для input>" | null,
  "reasoning": "<одно предложение>"
}

Правила:
- НИКОГДА не тапай контейнерные элементы (root view, screen, page и т.п.)
- Если кнопка визуально видна но её нет в списке — используй tap_at с target_description
- Если экран загружается — action="wait"
"""


class PlannerAgent(RoleAgent):
    role = ModuleRole.PLANNER

    async def decide(
        self,
        screen_description: str,
        history_block: str = "",
        elements_block: str = "",
    ) -> dict | None:
        """Return a parsed plan dict, or ``None`` if the role is unassigned
        or the model returned junk.

        Caller (the legacy llm_loop / scenario_runner code) decides
        whether to use this dict or fall back to its own LLM call.
        """
        user_msg = "\n".join(
            part for part in [screen_description, elements_block, history_block] if part
        )
        result = await self.call(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            max_tokens=512,
            response_format={"type": "json_object"},
        )
        if result is None:
            return None
        return _safe_json_parse(result)

    async def choose_unexplored(
        self,
        screen_name: str,
        screen_context: str,
        candidates_lines: list[str],
        recent_history: list[str],
    ) -> tuple[int, str] | None:
        """Fast per-step Full-AI selector over unexplored elements on the current screen.

        Returns ``(candidate_index, russian_reasoning)`` or ``None`` on error.
        """
        ctx_suffix = f" ({screen_context})" if screen_context else ""
        hist_block = "\n".join(recent_history[-6:]) if recent_history else "(начало обхода)"
        elems_block = "\n".join(candidates_lines[:30])
        sys_prompt = (
            "Ты — ИИ-планировщик обхода мобильного приложения. "
            "Выбери индекс (index) наиболее перспективного НЕИССЛЕДОВАННОГО элемента "
            "для следующего шага (сначала ключевые вкладки, формы, кнопки разделов и действий) "
            "и дай краткое обоснование в 1 предложении на русском языке. "
            'Отвечай строго JSON: {"index": 0, "reason": "..."}'
        )
        user_msg = (
            f"Экран: «{screen_name}»{ctx_suffix}\n"
            f"Доступные неисследованные элементы:\n{elems_block}\n"
            f"Последние шаги:\n{hist_block}"
        )
        result = await self.call(
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.2,
            max_tokens=96,
            response_format={"type": "json_object"},
        )
        if result is None:
            return None
        parsed = _safe_json_parse(result)
        if not parsed:
            return None
        raw_idx = parsed.get("index", parsed.get("element_index"))
        try:
            idx = int(raw_idx)
        except (TypeError, ValueError):
            return None
        reason = str(parsed.get("reason") or parsed.get("reasoning") or "").strip()
        return idx, reason

    async def plan_screen(
        self,
        screen_name: str,
        screen_context: str,
        candidates_lines: list[str],
        recent_history: list[str],
    ) -> list[tuple[int, str]] | None:
        """Batch-rank unexplored elements on a screen in ONE ultra-compact call.

        Emits ~25–40 tokens (`{"order": [0, 2, 1], "goal": "..."}`) so gemma-4-e4b
        finishes in ~0.35 s inside background prefetch instead of timing out at 3.5 s.
        """
        ctx_suffix = f" ({screen_context})" if screen_context else ""
        hist_block = "\n".join(recent_history[-3:]) if recent_history else "(начало)"
        elems_block = "\n".join(candidates_lines[:20])
        sys_prompt = (
            "Ты — ИИ-планировщик обхода мобильного приложения. "
            "Упорядочи индексы доступных НЕИССЛЕДОВАННЫХ элементов от наиболее важных "
            "(формы входа, основные разделы, вкладки, карточки) к второстепенным "
            "и укажи краткую цель экрана (4-8 слов на русском языке). "
            'Отвечай строго компактным JSON: {"order": [0, 1, 2], "goal": "..."}'
        )
        user_msg = (
            f"Экран: «{screen_name}»{ctx_suffix}\n"
            f"Элементы:\n{elems_block}\n"
            f"История:\n{hist_block}"
        )
        result = await self.call(
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.1,
            max_tokens=96,
            response_format={"type": "json_object"},
        )
        if result is None:
            return None
        parsed = _safe_json_parse(result)
        if not parsed:
            return None
        order = parsed.get("order")
        if isinstance(order, list):
            goal = str(parsed.get("goal") or parsed.get("reason") or "").strip()
            out_compact: list[tuple[int, str]] = []
            seen_compact: set[int] = set()
            for raw in order:
                try:
                    idx = int(raw)
                except (TypeError, ValueError):
                    continue
                if idx in seen_compact:
                    continue
                seen_compact.add(idx)
                out_compact.append((idx, goal))
            if out_compact:
                return out_compact
        items = parsed.get("plan")
        if not isinstance(items, list):
            return None
        out: list[tuple[int, str]] = []
        seen: set[int] = set()
        for it in items:
            if not isinstance(it, dict):
                continue
            try:
                idx = int(it.get("index"))
            except (TypeError, ValueError):
                continue
            if idx in seen:
                continue
            seen.add(idx)
            out.append((idx, str(it.get("reason") or "").strip()))
        return out or None


def _safe_json_parse(result: RoleAgentResult) -> dict | None:
    """Strip code fences and parse JSON. None on failure."""
    text = result.content.strip()
    # llama-server with grammar usually returns clean JSON; without
    # grammar some models wrap in ```json blocks. Strip them.
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        logger.warning("Planner JSON parse failed (%s): %s", exc, text[:200])
        return None
    if not isinstance(parsed, dict):
        logger.warning("Planner returned non-object JSON: %s", text[:200])
        return None
    return parsed
