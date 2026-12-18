"""Hierarchical sub-goal decomposition for composite / conditional business goals.

When a user writes a multi-phase or conditional scenario goal (for example:
  - "Perform operation X between two items; if the second item does not exist,
     create it first; then verify X succeeded"
  - "Send a message to a contact; if the contact is missing, add them first"
  - or when a single-level goal stalls because an implicit precondition on the
    current screen is not yet met),
executing the entire paragraph as a flat loop on the current screen causes the
agent to keep poking local controls instead of stepping back to satisfy the
missing precondition first.

This module provides a general, app-agnostic SubGoalPlanner that:
  1. Detects composite / conditional goals via lightweight linguistic markers
     (or triggers on mid-goal coverage stall).
  2. Queries the Planner LLM with the live screen element tree to check whether
     all preconditions are already satisfied on screen or whether the goal
     must be decomposed into 2..4 ordered sub-goals.
  3. Produces a bounded queue of `SubGoal` phases; as each phase reaches its
     own `expected_outcome`, `ScenarioRunner` resets per-phase loop/visit
     counters (so navigating back to a previously visited screen after creating
     a missing entity is never penalized as a loop!) and advances to the next
     phase until the parent goal is verified complete.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from explorer.goal_schema import build_elements_block

logger = logging.getLogger("explorer.planning.subgoals")

MAX_SUBGOALS = 4

_CONDITIONAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\bесли\s+[^\n.!?]{0,65}\b(?:нет|отсутств\w*|не\s+найден\w*|не\s+создан\w*|не\s+открыт\w*|пуст\w*)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bпри\s+отсутствии\b", re.IGNORECASE),
    re.compile(r"\bif\s+(?:there\s+is\s+no|not|missing|none|empty)\b", re.IGNORECASE),
    re.compile(r"\bunless\b", re.IGNORECASE),
)


@dataclass(frozen=True)
class SubGoal:
    title: str
    goal: str
    expected_outcome: str


SUBGOAL_PLAN_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "subgoal_plan",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["needs_decomposition", "reason", "subgoals"],
            "properties": {
                "needs_decomposition": {"type": "boolean"},
                "reason": {"type": "string"},
                "subgoals": {
                    "type": "array",
                    "maxItems": MAX_SUBGOALS,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["title", "goal", "expected_outcome"],
                        "properties": {
                            "title": {"type": "string"},
                            "goal": {"type": "string"},
                            "expected_outcome": {"type": "string"},
                        },
                    },
                },
            },
        },
    },
}


def has_composite_or_conditional_clauses(goal_description: str) -> bool:
    """Return True when a goal description contains conditional preconditions
    (e.g. 'если второго счёта нет — создай его сам')."""
    text = (goal_description or "").strip()
    if len(text) < 35:
        return False
    for pat in _CONDITIONAL_PATTERNS:
        if pat.search(text):
            return True
    return False


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    cleaned = (raw or "").strip()
    if not cleaned:
        return None
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
    return None


async def plan_subgoals(
    *,
    llm_client: Any,
    parent_goal: str,
    parent_expected_outcome: str,
    elements: list[dict[str, Any]],
    stuck_history: list[str] | None = None,
    supports_json_schema: bool = True,
    screenshot_b64: str | None = None,
    known_app_screens: list[str] | None = None,
) -> tuple[list[SubGoal], str]:
    """Inspect the live screen + session navigation landmarks + composite goal and return `(subgoals, reason)`.

    Returns `([], reason)` when no decomposition is needed (all preconditions
    are already present on screen and the goal can be completed directly).
    """
    if llm_client is None or not (parent_goal or "").strip():
        return [], "no_llm_or_empty_goal"

    elements_block, _ = build_elements_block(elements or [])
    stuck_section = ""
    if stuck_history:
        joined = "\n".join(f"  - {line}" for line in stuck_history[-6:])
        stuck_section = (
            "\nПоследние попытки агента (застрял / нет прогресса на текущем экране):\n"
            f"{joined}\n"
        )
    landmarks_section = ""
    if known_app_screens:
        lm_lines = "\n".join(f"  - {line}" for line in known_app_screens[-8:])
        landmarks_section = (
            "\nУже известные экраны и разделы приложения из предыдущих шагов сессии:\n"
            f"{lm_lines}\n"
        )

    system_prompt = (
        "Ты — иерархический планировщик задач мобильного QA-агента. "
        "Твоя задача — проанализировать общую цель пользователя, текущий экран (и приложенный скриншот) "
        "а также уже известные разделы приложения из текущей сессии, проверить, все ли предусловия "
        "для выполнения операции уже соблюдены, и при необходимости разбить цель на 2–4 последовательные самодостаточные подцели.\n"
        "Правила:\n"
        "1. Внимательно проверь предусловия по текущему экрану и по известным экранам сессии: если цель содержит условие "
        "(например, «если второго объекта/счёта/контакта/папки нет — создай его сам»), проверь, "
        "действительно ли у пользователя уже открыты ДВА собственных внутренних объекта/счёта. "
        "ВАЖНО: внешнее пополнение («Со счёта в другом банке», «Выбрать другой банк», СБП, чужая карта) "
        "КАТЕГОРИЧЕСКИ НЕ считается вторым собственным счётом! Если на главном экране в истории сессии был виден "
        "только один собственный счёт (или в шторке выбора виден только 1 свой счёт + «Со счёта в другом банке»), "
        "значит второго собственного счёта ЕЩЁ НЕТ и его необходимо сначала открыть!\n"
        "2. Если второго объекта/счёта ещё нет (или на текущем экране только пустые слоты «Выберите свой счёт», "
        "а по известным экранам сессии на главном экране был только один счёт и кнопка создания вроде «Новый продукт» / «Все мои продукты»), "
        "обязательно установи `needs_decomposition: true` и построй чёткую цепочку подцелей:\n"
        "   - Подцель 1: проверить наличие двух собственных счетов (например, нажав верхний слот выбора счёта на текущем экране или открыв «Все мои продукты» на главном экране), "
        "и если собственный счёт пока только один — перейти на вкладку «Главный» → «Все мои продукты» → «Новый продукт» → «Счета» → «В рублях или валюте, Для повседневных операций» → «Открыть счёт» "
        "(НЕ выбирай «Цифровой рубль», «Для сбора денег», «Брокерский счёт» или «Золотая копилка» — нужен обычный текущий счёт в рублях!). "
        "ОБЯЗАТЕЛЬНО формулируй `expected_outcome` первой подцели через ИЛИ: "
        "«Видны два или более собственных счёта пользователя ИЛИ открыт экран подтверждения «Текущий счёт открыт»».\n"
        "   - Подцель 2: перейти к переводу между собственными счетами (вкладка «Платежи» / «Переводы» → «Между счетами»): "
        "КРИТИЧЕСКИ ВАЖНО — в качестве счёта СПИСАНИЯ (верхний блок «Счёт списания») ВСЕГДА выбирай собственный счёт с ПОЛОЖИТЕЛЬНЫМ балансом, достаточным для перевода (НЕ выбирай счёт с балансом 0 ₽ для списания!), "
        "а в качестве счёта ПОПОЛНЕНИЯ / зачисления (нижний блок «Счёт пополнения») выбирай ДРУГОЙ собственный счёт (например, счёт с балансом 0 ₽); "
        "КАТЕГОРИЧЕСКИ НЕ формулируй цель как «со второго счёта на первый», если на втором счёте 0 ₽, и НЕ выбирай «Выбрать другой банк» / СБП! "
        "Затем введи требуемую сумму в поле суммы и нажми кнопку подтверждения перевода («Перевести») "
        "(expected_outcome: «Перевод подтверждён и выполнен: отображается экран успешного завершения перевода («Перевод выполнен» / чек операции)»).\n"
        "   - Подцель 3 (если в цели требуется проверка результата / изменение сумм): убедиться на экране успеха или "
        "на экране счетов/главном экране, что перевод выполнен и балансы счетов изменились.\n"
        "3. Если все предусловия ДОСТОВЕРНО уже выполнены (оба собственных внутренних объекта/счёта уже созданы и видны) "
        "и цель выполняется в 1 фазу без ухода в другие разделы — верни `needs_decomposition: false` и `subgoals: []`.\n"
        "4. Формулируй `goal` и `expected_outcome` каждой подцели конкретно и однозначно. "
        "`expected_outcome` последней подцели обязан полностью удовлетворять итоговому ожидаемому результату общей цели.\n"
        "Отвечай строго валидным JSON по схеме."
    )

    user_prompt = (
        f"Общая цель: {parent_goal}\n"
        f"Итоговый ожидаемый результат: {parent_expected_outcome or 'Цель полностью выполнена'}\n"
        f"{landmarks_section}"
        f"{stuck_section}\n"
        f"Текущий экран (доступные элементы):\n{elements_block}\n\n"
        "Нужна ли декомпозиция на последовательные подцели с учётом текущего экрана и известных экранов сессии?"
    )

    chat_kwargs: dict[str, Any] = {
        "system": system_prompt,
        "user": user_prompt,
        "max_tokens": 520,
        "temperature": 0.2,
    }
    if screenshot_b64:
        chat_kwargs["images"] = [screenshot_b64]
    if supports_json_schema:
        chat_kwargs["response_format"] = SUBGOAL_PLAN_SCHEMA

    try:
        raw_resp = await llm_client.chat(**chat_kwargs)
    except TypeError:
        # Fallback for fake/minimal LLMClient test doubles that don't accept images/response_format
        fallback_kwargs = {k: v for k, v in chat_kwargs.items() if k != "images"}
        try:
            raw_resp = await llm_client.chat(**fallback_kwargs)
        except TypeError:
            try:
                raw_resp = await llm_client.chat(
                    system=system_prompt,
                    user=user_prompt,
                    max_tokens=520,
                )
            except Exception as exc:
                logger.warning("[subgoals] LLM decomposition call failed: %s", exc)
                return [], f"llm_error: {exc}"
        except Exception as exc:
            logger.warning("[subgoals] LLM decomposition call failed: %s", exc)
            return [], f"llm_error: {exc}"
    except Exception as exc:
        logger.warning("[subgoals] LLM decomposition call failed: %s", exc)
        return [], f"llm_error: {exc}"

    parsed = _extract_json_object(raw_resp or "")
    if not parsed:
        return [], "unparseable_response"

    if not parsed.get("needs_decomposition"):
        return [], str(parsed.get("reason") or "direct_execution")

    raw_items = parsed.get("subgoals")
    if not isinstance(raw_items, list) or len(raw_items) < 2:
        return [], "fewer_than_two_subgoals"

    subgoals: list[SubGoal] = []
    for item in raw_items[:MAX_SUBGOALS]:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        goal = str(item.get("goal") or "").strip()
        exp = str(item.get("expected_outcome") or "").strip()
        if goal:
            subgoals.append(
                SubGoal(
                    title=title or goal[:60],
                    goal=goal,
                    expected_outcome=exp or parent_expected_outcome or "Подцель выполнена",
                )
            )

    if len(subgoals) < 2:
        return [], "insufficient_valid_subgoals"

    reason = str(parsed.get("reason") or "Цель разбита на последовательные подцели").strip()
    return subgoals, reason
