"""Tests for Stage 1B: SemanticActionCache & zero-secret persistence."""

from __future__ import annotations

import asyncio

from explorer.semantic_cache import SemanticActionCache, normalize_goal_signature


def test_semantic_cache_strips_secrets_and_validates_live_elements() -> None:
    async def _run() -> None:
        cache = SemanticActionCache(redis_url="")
        sig = normalize_goal_signature(
            "Авторизуйся под {{user_login}} с кодом {{sms_code}}",
            {"user_login", "sms_code"},
        )
        fp = "screen_fp_auth_debug_menu_1234567890"
        raw_step = [
            {
                "action": "input",
                "action_args": {},
                "element_id": "TextField_20_458",
                "element_label": "Login",
                "value_source": "test_data.user_login",
                "value_literal": "SHOULD_BE_STRIPPED_SECRET",
                "reasoning": "Ввожу логин тестового пользователя",
            }
        ]
        stored = await cache.commit_goal_trace(sig, [(fp, raw_step)])
        assert stored == 1

        # Verify raw secret literal was stripped in memory entry
        mem_val = next(iter(cache._goal_mem.values()))
        assert mem_val["actions"][0]["value_literal"] is None

        live_elements = [
            {"id": "TextField_20_458", "kind": "TextField", "label": "Login", "enabled": True},
            {"id": "doneButton", "kind": "Button", "label": "Готово", "enabled": True},
        ]
        hit = await cache.lookup_goal_decision(
            goal_sig=sig,
            structural_fp=fp,
            elements=live_elements,
            visited_on_screen=set(),
            available_test_data={"user_login": "other_user", "sms_code": "1111"},
        )
        assert hit is not None
        assert hit["_from_semantic_cache"] is True
        assert hit["actions"][0]["value_source"] == "test_data.user_login"

        # If already visited on this screen in current run -> must miss so agent doesn't loop
        miss_visited = await cache.lookup_goal_decision(
            goal_sig=sig,
            structural_fp=fp,
            elements=live_elements,
            visited_on_screen={("input", "TextField_20_458")},
            available_test_data={"user_login": "other_user", "sms_code": "1111"},
        )
        assert miss_visited is None

        # If target element is disabled -> must miss
        disabled_elements = [
            {"id": "TextField_20_458", "kind": "TextField", "label": "Login", "enabled": False},
        ]
        miss_disabled = await cache.lookup_goal_decision(
            goal_sig=sig,
            structural_fp=fp,
            elements=disabled_elements,
            visited_on_screen=set(),
            available_test_data={"user_login": "other_user", "sms_code": "1111"},
        )
        assert miss_disabled is None

        # Self-healing invalidation
        await cache.invalidate_goal_decision(sig, fp)
        after_inv = await cache.lookup_goal_decision(
            goal_sig=sig,
            structural_fp=fp,
            elements=live_elements,
            visited_on_screen=set(),
            available_test_data={"user_login": "other_user", "sms_code": "1111"},
        )
        assert after_inv is None

    asyncio.run(_run())
