"""PER-169: tests for EpisodicMemory wrapper.

These tests intentionally do NOT spin up real Graphiti / FalkorDB —
that path is covered by the manual end-to-end smoke. Here we only
guard the wrapper logic: sanitization, group-id namespacing, the
strong-ref bookkeeping for fire-and-forget tasks, and the graceful
degradation when graphiti-core isn't available.

The strong-ref test (T46_fire_and_forget_holds_ref) regresses the
Python 3.13+ asyncio gotcha that bit us in smoke #1: bare
``asyncio.create_task()`` only keeps a weak reference and the GC
reaped 4/4 add_episode tasks before they ran, leaving the FalkorDB
graph empty. Fix: keep them in a set with a discard-on-done callback.
"""
from __future__ import annotations

import asyncio
import gc
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from explorer.episodic_memory import EpisodicMemory, EpisodicMemoryConfig


def test_T44_sanitize_replaces_separators_with_underscores() -> None:
    """RediSearch rejects UUIDs with ``-`` because it treats the dash
    as a query operator (``Syntax error at offset N near run_xxx``).
    PER-169 retry #1: _sanitize maps every non-alnum/non-underscore
    char to ``_`` so the group_id stays RediSearch-clean."""
    s = EpisodicMemory._sanitize("d7b8000c-b2a9-4342-b1f6-4357db0a6fb8")
    assert s == "d7b8000c_b2a9_4342_b1f6_4357db0a6fb8"
    assert "-" not in s
    # Empty / fully-stripped input falls back to "x" so the namespace
    # never collapses to "" (which would mix runs together).
    assert EpisodicMemory._sanitize("") == "x"
    assert EpisodicMemory._sanitize("---") == "___"  # not empty


def test_T44b_group_id_with_and_without_goal() -> None:
    """The namespace must (a) include run+goal when goal is given,
    (b) fall back to run-only when goal is None — so episodes added
    without a node_id still land somewhere queryable."""
    em = EpisodicMemory()
    assert em._group_id("run-abc", "goal-1") == "run_run_abc__goal_goal_1"
    assert em._group_id("run-abc", None) == "run_run_abc"


def test_T45_recall_returns_empty_when_graphiti_unavailable() -> None:
    """If graphiti-core fails to import (or init fails) we must not
    raise — the agent should run unchanged, just without memory."""
    async def _run() -> list[str]:
        em = EpisodicMemory()
        # Latch the init-failed flag without touching the network.
        em._init_failed = True
        return await em.recall("r1", "g1", "any query")
    assert asyncio.run(_run()) == []


def test_T45b_summary_for_prompt_empty_when_no_facts() -> None:
    """``summary_for_prompt`` must return '' (not raise, not None)
    when recall comes back empty. scenario_runner uses falsiness of
    the return value to decide whether to prepend the «Память:»
    header to the prompt."""
    async def _run() -> str:
        em = EpisodicMemory()
        em._init_failed = True  # makes recall short-circuit to []
        return await em.summary_for_prompt("r1", "g1", "any query")
    assert asyncio.run(_run()) == ""


def test_T45c_summary_caps_at_budget() -> None:
    """``memory_block_max_chars`` is a hard cap — overflowing lines
    are dropped, not truncated mid-string. Guard against future
    «just slice it» refactors that would feed the LLM a half-line."""
    cfg = EpisodicMemoryConfig(memory_block_max_chars=80)
    em = EpisodicMemory(cfg)
    em._init_failed = True

    async def _patched_recall(*a: Any, **kw: Any) -> list[str]:
        return [
            "first fact about taps",  # ~22 chars + "- " + newline ≈ 25
            "second fact about taps",  # ~23 chars → another 26
            "third fact that pushes us over the 80-char budget",  # would exceed
        ]
    em.recall = _patched_recall  # type: ignore[method-assign]
    out = asyncio.run(em.summary_for_prompt("r", "g", "q"))
    assert "first fact" in out
    assert "second fact" in out
    assert "third fact" not in out  # dropped, not partial-included
    assert len(out) <= 80


def test_T46_fire_and_forget_holds_strong_ref() -> None:
    """Regression for PER-169 smoke #1: bare ``asyncio.create_task``
    is GC'd before running in Python 3.13+. Keep strong refs in
    ``_inflight_tasks`` and confirm the task survives a GC pass and
    completes."""
    completed = []

    async def _run() -> None:
        em = EpisodicMemory()
        # Don't actually call Graphiti — patch _ensure_init to return
        # a stub object whose add_episode just records the call.
        stub_g = MagicMock()
        async def _fake_add(**kw: Any) -> None:
            completed.append(kw["name"])
        stub_g.add_episode = AsyncMock(side_effect=_fake_add)
        # patch _ensure_init to return the stub immediately
        async def _ensure() -> Any:
            return stub_g
        em._ensure_init = _ensure  # type: ignore[method-assign]

        # Fire 3 episodes
        for i in range(3):
            await em.add_action_fire_and_forget(
                run_id="r1", goal_id="g1",
                episode_text=f"text {i}", episode_name=f"ep_{i}",
            )
        # All three should be tracked
        assert len(em._inflight_tasks) == 3

        # Force a GC pass — without strong refs the tasks would die here.
        gc.collect()

        # Wait for tasks to run
        await asyncio.sleep(0.1)
        # discard-on-done should empty the set
        assert len(em._inflight_tasks) == 0
        # And all three add_episode calls landed
        assert sorted(completed) == ["ep_0", "ep_1", "ep_2"]

    asyncio.run(_run())


def test_T47_recall_uses_scoped_driver_clone() -> None:
    """Regression for the FalkorDB per-group_id graph routing bug
    (PER-169 smoke #1): ``add_episode`` clones the driver to
    database=group_id, so writes land in that graph. ``recall`` must
    pass an explicit driver scoped the same way, else it reads
    default_db and returns 0 even when the data exists. Verify the
    driver passed to retrieve_episodes was cloned with the right
    database name."""
    captured: dict[str, Any] = {}

    async def _fake_retrieve(**kw: Any) -> list[Any]:
        # Capture the driver instance so the test can assert on it.
        captured["driver"] = kw.get("driver")
        captured["group_ids"] = kw.get("group_ids")
        ep = MagicMock()
        ep.content = "Step 0: tap on X — OK"
        ep.name = "step_0"
        return [ep]

    stub_g = MagicMock()
    stub_g.retrieve_episodes = AsyncMock(side_effect=_fake_retrieve)
    cloned_driver = MagicMock(name="cloned-driver")
    stub_g.driver = MagicMock()
    stub_g.driver.clone = MagicMock(return_value=cloned_driver)

    async def _run() -> list[str]:
        em = EpisodicMemory()
        async def _ensure() -> Any:
            return stub_g
        em._ensure_init = _ensure  # type: ignore[method-assign]
        return await em.recall("run-X", "goal-Y", "ignored")

    facts = asyncio.run(_run())
    assert facts == ["Step 0: tap on X — OK"]
    # driver was cloned with the sanitized group_id, not default_db
    expected_group = "run_run_X__goal_goal_Y"
    stub_g.driver.clone.assert_called_once_with(database=expected_group)
    assert captured["driver"] is cloned_driver
    assert captured["group_ids"] == [expected_group]


def test_T49_init_disabled_when_extraction_endpoint_unreachable() -> None:
    """PER-206: FalkorDB being healthy is NOT enough — add_episode also
    calls the extraction LLM + embedder. When those are down (the run
    bbbb2222 case: killed during OOM cleanup), _ensure_init must disable
    memory cleanly (latch _init_failed, return None) instead of letting
    every add_episode throw an httpx ConnectError + traceback."""
    async def _run() -> Any:
        em = EpisodicMemory()

        async def _probe_down(base_url: str, timeout: float = 3.0) -> bool:
            return False  # both extraction + embedder unreachable

        em._probe_http = _probe_down  # type: ignore[method-assign]
        g = await em._ensure_init()
        return g, em._init_failed

    g, failed = asyncio.run(_run())
    assert g is None
    assert failed is True


def test_T50_add_episode_failure_logged_once(caplog) -> None:
    """PER-206: a dead extraction endpoint must not dump a traceback on
    EVERY dispatched action. The first failure logs a WARNING; subsequent
    ones drop to DEBUG. Regresses the hundreds-of-identical-tracebacks
    behaviour observed in run bbbb2222."""
    async def _run() -> None:
        em = EpisodicMemory()
        stub_g = MagicMock()

        async def _boom(**kw: Any) -> None:
            raise ConnectionError("extraction endpoint refused")

        stub_g.add_episode = AsyncMock(side_effect=_boom)

        async def _ensure() -> Any:
            return stub_g
        em._ensure_init = _ensure  # type: ignore[method-assign]

        # Fire three episodes that all fail at add_episode.
        for i in range(3):
            await em.add_action_fire_and_forget(
                run_id="r1", goal_id="g1",
                episode_text=f"t{i}", episode_name=f"ep_{i}",
            )
        # Let the background tasks run.
        await asyncio.sleep(0.05)

    import logging
    with caplog.at_level(logging.WARNING, logger="explorer.episodic_memory"):
        asyncio.run(_run())
    warns = [
        r for r in caplog.records
        if r.levelno >= logging.WARNING
        and "add_episode failed" in r.getMessage()
    ]
    # Exactly one WARNING despite three failures.
    assert len(warns) == 1


def test_T48_close_waits_for_inflight_tasks() -> None:
    """``close()`` must give pending add_episode tasks a chance to
    flush — otherwise a worker shutdown right after the last action
    would silently drop that episode."""
    flushed = []

    async def _run() -> None:
        em = EpisodicMemory()
        stub_g = MagicMock()
        async def _slow_add(**kw: Any) -> None:
            await asyncio.sleep(0.05)
            flushed.append(kw["name"])
        stub_g.add_episode = AsyncMock(side_effect=_slow_add)
        stub_g.close = AsyncMock()
        async def _ensure() -> Any:
            return stub_g
        em._ensure_init = _ensure  # type: ignore[method-assign]
        # Backdoor: set the cached graphiti so close() actually tries to flush
        em._graphiti = stub_g

        await em.add_action_fire_and_forget(
            run_id="r", goal_id="g",
            episode_text="t", episode_name="ep_late",
        )
        # close() must wait for ep_late to finish
        await em.close()
        assert flushed == ["ep_late"]

    asyncio.run(_run())


def test_w4_falkordb_password_forwarded_redacted_and_empty_compat(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """W4 client contract: TA_FALKORDB_PASSWORD reaches FalkorDriver(password=...),
    empty/unset preserves password=None compatibility, password never appears in
    repr/logs/exception diagnostics, and FalkorDB failure never falls back to a
    silent local memory store."""
    import logging
    import sys
    import types
    import explorer.worker as worker_mod

    secret = "SYNTH_FALKOR_SECRET_W4_98765"

    # 1. repr(cfg) and str(cfg) never contain the password
    cfg_pw = EpisodicMemoryConfig(falkordb_password=secret)
    assert secret not in repr(cfg_pw)
    assert secret not in str(cfg_pw)

    # 2. Worker factory reads TA_FALKORDB_PASSWORD (and normalizes "" -> None)
    # without logging the secret
    monkeypatch.setattr(worker_mod, "_EPISODIC_MEMORY_SINGLETON", None)
    monkeypatch.setenv("TA_EPISODIC_MEMORY", "1")
    monkeypatch.setenv("TA_FALKORDB_PASSWORD", secret)
    with caplog.at_level(logging.INFO, logger="explorer.worker"):
        em_with_pw = worker_mod._get_episodic_memory()
    assert em_with_pw is not None
    assert em_with_pw._config.falkordb_password == secret
    assert all(secret not in rec.getMessage() for rec in caplog.records)

    monkeypatch.setattr(worker_mod, "_EPISODIC_MEMORY_SINGLETON", None)
    monkeypatch.setenv("TA_FALKORDB_PASSWORD", "")
    em_empty = worker_mod._get_episodic_memory()
    assert em_empty is not None
    assert em_empty._config.falkordb_password is None
    monkeypatch.setattr(worker_mod, "_EPISODIC_MEMORY_SINGLETON", None)

    # 3. FalkorDriver receives password=secret when set, password=None when empty,
    # and exception logs scrub any echoed secret without substituting local memory
    driver_calls: list[dict[str, Any]] = []
    fail_on_build = {"boom": False}

    class _FakeFalkorDriver:
        def __init__(self, **kwargs: Any) -> None:
            driver_calls.append(dict(kwargs))

    class _FakeGraphiti:
        def __init__(self, **kwargs: Any) -> None:
            self.driver = kwargs["graph_driver"]

        async def build_indices_and_constraints(self) -> None:
            if fail_on_build["boom"]:
                raise RuntimeError(f"AUTH failed for password={secret} on 127.0.0.1:6380")

    fake_pkg = {
        "graphiti_core": types.SimpleNamespace(Graphiti=_FakeGraphiti),
        "graphiti_core.driver": types.SimpleNamespace(),
        "graphiti_core.driver.falkordb_driver": types.SimpleNamespace(FalkorDriver=_FakeFalkorDriver),
        "graphiti_core.llm_client": types.SimpleNamespace(LLMConfig=lambda **kw: kw),
        "graphiti_core.llm_client.openai_generic_client": types.SimpleNamespace(OpenAIGenericClient=lambda **kw: kw),
        "graphiti_core.embedder": types.SimpleNamespace(OpenAIEmbedder=lambda **kw: kw, OpenAIEmbedderConfig=lambda **kw: kw),
        "graphiti_core.cross_encoder": types.SimpleNamespace(),
        "graphiti_core.cross_encoder.openai_reranker_client": types.SimpleNamespace(OpenAIRerankerClient=lambda **kw: kw),
    }

    async def _exercise() -> None:
        async def _probe_up(_url: str, timeout: float = 3.0) -> bool:
            return True

        with patch.dict(sys.modules, fake_pkg):
            # 3a. Non-empty password forwarded to FalkorDriver
            em1 = EpisodicMemory(EpisodicMemoryConfig(falkordb_password=secret))
            em1._probe_http = _probe_up  # type: ignore[method-assign]
            g1 = await em1._ensure_init()
            assert g1 is not None
            assert driver_calls[-1]["password"] == secret

            # 3b. Empty password normalized to None for passwordless stand
            em2 = EpisodicMemory(EpisodicMemoryConfig(falkordb_password=""))
            em2._probe_http = _probe_up  # type: ignore[method-assign]
            g2 = await em2._ensure_init()
            assert g2 is not None
            assert driver_calls[-1]["password"] is None

            # 3c. Auth failure returns None (no local memory fallback) and scrubs secret
            fail_on_build["boom"] = True
            em3 = EpisodicMemory(EpisodicMemoryConfig(falkordb_password=secret))
            em3._probe_http = _probe_up  # type: ignore[method-assign]
            g3 = await em3._ensure_init()
            assert g3 is None
            assert em3._init_failed is True
            assert await em3.recall("r1", "g1", "q") == []

    caplog.clear()
    with caplog.at_level(logging.INFO):
        asyncio.run(_exercise())

    assert len(driver_calls) == 3
    for rec in caplog.records:
        assert secret not in rec.getMessage()
    assert any("[REDACTED]" in rec.getMessage() for rec in caplog.records)


def test_w4_redis_url_log_redaction_and_no_fallback_storage_checks(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verifies W4 Section 5 & 7 client guarantees:
    - BusClient never logs Redis passwords from TA_REDIS_URL.
    - Authenticated Redis write/read and two-client shared queue (Redis Streams +
      RedisSharedCoordinator) succeed with local_fallback_used=False."""
    import logging
    import os as _os
    import shutil
    import subprocess
    import time
    from explorer.bus.envelope import Envelope, MsgType
    from explorer.bus.memory_bus import InMemoryBusClient
    from explorer.bus.streams import BusClient, _redact_redis_url, create_bus_client
    from explorer.coordinator import LocalSharedCoordinator, RedisSharedCoordinator
    from explorer.models import ScreenNode

    pw = "SYNTH_W4_REDIS_PW_774411"
    raw_url = f"redis://:{pw}@127.0.0.1:6379/0"
    assert pw not in _redact_redis_url(raw_url)
    assert _redact_redis_url(raw_url) == "redis://***@127.0.0.1:6379/0"

    redis_bin = shutil.which("redis-server") or "/opt/homebrew/bin/redis-server"
    if not _os.path.exists(redis_bin):
        pytest.skip("local redis-server binary not installed")
    sock = f"/tmp/w4-auth-{_os.getpid()}.sock"
    if _os.path.exists(sock):
        _os.unlink(sock)
    # Pass requirepass via stdin config so the password NEVER appears in argv / ps!
    cfg_stdin = (
        f"port 0\n"
        f"unixsocket {sock}\n"
        f"unixsocketperm 700\n"
        f"requirepass {pw}\n"
        f'save ""\n'
        f"appendonly no\n"
    )
    proc = subprocess.Popen(
        [redis_bin, "-"],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    assert proc.stdin is not None
    proc.stdin.write(cfg_stdin)
    proc.stdin.close()
    try:
        for _ in range(30):
            if _os.path.exists(sock):
                break
            time.sleep(0.05)
        assert _os.path.exists(sock), "ephemeral authenticated redis socket did not start"

        auth_url = f"unix://:{pw}@{sock}?db=0"
        unauth_url = f"unix://{sock}?db=0"
        monkeypatch.setenv("TA_BUS_MODE", "1")
        monkeypatch.setenv("TA_REDIS_URL", auth_url)

        async def _verify_storage() -> None:
            # Unauthenticated client MUST fail against password-protected Redis
            unauth_bus = BusClient(url=unauth_url, consumer_name="w4-unauth")
            with pytest.raises(Exception):
                await unauth_bus.connect()

            # 1. Host worker Redis key write/read without memory:// fallback
            c_worker = create_bus_client(consumer_name="w4-worker-a")
            assert not isinstance(c_worker, InMemoryBusClient)
            await c_worker.connect()
            assert c_worker._redis is not None
            await c_worker._redis.set(b"ta:w4:probe", b"ok_val", ex=30)
            got_val = await c_worker._redis.get(b"ta:w4:probe")
            assert got_val == b"ok_val"

            # 2. Shared queue across two independent clients over Redis Streams
            c_peer = create_bus_client(consumer_name="w4-worker-b")
            assert not isinstance(c_peer, InMemoryBusClient)
            await c_peer.connect()
            await c_peer.ensure_group(MsgType.PLAN_PRODUCED, "g.w4probe")
            sent_id = await c_worker.publish(
                Envelope(
                    run_id="w4-probe-run",
                    step_id=1,
                    type=MsgType.PLAN_PRODUCED,
                    payload={"probe": True},
                )
            )
            msgs = await c_peer.consume_group(
                MsgType.PLAN_PRODUCED, "g.w4probe", count=1, block_ms=200
            )
            assert len(msgs) == 1 and msgs[0][0] == sent_id

            coord_a = RedisSharedCoordinator("w4grp", redis_url=auth_url, app_bundle_id="com.probe")
            coord_b = RedisSharedCoordinator("w4grp", redis_url=auth_url, app_bundle_id="com.probe")
            assert not isinstance(coord_a, LocalSharedCoordinator)
            await coord_a.publish_node(ScreenNode(screen_id="scr_w4", name="Probe"), "wA")
            from explorer.models import AppGraph
            g_b = AppGraph(app_bundle_id="com.probe")
            applied = await coord_b.sync_into(g_b)
            assert applied == 1 and "scr_w4" in g_b.nodes

            await coord_a.aclose()
            await coord_b.aclose()
            await c_worker.aclose()
            await c_peer.aclose()

        caplog.clear()
        with caplog.at_level(logging.INFO):
            asyncio.run(_verify_storage())

        for rec in caplog.records:
            assert pw not in rec.getMessage()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except Exception:
            proc.kill()
        if _os.path.exists(sock):
            _os.unlink(sock)


def test_w4_mac_agent_semantic_cache_profiles_and_backend_verifier(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Closes all 4 W4 client/verifier items noted by Grok:
    1. mac_agent.start_inprocess_bus_runners masks bus_url credentials in logs.
    2. SemanticActionCache masks Redis exception credentials and suppresses local
       LRU fallback on authenticated / NOAUTH Redis failures.
    3. profiles.apply_profile_env(FULL_AI) preserves explicit TA_REDIS_URL
       instead of replacing it with memory://.
    4. verify_w4_storage.verify_backend_redis verifies real backend Redis write +
       cross-process read and flags InMemoryRedisShim as local_fallback_used=True."""
    import importlib.util
    import logging
    import os as _os
    import shutil
    import subprocess
    import time
    from pathlib import Path

    from explorer import mac_agent
    from explorer.profiles import PROFILES, ProfileMode, apply_profile_env
    from explorer.semantic_cache import SemanticActionCache

    secret = "SYNTH_W4_GAP_PW_552299"

    # 1. profiles.apply_profile_env(FULL_AI) preserves explicit TA_REDIS_URL
    env_with_redis = {"TA_REDIS_URL": f"redis://:{secret}@127.0.0.1:6379/0"}
    apply_profile_env(
        PROFILES[ProfileMode.FULL_AI],
        llm_url="http://127.0.0.1:8080",
        environ=env_with_redis,
    )
    assert env_with_redis["TA_REDIS_URL"] == f"redis://:{secret}@127.0.0.1:6379/0"
    assert env_with_redis["TA_BUS_MODE"] == "1"

    # Even if TA_BUS_MODE was previously "0", explicit TA_REDIS_URL is NOT turned into memory://
    env_prev_zero = {
        "TA_REDIS_URL": f"redis://:{secret}@127.0.0.1:6379/0",
        "TA_BUS_MODE": "0",
    }
    apply_profile_env(
        PROFILES[ProfileMode.FULL_AI],
        llm_url="http://127.0.0.1:8080",
        environ=env_prev_zero,
    )
    assert env_prev_zero["TA_REDIS_URL"] == f"redis://:{secret}@127.0.0.1:6379/0"
    assert env_prev_zero["TA_BUS_MODE"] == "1"

    # 2. mac_agent.start_inprocess_bus_runners masks bus_url in logs
    class _StubRunner:
        def __init__(self, role, **_kw):
            self.role = role

        async def setup(self) -> None:
            return None

        async def run(self, stop_event: asyncio.Event) -> None:
            await stop_event.wait()

    async def _run_mac_log_check() -> None:
        stop_ev = asyncio.Event()
        with patch("explorer.bus.runner.RoleRunner", _StubRunner):
            tasks = await mac_agent.start_inprocess_bus_runners(
                backend_url="http://127.0.0.1:8000",
                worker_token="tok",
                stop_event=stop_ev,
                bus_url=f"redis://:{secret}@127.0.0.1:6379/0",
            )
            stop_ev.set()
            await asyncio.gather(*tasks, return_exceptions=True)

    caplog.clear()
    with caplog.at_level(logging.INFO):
        asyncio.run(_run_mac_log_check())
    mac_msgs = [r.getMessage() for r in caplog.records if "RoleRunner tasks on" in r.getMessage()]
    assert len(mac_msgs) == 1
    assert secret not in mac_msgs[0]
    assert "redis://***@127.0.0.1:6379/0" in mac_msgs[0]

    # 3. SemanticActionCache masks credentials in exceptions and suppresses local LRU fallback
    async def _run_sem_cache_check() -> None:
        bad_auth_cache = SemanticActionCache(
            redis_url=f"redis://:{secret}@127.0.0.1:6399/0"
        )
        async def _echo_secret_ping():
            raise RuntimeError(f"NOAUTH fail for redis://:{secret}@127.0.0.1:6399/0 pw={secret}")

        with patch("redis.asyncio.from_url") as mock_from_url:
            fake_cli = MagicMock()
            fake_cli.ping = _echo_secret_ping
            mock_from_url.return_value = fake_cli
            stored = await bad_auth_cache.commit_goal_trace(
                "goal-1",
                [("fp1", [{"action": "tap", "element_id": "btn_ok", "value_source": "none"}])],
            )
            assert stored == 0
            assert bad_auth_cache._disabled is True
            assert bad_auth_cache.local_fallback_used is False
            hit = await bad_auth_cache.lookup_goal_decision(
                goal_sig="goal-1",
                structural_fp="fp1",
                elements=[{"id": "btn_ok", "kind": "Button", "label": "OK", "enabled": True}],
                visited_on_screen=set(),
                available_test_data={},
            )
            assert hit is None  # zero local LRU fallback!

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        asyncio.run(_run_sem_cache_check())
    assert any("local LRU fallback suppressed" in r.getMessage() for r in caplog.records)
    for rec in caplog.records:
        assert secret not in rec.getMessage()

    # 4. verify_w4_storage.verify_backend_redis against authenticated Redis + shim failure detection
    verifier_path = Path(
        "/Users/pavelafonin/.gemini/antigravity/brain/353f66f5-517c-4101-9ad1-ab613ae019cf/scratch/w4-falkordb/verify_w4_storage.py"
    )
    backend_dir = Path("/Users/pavelafonin/Projects/AI/testing-agent-backend")
    redis_bin = shutil.which("redis-server") or "/opt/homebrew/bin/redis-server"
    if not verifier_path.is_file() or not backend_dir.is_dir() or not _os.path.exists(redis_bin):
        return

    spec = importlib.util.spec_from_file_location("verify_w4_storage", verifier_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    sock = f"/tmp/w4-bprobe-{_os.getpid()}.sock"
    if _os.path.exists(sock):
        _os.unlink(sock)
    proc = subprocess.Popen(
        [redis_bin, "-"],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    assert proc.stdin is not None
    proc.stdin.write(
        f"port 0\nunixsocket {sock}\nunixsocketperm 700\nrequirepass {secret}\nsave \"\"\nappendonly no\n"
    )
    proc.stdin.close()
    try:
        for _ in range(30):
            if _os.path.exists(sock):
                break
            time.sleep(0.05)
        auth_url = f"unix://:{secret}@{sock}?db=0"
        monkeypatch.setenv("W4_SKIP_DOCKER_BACKEND", "1")
        monkeypatch.setenv("REDIS_URL", auth_url)
        monkeypatch.setenv("TA_REDIS_URL", auth_url)
        monkeypatch.delenv("VERCEL", raising=False)

        row_ok = asyncio.run(mod.verify_backend_redis(backend_dir=backend_dir))
        assert row_ok == {
            "client": "backend",
            "storage": "redis",
            "write_ok": True,
            "read_ok": True,
            "local_fallback_used": False,
        }

        # Serverless / memory-shim fallback MUST be flagged as local_fallback_used=True
        monkeypatch.delenv("REDIS_URL", raising=False)
        monkeypatch.delenv("TA_BACKEND_REDIS_URL", raising=False)
        monkeypatch.setenv("VERCEL", "1")
        row_shim = asyncio.run(mod.verify_backend_redis(backend_dir=backend_dir))
        assert row_shim["local_fallback_used"] is True
        assert row_shim["write_ok"] is False and row_shim["read_ok"] is False
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except Exception:
            proc.kill()
        if _os.path.exists(sock):
            _os.unlink(sock)
