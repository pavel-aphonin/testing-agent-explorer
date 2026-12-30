"""CLI entry point for the App Explorer."""

from __future__ import annotations

import asyncio
import logging
import sys

import typer

app = typer.Typer(help="App Explorer: automated state graph builder for mobile apps")


def _setup_logging(verbose: bool = False):
    for noisy in ("hpack", "idb", "grpc", "h2", "httpcore", "httpx",
                   "PIL", "asyncio", "urllib3", "selenium", "appium",
                   "minitap.mobile_use.clients.idb_client"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )


@app.command()
def explore(
    bundle_id: str = typer.Argument(help="App bundle ID"),
    device_id: str = typer.Option(..., "--device-id", "-d", help="iOS simulator UDID or Android emulator serial"),
    output: str = typer.Option("explorer_output", "--output", "-o", help="Output directory"),
    resume: str | None = typer.Option(None, "--resume", "-r", help="Resume from checkpoint"),
    platform: str = typer.Option("ios", "--platform", "-p", help="Target platform: ios (default) or android"),
    mode: str = typer.Option("axe", "--mode", help="Client mode: axe (default iOS), android (UiAutomator2), native (iOS Appium), vision (LLM)"),
    exploration_mode: str = typer.Option("hybrid", "--exploration-mode", help="Exploration strategy: hybrid (default), mc (algorithmic only), ai (13-role Full AI)"),
    llm_url: str | None = typer.Option(None, "--llm-url", help="Optional OpenAI-compatible router URL (e.g. http://127.0.0.1:8080) to wire local 13-role AI modules in CLI runs"),
    perception_url: str | None = typer.Option(None, "--perception-url", help="Optional perception microservice URL (e.g. http://127.0.0.1:8090) for CONTEXT_IDENTIFIER / DYNAMIC_PERCEIVER / SCREEN_PARSER"),
    role_endpoint: list[str] = typer.Option([], "--role-endpoint", help="Explicit per-role endpoint override ROLE=URL (repeatable)"),
    role_model: list[str] = typer.Option([], "--role-model", help="Explicit per-role model override ROLE=MODEL (repeatable)"),
    model: str | None = typer.Option(None, "--model", "-m", help="Primary LLM/Vision model override (defaults to gemma-4-e4b)"),
    test_data: str | None = typer.Option(None, "--test-data", help="JSON file of form values, e.g. {\"email\": ..., \"password\": ...}"),
    max_steps: int = typer.Option(200, "--max-steps", "-n", help="Step budget for the exploration"),
    allow_system_ui: bool = typer.Option(False, "--allow-system-ui", help="Also tap actions that open system UI outside the app (photo picker, camera, share sheet)"),
    forbid: list[str] = typer.Option([], "--forbid", help="Label or accessibility id the agent must never act on (repeatable), e.g. an app's debug environment switcher; «~text» forbids every label or id containing «text», any case"),
    allow_action: list[str] = typer.Option([], "--allow-action", help="Explicitly permit a consequential action in an isolated test environment (repeatable): exact label or test_id, «~part», «screen:target», or «@session_exit» / «@s1» / «@s2» / «@all»"),
    allow_consequential: bool = typer.Option(False, "--allow-consequential", help="Permit consequential actions during isolated sandbox/testbed runs (never overrides --forbid)"),
    safety_policy: str = typer.Option("strict", "--safety-policy", help="Safety policy for consequential actions: strict (default, requires explicit operator permission) or model_gated"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose logging"),
):
    """Explore an app and build its state machine graph."""
    _setup_logging(verbose)
    data = _load_test_data(test_data)
    ep_map = _parse_kv_pairs(role_endpoint, "--role-endpoint")
    mod_map = _parse_kv_pairs(role_model, "--role-model")
    eff_model = model or "gemma-4-e4b"

    if platform.lower() == "android" or mode == "android":
        asyncio.run(_explore_android(bundle_id, device_id, output, resume, data, forbid, max_steps, not allow_system_ui, exploration_mode, llm_url, model, perception_url, ep_map, mod_map, allow_action, allow_consequential, safety_policy))
    elif mode == "axe":
        asyncio.run(_explore_axe(bundle_id, device_id, output, resume, data, forbid, max_steps, not allow_system_ui, exploration_mode, llm_url, model, perception_url, ep_map, mod_map, allow_action, allow_consequential, safety_policy))
    elif mode == "native":
        asyncio.run(_explore_native(bundle_id, device_id, output, resume, data, forbid, max_steps, not allow_system_ui, exploration_mode, llm_url, model, perception_url, ep_map, mod_map, allow_action, allow_consequential, safety_policy))
    elif mode == "vision":
        asyncio.run(_explore_vision(bundle_id, device_id, output, resume, eff_model, data, forbid, max_steps, not allow_system_ui, exploration_mode, llm_url, perception_url, ep_map, mod_map, allow_action, allow_consequential, safety_policy))
    else:
        print(f"Unknown mode: {mode}. Use: axe, android, native, vision")
        raise typer.Exit(1)


def _load_test_data(path: str | None) -> dict[str, str]:
    """Read a flat JSON object of form values (same keys as workspace test_data)."""
    if not path:
        return {}
    import json
    from pathlib import Path

    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict):
        print(f"--test-data must be a JSON object, got {type(data).__name__}")
        raise typer.Exit(1)
    return {str(k): str(v) for k, v in data.items()}


def _parse_kv_pairs(items: list[str] | None, flag_name: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in items or ():
        if "=" not in raw:
            print(f"{flag_name} expects ROLE=VALUE, got {raw!r}")
            raise typer.Exit(1)
        k, v = raw.split("=", 1)
        k, v = k.strip().upper(), v.strip()
        if k and v:
            out[k] = v
    return out


def _build_cli_ai_wiring(
    exploration_mode: str,
    llm_url: str | None,
    model_name: str | None = None,
    *,
    perception_url: str | None = None,
    role_endpoints: dict[str, str] | None = None,
    role_models: dict[str, str] | None = None,
):
    """Build optional (mode_enum, prior_provider, agents) for standalone CLI runs.

    Uses ``RoleResolver(..., standalone=True)`` without mutating ``os.environ``
    and without requiring a BackendClient. Priority order:
      1. Explicit per-role ``--role-endpoint`` / ``--role-model`` (or ``TA_ROLE_<ROLE>_URL`` / ``TA_ROLE_<ROLE>_MODEL``)
      2. Explicit ``--llm-url`` / ``--model`` (and ``--perception-url`` for perception roles)
      3. Environment variables ``TA_CLI_LLM_URL`` (or ``TA_LLAMA_SWAP_URL`` / ``TA_LLM_BASE_URL``
         when ``TA_CLI_ENABLE_AI=1``), plus ``/v1/models`` auto-discovery when ``--model`` is omitted.
    Separate-wire-protocol perception roles resolve only when ``perception_url``,
    ``role_endpoints``, or ``TA_PERCEPTION_BASE_URL`` is explicitly provided.
    """
    import os
    from explorer.modes import ExplorationMode

    norm = (exploration_mode or "hybrid").strip().lower()
    try:
        mode_enum = ExplorationMode(norm)
    except ValueError:
        mode_enum = ExplorationMode.HYBRID

    if mode_enum is ExplorationMode.MC:
        return mode_enum, None, {}

    resolved_url = (
        (llm_url or "").strip().rstrip("/")
        or os.environ.get("TA_CLI_LLM_URL", "").strip().rstrip("/")
        or (
            (
                os.environ.get("TA_LLAMA_SWAP_URL", "").strip()
                or os.environ.get("TA_LLM_BASE_URL", "").strip()
            ).rstrip("/")
            if os.environ.get("TA_CLI_ENABLE_AI", "").strip().lower() in ("1", "true", "yes", "on")
            else ""
        )
    ) or None
    resolved_perc_url = (
        (perception_url or "").strip().rstrip("/")
        or os.environ.get("TA_PERCEPTION_BASE_URL", "").strip().rstrip("/")
    ) or None
    has_any_role_url = bool(role_endpoints) or any(
        k.startswith("TA_ROLE_") and k.endswith("_URL") and os.environ.get(k, "").strip()
        for k in os.environ
    )

    if not resolved_url and not resolved_perc_url and not has_any_role_url:
        return mode_enum, None, {}

    from explorer.agents import (
        AmbiguityAgent, ContextIdentifierAgent, DynamicPerceiverAgent,
        GrounderAgent, GroundingVerifierAgent, MemoryAgent, PlannerAgent,
        ReflectionAgent, RewardCriticAgent, SafetyAgent, ScreenParserAgent,
    )
    from explorer.llm_client import LLMClient, LLMPriorProvider
    from explorer.role_resolver import ModuleRole, RoleResolver

    explicit_model = (model_name or "").strip() or None
    resolver = RoleResolver(
        None,
        standalone=True,
        llm_base_url=resolved_url,
        model_name=explicit_model,
        perception_base_url=resolved_perc_url,
        role_endpoints=role_endpoints,
        role_models=role_models,
    )
    agents = {
        "planner": PlannerAgent(resolver, llama_swap_url=resolved_url),
        "grounder": GrounderAgent(resolver, llama_swap_url=resolved_url),
        "grounding_verifier": GroundingVerifierAgent(resolver, llama_swap_url=resolved_url),
        "safety": SafetyAgent(resolver, llama_swap_url=resolved_url),
        "ambiguity": AmbiguityAgent(resolver, llama_swap_url=resolved_url),
        "memory": MemoryAgent(resolver, llama_swap_url=resolved_url),
        "context": ContextIdentifierAgent(resolver),
        "dynamic_perceiver": DynamicPerceiverAgent(resolver),
        "screen_parser": ScreenParserAgent(resolver),
        "reflection": ReflectionAgent(resolver, llama_swap_url=resolved_url),
        "reward_critic": RewardCriticAgent(resolver, llama_swap_url=resolved_url),
    }
    planner_url = (role_endpoints or {}).get("PLANNER") or os.environ.get("TA_ROLE_PLANNER_URL", "").strip() or resolved_url
    planner_model = (
        (role_models or {}).get("PLANNER")
        or os.environ.get("TA_ROLE_PLANNER_MODEL", "").strip()
        or explicit_model
        or "gemma-4-e4b"
    )
    prior_provider = (
        LLMPriorProvider(
            LLMClient(
                base_url=planner_url,
                model_name=planner_model,
                resolver=resolver,
                role=ModuleRole.PLANNER,
            ),
            vision_enabled=(mode_enum is ExplorationMode.AI),
        )
        if planner_url
        else None
    )
    return mode_enum, prior_provider, agents


async def _explore_axe(bundle_id, device_id, output, resume, test_data, forbidden, max_steps, system_ui_guard, exploration_mode="hybrid", llm_url=None, model=None, perception_url=None, role_endpoints=None, role_models=None, allowed_actions=None, allow_consequential=False, safety_policy="strict"):
    """Explore using AXe CLI + idb. Works with RN and native apps."""
    from explorer.axe_client import AXeExplorerClient
    from explorer.engine import ExplorationEngine
    from explorer.visualizer import export_all

    from explorer import resources, timing

    mode_enum, prior_provider, agents = _build_cli_ai_wiring(
        exploration_mode, llm_url, model,
        perception_url=perception_url, role_endpoints=role_endpoints, role_models=role_models,
    )
    client = AXeExplorerClient()
    timing.install()
    try:
        print(f">>> Connecting via AXe + idb...", flush=True)
        await client.connect(udid=device_id)
        print(f">>> Connected ({client._width}x{client._height} points)", flush=True)
        resources.start(device_id)

        engine = ExplorationEngine(
            controller=client, app_bundle_id=bundle_id,
            output_dir=output, resume_from=resume, mode=mode_enum,
            prior_provider=prior_provider, agents=agents,
            test_data=test_data, forbidden=forbidden,
            allowed_actions=allowed_actions,
            allow_consequential=allow_consequential,
            safety_policy=safety_policy,
            max_steps=max_steps, system_ui_guard=system_ui_guard,
        )
        graph = await engine.run()

        print(f"\n{'='*50}\nExploration complete!\n{'='*50}", flush=True)
        export_all(graph, output)
    finally:
        resources.stop()
        print(timing.report(), flush=True)
        timing.save(f"{output}/timing.json")
        timing.uninstall()
        await client.disconnect()


async def _explore_android(bundle_id, device_id, output, resume, test_data, forbidden, max_steps, system_ui_guard, exploration_mode="hybrid", llm_url=None, model=None, perception_url=None, role_endpoints=None, role_models=None, allowed_actions=None, allow_consequential=False, safety_policy="strict"):
    """Explore an Android app via Appium UiAutomator2."""
    import os
    from explorer import resources, timing
    from explorer.android_client import AndroidAppiumClient
    from explorer.engine import ExplorationEngine
    from explorer.visualizer import export_all

    mode_enum, prior_provider, agents = _build_cli_ai_wiring(
        exploration_mode, llm_url, model,
        perception_url=perception_url, role_endpoints=role_endpoints, role_models=role_models,
    )
    appium_url = os.environ.get("TA_APPIUM_URL", "http://127.0.0.1:4723")
    client = AndroidAppiumClient(appium_url=appium_url, app_package=bundle_id)
    timing.install()
    try:
        print(f">>> Connecting to Android ({device_id}) via Appium ({appium_url})...", flush=True)
        await client.connect(udid=device_id, bundle_id=bundle_id)
        print(f">>> Connected ({client._width}x{client._height} dp @ {client._scale:.2f}x)", flush=True)
        resources.start(device_id)

        engine = ExplorationEngine(
            controller=client, app_bundle_id=bundle_id,
            output_dir=output, resume_from=resume, mode=mode_enum,
            prior_provider=prior_provider, agents=agents,
            test_data=test_data, forbidden=forbidden,
            allowed_actions=allowed_actions,
            allow_consequential=allow_consequential,
            safety_policy=safety_policy,
            max_steps=max_steps, system_ui_guard=system_ui_guard,
        )
        graph = await engine.run()

        print(f"\n{'='*50}\nExploration complete!\n{'='*50}", flush=True)
        export_all(graph, output)
    finally:
        resources.stop()
        print(timing.report(), flush=True)
        timing.save(f"{output}/timing.json")
        timing.uninstall()
        await client.disconnect()


async def _explore_native(bundle_id, device_id, output, resume, test_data, forbidden, max_steps, system_ui_guard, exploration_mode="hybrid", llm_url=None, model=None, perception_url=None, role_endpoints=None, role_models=None, allowed_actions=None, allow_consequential=False, safety_policy="strict"):
    """Explore using Appium + XCUITest. Native apps only."""
    from explorer.appium_client import AppiumExplorerClient
    from explorer.engine import ExplorationEngine
    from explorer.visualizer import export_all

    mode_enum, prior_provider, agents = _build_cli_ai_wiring(
        exploration_mode, llm_url, model,
        perception_url=perception_url, role_endpoints=role_endpoints, role_models=role_models,
    )
    client = AppiumExplorerClient()
    try:
        print(">>> Starting Appium session...", flush=True)
        await client.start_session(bundle_id=bundle_id, udid=device_id)
        print(">>> Appium session ready", flush=True)

        engine = ExplorationEngine(
            controller=client, app_bundle_id=bundle_id,
            output_dir=output, resume_from=resume, mode=mode_enum,
            prior_provider=prior_provider, agents=agents,
            test_data=test_data, forbidden=forbidden,
            allowed_actions=allowed_actions,
            allow_consequential=allow_consequential,
            safety_policy=safety_policy,
            max_steps=max_steps, system_ui_guard=system_ui_guard,
        )
        graph = await engine.run()

        print(f"\n{'='*50}\nExploration complete!\n{'='*50}", flush=True)
        export_all(graph, output)
    finally:
        await client.stop_session()


async def _explore_vision(bundle_id, device_id, output, resume, model, test_data, forbidden, max_steps, system_ui_guard, exploration_mode="hybrid", llm_url=None, perception_url=None, role_endpoints=None, role_models=None, allowed_actions=None, allow_consequential=False, safety_policy="strict"):
    """Explore using idb + vision LLM. Universal fallback."""
    from explorer.engine import ExplorationEngine
    from explorer.vision_client import VisionExplorerClient
    from explorer.visualizer import export_all

    mode_enum, prior_provider, agents = _build_cli_ai_wiring(
        exploration_mode, llm_url, model,
        perception_url=perception_url, role_endpoints=role_endpoints, role_models=role_models,
    )
    client = VisionExplorerClient(model=model)
    try:
        print(f">>> Connecting via idb + vision ({model})...", flush=True)
        await client.connect(udid=device_id)
        print(f">>> Connected ({client._width}x{client._height} points)", flush=True)

        engine = ExplorationEngine(
            controller=client, app_bundle_id=bundle_id,
            output_dir=output, resume_from=resume, mode=mode_enum,
            prior_provider=prior_provider, agents=agents,
            test_data=test_data, forbidden=forbidden,
            allowed_actions=allowed_actions,
            allow_consequential=allow_consequential,
            safety_policy=safety_policy,
            max_steps=max_steps, system_ui_guard=system_ui_guard,
        )
        graph = await engine.run()

        print(f"\n{'='*50}\nExploration complete!\n{'='*50}", flush=True)
        export_all(graph, output)
    finally:
        await client.disconnect()


@app.command()
def visualize(
    graph_path: str = typer.Argument(help="Path to graph.json"),
    output: str = typer.Option("explorer_output", "--output", "-o"),
):
    """Generate Mermaid diagram and report from an existing graph."""
    from explorer.models import AppGraph
    from explorer.visualizer import export_all
    graph = AppGraph.load(graph_path)
    print(f"Loaded graph: {graph.stats()}")
    export_all(graph, output)


@app.command()
def diagnose(
    bundle_id: str = typer.Argument(help="App bundle ID"),
    device_id: str = typer.Option(..., "--device-id", "-d", help="iOS simulator UDID"),
):
    """Diagnose which accessibility channels work for this app."""
    asyncio.run(_diagnose(bundle_id, device_id))


async def _diagnose(bundle_id: str, device_id: str):
    """Run all accessibility channels and report results."""
    import time

    print(f"\n== iOS Accessibility Channel Diagnostics ==")
    print(f"App: {bundle_id}")
    print(f"Device: {device_id}")
    print()

    # 1. xcrun simctl screenshot
    print("[1/5] xcrun simctl screenshot...", end="  ", flush=True)
    t0 = time.time()
    proc = await asyncio.create_subprocess_exec(
        "xcrun", "simctl", "io", device_id, "screenshot", "/tmp/diag_screenshot.png",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    await proc.wait()
    dt = time.time() - t0
    if proc.returncode == 0:
        print(f"✅ OK ({dt:.1f}s)")
    else:
        print(f"❌ FAIL ({dt:.1f}s)")

    # 2. idb screenshot
    print("[2/5] idb screenshot...", end="  ", flush=True)
    t0 = time.time()
    try:
        from minitap.mobile_use.clients.idb_client import IdbClientWrapper
        idb = IdbClientWrapper(udid=device_id)
        await idb.init_companion()
        data = await idb.screenshot()
        dt = time.time() - t0
        if data and len(data) > 0:
            print(f"✅ OK ({dt:.1f}s, {len(data)} bytes)")
        else:
            print(f"❌ No data ({dt:.1f}s)")
    except Exception as e:
        print(f"❌ ERROR ({time.time()-t0:.1f}s): {e}")
        idb = None

    # 3. AXe describe-ui
    print("[3/5] axe describe-ui...", end="  ", flush=True)
    t0 = time.time()
    try:
        from explorer.axe_client import AXE
        proc = await asyncio.create_subprocess_exec(
            AXE, "describe-ui", "--udid", device_id,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=15)
        dt = time.time() - t0
        if proc.returncode == 0 and stdout:
            import json
            tree = json.loads(stdout.decode())
            count = len(stdout.decode().split("\n"))
            print(f"✅ OK ({dt:.1f}s, {count} lines)")
        else:
            print(f"❌ FAIL ({dt:.1f}s): {stderr.decode()[:100]}")
    except asyncio.TimeoutError:
        print(f"❌ TIMEOUT ({time.time()-t0:.1f}s)")
    except FileNotFoundError:
        print(f"❌ axe not installed")

    # 4. idb describe-all
    print("[4/5] idb describe-all (gRPC)...", end="  ", flush=True)
    t0 = time.time()
    if idb and idb._client:
        try:
            info = await asyncio.wait_for(
                idb._client.accessibility_info(point=None, nested=True),
                timeout=15,
            )
            dt = time.time() - t0
            if info and info.json:
                print(f"✅ OK ({dt:.1f}s)")
            else:
                print(f"⚠️ Empty ({dt:.1f}s)")
        except asyncio.TimeoutError:
            print(f"❌ TIMEOUT ({time.time()-t0:.1f}s)")
        except Exception as e:
            print(f"❌ ERROR ({time.time()-t0:.1f}s): {e}")
    else:
        print("⏭️ SKIPPED (idb not connected)")

    # 5. Appium page_source (shallow)
    print("[5/5] Appium page_source (shallow)...", end="  ", flush=True)
    t0 = time.time()
    try:
        import threading
        from appium import webdriver
        from appium.options.ios import XCUITestOptions

        options = XCUITestOptions()
        options.platform_name = "iOS"
        options.udid = device_id
        options.automation_name = "XCUITest"
        options.bundle_id = bundle_id
        options.no_reset = True
        options.set_capability("appium:forceAppLaunch", False)
        options.set_capability("appium:settings[snapshotMaxDepth]", 8)
        options.set_capability("appium:settings[customSnapshotTimeout]", 5.0)

        driver = await asyncio.get_event_loop().run_in_executor(
            None, lambda: webdriver.Remote("http://127.0.0.1:4723", options=options)
        )
        res = [None]
        def get_src():
            try: res[0] = driver.page_source
            except: pass
        t = threading.Thread(target=get_src); t.start(); t.join(timeout=10)
        dt = time.time() - t0

        if t.is_alive():
            print(f"❌ TIMEOUT ({dt:.1f}s)")
        elif res[0]:
            print(f"✅ OK ({dt:.1f}s, {len(res[0])} chars)")
        else:
            print(f"⚠️ Empty ({dt:.1f}s)")

        try: driver.quit()
        except: pass
    except Exception as e:
        print(f"❌ ERROR ({time.time()-t0:.1f}s): {str(e)[:100]}")

    # Cleanup
    if idb:
        await idb.cleanup()

    # Recommendation
    print()
    print("== Recommendation ==")
    print("Primary: AXe CLI (fastest, works with RN)")
    print("Fallback: Appium shallow (snapshotMaxDepth=8)")
    print("Last resort: Vision-only (screenshot + LLM)")


def main():
    app()


if __name__ == "__main__":
    main()
