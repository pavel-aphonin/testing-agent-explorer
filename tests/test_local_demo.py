import asyncio
import base64
import io
import json
import logging
import subprocess
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from explorer import local_demo as demo, worker


@pytest.mark.parametrize("stderr", ["User canceled. (-128)\n", "Отмена (-128)"])
def test_native_picker_cancel(monkeypatch, stderr):
    result = subprocess.CompletedProcess([], 1, "", stderr)
    monkeypatch.setattr(demo.subprocess, "run", lambda *a, **kw: result)
    assert demo.choose_build() is None


@pytest.mark.parametrize("status,stderr", [(1, "Not authorized /private/data (-1743)"), (1, ""), (0, "")])
def test_picker_failure_is_not_cancellation(monkeypatch, caplog, status, stderr):
    result = subprocess.CompletedProcess([], status, "", stderr)
    monkeypatch.setattr(demo.subprocess, "run", lambda *a, **kw: result)
    with pytest.raises(ValueError, match="file picker") as error:
        demo.choose_build()
    assert "/private/data" not in str(error.value) + caplog.text


@pytest.mark.parametrize("status,button,stderr,expected", [
    (0, "Только локально", "", "Local mode selected"),
    (0, "Anthropic", "", "Unexpected native"),
    (1, "OpenAI", "private command (-1743)", "OS error -1743"),
    (1, "", "private command (-128)", "prompt cancelled"),
])
def test_local_fallback_does_not_log_dialog_contents(monkeypatch, caplog, status, button, stderr, expected):
    from explorer import demo_byok
    monkeypatch.setenv("MARKOV_OFFER_BYOK", "1")
    monkeypatch.delenv("MARKOV_BYOK_EN", raising=False)
    result = subprocess.CompletedProcess([], status, button, stderr)
    monkeypatch.setattr(demo_byok.subprocess, "run", lambda *a, **kw: result)
    with caplog.at_level(logging.INFO):
        assert not demo_byok.confirm_byok({"service": "openai", "model": "private-model"})
    assert expected in caplog.text and "private" not in caplog.text


@pytest.mark.asyncio
async def test_timed_out_prompt_never_opens_keychain(monkeypatch, caplog):
    from explorer import demo_byok, personal_keys
    selection = dict(role="PLANNER", service="openai", auth="bearer",
                     url="https://api.openai.com/v1", model="gpt-4.1-mini")
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("private command", kwargs["timeout"])

    monkeypatch.setenv("MARKOV_OFFER_BYOK", "1")
    monkeypatch.setattr(demo_byok.subprocess, "run", timeout)
    monkeypatch.setattr(personal_keys, "load", lambda _: pytest.fail("Unexpected Keychain read"))
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=selection))
    async with httpx.AsyncClient(transport=transport) as http:
        client = SimpleNamespace(_client=http, _base_url="http://mock", _headers={})
        with caplog.at_level(logging.INFO):
            assert await personal_keys.select_planner(client) is None
    assert "prompt timed out" in caplog.text and "private" not in caplog.text


def image():
    output = io.BytesIO()
    Image.new("RGB", (1170, 2532), "navy").save(output, "PNG")
    return base64.b64encode(output.getvalue()).decode()


@pytest.mark.asyncio
async def test_ordered_previews_retry():
    delivered = []

    def send(request):
        delivered.append(json.loads(request.content))
        return httpx.Response(503 if len(delivered) == 1 else 202)

    async with httpx.AsyncClient(transport=httpx.MockTransport(send)) as http:
        client = SimpleNamespace(_client=http, _base_url="http://mock", _headers={})
        batch = demo.ReportBatch(client, "test", worker.RunCancelled)
        source = image()
        await batch.add(dict(type="screen_discovered", screenshot_b64=source, screenshot_path="/private"))
        await batch.add(dict(type="edge_discovered", screenshot_before_b64=source))
        await batch.add(dict(type="status_change", new_status="completed"))
        await batch.close()
        assert len(delivered) == 2 and delivered[0] == delivered[1]
        assert delivered[0]["sequence"] == 1
        screen, edge, _ = delivered[0]["events"]
        assert "screenshot_path" not in screen
        jpg = base64.b64decode(screen["screenshot_b64"])
        assert len(jpg) <= 100000 and max(Image.open(io.BytesIO(jpg)).size) == 960
        assert edge["screenshot_before_b64"].startswith("preview:")


@pytest.mark.asyncio
async def test_paired_picker_and_mirror(monkeypatch, tmp_path):
    path = tmp_path / "Private.app"
    monkeypatch.setattr(demo, "choose_build", lambda: (path, "org.example", "ios"))
    monkeypatch.setattr(demo, "PORT", 0)
    node = {"node_id": "node", "workspace_id": "ws"}
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=node))) as http:
        bridge = demo.LocalBridge(SimpleNamespace(_client=http, _base_url="http://mock", _headers={}))
        await bridge.start()
        try:
            port = bridge.server.sockets[0].getsockname()[1]
            monkeypatch.setattr(demo, "PORT", port)
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", trust_env=False,
                                         headers={"Origin": bridge.origin, "X-Markov-Local": "choose"}) as browser:
                assert (await browser.options("/choose")).status_code == 204
                reply = await browser.post("/choose")
                assert reply.status_code == 200 and str(path) not in reply.text
                data = reply.json()
                browser.headers["X-Markov-Local"] = data["key"]
                assert (await browser.post("/wake")).status_code == 204 and bridge.wake.is_set()
                config = dict(run_id="abc", app_file_path=data["upload_id"], bundle_id="org.example",
                              platform="ios", _latest_mirror_jpeg=b"frame")
                bridge.activate(config)
                assert config["_local_path"] == path
                assert (await browser.get("/frame/abc")).content == b"frame"
                assert (await browser.get("/frame/another")).status_code == 404
                with pytest.raises(ValueError):
                    bridge.activate(config)
        finally:
            await bridge.close()


@pytest.mark.asyncio
async def test_idle_no_claim(monkeypatch):
    from unittest.mock import AsyncMock
    monkeypatch.setenv("TA_SKIP_SIM_STARTUP", "1")
    monkeypatch.setenv("TA_LOCAL_DEMO_ONLY", "1")
    monkeypatch.setattr(demo, "PORT", 0)
    client = AsyncMock()
    monkeypatch.setattr(worker, "BackendClient", lambda *args: client)
    stop = asyncio.Event()
    asyncio.get_running_loop().call_later(.15, stop.set)
    await asyncio.wait_for(worker.worker_loop("https://mock.invalid", "token", .01, stop,
                           heartbeat_interval=.01, enable_local_demo=True), 2)
    client.post_heartbeat.assert_awaited_once()
    client.claim_next.assert_not_awaited()
    client.aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_worker_local_dispatch_no_archive_or_remote_stream(monkeypatch, tmp_path):
    from unittest.mock import AsyncMock
    from time import monotonic

    events = []
    def accept(request):
        assert request.url.path == "/api/internal/runs/demo/events"
        events.extend(json.loads(request.content)["events"])
        return httpx.Response(202)

    async with httpx.AsyncClient(transport=httpx.MockTransport(accept)) as http:
        client = SimpleNamespace(_client=http, _base_url="http://mock", _headers={}, worker_token="test",
                                 post_defect=AsyncMock(), post_baseline_snapshot=AsyncMock())
        client.demo_bridge = bridge = demo.LocalBridge(client)
        source = tmp_path / "Store.app"
        source.mkdir()
        bridge.selection = dict(ref="local:node:handle", key="secret", bundle="org.store",
                                platform="ios", path=source, expires=monotonic()+10)
        config = dict(run_id="demo", bundle_id="org.store", platform="ios",
                      app_file_path="local:node:handle", max_steps=30)
        push = AsyncMock()
        monkeypatch.setattr(worker, "_push_mirror_frames", push)

        async def run(cfg, sink):
            assert cfg["_profile_mode"] == "core_only"
            assert await worker.RealExecutor()._resolve_app_path(cfg, "/none", sink) == str(source)
            await sink(dict(type="screen_discovered", screen_id_hash="s1", screenshot_b64=image()))
            status, jpeg = await bridge.dispatch("GET", "/frame/demo", "secret")
            assert status == 200 and jpeg.startswith(b"\xff\xd8")

        await worker.execute_one_run(client, config, SimpleNamespace(run=run))
        push.assert_not_called()
        assert bridge.active is None
        assert events[-1]["new_status"] == "completed"
        assert str(source) not in json.dumps(events)


@pytest.mark.asyncio
async def test_byok_explicit_consent_bounded_text_only(monkeypatch):
    from explorer.demo_byok import PersonalPriors, confirm_byok
    monkeypatch.delenv("MARKOV_OFFER_BYOK", raising=False)
    assert not confirm_byok()
    calls = []
    def answer(request):
        assert str(request.url) == "https://api.openai.com/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer fake"
        assert b"private" not in request.content
        assert json.loads(request.content)["store"] is False
        calls.append(1)
        return httpx.Response(200, json={"choices":[{"message":{"content":'{"0":0.7}'}}]})
    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: original(
        transport=httpx.MockTransport(answer), **kwargs))
    monkeypatch.setattr("explorer.personal_keys.load", lambda _: "fake")
    provider = PersonalPriors("fake", dict(service="openai", auth="bearer", url="https://api.openai.com/v1", model="gpt-4.1-mini"))
    async def allow():
        return True
    provider.authorize = allow
    node = SimpleNamespace(screenshot_b64="private", interactive_elements=[
        SimpleNamespace(kind="button",label="Next",test_id="private",frame=None),
        SimpleNamespace(kind="textfield",label="private",test_id="private",frame=None)])
    for _ in range(5):
        assert list((await provider(node)).values()) == [0.7]
    assert not await provider(node) and len(calls) == 5


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["delete", "replace", "timeout", "unavailable"])
@pytest.mark.parametrize("after_first", [False, True], ids=["before_start", "mid_run"])
async def test_personal_key_change_stops_cloud_requests(monkeypatch, tmp_path, change, after_first):
    from explorer import demo_byok

    authorized = "original-test-key"
    current = authorized
    requests = []
    selection=dict(service="openai",auth="bearer",url="https://api.openai.com/v1",
                   model="gpt-4.1-mini", role="PLANNER",connection="c",generation="g",node="node")

    def read(_):
        if current is None:
            raise ValueError("OpenAI key unavailable")
        if isinstance(current, Exception):
            raise current
        return current

    def handle(request):
        if request.url.host == "offline.invalid":
            if request.url.path.endswith("/current"):
                return httpx.Response(200, json=selection)
            if request.url.path.endswith("/byok"):
                return httpx.Response(200, json={"selection":selection})
            return httpx.Response(200, json={"node_id": "node", "workspace_id": "ws"})
        requests.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"0":0.7}'}}]})

    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(
        transport=httpx.MockTransport(handle), **kw))
    monkeypatch.setattr(demo, "choose_build", lambda: (tmp_path / "Test.app", "org.test", "ios"))
    monkeypatch.setattr(demo_byok, "confirm_byok", lambda _, *, language: language == "en")
    monkeypatch.setattr("explorer.personal_keys.load", read)
    async with httpx.AsyncClient() as http:
        bridge = demo.LocalBridge(SimpleNamespace(
            _client=http, _base_url="https://offline.invalid", _headers={}))
        status, data = await bridge.dispatch("POST", "/choose", "choose", language="en")
        assert status == 200 and data["byok"]
        config = dict(bundle_id=data["bundle_id"], platform=data["platform"],
                      app_file_path=data["upload_id"], byok_selection=selection,run_id="99e7ae7d-b180-4d2b-b39f-372f3846709c")
        node = SimpleNamespace(interactive_elements=[
            SimpleNamespace(kind="button", label="Next", test_id="dummy", frame=None)])
        if after_first:
            bridge.activate(config)
            assert await config["_personal_priors"](node)

        current = {"delete": None, "replace": "different-test-key",
                   "timeout": subprocess.TimeoutExpired("keychain", 45),
                   "unavailable": OSError("unavailable")}[change]
        if not after_first:
            bridge.activate(config)
        scorer = config["_personal_priors"]
        assert not await scorer(node)
        assert scorer.remaining == 0
        current = authorized
        assert not await scorer(node)
        assert len(requests) == int(after_first)

@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["missing", "denied", "timeout", "changed_endpoint"])
async def test_personal_priors_fail_closed_before_keychain(monkeypatch, failure):
    from explorer.demo_byok import PersonalPriors
    selection = dict(service="openai", auth="bearer", url="https://api.openai.com/v1", model="gpt-4.1-mini")
    scorer = PersonalPriors("temporary", selection)
    async def authorize():
        if failure == "timeout":
            raise httpx.ReadTimeout("local QA")
        return failure != "denied"
    if failure != "missing":
        scorer.authorize = authorize
    if failure == "changed_endpoint":
        selection["url"] = "https://offline.invalid"
    monkeypatch.setattr("explorer.personal_keys.load", lambda _: pytest.fail("unexpected credential access"))
    node = SimpleNamespace(interactive_elements=[SimpleNamespace(kind="button", label="Next")])
    assert await scorer(node) == {}
    assert not scorer.remaining and scorer._fingerprint is None


def test_import_never_reuses_native_key(monkeypatch):
    import hashlib
    from explorer import personal_keys
    record = dict(node="n", connection="c", service="openai")
    key = "QA-only"
    monkeypatch.setattr(personal_keys, "keychain", lambda *_: dict(
        **record, native_fingerprint=hashlib.sha256(key.encode()).hexdigest()))
    monkeypatch.setattr("explorer.demo_byok.read_key", lambda: key)
    assert personal_keys.load(dict(**record, generation="g")) == key
    monkeypatch.setattr("explorer.demo_byok.read_key", lambda: "different")
    with pytest.raises(ValueError, match="Native key changed"):
        personal_keys.load(dict(**record, generation="g"))


@pytest.mark.parametrize("language,env,expected", [
    ("en", "0", "Local only"),
    ("ru", "1", "Только локально"),
    (None, "1", "Local only"),
    ('unexpected "value"', "0", "Только локально"),
])
def test_native_prompt_uses_web_locale_and_defaults_to_local(monkeypatch, language, env, expected):
    from explorer import demo_byok
    monkeypatch.setenv("MARKOV_OFFER_BYOK", "1")
    monkeypatch.setenv("MARKOV_BYOK_EN", env)

    def show(args, **kwargs):
        script = args[-1]
        assert "unexpected" not in script
        assert f'default button "{expected}"' in script
        return subprocess.CompletedProcess(args, 0, expected, "")

    monkeypatch.setattr(demo_byok.subprocess, "run", show)
    assert not demo_byok.confirm_byok(language=language)
