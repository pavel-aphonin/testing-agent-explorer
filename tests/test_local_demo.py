import asyncio
import base64
import io
import json
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from explorer import local_demo as demo, worker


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
    provider = PersonalPriors("fake")
    node = SimpleNamespace(screenshot_b64="private", interactive_elements=[
        SimpleNamespace(kind="button",label="Next",test_id="private",frame=None),
        SimpleNamespace(kind="textfield",label="private",test_id="private",frame=None)])
    for _ in range(5):
        assert list((await provider(node)).values()) == [0.7]
    assert not await provider(node) and len(calls) == 5
