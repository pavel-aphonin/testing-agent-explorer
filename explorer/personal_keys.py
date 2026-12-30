"""Local Mac key operations. The backend receives a suffix and opaque IDs only."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import secrets
import subprocess
from uuid import UUID, uuid4

import httpx

log = logging.getLogger(__name__)

# Never send a credential to a URL supplied by a web page or a changed catalog entry.
PROVIDERS = {
    "openai": ("https://api.openai.com/v1", "bearer"),
    "anthropic": ("https://api.anthropic.com/v1", "x-api-key"),
}


def keychain(op, generation, record=None):
    result = subprocess.run(
        [
            os.environ.get("MARKOV_KEYCHAIN_HELPER") or "/nonexistent/MarkovKeychain",
            op,
            str(UUID(generation)),
        ],
        input=json.dumps(record).encode() if record else b"",
        capture_output=True,
        timeout=30,
        check=True,
    )
    if op == "read":
        return json.loads(result.stdout)


def load(selection):
    record = keychain("read", selection["generation"])
    if not record or any(record[k] != selection[k] for k in ("node", "connection", "service")):
        raise ValueError("Connection changed")
    if "native_fingerprint" in record:
        from explorer.demo_byok import read_key

        key = read_key()
        if not secrets.compare_digest(
            hashlib.sha256(key.encode()).hexdigest(), record["native_fingerprint"]
        ):
            raise ValueError("Native key changed")
        return key
    return record["key"]


def endpoint(selection):
    target = PROVIDERS.get(selection["service"])
    if target is None or target != (selection["url"], selection["auth"]):
        raise ValueError("Unsupported provider")
    return target[0]


async def manage(client, data):
    command = data["op"]
    identity = await client._client.post(
        client._base_url + "/api/internal/runs/heartbeat", headers=client._headers, json={}
    )
    identity.raise_for_status()
    node = identity.json()["node_id"]
    if not node or identity.json()["workspace_id"] != data["workspace"]:
        return 403, {}
    connection = str(UUID(data["connection"]))
    service = data["service"]
    if service not in PROVIDERS:
        return 422, {}
    record = {"node": node, "connection": connection, "service": service}
    if command == "import" and service != "openai":
        return 422, {}
    if command in ("delete", "check"):
        generation = str(UUID(data["generation"]))
        if command == "delete":
            stored = await asyncio.to_thread(keychain, "read", generation)
            if any(stored[k] != v for k, v in record.items()):
                return 403, {}
            await asyncio.to_thread(keychain, "delete", generation)
            return 204, {}
        key = await asyncio.to_thread(load, dict(**record, generation=generation))
    elif command in ("store", "import"):
        generation = str(uuid4())
        if command == "import" and service == "openai":
            from explorer.demo_byok import read_key

            key = await asyncio.to_thread(read_key)
        else:
            key = data["key"].strip()
        if not (12 <= len(key) <= 4096 and key.isascii() and not any(c.isspace() for c in key)):
            return 422, {}
    else:
        return 400, {}
    response = await client._client.get(
        client._base_url + "/api/internal/runs/byok/services/" + service, headers=client._headers
    )
    if response.status_code != 200:
        return 403, {}
    provider = response.json()
    url = endpoint(dict(**record, url=provider["url"], auth=provider["auth"]))
    headers = (
        {"Authorization": "Bearer " + key}
        if service == "openai"
        else {"x-api-key": key, "anthropic-version": "2023-06-01"}
    )
    async with httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=12) as http:
        result = await http.get(url + "/models", headers=headers)
        if result.status_code != 200:
            return (result.status_code if result.status_code in (401, 403, 429) else 502), {}
        available = {m["id"] for m in result.json()["data"]}
        if not any(m["id"] in available for m in provider["models"]):
            return 422, {}
    if command != "check":
        if command == "import":
            record["native_fingerprint"] = hashlib.sha256(key.encode()).hexdigest()
        else:
            record["key"] = key
        await asyncio.to_thread(keychain, "store", generation, record)
    return 200, {"node": node, "suffix": key[-4:], "generation": generation}


async def select_planner(client, *, language=None):
    from explorer.demo_byok import PersonalPriors, confirm_byok

    stage = "policy lookup"
    try:
        response = await client._client.get(
            client._base_url + "/api/internal/runs/byok/selection/current", headers=client._headers
        )
        if response.status_code != 200:
            log.info("No personal planner (HTTP %d); using local mode", response.status_code)
            return None
        stage = "selection validation"
        selection = response.json()
        endpoint(selection)
        if selection["role"] != "PLANNER":
            log.warning("Unexpected personal model role; using local mode")
            return None
        stage = "native prompt"
        if not await asyncio.to_thread(confirm_byok, selection, language=language):
            return None
        stage = "Keychain read"
        key = await asyncio.to_thread(load, selection)
        return PersonalPriors(key, selection)
    except (httpx.HTTPError, ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as error:
        # Exception text can contain a credential, command arguments, or a local path.
        log.warning("Personal planner failed at %s (%s); using local mode", stage, type(error).__name__)
        return None
