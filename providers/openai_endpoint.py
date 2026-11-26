"""Where the OpenAI voice providers connect, and how they authenticate.

Two modes, picked from the environment:

* **LLM Foundry** (when ``LLMFOUNDRY_TOKEN`` is set): connect to
  ``LLMFOUNDRY_BASE_URL`` (default ``https://your-proxy.example.com/openai/v1``)
  and send ``Authorization: Bearer <LLMFOUNDRY_TOKEN>[:<LLMFOUNDRY_PROJECT>]``.
* **OpenAI direct** (otherwise): connect to ``https://api.openai.com/v1`` with
  ``Authorization: Bearer <OPENAI_API_KEY>``.

The base URL is an http(s) URL ending in ``/v1``. It is turned into ws(s) for
the WebSocket routes (``/live/sessions``, ``/realtime``).

LLM Foundry does not proxy WebSocket upgrades (it drops ``Sec-WebSocket-Key``),
so the Realtime path uses :func:`realtime_target`: mint a short-lived OpenAI
client secret (``ek_...``) through Foundry over plain HTTP, then connect
directly to ``wss://api.openai.com/v1/realtime`` with it. The Live API
(``gpt-live-*``) rejects those client secrets, so it cannot run via Foundry.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import urllib.error
import urllib.request
import uuid

log = logging.getLogger("telecall.openai_endpoint")

OPENAI_DEFAULT_BASE = "https://api.openai.com/v1"
OPENAI_REALTIME_WS = "wss://api.openai.com/v1/realtime"
LLMFOUNDRY_DEFAULT_BASE = "https://your-proxy.example.com/openai/v1"


def _env(name: str) -> str:
    return (os.environ.get(name) or "").strip()


def using_llmfoundry() -> bool:
    return bool(_env("LLMFOUNDRY_TOKEN"))


def openai_base_url() -> str:
    if using_llmfoundry():
        base = _env("LLMFOUNDRY_BASE_URL") or LLMFOUNDRY_DEFAULT_BASE
    else:
        base = OPENAI_DEFAULT_BASE
    return base.rstrip("/")


def openai_ws_url(path: str) -> str:
    """``path`` like ``/live/sessions`` -> ``wss://<base>/live/sessions``."""
    base = openai_base_url()
    if base.startswith("https://"):
        base = "wss://" + base[len("https://"):]
    elif base.startswith("http://"):
        base = "ws://" + base[len("http://"):]
    elif not base.startswith(("ws://", "wss://")):
        base = "wss://" + base.lstrip("/")
    return base + "/" + path.lstrip("/")


def openai_bearer() -> str:
    """The bearer credential, or "" if none is configured."""
    if using_llmfoundry():
        token = _env("LLMFOUNDRY_TOKEN")
        project = _env("LLMFOUNDRY_PROJECT")
        return f"{token}:{project}" if project else token
    return _env("OPENAI_API_KEY")


def openai_auth_headers() -> dict[str, str]:
    bearer = openai_bearer()
    return {"Authorization": f"Bearer {bearer}"} if bearer else {}


def describe() -> str:
    """Safe, secret-free summary for logs."""
    who = "llmfoundry" if using_llmfoundry() else "openai"
    return f"{who} base={openai_base_url()}"


def _mint_realtime_client_secret(model: str) -> str:
    """POST <foundry>/realtime/client_secrets -> short-lived ``ek_...`` key.

    The nonce makes every body unique: Foundry caches identical POST bodies and
    would otherwise hand back an already-used session/key. The session config
    here is minimal; the provider sends the full ``session.update`` after connect.
    """
    body = {"session": {
        "type": "realtime",
        "model": model,
        "instructions": f"Voice session {uuid.uuid4().hex[:12]}",
    }}
    req = urllib.request.Request(
        openai_base_url() + "/realtime/client_secrets",
        data=json.dumps(body).encode(),
        headers={**openai_auth_headers(), "Content-Type": "application/json"},
    )
    timeout = float(os.environ.get("LLMFOUNDRY_SECRET_TIMEOUT", "10") or "10")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.load(r)
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:300]
        raise RuntimeError(f"LLM Foundry client_secrets HTTP {e.code}: {detail}") from None
    value = data.get("value") or (data.get("client_secret") or {}).get("value")
    if not isinstance(value, str) or not value:
        raise RuntimeError("LLM Foundry client_secrets response had no key")
    return value


async def realtime_target(model: str) -> tuple[str, dict[str, str]]:
    """(websocket URL, headers) for a Realtime session with ``model``."""
    if using_llmfoundry():
        base = openai_base_url()
        log.info("requesting realtime client secret from %s", base)
        t0 = time.monotonic()
        # Hard cap: urllib's own timeout does not cover DNS resolution.
        limit = float(os.environ.get("LLMFOUNDRY_SECRET_TIMEOUT", "10") or "10") + 5
        try:
            key = await asyncio.wait_for(
                asyncio.to_thread(_mint_realtime_client_secret, model), timeout=limit
            )
        except asyncio.TimeoutError:
            raise RuntimeError(
                f"LLM Foundry did not answer within {limit:.0f}s at {base} - "
                "check LLMFOUNDRY_BASE_URL and network/VPN"
            ) from None
        except Exception as e:
            raise RuntimeError(f"LLM Foundry client secret failed at {base}: {e}") from None
        log.info("got realtime client secret in %.2fs", time.monotonic() - t0)
        return f"{OPENAI_REALTIME_WS}?model={model}", {"Authorization": f"Bearer {key}"}
    return f"{openai_ws_url('/realtime')}?model={model}", openai_auth_headers()
