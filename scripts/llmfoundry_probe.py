"""Check whether LLM Foundry can carry GPT-Live (and Realtime) WebSockets.

Run from the repo root:
    uv run python scripts/llmfoundry_probe.py

Steps, each independent:
  1. TCP   - can this machine reach the Foundry host on 443 at all?
  2. HTTP  - is the token accepted?  GET <base>/models
  3. Live  - WebSocket <base>/live/sessions + session.start with OPENAI_LIVE_MODEL
  4. Realtime - WebSocket <base>/realtime?model=gpt-realtime-2.1 (comparison only)

The token is read from .env and never printed. Step 3 opens one Live session
for a few seconds (well under a cent), then closes it.
"""
from __future__ import annotations

import asyncio
import json
import os
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

import websockets  # noqa: E402

from providers.openai_endpoint import (  # noqa: E402
    describe,
    openai_auth_headers,
    openai_base_url,
    openai_ws_url,
    using_llmfoundry,
)

TIMEOUT = float(os.environ.get("PROBE_TIMEOUT", "30"))
TOKEN = (os.environ.get("LLMFOUNDRY_TOKEN") or "").strip()
LIVE_MODEL = os.environ.get("OPENAI_LIVE_MODEL", "gpt-live-1.1").strip() or "gpt-live-1.1"
REALTIME_MODEL = os.environ.get("PROBE_REALTIME_MODEL", "gpt-realtime-2.1")


def red(text: str) -> str:
    return text.replace(TOKEN, "<TOKEN>") if TOKEN else text


def step(title: str) -> None:
    print(f"\n== {title}")


def tcp_check() -> bool:
    host = urllib.parse.urlparse(openai_base_url()).hostname or ""
    step(f"1. TCP {host}:443")
    t = time.time()
    try:
        with socket.create_connection((host, 443), timeout=TIMEOUT):
            print(f"   OK, connected in {time.time() - t:.2f}s")
            return True
    except Exception as e:
        print(f"   FAIL after {time.time() - t:.1f}s: {type(e).__name__}: {e}")
        print("   -> host unreachable from this machine (VPN / firewall / sandbox).")
        return False


def http_check() -> None:
    url = openai_base_url() + "/models"
    step(f"2. HTTP GET {url}")
    req = urllib.request.Request(url, headers=openai_auth_headers())
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            body = r.read().decode(errors="replace")
            print(f"   HTTP {r.status} - token accepted")
            try:
                ids = [m.get("id", "") for m in json.loads(body).get("data", [])]
                live = [i for i in ids if "live" in i or "realtime" in i]
                print(f"   {len(ids)} models listed; live/realtime ones: {live[:15] or 'none'}")
            except Exception:
                print("   (response is not an OpenAI model list)", red(body[:200]))
    except urllib.error.HTTPError as e:
        print(f"   HTTP {e.code}: {red(e.read().decode(errors='replace')[:300])}")
        if e.code in (401, 403):
            print("   -> token rejected or wrong format.")
    except Exception as e:
        print(f"   FAIL: {type(e).__name__}: {red(str(e))[:300]}")


async def ws_check(title: str, url: str, first_msg: dict | None) -> None:
    step(f"{title} {url}")
    try:
        async with websockets.connect(
            url, additional_headers=openai_auth_headers(), open_timeout=TIMEOUT, max_size=None
        ) as ws:
            print("   websocket upgrade: OK")
            if first_msg is not None:
                await ws.send(json.dumps(first_msg))
            for _ in range(5):
                try:
                    msg = await asyncio.wait_for(ws.recv(), timeout=TIMEOUT)
                except asyncio.TimeoutError:
                    print(f"   (no message within {TIMEOUT:.0f}s)")
                    break
                if isinstance(msg, bytes):
                    print(f"   <binary {len(msg)} bytes>")
                    continue
                data = json.loads(msg)
                kind = data.get("type")
                print(f"   recv {kind}: {red(json.dumps(data))[:400]}")
                if kind == "error":
                    print("   -> socket works, but the server refused the session (see error).")
                    break
                if kind in ("session.started", "session.created", "session.updated"):
                    print("   -> WORKS: session opened through Foundry.")
                    break
    except websockets.exceptions.InvalidStatus as e:
        r = e.response
        body = (r.body or b"").decode(errors="replace")[:400]
        print(f"   upgrade REJECTED: HTTP {r.status_code} {red(body)}")
        if r.status_code in (404, 400, 405, 426):
            print("   -> Foundry does not proxy this WebSocket route.")
        elif r.status_code in (401, 403):
            print("   -> auth refused on the WebSocket route.")
    except Exception as e:
        print(f"   FAIL: {type(e).__name__}: {red(str(e))[:400]}")


def main() -> int:
    print("mode:", describe(), f"| token length: {len(TOKEN)} | live model: {LIVE_MODEL}")
    if not using_llmfoundry():
        print("LLMFOUNDRY_TOKEN is empty in .env - nothing to test.")
        return 1
    if not tcp_check():
        return 2
    http_check()
    asyncio.run(ws_check("3. Live", openai_ws_url("/live/sessions"), {
        "type": "session.start",
        "event_id": "probe_start",
        "session": {
            "model": LIVE_MODEL,
            "instructions": "Say nothing.",
            "audio": {
                "format": {"type": "audio/pcm", "rate": 24000},
                "output": {"voice": "marin"},
            },
            "delegation": {"type": "client"},
        },
    }))
    asyncio.run(ws_check(
        "4. Realtime", f"{openai_ws_url('/realtime')}?model={REALTIME_MODEL}", None
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
