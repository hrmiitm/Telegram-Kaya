"""TEN websocket-example provider for tgcallskill.

Bridges Telegram call PCM to the TEN Framework websocket voice_assistant graph
through the same websocket API used by the browser UI.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import random
import subprocess
import tempfile
import time
from pathlib import Path
from typing import AsyncIterator
from urllib import request

import websockets


class TenWebSocketProvider:
    name = "ten_websocket"
    input_rate = 16000
    output_rate = 16000

    def __init__(self) -> None:
        self.http_base = os.environ.get("TEN_WS_HTTP_BASE", "http://server-hm:3015").rstrip("/")
        self.ws_base = os.environ.get("TEN_WS_WS_BASE", "ws://server-hm:3015").rstrip("/")
        self.graph_name = os.environ.get("TEN_WS_GRAPH", "voice_assistant")
        self.port = int(os.environ.get("TEN_WS_PORT", "0") or "0") or random.randint(8101, 8999)
        self.channel_name = f"telegram-{int(time.time() * 1000)}-{random.randrange(10000):04d}"
        self.request_id = f"{int(time.time() * 1000)}-{random.randrange(1000000):06d}"
        self._ws = None
        self._events: asyncio.Queue[dict | None] = asyncio.Queue()
        self._recv_task: asyncio.Task | None = None
        self._ping_task: asyncio.Task | None = None
        self._closed = False
        self.first_message = os.environ.get(
            "TEN_FIRST_MESSAGE",
            "Hi the owner, the backend agent is connected through TEN. Say something, then wait a few seconds.",
        ).strip()
        self._first_message_sent = False

    async def open(self) -> None:
        await asyncio.to_thread(self._start_agent)
        last_exc = None
        for _ in range(int(os.environ.get("TEN_WS_CONNECT_ATTEMPTS", "12"))):
            try:
                self._ws = await websockets.connect(f"{self.ws_base}/ws/{self.port}", ping_interval=20, ping_timeout=20)
                break
            except Exception as e:
                last_exc = e
                await asyncio.sleep(float(os.environ.get("TEN_WS_CONNECT_RETRY_SECONDS", "1")))
        if self._ws is None:
            raise RuntimeError(f"TEN websocket connect failed after retries: {last_exc!r}")
        self._recv_task = asyncio.create_task(self._reader())
        self._ping_task = asyncio.create_task(self._pinger())
        await self._events.put({"type": "metadata", "metadata": {"url": self.http_base, "port": self.port, "channel": self.channel_name}})

    async def queue_first_message(self) -> None:
        """Play a local greeting so the Telegram caller knows the bridge is live."""
        if self._first_message_sent or not self.first_message:
            return
        self._first_message_sent = True
        await self._events.put({"type": "agent_text", "text": self.first_message})
        try:
            pcm = await asyncio.to_thread(self._synthesize_local_greeting, self.first_message)
            if pcm:
                await self._events.put({"type": "audio", "pcm": pcm, "sample_rate": self.output_rate})
        except Exception as e:
            await self._events.put({"type": "error", "error": f"Greeting synthesis failed: {e!r}"})

    def _synthesize_local_greeting(self, text: str) -> bytes:
        with tempfile.TemporaryDirectory() as td:
            aiff = Path(td) / "greeting.aiff"
            pcm = Path(td) / "greeting.pcm"
            subprocess.run(["say", "-o", str(aiff), text], check=True, timeout=20)
            subprocess.run([
                "ffmpeg", "-v", "error", "-y", "-i", str(aiff),
                "-f", "s16le", "-ac", "1", "-ar", str(self.output_rate), str(pcm),
            ], check=True, timeout=20)
            return pcm.read_bytes()

    def _post_json(self, path: str, payload: dict, timeout: int = 20) -> dict:
        req = request.Request(
            f"{self.http_base}{path}",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())

    def _start_agent(self) -> None:
        data = self._post_json("/api/agents/start", {
            "request_id": self.request_id,
            "channel_name": self.channel_name,
            "user_uid": 176573,
            "graph_name": self.graph_name,
            "properties": {"websocket_server": {"port": self.port}},
            "timeout": -1,
        }, timeout=60)
        code = int(data.get("code", -1))
        if code != 0:
            raise RuntimeError(f"TEN start failed: {data}")

    async def _pinger(self) -> None:
        while not self._closed:
            try:
                await asyncio.to_thread(self._post_json, "/api/agents/ping", {"channel_name": self.channel_name}, 10)
            except Exception as e:
                await self._events.put({"type": "error", "error": f"TEN ping failed: {e!r}"})
            await asyncio.sleep(3)

    async def send_audio(self, pcm16: bytes) -> None:
        if self._closed or not self._ws or not pcm16:
            return
        msg = {"audio": base64.b64encode(pcm16).decode("ascii"), "metadata": {}}
        try:
            await self._ws.send(json.dumps(msg))
        except Exception as e:
            await self._events.put({"type": "error", "error": f"TEN audio send failed: {e!r}"})

    async def _reader(self) -> None:
        try:
            assert self._ws is not None
            async for raw in self._ws:
                try:
                    msg = json.loads(raw)
                except Exception:
                    continue
                typ = msg.get("type")
                if typ == "audio" and msg.get("audio"):
                    metadata = msg.get("metadata") or {}
                    sample_rate = int(metadata.get("sample_rate") or self.output_rate)
                    await self._events.put({
                        "type": "audio",
                        "pcm": base64.b64decode(msg["audio"]),
                        "sample_rate": sample_rate,
                    })
                elif typ == "data":
                    name = msg.get("name")
                    data = msg.get("data") or {}
                    if name == "text_data" and data.get("data_type") == "transcribe":
                        text = (data.get("text") or "").strip()
                        if not text:
                            continue
                        role = data.get("role")
                        is_final = bool(data.get("is_final"))
                        if role == "user" and is_final:
                            await self._events.put({"type": "user_text", "text": text})
                        elif role == "assistant":
                            await self._events.put({"type": "agent_text", "text": text})
                    elif name in ("asr_result",):
                        text = (data.get("text") or data.get("transcript") or "").strip()
                        if text and (data.get("is_final") or data.get("final")):
                            await self._events.put({"type": "user_text", "text": text})
                elif typ == "error":
                    await self._events.put({"type": "error", "error": msg.get("error") or str(msg)})
        except Exception as e:
            if not self._closed:
                await self._events.put({"type": "error", "error": f"TEN ws reader failed: {e!r}"})

    async def recv(self) -> AsyncIterator[dict]:
        while True:
            ev = await self._events.get()
            if ev is None:
                break
            yield ev

    async def close(self) -> None:
        self._closed = True
        for task in (self._recv_task, self._ping_task):
            if task:
                task.cancel()
        if self._ws:
            try:
                await self._ws.close()
            except Exception:
                pass
        try:
            await asyncio.to_thread(self._post_json, "/api/agents/stop", {"channel_name": self.channel_name}, 10)
        except Exception:
            pass
        await self._events.put(None)
