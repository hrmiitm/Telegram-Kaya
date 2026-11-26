"""ElevenLabs Conversational AI websocket provider.

ElevenLabs Agents use PCM16 mono at 16 kHz by default.  The server owns
speech detection / turn-taking, so the bridge should stream continuous audio
chunks (including silence) and react quickly to interruption events.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
from typing import AsyncIterator
from urllib import request

import websockets

from .base import Provider


class ElevenLabsProvider:
    name = "elevenlabs"
    input_rate = 16000
    output_rate = 16000

    def __init__(self) -> None:
        self.api_key = os.environ.get("ELEVENLABS_API_KEY", "")
        self.agent_id = os.environ["EL_AGENT_ID"]
        self.ws = None
        self._last_interrupt_id = -1
        self._conversation_id = None

    def _signed_url(self) -> str:
        """Return a signed websocket URL when an API key is available.

        Public agents can connect directly with agent_id, but private agents need
        a short-lived signed URL.  Prefer the signed URL whenever a key exists so
        local calls work with normal private ElevenLabs agents.
        """
        if not self.api_key:
            return f"wss://api.elevenlabs.io/v1/convai/conversation?agent_id={self.agent_id}"

        req = request.Request(
            f"https://api.elevenlabs.io/v1/convai/conversation/get-signed-url?agent_id={self.agent_id}",
            headers={"xi-api-key": self.api_key},
            method="GET",
        )
        with request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode())
        return data["signed_url"]

    def _init_payload(self) -> dict:
        payload: dict = {
            "type": "conversation_initiation_client_data",
        }

        # These runtime overrides only apply if the ElevenLabs agent allows them
        # in its Security tab.  If not allowed, leave env unset and use dashboard
        # config instead.
        override: dict = {}
        agent_override: dict = {}
        tts_override: dict = {}

        if prompt := os.environ.get("ELEVENLABS_AGENT_PROMPT"):
            agent_override["prompt"] = {"prompt": prompt}
        if first := os.environ.get("ELEVENLABS_FIRST_MESSAGE"):
            agent_override["first_message"] = first
        if voice := os.environ.get("ELEVENLABS_VOICE_ID"):
            tts_override["voice_id"] = voice
        if speed := os.environ.get("ELEVENLABS_TTS_SPEED"):
            tts_override["speed"] = float(speed)
        if stability := os.environ.get("ELEVENLABS_TTS_STABILITY"):
            tts_override["stability"] = float(stability)
        if similarity := os.environ.get("ELEVENLABS_TTS_SIMILARITY_BOOST"):
            tts_override["similarity_boost"] = float(similarity)

        if agent_override:
            override["agent"] = agent_override
        if tts_override:
            override["tts"] = tts_override
        if override:
            payload["conversation_config_override"] = override

        dynamic_variables = os.environ.get("ELEVENLABS_DYNAMIC_VARIABLES_JSON")
        if dynamic_variables:
            payload["dynamic_variables"] = json.loads(dynamic_variables)

        return payload

    async def open(self) -> None:
        url = await asyncio.to_thread(self._signed_url)
        self.ws = await websockets.connect(
            url,
            additional_headers=({"xi-api-key": self.api_key} if self.api_key else None),
            ping_interval=None,  # ElevenLabs sends explicit ping events.
            max_size=None,
        )
        await self.ws.send(json.dumps(self._init_payload()))

    async def send_audio(self, pcm16: bytes) -> None:
        if not self.ws or not pcm16:
            return
        await self.ws.send(json.dumps({
            "user_audio_chunk": base64.b64encode(pcm16).decode("ascii"),
        }))

    async def recv(self) -> AsyncIterator[dict]:
        assert self.ws is not None
        async for msg in self.ws:
            d = json.loads(msg)
            t = d.get("type")

            if t == "conversation_initiation_metadata":
                meta = d.get("conversation_initiation_metadata_event", {})
                self._conversation_id = meta.get("conversation_id")
                yield {"type": "metadata", "metadata": meta}

            elif t == "audio":
                event = d.get("audio_event", {})
                event_id = int(event.get("event_id", -1))
                if event_id <= self._last_interrupt_id:
                    continue
                yield {
                    "type": "audio",
                    "pcm": base64.b64decode(event.get("audio_base_64", "")),
                    "event_id": event_id,
                    "alignment": event.get("alignment"),
                }

            elif t == "ping":
                ping = d.get("ping_event", {})
                delay = max(0, int(ping.get("ping_ms") or 0)) / 1000
                if delay:
                    await asyncio.sleep(delay)
                await self.ws.send(json.dumps({
                    "type": "pong",
                    "event_id": ping.get("event_id"),
                }))
                yield {"type": "latency", "ping_ms": ping.get("ping_ms")}

            elif t == "interruption":
                event = d.get("interruption_event", {})
                self._last_interrupt_id = max(self._last_interrupt_id, int(event.get("event_id", -1)))
                yield {"type": "interrupt", "event_id": self._last_interrupt_id}

            elif t == "user_transcript":
                yield {
                    "type": "user_text",
                    "text": d.get("user_transcription_event", {}).get("user_transcript", ""),
                }

            elif t == "tentative_user_transcript":
                yield {
                    "type": "tentative_user_text",
                    "text": d.get("tentative_user_transcription_event", {}).get("user_transcript", ""),
                }

            elif t == "agent_response":
                yield {
                    "type": "agent_text",
                    "text": d.get("agent_response_event", {}).get("agent_response", ""),
                }

            elif t == "agent_response_correction":
                event = d.get("agent_response_correction_event", {})
                yield {
                    "type": "agent_correction",
                    "original": event.get("original_agent_response", ""),
                    "corrected": event.get("corrected_agent_response", ""),
                }

            elif t == "agent_response_complete":
                yield {"type": "agent_complete"}

            elif t == "vad_score":
                yield {"type": "vad_score", "score": d.get("vad_score_event", {}).get("vad_score")}

            elif t == "client_error":
                yield {"type": "error", "error": d.get("client_error_event", d)}

    async def close(self) -> None:
        if self.ws:
            try:
                await self.ws.close()
            except Exception:
                pass
            self.ws = None
