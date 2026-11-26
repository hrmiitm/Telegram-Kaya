"""xAI Grok Voice Agent via LiteLLM /v1/realtime.

Same Telegram tool surface as the OpenAI provider — only the speech-to-speech
runtime changes. Do not thin or rewrite tools here.

LiteLLM alias: grok-voice-latest → xAI grok-voice-latest (hot OAuth via
xai-realtime-bridge on the SG gateway).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os

import websockets

from .openai_realtime import (
    OpenAIRealtimeProvider,
    _realtime_speed,
    _voice_tool_schemas,
)

log = logging.getLogger("telecall.grok")

DEFAULT_VOICE_MODEL = "grok-voice-latest"
DEFAULT_LITELLM_BASE = "http://100.64.0.1:4000/v1"


def _http_to_ws(base: str) -> str:
    base = (base or "").strip().rstrip("/")
    if base.startswith("https://"):
        return "wss://" + base[len("https://") :]
    if base.startswith("http://"):
        return "ws://" + base[len("http://") :]
    if base.startswith("ws://") or base.startswith("wss://"):
        return base
    return "wss://" + base.lstrip("/")


def _realtime_base() -> str:
    return (
        os.environ.get("GROK_REALTIME_BASE_URL")
        or os.environ.get("LITELLM_API_BASE")
        or os.environ.get("OPENAI_BASE_URL")
        or DEFAULT_LITELLM_BASE
    )


def _clamp_speed(value: float) -> float:
    return min(1.5, max(0.7, value))


class GrokProvider(OpenAIRealtimeProvider):
    """Production Grok Voice runtime; inherits tool dispatch / hangup / job watch."""

    name = "grok"

    def __init__(self) -> None:
        self.api_key = (
            os.environ.get("LITELLM_API_KEY")
            or os.environ.get("LINTWARE_API_KEY")
            or os.environ.get("GROK_REALTIME_API_KEY")
            or ""
        )
        if not self.api_key:
            raise RuntimeError(
                "Grok voice needs LITELLM_API_KEY or LINTWARE_API_KEY "
                "(your LiteLLM virtual key)"
            )
        self.model = os.environ.get("GROK_VOICE_MODEL") or os.environ.get(
            "GROK_REALTIME_MODEL", DEFAULT_VOICE_MODEL
        )
        self.voice = os.environ.get("GROK_VOICE", "eve")
        self.ws = None
        self._response_active = False
        self._pending_response_create = False
        self._first_message_sent = False
        self._call_end_requested = False
        self._call_end_reason = ""
        self._call_end_spoke_closing = False
        self._tool_work_in_flight = 0
        self._watched_jobs: set[str] = set()
        self._job_watch_task = None
        self._closing = False
        self._caller_policy: dict | None = None

    async def open(self) -> None:
        self._closing = False
        if self._caller_policy is not None:
            self.configure_caller(self._caller_policy)
        ws_base = _http_to_ws(_realtime_base())
        if ws_base.endswith("/v1"):
            url = f"{ws_base}/realtime?model={self.model}"
        elif "/v1/" in ws_base or ws_base.endswith("/realtime"):
            url = f"{ws_base}?model={self.model}" if "?" not in ws_base else ws_base
        else:
            url = f"{ws_base}/v1/realtime?model={self.model}"
        speed = _clamp_speed(_realtime_speed(self._caller_policy))
        self.ws = await websockets.connect(
            url,
            additional_headers={
                "Authorization": f"Bearer {self.api_key}",
                "OpenAI-Beta": "realtime=v1",
            },
            max_size=16 * 1024 * 1024,
        )
        await self.ws.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "instructions": self._instructions(),
                        "voice": self.voice,
                        "turn_detection": {
                            "type": "server_vad",
                            "threshold": float(
                                os.environ.get(
                                    "GROK_VAD_THRESHOLD",
                                    os.environ.get("OPENAI_VAD_THRESHOLD", "0.70"),
                                )
                            ),
                            "prefix_padding_ms": int(
                                os.environ.get(
                                    "GROK_VAD_PREFIX_PADDING_MS",
                                    os.environ.get("OPENAI_VAD_PREFIX_PADDING_MS", "400"),
                                )
                            ),
                            "silence_duration_ms": int(
                                os.environ.get(
                                    "GROK_VAD_SILENCE_DURATION_MS",
                                    os.environ.get("OPENAI_VAD_SILENCE_DURATION_MS", "900"),
                                )
                            ),
                        },
                        "tools": _voice_tool_schemas(self._caller_policy),
                        "audio": {
                            "input": {
                                "format": {
                                    "type": "audio/pcm",
                                    "rate": self.input_rate,
                                }
                            },
                            "output": {
                                "format": {
                                    "type": "audio/pcm",
                                    "rate": self.output_rate,
                                },
                                "speed": speed,
                            },
                        },
                    },
                }
            )
        )
        log.info(
            "grok realtime session opened via LiteLLM model=%s voice=%s speed=%s caller=%s",
            self.model,
            self.voice,
            speed,
            (self._caller_policy or {}).get("name"),
        )
        self._job_watch_task = asyncio.create_task(self._watch_hermes_jobs())
