"""Voice-agent providers for tgcallskill.

Every provider implements the same async interface (see base.Provider) so
bridge.py is agnostic to which one is configured. The active provider is
chosen by the VOICE_PROVIDER env var.
"""
from __future__ import annotations
import logging
import os

from .base import Provider


def make_provider() -> Provider:
    kind = os.environ.get("VOICE_PROVIDER", "openai_live").lower()
    if kind in ("elevenlabs", "el", "11labs"):
        from .elevenlabs import ElevenLabsProvider
        return ElevenLabsProvider()
    if kind in ("openai", "openai_realtime"):
        from .openai_realtime import OpenAIRealtimeProvider
        return OpenAIRealtimeProvider()
    if kind in ("openai_live", "live", "gpt_live", "gptlive"):
        from .openai_endpoint import using_llmfoundry
        if using_llmfoundry():
            # GPT-Live cannot run via LLM Foundry (no WebSocket proxying, and the
            # Live API rejects ek_ client secrets). Realtime can, so use it.
            logging.getLogger("telecall.providers").warning(
                "VOICE_PROVIDER=%s but LLMFOUNDRY_TOKEN is set: GPT-Live cannot run "
                "through LLM Foundry, using OpenAI Realtime (%s) instead",
                kind, os.environ.get("OPENAI_REALTIME_MODEL", "gpt-realtime-2.1"),
            )
            from .openai_realtime import OpenAIRealtimeProvider
            return OpenAIRealtimeProvider()
        from .openai_live import OpenAILiveProvider
        return OpenAILiveProvider()
    if kind in ("gemini", "gemini_live", "google"):
        from .gemini_live import GeminiLiveProvider
        return GeminiLiveProvider()
    if kind in ("grok", "xai"):
        from .grok import GrokProvider
        return GrokProvider()
    if kind in ("dograh", "dograph"):
        from .dograh import DograhProvider
        return DograhProvider()
    if kind in ("ten", "ten_websocket", "tenws"):
        from .ten_websocket import TenWebSocketProvider
        return TenWebSocketProvider()
    raise SystemExit(
        f"Unknown VOICE_PROVIDER={kind!r}. "
        "Supported: openai_live (default), openai, elevenlabs, gemini, grok, dograh, ten."
    )


__all__ = ["Provider", "make_provider"]
