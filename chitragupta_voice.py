"""Chitragupta speaks its own results, in its own voice.

When a background task finishes during a call, the result is turned into
speech with OpenAI TTS (a different voice and tone from the voice assistant)
and streamed straight into the call. The voice model is told what Chitragupta
said, so it does not repeat it and can answer follow-ups.

Turn off with CHITRAGUPTA_OWN_VOICE=0: results are then read out by the voice
assistant itself, as before.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Callable

from providers.openai_endpoint import openai_auth_headers, openai_base_url

TTS_RATE = 24000  # OpenAI TTS "pcm" = 24 kHz, 16-bit, mono

DEFAULT_STYLE = (
    "You are Chitragupta, the keeper of records: calm and wise, with a deep, warm voice "
    "and a hint of gravitas. Speak at a steady, natural conversational pace - not slow - "
    "clearly, like a trusted advisor reporting back briefly."
)


def _env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


def assistant_name() -> str:
    return _env("VOICE_ASSISTANT_NAME", "Kaya") or "Kaya"


def enabled() -> bool:
    return _env("CHITRAGUPTA_OWN_VOICE", "1").lower() not in {"0", "false", "no"}


def spoken_text(report: str) -> tuple[str, bool]:
    """(intro + first sentences of the result, whether it was shortened).

    Kept within CHITRAGUPTA_VOICE_MAX_CHARS (~20 s of speech at 350).
    """
    try:
        limit = int(_env("CHITRAGUPTA_VOICE_MAX_CHARS", "350"))
    except ValueError:
        limit = 350
    text = re.sub(r"[*_`#>|]+", "", report or "")          # drop markdown marks
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)  # [label](url) -> label
    text = re.sub(r"https?://\S+", "", text)              # URLs are unspeakable
    text = re.sub(r"\s+", " ", text).strip()
    shortened = len(text) > limit
    if shortened:
        cut = text[:limit]
        end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
        text = cut[: end + 1] if end > limit // 3 else cut.rsplit(" ", 1)[0] + "."
        text += " " + _env("CHITRAGUPTA_VOICE_MORE", "I've sent you the full details as a message.")
    intro = _env("CHITRAGUPTA_VOICE_INTRO", "{assistant}, I have completed the task.").replace(
        "{assistant}", assistant_name()
    )
    return (f"{intro} {text}".strip() if intro else text), shortened


def stream_tts(text: str, on_chunk: Callable[[bytes], None]) -> int:
    """Synthesize ``text`` and call ``on_chunk`` with 24 kHz PCM as it streams in.

    Runs in a worker thread. Returns the number of bytes delivered; raises on failure.
    """
    body = {
        "model": _env("CHITRAGUPTA_TTS_MODEL", "gpt-4o-mini-tts"),
        "voice": _env("CHITRAGUPTA_VOICE", "onyx"),
        "input": text,
        "instructions": _env("CHITRAGUPTA_VOICE_STYLE", DEFAULT_STYLE),
        "response_format": "pcm",
    }
    req = urllib.request.Request(
        openai_base_url() + "/audio/speech",
        data=json.dumps(body).encode(),
        headers={**openai_auth_headers(), "Content-Type": "application/json"},
    )
    total = 0
    carry = b""
    with urllib.request.urlopen(req, timeout=60) as r:
        while True:
            chunk = r.read(9600)  # ~0.2 s of audio
            if not chunk:
                break
            chunk = carry + chunk
            usable = len(chunk) - (len(chunk) % 2)  # whole 16-bit samples only
            carry = chunk[usable:]
            if usable:
                on_chunk(chunk[:usable])
                total += usable
    return total
