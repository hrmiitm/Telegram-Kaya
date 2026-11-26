#!/usr/bin/env python3
"""Live-path self-test for the tgcallskill voice bridge.

Runs the GPT-Live provider end-to-end WITHOUT placing a Telegram call, so a
broken config fails here in ~60s instead of mid-conversation with Vas.

What it asserts:
  1. The resolved provider is the Live path and delegation mode is as configured
     (catches a hardcoded VOICE_PROVIDER or a stale exported var).
  2. The Hermes api_server the delegation targets is reachable.
  3. `session.start` reaches `session.started`.
  4. The greeting produces REAL audio (RMS above a floor, not just bytes).
  5. A spoken question drives delegation and comes back with a non-empty answer.
  6. `--check-hangup` additionally verifies request_call_end emits `end_call`.

Usage:
    uv run python scripts/live_path_selftest.py
    uv run python scripts/live_path_selftest.py --question "what's on my calendar tomorrow"
    uv run python scripts/live_path_selftest.py --question "hi" --check-hangup --no-greeting
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import subprocess
import sys
import time
from array import array
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

EVENTS = ROOT / "recordings" / "tool_events.jsonl"
FFMPEG = str(ROOT / ".venv" / "bin" / "ffmpeg")
if not Path(FFMPEG).exists():
    FFMPEG = "ffmpeg"

OK, BAD, WARN = "PASS", "FAIL", "WARN"
_results: list[tuple[str, str, str]] = []


def record(status: str, label: str, detail: str = "") -> None:
    _results.append((status, label, detail))
    print(f"  [{status}] {label}" + (f" — {detail}" if detail else ""), flush=True)


def load_env() -> None:
    """Load tgcallskill/.env, resolving __KEYCHAIN__ refs like bridge.py does."""
    f = ROOT / ".env"
    for line in f.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if v.startswith("__KEYCHAIN__:"):
            _, service, account = v.split(":", 2)
            v = subprocess.check_output(
                ["security", "find-generic-password", "-w", "-a", account, "-s", service],
                text=True).strip()
        os.environ[k] = v


def tts_pcm(text: str, out: Path) -> bytes:
    """Synthesize `text` to raw mono PCM16 @24k using macOS `say` + ffmpeg."""
    aiff = out.with_suffix(".aiff")
    subprocess.run(["say", "-v", "Samantha", "-o", str(aiff), text], check=True)
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(aiff),
                    "-f", "s16le", "-ac", "1", "-ar", "24000", str(out)], check=True)
    return out.read_bytes()


def rms_of(pcm: bytes) -> float:
    samples = array("h")
    samples.frombytes(pcm[: len(pcm) // 2 * 2])
    if not samples:
        return 0.0
    return math.sqrt(sum(s * s for s in samples) / len(samples))


async def run(args: argparse.Namespace) -> int:
    from providers import make_provider
    import hermes_api_client as hac
    from voice_caller_policy import resolve_caller_policy

    print("tgcallskill Live-path self-test\n")

    # ---- 1. provider + delegation mode -------------------------------------
    # Providers are duck-typed (bridge.py checks hasattr too), so type as Any.
    provider: Any = make_provider()
    name = getattr(provider, "name", "?")
    mode = getattr(provider, "delegation_mode", None)
    if name == "openai_live":
        record(OK, "provider is the Live path", f"name={name}")
    elif name == "openai":
        record(BAD, "provider is the Live path",
               "resolved to 'openai' (Realtime) — check VOICE_PROVIDER in .env "
               "and any exported VOICE_PROVIDER in this shell")
    else:
        record(BAD, "provider is the Live path", f"name={name}")

    if mode is None:
        record(BAD, "delegation mode", "provider has no delegation_mode (not a Live provider)")
    else:
        expected = os.environ.get("OPENAI_LIVE_DELEGATION", "client").strip().lower()
        record(OK if mode == expected else BAD, "delegation mode",
               f"mode={mode} expected={expected}")

    # ---- 2. Hermes api_server reachable ------------------------------------
    if "client" in str(mode):
        if hac.hermes_api_available(force=True):
            record(OK, "Hermes api_server reachable", hac.hermes_api_base_url())
        else:
            record(BAD, "Hermes api_server reachable",
                   f"not reachable at {hac.hermes_api_base_url()} — delegation will fail")
    else:
        record(WARN, "Hermes api_server", "skipped (responses delegation mode)")

    # ---- 3. session start --------------------------------------------------
    policy = resolve_caller_policy(args.peer)
    if policy is None:
        record(BAD, "caller policy", f"no caller policy for peer {args.peer}")
        return 1
    provider.configure_caller(policy)
    t0 = time.time()
    try:
        await provider.open()
    except SystemExit as e:
        record(BAD, "session.started", str(e))
        return 1
    record(OK, "session.started", f"{time.time()-t0:.1f}s")

    ev_start = EVENTS.stat().st_size if EVENTS.exists() else 0
    state = {"audio": bytearray(), "last": 0.0, "agent": [], "ended": None}
    stop = asyncio.Event()

    async def drain() -> None:
        async for ev in provider.recv():
            t = ev.get("type")
            if t == "audio":
                state["audio"].extend(ev["pcm"])
                state["last"] = time.time()
            elif t == "agent_text":
                state["agent"].append(ev["text"])
            elif t == "end_call":
                state["ended"] = ev.get("reason")
                stop.set()
                return

    async def feeder() -> None:
        frame = b"\x00\x00" * 480  # 20ms @24k
        while not stop.is_set():
            try:
                await provider.send_audio(frame)
            except Exception:
                return
            await asyncio.sleep(0.02)

    d = asyncio.create_task(drain())
    f = asyncio.create_task(feeder())

    # ---- 4. greeting produces real audio -----------------------------------
    if args.no_greeting:
        record(WARN, "greeting audio", "skipped (--no-greeting)")
    else:
        await asyncio.sleep(1.0)
        await provider.queue_first_message(outbound=False)
        deadline = time.time() + args.greeting_timeout
        while time.time() < deadline:
            await asyncio.sleep(0.5)
            if state["audio"] and (time.time() - state["last"]) > 2.0:
                break
        pcm = bytes(state["audio"])
        rms = rms_of(pcm)
        secs = len(pcm) / 2 / 24000
        if rms > 200:
            record(OK, "greeting audio", f"{secs:.1f}s, RMS {rms:.0f} (real speech)")
        elif pcm:
            record(BAD, "greeting audio", f"{secs:.1f}s but RMS {rms:.0f} — silence, not speech")
        else:
            record(BAD, "greeting audio", "no output audio at all")

    # ---- 5. delegation round-trip ------------------------------------------
    if args.question:
        pcm = tts_pcm(args.question, Path("/tmp/live_selftest_q.pcm"))
        state["audio"].clear()
        for i in range(0, len(pcm), 960):
            await provider.send_audio(pcm[i:i + 960])
            await asyncio.sleep(0.02)
        print(f"  .... asked {args.question!r}; waiting for the backend", flush=True)

        deadline = time.time() + args.delegation_timeout
        outcome = None
        while time.time() < deadline:
            await asyncio.sleep(1.0)
            if EVENTS.exists():
                with EVENTS.open() as fh:
                    fh.seek(ev_start)
                    for line in fh:
                        try:
                            e = json.loads(line)
                        except Exception:
                            continue
                        ev = str(e.get("event", ""))
                        if ev in ("live_delegation_done", "live_delegation_failed"):
                            outcome = e
            # the answer is also spoken back
            if outcome and state["agent"]:
                break
        if outcome is None:
            record(BAD, "delegation round-trip", f"no completion within {args.delegation_timeout}s")
        elif outcome.get("event") == "live_delegation_done":
            record(OK, "delegation round-trip",
                   f"{outcome.get('elapsed_s')}s — {str(outcome.get('text_preview'))[:90]!r}")
        else:
            record(BAD, "delegation round-trip",
                   f"failed: {outcome.get('error') or 'empty body from api_server'}")

    # ---- 6. hangup ---------------------------------------------------------
    if args.check_hangup:
        await asyncio.sleep(0.5)
        t_req = time.time()
        await provider._run_tool("selftest_hangup", "request_call_end",
                                 json.dumps({"reason": "self-test"}))
        try:
            await asyncio.wait_for(stop.wait(), timeout=args.hangup_timeout)
            record(OK, "hangup", f"end_call {time.time()-t_req:.1f}s after request_call_end")
        except asyncio.TimeoutError:
            record(BAD, "hangup", f"no end_call within {args.hangup_timeout}s — call would hang open")

    stop.set()
    d.cancel(); f.cancel()
    for t in (d, f):
        try:
            await t
        except (asyncio.CancelledError, Exception):
            pass
    try:
        await provider.close()
    except Exception:
        pass

    failed = [r for r in _results if r[0] == BAD]
    print(f"\n{len(_results) - len(failed)}/{len(_results)} checks passed")
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--question", default="",
                    help="spoken question to send (default: none, greeting checks only)")
    ap.add_argument("--peer", type=int,
                    default=int(os.environ.get("OWNER_USER_ID") or 0),
                    help="Telegram user id for the caller-policy check")
    ap.add_argument("--no-greeting", action="store_true", help="skip the greeting check")
    ap.add_argument("--check-hangup", action="store_true", help="also verify request_call_end")
    ap.add_argument("--greeting-timeout", type=float, default=20.0)
    ap.add_argument("--delegation-timeout", type=float, default=140.0)
    ap.add_argument("--hangup-timeout", type=float, default=14.0)
    args = ap.parse_args()
    load_env()
    os.chdir(ROOT)
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
