"""Shared live-call guard for tgcallskill.

Prevents outbound voice_intake / callback_watcher from bootout'ing the
passive bridge while a private call is still active (main cause of mid-call
hangups when a Hermes job finishes and tries to place a voice callback).
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

MARKER_PATH = Path(os.environ.get("TG_IN_CALL_MARKER", "/tmp/tgcallskill_in_call.json"))
LOCK_GLOBS = (
    "/tmp/tgcallskill_*.lock",
)
STALE_SEC = int(os.environ.get("TG_IN_CALL_STALE_SEC", "14400"))  # 4h


def mark_call_start(chat_id: int | str, *, recording_dir: str = "", extra: dict | None = None) -> None:
    payload = {
        "ts": time.time(),
        "chat_id": int(chat_id) if str(chat_id).isdigit() else chat_id,
        "pid": os.getpid(),
        "recording_dir": recording_dir or "",
        **(extra or {}),
    }
    try:
        tmp = MARKER_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload) + "\n", encoding="utf-8")
        tmp.replace(MARKER_PATH)
    except Exception:
        pass


def mark_call_end(chat_id: int | str | None = None) -> None:
    try:
        if not MARKER_PATH.exists():
            return
        if chat_id is not None:
            try:
                data = json.loads(MARKER_PATH.read_text(encoding="utf-8"))
                cid = data.get("chat_id")
                if cid is not None and str(cid) != str(chat_id):
                    return  # different call owns the marker
            except Exception:
                pass
        MARKER_PATH.unlink(missing_ok=True)
    except Exception:
        pass


def _marker_busy() -> bool:
    if not MARKER_PATH.exists():
        return False
    try:
        age = time.time() - MARKER_PATH.stat().st_mtime
        if age > STALE_SEC:
            MARKER_PATH.unlink(missing_ok=True)
            return False
        data = json.loads(MARKER_PATH.read_text(encoding="utf-8"))
        pid = int(data.get("pid") or 0)
        if pid > 0:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                MARKER_PATH.unlink(missing_ok=True)
                return False
            except PermissionError:
                pass
        return True
    except Exception:
        # If unreadable but fresh, stay safe.
        try:
            return (time.time() - MARKER_PATH.stat().st_mtime) < 3600
        except Exception:
            return False


def _pgrep_busy() -> bool:
    patterns = (
        "voice_intake_call.py",
        "EXIT_AFTER_CALL=1",
        # Live media plane: ntgcalls peer FIFO from bridge
        "ntgcalls",
    )
    try:
        out = subprocess.check_output(["pgrep", "-fl", "bridge.py"], text=True, stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError:
        out = ""
    except Exception:
        out = ""
    for line in out.splitlines():
        if "bridge.py" in line and "tgcallskill" in line.replace("\\", "/"):
            # Passive bridge alone is OK for callbacks only if not in-call.
            # Marker is authoritative for in-call; here just note bridge exists.
            pass
        if "voice_intake_call.py" in line:
            return True
        if "EXIT_AFTER_CALL=1" in line:
            return True

    for pat in patterns[:2]:
        try:
            subprocess.check_output(["pgrep", "-f", pat], text=True, stderr=subprocess.DEVNULL)
            return True
        except subprocess.CalledProcessError:
            continue
        except Exception:
            continue
    return False


def _recent_recording_busy() -> bool:
    root = Path(__file__).resolve().parent / "recordings"
    if not root.is_dir():
        return False
    now = time.time()
    try:
        for p in root.glob("call_*/caller_*.wav"):
            try:
                if now - p.stat().st_mtime < 90:
                    return True
            except Exception:
                continue
    except Exception:
        pass
    return False


def call_in_progress() -> tuple[bool, str]:
    """Return (busy, reason). Prefer over ad-hoc pgrep in callers."""
    if _marker_busy():
        return True, f"in_call_marker:{MARKER_PATH}"
    if _pgrep_busy():
        return True, "outbound_or_exit_after_call_process"
    if _recent_recording_busy():
        return True, "recent_call_wav_write"
    return False, "idle"


def assert_can_steal_bridge(force: bool = False) -> None:
    """Raise RuntimeError if bootout would kill a live call."""
    if force:
        return
    busy, reason = call_in_progress()
    if busy:
        raise RuntimeError(
            f"Refusing to stop passive bridge: live call detected ({reason}). "
            "Wait for hangup or set force only if intentional."
        )
