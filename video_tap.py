"""Caller video (camera / screen share) -> snapshots for the voice model.

The bridge records the caller's camera and screen alongside audio; pytgcalls
delivers raw frames (usually I420). We keep only the newest frame, and every
VOICE_VIDEO_SNAPSHOT_SECONDS - when the picture has changed - convert it to a
small JPEG, add it to the live conversation and save it in the call folder
(frames/), where Chitragupta can analyse it.
"""
from __future__ import annotations

import asyncio
import logging
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

log = logging.getLogger("telecall.video")


def enabled() -> bool:
    return (os.environ.get("VOICE_VIDEO", "1") or "1").strip().lower() not in {"0", "false", "no"}


def _pix_fmt(size: int, w: int, h: int) -> str | None:
    if size == w * h * 3 // 2:
        return "yuv420p"   # I420, what WebRTC delivers
    if size == w * h * 4:
        return "rgba"
    if size == w * h * 3:
        return "rgb24"
    return None


def signature(frame: dict[str, Any], grid_w: int = 24, grid_h: int = 14) -> list[int]:
    """Coarse brightness grid, to tell whether the picture changed."""
    data, w, h = frame["data"], frame["w"], frame["h"]
    fmt = _pix_fmt(len(data), w, h)
    step = 1 if fmt == "yuv420p" else (4 if fmt == "rgba" else 3)
    out = []
    for gy in range(grid_h):
        y = int((gy + 0.5) * h / grid_h)
        for gx in range(grid_w):
            x = int((gx + 0.5) * w / grid_w)
            i = (y * w + x) * step
            out.append(data[i] if i < len(data) else 0)
    return out


def changed(a: list[int] | None, b: list[int], threshold: float) -> bool:
    if not a or len(a) != len(b):
        return True
    return sum(abs(x - y) for x, y in zip(a, b)) / len(b) > threshold


def to_jpeg(frame: dict[str, Any], max_width: int = 768) -> bytes | None:
    data, w, h, rot = frame["data"], frame["w"], frame["h"], int(frame.get("rot") or 0)
    fmt = _pix_fmt(len(data), w, h)
    ffmpeg = os.environ.get("FFMPEG_BIN") or shutil.which("ffmpeg")
    if not fmt or not ffmpeg or w <= 0 or h <= 0:
        return None
    filters = []
    if rot % 360 == 90:
        filters.append("transpose=1")
    elif rot % 360 == 180:
        filters += ["hflip", "vflip"]
    elif rot % 360 == 270:
        filters.append("transpose=2")
    filters.append(f"scale='min({max_width},iw)':-2")
    try:
        proc = subprocess.run(
            [ffmpeg, "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", fmt, "-s", f"{w}x{h}",
             "-i", "-", "-frames:v", "1", "-vf", ",".join(filters), "-q:v", "5", "-f", "mjpeg", "-"],
            input=data, capture_output=True, timeout=10,
        )
        return proc.stdout or None
    except Exception as e:
        log.info("jpeg conversion failed: %s", e)
        return None


def store_frame(state: dict[str, Any], device: str, frame) -> None:
    """Called for every incoming frame: keep only the newest one (cheap)."""
    info = frame.info
    state["video_frame"] = {
        "data": frame.frame, "w": info.width, "h": info.height, "rot": info.rotation,
        "device": device, "ts": time.time(),
    }


async def video_loop(state: dict[str, Any], provider) -> None:
    """Per call: turn the newest frame into snapshots for the voice model."""
    period = float(os.environ.get("VOICE_VIDEO_SNAPSHOT_SECONDS", "3") or "3")
    threshold = float(os.environ.get("VOICE_VIDEO_CHANGE_THRESHOLD", "6") or "6")
    max_saved = int(os.environ.get("VOICE_VIDEO_MAX_SAVED_FRAMES", "300") or "300")
    frames_dir = Path(state["recording_dir"]) / "frames"
    active_device: str | None = None
    last_sig: list[int] | None = None
    last_sent = 0.0
    saved = 0
    while True:
        await asyncio.sleep(1.0)
        frame = state.get("video_frame")
        fresh = frame is not None and time.time() - frame["ts"] < 6
        if not fresh:
            if active_device:
                log.info("caller video off")
                active_device, last_sig = None, None
                await provider.clear_images()
                await provider.notify("The caller turned their video off.", respond=False)
            continue
        if active_device != frame["device"]:
            active_device = frame["device"]
            last_sig, last_sent = None, 0.0
            what = "screen share" if active_device == "screen" else "camera"
            log.info("caller video on (%s) %sx%s", what, frame["w"], frame["h"])
            await provider.notify(
                f"The caller turned on their {what}. You will now receive snapshots of it.",
                respond=False,
            )
        if time.time() - last_sent < period:
            continue
        sig = signature(frame)
        if not changed(last_sig, sig, threshold):
            continue
        jpeg = await asyncio.to_thread(to_jpeg, frame)
        if not jpeg:
            log.info("could not convert video frame (%sx%s, %d bytes)", frame["w"], frame["h"], len(frame["data"]))
            last_sent = time.time()
            continue
        last_sig, last_sent = sig, time.time()
        stamp = time.strftime("%H%M%S")
        await provider.add_image(jpeg, note=f"[{active_device} snapshot {stamp}]")
        if saved < max_saved:
            try:
                frames_dir.mkdir(parents=True, exist_ok=True)
                (frames_dir / f"{stamp}_{active_device}.jpg").write_bytes(jpeg)
                saved += 1
            except Exception:
                pass
