"""Chitragupta's data store: one folder holding everything about every caller.

Layout (root = CLAUDE_CODE_WORKDIR, default ~/chitragupta; it is also the
working folder of the Chitragupta agent, so the agent can read all of it and
write inside it):

    ~/chitragupta/
      CLAUDE.md                     how the agent should use this folder
      people/<chat_id>/
        profile.json                name, username, phone (if visible)
        chat.jsonl                  Telegram chat with this person, one message per line
        files/                      attachments they sent (downloaded)
        calls.jsonl                 index: one line per call, with its summary
        calls/<YYYYmmdd-HHMMSS>/
          call.json                 metadata: start, end, duration, files, summary
          transcript.jsonl          live transcript (written during the call)
          transcript.txt            readable transcript (after the call)
          caller_*.wav, agent_48k.wav  raw audio, each side
          call.mp3                  both sides mixed (after the call)
          frames/                   camera / screen snapshots (when the caller used video)
          summary.md                short summary (after the call)
      outbox/                       drop a JSON file here to send a Telegram message
        sent/  failed/
      work/                         scratch space for tasks

Run as a script for the post-call step (spawned detached by the bridge):
    python chitragupta_store.py finalize <call_dir>
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
LAYOUT_VERSION = "4"


def enabled() -> bool:
    return (os.environ.get("CHITRAGUPTA_STORE", "1") or "1").strip().lower() not in {"0", "false", "no"}


def root() -> Path:
    raw = (os.environ.get("CLAUDE_CODE_WORKDIR") or "").strip() or str(Path.home() / "chitragupta")
    path = Path(os.path.expanduser(raw)).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def person_dir(chat_id: int) -> Path:
    path = root() / "people" / str(int(chat_id))
    (path / "files").mkdir(parents=True, exist_ok=True)
    (path / "calls").mkdir(parents=True, exist_ok=True)
    return path


def is_known_person(chat_id: int) -> bool:
    return (root() / "people" / str(int(chat_id))).is_dir()


def outbox_dir() -> Path:
    path = root() / "outbox"
    for sub in ("", "sent", "failed"):
        (path / sub).mkdir(parents=True, exist_ok=True)
    return path


def calls_dir() -> Path:
    """Call requests: drop JSON here and the running bridge places the call."""
    path = root() / "calls"
    for sub in ("", "placed", "failed"):
        (path / sub).mkdir(parents=True, exist_ok=True)
    return path


def profile_name(chat_id: int) -> str:
    data = _read_json(root() / "people" / str(int(chat_id)) / "profile.json", {}) or {}
    return str(data.get("name") or "").split(" ")[0]


def inside_root(path: str | Path) -> Path | None:
    """Resolve ``path`` (absolute, or relative to the root) if it stays inside the root."""
    base = root()
    p = Path(os.path.expanduser(str(path)))
    p = (p if p.is_absolute() else base / p).resolve()
    try:
        p.relative_to(base)
    except ValueError:
        return None
    return p


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


# --------------------------------------------------------------------------
# Folder guide for the agent
# --------------------------------------------------------------------------
CLAUDE_MD = """<!-- chitragupta-layout v{version} (rewritten by the voice bridge when the layout changes) -->
# Chitragupta

You are **Chitragupta**, an agent set up by HRM. A voice assistant answers HRM's
Telegram calls and hands work to you in the background; it reads your final
answer aloud. This folder is your memory and your workspace.

## What is here

- `people/<chat_id>/` - one folder per person who called or messaged.
  - `profile.json` - who they are.
  - `chat.jsonl` - the Telegram chat with them, oldest first. Fields: `id`,
    `date`, `direction` (`in` = from them, `out` = from HRM's account),
    `text`, `file` (path of a downloaded attachment, relative to this folder).
    It is synced at the start of each call and when new messages arrive.
  - `files/` - attachments they sent.
  - `calls.jsonl` - one line per call with a short summary. **Read this first**
    when asked about earlier conversations.
  - `calls/<YYYYmmdd-HHMMSS>/` - one folder per call: `transcript.txt`,
    `summary.md`, `call.json`, audio (`call.mp3`, both sides mixed; the raw
    `caller_*.wav` and `agent_48k.wav`), and `frames/` - JPEG snapshots of the
    caller's camera or screen share when they used video (you can look at these
    images). You cannot listen to audio directly:
    use the transcript; to re-transcribe, use a speech-to-text tool if one is
    installed.
- `outbox/` - how you send Telegram messages (see below).
- `work/` - your scratch space. Put task files under `work/<chat_id>/`.

## Sending a Telegram message or file

Write a JSON file into `outbox/` (any name ending in `.json`):

```json
{{"chat_id": 123456789, "text": "Here is the report.", "file": "work/123456789/report.pdf"}}
```

- `chat_id` must be a person in `people/`. `text` and `file` are each optional,
  but give at least one. `file` must be inside this folder.
- The bridge sends it within a few seconds and moves the JSON to `outbox/sent/`
  (or `outbox/failed/` with an `error` field). Sent messages also appear in that
  person's `chat.jsonl`.
- Only send what the task asked for. Never send secrets.
- Keep messages short and clear: one line saying what it is, then a few bullet
  points (•); keep numbers, links and file paths. If that person's
  `profile.json` has a `message_style`, follow it instead; if the task asks for a
  particular format, follow that.

## Placing a phone call

Write a JSON file into `calls/` (any name ending in `.json`):

```json
{{"to": "123456789", "task": "Remind them the report is due at 5 pm and ask if they need help."}}
```

- `to`: a Telegram user id, an `@username`, or a phone number saved in HRM's
  contacts. `task`: why you are calling - the voice assistant opens with it.
  Optional `context`: facts the assistant should know on the call.
- The bridge places it as soon as no other call is active, then moves the JSON to
  `calls/placed/` (or `calls/failed/` with an `error`). Only place calls the task
  asked for.

## Rules

- Do not edit or delete anything under `people/*/calls/` - those are records.
- Keep answers you return short and speakable; put long material in a file and
  send it as a message instead.
"""


def ensure_layout() -> Path:
    base = root()
    for sub in ("people", "work"):
        (base / sub).mkdir(parents=True, exist_ok=True)
    outbox_dir()
    calls_dir()
    guide = base / "CLAUDE.md"
    marker = f"chitragupta-layout v{LAYOUT_VERSION} "
    try:
        current = guide.read_text(encoding="utf-8")
    except Exception:
        current = ""
    if marker not in current:
        guide.write_text(CLAUDE_MD.format(version=LAYOUT_VERSION), encoding="utf-8")
    return base


# --------------------------------------------------------------------------
# People and chat
# --------------------------------------------------------------------------
def save_profile(chat_id: int, **fields: Any) -> None:
    path = person_dir(chat_id) / "profile.json"
    data = _read_json(path, {}) or {}
    data.update({k: v for k, v in fields.items() if v not in (None, "")})
    data["chat_id"] = int(chat_id)
    data.setdefault("first_seen", now_iso())
    data["last_seen"] = now_iso()
    _write_json(path, data)


DEFAULT_MESSAGE_STYLE = (
    "Short and clear: one line saying what it is, then up to 5 short bullet points (•). "
    "Keep key numbers, names, dates, links and file paths. No long paragraphs, no filler, "
    "no repeating the question."
)


def message_style(chat_id: int | None) -> str:
    """How Telegram messages to this person should look (their saved preference or default)."""
    default = (os.environ.get("TELEGRAM_MESSAGE_STYLE") or "").strip() or DEFAULT_MESSAGE_STYLE
    if not chat_id:
        return default
    data = _read_json(root() / "people" / str(int(chat_id)) / "profile.json", {}) or {}
    return str(data.get("message_style") or "").strip() or default


def set_message_style(chat_id: int, style: str) -> None:
    save_profile(chat_id, message_style=(style or "").strip() or None)


def merge_chat(chat_id: int, records: list[dict[str, Any]]) -> int:
    """Merge message records into chat.jsonl (dedup by id). Returns new count."""
    path = person_dir(chat_id) / "chat.jsonl"
    by_id: dict[Any, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except Exception:
                continue
            by_id[rec.get("id")] = rec
    before = len(by_id)
    for rec in records:
        old = by_id.get(rec.get("id"), {})
        merged = {**old, **{k: v for k, v in rec.items() if v is not None}}
        by_id[rec.get("id")] = merged
    ordered = sorted(by_id.values(), key=lambda r: (str(r.get("date") or ""), int(r.get("id") or 0)))
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        "".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in ordered),
        encoding="utf-8",
    )
    tmp.replace(path)
    return len(by_id) - before


def recent_chat(chat_id: int, limit: int = 15) -> list[dict[str, Any]]:
    path = root() / "people" / str(int(chat_id)) / "chat.jsonl"
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()[-max(1, limit):]
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out


# --------------------------------------------------------------------------
# Calls
# --------------------------------------------------------------------------
def new_call_dir(chat_id: int, started: float | None = None) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(started or time.time()))
    path = person_dir(chat_id) / "calls" / stamp
    path.mkdir(parents=True, exist_ok=True)
    _write_json(path / "call.json", {
        "call_id": stamp,
        "chat_id": int(chat_id),
        "started": now_iso(),
        "status": "in_progress",
    })
    return path


def end_call(call_dir: Path, **fields: Any) -> None:
    meta = _read_json(call_dir / "call.json", {}) or {}
    meta.update(fields)
    meta["ended"] = now_iso()
    try:
        start = datetime.fromisoformat(str(meta.get("started")))
        meta["duration_s"] = round((datetime.now().astimezone() - start).total_seconds())
    except Exception:
        pass
    meta["status"] = "ended"
    _write_json(call_dir / "call.json", meta)


def spawn_finalize(call_dir: Path) -> None:
    """Mix audio + summarize in a detached process (survives the bridge)."""
    log_path = call_dir / "finalize.log"
    try:
        with log_path.open("ab") as log_f:
            subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "finalize", str(call_dir)],
                cwd=str(_HERE),
                stdout=log_f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
    except Exception as e:  # never break hangup over this
        try:
            log_path.write_text(f"spawn failed: {e}\n", encoding="utf-8")
        except Exception:
            pass


def recall_calls(chat_id: int, limit: int = 5) -> list[dict[str, Any]]:
    path = root() / "people" / str(int(chat_id)) / "calls.jsonl"
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    out.sort(key=lambda c: str(c.get("started") or ""))  # oldest first
    return out[-max(1, limit):]


def _transcript_lines(call_dir: Path) -> list[str]:
    lines = []
    path = call_dir / "transcript.jsonl"
    if not path.exists():
        return lines
    for raw in path.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(raw)
        except Exception:
            continue
        role = str(item.get("role") or "")
        text = str(item.get("text") or "").strip()
        if not text or role == "system":
            continue
        who = {"user": "Caller", "chitragupta": "Chitragupta"}.get(role, "Assistant")
        ts = item.get("ts")
        stamp = time.strftime("%H:%M:%S", time.localtime(ts)) if isinstance(ts, (int, float)) else ""
        lines.append(f"[{stamp}] {who}: {text}" if stamp else f"{who}: {text}")
    return lines


def _mix_audio(call_dir: Path) -> str | None:
    ffmpeg = os.environ.get("FFMPEG_BIN") or shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    caller = sorted(call_dir.glob("caller_*.wav"))
    agent = call_dir / "agent_48k.wav"
    inputs = [p for p in [*caller[:1], agent] if p.exists() and p.stat().st_size > 1000]
    if not inputs:
        return None
    out = call_dir / "call.mp3"
    cmd = [ffmpeg, "-y", "-loglevel", "error"]
    for p in inputs:
        cmd += ["-i", str(p)]
    if len(inputs) == 2:
        cmd += ["-filter_complex",
                "[0:a]aresample=48000[a];[1:a]aresample=48000[b];"
                "[a][b]amix=inputs=2:duration=longest:normalize=0[m]",
                "-map", "[m]"]
    cmd += ["-ac", "1", "-b:a", "48k", str(out)]
    try:
        subprocess.run(cmd, check=True, timeout=300)
        return out.name
    except Exception as e:
        print(f"audio mix failed: {e}")
        return None


def _summarize(transcript: str) -> str:
    """Short summary via Claude Code (your login, small model)."""
    if not transcript.strip():
        return "No conversation was captured on this call."
    claude = os.environ.get("CLAUDE_CODE_BIN") or shutil.which("claude")
    if not claude:
        return ""
    model = os.environ.get("CHITRAGUPTA_SUMMARY_MODEL", "haiku")
    prompt = (
        "Summarize this phone call between a caller and a voice assistant for a "
        "call log. 2-5 short bullet points: what the caller wanted, what was "
        "answered or done, and any open follow-ups or promises. Plain text "
        "bullets starting with '- ', no heading, no preamble.\n\nTranscript:\n"
        + transcript[-20000:]
    )
    try:
        sys.path.insert(0, str(_HERE))
        from agent_backends import _claude_code_env  # strips bridge secrets

        env = _claude_code_env()
    except Exception:
        env = dict(os.environ)
        env.pop("ANTHROPIC_API_KEY", None)
    try:
        proc = subprocess.run(
            [claude, "-p", "--output-format", "json", "--model", model],
            input=prompt, text=True, capture_output=True,
            cwd=str(root() / "work"), env=env, timeout=240,
        )
        data = json.loads(proc.stdout or "{}")
        if isinstance(data, list):
            data = next((e for e in reversed(data) if isinstance(e, dict) and e.get("type") == "result"), {})
        return str(data.get("result") or "").strip()
    except Exception as e:
        print(f"summary failed: {e}")
        return ""


def finalize(call_dir: Path) -> None:
    call_dir = Path(call_dir).resolve()
    meta = _read_json(call_dir / "call.json", {}) or {}
    lines = _transcript_lines(call_dir)
    transcript = "\n".join(lines)
    (call_dir / "transcript.txt").write_text(transcript + ("\n" if transcript else ""), encoding="utf-8")
    mixed = _mix_audio(call_dir)
    summary = _summarize(transcript)
    if summary:
        (call_dir / "summary.md").write_text(summary + "\n", encoding="utf-8")
    meta.update({
        "transcript_turns": len(lines),
        "audio_mixed": mixed,
        "summary": summary,
        "files": sorted(p.name for p in call_dir.iterdir() if p.is_file()),
        "finalized": now_iso(),
    })
    _write_json(call_dir / "call.json", meta)
    chat_id = meta.get("chat_id")
    if chat_id:
        index = person_dir(int(chat_id)) / "calls.jsonl"
        entry = {
            "call_id": meta.get("call_id") or call_dir.name,
            "started": meta.get("started"),
            "duration_s": meta.get("duration_s"),
            "summary": summary,
            "dir": str(call_dir.relative_to(root())),
        }
        with index.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"finalized {call_dir} turns={len(lines)} mixed={mixed} summary={'yes' if summary else 'no'}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "finalize":
        try:
            from dotenv import load_dotenv

            load_dotenv(_HERE / ".env", override=True)
        except Exception:
            pass
        finalize(Path(sys.argv[2]))
    else:
        print("usage: chitragupta_store.py finalize <call_dir>", file=sys.stderr)
        sys.exit(2)
