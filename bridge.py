"""Telegram private-call <-> Voice-Agent bridge.

Provider-agnostic: set VOICE_PROVIDER in .env to elevenlabs / openai / gemini.

Architecture:
  * Telethon signs in; pytgcalls auto-accepts incoming calls.
  * Outbound: provider emits PCM at provider.output_rate -> upsample to 48k ->
    pytgcalls.send_frame in 10 ms chunks.
  * Inbound: pytgcalls.record(RecordStream(audio="/tmp/peer_<id>.mp3")) makes
    ntgcalls' ffmpeg pipeline write peer audio as MP3 into a FIFO -> a child
    ffmpeg decodes the FIFO to PCM at provider.input_rate on stdout ->
    a reader task forwards chunks to the provider's send_audio.
"""
import asyncio
import audioop
import fcntl
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import time
import wave

# uv run often strips Homebrew from PATH. ntgcalls RecordStream shells out to
# bare `ffmpeg` / `ffprobe` for peer capture — without them, caller audio is
# near-silence (peak≈0) while agent outbound still works.
_HOMEBREW_BIN = "/opt/homebrew/bin"
_EXTRA_PATH = [
    str(Path(__file__).resolve().parent / ".venv" / "bin"),
    _HOMEBREW_BIN,
    "/usr/local/bin",
]
os.environ["PATH"] = os.pathsep.join(
    _EXTRA_PATH + [p for p in os.environ.get("PATH", "").split(os.pathsep) if p and p not in _EXTRA_PATH]
)


def _resolve_ffmpeg() -> str:
    for candidate in (
        os.environ.get("FFMPEG_BIN", "").strip(),
        str(Path(__file__).resolve().parent / ".venv" / "bin" / "ffmpeg"),
        f"{_HOMEBREW_BIN}/ffmpeg",
        "/usr/local/bin/ffmpeg",
        shutil.which("ffmpeg") or "",
    ):
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return candidate
    return "ffmpeg"


FFMPEG_BIN = _resolve_ffmpeg()

from dotenv import dotenv_values, find_dotenv, load_dotenv

_DOTENV_PATH = find_dotenv(usecwd=True) or find_dotenv()
_SHELL_OVERRIDES = sorted(
    k for k, v in dotenv_values(_DOTENV_PATH).items()
    if k in os.environ and v is not None and os.environ[k] != v
) if _DOTENV_PATH else []
# .env is the source of truth: override=True so a stale `export` or an old
# `source .env` in the launching shell cannot silently win. Set
# TGCALL_ENV_OVERRIDE=0 to let shell values take precedence instead.
_ENV_OVERRIDE = os.environ.get("TGCALL_ENV_OVERRIDE", "1").strip().lower() not in ("0", "false", "no")
load_dotenv(_DOTENV_PATH, override=_ENV_OVERRIDE)  # MUST run before any provider/tool imports

from pytgcalls import PyTgCalls
from pytgcalls.types import CallConfig
from pytgcalls.types import (
    ChatUpdate, Device, Direction, ExternalMedia, MediaStream, RecordStream, StreamFrames, Update,
)
from pytgcalls.types.raw import AudioParameters
from telethon import TelegramClient, events

from providers import make_provider
import chitragupta_store
import telegram_chat
import video_tap

# load_dotenv() already called above, before imports

def resolve_keychain_env() -> None:
    prefix = "__KEYCHAIN__:"
    for key, value in list(os.environ.items()):
        if not value.startswith(prefix):
            continue
        try:
            _, service, account = value.split(":", 2)
            os.environ[key] = subprocess.check_output(
                ["security", "find-generic-password", "-w", "-a", account, "-s", service],
                text=True,
            ).strip()
        except Exception as exc:
            raise RuntimeError(f"Failed to resolve Keychain env var {key}") from exc

resolve_keychain_env()
API_ID = int(os.environ["TG_API_ID"])
API_HASH = os.environ["TG_API_HASH"]
SESSION = os.environ.get("TG_SESSION", "telecall")
LOCK_PATH = os.environ.get("TG_BRIDGE_LOCK_PATH", f"/tmp/tgcallskill_{SESSION}.lock")
LOCK_FH = open(LOCK_PATH, "w")
try:
    fcntl.flock(LOCK_FH, fcntl.LOCK_EX | fcntl.LOCK_NB)
    LOCK_FH.write(str(os.getpid()))
    LOCK_FH.flush()
except BlockingIOError:
    raise SystemExit(f"Another tgcallskill bridge is already running for TG_SESSION={SESSION!r} lock={LOCK_PATH}")
# Security: only policy-listed callers may connect (see voice_caller_policy).
# voice_caller_policy owns the allowlist + per-caller Hermes agent scope.
from voice_caller_policy import (  # noqa: E402
    accepts_any_caller,
    allowed_caller_ids,
    clear_active_caller_policy,
    resolve_caller_policy,
    set_active_caller_policy,
)

_owner_raw = os.environ.get("OWNER_USER_ID", "").strip()
OWNER_USER_ID = int(_owner_raw) if _owner_raw else None
WHITELIST_USER_IDS = allowed_caller_ids()
AUTO_CALL_TARGET_USER_ID = os.environ.get("AUTO_CALL_TARGET_USER_ID") or os.environ.get("CALL_TARGET_USER_ID")
AUTO_CALL_TARGET_USER_ID = int(AUTO_CALL_TARGET_USER_ID) if AUTO_CALL_TARGET_USER_ID else None
if AUTO_CALL_TARGET_USER_ID and AUTO_CALL_TARGET_USER_ID not in WHITELIST_USER_IDS:
    raise SystemExit(
        f"Refusing outbound call to non-whitelisted user={AUTO_CALL_TARGET_USER_ID}; "
        f"allowed={sorted(WHITELIST_USER_IDS)}"
    )
INTAKE_LOG_PATH = os.environ.get("INTAKE_LOG_PATH")
EXIT_AFTER_CALL = os.environ.get("EXIT_AFTER_CALL", "").lower() in {"1", "true", "yes"}
PRERECORDED_AUDIO_PCM_PATH = os.environ.get("PRERECORDED_AUDIO_PCM_PATH")
PRERECORDED_RECORD_PATH = os.environ.get("PRERECORDED_RECORD_PATH")
if PRERECORDED_AUDIO_PCM_PATH and os.environ.get("ALLOW_PRERECORDED_INFO_CALL", "").lower() not in {"1", "true", "yes"}:
    raise SystemExit(
        "Prerecorded outbound calls are disabled. Use voice_intake_call.py for an interactive AI-agent call, "
        "or set ALLOW_PRERECORDED_INFO_CALL=1 only for explicit debugging."
    )
CALL_RECORDINGS_DIR = Path(os.environ.get("CALL_RECORDINGS_DIR", "recordings"))
WORKSPACE = Path(os.environ.get("OPENCLAW_WORKSPACE", str(Path.home() / ".openclaw" / "workspace")))
MEMORY_DIR = WORKSPACE / "memory"
DEFAULT_POST_CALL_SESSION_KEY = ""

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("telecall.bridge")
if _SHELL_OVERRIDES:
    if _ENV_OVERRIDE:
        log.warning(
            "shell had different values for %s; using the values from %s",
            ", ".join(_SHELL_OVERRIDES), _DOTENV_PATH,
        )
    else:
        log.warning(
            "TGCALL_ENV_OVERRIDE=0: shell values OVERRIDE %s for: %s",
            _DOTENV_PATH, ", ".join(_SHELL_OVERRIDES),
        )

CALL_RATE = 48000
FRAME_MS = 10
FRAME_BYTES = int(CALL_RATE * 1 * 2 * FRAME_MS / 1000)  # 960 @ 48k mono 10ms

sessions: dict[int, dict] = {}


def open_wav(path: Path, sample_rate: int) -> wave.Wave_write:
    path.parent.mkdir(parents=True, exist_ok=True)
    wav = wave.open(str(path), "wb")
    wav.setnchannels(1)
    wav.setsampwidth(2)
    wav.setframerate(sample_rate)
    return wav


def write_call_event(chat_id: int, event: str, **data):
    try:
        CALL_RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
        path = CALL_RECORDINGS_DIR / "call_events.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "ts": time.time(),
                "chat_id": chat_id,
                "event": event,
                **data,
            }, ensure_ascii=False) + "\n")
    except Exception as e:
        log.info("call event write failed: %s", e)


def intake_log(chat_id: int, role: str, text: str):
    if not text:
        return
    entry = json.dumps({
        "ts": time.time(),
        "chat_id": chat_id,
        "role": role,
        "text": text,
    }, ensure_ascii=False) + "\n"
    state = sessions.get(chat_id)
    transcript_path = state.get("transcript_path") if state else None
    if transcript_path:
        try:
            Path(transcript_path).parent.mkdir(parents=True, exist_ok=True)
            with open(transcript_path, "a", encoding="utf-8") as f:
                f.write(entry)
        except Exception as e:
            log.info("session transcript write failed: %s", e)
    if not INTAKE_LOG_PATH:
        return
    try:
        with open(INTAKE_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(entry)
    except Exception as e:
        log.info("intake log write failed: %s", e)


def load_transcript(path: Path) -> str:
    if not path.exists():
        return ""
    lines: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        try:
            item = json.loads(raw)
        except Exception:
            continue
        role = str(item.get("role") or "unknown").upper()
        text = str(item.get("text") or "").strip()
        if text:
            lines.append(f"{role}: {text}")
    return "\n".join(lines)


def has_user_transcript(path: Path) -> bool:
    if not path.exists():
        return False
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        try:
            item = json.loads(raw)
        except Exception:
            continue
        if item.get("role") == "user" and str(item.get("text") or "").strip():
            return True
    return False


def caller_audio_capture_fault(state: dict) -> bool:
    if state.get("inbound_samples", 0) <= 0:
        return False
    # About -44 dBFS peak. A normal spoken call sits far above this; values below
    # it mean the Telegram media pipe produced a track but not usable mic audio.
    return int(state.get("inbound_peak_abs") or 0) < int(os.environ.get("VOICE_CAPTURE_PEAK_MIN", "200"))


def annotate_capture_status(chat_id: int, state: dict) -> None:
    transcript_path = Path(state.get("transcript_path") or "")
    if has_user_transcript(transcript_path):
        return
    if not caller_audio_capture_fault(state):
        return
    peak = int(state.get("inbound_peak_abs") or 0)
    samples = int(state.get("inbound_samples") or 0)
    message = (
        "audio_capture_fault: caller audio track was near-silent even though the call was connected; "
        "Vas may have spoken, but the Telegram bridge did not receive usable microphone audio."
    )
    intake_log(chat_id, "system", message)
    write_call_event(
        chat_id,
        "caller_audio_capture_fault",
        peak_abs=peak,
        samples=samples,
        recording_paths=state.get("recording_paths", {}),
    )


def dispatch_post_call_prompt(chat_id: int, state: dict) -> None:
    if os.environ.get("DISABLE_POST_CALL_PROMPT", "").lower() in {"1", "true", "yes"}:
        return
    if INTAKE_LOG_PATH:
        log.info("post-call dispatch skipped; outbound helper owns dispatch for intake log=%s", INTAKE_LOG_PATH)
        write_call_event(
            chat_id,
            "post_call_dispatch_skipped",
            transcript_path=str(state.get("transcript_path") or ""),
            reason="outbound_helper_owns_dispatch",
        )
        return
    if chat_id != OWNER_USER_ID:
        log.info("post-call dispatch skipped for non-owner chat=%s", chat_id)
        return
    transcript_path = Path(state.get("transcript_path") or "")
    if not has_user_transcript(transcript_path):
        log.info("post-call dispatch skipped; no user transcript at %s", transcript_path)
        write_call_event(chat_id, "post_call_dispatch_skipped", transcript_path=str(transcript_path), reason="no_user_transcript")
        return
    transcript = load_transcript(transcript_path)
    if not transcript:
        log.info("post-call dispatch skipped; no transcript at %s", transcript_path)
        return
    session_key = os.environ.get("POST_CALL_SESSION_KEY", DEFAULT_POST_CALL_SESSION_KEY)
    openclaw = shutil.which("openclaw") or "/opt/homebrew/bin/openclaw"
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    log_path = MEMORY_DIR / f"voice-post-call-dispatch-{time.strftime('%Y%m%d-%H%M%S')}.log"
    message = f"""Voice call with Vas just ended.
Transcript path: {transcript_path}
Recording directory: {state.get("recording_dir")}

Hangup handoff contract: Hermes tasks handed off during the call CONTINUE after hangup (ACTIVE, not paused/cancelled).
Hangup job snapshot: {json.dumps(state.get("hangup_job_snapshot") or {}, default=str)[:2500]}

Use this transcript as Vas's latest prompt in the same Telegram chat. First audit the call: note whether the call flow, agent answers, timing, transcription, or handoff behavior needs improvement, and identify any tasks that are not fully finished yet. Then get to work immediately on concrete follow-ups within normal safety rules; if something needs confirmation, ask in Telegram.

Transcript:
{transcript}
"""
    try:
        log_file = log_path.open("ab")
        subprocess.Popen(
            [
                openclaw,
                "agent",
                "--session-key",
                session_key,
                "--message",
                message,
                "--deliver",
                "--timeout",
                os.environ.get("POST_CALL_TIMEOUT_SECONDS", "1200"),
            ],
            cwd=WORKSPACE,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        log.info("post-call dispatch started log=%s session_key=%s", log_path, session_key)
        write_call_event(chat_id, "post_call_dispatch_started", transcript_path=str(transcript_path), log_path=str(log_path), session_key=session_key)
    except Exception as e:
        log.info("post-call dispatch failed: %s", e)
        write_call_event(chat_id, "post_call_dispatch_failed", transcript_path=str(transcript_path), error=str(e)[:4000])


def _past_context(chat_id: int) -> str:
    """Brief summary of earlier calls with this person (VOICE_PAST_CONTEXT_CALLS, 0 = off)."""
    try:
        n = int(os.environ.get("VOICE_PAST_CONTEXT_CALLS", "3") or "3")
    except ValueError:
        n = 3
    if n <= 0 or not chitragupta_store.enabled():
        return ""
    lines = []
    # recall_calls is oldest-first; present newest first so "last time" = the latest call.
    for call in reversed(chitragupta_store.recall_calls(chat_id, n + 2)):
        summary = " ".join(
            ln.strip().lstrip("-").strip() for ln in str(call.get("summary") or "").splitlines() if ln.strip()
        )
        if not summary or "No conversation was captured" in summary:
            continue
        when = str(call.get("started") or "")[:16].replace("T", " ")
        tag = "LAST CALL (most recent)" if not lines else "earlier"
        lines.append(f"- {tag}, {when}: {summary[:500]}")
        if len(lines) >= n:
            break
    return "\n".join(lines)[:1800]


async def _prime_person(chat_id: int) -> None:
    """Profile + recent chat into the store, so the agents see them during the call."""
    try:
        await telegram_chat.save_profile(chat_id)
        await telegram_chat.sync_chat(chat_id, limit=int(os.environ.get("CHITRAGUPTA_SYNC_MESSAGES", "50")))
    except Exception as e:
        log.info("chat sync at call start failed chat=%s err=%s", chat_id, e)


OUTBOUND_REQUESTS: dict[int, dict] = {}  # chat_id -> call request being placed


def _reset_p2p_state(calls: PyTgCalls, chat_id: int) -> None:
    """Drop py-tgcalls' leftover key-exchange state for this user.

    py-tgcalls keeps per-user P2P state and only clears it once a call request
    succeeds. After a refused request (privacy, busy, ...) the stale state is
    reused on the next attempt and Telegram rejects it with DH_G_A_HASH_INVALID.
    """
    try:
        calls._p2p_configs.pop(chat_id, None)  # private, but there is no public API
    except Exception:
        pass


async def call_request_loop(calls: PyTgCalls, interval: float = 3.0) -> None:
    """Place calls dropped into the store's calls/ folder (scripts/call.py, Chitragupta)."""
    box = chitragupta_store.calls_dir()
    while True:
        await asyncio.sleep(interval)
        if sessions or OUTBOUND_REQUESTS:
            continue  # one call at a time; pending requests wait
        jobs = sorted(box.glob("*.json"))
        if not jobs:
            continue
        job = jobs[0]
        try:
            data = json.loads(job.read_text(encoding="utf-8"))
        except Exception:
            if time.time() - job.stat().st_mtime < 30:
                continue  # still being written
            data = {"error": "invalid JSON"}
        chat_id = None
        try:
            if data.get("error"):
                raise ValueError(data["error"])
            task = str(data.get("task") or "").strip()
            if not data.get("to") or not task:
                raise ValueError("call request needs 'to' and 'task'")
            chat_id = await telegram_chat.resolve_target(data["to"])
            if resolve_caller_policy(chat_id) is None:
                raise ValueError(f"{data['to']} ({chat_id}) is not allowed by the caller policy")
            chitragupta_store.person_dir(chat_id)
            await telegram_chat.save_profile(chat_id)
            placed = box / "placed" / job.name
            data.update({"chat_id": chat_id, "placed": chitragupta_store.now_iso()})
            placed.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            job.unlink(missing_ok=True)
            OUTBOUND_REQUESTS[chat_id] = {
                "task": task, "context": data.get("context"), "placed_path": str(placed),
            }
            log.info("placing requested call to %s (user=%s): %s", data["to"], chat_id, task[:120])
            write_call_event(chat_id, "outbound_call_requested", task=task[:500])
            await open_session(chat_id)  # prewarm so the opening is ready when they pick up
            _reset_p2p_state(calls, chat_id)
            await arm_call(chat_id, calls)
        except Exception as e:
            log.info("call request %s failed: %s", job.name, e)
            (box / "placed" / job.name).unlink(missing_ok=True)
            err = str(e)
            if "privacy settings do not allow" in err:
                err += " - they must allow calls from this account (Telegram > Settings > Privacy > Calls)."
            data.update({"error": err[:600], "failed": chitragupta_store.now_iso()})
            (box / "failed" / job.name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            job.unlink(missing_ok=True)
            if chat_id is not None:
                OUTBOUND_REQUESTS.pop(chat_id, None)
                try:
                    await calls._clear_call(chat_id)  # stop the half-made P2P connection
                except Exception:
                    pass
                _reset_p2p_state(calls, chat_id)
                try:
                    await close_session(chat_id)
                except Exception:
                    pass


async def result_courier(interval: float = 5.0) -> None:
    """Guarantee every finished task reaches its caller.

    While the caller is on the line the voice model announces results (and marks
    them reported). Anything else - finished after hangup, while the bridge was
    restarting, or not announced within a grace period - is sent by Telegram
    message. State lives in each job file, so nothing is reported twice.
    """
    from agent_backends import mark_job_reported, unreported_finished_jobs

    grace = float(os.environ.get("VOICE_RESULT_VOICE_GRACE_SECONDS", "45"))
    attempts: dict[str, int] = {}
    while True:
        try:
            for jid, job in await asyncio.to_thread(unreported_finished_jobs):
                chat_id = int(job["chat_id"])
                if chat_id in sessions and time.time() - float(job.get("finished") or 0) < grace:
                    continue  # caller is on the line: let the voice model say it
                label = str(job.get("label") or "your request")[:120]
                if job.get("status") == "done" and job.get("text"):
                    from agent_backends import format_for_telegram

                    body = await asyncio.to_thread(
                        format_for_telegram, str(job["text"]), chat_id, f"✅ Done: {label}"
                    )
                else:
                    body = f"⚠️ Could not finish: {label}\n{str(job.get('error') or job.get('status'))[:600]}"
                try:
                    await telegram_chat.send(chat_id, text=body[:4000])
                    await asyncio.to_thread(mark_job_reported, jid, "message")
                    write_call_event(chat_id, "result_delivered_by_message", job_id=jid, status=job.get("status"))
                except Exception as e:
                    attempts[jid] = attempts.get(jid, 0) + 1
                    log.info("result delivery failed chat=%s job=%s try=%d err=%s", chat_id, jid, attempts[jid], e)
                    if attempts[jid] >= 3:
                        await asyncio.to_thread(mark_job_reported, jid, f"failed: {str(e)[:200]}")
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.info("result courier error: %s", e)
        await asyncio.sleep(interval)


async def open_session(chat_id: int):
    policy = resolve_caller_policy(chat_id)
    if policy is None:
        log.info("refusing session open for unauthorized caller user=%s", chat_id)
        write_call_event(chat_id, "caller_refused", reason="no_caller_policy")
        raise PermissionError(f"caller {chat_id} not in voice policy allowlist")

    set_active_caller_policy(policy)
    request = OUTBOUND_REQUESTS.get(chat_id)
    if request:
        policy["outbound_task"] = request.get("task")
        policy["outbound_context"] = request.get("context")
    if chitragupta_store.enabled() and not policy.get("greeting_name"):
        first_name = chitragupta_store.profile_name(chat_id)
        if first_name:
            policy["greeting_name"] = first_name
    past = _past_context(chat_id)
    if past:
        policy["past_context"] = past  # read by the prompt + greeting builders
    provider = None
    if not PRERECORDED_AUDIO_PCM_PATH:
        provider = make_provider()
        if hasattr(provider, "configure_caller"):
            try:
                provider.configure_caller(policy)
            except Exception as e:
                log.info("provider configure_caller failed: %s", e)
        await provider.open()
        log.info(
            "provider=%s opened (in=%d out=%d) caller=%s agents=%s",
            provider.name,
            provider.input_rate,
            provider.output_rate,
            policy.get("name"),
            policy.get("allowed_agents") if policy.get("allowed_agents") is not None else "all",
        )

    state = {
        "provider": provider,
        "caller_policy": policy,
        "up_state": None,    # provider.output_rate -> 48k
        "playback_buf": bytearray(),
        "chitra_buf": bytearray(),  # Chitragupta's voice: plays only when Kaya is silent
        "prerecorded_done": asyncio.Event(),
        "ffmpeg_proc": None,
        "fifo_path": None,
        "recording_paths": {},
        "wav_handles": [],
        "inbound_peak_abs": 0,
        "inbound_samples": 0,
    }
    if chitragupta_store.enabled():
        # people/<chat_id>/calls/<stamp>/ in Chitragupta's folder
        rec_dir = chitragupta_store.new_call_dir(chat_id)
        state["store_call_dir"] = rec_dir
        asyncio.create_task(_prime_person(chat_id))
    else:
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        rec_dir = CALL_RECORDINGS_DIR / f"call_{stamp}_{chat_id}"
    state["recording_dir"] = rec_dir
    state["transcript_path"] = rec_dir / "transcript.jsonl"
    state["recording_paths"]["transcript_jsonl"] = str(state["transcript_path"])
    # Same dict object the provider and tool dispatch hold: lets hermes_send
    # attach the live call transcript to a handoff.
    policy["transcript_path"] = str(state["transcript_path"])
    if PRERECORDED_AUDIO_PCM_PATH:
        state["playback_buf"].extend(open(PRERECORDED_AUDIO_PCM_PATH, "rb").read())
        log.info("loaded prerecorded audio pcm=%s bytes=%d", PRERECORDED_AUDIO_PCM_PATH, len(state["playback_buf"]))
    sessions[chat_id] = state

    try:
        from live_call_guard import mark_call_start

        mark_call_start(chat_id, recording_dir=str(rec_dir))
    except Exception:
        pass

    write_call_event(
        chat_id,
        "session_open",
        provider=(getattr(provider, "name", None) if provider else "prerecorded"),
        recording_dir=str(rec_dir),
        caller=policy.get("name"),
        allowed_agents=policy.get("allowed_agents") if policy.get("allowed_agents") is not None else "all",
        default_agent=policy.get("default_agent"),
    )

    if provider is None:
        return state

    async def reader():
        try:
            async for ev in provider.recv():
                t = ev.get("type")
                if t == "audio":
                    pcm = ev["pcm"]
                    source_rate = int(ev.get("sample_rate") or provider.output_rate)
                    if source_rate != CALL_RATE:
                        pcm, state["up_state"] = audioop.ratecv(
                            pcm, 2, 1, source_rate, CALL_RATE, state["up_state"]
                        )
                    state["playback_buf"].extend(pcm)
                    # Per-chunk; logging at INFO floods the err log (hundreds of
                    # lines/call) and buried the watchdog's READY probe, which
                    # then restarted the bridge mid-call. Keep at DEBUG.
                    log.debug("provider audio queued: %d bytes @ %d Hz -> playback_buf=%d", len(ev["pcm"]), source_rate, len(state["playback_buf"]))
                elif t == "interrupt":
                    state["playback_buf"].clear()
                    state["chitra_buf"].clear()
                elif t == "metadata":
                    meta = ev.get("metadata", {})
                    log.info("provider metadata: conversation_id=%s input=%s output=%s",
                             meta.get("conversation_id"), meta.get("user_input_audio_format"), meta.get("agent_output_audio_format"))
                elif t == "user_text":
                    text = ev.get("text", "")
                    log.info("USER: %s", text)
                    intake_log(chat_id, "user", text)
                elif t == "tentative_user_text":
                    text = ev.get("text", "")
                    if text:
                        log.debug("USER tentative: %s", text)
                elif t == "agent_text":
                    text = ev.get("text", "")
                    log.info("AGENT: %s", text)
                    intake_log(chat_id, "agent", text)
                elif t == "agent_correction":
                    log.info("AGENT correction: %s -> %s", ev.get("original", ""), ev.get("corrected", ""))
                elif t == "agent_complete":
                    log.debug("AGENT response complete")
                elif t == "vad_score":
                    log.debug("VAD score: %s", ev.get("score"))
                elif t == "latency":
                    if ev.get("ping_ms") is not None:
                        log.debug("provider ping_ms=%s", ev.get("ping_ms"))
                elif t == "error":
                    log.info("provider error: %s", ev.get("error"))
                    write_call_event(chat_id, "provider_error", error=str(ev.get("error", ""))[:4000])
                elif t == "end_call":
                    reason = str(ev.get("reason") or "provider requested call end")
                    log.info("provider requested call end chat=%s reason=%s", chat_id, reason)
                    write_call_event(chat_id, "provider_requested_call_end", reason=reason[:4000])
                    asyncio.create_task(end_call(chat_id, reason))
        except Exception as e:
            log.info("provider reader exit: %s", e)
        # Websocket closed => either call ended or provider disconnected.
        # Trigger cleanup if the inbound reader didn't already.
        if chat_id in sessions:
            asyncio.create_task(close_session(chat_id))

    state["reader_task"] = asyncio.create_task(reader())
    return state


def start_player(chat_id: int, calls: PyTgCalls):
    state = sessions[chat_id]
    agent_wav = None
    try:
        agent_path = Path(state["recording_dir"]) / "agent_48k.wav"
        agent_wav = open_wav(agent_path, CALL_RATE)
        state["wav_handles"].append(agent_wav)
        state["recording_paths"]["agent_48k_wav"] = str(agent_path)
        log.info("agent audio recording -> %s", agent_path)
    except Exception as e:
        log.info("agent audio recording open failed: %s", e)
    async def player():
        period = FRAME_MS / 1000.0
        next_t = time.monotonic()
        silence = b"\x00" * FRAME_BYTES
        had_prerecorded = bool(PRERECORDED_AUDIO_PCM_PATH)
        while chat_id in sessions:
            # Kaya's voice first; Chitragupta's only while Kaya is silent.
            buf = state["playback_buf"] if state["playback_buf"] else state["chitra_buf"]
            if len(buf) >= FRAME_BYTES:
                chunk = bytes(buf[:FRAME_BYTES])
                del buf[:FRAME_BYTES]
            elif len(buf) > 0:
                chunk = bytes(buf)
                del buf[:]
                chunk += b"\x00" * (FRAME_BYTES - len(chunk))
            else:
                if had_prerecorded and not state["prerecorded_done"].is_set():
                    state["prerecorded_done"].set()
                    log.info("prerecorded playback completed chat=%s", chat_id)
                chunk = silence
            try:
                await calls.send_frame(chat_id, Device.MICROPHONE, chunk)
                if agent_wav:
                    agent_wav.writeframes(chunk)
            except Exception:
                await asyncio.sleep(0.05)
                next_t = time.monotonic()
                continue
            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            else:
                next_t = time.monotonic()
    state["player_task"] = asyncio.create_task(player())


async def start_inbound_pipe(chat_id: int, calls: PyTgCalls):
    """FIFO + ffmpeg -> provider.send_audio loop."""
    state = sessions[chat_id]
    provider = state["provider"]

    if PRERECORDED_AUDIO_PCM_PATH:
        await state["prerecorded_done"].wait()
        if PRERECORDED_RECORD_PATH:
            await calls.record(
                chat_id,
                RecordStream(audio=PRERECORDED_RECORD_PATH, audio_parameters=AudioParameters(CALL_RATE, 1)),
            )
            log.info("prerecorded-mode recording started -> %s", PRERECORDED_RECORD_PATH)
            intake_log(chat_id, "system", f"recording_started:{PRERECORDED_RECORD_PATH}")
        return

    fifo_path = f"/tmp/peer_{chat_id}_{int(time.time())}.mp3"
    try: os.unlink(fifo_path)
    except FileNotFoundError: pass
    os.mkfifo(fifo_path)
    state["fifo_path"] = fifo_path

    proc = await asyncio.create_subprocess_exec(
        FFMPEG_BIN, "-loglevel", "error",
        "-f", "mp3", "-i", fifo_path,
        "-f", "s16le", "-ac", "1", "-ar", str(provider.input_rate),
        "-",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    state["ffmpeg_proc"] = proc
    log.info(
        "ffmpeg decoder spawned bin=%s pid=%s (-> %d Hz) path_has_homebrew=%s",
        FFMPEG_BIN,
        proc.pid,
        provider.input_rate,
        _HOMEBREW_BIN in os.environ.get("PATH", ""),
    )

    async def _ffmpeg_stderr_watch() -> None:
        try:
            assert proc.stderr is not None
            data = await proc.stderr.read()
            if data:
                log.warning("ffmpeg decoder stderr: %s", data.decode(errors="replace")[:800])
        except Exception:
            pass

    state["ffmpeg_stderr_task"] = asyncio.create_task(_ffmpeg_stderr_watch())

    caller_wav = None
    try:
        caller_path = Path(state["recording_dir"]) / f"caller_{provider.input_rate}hz.wav"
        caller_wav = open_wav(caller_path, provider.input_rate)
        state["wav_handles"].append(caller_wav)
        state["recording_paths"]["caller_wav"] = str(caller_path)
        log.info("caller audio recording -> %s", caller_path)
    except Exception as e:
        log.info("caller audio recording open failed: %s", e)

    await calls.record(
        chat_id,
        RecordStream(
            audio=fifo_path,
            audio_parameters=AudioParameters(CALL_RATE, 1),
            # Also receive the caller's camera / screen share (frames -> video_tap).
            camera=video_tap.enabled(),
            screen=video_tap.enabled(),
        ),
    )
    log.info("ntgcalls.record() started -> %s", fifo_path)

    async def reader():
        # ElevenLabs' SDK recommends 250 ms chunks. We default lower for phone-like
        # latency, but keep it configurable because server VAD quality can vary by
        # transport/provider. Do not strip silence; server-side VAD/turn-taking needs it.
        chunk_ms = int(os.environ.get("VOICE_INPUT_CHUNK_MS", "100"))
        chunk_bytes = int(provider.input_rate * 2 * chunk_ms / 1000)
        sent = 0
        try:
            while True:
                chunk = await proc.stdout.read(chunk_bytes)
                if not chunk:
                    break
                sent += len(chunk)
                state["inbound_samples"] = int(state.get("inbound_samples") or 0) + (len(chunk) // 2)
                try:
                    state["inbound_peak_abs"] = max(
                        int(state.get("inbound_peak_abs") or 0),
                        int(audioop.max(chunk, 2)),
                    )
                except Exception:
                    pass
                if caller_wav:
                    caller_wav.writeframes(chunk)
                try:
                    await provider.send_audio(chunk)
                except Exception as e:
                    log.info("provider send err: %s", e); break
            log.info("inbound reader exit, %d bytes -> provider", sent)
            write_call_event(chat_id, "inbound_reader_exit", bytes_to_provider=sent, recording_paths=state.get("recording_paths", {}))
            # Inbound pipe closed => caller hung up. Trigger full session cleanup.
            asyncio.create_task(close_session(chat_id))
        except asyncio.CancelledError:
            pass
    state["inbound_task"] = asyncio.create_task(reader())


async def close_session(chat_id: int):
    state = sessions.pop(chat_id, None)
    request = OUTBOUND_REQUESTS.pop(chat_id, None)
    if request and request.get("placed_path"):
        try:
            path = Path(request["placed_path"])
            data = json.loads(path.read_text(encoding="utf-8"))
            data.update({
                "ended": chitragupta_store.now_iso(),
                "call_folder": str((state or {}).get("recording_dir") or ""),
            })
            path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        except Exception as e:
            log.info("call request update failed chat=%s err=%s", chat_id, e)
    try:
        from live_call_guard import mark_call_end

        # Clear marker only when no other sessions remain.
        if not sessions:
            mark_call_end(chat_id)
    except Exception:
        pass
    try:
        clear_active_caller_policy()
    except Exception:
        pass
    if not state:
        return
    for k in ("reader_task", "player_task", "inbound_task", "ffmpeg_stderr_task", "video_task"):
        t = state.get(k)
        if t: t.cancel()
    proc = state.get("ffmpeg_proc")
    if proc and proc.returncode is None:
        try:
            proc.terminate()
            await asyncio.wait_for(proc.wait(), timeout=2)
        except Exception:
            try: proc.kill()
            except Exception: pass
    provider = state.get("provider")
    if provider:
        try: await provider.close()
        except Exception: pass
    fifo = state.get("fifo_path")
    if fifo:
        try: os.unlink(fifo)
        except Exception: pass
    for wav in state.get("wav_handles", []):
        try: wav.close()
        except Exception: pass
    annotate_capture_status(chat_id, state)
    intake_log(chat_id, "system", "call session closed")
    # Hangup contract: snapshot handed-off Hermes jobs (active jobs continue after hangup).
    hangup_snap: dict = {}
    try:
        from agent_backends import hangup_job_snapshot

        hangup_snap = hangup_job_snapshot() or {}
        spoken = str(hangup_snap.get("spoken_summary") or hangup_snap.get("message") or "")[:1500]
        if spoken:
            intake_log(chat_id, "system", spoken)
        write_call_event(
            chat_id,
            "hangup_job_snapshot",
            active_count=hangup_snap.get("active_count"),
            completed_count=hangup_snap.get("completed_count"),
            terminated_count=hangup_snap.get("terminated_count"),
            contract=hangup_snap.get("contract"),
            active=hangup_snap.get("active") or [],
            spoken_summary=spoken[:800],
        )
        state["hangup_job_snapshot"] = hangup_snap
    except Exception as e:
        log.info("hangup_job_snapshot failed chat=%s err=%s", chat_id, e)
        write_call_event(chat_id, "hangup_job_snapshot_failed", error=str(e)[:500])
    call_dir = state.get("store_call_dir")
    if call_dir and not any(k.endswith("wav") for k in (state.get("recording_paths") or {})):
        # Never connected (e.g. an outbound call that failed or was not answered): no record.
        shutil.rmtree(call_dir, ignore_errors=True)
        call_dir = None
    if call_dir:
        try:
            pol = state.get("caller_policy") or {}
            chitragupta_store.end_call(
                Path(call_dir),
                caller=pol.get("name"),
                recording_paths=state.get("recording_paths", {}),
            )
            chitragupta_store.spawn_finalize(Path(call_dir))  # mix audio + summary, detached
        except Exception as e:
            log.info("call archive failed chat=%s err=%s", chat_id, e)
    write_call_event(chat_id, "session_closed", recording_paths=state.get("recording_paths", {}))
    log.info("session closed chat=%s recordings=%s", chat_id, state.get("recording_paths", {}))
    dispatch_post_call_prompt(chat_id, state)
    if EXIT_AFTER_CALL:
        os._exit(0)


async def end_call(chat_id: int, reason: str = "call end requested"):
    state = sessions.get(chat_id)
    calls = state.get("calls") if state else None
    if calls is not None:
        try:
            await calls.leave_call(chat_id, close=True)
            write_call_event(chat_id, "telegram_leave_call_sent", reason=reason[:4000])
        except Exception as e:
            log.info("leave_call failed chat=%s err=%s", chat_id, e)
            write_call_event(chat_id, "telegram_leave_call_failed", reason=reason[:4000], error=str(e)[:4000])
    await close_session(chat_id)


async def arm_call(chat_id: int, calls: PyTgCalls):
    # Accept/connect the Telegram media plane first. Opening realtime voice providers
    # can take ~1s+, and doing that before accepting makes Telegram mark fast
    # caller retries as busy/discarded.
    # P2P default answer timeout is 60s; bump outbound ring window.
    call_cfg = CallConfig(timeout=int(__import__("os").environ.get("P2P_ANSWER_TIMEOUT", "90")))
    await calls.play(
        chat_id,
        MediaStream(
            media_path=ExternalMedia.AUDIO,
            audio_parameters=AudioParameters(CALL_RATE, 1),
        ),
        config=call_cfg,
    )
    if chat_id not in sessions:
        await open_session(chat_id)
    sessions[chat_id]["calls"] = calls
    await asyncio.sleep(0.2)
    start_player(chat_id, calls)
    if PRERECORDED_AUDIO_PCM_PATH:
        asyncio.create_task(start_inbound_pipe(chat_id, calls))
    else:
        await start_inbound_pipe(chat_id, calls)
    log.info("call fully armed (out + in) chat=%s", chat_id)
    state = sessions.get(chat_id) or {}
    if state.get("provider") is not None:
        # Chitragupta's own voice: TTS audio goes into the same playback buffer
        # (so a caller interruption cuts it off like the assistant's speech).
        def _external_speaker(pcm: bytes, rate: int, _state=state) -> None:
            if rate != CALL_RATE:
                pcm, _state["ext_up_state"] = audioop.ratecv(pcm, 2, 1, rate, CALL_RATE, _state.get("ext_up_state"))
            _state["chitra_buf"].extend(pcm)

        state["provider"].external_speaker = _external_speaker
        state["provider"].external_stop = lambda _state=state: _state["chitra_buf"].clear()
        state["provider"].external_busy = lambda _state=state: len(_state["chitra_buf"]) > 0
        state["provider"].external_log = lambda text, _cid=chat_id: (
            log.info("CHITRAGUPTA: %s", text), intake_log(_cid, "chitragupta", text)
        )
    state = sessions.get(chat_id) or {}
    if video_tap.enabled() and state.get("provider") is not None and hasattr(state["provider"], "add_image"):
        state["video_task"] = asyncio.create_task(video_tap.video_loop(state, state["provider"]))

    # Queue the greeting only after both outbound playback and inbound recording
    # are armed. Sending it earlier can race Telegram's media plane and get
    # dropped silently on short calls.
    await asyncio.sleep(0.4)
    provider = sessions.get(chat_id, {}).get("provider")
    if provider is not None and hasattr(provider, "queue_first_message"):
        try:
            await provider.queue_first_message(
                outbound=(AUTO_CALL_TARGET_USER_ID == chat_id or chat_id in OUTBOUND_REQUESTS)
            )
        except Exception as e:
            log.info("provider first-message queue failed: %s", e)


async def main():
    tele = TelegramClient(SESSION, API_ID, API_HASH)
    calls = PyTgCalls(tele)

    @calls.on_update()
    async def on_update(_: PyTgCalls, update: Update):
        if isinstance(update, StreamFrames):
            # Caller camera / screen frames: keep the newest (video_tap does the rest).
            state = sessions.get(update.chat_id)
            if state is not None and update.frames and update.direction == Direction.INCOMING:
                device = "screen" if update.device == Device.SCREEN else "camera"
                video_tap.store_frame(state, device, update.frames[-1])
            return
        if isinstance(update, ChatUpdate):
            if update.status & ChatUpdate.Status.INCOMING_CALL:
                log.info("INCOMING_CALL user=%s", update.chat_id)
                policy = resolve_caller_policy(update.chat_id)
                if policy is None or (
                    WHITELIST_USER_IDS
                    and update.chat_id not in WHITELIST_USER_IDS
                    and not accepts_any_caller()
                ):
                    log.info(
                        "ignoring unauthorized caller user=%s (not in voice policy)",
                        update.chat_id,
                    )
                    write_call_event(
                        update.chat_id,
                        "caller_refused",
                        reason="not_in_policy_or_whitelist",
                    )
                    return
                log.info(
                    "accepting caller=%s default_agent=%s allowed=%s",
                    policy.get("name"),
                    policy.get("default_agent"),
                    policy.get("allowed_agents") if policy.get("allowed_agents") is not None else "all",
                )
                try:
                    await arm_call(update.chat_id, calls)
                except Exception as e:
                    log.exception("accept failed: %s", e)
                    write_call_event(update.chat_id, "accept_failed", error=str(e)[:4000])
                    await close_session(update.chat_id)
            elif update.status & ChatUpdate.Status.DISCARDED_CALL:
                log.info("DISCARDED_CALL user=%s", update.chat_id)
                await close_session(update.chat_id)

    await calls.start()
    telegram_chat.attach(tele, asyncio.get_running_loop())
    asyncio.create_task(telegram_chat.outbox_loop())
    asyncio.create_task(result_courier())
    asyncio.create_task(call_request_loop(calls))

    @tele.on(events.NewMessage(incoming=True, func=lambda e: e.is_private))
    async def on_private_message(event):
        chat_id = event.chat_id
        state = sessions.get(chat_id)
        # Store messages from people on a call or already known; ignore other DMs.
        if state is None and not chitragupta_store.is_known_person(chat_id):
            return
        try:
            rec = await telegram_chat.store_message(event.message, chat_id)
        except Exception as e:
            log.info("store incoming message failed chat=%s err=%s", chat_id, e)
            return
        text = (rec.get("text") or "").strip().lower().strip(".!")
        if state is None and text in {"stop", "/stop", "cancel", "/cancel", "stop all", "cancel all"}:
            from agent_backends import cancel_chat_jobs

            res = await asyncio.to_thread(cancel_chat_jobs, chat_id)
            stopped = [r.get("task") for r in res.get("cancelled", []) if r.get("ok")]
            reply = ("🛑 Stopped: " + "; ".join(str(t) for t in stopped)) if stopped else "Nothing is running right now."
            try:
                await telegram_chat.send(chat_id, text=reply[:4000])
            except Exception as e:
                log.info("stop reply failed chat=%s err=%s", chat_id, e)
            return
        provider = (state or {}).get("provider")
        if provider is not None and hasattr(provider, "notify"):
            what = rec.get("text") or ""
            if rec.get("file_name"):
                what += f" [file: {rec.get('file_name')}" + (f", saved at {rec['file']}" if rec.get("file") else "") + "]"
            await provider.notify(f"The caller just sent a Telegram message: {what.strip()[:1500]}")

    me = await tele.get_me()
    whitelist = ",".join(str(x) for x in sorted(WHITELIST_USER_IDS)) or "disabled"
    if accepts_any_caller():
        whitelist = f"ANY (guest agents={os.environ.get('VOICE_OPEN_CALLER_AGENTS', '').strip() or 'none'})"
    policy_summary = []
    for cid in sorted(WHITELIST_USER_IDS):
        pol = resolve_caller_policy(cid) or {}
        agents = pol.get("allowed_agents")
        policy_summary.append(
            f"{pol.get('name', cid)}:{'all' if agents is None else ','.join(agents)}"
        )
    log.info(
        "READY as %s (+%s) provider=%s whitelist=%s policies=%s auto_call_target=%s. Call to test.",
        me.first_name,
        me.phone,
        os.environ.get("VOICE_PROVIDER", "elevenlabs"),
        whitelist,
        ";".join(policy_summary) or "none",
        AUTO_CALL_TARGET_USER_ID,
    )
    if AUTO_CALL_TARGET_USER_ID:
        try:
            log.info("placing outbound call to user=%s", AUTO_CALL_TARGET_USER_ID)
            if os.environ.get("PREWARM_OUTBOUND_PROVIDER", "").lower() in {"1", "true", "yes"}:
                log.info("prewarming outbound provider before ringing user=%s", AUTO_CALL_TARGET_USER_ID)
                await open_session(AUTO_CALL_TARGET_USER_ID)
            await arm_call(AUTO_CALL_TARGET_USER_ID, calls)
        except Exception as e:
            log.exception("outbound call failed: %s", e)
            await close_session(AUTO_CALL_TARGET_USER_ID)
            if EXIT_AFTER_CALL:
                os._exit(1)
    while True:
        await asyncio.sleep(3600)


if __name__ == "__main__":
    asyncio.run(main())
