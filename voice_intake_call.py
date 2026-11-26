#!/usr/bin/env python3
"""One-shot voice intake call tool for the backend agent/OpenClaw.

Usage:
  uv run python voice_intake_call.py --topic "Weekly planning" \
    --question "What are the top priorities?" \
    --question "Any blockers?"

It starts bridge.py in outbound-call mode, asks the owner the supplied questions, logs
transcript JSONL, and exits when the call ends. This is meant to be invoked by
the agent as a local tool, not left running as the normal answer-only bridge.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import signal
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKSPACE = Path(os.environ.get("OPENCLAW_WORKSPACE", str(Path.home() / ".openclaw" / "workspace")))
MEMORY = WORKSPACE / "memory"
DEFAULT_TARGET = os.environ.get("CALL_TARGET_USER_ID", "")

# Keep Homebrew ffmpeg visible under `uv run` (ntgcalls peer capture needs it).
_PATH_PREFIX = [
    str(ROOT / ".venv" / "bin"),
    "/opt/homebrew/bin",
    "/usr/local/bin",
]
os.environ["PATH"] = os.pathsep.join(
    _PATH_PREFIX
    + [p for p in os.environ.get("PATH", "").split(os.pathsep) if p and p not in _PATH_PREFIX]
)
PASSIVE_LISTENER_PLIST = Path.home() / "Library/LaunchAgents/com.openclaw.tgcallskill-passive-listener.plist"
DEFAULT_POST_CALL_SESSION_KEY = ""


def launchctl(*args: str) -> None:
    subprocess.run(["launchctl", *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def resolve_keychain_ref(value: str) -> str:
    prefix = "__KEYCHAIN__:"
    if not value.startswith(prefix):
        return value
    _, service, account = value.split(":", 2)
    return subprocess.check_output(
        ["security", "find-generic-password", "-w", "-a", account, "-s", service],
        text=True,
    ).strip()


def stop_existing_bridge(*, force: bool = False) -> None:
    """Stop answer-only bridge instances so the Telegram session is not duplicated.

    Refuses while a live private call is marked active — bootout mid-call is the
    #1 cause of mysterious hangups when a Hermes callback tries to ring out.
    """
    try:
        from live_call_guard import assert_can_steal_bridge, call_in_progress

        if not force:
            busy, reason = call_in_progress()
            if busy:
                raise RuntimeError(
                    f"Refusing stop_existing_bridge: live call ({reason}). "
                    "Would kill the active Telegram call."
                )
            assert_can_steal_bridge(force=False)
    except RuntimeError:
        raise
    except Exception:
        pass
    launchctl("bootout", f"gui/{os.getuid()}", str(PASSIVE_LISTENER_PLIST))
    subprocess.run("pkill -f '/Python bridge.py' || true", shell=True)
    time.sleep(1)


def restart_passive_listener() -> None:
    """Bring the answer-only bridge back after a one-shot outbound call."""
    label = "com.openclaw.tgcallskill-passive-listener"
    domain = f"gui/{os.getuid()}"
    if PASSIVE_LISTENER_PLIST.exists():
        # bootout first so a dead KeepAlive job doesn't leave us without listener
        launchctl("bootout", f"{domain}/{label}")
        time.sleep(1)
        launchctl("bootstrap", domain, str(PASSIVE_LISTENER_PLIST))
        launchctl("kickstart", "-k", f"{domain}/{label}")
        print(f"PASSIVE_LISTENER_RESTARTED={label}", flush=True)
    else:
        print(f"PASSIVE_LISTENER_MISSING={PASSIVE_LISTENER_PLIST}", flush=True)

def load_transcript(path: Path) -> str:
    if not path.exists():
        return ""
    lines: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        try:
            item = __import__("json").loads(raw)
        except Exception:
            continue
        role = str(item.get("role") or "unknown").upper()
        text = str(item.get("text") or "").strip()
        if text:
            lines.append(f"{role}: {text}")
    return "\n".join(lines)


def has_vas_speech(path: Path) -> bool:
    if not path.exists():
        return False
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        try:
            item = __import__("json").loads(raw)
        except Exception:
            continue
        if item.get("role") == "user" and str(item.get("text") or "").strip():
            return True
    return False


def has_capture_fault(path: Path) -> bool:
    if not path.exists():
        return False
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        try:
            item = __import__("json").loads(raw)
        except Exception:
            continue
        text = str(item.get("text") or "")
        if item.get("role") == "system" and "audio_capture_fault:" in text:
            return True
    return False


def dispatch_post_call_prompt(topic: str, transcript_path: Path) -> None:
    if os.environ.get("DISABLE_POST_CALL_PROMPT", "1").lower() in {"1", "true", "yes"}:
        return
    if not has_vas_speech(transcript_path):
        print(f"VOICE_POST_CALL_DISPATCH_SKIPPED=no_vas_speech path={transcript_path}", flush=True)
        return
    transcript = load_transcript(transcript_path)
    if not transcript:
        return
    session_key = os.environ.get("POST_CALL_SESSION_KEY", DEFAULT_POST_CALL_SESSION_KEY)
    openclaw = shutil.which("openclaw") or "/opt/homebrew/bin/openclaw"
    message = f"""Voice call with the owner just ended.
Topic: {topic}
Transcript path: {transcript_path}

Use this transcript as the owner's latest prompt in the same Telegram chat. First audit the call: note whether the call flow, agent answers, timing, transcription, or handoff behavior needs improvement, and identify any tasks that are not fully finished yet. Then get to work immediately on concrete follow-ups within normal safety rules; if something needs confirmation, ask in Telegram.

Transcript:
{transcript}
"""
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = MEMORY / f"voice-post-call-dispatch-{stamp}.log"
    log = log_path.open("ab")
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
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    print(f"VOICE_POST_CALL_DISPATCH_LOG={log_path}", flush=True)


def notify_telegram(message: str) -> None:
    openclaw = shutil.which("openclaw") or "/opt/homebrew/bin/openclaw"
    subprocess.run(
        [
            openclaw,
            "message",
            "send",
            "--account",
            "default",
            "--channel",
            "telegram",
            "--target",
            DEFAULT_TARGET,
            "--message",
            message,
        ],
        cwd=WORKSPACE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def schedule_empty_call_retry(args: argparse.Namespace, transcript_path: Path, reason: str) -> None:
    if os.environ.get("DISABLE_EMPTY_CALL_RETRY", "").lower() in {"1", "true", "yes"}:
        return
    if os.environ.get("ENABLE_EMPTY_CALL_RETRY", "").lower() not in {"1", "true", "yes"}:
        if has_capture_fault(transcript_path):
            notify_telegram(
                "The call connected, but I didn’t receive usable mic audio from your side. "
                "I won’t auto-call again; send a voice note or ask me to test-call when ready."
            )
        else:
            notify_telegram(
                "The call ended without captured speech. I won’t auto-call again; send a voice note or ask me to call back when ready."
            )
        print("VOICE_EMPTY_CALL_RETRY_SKIPPED=disabled_by_default", flush=True)
        return
    if str(args.target) != DEFAULT_TARGET:
        return
    if has_vas_speech(transcript_path):
        return

    command_parts = [
        "scripts/voice-intake-call",
        "--topic",
        f"{args.topic} retry",
        "--question",
        (
            "Retrying because the previous call ended without captured speech from the owner. "
            "Ask the owner to say the plan or request out loud; once he speaks, the backend agent will process the transcript."
        ),
        "--timeout-seconds",
        str(args.timeout_seconds),
    ]
    if args.extra_context:
        command_parts.extend(["--extra-context", args.extra_context])
    command = " ".join(shlex.quote(part) for part in command_parts)

    openclaw = shutil.which("openclaw") or "/opt/homebrew/bin/openclaw"
    result = subprocess.run(
        [
            openclaw,
            "cron",
            "add",
            "--name",
            "Voice intake retry until the owner speaks",
            "--description",
            f"Retry voice intake after empty hang-up: {reason}",
            "--at",
            "+20m",
            "--command",
            command,
            "--command-cwd",
            str(WORKSPACE),
            "--timeout-seconds",
            str(max(args.timeout_seconds + 120, 1200)),
            "--output-max-bytes",
            "12000",
            "--delete-after-run",
            "--no-deliver",
        ],
        cwd=WORKSPACE,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if result.returncode == 0:
        notify_telegram(
            "The call ended without captured speech, so I scheduled another voice call in 20 minutes. "
            "I’ll keep retrying this way until you pick up and speak."
        )
        print("VOICE_EMPTY_CALL_RETRY_SCHEDULED=+20m", flush=True)
    else:
        notify_telegram(f"Voice retry scheduling failed: {result.stdout.strip()[:1200]}")


def build_prompt(topic: str, questions: list[str], extra_context: str | None) -> str:
    has_schedule_context = bool(extra_context and "ITINERARY FOR BRIEFING VAS" in extra_context)
    q_text = "\n".join(f"{i+1}. {q}" for i, q in enumerate(questions)) or f"1. Discuss this topic with the owner: {topic}"
    ctx_block = f"\n\nCONTEXT (use to ground the conversation):\n{extra_context}" if extra_context else ""
    if has_schedule_context:
        job_block = """YOUR CORE JOB: Brief the owner on the provided schedule/context, then let him adjust.

STEP 1 — IMMEDIATELY when the owner picks up, start talking. Do NOT make any tool calls first.
The itinerary is provided in the CONTEXT below — brief the owner instantly.
- Cover today, tomorrow, and 2-3 other key items if relevant. Keep it to 20-30 seconds.

STEP 2 — Ask for adjustments:
- "What needs to change? Anything to add, remove, or reschedule?"
- If the owner wants tool work (lookups, changes, multi-step tasks), use hermes_send."""
    else:
        job_block = """YOUR CORE JOB: Handle the supplied call topic directly.

STEP 1 — IMMEDIATELY when the owner picks up, start talking. Do NOT make any tool calls first.
- Greet the owner by name, state the specific topic, and DELIVER the briefing from CONTEXT right away.
- If CONTEXT has numbers, shipped items, blockers, or meeting times — speak them in the first 20–30 seconds.
- NEVER say "I'll pull that together", "let me check", or "give me a moment" for facts already in CONTEXT.
- Do not give a generic "how can I help" open when a topic/context was supplied.
- Do not say you are missing an agenda unless the topic itself asks for one.
- Do not give a schedule/calendar briefing unless the topic or the owner explicitly asks for it.

STEP 2 — Follow the owner.
- If the owner redirects or asks a question, follow that new direction.
- For actionable work (lookup, plan, code, files, multi-step), use hermes_send.
- If the owner names a specific agent or system, pass agent=<name> on hermes_send.
- If hermes_send is still running, say so briefly; hermes_check or an automatic update will bring the result."""
    return f"""You are the Telegram voice front-end calling the owner. Hermes is the deep agent backend — not OpenClaw.
Default hermes_send goes to your configured default agent; pass agent=<name> to route elsewhere.

{job_block}

Topic for this call: {topic}

Additional things to cover (weave in if relevant):
{q_text}{ctx_block}

Rules:
- Be warm, natural, and concise.
- Stay on the requested topic/context.
- Do not force an agenda frame. If no concrete agenda is supplied, be helpful and let the owner steer.
- Deep work tools: hermes_send (with optional agent), hermes_check, get_handoff_status.
- agent options: any agent name configured in your deployment.
- Use hermes_send for calendar, email, web/search, coding, memory, or anything needing system tools.
- the owner should not need to say "ask Hermes"; infer it from check / change / look up / do this requests.
- When a Hermes result returns, summarize it back in the call in short spoken English.
- At the end, briefly summarize what was discussed.
- When the owner says bye, goodbye, end the call, or the agenda is finished, use request_call_end after a short closing.
- Do not mention hidden logs, internal implementation, or tool-call details.
"""


def main() -> int:
    ap = argparse.ArgumentParser(description="Call the owner and collect structured voice intake transcript.")
    ap.add_argument("--topic", required=True)
    ap.add_argument("--question", action="append", default=[])
    ap.add_argument("--target", default=DEFAULT_TARGET, help="Telegram numeric user ID to call")
    ap.add_argument("--out", help="JSONL transcript path")
    ap.add_argument("--extra-context", default="")
    ap.add_argument("--timeout-seconds", type=int, default=1800)
    ap.add_argument("--no-stop-existing", action="store_true")
    ap.add_argument("--print-prompt", action="store_true", help="Print the generated voice system prompt and exit without calling")
    args = ap.parse_args()

    MEMORY.mkdir(exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    safe_topic = "".join(c if c.isalnum() else "-" for c in args.topic.lower())[:50].strip("-") or "voice-intake"
    out = Path(args.out) if args.out else MEMORY / f"voice-intake-{stamp}-{safe_topic}.jsonl"

    if args.print_prompt:
        print(build_prompt(args.topic, args.question, args.extra_context))
        return 0

    if not args.no_stop_existing:
        try:
            stop_existing_bridge(force=False)
        except RuntimeError as e:
            print(f"ABORT_OUTBOUND: {e}", file=sys.stderr, flush=True)
            return 2

    env = os.environ.copy()
    # Load .env-ish values for subprocess while allowing explicit overrides below.
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if not line or line.lstrip().startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env.setdefault(k, resolve_keychain_ref(v))

    # Scope deep-work agents by who is on the call (inbound or outbound peer).
    try:
        from voice_caller_policy import resolve_caller_policy
        peer_policy = resolve_caller_policy(int(args.target))
    except Exception:
        peer_policy = None
    if peer_policy is None:
        print(
            f"Refusing outbound call: target {args.target} is not in voice caller policy",
            file=sys.stderr,
        )
        return 2

    base_prompt = build_prompt(args.topic, args.question, args.extra_context)
    try:
        from voice_caller_policy import build_system_prompt_for_policy
        voice_prompt = build_system_prompt_for_policy(peer_policy, base_prompt)
    except Exception:
        voice_prompt = base_prompt

    # Outbound first spoken turn MUST use the call topic/context.
    # Default provider first-message is generic ("ask how you can help") and
    # actively says "do not invent an agenda", which ignores intake briefings.
    greeting_name = (
        (peer_policy or {}).get("greeting_name")
        or (peer_policy or {}).get("display")
        or "there"
    )
    first_q = (args.question[0] if args.question else "").strip()
    first_message = (
        f"You placed this outbound call to {greeting_name}. "
        f"Topic: {args.topic}. "
        "IMMEDIATELY deliver the briefing from CONTEXT in the system instructions. "
        "Do NOT give a generic 'how can I help' greeting. "
        "Do NOT say you will pull updates together or call tools first — the facts are already in CONTEXT. "
        "Open in under 15 seconds: 1) name the topic, 2) speak the key numbers/status, "
        "3) name the one next decision or blocker, 4) pause for questions. "
        f"Opening line seed (paraphrase, do not read robotically): {first_q or args.topic}"
    )

    provider = (env.get("VOICE_PROVIDER") or "openai").strip()
    # Never the local openclaw/qwen voice path on a real call.
    if provider in {"openclaw", "local", "local_qwen_supertonic",
                    "qwen_supertonic"}:
        provider = "openai"
    # Respect the configured provider (e.g. openai_live = GPT-Live API) instead of
    # hardcoding openai; a stale hardcode silently downgraded calls to the
    # Realtime path even after VOICE_PROVIDER was switched.
    env.update({
        "VOICE_PROVIDER": provider,
        "VOICE_HANDOFF_RUNNER": "hermes",
        "AUTO_CALL_TARGET_USER_ID": str(args.target),
        "CALL_TARGET_USER_ID": str(args.target),
        "EXIT_AFTER_CALL": "1",
        "INTAKE_LOG_PATH": str(out),
        "VOICE_SYSTEM_PROMPT": voice_prompt,
        "VOICE_FIRST_MESSAGE": first_message,
        "PREWARM_OUTBOUND_PROVIDER": env.get("PREWARM_OUTBOUND_PROVIDER", "1"),
        # Clear one-shot targets so they don't leak if bridge is reused incorrectly
        "DISABLE_POST_CALL_PROMPT": env.get("DISABLE_POST_CALL_PROMPT", "1"),
    })
    print(
        f"VOICE_PEER={peer_policy.get('name')} agents={peer_policy.get('allowed_agents') or 'all'} "
        f"default={peer_policy.get('default_agent')}",
        flush=True,
    )

    print(f"VOICE_INTAKE_LOG={out}", flush=True)
    proc = subprocess.Popen(["uv", "run", "python", "bridge.py"], cwd=ROOT, env=env)
    try:
        proc.wait(timeout=args.timeout_seconds)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        print("VOICE_INTAKE_TIMEOUT", file=sys.stderr)
        if not args.no_stop_existing:
            restart_passive_listener()
        dispatch_post_call_prompt(args.topic, out)
        schedule_empty_call_retry(args, out, "call timed out before captured speech")
        return 124

    if not args.no_stop_existing:
        restart_passive_listener()
    dispatch_post_call_prompt(args.topic, out)
    schedule_empty_call_retry(args, out, "no the owner speech in transcript")
    return proc.returncode or 0


if __name__ == "__main__":
    raise SystemExit(main())
