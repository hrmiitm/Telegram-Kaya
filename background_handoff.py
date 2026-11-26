#!/usr/bin/env python3
"""Run a voice-call handoff after the call has ended, then optionally call Vas."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

WORKSPACE = Path(os.environ.get("OPENCLAW_WORKSPACE", str(Path.home() / ".openclaw" / "workspace")))


def _load_voice_model() -> str | None:
    env_path = WORKSPACE / "tgcallskill" / ".env"
    if not env_path.exists():
        return None
    for line in env_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("VOICE_OPENCLAW_MODEL="):
            return line.split("=", 1)[1].strip() or None
    return None


def _extract_text(raw: str) -> str:
    raw = raw.strip()
    try:
        data = json.loads(raw)
    except Exception:
        start = raw.rfind("\n{")
        if start >= 0:
            try:
                data = json.loads(raw[start + 1 :])
            except Exception:
                return raw[-2000:]
        else:
            return raw[-2000:]
    text = data.get("text") or data.get("message") or data.get("reply")
    payloads = data.get("payloads") if not text else None
    if isinstance(payloads, list) and payloads and isinstance(payloads[0], dict):
        text = payloads[0].get("text")
    if not text and isinstance(data.get("result"), dict):
        payloads = data["result"].get("payloads")
        if isinstance(payloads, list) and payloads and isinstance(payloads[0], dict):
            text = payloads[0].get("text")
    return str(text or raw)[-4000:]


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: background_handoff.py <job.json>", file=sys.stderr)
        return 2

    job_path = Path(sys.argv[1])
    job = json.loads(job_path.read_text(encoding="utf-8"))
    job["started_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    job_path.write_text(json.dumps(job, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    prompt = (
        "Background voice-call handoff from Vas. The live Telegram call may already have ended.\n"
        "Finish the requested task using OpenClaw tools as needed. Keep a short final summary first.\n"
        "Do not expose secrets. If deployment or external writes are requested, only do actions Vas clearly authorized.\n"
        f"Call context: {str(job.get('context') or '')[:3000]}\n"
        f"Task: {str(job.get('task') or '')[:6000]}"
    )
    session_key = str(job.get("session_key") or f"voice-bg-{job.get('id', int(time.time()))}")
    timeout = max(60, min(int(job.get("timeout_seconds") or 900), 1800))

    cmd = [
        "openclaw",
        "agent",
        "--local",
        "--agent",
        os.environ.get("VOICE_OPENCLAW_AGENT_ID", "main"),
        "--session-key",
        session_key,
        "--message",
        prompt,
        "--json",
        "--timeout",
        str(timeout),
    ]
    model = _load_voice_model()
    if model:
        cmd.extend(["--model", model])

    proc = subprocess.run(
        cmd,
        cwd=WORKSPACE,
        text=True,
        capture_output=True,
        timeout=timeout + 60,
    )
    ok = proc.returncode == 0
    text = _extract_text(proc.stdout if ok else (proc.stderr or proc.stdout))
    job.update(
        {
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "ok": ok,
            "result_text": text,
            "returncode": proc.returncode,
        }
    )
    job_path.write_text(json.dumps(job, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if job.get("callback_on_completion", True):
        topic = str(job.get("callback_topic") or "Background handoff finished")
        question = (
            "Call Vas and tell him the background task finished. Keep it concise. "
            f"Result: {text[:1200]} "
            "If he says bye or end call, use request_call_end."
        )
        subprocess.run(
            [
                "scripts/voice-intake-call",
                "--topic",
                topic[:120],
                "--question",
                question,
                "--timeout-seconds",
                "300",
            ],
            cwd=WORKSPACE,
            text=True,
            timeout=420,
        )

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
