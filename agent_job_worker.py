#!/usr/bin/env python3
"""Detached agent-job worker.

Runs outside the live Telegram call process so handed-off tasks stay ACTIVE
after hangup (including EXIT_AFTER_CALL=1 / os._exit). Job state lives on disk
under recordings/hermes_voice_jobs/<job_id>.json.
"""
from __future__ import annotations

import json
import sys
import time
import traceback
import os
from pathlib import Path

# Agent used when a handed-off job does not name one.
_DEFAULT_AGENT = os.environ.get("VOICE_DEFAULT_AGENT", "default")

_TGCALL = Path(__file__).resolve().parent
if str(_TGCALL) not in sys.path:
    sys.path.insert(0, str(_TGCALL))


def _write_job(path: Path, job: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(job, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: agent_job_worker.py <job.json>", file=sys.stderr)
        return 2

    job_path = Path(sys.argv[1])
    try:
        job = json.loads(job_path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"failed to read job: {e}", file=sys.stderr)
        return 1

    job_id = str(job.get("job_id") or job_path.stem)
    job["status"] = "running"
    job["lifecycle"] = "active"
    job["worker_started"] = time.time()
    job["worker_pid"] = __import__("os").getpid()
    _write_job(job_path, job)

    try:
        from agent_backends import _execute_hermes_job_body
    except Exception as e:
        job.update(
            {
                "status": "error",
                "lifecycle": "terminated",
                "finished": time.time(),
                "error": f"worker import failed: {e}",
            }
        )
        _write_job(job_path, job)
        return 1

    try:
        result = _execute_hermes_job_body(
            message=str(job.get("prompt") or ""),
            session_key=str(job.get("session_key") or "voice-telegram-hermes"),
            timeout=int(job.get("timeout") or 900),
            agent=str(job.get("agent") or _DEFAULT_AGENT),
            job_id=job_id,
        )
    except Exception as e:
        result = {
            "ok": False,
            "error": f"worker exception: {e}\n{traceback.format_exc()[-1500:]}",
            "agent": job.get("agent") or _DEFAULT_AGENT,
        }

    finished = time.time()
    job["finished"] = finished
    job["agent"] = result.get("agent") or job.get("agent") or _DEFAULT_AGENT
    job["model"] = result.get("model") or job.get("model")
    if result.get("ok"):
        job["status"] = "done"
        job["lifecycle"] = "completed"
        job["text"] = str(result.get("text") or "")[:12000]
        job["error"] = None
    else:
        status = "error"
        lifecycle = "terminated"
        err = str(result.get("error") or "Hermes failed")
        hs = str(result.get("handoff_status") or "").lower()
        if hs == "timed_out" or "timed out" in err.lower():
            status = "error"
            lifecycle = "timed_out"
        job["status"] = status
        job["lifecycle"] = lifecycle
        job["error"] = err[:3000]
        job["text"] = str(result.get("text") or "")[:4000] or None

    job["worker_finished"] = finished
    _write_job(job_path, job)

    # Post-completion callback marker → callback_watcher.py (Telegram + optional voice)
    try:
        from agent_backends import emit_job_callback_marker

        emit_job_callback_marker(job_id, job)
    except Exception:
        # Fallback inline write if import path fails in weird envs
        callback_req = job.get("callback_on_completion") or job.get("callback_requested")
        if callback_req:
            callback_dir = job_path.parent / ".callback_pending"
            callback_dir.mkdir(parents=True, exist_ok=True)
            callback_marker = callback_dir / f"{job_id}.json"
            if not callback_marker.exists():
                callback_payload = {
                    "job_id": job_id,
                    "topic": job.get("callback_topic") or job.get("label") or "Hermes task complete",
                    "agent": job.get("agent") or _DEFAULT_AGENT,
                    "status": job.get("status"),
                    "summary": (job.get("text") or job.get("error") or "")[:1500],
                    "finished": finished,
                    "callback_mode": job.get("callback_mode") or "both",
                }
                try:
                    callback_marker.write_text(
                        json.dumps(callback_payload, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
                except Exception:
                    pass

    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
