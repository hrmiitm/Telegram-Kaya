"""Agent backends: hand the real work from a live voice call to an agent.

The voice layer does the talking; this module does the wiring. Two shapes:

* **detached job** (``hermes_send``) — spawn a worker that keeps running after
  the call ends, then poll it or get a callback. This is the hangup contract.
* **inline ask** (``ask_agent`` / ``ask_openclaw`` / ``ask_hermes``) — run a task
  now and return its text. Blocks the conversation, so use it for short questions.

Backends:

* ``hermes``   — a Hermes agent, over its HTTP api_server (OpenAI Responses
  shape, ``POST /responses``) or the ``hermes chat -q`` CLI as a fallback.
* ``openclaw`` — an OpenClaw gateway: ``openclaw agent --local --json``.

Pick with ``VOICE_HANDOFF_RUNNER=hermes|openclaw``. Any other agent that speaks
the OpenAI Responses HTTP shape works too: point ``HERMES_API_URL`` at it.

Full wiring guide, including the exact env vars and how to register multiple
agents: docs/AGENT-BACKENDS.md.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading as _threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

_TGCALL_DIR = Path(__file__).resolve().parent
_TGCALL_ENV = _TGCALL_DIR / ".env"
def _ensure_tgcall_env_loaded() -> None:
    """Load tgcallskill/.env before reading handoff settings (import-order safe)."""
    if getattr(_ensure_tgcall_env_loaded, "_done", False):
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(_TGCALL_ENV, override=False)
    except Exception:
        pass
    setattr(_ensure_tgcall_env_loaded, "_done", True)


_ensure_tgcall_env_loaded()


def _env_str(key: str, default: str = "") -> str:
    _ensure_tgcall_env_loaded()
    return (os.environ.get(key, default) or default).strip()


_DEFAULT_HERMES_BIN = shutil.which("hermes") or "hermes"
_DEFAULT_SESSION_LABEL = _env_str("VOICE_SESSION_LABEL", "main") or "main"
# Agent used when a request does not name one.
DEFAULT_AGENT_KEY = _env_str("VOICE_DEFAULT_AGENT", "main") or "main"
DEFAULT_OPENCLAW_SESSION_ID = _env_str("VOICE_OPENCLAW_SESSION_ID", "voice-agent")

# Timezone used for spoken dates/times.
SGT = timezone(timedelta(hours=8))

VOICE_HERMES_MAX_TURNS = int(_env_str("VOICE_HERMES_MAX_TURNS", "90") or "90")
VOICE_HERMES_TIMEOUT = int(_env_str("VOICE_HERMES_TIMEOUT", "900") or "900")

# Agent registries. Both are empty by default: define your agents in
# VOICE_HERMES_AGENTS_JSON / VOICE_AGENT_TARGETS_JSON (see docs/AGENT-BACKENDS.md).
_DEFAULT_VOICE_HERMES_AGENTS: dict[str, dict[str, Any]] = {}
_VOICE_AGENT_ALIASES: dict[str, str] = {}
DEFAULT_AGENT_TARGETS: dict[str, dict[str, Any]] = {}

_HERMES_JOBS: dict[str, dict[str, Any]] = {}
_HERMES_JOBS_LOCK = _threading.Lock()
# Serialize only *within* a session so different sessions run in parallel.
_HERMES_SESSION_LOCKS: dict[str, _threading.Lock] = {}
_HERMES_SESSION_LOCKS_GUARD = _threading.Lock()
_LATEST_HERMES_JOB_ID: str | None = None
_HERMES_SESSION_STATE = _TGCALL_DIR / "recordings" / "hermes_voice_session.json"
_HERMES_JOBS_DIR = _TGCALL_DIR / "recordings" / "hermes_voice_jobs"
_HERMES_JOB_WORKER = _TGCALL_DIR / "agent_job_worker.py"


def _canonical_hermes_model(model: str) -> str | None:
    """Map a spoken/typed model name to the backend's canonical id.

    Extend with VOICE_MODEL_ALIASES_JSON, e.g. {"4.5": "grok-4.5"}.
    """
    raw = (model or "").strip().lower().replace("_", "-")
    if not raw:
        return None
    try:
        aliases = json.loads(_env_str("VOICE_MODEL_ALIASES_JSON") or "{}")
    except Exception:
        aliases = {}
    if isinstance(aliases, dict) and raw in aliases:
        return str(aliases[raw])
    return raw

WORKSPACE = Path(os.environ.get("OPENCLAW_WORKSPACE", str(Path.home() / ".openclaw" / "workspace")))
TOOL_EVENTS = _TGCALL_DIR / "recordings" / "tool_events.jsonl"


def _sgt_iso(dt: datetime) -> str:
    """RFC3339 in the configured display timezone (default Asia/Singapore)."""
    try:
        from zoneinfo import ZoneInfo

        tz = ZoneInfo(os.environ.get("VOICE_DISPLAY_TZ", "Asia/Singapore"))
    except Exception:
        tz = timezone(timedelta(hours=8))
    return dt.astimezone(tz).isoformat()


def voice_handoff_runner() -> str:
    # Hermes-only for Telegram voice. openclaw is no longer a live path.
    return _env_str("VOICE_HANDOFF_RUNNER", "hermes").lower()


def resolve_hermes_bin() -> str:
    _ensure_tgcall_env_loaded()
    configured = _env_str("HERMES_BIN")
    for candidate in (
        configured,
        _DEFAULT_HERMES_BIN,
        shutil.which("hermes") or "",
    ):
        if candidate and Path(candidate).is_file():
            return candidate
    return configured or _DEFAULT_HERMES_BIN


def hermes_profile() -> str:
    return _env_str("HERMES_PROFILE", "default") or "default"


def voice_hermes_model() -> str:
    return _env_str("VOICE_HERMES_MODEL", "deepseek-v4.1-flash") or "deepseek-v4.1-flash"


def _voice_hermes_agents() -> dict[str, dict[str, Any]]:
    """Merge defaults with optional VOICE_HERMES_AGENTS_JSON env overrides."""
    agents = {k: dict(v) for k, v in _DEFAULT_VOICE_HERMES_AGENTS.items()}
    # Let VOICE_AGENT_SSH_HOST point every ssh_docker agent at one host,
    # so the common case does not need the full JSON blob.
    ssh_host = _env_str("VOICE_AGENT_SSH_HOST")
    if ssh_host:
        for key, cfg in agents.items():
            if cfg.get("kind") == "ssh_docker":
                cfg["host"] = ssh_host
    try:
        extra = json.loads(_env_str("VOICE_HERMES_AGENTS_JSON") or "{}")
        if isinstance(extra, dict):
            for key, val in extra.items():
                if isinstance(val, dict):
                    base = agents.get(str(key), {})
                    agents[str(key)] = {**base, **val}
    except Exception:
        pass
    return agents


def normalize_voice_agent(agent: str | None) -> str:
    raw = (agent or DEFAULT_AGENT_KEY).strip().lower().replace("-", "_").replace(" ", "_")
    if not raw:
        return DEFAULT_AGENT_KEY
    key = _VOICE_AGENT_ALIASES.get(raw, raw)
    agents = _voice_hermes_agents()
    if key not in agents:
        for name, cfg in agents.items():
            aliases = {str(a).strip().lower().replace("-", "_").replace(" ", "_") for a in cfg.get("aliases") or []}
            if key in aliases or key == str(cfg.get("display") or "").strip().lower():
                return name
    if key not in agents:
        # soft fallback: unknown agent key, warned at the call site
        return key
    return key


def _append_tool_event(event: str, **data: Any) -> None:
    try:
        TOOL_EVENTS.parent.mkdir(parents=True, exist_ok=True)
        record = {"ts": time.time(), "event": event, **data}
        with TOOL_EVENTS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
    except Exception:
        pass


def _hermes_max_parallel() -> int:
    raw = _env_str("VOICE_HERMES_MAX_PARALLEL", "4") or "4"
    try:
        return max(1, min(int(raw), 8))
    except ValueError:
        return 4


def _hermes_soft_wait_seconds() -> float:
    raw = _env_str("VOICE_HERMES_SOFT_WAIT_SECONDS", "25") or "25"
    try:
        return max(0.0, min(float(raw), 120.0))
    except ValueError:
        return 25.0


def _slug_session_label(label: str | None) -> str:
    raw = (label or _DEFAULT_SESSION_LABEL).strip().lower()
    raw = re.sub(r"[^a-z0-9_-]+", "-", raw).strip("-")[:40]
    return raw or _DEFAULT_SESSION_LABEL


def _session_key_for_label(label: str) -> str:
    base = _env_str("VOICE_HERMES_SESSION_KEY", "voice-telegram-hermes") or "voice-telegram-hermes"
    if label == _DEFAULT_SESSION_LABEL:
        return base
    return f"{base}:{label}"


def _load_hermes_session_key() -> str:
    try:
        data = json.loads(_HERMES_SESSION_STATE.read_text(encoding="utf-8"))
        sid = str(data.get("session_key") or "").strip()
        if sid:
            return sid
    except Exception:
        pass
    return _session_key_for_label(_DEFAULT_SESSION_LABEL)


def _save_hermes_session_key(session_key: str, *, label: str | None = None) -> None:
    try:
        _HERMES_SESSION_STATE.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "session_key": session_key,
            "label": label or _DEFAULT_SESSION_LABEL,
            "updated_at": time.time(),
        }
        _HERMES_SESSION_STATE.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    except Exception:
        pass


def _session_lock(session_key: str) -> _threading.Lock:
    with _HERMES_SESSION_LOCKS_GUARD:
        lock = _HERMES_SESSION_LOCKS.get(session_key)
        if lock is None:
            lock = _threading.Lock()
            _HERMES_SESSION_LOCKS[session_key] = lock
        return lock


def _hermes_chat_command(
    message: str,
    session_key: str,
    *,
    model: str | None = None,
    max_turns: int | None = None,
    profile: str | None = None,
) -> list[str]:
    hbin = resolve_hermes_bin()
    hmodel = model or voice_hermes_model()
    hturns = max(1, int(max_turns or VOICE_HERMES_MAX_TURNS))
    hprofile = (profile if profile is not None else hermes_profile()) or ""
    cmd = [
        hbin,
        "chat",
        "-q",
        message,
        "-Q",
        "-m",
        hmodel,
        "--max-turns",
        str(hturns),
        "--source",
        str(session_key),
    ]
    # Provider-prefixed model (e.g. "deepseek/deepseek-v4-flash"): pass --provider
    # so the CLI doesn't fall back to the profile's default provider (xai-oauth),
    # which may be out of credits / 403.
    if "/" in hmodel:
        prov, _, name = hmodel.partition("/")
        if prov and name:
            cmd[cmd.index("-m") + 1] = name
            cmd.extend(["--provider", prov])
    if hprofile:
        cmd[1:1] = ["-p", hprofile]
    return cmd


def _hermes_api_mode() -> str:
    """Raw ``VOICE_HERMES_TRANSPORT`` setting (``cli`` | ``auto`` | ``http``)."""
    try:
        import hermes_api_client as hac

        return hac.hermes_api_transport()
    except Exception:
        return "cli"


def _hermes_api_transport_for(profile: str | None) -> str:
    """Decide whether this handoff should use the Hermes API server (HTTP).

    * ``VOICE_HERMES_TRANSPORT=cli``  → never (legacy subprocess).
    * ``...=http``                    → always for the matching profile; a failed
      request surfaces as an error instead of silently falling back.
    * ``...=auto`` (default)          → HTTP when the target profile is the one
      served by the configured API server and the server answers the probe,
      otherwise CLI. Always safe: the CLI path stays the fallback.
    """
    try:
        import hermes_api_client as hac
    except Exception:
        return "cli"
    mode = hac.hermes_api_transport()
    if mode == "cli":
        return "cli"
    target = (profile if profile is not None else hermes_profile()) or ""
    api_profile = hac.hermes_api_profile()
    if target != api_profile:
        # The API server exposes exactly one profile's agent; anything else
        # (other profiles, remote container agents) stay on their own path.
        return "cli"
    if mode == "http":
        return "http"
    return "http" if hac.hermes_api_available() else "cli"


def get_handoff_status() -> dict[str, Any]:
    """Probe Hermes voice handoff (local + remote agent map)."""
    hbin = resolve_hermes_bin()
    profile = hermes_profile()
    model = voice_hermes_model()
    agents = _voice_hermes_agents()
    transport = _hermes_api_transport_for(profile)
    try:
        import hermes_api_client as hac

        api_info: dict[str, Any] = {
            "transport_setting": hac.hermes_api_transport(),
            "transport_active": transport,
            "url": hac.hermes_api_base_url(),
            "profile": hac.hermes_api_profile(),
            "key_present": bool(hac.hermes_api_key()),
            "probe": hac.hermes_api_probe_detail() if transport == "http" else "not used",
        }
    except Exception as e:  # pragma: no cover - diagnostics only
        api_info = {"transport_active": transport, "error": f"{type(e).__name__}: {e}"}
    status: dict[str, Any] = {
        "ok": True,
        "runner": "hermes",
        "hermes_transport": transport,
        "hermes_api": api_info,
        "hermes_bin": hbin,
        "hermes_profile": profile,
        "hermes_model": model,
        "hermes_bin_exists": bool(hbin and Path(hbin).is_file()),
        "session_key": _load_hermes_session_key(),
        "max_parallel": _hermes_max_parallel(),
        "env_file": str(_TGCALL_ENV),
        "env_file_exists": _TGCALL_ENV.is_file(),
        "agents": {
            k: {
                "kind": v.get("kind"),
                "display": v.get("display"),
                "container": v.get("container"),
                "host": v.get("host"),
            }
            for k, v in agents.items()
        },
    }
    if not status["hermes_bin_exists"]:
        status.update({"ok": False, "handoff_status": "failed", "error": f"Hermes binary missing at {hbin}"})
        return status
    probe = _run_hermes_agent(
        "Reply with exactly: Hermes voice handoff OK",
        session_key="voice-handoff-probe",
        timeout=45,
        max_turns=2,
    )
    status["probe_ok"] = bool(probe.get("ok"))
    status["handoff_status"] = "completed" if probe.get("ok") else "failed"
    if probe.get("ok"):
        status["message"] = (
            f"Hermes handoff active: profile={profile}, model={model}, "
            f"agents={','.join(sorted(agents.keys()))}, "
            f"max_parallel={_hermes_max_parallel()}, binary={hbin}"
        )
        status["probe_preview"] = str(probe.get("text") or "")[:240]
    else:
        status["error"] = probe.get("error") or "Hermes probe failed"
        status["message"] = status["error"]
    return status


def _run_hermes_agent(
    message: str,
    session_key: str,
    timeout: int = 180,
    model: str | None = None,
    max_turns: int | None = None,
    profile: str | None = None,
    _transport: str | None = None,
) -> dict[str, Any]:
    """Run a Hermes chat query for voice-call handoff. Returns plain-text output.

    Different session_keys can run in parallel (up to VOICE_HERMES_MAX_PARALLEL).
    The same session_key is serialized so conversation resume stays consistent.
    profile overrides HERMES_PROFILE.

    Transport is chosen by ``_hermes_api_transport_for``: the Hermes gateway
    API server (``POST /v1/responses``) when configured/reachable, otherwise
    the legacy detached ``hermes chat -q`` CLI subprocess.
    """
    hprofile = profile if profile is not None else hermes_profile()
    transport = _transport or _hermes_api_transport_for(hprofile)
    if transport == "http":
        return _run_hermes_agent_via_api(
            message,
            session_key=session_key,
            timeout=timeout,
            model=model,
            profile=hprofile,
            allow_cli_fallback=_hermes_api_mode() == "auto" and _transport is None,
        )
    hbin = resolve_hermes_bin()
    if not hbin or not Path(hbin).is_file():
        return {"ok": False, "error": f"hermes binary not found at {hbin}", "handoff_status": "failed"}
    hmodel = model or voice_hermes_model()
    hturns = max(1, int(max_turns or VOICE_HERMES_MAX_TURNS))
    hprofile = profile if profile is not None else hermes_profile()
    cmd = _hermes_chat_command(
        message,
        session_key,
        model=hmodel,
        max_turns=hturns,
        profile=hprofile,
    )
    started = time.time()
    acquired_parallel = _HERMES_PARALLEL_SEM.acquire(timeout=max(30, int(timeout or 180) + 30))
    if not acquired_parallel:
        return {
            "ok": False,
            "error": f"Hermes parallel capacity full (max {_hermes_max_parallel()})",
            "handoff_status": "failed",
        }
    try:
        with _session_lock(session_key):
            try:
                proc = subprocess.run(
                    cmd,
                    text=True,
                    capture_output=True,
                    timeout=max(45, int(timeout or 180) + 30),
                    cwd=str(WORKSPACE),
                )
            except subprocess.TimeoutExpired:
                return {
                    "ok": False,
                    "error": f"Hermes handoff timed out after {timeout} seconds",
                    "handoff_status": "timed_out",
                    "session_key": session_key,
                    "model": hmodel,
                }
    finally:
        _HERMES_PARALLEL_SEM.release()
    duration_ms = int((time.time() - started) * 1000)
    if proc.returncode != 0:
        error_text = (proc.stderr or proc.stdout or "").strip()[-2000:]
        if any(marker in error_text.lower() for marker in ("missing access_token", "re-authenticate", "empty api key", "provider resolver")):
            return {"ok": False, "error": "Hermes handoff unavailable — auth token missing. Run 'hermes model' to re-authenticate.", "handoff_status": "failed"}
        return {"ok": False, "error": error_text or f"hermes exited {proc.returncode}", "handoff_status": "failed"}
    text = proc.stdout.strip()
    # Trim session-info trailer that Hermes -Q appends
    if "\n── Session:" in text:
        text = text[: text.rindex("\n── Session:")].strip()
    if "\n│ Session ID:" in text:
        text = text[: text.rindex("\n│ Session ID:")].strip()
    _append_tool_event(
        "hermes_handoff_done",
        model=hmodel,
        max_turns=hturns,
        duration_ms=duration_ms,
        session_key=session_key,
        transport="cli",
        text_preview=text[:300],
    )
    return {
        "ok": True,
        "text": text[:12000],
        "session_key": session_key,
        "model": hmodel,
        "transport": "cli",
    }


def _run_hermes_agent_via_api(
    message: str,
    *,
    session_key: str,
    timeout: int = 180,
    model: str | None = None,
    profile: str | None = None,
    allow_cli_fallback: bool = False,
) -> dict[str, Any]:
    """Voice handoff through the Hermes gateway API server (``/v1/responses``).

    Same contract as the CLI path: one turn, plain text back, per-session
    serialization and the global parallel cap still enforced locally so
    behaviour does not change with the transport. ``allow_cli_fallback`` is
    only honoured when the request never reached the server (see
    ``hermes_api_client.hermes_api_run``'s ``dispatched`` flag) — a request
    that was already dispatched is never silently re-run on another transport.
    """
    try:
        import hermes_api_client as hac
    except Exception as e:
        return {
            "ok": False,
            "error": f"Hermes API client unavailable: {type(e).__name__}: {e}",
            "handoff_status": "failed",
            "transport": "http",
        }

    hprofile = profile if profile is not None else hermes_api_profile_safe()
    scope = (session_key or "voice-telegram-hermes")[:256]
    started = time.time()
    acquired = _HERMES_PARALLEL_SEM.acquire(timeout=max(30, int(timeout or 180) + 30))
    if not acquired:
        return {
            "ok": False,
            "error": f"Hermes parallel capacity full (max {_hermes_max_parallel()})",
            "handoff_status": "failed",
            "transport": "http",
        }
    try:
        with _session_lock(session_key):
            result = hac.hermes_api_run(
                message,
                session_key=scope,
                timeout=int(timeout or 180),
                model=model,
            )
    finally:
        _HERMES_PARALLEL_SEM.release()

    duration_ms = int((time.time() - started) * 1000)

    if not result.get("ok") and allow_cli_fallback and not result.get("dispatched"):
        _append_tool_event(
            "hermes_api_fallback_cli",
            profile=hprofile,
            session_key=session_key,
            reason=str(result.get("error") or "")[:300],
        )
        return _run_hermes_agent(
            message,
            session_key,
            timeout=timeout,
            model=model,
            profile=profile,
            _transport="cli",
        )

    if not result.get("ok"):
        _append_tool_event(
            "hermes_api_done",
            ok=False,
            session_key=session_key,
            duration_ms=duration_ms,
            handoff_status=result.get("handoff_status"),
            error=str(result.get("error") or "")[:300],
        )
        return {
            "ok": False,
            "error": result.get("error") or "Hermes API handoff failed",
            "handoff_status": result.get("handoff_status") or "failed",
            "session_key": session_key,
            "model": model or "hermes-api-server",
            "transport": "http",
        }

    text = str(result.get("text") or "").strip()
    _append_tool_event(
        "hermes_handoff_done",
        model=result.get("model") or model or "hermes-api-server",
        duration_ms=duration_ms,
        session_key=session_key,
        transport="http",
        response_id=result.get("response_id"),
        text_preview=text[:300],
    )
    return {
        "ok": True,
        "text": text[:12000],
        "session_key": session_key,
        "model": result.get("model") or model or "hermes-api-server",
        "transport": "http",
        "response_id": result.get("response_id"),
        "usage": result.get("usage") or {},
    }


def hermes_api_profile_safe() -> str:
    """Hermes API profile name without importing the client in a hot path."""
    try:
        import hermes_api_client as hac

        return hac.hermes_api_profile()
    except Exception:
        return hermes_profile()


def _job_path(job_id: str) -> Path:
    return _HERMES_JOBS_DIR / f"{job_id}.json"


def _write_job_disk(job_id: str, job: dict[str, Any]) -> None:
    path = _job_path(job_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(job)
    payload["job_id"] = job_id
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def emit_job_callback_marker(job_id: str, job: dict[str, Any]) -> bool:
    """Queue post-hangup Telegram/voice callback for a finished Hermes voice job."""
    callback_req = job.get("callback_on_completion") or job.get("callback_requested")
    if not callback_req:
        return False
    lifecycle = str(job.get("lifecycle") or "").lower()
    status = str(job.get("status") or "").lower()
    # Only emit once job is terminal
    if lifecycle in {"active", "running"} or status in {"running", "queued", "pending"}:
        return False
    callback_dir = _HERMES_JOBS_DIR / ".callback_pending"
    callback_dir.mkdir(parents=True, exist_ok=True)
    callback_marker = callback_dir / f"{job_id}.json"
    if callback_marker.exists():
        return True
    summary_raw = str(job.get("text") or job.get("error") or "")
    # Strip Hermes -Q reasoning box (┌─ Reasoning ─...└─...┘); keep the answer.
    if "┌" in summary_raw:
        lines = summary_raw.split("\n")
        for i in range(len(lines) - 1, -1, -1):
            if lines[i].lstrip().startswith("└"):
                summary_raw = "\n".join(lines[i + 1:])
                break
        else:
            # Unclosed box: drop reasoning-looking paragraphs (doubled with the
            # boxed copy) and keep the answer paragraphs.
            kept = []
            for para in summary_raw.split("\n\n"):
                p = para.strip()
                if not p:
                    continue
                lowered = p.lower()
                if (
                    lowered.startswith(("the user ", "i need ", "i have ", "let me ", "the task "))
                    or "reasoning" in lowered[:40]
                ):
                    continue
                kept.append(p)
            summary_raw = "\n\n".join(kept)
    summary = summary_raw.strip()[:1500]
    payload = {
        "job_id": job_id,
        "topic": job.get("callback_topic") or job.get("label") or "Hermes task complete",
        "agent": job.get("agent") or DEFAULT_AGENT_KEY,
        "status": job.get("status") or lifecycle or "done",
        "summary": summary,
        "finished": job.get("finished") or time.time(),
        "callback_mode": job.get("callback_mode") or "both",
        # Caller chat id so the watcher notifies the right person.
        "chat_id": job.get("chat_id"),
    }
    try:
        tmp = callback_marker.with_suffix(callback_marker.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(callback_marker)
        _append_tool_event(
            "callback_marker_written",
            job_id=job_id,
            topic=str(payload["topic"])[:120],
            agent=payload["agent"],
            status=payload["status"],
        )
        return True
    except Exception:
        return False


def _read_job_disk(job_id: str) -> dict[str, Any] | None:
    path = _job_path(job_id)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except Exception:
        return None
    return None


def _lifecycle_for_status(status: str | None, existing: str | None = None) -> str:
    st = (status or "").lower()
    ex = (existing or "").lower()
    if st == "running":
        return "active"
    if st in {"done", "completed"}:
        return "completed"
    if st == "timed_out" or ex == "timed_out":
        return "timed_out"
    if st in {"error", "failed"}:
        return "terminated"
    if st == "cancelled":
        return "cancelled"
    if ex in {"active", "completed", "timed_out", "terminated", "paused"}:
        return ex
    return ex or "unknown"


def _refresh_job_from_disk(job_id: str) -> dict[str, Any] | None:
    """Merge disk job state into in-memory cache (detached workers write disk)."""
    global _LATEST_HERMES_JOB_ID
    disk = _read_job_disk(job_id)
    if not disk:
        with _HERMES_JOBS_LOCK:
            mem0 = _HERMES_JOBS.get(job_id)
            return dict(mem0) if mem0 else None
    disk = _reap_dead_worker(job_id, disk)
    mem = {k: v for k, v in disk.items() if k != "prompt"}
    with _HERMES_JOBS_LOCK:
        _HERMES_JOBS[job_id] = mem
        started = float(mem.get("started") or 0)
        if _LATEST_HERMES_JOB_ID:
            prev = _HERMES_JOBS.get(_LATEST_HERMES_JOB_ID) or {}
            if started >= float(prev.get("started") or 0):
                _LATEST_HERMES_JOB_ID = job_id
        else:
            _LATEST_HERMES_JOB_ID = job_id
    return dict(mem)


def _scan_job_ids_from_disk(limit: int = 50) -> list[str]:
    try:
        paths = sorted(
            _HERMES_JOBS_DIR.glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    except Exception:
        return []
    out: list[str] = []
    for p in paths:
        if p.name.endswith(".tmp") or p.suffix != ".json":
            continue
        out.append(p.stem)
        if len(out) >= limit:
            break
    return out


def _job_public_view(job_id: str, job: dict[str, Any]) -> dict[str, Any]:
    status = job.get("status") or "running"
    lifecycle = _lifecycle_for_status(str(status), str(job.get("lifecycle") or "") or None)
    agent = str(job.get("agent") or DEFAULT_AGENT_KEY)
    agents = _voice_hermes_agents()
    display = str((agents.get(agent) or {}).get("display") or agent)
    out: dict[str, Any] = {
        "ok": status in {"done", "completed"},
        "job_id": job_id,
        "status": status,
        "lifecycle": lifecycle,
        "after_hangup": ("continues_active" if lifecycle == "active" else lifecycle),
        "handoff_status": (
            "completed" if status in {"done", "completed"}
            else "running" if status == "running"
            else "cancelled" if status == "cancelled"
            else "failed"
        ),
        "elapsed": round((job.get("finished") or time.time()) - float(job.get("started") or time.time()), 1),
        "session_key": job.get("session_key"),
        "session": job.get("session_label") or _DEFAULT_SESSION_LABEL,
        "agent": agent,
        "agent_display": display,
        "model": job.get("model") or voice_hermes_model(),
        "label": job.get("label") or job.get("message_preview") or "",
        "detached": bool(job.get("detached", True)),
    }
    if job.get("reported"):
        out["reported"] = job["reported"]
    if job.get("retried_as"):
        out["retried_as"] = job["retried_as"]
    if job.get("text"):
        out["text"] = job["text"]
        out["ok"] = True
    if job.get("error"):
        out["error"] = job["error"]
        out["ok"] = False
    if status == "running" or lifecycle == "active":
        out["message"] = (
            f"{display} is still working — lifecycle=active. "
            "If the call ends, this task CONTINUES running "
            "(not paused, not cancelled). Results stay on disk; use hermes_check later "
            "or wait for chat/follow-up. You can start another task on a different "
            "session name or agent in parallel."
        )
    elif lifecycle == "completed":
        out["message"] = f"{display} finished successfully (lifecycle=completed)."
    elif lifecycle == "timed_out":
        out["message"] = f"{display} timed out (lifecycle=timed_out). Task stopped."
    elif lifecycle == "terminated":
        out["message"] = f"{display} failed (lifecycle=terminated). Task stopped."
    return out


def hangup_job_snapshot() -> dict[str, Any]:
    """Snapshot of Hermes jobs at call end — used by bridge + post-call prompts.

    Contract:
    - Handed-off tasks with lifecycle=active CONTINUE after hangup.
    - They are never paused by hangup.
    - Completed/failed jobs are already terminal.
    """
    for jid in _scan_job_ids_from_disk(80):
        _refresh_job_from_disk(jid)
    with _HERMES_JOBS_LOCK:
        items = sorted(
            _HERMES_JOBS.items(),
            key=lambda kv: float(kv[1].get("started") or 0),
            reverse=True,
        )
    active: list[dict[str, Any]] = []
    completed: list[dict[str, Any]] = []
    terminated: list[dict[str, Any]] = []
    for jid, job in items[:30]:
        view = _job_public_view(jid, dict(job))
        life = view.get("lifecycle")
        brief = {
            "job_id": jid,
            "lifecycle": life,
            "status": view.get("status"),
            "agent": view.get("agent"),
            "session": view.get("session"),
            "label": view.get("label"),
            "after_hangup": view.get("after_hangup"),
        }
        if life == "active":
            active.append(brief)
        elif life == "completed":
            completed.append(brief)
        else:
            terminated.append(brief)

    spoken = (
        "Hangup contract: handed-off Hermes tasks are not cancelled by hangup. "
        f"{len(active)} still ACTIVE and keep running after the call ends; "
        f"{len(completed)} completed; {len(terminated)} stopped/failed. "
        "They are not paused."
    )
    if active:
        labels = ", ".join(
            f"{a.get('label') or a.get('job_id')} ({a.get('agent')})" for a in active[:5]
        )
        spoken += f" Still active: {labels}."

    return {
        "ok": True,
        "contract": "handoff_continues_after_hangup",
        "active_count": len(active),
        "completed_count": len(completed),
        "terminated_count": len(terminated),
        "active": active,
        "completed": completed[:10],
        "terminated": terminated[:10],
        "spoken_summary": spoken,
        "message": spoken,
    }


def _run_remote_hermes_profile(
    agent_key: str,
    message: str,
    timeout: int = 180,
) -> dict[str, Any]:
    """Run a one-shot Hermes task on a remote host profile via SSH (not docker)."""
    agents = _voice_hermes_agents()
    cfg = agents.get(agent_key)
    if not cfg or cfg.get("kind") != "ssh_profile":
        return {
            "ok": False,
            "error": f"agent {agent_key!r} is not a remote ssh_profile Hermes target",
            "handoff_status": "failed",
            "agent": agent_key,
        }
    host = str(cfg.get("host") or "").strip()
    user = str(cfg.get("user") or "root").strip()
    port = str(int(cfg.get("port") or 22))
    hermes_bin = str(cfg.get("hermes_bin") or "hermes").strip()
    profile = str(cfg.get("hermes_profile") or agent_key).strip()
    display = str(cfg.get("display") or agent_key)
    identity_file = str(cfg.get("identity_file") or "").strip()
    if not host or not profile:
        return {
            "ok": False,
            "error": f"agent {agent_key} missing host/hermes_profile",
            "handoff_status": "failed",
            "agent": agent_key,
        }

    prompt = message.strip()[:7000]
    # Prefer a quiet one-shot chat over an interactive session.
    remote_cmd = (
        f"export PATH=/Users/hcserver/.local/bin:/usr/local/bin:/usr/bin:$PATH; "
        f"{shlex.quote(hermes_bin)} -p {shlex.quote(profile)} "
        f"chat -q {shlex.quote(prompt)} -Q"
    )
    ssh_cmd = [
        "ssh",
        "-F", "/dev/null",
        "-p", port,
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=15",
        "-o", "StrictHostKeyChecking=accept-new",
    ]
    if identity_file:
        ssh_cmd.extend(["-i", identity_file, "-o", "IdentitiesOnly=yes"])
    ssh_cmd.extend([f"{user}@{host}", remote_cmd])
    started = time.time()
    acquired_parallel = _HERMES_PARALLEL_SEM.acquire(timeout=max(30, int(timeout or 180) + 30))
    if not acquired_parallel:
        return {
            "ok": False,
            "error": f"Hermes parallel capacity full (max {_hermes_max_parallel()})",
            "handoff_status": "failed",
            "agent": agent_key,
        }
    try:
        try:
            proc = subprocess.run(
                ssh_cmd,
                text=True,
                capture_output=True,
                timeout=max(45, int(timeout or 180) + 45),
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "error": f"{display} timed out after {timeout} seconds (ssh profile)",
                "handoff_status": "timed_out",
                "agent": agent_key,
                "model": "remote-profile",
            }
    finally:
        _HERMES_PARALLEL_SEM.release()

    duration_ms = int((time.time() - started) * 1000)
    raw_out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    text = (proc.stdout or "").strip()
    # Strip TUI chrome / session footers if present
    for marker in ("\n── Session:", "\n│ Session ID:", "\nsession_id:"):
        if marker in text:
            # keep line after session_id footer when present as trailing answer
            if marker == "\nsession_id:":
                # answer often after session_id line
                parts = text.split("\nsession_id:")
                head, tail = parts[0], parts[-1]
                # prefer last non-empty line of full output as answer if head is chrome
                lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
                # drop box-drawing reasoning blocks
                cleaned = []
                skip = False
                for ln in text.splitlines():
                    if "┌─" in ln or "Reasoning" in ln and "──" in ln:
                        skip = True
                        continue
                    if skip and (ln.startswith("└") or "──" in ln and ln.strip().startswith("└")):
                        skip = False
                        continue
                    if skip:
                        continue
                    if ln.strip().startswith("session_id:"):
                        continue
                    cleaned.append(ln)
                text = "\n".join(cleaned).strip() or (lines[-1] if lines else text)
            else:
                text = text[: text.rindex(marker)].strip()
    # Prefer exact final line if still noisy
    if "RENU_" in text or len(text) > 20:
        pass
    if proc.returncode != 0 and not text:
        err = raw_out.strip()[-2000:]
        _append_tool_event(
            "hermes_remote_error",
            agent=agent_key,
            host=host,
            profile=profile,
            duration_ms=duration_ms,
            error=err[:400],
        )
        return {
            "ok": False,
            "error": err or f"remote hermes exited {proc.returncode}",
            "handoff_status": "failed",
            "agent": agent_key,
            "model": "remote-profile",
        }

    _append_tool_event(
        "hermes_remote_done",
        agent=agent_key,
        host=host,
        profile=profile,
        duration_ms=duration_ms,
        text_preview=text[:300],
    )
    return {
        "ok": True,
        "text": text[:12000],
        "agent": agent_key,
        "agent_display": display,
        "model": "remote-profile",
        "host": host,
        "hermes_profile": profile,
    }


def _run_remote_hermes_docker(
    agent_key: str,
    message: str,
    timeout: int = 180,
) -> dict[str, Any]:
    """Run a one-shot Hermes task inside an SG Docker person-agent container via SSH."""
    agents = _voice_hermes_agents()
    cfg = agents.get(agent_key)
    if not cfg or cfg.get("kind") != "ssh_docker":
        return {
            "ok": False,
            "error": f"agent {agent_key!r} is not a remote docker Hermes target",
            "handoff_status": "failed",
            "agent": agent_key,
        }
    host = str(cfg.get("host") or "").strip()
    user = str(cfg.get("user") or "root").strip()
    port = str(int(cfg.get("port") or 22))
    container = str(cfg.get("container") or "").strip()
    hermes_bin = str(cfg.get("hermes_bin") or "/opt/hermes/bin/hermes").strip()
    display = str(cfg.get("display") or agent_key)
    if not host or not container:
        return {
            "ok": False,
            "error": f"agent {agent_key} missing host/container",
            "handoff_status": "failed",
            "agent": agent_key,
        }

    # Keep prompt bounded for ARG_MAX / voice latency.
    prompt = message.strip()[:7000]
    remote_cmd = (
        f"docker exec {shlex.quote(container)} "
        f"{shlex.quote(hermes_bin)} -z {shlex.quote(prompt)} --yolo"
    )
    ssh_cmd = [
        "ssh",
        "-F", "/dev/null",
        "-p", port,
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=12",
        "-o", "StrictHostKeyChecking=accept-new",
        f"{user}@{host}",
        remote_cmd,
    ]
    started = time.time()
    acquired_parallel = _HERMES_PARALLEL_SEM.acquire(timeout=max(30, int(timeout or 180) + 30))
    if not acquired_parallel:
        return {
            "ok": False,
            "error": f"Hermes parallel capacity full (max {_hermes_max_parallel()})",
            "handoff_status": "failed",
            "agent": agent_key,
        }
    try:
        try:
            proc = subprocess.run(
                ssh_cmd,
                text=True,
                capture_output=True,
                timeout=max(45, int(timeout or 180) + 30),
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "error": f"{display} timed out after {timeout} seconds (ssh docker)",
                "handoff_status": "timed_out",
                "agent": agent_key,
                "model": "remote-container",
            }
    finally:
        _HERMES_PARALLEL_SEM.release()

    duration_ms = int((time.time() - started) * 1000)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()[-2000:]
        _append_tool_event(
            "hermes_remote_error",
            agent=agent_key,
            container=container,
            host=host,
            duration_ms=duration_ms,
            error=err[:400],
        )
        return {
            "ok": False,
            "error": err or f"remote hermes exited {proc.returncode}",
            "handoff_status": "failed",
            "agent": agent_key,
            "model": "remote-container",
        }

    text = (proc.stdout or "").strip()
    if "\n── Session:" in text:
        text = text[: text.rindex("\n── Session:")].strip()
    if "\n│ Session ID:" in text:
        text = text[: text.rindex("\n│ Session ID:")].strip()
    _append_tool_event(
        "hermes_remote_done",
        agent=agent_key,
        container=container,
        host=host,
        duration_ms=duration_ms,
        text_preview=text[:300],
    )
    return {
        "ok": True,
        "text": text[:12000],
        "agent": agent_key,
        "agent_display": display,
        "model": "remote-container",
        "host": host,
        "container": container,
    }


def _execute_hermes_job_body(
    message: str,
    session_key: str,
    timeout: int,
    agent: str = DEFAULT_AGENT_KEY,
    job_id: str | None = None,
) -> dict[str, Any]:
    """Run one Hermes voice job (local or remote). Used by detached worker + tests."""
    agent_key = normalize_voice_agent(agent)
    agents = _voice_hermes_agents()
    cfg = agents.get(agent_key)
    if cfg and cfg.get("kind") == "claude_code":
        result = _run_claude_code(message, session_key, timeout, cfg, job_id=job_id)
        result["agent"] = agent_key
    elif cfg and cfg.get("kind") == "ssh_docker":
        result = _run_remote_hermes_docker(agent_key, message, timeout=timeout)
    elif cfg and cfg.get("kind") == "ssh_profile":
        result = _run_remote_hermes_profile(agent_key, message, timeout=timeout)
    elif cfg and cfg.get("kind") in {"local", "local_profile"}:
        hprofile = str(cfg.get("hermes_profile") or hermes_profile())
        result = _run_hermes_agent(
            message,
            session_key=session_key,
            timeout=timeout,
            model=voice_hermes_model(),
            profile=hprofile,
        )
        result["agent"] = agent_key
        result["hermes_profile"] = hprofile
    elif agent_key == DEFAULT_AGENT_KEY:
        result = _run_hermes_agent(
            message,
            session_key=session_key,
            timeout=timeout,
            model=voice_hermes_model(),
            profile=hermes_profile(),
        )
        result["agent"] = DEFAULT_AGENT_KEY
    else:
        known = ", ".join(sorted(agents.keys()))
        result = {
            "ok": False,
            "error": f"unknown agent {agent!r}; available: {known}",
            "handoff_status": "failed",
            "agent": agent_key,
        }
    return result


def _execute_hermes_job(
    job_id: str,
    message: str,
    session_key: str,
    timeout: int,
    agent: str = DEFAULT_AGENT_KEY,
) -> None:
    """In-process fallback executor (legacy threads). Prefer detached worker."""
    result = _execute_hermes_job_body(message, session_key, timeout, agent=agent, job_id=job_id)
    agent_key = str(result.get("agent") or normalize_voice_agent(agent))
    with _HERMES_JOBS_LOCK:
        job = _HERMES_JOBS.get(job_id)
        if not job:
            job = {}
            _HERMES_JOBS[job_id] = job
        job["finished"] = time.time()
        job["agent"] = agent_key
        job["model"] = result.get("model") or voice_hermes_model()
        if result.get("ok"):
            job["status"] = "done"
            job["lifecycle"] = "completed"
            job["text"] = str(result.get("text") or "")[:12000]
            job["error"] = None
        else:
            err = str(result.get("error") or "Hermes failed")[:3000]
            job["status"] = "error"
            job["lifecycle"] = (
                "timed_out"
                if "timed out" in err.lower() or result.get("handoff_status") == "timed_out"
                else "terminated"
            )
            job["error"] = err
            job["text"] = str(result.get("text") or "")[:4000] or None
        _write_job_disk(job_id, job)
        emit_job_callback_marker(job_id, job)


def _memory_capped(cmd: list[str], job_id: str) -> list[str]:
    """Run a task in its own systemd scope with a memory cap.

    A heavy task (e.g. an image model) is then killed alone when it exceeds
    CHITRAGUPTA_TASK_MEMORY_MAX, instead of triggering the global OOM killer,
    which took down VS Code and the bridge with it. Empty/0 disables.
    """
    limit = _env_str("CHITRAGUPTA_TASK_MEMORY_MAX", "4G")
    runner = shutil.which("systemd-run")
    if not limit or limit == "0" or not runner:
        return cmd
    swap = _env_str("CHITRAGUPTA_TASK_SWAP_MAX", "512M") or "512M"
    return [
        runner, "--user", "--scope", "--quiet", "--collect",
        f"--unit=chitragupta-{job_id}",
        "-p", f"MemoryMax={limit}", "-p", f"MemorySwapMax={swap}",
        # Lower priority than HRM's apps and the call; no cap when the machine is idle.
        "-p", f"CPUWeight={_env_str('CHITRAGUPTA_TASK_CPU_WEIGHT', '50') or '50'}",
        "-p", "IOWeight=50",
        *cmd,
    ]


def _worker_alive(pid: int) -> bool:
    """True if ``pid`` is a live (non-zombie) task worker."""
    try:
        cmdline = Path(f"/proc/{int(pid)}/cmdline").read_bytes()
    except Exception:
        return False
    return b"agent_job_worker" in cmdline  # empty for zombies; guards pid reuse


def _memory_limit_text() -> str:
    limit = _env_str("CHITRAGUPTA_TASK_MEMORY_MAX", "4G")
    return f"the {limit} memory limit" if limit and limit != "0" else "the computer's memory"


def _reap_dead_worker(job_id: str, job: dict[str, Any]) -> dict[str, Any]:
    """A 'running' job whose worker is gone was killed (almost always out of memory).

    Chitragupta tasks are retried automatically (CHITRAGUPTA_OOM_RETRIES, default 1)
    from the same Claude session with the crash in context; otherwise the job is
    marked failed. A per-job lock makes sure only one caller acts on it.
    """
    if job.get("status") != "running" or not job.get("worker_pid") or not job.get("detached", True):
        return job
    if time.time() - float(job.get("started") or 0) < 5 or _worker_alive(int(job["worker_pid"])):
        return job
    import fcntl

    _HERMES_JOBS_DIR.mkdir(parents=True, exist_ok=True)
    with open(_HERMES_JOBS_DIR / f"{job_id}.reap.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fresh = _read_job_disk(job_id) or job  # finished, or reaped by someone else, just now?
        if fresh.get("status") != "running":
            return fresh
        retry = _retry_after_crash(job_id, fresh)
        if retry:
            fresh.update({
                "status": "error",
                "lifecycle": "retried",
                "finished": time.time(),
                "error": f"crashed (out of memory: exceeded {_memory_limit_text()}); retried as {retry}",
                "retried_as": retry,
                "reported": {"how": "retried", "at": time.time()},
            })
        else:
            tries = int(fresh.get("oom_retries") or 0)
            fresh.update({
                "status": "error",
                "lifecycle": "terminated",
                "finished": time.time(),
                "error": (
                    f"The task stopped unexpectedly - most likely it ran out of memory "
                    f"(exceeded {_memory_limit_text()})"
                    + (f", even after {tries} retr{'y' if tries == 1 else 'ies'} with a lighter approach" if tries else "")
                    + ". Try a smaller input or a simpler request."
                ),
            })
        _write_job_disk(job_id, fresh)
    _progress_write(job_id, kind="end", text="crashed: out of memory" + (f"; retrying as {retry}" if retry else ""))
    _append_tool_event("task_worker_died", job_id=job_id, retried_as=retry)
    return fresh


def _retry_after_crash(job_id: str, job: dict[str, Any]) -> str | None:
    """Restart a crashed Chitragupta task from its own session, with the crash in context."""
    agent_cfg = _voice_hermes_agents().get(str(job.get("agent") or "")) or {}
    try:
        max_retries = int(_env_str("CHITRAGUPTA_OOM_RETRIES", "1") or "1")
    except ValueError:
        max_retries = 1
    tries = int(job.get("oom_retries") or 0)
    if agent_cfg.get("kind") != "claude_code" or tries >= max_retries or not job.get("prompt"):
        return None
    steps, recent = _read_progress(job_id, tail=10)
    trail = "; ".join(
        (f"{e.get('name')}: {e.get('text')}" if e.get("kind") == "tool" else str(e.get("text")))
        for e in recent if e.get("kind") in {"tool", "note", "memory_hit"}
    )[-1500:]
    session_id = _task_session_id(job_id)
    if session_id and job.get("session_key"):
        _claude_sessions_save(str(job["session_key"]), session_id)  # continue from its progress
    crash_note = (
        f"\n\nPREVIOUS ATTEMPT CRASHED: the whole task was killed for exceeding "
        f"{_memory_limit_text()}. Its last steps before the crash were: {trail or 'unknown'}. "
        "Do NOT repeat whatever used that much memory. Retry with a clearly lighter approach: "
        "smaller or downscaled inputs, a lighter model or library, fewer threads, process one "
        "item at a time, stream instead of loading everything. "
        + ("You already worked on this task in this session; keep what is done and continue. "
           if session_id else "")
        + "Mention briefly in your final answer that the first attempt ran out of memory."
    )
    new_id = uuid.uuid4().hex[:12]
    payload = {
        k: v for k, v in job.items()
        if k not in {"job_id", "job_path", "worker_pid", "worker_started", "finished", "text",
                     "error", "reported", "retried_as", "status", "lifecycle"}
    }
    payload.update({
        "status": "running",
        "lifecycle": "active",
        "started": time.time(),
        "prompt": str(job["prompt"]) + crash_note,
        "label": f"{str(job.get('label') or 'task')[:100]} (retry)",
        "oom_retries": tries + 1,
        "retry_of": job_id,
    })
    spawn = _spawn_detached_hermes_job(new_id, payload)
    if not spawn.get("ok"):
        return None
    _progress_write(new_id, kind="note", text="Retrying after the previous attempt ran out of memory.")
    return new_id


def _spawn_detached_hermes_job(job_id: str, job_payload: dict[str, Any]) -> dict[str, Any]:
    """Start hermes_voice_job_worker in a new session so hangup cannot kill it."""
    _HERMES_JOBS_DIR.mkdir(parents=True, exist_ok=True)
    job_path = _job_path(job_id)
    payload = dict(job_payload)
    payload["job_id"] = job_id
    payload["status"] = "running"
    payload["lifecycle"] = "active"
    payload["detached"] = True
    payload["job_path"] = str(job_path)
    _write_job_disk(job_id, payload)
    with _HERMES_JOBS_LOCK:
        _HERMES_JOBS[job_id] = {k: v for k, v in payload.items() if k != "prompt"}

    if not _HERMES_JOB_WORKER.is_file():
        return {"ok": False, "error": f"worker missing: {_HERMES_JOB_WORKER}"}

    log_path = _HERMES_JOBS_DIR / f"{job_id}.log"
    try:
        log_f = log_path.open("ab")
    except Exception:
        log_f = subprocess.DEVNULL

    cmd = _memory_capped([sys.executable, str(_HERMES_JOB_WORKER), str(job_path)], job_id)
    try:
        proc = subprocess.Popen(
            cmd,
            # WORKSPACE (~/.openclaw/workspace) may not exist without OpenClaw.
            cwd=str(WORKSPACE if WORKSPACE.is_dir() else _TGCALL_DIR),
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    except Exception as e:
        payload["status"] = "error"
        payload["lifecycle"] = "terminated"
        payload["error"] = f"failed to spawn detached worker: {e}"
        payload["finished"] = time.time()
        _write_job_disk(job_id, payload)
        with _HERMES_JOBS_LOCK:
            _HERMES_JOBS[job_id] = {k: v for k, v in payload.items() if k != "prompt"}
        return {"ok": False, "error": payload["error"]}

    payload["worker_pid"] = proc.pid
    _write_job_disk(job_id, payload)
    with _HERMES_JOBS_LOCK:
        _HERMES_JOBS[job_id]["worker_pid"] = proc.pid
    return {"ok": True, "pid": proc.pid, "job_path": str(job_path)}


def _call_transcript_tail(path: str | None) -> str:
    """Last part of the live call transcript (bridge transcript.jsonl), as text."""
    if not path:
        return ""
    try:
        limit = int(_env_str("VOICE_HANDOFF_TRANSCRIPT_CHARS", "6000") or "6000")
    except ValueError:
        limit = 6000
    if limit <= 0:
        return ""
    lines: list[str] = []
    try:
        for raw in Path(path).read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(raw)
            except Exception:
                continue
            text = str(item.get("text") or "").strip()
            if text:
                lines.append(f"{str(item.get('role') or 'unknown').upper()}: {text}")
    except Exception:
        return ""
    out = "\n".join(lines)
    return out[-limit:]


def hermes_send(
    message: str,
    new_session: bool = False,
    session: str | None = None,
    parallel: bool = False,
    context: str | None = None,
    timeout_seconds: int | None = None,
    label: str | None = None,
    agent: str | None = None,
    callback_on_completion: bool = True,
    callback_topic: str | None = None,
) -> dict[str, Any]:
    """Start a Hermes task for the live Telegram voice call (async detached job).

    Hangup contract: once accepted, the job stays ACTIVE after the call ends.
    Hangup does not pause or cancel it. Poll with hermes_check / hermes_list_jobs.
    """
    global _LATEST_HERMES_JOB_ID
    message = (message or "").strip()
    if len(message) < 2:
        return {"ok": False, "error": "message is required", "handoff_status": "failed"}

    try:
        from voice_caller_policy import (
            agent_allowed_for_policy,
            default_agent_for_policy,
            get_active_caller_policy,
        )
        caller_policy = get_active_caller_policy()
    except Exception:
        caller_policy = None
        agent_allowed_for_policy = None  # type: ignore
        default_agent_for_policy = None  # type: ignore

    agents = _voice_hermes_agents()
    if not (agent or "").strip() and default_agent_for_policy is not None:
        agent = default_agent_for_policy(caller_policy)
    agent_key = normalize_voice_agent(agent)
    if agent_key not in agents:
        return {
            "ok": False,
            "error": f"unknown agent {agent!r}; available: {', '.join(sorted(agents.keys()))}",
            "handoff_status": "failed",
        }

    if agent_allowed_for_policy is not None and not agent_allowed_for_policy(agent_key, caller_policy):
        allowed = (
            "all agents"
            if caller_policy and caller_policy.get("allowed_agents") is None
            else ", ".join(str(a) for a in (caller_policy or {}).get("allowed_agents") or [])
        )
        caller_name = (caller_policy or {}).get("display") or "this caller"
        _append_tool_event(
            "hermes_send_denied",
            agent=agent_key,
            caller=(caller_policy or {}).get("name"),
            chat_id=(caller_policy or {}).get("chat_id"),
        )
        return {
            "ok": False,
            "error": (
                f"Agent '{agent_key}' is not allowed for {caller_name}. "
                f"Allowed: {allowed or 'none'}."
            ),
            "handoff_status": "failed",
            "agent": agent_key,
            "denied": True,
        }

    agent_cfg = agents[agent_key]
    agent_display = str(agent_cfg.get("display") or agent_key)

    if new_session and not session:
        session_label = f"job-{uuid.uuid4().hex[:8]}"
    elif parallel and not session:
        session_label = f"p-{uuid.uuid4().hex[:8]}"
    else:
        session_label = _slug_session_label(session)

    if agent_key != DEFAULT_AGENT_KEY:
        session_key = f"voice-{agent_key}-{session_label}"
    else:
        session_key = _session_key_for_label(session_label)
        if session_label == _DEFAULT_SESSION_LABEL:
            _save_hermes_session_key(session_key, label=session_label)

    task_label = (label or message[:80]).strip()
    if agent_cfg.get("kind") == "claude_code":
        identity = f"{agent_display}, an agent set up by HRM"
        model = "claude-code"
    elif agent_cfg.get("kind") in {"local", "local_profile"} or agent_key == DEFAULT_AGENT_KEY:
        identity = f"{agent_display} (Mini Hermes profile)"
        model = voice_hermes_model()
    elif agent_cfg.get("kind") == "ssh_profile":
        identity = f"{agent_display} (remote Hermes profile)"
        model = "remote-profile"
    else:
        identity = f"{agent_display} (company Hermes on SG VPS)"
        model = "remote-container"
    caller_name = ""
    pol: dict = {}
    try:
        from voice_caller_policy import get_active_caller_policy
        pol = get_active_caller_policy() or {}
        caller_name = str(pol.get("display") or pol.get("name") or "")
    except Exception:
        pass
    transcript = _call_transcript_tail(pol.get("transcript_path"))
    caller_info = ""
    if agent_cfg.get("kind") == "claude_code" and pol.get("chat_id"):
        cid = int(pol["chat_id"])
        import chitragupta_store as _cs

        caller_info = (
            f"Telegram messages to this caller must follow their message style: "
            f"{_cs.message_style(cid)} (unless this task asks for a particular format).\n"
            f"Caller chat_id: {cid}. Their folder: people/{cid}/ (chat.jsonl, files/, "
            f"calls.jsonl, calls/). To message them, write a JSON file into outbox/ with "
            f"chat_id {cid} (see CLAUDE.md). The current call is still in progress; its live "
            f"transcript is: {pol.get('transcript_path')}; camera/screen snapshots from this "
            f"call (if any) are in the frames/ folder next to it.\n"
        )
    prompt = (
        f"Telegram private-call voice handoff from {caller_name or 'caller'}. You are {identity}.\n"
        "Handle the task with your normal tools. Return a concise voice-ready answer first.\n"
        f"Voice session label: {session_label}\n"
        f"Agent: {agent_key}\n"
        f"Call context: {(context or '').strip()[:2000]}\n"
        + caller_info
        + (f"Call transcript so far (most recent last):\n{transcript}\n" if transcript else "")
        + f"Task: {message[:5000]}"
    )
    timeout = max(60, min(int(timeout_seconds or VOICE_HERMES_TIMEOUT), 900))
    job_id = uuid.uuid4().hex[:12]
    started = time.time()
    job_payload = {
        "status": "running",
        "lifecycle": "active",
        "started": started,
        "finished": None,
        "text": None,
        "error": None,
        "session_key": session_key,
        "session_label": session_label,
        "message_preview": message[:220],
        "label": task_label[:120],
        "model": model,
        "agent": agent_key,
        "timeout": timeout,
        "prompt": prompt,
        "detached": True,
        "after_hangup": "continues_active",
        "callback_on_completion": bool(callback_on_completion),
        "callback_requested": bool(callback_on_completion),
        "callback_topic": (callback_topic or task_label)[:200],
        # Caller chat id so post-hangup callbacks reach the caller, not just the owner.
        "chat_id": int(pol["chat_id"]) if pol.get("chat_id") else None,
        # The bridge's result courier guarantees the caller hears/reads the result.
        "report_to_caller": bool(pol.get("chat_id")),
    }
    with _HERMES_JOBS_LOCK:
        _LATEST_HERMES_JOB_ID = job_id

    spawn = _spawn_detached_hermes_job(job_id, job_payload)
    if not spawn.get("ok"):
        with _HERMES_JOBS_LOCK:
            _HERMES_JOBS[job_id] = {k: v for k, v in job_payload.items() if k != "prompt"}
            _HERMES_JOBS[job_id]["detached"] = False
            _HERMES_JOBS[job_id]["lifecycle"] = "active"
        thread = _threading.Thread(
            target=_execute_hermes_job,
            args=(job_id, prompt, session_key, timeout, agent_key),
            daemon=True,
            name=f"hermes-voice-{agent_key}-{session_label}-{job_id}",
        )
        thread.start()
        _append_tool_event(
            "hermes_send_thread_fallback",
            job_id=job_id,
            error=spawn.get("error"),
        )
    else:
        _append_tool_event(
            "hermes_send_start",
            job_id=job_id,
            session_key=session_key,
            session=session_label,
            agent=agent_key,
            new_session=bool(new_session),
            parallel=bool(parallel) or session_label != _DEFAULT_SESSION_LABEL,
            model=model,
            message_preview=message[:220],
            detached=True,
            worker_pid=spawn.get("pid"),
        )

    soft_wait = _hermes_soft_wait_seconds()
    deadline = time.time() + soft_wait
    while time.time() < deadline:
        job = _refresh_job_from_disk(job_id) or {}
        if job.get("status") and job["status"] != "running":
            view = _job_public_view(job_id, job)
            _append_tool_event(
                "hermes_send_done_fast",
                job_id=job_id,
                status=view.get("status"),
                lifecycle=view.get("lifecycle"),
                agent=agent_key,
            )
            return view
        time.sleep(0.4)

    job = _refresh_job_from_disk(job_id) or {
        "status": "running",
        "started": started,
        "lifecycle": "active",
        "agent": agent_key,
        "session_label": session_label,
        "label": task_label[:120],
        "model": model,
        "detached": True,
    }
    view = _job_public_view(job_id, job)
    view["ok"] = True
    view["message"] = (
        f"Job started on {agent_display} session '{session_label}' (agent={agent_key}). "
        "lifecycle=active; hangup will NOT cancel this task — it continues running. "
        + str(view.get("message") or "")
    )
    return view


def hermes_check(job_id: str | None = None, session: str | None = None) -> dict[str, Any]:
    """Poll a Hermes voice job. Prefer job_id; else latest for session; else latest overall."""
    global _LATEST_HERMES_JOB_ID
    for jid_scan in _scan_job_ids_from_disk(40):
        _refresh_job_from_disk(jid_scan)

    with _HERMES_JOBS_LOCK:
        jid = (job_id or "").strip()
        if not jid and session:
            label = _slug_session_label(session)
            candidates = [
                (jid2, job)
                for jid2, job in _HERMES_JOBS.items()
                if job.get("session_label") == label
            ]
            if not candidates:
                return {
                    "ok": False,
                    "error": f"no jobs for session {label}",
                    "handoff_status": "failed",
                }
            running = [c for c in candidates if c[1].get("status") == "running"]
            pick = max(running or candidates, key=lambda c: float(c[1].get("started") or 0))
            jid = pick[0]
        jid = jid or _LATEST_HERMES_JOB_ID
        if not jid:
            return {"ok": False, "error": "no Hermes jobs yet", "handoff_status": "failed"}

    job = _refresh_job_from_disk(jid)
    if not job:
        return {"ok": False, "error": f"unknown job_id {jid}", "handoff_status": "failed"}
    return _job_public_view(jid, dict(job))


def hermes_list_jobs(status: str | None = None, limit: int = 10) -> dict[str, Any]:
    """List recent Hermes voice jobs across all sessions (for multi-task awareness)."""
    for jid in _scan_job_ids_from_disk(max(30, int(limit or 10) * 3)):
        _refresh_job_from_disk(jid)
    want = (status or "").strip().lower() or None
    lim = max(1, min(int(limit or 10), 30))
    with _HERMES_JOBS_LOCK:
        items = sorted(
            _HERMES_JOBS.items(),
            key=lambda kv: float(kv[1].get("started") or 0),
            reverse=True,
        )
    jobs = []
    for jid, job in items:
        if want:
            st = str(job.get("status") or "").lower()
            life = str(job.get("lifecycle") or "").lower()
            if want not in {st, life, str(job.get("after_hangup") or "").lower()}:
                if not (want == "active" and st == "running"):
                    continue
        jobs.append(_job_public_view(jid, dict(job)))
        if len(jobs) >= lim:
            break
    running = sum(1 for j in jobs if j.get("status") == "running" or j.get("lifecycle") == "active")
    sessions = sorted({str(j.get("session") or "main") for j in jobs})
    return {
        "ok": True,
        "count": len(jobs),
        "running": running,
        "active_count": running,
        "sessions": sessions,
        "model": voice_hermes_model(),
        "max_parallel": _hermes_max_parallel(),
        "hangup_contract": "active_jobs_continue_after_hangup",
        "jobs": jobs,
    }


def hermes_list_sessions() -> dict[str, Any]:
    """Summarize active Hermes voice sessions and their latest job."""
    for jid in _scan_job_ids_from_disk(40):
        _refresh_job_from_disk(jid)
    with _HERMES_JOBS_LOCK:
        by_label: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        for jid, job in _HERMES_JOBS.items():
            label = str(job.get("session_label") or _DEFAULT_SESSION_LABEL)
            by_label.setdefault(label, []).append((jid, job))

    sessions = []
    for label, items in sorted(by_label.items()):
        items_sorted = sorted(items, key=lambda c: float(c[1].get("started") or 0), reverse=True)
        latest_id, latest = items_sorted[0]
        running_n = sum(1 for _, j in items if j.get("status") == "running" or j.get("lifecycle") == "active")
        sessions.append({
            "session": label,
            "session_key": latest.get("session_key"),
            "agent": latest.get("agent") or DEFAULT_AGENT_KEY,
            "jobs_total": len(items),
            "jobs_running": running_n,
            "latest_job_id": latest_id,
            "latest_status": latest.get("status"),
            "latest_lifecycle": _lifecycle_for_status(
                str(latest.get("status") or ""),
                str(latest.get("lifecycle") or "") or None,
            ),
            "latest_label": latest.get("label") or latest.get("message_preview") or "",
            "model": latest.get("model") or voice_hermes_model(),
            "after_hangup": "continues_active" if running_n else "n/a",
        })
    return {
        "ok": True,
        "model": voice_hermes_model(),
        "agents": sorted(_voice_hermes_agents().keys()),
        "max_parallel": _hermes_max_parallel(),
        "hangup_contract": "active_jobs_continue_after_hangup",
        "sessions": sessions,
    }


def list_running_hermes_jobs() -> list[str]:
    """Internal helper for the Realtime provider's proactive announce loop."""
    for jid in _scan_job_ids_from_disk(40):
        _refresh_job_from_disk(jid)
    with _HERMES_JOBS_LOCK:
        return [
            jid
            for jid, job in _HERMES_JOBS.items()
            if job.get("status") == "running" or job.get("lifecycle") == "active"
        ]


def _run_openclaw_agent(
    message: str,
    session_key: str,
    timeout: int = 180,
    deliver: bool = False,
    reply_channel: str | None = None,
    reply_to: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    # This value is an OpenClaw session *key* such as
    # agent:main:telegram:direct:<chat-id>. Passing it via --session-id fails
    # with "Invalid session ID", which used to break live-call notifications.
    cmd = [
        "openclaw", "agent",
        "--agent", os.environ.get("VOICE_OPENCLAW_AGENT_ID", "main"),
        "--session-key", session_key,
        "--message", message,
        "--json",
        "--timeout", str(max(30, min(int(timeout or 180), 900))),
    ]
    if os.environ.get("VOICE_OPENCLAW_USE_LOCAL", "1").lower() not in {"0", "false", "no"}:
        cmd.insert(2, "--local")
    if model:
        cmd.extend(["--model", model])
    if deliver:
        cmd.append("--deliver")
        if reply_channel:
            cmd.extend(["--reply-channel", reply_channel])
        if reply_to:
            cmd.extend(["--reply-to", reply_to])
    proc = subprocess.run(cmd, text=True, capture_output=True, timeout=max(45, int(timeout or 180) + 30))
    if proc.returncode != 0:
        return {"ok": False, "error": (proc.stderr or proc.stdout).strip()[:3000]}
    raw = proc.stdout.strip()
    try:
        data = json.loads(raw)
    except Exception:
        data = {"text": raw}
    text = data.get("text") or data.get("message") or data.get("reply")
    if not text:
        payloads = data.get("payloads")
        if isinstance(payloads, list) and payloads:
            text = payloads[0].get("text") if isinstance(payloads[0], dict) else None
    if not text and isinstance(data.get("result"), dict):
        payloads = data["result"].get("payloads")
        if isinstance(payloads, list) and payloads:
            text = payloads[0].get("text") if isinstance(payloads[0], dict) else None
    if not text:
        text = raw
    return {"ok": True, "text": str(text)[:12000], "session_key": session_key, "delivered": deliver}


# ---------------------------------------------------------------------------
# Claude Code backend (agent kind "claude_code")
#
# Runs `claude -p` headless with the user's existing Claude Code login (no API
# key). Each voice session label maps to one Claude Code session, resumed with
# --resume so follow-ups in a call build on earlier work.
#
# Permissions ("full access in its folder"):
#   * --permission-mode acceptEdits : file edits inside CLAUDE_CODE_WORKDIR are
#     auto-approved; edits elsewhere would need a prompt -> refused headless.
#   * sandbox.enabled + autoAllowBashIfSandboxed : shell commands run without
#     prompts inside Claude Code's OS sandbox, which confines writes to the
#     workdir.
#   * WebSearch / WebFetch allowed; Read denied for known secret files.
# Set CLAUDE_CODE_PERMISSION_MODE=bypassPermissions to drop all checks.
# ---------------------------------------------------------------------------
_CLAUDE_SESSIONS_PATH = _TGCALL_DIR / "recordings" / "claude_code_sessions.json"
_CLAUDE_SESSIONS_LOCK = _threading.Lock()
_SECRET_ENV_RE = re.compile(r"(TOKEN|SECRET|PASSWORD|PASSWD|API_KEY|API_HASH|PRIVATE|CREDENTIAL)", re.I)

CLAUDE_CODE_VOICE_PROMPT = (
    "You were handed this task from a live phone call. A voice assistant is talking "
    "to the caller while you work, and will read your final answer aloud. Do the work "
    "fully, using any tools you need (search the web, fetch pages, run code, write "
    "files in your working folder). Do not ask follow-up questions; make reasonable "
    "assumptions and state them. End with a short plain-language answer suitable for "
    "speaking: a few sentences, no markdown, no tables, no code blocks. If you made "
    "files, say where they are."
    " RESOURCES (mandatory): you share HRM's own computer with HRM, a live phone call and "
    "other tasks, so work without overwhelming it. Each task is capped at about "
    + (_env_str("CHITRAGUPTA_TASK_MEMORY_MAX", "4G") or "4G") +
    " of RAM and going over kills the task. Choose the lightest approach that does the "
    "job. MEMORY: process only the files the task names - never batch every image or file "
    "in a folder unless asked; stream or chunk large files instead of loading them whole; "
    "for images, downscale to at most 1024 px on the long side before any ML step and "
    "prefer light models (e.g. rembg 'u2net' or 'isnet-general-use' rather than "
    "BiRefNet), trying heavy ones only if the light result is poor, still on a "
    "downscaled copy; one image at a time. CPU: limit worker threads (e.g. "
    "OMP_NUM_THREADS=2, -j2 for builds), no busy loops, no CPU-heavy work that is not "
    "needed. DISK and NETWORK: avoid installing large packages or downloading big "
    "models or datasets unless the task truly needs them (check what is already "
    "installed or cached first); keep downloads small; clean up temporary files. "
    "PROCESSES: put a timeout on long commands, never leave servers or background "
    "processes running after you finish, and stop anything you started. IF A STEP IS "
    "KILLED (exit code 137, 'Killed', MemoryError, out of memory) you hit the memory "
    "limit: say in one short line that it ran out of memory and you are retrying, then "
    "retry with a clearly lighter approach - never re-run the same command. If a task "
    "would really need more than this, do a lighter version and say what more is possible."
    " BROWSER: you can control HRM's own Chrome with the claude-in-chrome tools (it is "
    "signed in to HRM's accounts). Use it for sites that need a real browser, a login, "
    "clicking or forms; prefer WebSearch/WebFetch for plain reading. Work in a new tab "
    "and close it when done; never close or change HRM's other tabs; avoid actions that "
    "open alert/confirm dialogs; never buy, pay, delete, post publicly or change account "
    "settings unless the task explicitly asks for exactly that. If the browser is not "
    "reachable, say so and continue without it."
)


def claude_code_workdir() -> Path:
    """Chitragupta's folder: its working dir and the call/chat data store."""
    import chitragupta_store

    return chitragupta_store.ensure_layout()


def _chitragupta_voiced() -> bool:
    """Chitragupta speaks for itself on calls (CHITRAGUPTA_OWN_VOICE, default on)."""
    return _env_str("CHITRAGUPTA_OWN_VOICE", "1").lower() not in {"0", "false", "no"}


def _chitragupta_chrome() -> bool:
    """CHITRAGUPTA_CHROME=1 (default): give Chitragupta the Claude in Chrome tools."""
    return _env_str("CHITRAGUPTA_CHROME", "1").lower() not in {"0", "false", "no"}


def _claude_code_settings(workdir: Path) -> dict[str, Any]:
    home = str(Path.home())
    deny_read = [
        "Read(~/.ssh/**)",
        "Read(~/.aws/**)",
        "Read(~/.gnupg/**)",
        "Read(~/.claude/.credentials.json)",
        "Read(~/.codex/auth.json)",
        "Read(~/.hermes/.env)",
        f"Read(/{_TGCALL_ENV})",
        f"Read(/{_TGCALL_DIR}/*.session)",
        "Read(**/.env)",
    ]
    settings: dict[str, Any] = {
        "permissions": {
            # mcp__claude-in-chrome: drive HRM's Chrome (pre-approved; nobody can
            # answer a permission prompt in a headless run).
            "allow": ["WebSearch", "WebFetch"] + (["mcp__claude-in-chrome"] if _chitragupta_chrome() else []),
            "deny": deny_read,
        },
    }
    if _env_str("CLAUDE_CODE_SANDBOX", "1").lower() not in {"0", "false", "no"}:
        # Domains shell commands may reach (default: all). Comma list, e.g.
        # "github.com,*.pypi.org"; "*" = any domain.
        domains = [
            d.strip()
            for d in (_env_str("CLAUDE_CODE_ALLOWED_DOMAINS", "*") or "*").split(",")
            if d.strip()
        ]
        settings["sandbox"] = {
            "enabled": True,
            "autoAllowBashIfSandboxed": True,
            "allowUnsandboxedCommands": False,
            "network": {"allowedDomains": domains},
        }
    return settings


def _claude_code_env() -> dict[str, str]:
    """Child env without the bridge's secrets (Telegram, OpenAI, Foundry, ...)."""
    drop: set[str] = set()
    try:
        from dotenv import dotenv_values

        drop |= {k for k in dotenv_values(_TGCALL_ENV).keys() if k}
    except Exception:
        pass
    env = {}
    for key, val in os.environ.items():
        if key in drop:
            continue
        if _SECRET_ENV_RE.search(key) and not key.startswith(("ANTHROPIC_", "CLAUDE_")):
            continue
        env[key] = val
    # Claude Code must use the user's login, never an inherited API key.
    env.pop("ANTHROPIC_API_KEY", None)
    return env


def _claude_sessions_load() -> dict[str, str]:
    try:
        data = json.loads(_CLAUDE_SESSIONS_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _claude_sessions_save(session_key: str, session_id: str) -> None:
    with _CLAUDE_SESSIONS_LOCK:
        data = _claude_sessions_load()
        data[session_key] = session_id
        _CLAUDE_SESSIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = _CLAUDE_SESSIONS_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        tmp.replace(_CLAUDE_SESSIONS_PATH)


def _claude_code_command(cfg: dict[str, Any], workdir: Path, resume: str | None) -> list[str]:
    claude_bin = str(cfg.get("claude_bin") or _env_str("CLAUDE_CODE_BIN") or shutil.which("claude") or "claude")
    mode = str(cfg.get("permission_mode") or _env_str("CLAUDE_CODE_PERMISSION_MODE", "acceptEdits"))
    cmd = [
        claude_bin, "-p",
        # stream-json: one event per line, so progress is visible while it works
        "--output-format", "stream-json", "--verbose",
        "--permission-mode", mode,
        "--settings", json.dumps(_claude_code_settings(workdir)),
        "--append-system-prompt", CLAUDE_CODE_VOICE_PROMPT,
    ]
    if _chitragupta_chrome():
        cmd.append("--chrome")  # Claude in Chrome loads in -p mode only with this flag
    model = str(cfg.get("model") or _env_str("CLAUDE_CODE_MODEL"))
    if model:
        cmd += ["--model", model]
    if resume:
        # Fork: continue from the session's context under a new session id, so
        # several tasks from one call can run in parallel without clobbering it.
        cmd += ["--resume", resume, "--fork-session"]
    return cmd


# "Killed" stays case-sensitive (bash's own wording); the rest ignore case.
_MEMORY_HIT_RE = re.compile(
    r"\bKilled\b|(?i:exit (?:code|status):? ?137\b|signal 9\b|\bSIGKILL\b|MemoryError|"
    r"out of memory|cannot allocate memory|std::bad_alloc|\bOOM\b)",
)


def _progress_path(job_id: str) -> Path:
    return _HERMES_JOBS_DIR / f"{job_id}.progress.jsonl"


def _progress_write(job_id: str | None, **event: Any) -> None:
    if not job_id:
        return
    try:
        _HERMES_JOBS_DIR.mkdir(parents=True, exist_ok=True)
        with _progress_path(job_id).open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.time(), **event}, ensure_ascii=False, default=str) + "\n")
    except Exception:
        pass


def _tool_detail(name: str, inp: dict[str, Any]) -> str:
    for key in ("description", "query", "url", "command", "file_path", "pattern", "prompt", "path"):
        val = inp.get(key)
        if val:
            return str(val).replace("\n", " ")[:160]
    return ""


def _chitragupta_slot(job_id: str | None, deadline: float):
    """Cross-process cap on parallel tasks (CHITRAGUPTA_MAX_PARALLEL, default 4)."""
    import fcntl

    try:
        n = max(1, min(int(_env_str("CHITRAGUPTA_MAX_PARALLEL", "4") or "4"), 16))
    except ValueError:
        n = 4
    slots = _HERMES_JOBS_DIR / "slots"
    slots.mkdir(parents=True, exist_ok=True)
    announced = False
    while time.time() < deadline:
        for i in range(n):
            fh = open(slots / f"chitragupta.{i}.lock", "w")
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return fh
            except BlockingIOError:
                fh.close()
        if not announced:
            _progress_write(job_id, kind="queued", text=f"waiting: {n} tasks already running")
            announced = True
        time.sleep(2)
    return None


def _run_claude_code(
    message: str,
    session_key: str,
    timeout: int,
    cfg: dict[str, Any] | None = None,
    job_id: str | None = None,
) -> dict[str, Any]:
    cfg = cfg or {}
    workdir = Path(os.path.expanduser(str(cfg["workdir"]))).resolve() if cfg.get("workdir") else claude_code_workdir()
    workdir.mkdir(parents=True, exist_ok=True)
    env = _claude_code_env()
    started = time.time()
    deadline = started + timeout
    slot = _chitragupta_slot(job_id, deadline)
    if slot is None:
        return {"ok": False, "error": "timed out waiting for a free task slot", "handoff_status": "timed_out"}
    try:
        _progress_write(job_id, kind="start", text="started")
        resume = _claude_sessions_load().get(session_key)
        data, rc, stderr = _claude_stream(cfg, workdir, env, message, resume, deadline, job_id)
        if rc not in (0, None) and resume and not data:
            # Stale/unknown session id: start fresh rather than fail the job.
            data, rc, stderr = _claude_stream(cfg, workdir, env, message, None, deadline, job_id)
    except FileNotFoundError:
        return {"ok": False, "error": "claude CLI not found (set CLAUDE_CODE_BIN)", "handoff_status": "failed"}
    finally:
        slot.close()

    elapsed = round(time.time() - started, 1)
    if rc is None:
        _progress_write(job_id, kind="end", text="timed out")
        return {"ok": False, "error": f"Chitragupta timed out after {timeout}s", "handoff_status": "timed_out", "elapsed_s": elapsed}
    text = str(data.get("result") or "").strip()
    sid = data.get("session_id")
    if sid:
        _claude_sessions_save(session_key, str(sid))
    if rc != 0 or data.get("is_error") or not text:
        err = text or (stderr or f"exit {rc}").strip()
        _progress_write(job_id, kind="end", text="failed")
        return {"ok": False, "error": f"Chitragupta failed: {err[:2500]}", "handoff_status": "failed", "elapsed_s": elapsed}
    _progress_write(job_id, kind="end", text="done")
    return {
        "ok": True,
        "text": text[:12000],
        "session_key": session_key,
        "claude_session_id": sid,
        "model": "claude-code",
        "workdir": str(workdir),
        "elapsed_s": elapsed,
        "cost_usd": data.get("total_cost_usd"),
    }


def _claude_stream(
    cfg: dict[str, Any],
    workdir: Path,
    env: dict[str, str],
    message: str,
    resume: str | None,
    deadline: float,
    job_id: str | None,
) -> tuple[dict[str, Any], int | None, str]:
    """Run claude -p, logging each step to the job's progress file.

    Returns (final result event, return code or None on timeout, stderr tail).
    """
    import tempfile

    err_f = tempfile.TemporaryFile(mode="w+")
    proc = subprocess.Popen(
        _claude_code_command(cfg, workdir, resume),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_f,
        text=True, cwd=str(workdir), env=env,
    )
    killer = _threading.Timer(max(1.0, deadline - time.time()), proc.kill)
    killer.start()
    result: dict[str, Any] = {}
    try:
        proc.stdin.write(message)  # prompt via stdin: no argv length limit
        proc.stdin.close()
        for line in proc.stdout:
            try:
                ev = json.loads(line)
            except Exception:
                continue
            kind = ev.get("type")
            if kind == "system" and ev.get("subtype") == "init" and ev.get("session_id"):
                _progress_write(job_id, kind="session", session_id=ev["session_id"])
            elif kind == "result":
                result = ev
            elif kind == "user":
                for item in (ev.get("message") or {}).get("content") or []:
                    if isinstance(item, dict) and item.get("type") == "tool_result":
                        body = item.get("content")
                        body = body if isinstance(body, str) else json.dumps(body)[:4000]
                        if _MEMORY_HIT_RE.search(body or ""):
                            _progress_write(job_id, kind="memory_hit", text=(body or "")[-300:])
            elif kind == "assistant":
                for item in (ev.get("message") or {}).get("content") or []:
                    if item.get("type") == "tool_use":
                        name = str(item.get("name") or "tool")
                        _progress_write(job_id, kind="tool", name=name,
                                        text=_tool_detail(name, item.get("input") or {}))
                    elif item.get("type") == "text" and str(item.get("text") or "").strip():
                        _progress_write(job_id, kind="note", text=str(item["text"]).strip()[:300])
        proc.wait(timeout=max(1.0, deadline - time.time()))
    except subprocess.TimeoutExpired:
        proc.kill()
    finally:
        killer.cancel()
    timed_out = time.time() >= deadline and not result
    err_f.seek(0)
    stderr = err_f.read()[-3000:]
    err_f.close()
    return result, (None if timed_out else proc.returncode), stderr


# ---------------------------------------------------------------------------
# Task status ("how long will it take?") and result reporting
# ---------------------------------------------------------------------------
_STATUS_CACHE: dict[tuple, tuple[float, str]] = {}


def _quick_claude(prompt: str, model: str, timeout: float = 30.0) -> str:
    """One small, tool-less Claude Code call (user's login). Returns text or ""."""
    claude = _env_str("CLAUDE_CODE_BIN") or shutil.which("claude")
    if not claude:
        return ""
    try:
        proc = subprocess.run(
            [claude, "-p", "--output-format", "json", "--model", model, "--tools", ""],
            input=prompt, text=True, capture_output=True,
            cwd=str(claude_code_workdir() / "work"), env=_claude_code_env(), timeout=timeout,
        )
        data = json.loads(proc.stdout or "{}")
        if isinstance(data, list):
            data = next((e for e in reversed(data) if isinstance(e, dict) and e.get("type") == "result"), {})
        return str((data or {}).get("result") or "").strip()
    except Exception:
        return ""


def format_for_telegram(text: str, chat_id: int | None = None, heading: str = "") -> str:
    """Rewrite a (spoken-style) result as a short, clear Telegram message.

    Uses the person's message style (chitragupta_store.message_style) and a small
    model (CHITRAGUPTA_FORMAT_MODEL, default haiku). Falls back to the original.
    TELEGRAM_FORMAT_RESULTS=0 sends results as-is.
    """
    text = (text or "").strip()
    if not text:
        return heading
    if _env_str("TELEGRAM_FORMAT_RESULTS", "1").lower() in {"0", "false", "no"}:
        return f"{heading}\n\n{text}".strip() if heading else text
    import chitragupta_store

    style = chitragupta_store.message_style(chat_id)
    prompt = (
        "Rewrite the text below as a Telegram message to the person it is for. Format: "
        f"{style} Keep every important fact, number, name, date, link and file path; drop "
        "filler, repetition and spoken-style phrasing (no 'Kaya,' or 'I have completed the "
        "task'). Telegram markdown: **bold** sparingly, • for bullets. Output only the "
        "message.\n\n" + (f"Heading to start with: {heading}\n\n" if heading else "")
        + "Text:\n" + text[:8000]
    )
    out = _quick_claude(prompt, _env_str("CHITRAGUPTA_FORMAT_MODEL", "haiku") or "haiku", timeout=40)
    if not out:
        return f"{heading}\n\n{text}".strip() if heading else text
    return out[:4000]


def _caller_jobs(include_recent_s: float = 0, chat_id: int | None = None) -> list[tuple[str, dict[str, Any]]]:
    """Jobs of ``chat_id``, else of the caller on the line (all jobs when neither)."""
    if chat_id is None:
        try:
            from voice_caller_policy import get_active_caller_policy

            chat_id = (get_active_caller_policy() or {}).get("chat_id")
        except Exception:
            pass
    out = []
    now = time.time()
    for jid in _scan_job_ids_from_disk(80):
        job = _refresh_job_from_disk(jid) or {}
        if chat_id and int(job.get("chat_id") or 0) != int(chat_id):
            continue
        running = job.get("status") == "running"
        recent = include_recent_s and now - float(job.get("finished") or 0) < include_recent_s
        if running or recent:
            out.append((jid, job))
    return out


def _read_progress(job_id: str, tail: int = 12) -> tuple[int, list[dict[str, Any]]]:
    try:
        lines = _progress_path(job_id).read_text(encoding="utf-8").splitlines()
    except Exception:
        return 0, []
    events = []
    for line in lines:
        try:
            events.append(json.loads(line))
        except Exception:
            pass
    steps = sum(1 for e in events if e.get("kind") == "tool")
    return steps, events[-tail:]


def task_status(job_id: str | None = None) -> dict[str, Any]:
    """What background tasks are doing now, with a rough time-left estimate.

    A small model (CHITRAGUPTA_STATUS_MODEL, default haiku) reads each task's
    live progress log and writes one spoken sentence per task.
    """
    if job_id:
        job = _refresh_job_from_disk(job_id)
        jobs = [(job_id, job)] if job else []
    else:
        jobs = _caller_jobs(include_recent_s=120)
    if not jobs:
        return {"ok": True, "running": 0, "status_summary": "No background tasks are running right now."}

    now = time.time()
    facts = []
    views = []
    key_parts = []
    for jid, job in jobs:
        steps, recent = _read_progress(jid)
        status = job.get("status")
        end = now if status == "running" else float(job.get("finished") or now)
        elapsed = int(end - float(job.get("started") or now))
        queued = bool(recent) and recent[-1].get("kind") == "queued"
        views.append({"job_id": jid, "task": job.get("label"), "status": "queued" if queued else status,
                      "elapsed_s": elapsed, "steps": steps})
        key_parts.append((jid, steps, status))
        trail = "; ".join(
            (f"{e.get('name')}: {e.get('text')}" if e.get("kind") == "tool" else str(e.get("text")))
            for e in recent if e.get("kind") in {"tool", "note", "queued"}
        )
        facts.append(
            f"- Task: {job.get('label') or job.get('message_preview')}\n"
            f"  status: {'queued' if queued else status}; elapsed: {elapsed}s; steps so far: {steps}\n"
            f"  latest steps: {trail[-1200:] or 'none yet'}"
        )

    key = tuple(key_parts)
    cached = _STATUS_CACHE.get(key)
    if cached and now - cached[0] < 20:
        return {"ok": True, "running": sum(v["status"] in {"running", "queued"} for v in views),
                "tasks": views, "status_summary": cached[1]}

    if _chitragupta_voiced():
        who = _env_str("VOICE_ASSISTANT_NAME", "Kaya") or "Kaya"
        voice = (
            f"You are Chitragupta, a background agent, answering your colleague {who} (the "
            "voice assistant) on a live phone call, so the caller hears you too. Speak in the "
            f"first person, start with '{who},' and keep it to one or two short sentences per "
            "task: what you are doing right now, and roughly how long until done (like "
            "'about a minute' or 'a few more minutes')."
        )
    else:
        voice = (
            "You report progress of background tasks to someone on a phone call. For each "
            "task write ONE short spoken sentence: what it is doing right now, and a rough "
            "estimate of the time left (like 'about a minute' or 'a few more minutes')."
        )
    prompt = (
        voice + " Base the estimate on the goal, the time elapsed and the steps so far; such "
        "tasks usually take 20 seconds to 5 minutes, more for big coding or research jobs. "
        "If a task is finished, say so. Plain spoken text, no markdown, no lists."
        "\n\nTasks:\n" + "\n".join(facts)
    )
    summary = _quick_claude(prompt, _env_str("CHITRAGUPTA_STATUS_MODEL", "haiku") or "haiku", timeout=30)
    if not summary:
        summary = " ".join(
            f"'{v['task']}' has been {v['status']} for {v['elapsed_s'] // 60} min {v['elapsed_s'] % 60} s "
            f"with {v['steps']} steps so far."
            for v in views
        )
    _STATUS_CACHE[key] = (now, summary)
    return {"ok": True, "running": sum(v["status"] in {"running", "queued"} for v in views),
            "tasks": views, "status_summary": summary}


def _stop_process_group(pid: int, grace: float = 3.0) -> str:
    """SIGTERM the worker's process group (worker + Claude Code), then SIGKILL."""
    import signal

    try:
        if os.getpgid(pid) != pid:
            return "not a task process group"
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return "already gone"
    except PermissionError as e:
        return f"not permitted: {e}"
    deadline = time.time() + grace
    while time.time() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return "stopped"
        time.sleep(0.2)
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    return "killed"


def cancel_job(job_id: str, reason: str = "cancelled by caller") -> dict[str, Any]:
    """Stop one running job and record it as cancelled (never reported as a failure)."""
    job = _read_job_disk(job_id)
    if not job:
        return {"ok": False, "job_id": job_id, "error": "no such task"}
    if job.get("status") != "running":
        return {"ok": False, "job_id": job_id, "error": f"task is not running (status: {job.get('status')})"}
    pid = job.get("worker_pid")
    outcome = _stop_process_group(int(pid)) if pid else "no worker process (in-process task cannot be stopped)"
    if not pid:
        return {"ok": False, "job_id": job_id, "error": outcome}
    job = _read_job_disk(job_id) or job  # the worker may have just finished
    if job.get("status") != "running":
        return {"ok": False, "job_id": job_id, "error": f"task finished before it could be stopped ({job.get('status')})"}
    job.update({
        "status": "cancelled",
        "lifecycle": "cancelled",
        "finished": time.time(),
        "error": reason,
        "reported": {"how": "cancelled", "at": time.time()},
    })
    _write_job_disk(job_id, job)
    with _HERMES_JOBS_LOCK:
        _HERMES_JOBS[job_id] = {k: v for k, v in job.items() if k != "prompt"}
    _progress_write(job_id, kind="end", text="cancelled")
    _append_tool_event("task_cancelled", job_id=job_id, outcome=outcome)
    return {"ok": True, "job_id": job_id, "task": job.get("label"), "stopped": outcome}


def task_cancel(job_id: str | None = None, match: str | None = None, cancel_all: bool = False) -> dict[str, Any]:
    """Stop running background tasks of the caller on the line.

    job_id: that task. match: tasks whose description contains these words.
    cancel_all: every running task. With none given and exactly one task
    running, that one is stopped; otherwise the running tasks are listed so
    the caller can choose.
    """
    running = [(jid, job) for jid, job in _caller_jobs() if job.get("status") == "running"]
    if job_id:
        targets = [(jid, job) for jid, job in running if jid == job_id]
    elif cancel_all:
        targets = running
    elif match:
        words = [w for w in re.findall(r"\w+", match.lower()) if len(w) > 2]
        targets = [
            (jid, job) for jid, job in running
            if words and all(w in str(job.get("label") or job.get("message_preview") or "").lower() for w in words)
        ]
    else:
        targets = running if len(running) == 1 else []
    if not targets:
        return {
            "ok": False,
            "error": "no matching running task" if running else "no tasks are running",
            "running": [{"job_id": jid, "task": job.get("label")} for jid, job in running],
        }
    results = [cancel_job(jid) for jid, _ in targets]
    return {"ok": any(r.get("ok") for r in results), "cancelled": results}


def _task_session_id(job_id: str) -> str | None:
    try:
        for line in _progress_path(job_id).read_text(encoding="utf-8").splitlines():
            ev = json.loads(line)
            if ev.get("kind") == "session" and ev.get("session_id"):
                return str(ev["session_id"])
    except Exception:
        pass
    return None


def task_amend(addition: str, job_id: str | None = None, match: str | None = None) -> dict[str, Any]:
    """Add new information or instructions to a running task.

    A running Claude Code task cannot take input mid-run, so the task is stopped
    and restarted from its own session (all work so far is kept) with the
    addition. Picks job_id, else the task matching ``match``, else the only
    running task.
    """
    addition = (addition or "").strip()
    if not addition:
        return {"ok": False, "error": "addition is required"}
    running = [(jid, job) for jid, job in _caller_jobs() if job.get("status") == "running"]
    if job_id:
        targets = [(j, b) for j, b in running if j == job_id]
    elif match:
        words = [w for w in re.findall(r"\w+", match.lower()) if len(w) > 2]
        targets = [(j, b) for j, b in running
                   if words and all(w in str(b.get("label") or b.get("message_preview") or "").lower() for w in words)]
    else:
        targets = running if len(running) == 1 else []
    if len(targets) != 1:
        return {
            "ok": False,
            "error": "say which task to update" if running else "no tasks are running",
            "running": [{"job_id": j, "task": b.get("label")} for j, b in running],
        }
    jid, job = targets[0]
    full = _read_job_disk(jid) or {}
    session_id = _task_session_id(jid)
    original = str(full.get("prompt") or "")
    task_line = original.split("Task: ", 1)[-1] if "Task: " in original else str(job.get("message_preview") or "")
    stopped = cancel_job(jid, reason="amended: restarted with new input")
    if not stopped.get("ok"):
        return {"ok": False, "error": f"could not update: {stopped.get('error')}"}
    mark_job_reported(jid, "amended")
    if session_id and full.get("session_key"):
        # The replacement resumes the stopped task's own session (--resume, forked).
        _claude_sessions_save(str(full["session_key"]), session_id)
    message = (
        f"{task_line.strip()}\n\nUPDATE FROM THE CALLER (added while you were working): {addition}\n"
        + ("You already started this task in this session. Continue from where you left off; "
           "keep the work already done and do not repeat it. Apply the update."
           if session_id else "Apply the update.")
    )
    new = hermes_send(
        message=message,
        session=str(full.get("session_label") or "") or None,
        label=f"{str(job.get('label') or 'task')[:100]} (updated)",
        agent=str(job.get("agent") or "") or None,
        parallel=True,
    )
    return {
        "ok": bool(new.get("job_id")),
        "updated_task": job.get("label"),
        "replaced_job_id": jid,
        "new_job_id": new.get("job_id"),
        "continued_from_progress": bool(session_id),
        "status": new.get("status"),
    }


def cancel_chat_jobs(chat_id: int) -> dict[str, Any]:
    """Stop every running task of one chat (e.g. the caller texts 'stop' after hanging up)."""
    running = [jid for jid, job in _caller_jobs(chat_id=int(chat_id)) if job.get("status") == "running"]
    results = [cancel_job(jid) for jid in running]
    return {"ok": any(r.get("ok") for r in results), "cancelled": results, "running": len(running)}


def mark_job_reported(job_id: str, how: str) -> None:
    """Record that a finished job's result reached the caller (voice or message)."""
    job = _read_job_disk(job_id)
    if not job:
        return
    job["reported"] = {"how": how, "at": time.time()}
    _write_job_disk(job_id, job)
    with _HERMES_JOBS_LOCK:
        if job_id in _HERMES_JOBS:
            _HERMES_JOBS[job_id]["reported"] = job["reported"]


def unreported_finished_jobs(max_age_s: float = 86400) -> list[tuple[str, dict[str, Any]]]:
    """Finished jobs that should be reported to their caller but have not been yet."""
    out = []
    now = time.time()
    for jid in _scan_job_ids_from_disk(200):
        job = _reap_dead_worker(jid, _read_job_disk(jid) or {})
        if not job.get("report_to_caller") or job.get("reported"):
            continue
        if job.get("status") == "running" or not job.get("chat_id"):
            continue
        if now - float(job.get("finished") or now) > max_age_s:
            continue
        out.append((jid, job))
    return out


def voice_agent_prompt_note() -> str:
    """Voice-model guidance for the background agent and the chat tools."""
    agents = _voice_hermes_agents()
    cc = [k for k, v in agents.items() if v.get("kind") == "claude_code"]
    note = (
        "\n\nTELEGRAM CHAT: you can read the Telegram chat with this caller (chat_read), "
        "send them a message (chat_send) or a file (chat_send_file), and recall summaries "
        "of earlier calls with them (recall_calls). Send by message whatever is better read "
        "than heard: links, lists, numbers, addresses, code, long answers - and say in a "
        "few words that you sent it. Messages the caller sends during the call reach you "
        "as system updates."
    )
    if not cc:
        return note
    name = cc[0]
    display = str(agents[name].get("display") or name)
    return note + (
        f"\n\nBACKGROUND AGENT: {display} (agent='{name}') is a capable agent on HRM's "
        "computer. It can code, search the web, read websites, look up and process data, "
        "work with files, use HRM's Chrome browser (sites that need a login, clicking or "
        "forms), read this caller's full chat history, files and earlier call "
        "recordings and transcripts, and send them messages or files. Hand it anything you "
        "cannot answer well yourself, and any question about details of earlier calls "
        f"beyond recall_calls. Use hermes_send with agent='{name}' and a clear, complete "
        "goal (the call transcript is attached automatically). Then say in one short "
        f"sentence that {display} is working on it, and keep talking. Never make up a "
        "result. When it arrives, give a short spoken summary; offer details or send them "
        f"by message. Call it {display}; never mention Claude, Hermes, OpenAI or other "
        "internal names. "
        + (
            f"WHEN UNSURE (mandatory): if you do not know the answer, are not confident, or "
            f"it needs current or specific information, do not guess. Say \"{_env_str('VOICE_CONSULT_PHRASE', 'Let me consult Chitragupta.')}\" "
            "(or a natural variation) and hand it off with hermes_send right away. "
            if _env_str("VOICE_CONSULT_WHEN_UNSURE", "1").lower() not in {"0", "false", "no"}
            else ""
        )
        + "ADDING TO A TASK: if the caller adds details or changes what they want while a "
        "task is running, call task_amend with the addition instead of starting a new task; "
        "say in a few words that you passed it on. "
        + (
            f"STATUS IN {display.upper()}'S VOICE: when the caller asks how a task is going, say "
            f"something like 'Let me check with {display}' and call task_status; {display} then "
            "answers in its own voice, so do not repeat or read out the status yourself. "
            if _chitragupta_voiced() else ""
        )
        + f"PARALLEL: {display} can run several tasks at once - hand off each independent "
        "request as its own hermes_send with parallel=true; do not wait for one to finish "
        "before starting another. PROGRESS: when the caller asks how it is going, how long "
        "it will take, or what it is doing, call task_status and relay its summary in a "
        "sentence. EVERY RESULT IS REPORTED: results arrive as system updates while the "
        "call lasts; anything finishing after the call is sent to the caller by Telegram "
        "message automatically, so you can promise that. "
        "STOPPING: when the caller asks to stop or cancel a task, call task_cancel (use match "
        "with words from the task, or cancel_all for 'stop everything'); if it is unclear "
        "which task they mean, ask. Confirm in a few words what was stopped. "
        f"CALLER CONTROL (mandatory): if the caller says to use {display} (or Claude), hand "
        "that request off even if you could answer it yourself. If they say not to use it "
        "('answer yourself', 'no background tasks'), do not hand anything off and answer "
        "from your own knowledge, saying briefly if unsure; this lasts for the rest of the "
        "call until they say it is fine again."
    )


def _openclaw_text_from_stdout(raw: str) -> str:
    raw = raw.strip()
    try:
        data = json.loads(raw)
    except Exception:
        # Remote OpenClaw can emit startup warnings before JSON. Parse the last
        # JSON object if present, otherwise return the raw tail.
        start = raw.rfind("\n{")
        if start >= 0:
            try:
                data = json.loads(raw[start + 1:])
            except Exception:
                return raw[-12000:]
        else:
            return raw[-12000:]
    text = data.get("text") or data.get("message") or data.get("reply")
    payloads = data.get("payloads") if not text else None
    if isinstance(payloads, list) and payloads:
        first = payloads[0]
        text = first.get("text") if isinstance(first, dict) else None
    if not text and isinstance(data.get("result"), dict):
        payloads = data["result"].get("payloads")
        if isinstance(payloads, list) and payloads:
            first = payloads[0]
            text = first.get("text") if isinstance(first, dict) else None
    return str(text or raw)[-12000:]


def _looks_like_hermes_internal_error(text: str) -> bool:
    markers = [
        "tool_choice was set on the request but no tools were specified",
        "Reached maximum iterations",
        "couldn't summarize",
    ]
    return any(marker in text for marker in markers)


def _agent_targets() -> dict[str, dict[str, Any]]:
    targets = dict(DEFAULT_AGENT_TARGETS)
    try:
        extra = json.loads(os.environ.get("VOICE_AGENT_TARGETS_JSON", "{}"))
        if isinstance(extra, dict):
            for key, val in extra.items():
                if isinstance(val, dict):
                    targets[str(key)] = val
    except Exception:
        pass
    return targets


def _remote_agent_command(target_key: str, chosen: dict[str, Any], prompt: str, timeout: int, runner: str | None = None) -> list[str]:
    runner = (runner or str(chosen.get("runner") or "openclaw")).strip().lower()
    session_key = str(chosen.get("session_key") or f"voice-direct-{target_key}")
    if runner == "hermes":
        hermes_timeout = min(timeout, int(chosen.get("hermes_timeout") or timeout))
        max_turns = str(int(chosen.get("hermes_max_turns") or 4))
        hermes_model = str(chosen.get("hermes_model") or voice_hermes_model())
        profile = hermes_profile()
        cmd = [
            "timeout", str(hermes_timeout),
            resolve_hermes_bin(), "chat",
            "-q", prompt,
            "-Q",
            "-m", hermes_model,
            "--max-turns", max_turns,
            "--source", session_key,
        ]
        if profile:
            cmd[3:3] = ["-p", profile]
        return cmd
    return [
        "openclaw", "agent",
        "--local",
        "--session-key", session_key,
        "--message", prompt,
        "--json",
        "--timeout", str(timeout),
    ]


def ask_agent(target: str, task: str, context: str | None = None, timeout_seconds: int = 300) -> dict[str, Any]:
    """Hand a task directly to a named agent target (inline, no detached job)."""
    target_key = (target or "").strip().lower().replace("-", "_").replace(" ", "_")
    targets = _agent_targets()
    if target_key not in targets:
        return {"ok": False, "error": f"unknown target {target!r}; available: {', '.join(sorted(targets))}"}
    task = (task or "").strip()
    if len(task) < 3:
        return {"ok": False, "error": "task is required"}
    started = time.time()
    chosen = targets[target_key]
    _append_tool_event(
        "ask_agent_start",
        target=target_key,
        timeout_seconds=timeout_seconds,
        task_preview=task[:220],
    )
    prompt = (
        "Direct voice-call handoff from your owner. You are the target agent for this task.\n"
        "Work inside your own environment and return a concise voice-ready answer first.\n"
        "This is a live call: keep investigation bounded, use at most a few tool calls, and answer quickly.\n"
        "Answer from your own context; keep the final summary short.\n"
        "If a deep check is needed, return a short status and the exact next check instead of continuing silently.\n"
        "If you need more access or confirmation, state the exact missing item.\n"
        f"Call context: {(context or '').strip()[:2000]}\n"
        f"Task: {task[:5000]}"
    )
    timeout = max(60, min(int(timeout_seconds or 300), 900))
    if chosen.get("kind") == "local":
        if voice_handoff_runner() == "hermes":
            result = _run_hermes_agent(
                prompt,
                session_key=str(chosen.get("session_key") or DEFAULT_OPENCLAW_SESSION_ID),
                timeout=timeout,
            )
        else:
            result = _run_openclaw_agent(
                prompt,
                session_key=str(chosen.get("session_key") or DEFAULT_OPENCLAW_SESSION_ID),
                timeout=timeout,
                model=os.environ.get("VOICE_OPENCLAW_MODEL"),
            )
        _append_tool_event(
            "ask_agent_done",
            target=target_key,
            ok=bool(result.get("ok")),
            duration_ms=int((time.time() - started) * 1000),
            text_preview=str(result.get("text") or result.get("error") or "")[:300],
        )
        result["handoff_status"] = "completed" if result.get("ok") else "failed"
        return result
    if chosen.get("kind") != "ssh":
        return {"ok": False, "error": f"unsupported target kind {chosen.get('kind')!r}"}
    host = str(chosen.get("host") or "").strip()
    user = str(chosen.get("user") or "root").strip()
    port = str(int(chosen.get("port") or 22))
    if not host:
        return {"ok": False, "error": f"target {target_key} has no host configured"}
    runner = str(chosen.get("runner") or "openclaw").strip().lower()
    remote_cmd = _remote_agent_command(target_key, chosen, prompt, timeout, runner)
    remote_shell_cmd = " ".join(shlex.quote(part) for part in remote_cmd)
    try:
        proc = subprocess.run(
            [
                "ssh", "-F", "/dev/null", "-p", port,
                "-o", "BatchMode=yes",
                "-o", "ConnectTimeout=10",
                "-o", "StrictHostKeyChecking=accept-new",
                f"{user}@{host}",
                remote_shell_cmd,
            ],
            text=True,
            capture_output=True,
            timeout=timeout + 30,
        )
    except subprocess.TimeoutExpired:
        result = {"ok": False, "error": f"target {target_key} timed out after {timeout} seconds", "handoff_status": "timed_out"}
        _append_tool_event(
            "ask_agent_timeout",
            target=target_key,
            duration_ms=int((time.time() - started) * 1000),
            timeout_seconds=timeout,
        )
        return result
    if proc.returncode != 0:
        if runner == "hermes" and proc.returncode == 124:
            result = {
                "ok": False,
                "error": f"target {target_key} Hermes timed out after {min(timeout, int(chosen.get('hermes_timeout') or timeout))} seconds",
                "handoff_status": "timed_out",
                "runner": runner,
            }
            _append_tool_event(
                "ask_agent_timeout",
                target=target_key,
                runner=runner,
                duration_ms=int((time.time() - started) * 1000),
                timeout_seconds=min(timeout, int(chosen.get("hermes_timeout") or timeout)),
            )
            return result
        if runner == "hermes":
            error_text = (proc.stderr or proc.stdout).strip()
            result = {
                "ok": False,
                "error": error_text[-3000:] or f"target {target_key} Hermes failed with exit code {proc.returncode}",
                "handoff_status": "failed",
                "runner": runner,
            }
            _append_tool_event(
                "ask_agent_error",
                target=target_key,
                runner=runner,
                duration_ms=int((time.time() - started) * 1000),
                error_preview=str(result["error"])[:300],
            )
            return result
        fallback_runner = str(chosen.get("fallback_runner") or "").strip().lower()
        if runner == "hermes" and fallback_runner == "openclaw":
            _append_tool_event(
                "ask_agent_fallback",
                target=target_key,
                from_runner=runner,
                to_runner=fallback_runner,
                duration_ms=int((time.time() - started) * 1000),
                error_preview=(proc.stderr or proc.stdout).strip()[:300],
            )
            fallback_cmd = _remote_agent_command(target_key, chosen, prompt, timeout, fallback_runner)
            fallback_shell_cmd = " ".join(shlex.quote(part) for part in fallback_cmd)
            proc = subprocess.run(
                [
                    "ssh", "-F", "/dev/null", "-p", port,
                    "-o", "BatchMode=yes",
                    "-o", "ConnectTimeout=10",
                    "-o", "StrictHostKeyChecking=accept-new",
                    f"{user}@{host}",
                    fallback_shell_cmd,
                ],
                text=True,
                capture_output=True,
                timeout=timeout + 30,
            )
            if proc.returncode == 0:
                result = {
                    "ok": True,
                    "text": _openclaw_text_from_stdout(proc.stdout),
                    "target": target_key,
                    "session_key": str(chosen.get("session_key") or f"voice-direct-{target_key}"),
                    "handoff_status": "completed",
                    "runner": fallback_runner,
                    "fallback_from": runner,
                }
                _append_tool_event(
                    "ask_agent_done",
                    target=target_key,
                    ok=True,
                    runner=fallback_runner,
                    fallback_from=runner,
                    duration_ms=int((time.time() - started) * 1000),
                    text_preview=str(result["text"])[:300],
                )
                return result
        result = {"ok": False, "error": (proc.stderr or proc.stdout).strip()[-3000:], "handoff_status": "failed"}
        _append_tool_event(
            "ask_agent_error",
            target=target_key,
            runner=runner,
            duration_ms=int((time.time() - started) * 1000),
            error_preview=str(result["error"])[:300],
        )
        return result
    result = {
        "ok": True,
        "text": _openclaw_text_from_stdout(proc.stdout),
        "target": target_key,
        "session_key": str(chosen.get("session_key") or f"voice-direct-{target_key}"),
        "handoff_status": "completed",
        "runner": runner,
    }
    if runner == "hermes" and _looks_like_hermes_internal_error(str(result["text"])):
        result["ok"] = False
        result["error"] = result.pop("text")
        result["handoff_status"] = "failed"
    _append_tool_event(
        "ask_agent_done",
        target=target_key,
        ok=bool(result.get("ok")),
        runner=runner,
        duration_ms=int((time.time() - started) * 1000),
        text_preview=str(result.get("text") or result.get("error") or "")[:300],
    )
    return result


def ask_openclaw(task: str, context: str | None = None, needs_web_search: bool = False, timeout_seconds: int = 180) -> dict[str, Any]:
    """Ask the OpenClaw gateway to handle a deeper tool/planning/search task."""
    task = (task or "").strip()
    if len(task) < 3:
        return {"ok": False, "error": "task is required"}
    started = time.time()
    _append_tool_event(
        "ask_openclaw_start",
        timeout_seconds=timeout_seconds,
        needs_web_search=bool(needs_web_search),
        task_preview=task[:220],
    )
    prompt = (
        "Voice-call handoff from the realtime voice layer. The owner is on a Telegram call.\n"
        "Handle the requested task using available tools, including web search when needed.\n"
        "Return a concise voice-ready answer first. If you also need to update the Telegram chat, say so briefly.\n"
        f"Needs web search: {bool(needs_web_search)}\n"
        f"Call context: {(context or '').strip()[:2000]}\n"
        f"Task: {task[:4000]}"
    )
    if voice_handoff_runner() == "hermes":
        result = _run_hermes_agent(
            prompt,
            session_key=DEFAULT_OPENCLAW_SESSION_ID,
            timeout=max(60, min(int(timeout_seconds or 180), 900)),
        )
    else:
        result = _run_openclaw_agent(
            prompt,
            session_key=DEFAULT_OPENCLAW_SESSION_ID,
            timeout=max(60, min(int(timeout_seconds or 180), 900)),
            model=os.environ.get("VOICE_OPENCLAW_MODEL"),
        )
    _append_tool_event(
        "ask_openclaw_done",
        ok=bool(result.get("ok")),
        duration_ms=int((time.time() - started) * 1000),
        text_preview=str(result.get("text") or result.get("error") or "")[:300],
    )
    result["handoff_status"] = "completed" if result.get("ok") else "failed"
    return result


def ask_hermes(
    task: str,
    context: str | None = None,
    timeout_seconds: int | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Direct handoff to the default Hermes agent profile."""
    task = (task or "").strip()
    if len(task) < 3:
        return {"ok": False, "error": "task is required", "handoff_status": "failed"}
    started = time.time()
    hmodel = _canonical_hermes_model(model) if model else voice_hermes_model()
    if model and not hmodel:
        return {
            "ok": False,
            "error": "unsupported model; use composer 2.5 (grok-composer-2.5-fast), grok-4.3, or grok-4.1",
            "handoff_status": "failed",
        }
    session_key = _env_str("VOICE_HERMES_SESSION_KEY", "voice-telegram-hermes") or "voice-telegram-hermes"
    _append_tool_event("ask_hermes_start", task_preview=task[:220], model=hmodel, session_key=session_key)
    prompt = (
        "Direct Telegram voice-call handoff. You are the agent backend for this call.\n"
        "Handle the task with your normal tools. Return a concise voice-ready answer first.\n"
        f"Call context: {(context or '').strip()[:2000]}\n"
        f"Task: {task[:5000]}"
    )
    timeout = max(60, min(int(timeout_seconds or VOICE_HERMES_TIMEOUT), 900))
    result = _run_hermes_agent(
        prompt,
        session_key=session_key,
        timeout=timeout,
        model=hmodel,
    )
    result["target"] = "hermes"
    result["hermes_profile"] = hermes_profile()
    result["model"] = hmodel
    result["handoff_status"] = "completed" if result.get("ok") else "failed"
    _append_tool_event(
        "ask_hermes_done",
        ok=bool(result.get("ok")),
        duration_ms=int((time.time() - started) * 1000),
        text_preview=str(result.get("text") or result.get("error") or "")[:300],
    )
    return result


def start_background_handoff_callback(
    task: str,
    context: str | None = None,
    callback_on_completion: bool = True,
    callback_topic: str | None = None,
    start_delay: str = "+5s",
    timeout_seconds: int = 900,
) -> dict[str, Any]:
    """Persist a long-running OpenClaw handoff and schedule it to continue after the call."""
    task = (task or "").strip()
    if len(task) < 8:
        return {"ok": False, "error": "task is required"}
    delay = (start_delay or "+5s").strip()
    if not delay.startswith("+"):
        delay = "+5s"
    job_id = f"{datetime.now(SGT).strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
    job_dir = WORKSPACE / "memory" / "voice-background-handoffs"
    job_dir.mkdir(parents=True, exist_ok=True)
    job_path = job_dir / f"{job_id}.json"
    job = {
        "id": job_id,
        "created_at": _sgt_iso(datetime.now(SGT)),
        "task": task[:8000],
        "context": (context or "").strip()[:4000],
        "callback_on_completion": bool(callback_on_completion),
        "callback_topic": (callback_topic or "Background handoff finished")[:120],
        "timeout_seconds": max(60, min(int(timeout_seconds or 900), 1800)),
        "session_key": f"voice-bg-{job_id}",
        "status": "scheduled",
    }
    job_path.write_text(json.dumps(job, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    command_parts = [
        sys.executable,
        "tgcallskill/background_handoff.py",
        str(job_path),
    ]
    command = " ".join(shlex.quote(part) for part in command_parts)
    try:
        proc = subprocess.run(
            [
                "openclaw",
                "cron",
                "add",
                "--name",
                "Voice background handoff",
                "--description",
                f"Continue voice handoff {job_id} after call end",
                "--at",
                delay,
                "--command",
                command,
                "--command-cwd",
                str(WORKSPACE),
                "--timeout-seconds",
                str(job["timeout_seconds"] + 600),
                "--output-max-bytes",
                "20000",
                "--delete-after-run",
                "--no-deliver",
            ],
            cwd=WORKSPACE,
            text=True,
            capture_output=True,
            timeout=30,
        )
    except Exception as e:
        return {"ok": False, "error": f"background scheduling failed: {e}", "job_id": job_id}
    if proc.returncode != 0:
        return {
            "ok": False,
            "error": (proc.stderr or proc.stdout).strip()[:1200],
            "job_id": job_id,
            "job_path": str(job_path),
        }
    _append_tool_event(
        "background_handoff_scheduled",
        job_id=job_id,
        callback_on_completion=bool(callback_on_completion),
        delay=delay,
        task_preview=task[:220],
    )
    return {
        "ok": True,
        "job_id": job_id,
        "handoff_status": "background_scheduled",
        "callback_on_completion": bool(callback_on_completion),
        "message": "Background handoff scheduled. You can now give a short closing and use request_call_end.",
    }


_HERMES_PARALLEL_SEM = _threading.Semaphore(_hermes_max_parallel())


# --------------------------------------------------------------------------
# tool surface exposed to the voice model
# --------------------------------------------------------------------------

def _schema(name: str, description: str, props: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": props,
            "required": required or [],
            "additionalProperties": False,
        },
    }


_AGENT_PROP = {
    "type": "string",
    "description": "Agent key to route to. Omit to use the default agent.",
}


def _tool_schemas() -> list[dict[str, Any]]:
    """Handoff tools, built from the configured agents so names stay in sync."""
    agents = sorted(_voice_hermes_agents().keys())
    agent_desc = (
        "Agent key to route to (one of: " + ", ".join(agents) + "). Omit for the default."
        if agents
        else "Agent key to route to. Omit to use the default agent."
    )
    return [
        _schema(
            "hermes_send",
            "Start a background task on an agent. Returns a job id immediately; the task "
            "keeps running after the call ends. Use for anything multi-step: research, "
            "planning, code, files, lookups, writes.",
            {
                "message": {"type": "string", "description": "The full instruction to execute."},
                "agent": {**_AGENT_PROP, "description": agent_desc},
                "context": {"type": "string", "description": "Short context from the call."},
                "session": {"type": "string", "description": "Reuse a named session for continuity."},
                "new_session": {"type": "boolean", "description": "Start a fresh session."},
                "parallel": {"type": "boolean", "description": "Allow this to run alongside others."},
                "timeout_seconds": {"type": "integer", "minimum": 30, "maximum": 3600},
                "callback_on_completion": {
                    "type": "boolean",
                    "description": "Have the agent call back when the task finishes.",
                },
                "callback_topic": {"type": "string"},
            },
            ["message"],
        ),
        _schema(
            "hermes_check",
            "Check a handed-off task: status, lifecycle (active/completed/timed_out) and result text.",
            {
                "job_id": {"type": "string"},
                "session": {"type": "string", "description": "Latest job in this session."},
            },
        ),
        _schema(
            "hermes_list_jobs",
            "List recent handoff jobs and their statuses.",
            {
                "status": {"type": "string", "description": "Filter: running, done, error."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 30},
            },
        ),
        _schema("hermes_list_sessions", "List known handoff sessions.", {}),
        _schema(
            "hangup_job_snapshot",
            "What is still active vs finished, to say briefly before hanging up.",
            {},
        ),
        _schema(
            "ask_agent",
            "Run a task inline on a named agent target and return its answer now. "
            "Use only for short questions — it blocks the conversation.",
            {
                "target": {"type": "string", "description": "Configured agent target key."},
                "task": {"type": "string"},
                "context": {"type": "string"},
                "timeout_seconds": {"type": "integer", "minimum": 15, "maximum": 600},
            },
            ["target", "task"],
        ),
    ]


# Kept as a module-level list for providers that bind it at import time.
CALENDAR_TOOL_SCHEMAS: list[dict[str, Any]] = []

import telegram_chat as _telegram_chat  # noqa: E402

TOOLS: dict[str, Any] = {
    **_telegram_chat.TOOL_FUNCS,
    "task_status": task_status,
    "task_cancel": task_cancel,
    "task_amend": task_amend,
    "hermes_send": hermes_send,
    "hermes_check": hermes_check,
    "hermes_list_jobs": hermes_list_jobs,
    "hermes_list_sessions": hermes_list_sessions,
    "hangup_job_snapshot": hangup_job_snapshot,
    "ask_agent": ask_agent,
}


def refresh_tool_schemas() -> list[dict[str, Any]]:
    """Rebuild the schema list (call once at startup, after .env is loaded)."""
    global CALENDAR_TOOL_SCHEMAS
    CALENDAR_TOOL_SCHEMAS = _tool_schemas() + _telegram_chat.tool_schemas(_schema) + [
        _schema(
            "task_status",
            "What the background tasks are doing right now and roughly how long until they "
            "finish. Use when the caller asks about progress, 'how long', or 'what is it doing'. "
            "Takes a few seconds; say 'let me check' first.",
            {"job_id": {"type": "string", "description": "Omit for all of this caller's running tasks."}},
        ),
        _schema(
            "task_amend",
            "Add new information or instructions to a task that is already running (e.g. "
            "'also include prices', 'use the blue theme', 'the file is report.pdf'). The task "
            "continues from where it was, with the addition. Give job_id or match, unless only "
            "one task is running.",
            {
                "addition": {"type": "string", "description": "What to add, as a clear instruction."},
                "job_id": {"type": "string"},
                "match": {"type": "string", "description": "Words identifying the task."},
            },
            ["addition"],
        ),
        _schema(
            "task_cancel",
            "Stop running background tasks when the caller asks to stop or cancel them. Give "
            "job_id, or match (words from the task, e.g. 'Tokyo search'), or cancel_all=true. "
            "With nothing given it stops the only running task, or lists them so you can ask which.",
            {
                "job_id": {"type": "string"},
                "match": {"type": "string", "description": "Words identifying the task."},
                "cancel_all": {"type": "boolean"},
            },
        ),
    ]
    return CALENDAR_TOOL_SCHEMAS


def dispatch_tool(name: str, arguments: str | dict[str, Any]) -> str:
    """Execute a tool by name and return JSON (never raises)."""
    if name not in TOOLS:
        return json.dumps({"ok": False, "error": f"unknown tool {name}"})
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments or {})
        if args is None:
            args = {}
    except Exception as e:
        return json.dumps({"ok": False, "error": f"invalid JSON arguments: {e}"})
    try:
        return json.dumps(TOOLS[name](**args), default=str)[:12000]
    except Exception as e:
        return json.dumps({"ok": False, "error": str(e)})


refresh_tool_schemas()
