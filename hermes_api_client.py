#!/usr/bin/env python3
"""HTTP client for the Hermes gateway **API server** (the supported Hermes
service endpoint for programmatic agent work).

Why this exists
---------------
Until now the Telegram voice path reached Hermes only through
``hermes_send`` → detached CLI worker → ``hermes chat -q ... -Q`` subprocess.
That works, but it means every voice handoff pays for a cold CLI start and
talks to Hermes over argv instead of a service interface.

Hermes already ships a first-class HTTP service for exactly this: the gateway
``api_server`` platform (documented in Hermes docs
``user-guide/features/api-server.md``). It runs the agent with the profile's
normal tool surface, tool approvals and policy, and is the same interface the
desktop app / Open WebUI / external orchestrators use.

Endpoints used here (all Bearer-authenticated with ``API_SERVER_KEY``):

* ``GET  {base}/models``     — availability probe
* ``POST {base}/responses``  — OpenAI **Responses** format, stateful via
  ``previous_response_id``, ``X-Hermes-Session-Key`` scopes long-term memory
  to the voice session (mirrors the CLI ``--source`` behaviour).

Not used (yet) but supported by the same server and referenced in docs:
``POST /v1/runs`` (+ ``/events`` SSE, ``/approval``, ``/stop``) for
long-running runs that need explicit approval or cancellation.

Security: the key is read from env or from the profile ``.env`` file and is
never logged or echoed into tool events. Only loopback URLs are accepted by
default (``HERMES_API_ALLOW_REMOTE=1`` to opt out).
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

_TGCALL_DIR = Path(__file__).resolve().parent
_ENV_FILE = _TGCALL_DIR / ".env"
_DEFAULT_BASE_URL = "http://127.0.0.1:8642/v1"  # Hermes api_server default port
_DEFAULT_PROFILE = "default"
_AVAILABILITY_TTL = 15.0
_KEY_MIN_LEN = 16


# ---------------------------------------------------------------- env loading
def _load_env_file_once() -> None:
    """Load tgcallskill/.env without overriding already-exported vars."""
    if getattr(_load_env_file_once, "_done", False):
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(_ENV_FILE, override=False)
    except Exception:
        pass
    setattr(_load_env_file_once, "_done", True)


def env_str(key: str, default: str = "") -> str:
    _load_env_file_once()
    return (os.environ.get(key, default) or default).strip()


def _env_truthy(key: str, default: bool = False) -> bool:
    raw = env_str(key)
    if not raw:
        return default
    return raw.lower() in {"1", "true", "yes", "on"}


# ------------------------------------------------------------------ config
def hermes_api_profile() -> str:
    return env_str("HERMES_API_PROFILE") or env_str("HERMES_PROFILE", _DEFAULT_PROFILE) or _DEFAULT_PROFILE


def hermes_api_base_url() -> str:
    base = env_str("HERMES_API_URL") or _DEFAULT_BASE_URL
    return base.rstrip("/")


def hermes_api_transport() -> str:
    """``cli`` (legacy subprocess only) | ``auto`` (HTTP when reachable) | ``http`` (HTTP only)."""
    raw = (env_str("VOICE_HERMES_TRANSPORT") or "auto").lower()
    if raw in {"cli", "subprocess", "off", "0", "false", "no"}:
        return "cli"
    if raw in {"http", "api", "server", "on", "1", "true", "yes"}:
        return "http"
    return "auto"


def _profile_env_paths() -> list[Path]:
    profile = hermes_api_profile()
    candidates = [
        Path.home() / ".hermes" / "profiles" / profile / ".env",
        Path.home() / ".hermes" / ".env",
    ]
    out: list[Path] = []
    for p in candidates:
        if p not in out:
            out.append(p)
    return out


def _key_from_profile_env() -> str:
    """Read ``API_SERVER_KEY`` from the Hermes profile .env (no logging of value)."""
    for path in _profile_env_paths():
        try:
            if not path.is_file():
                continue
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                name, _, value = line.partition("=")
                if name.strip() == "API_SERVER_KEY":
                    return value.strip().strip('"').strip("'")
        except Exception:
            continue
    return ""


def hermes_api_key() -> str:
    """Resolve the Bearer key: explicit voice overrides → env → profile .env."""
    for name in ("HERMES_API_KEY", "API_SERVER_KEY"):
        value = env_str(name)
        if value:
            return value
    return _key_from_profile_env()


def hermes_api_configured() -> bool:
    """True when a key is resolvable and a base URL is set (does not probe)."""
    return bool(hermes_api_key()) and bool(hermes_api_base_url())


def hermes_api_loopback_ok() -> bool:
    """Refuse non-loopback targets unless the operator opts in explicitly."""
    if _env_truthy("HERMES_API_ALLOW_REMOTE", False):
        return True
    try:
        host = urllib.parse.urlparse(hermes_api_base_url()).hostname or ""
    except Exception:
        return False
    return host in {"127.0.0.1", "localhost", "::1", "0.0.0.0"}


# ------------------------------------------------------------------ probing
_PROBE_CACHE: dict[str, Any] = {"at": 0.0, "ok": False, "detail": ""}


def hermes_api_available(*, force: bool = False, timeout: float = 2.0) -> bool:
    """Cheap authenticated probe of the API server (cached ~15s)."""
    now = time.time()
    if not force and (now - float(_PROBE_CACHE.get("at") or 0.0)) < _AVAILABILITY_TTL:
        return bool(_PROBE_CACHE.get("ok"))
    ok, detail = _probe(timeout=timeout)
    _PROBE_CACHE.update({"at": now, "ok": ok, "detail": detail})
    return ok


def hermes_api_probe_detail() -> str:
    """Last probe outcome, for diagnostics/status output (no secrets)."""
    if not _PROBE_CACHE.get("at"):
        hermes_api_available(force=True)
    return str(_PROBE_CACHE.get("detail") or "")


def _probe(*, timeout: float = 2.0) -> tuple[bool, str]:
    if not hermes_api_configured():
        return False, "not configured (HERMES_API_URL / API_SERVER_KEY missing)"
    url = f"{hermes_api_base_url()}/models"
    req = urllib.request.Request(url, headers=_headers(), method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if 200 <= resp.status < 300:
                return True, f"ok {url}"
            return False, f"http {resp.status} from {url}"
    except urllib.error.HTTPError as e:
        return False, f"http {e.code} from {url}"
    except Exception as e:  # connection refused / timeout / DNS
        return False, f"{type(e).__name__}: {e}"


# ------------------------------------------------------------------ client
def _headers(extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = {
        "Authorization": f"Bearer {hermes_api_key()}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if extra:
        headers.update(extra)
    return headers


def extract_output_text(payload: dict[str, Any]) -> str:
    """Pull assistant text out of an OpenAI-Responses-shaped payload.

    Handles the Hermes api_server shape (``output[].content[].text`` for
    ``message`` items) plus the SDK convenience ``output_text`` field.
    """
    parts: list[str] = []
    for item in payload.get("output") or []:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "message" or "content" in item:
            content = item.get("content")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for chunk in content:
                    if not isinstance(chunk, dict):
                        continue
                    if chunk.get("type") in {"output_text", "text", None}:
                        text = chunk.get("text")
                        if isinstance(text, str) and text:
                            parts.append(text)
    if not parts:
        convenience = payload.get("output_text")
        if isinstance(convenience, str):
            parts.append(convenience)
    if not parts:
        # Last resort: a named error field (spec keeps errors in `error`).
        err = payload.get("error")
        if isinstance(err, dict) and err.get("message"):
            return ""
    return "\n".join(p.strip() for p in parts if p and p.strip()).strip()


def hermes_api_run(
    message: str,
    *,
    session_key: str | None = None,
    timeout: int = 900,
    instructions: str | None = None,
    model: str | None = None,
    previous_response_id: str | None = None,
    store: bool = True,
) -> dict[str, Any]:
    """Run one Hermes turn through ``POST {base}/responses``.

    Returns the same shape the CLI handoff returns (``ok``/``text``/``model``)
    so callers (``_execute_hermes_job_body``, job worker, hermes_check) do not
    need to care which transport ran the work.

    ``dispatched`` says whether the request actually reached the server — the
    caller uses it to decide if a CLI retry is safe (a request that reached the
    server may have run tools, so it must never be silently re-run).
    """
    message = (message or "").strip()
    if not message:
        return {"ok": False, "error": "message is required", "handoff_status": "failed",
                "transport": "http", "dispatched": False}

    if not hermes_api_loopback_ok():
        return {
            "ok": False,
            "error": (
                f"refusing non-loopback Hermes API URL {hermes_api_base_url()!r}; "
                "set HERMES_API_ALLOW_REMOTE=1 to override"
            ),
            "handoff_status": "failed",
            "transport": "http",
            "dispatched": False,
        }

    key = hermes_api_key()
    if not key or len(key) < _KEY_MIN_LEN:
        return {
            "ok": False,
            "error": (
                "Hermes API key missing or too short. Set HERMES_API_KEY (tgcallskill/.env) "
                "or API_SERVER_KEY (profile .env), matching the gateway api_server platform."
            ),
            "handoff_status": "failed",
            "transport": "http",
            "dispatched": False,
        }

    body: dict[str, Any] = {"input": message, "store": bool(store)}
    if instructions:
        body["instructions"] = instructions
    if model:
        body["model"] = model
    if previous_response_id:
        body["previous_response_id"] = previous_response_id

    headers = _headers()
    if session_key:
        # Long-term memory scope — the HTTP analogue of CLI ``--source``.
        headers["X-Hermes-Session-Key"] = session_key[:256]

    url = f"{hermes_api_base_url()}/responses"
    req = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST"
    )

    started = time.time()
    try:
        with urllib.request.urlopen(req, timeout=max(5, int(timeout or 900))) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace") or "{}")
            status_code = resp.status
            session_id = resp.headers.get("X-Hermes-Session-Id") or ""
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8", errors="replace")[:600]
        except Exception:
            pass
        if e.code in (401, 403):
            return {
                "ok": False,
                "error": (
                    f"Hermes API auth failed (http {e.code}). The key must match API_SERVER_KEY "
                    "on the Hermes gateway api_server platform."
                ),
                "handoff_status": "failed",
                "transport": "http",
                "dispatched": False,
            }
        return {
            "ok": False,
            "error": f"Hermes API http {e.code}: {detail or e.reason}",
            "handoff_status": "failed",
            "transport": "http",
            "dispatched": True,
        }
    except TimeoutError:
        return {
            "ok": False,
            "error": f"Hermes API handoff timed out after {timeout} seconds",
            "handoff_status": "timed_out",
            "transport": "http",
            "dispatched": True,
            "elapsed_ms": int((time.time() - started) * 1000),
        }
    except urllib.error.URLError as e:
        reason = getattr(e, "reason", e)
        timed_out = isinstance(reason, (TimeoutError, __import__("socket").timeout))
        return {
            "ok": False,
            "error": (
                f"Hermes API handoff timed out after {timeout} seconds"
                if timed_out
                else f"Hermes API unreachable at {url}: {reason}"
            ),
            "handoff_status": "timed_out" if timed_out else "failed",
            "transport": "http",
            "dispatched": bool(timed_out),
            "elapsed_ms": int((time.time() - started) * 1000),
        }
    except Exception as e:
        return {
            "ok": False,
            "error": f"Hermes API request failed: {type(e).__name__}: {e}",
            "handoff_status": "failed",
            "transport": "http",
            "dispatched": False,
        }

    text = extract_output_text(payload if isinstance(payload, dict) else {})
    status = str((payload or {}).get("status") or "completed")
    ok = bool(text) and status.lower() not in {"failed", "cancelled"}
    result: dict[str, Any] = {
        "ok": ok,
        "text": text[:12000],
        "model": (payload or {}).get("model") or model or "hermes-api-server",
        "transport": "http",
        "dispatched": True,
        "http_status": status_code,
        "response_id": (payload or {}).get("id"),
        "session_id": session_id,
        "usage": (payload or {}).get("usage") or {},
        "elapsed_ms": int((time.time() - started) * 1000),
    }
    if not ok:
        err = (payload or {}).get("error")
        result["error"] = (
            (err.get("message") if isinstance(err, dict) else str(err))
            if err
            else f"Hermes API returned status={status} with no text"
        )
        result["handoff_status"] = "failed"
    return result
