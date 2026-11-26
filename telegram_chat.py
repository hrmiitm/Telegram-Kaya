"""Telegram chat access for the voice agent and Chitragupta.

The bridge owns the Telethon client (one session file, one process), so all
Telegram I/O goes through here:

* the bridge calls ``attach()`` at startup and runs ``outbox_loop()``;
* voice tools (``chat_read``, ``chat_send``, ``chat_send_file``,
  ``recall_calls``) run in worker threads and are scoped to the caller on the
  line (their own chat only);
* Chitragupta, a separate process, sends by dropping JSON into the store's
  ``outbox/`` (see chitragupta_store.CLAUDE_MD).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import chitragupta_store as store

log = logging.getLogger("telecall.chat")

_client = None
_loop: asyncio.AbstractEventLoop | None = None


def attach(client, loop: asyncio.AbstractEventLoop) -> None:
    global _client, _loop
    _client, _loop = client, loop
    store.ensure_layout()


def _max_download_bytes() -> int:
    try:
        return int(float(os.environ.get("CHITRAGUPTA_MAX_DOWNLOAD_MB", "50")) * 1024 * 1024)
    except ValueError:
        return 50 * 1024 * 1024


def _run(coro, timeout: float = 60.0):
    """Run a coroutine on the bridge loop from a worker thread."""
    if _client is None or _loop is None:
        raise RuntimeError("Telegram client not attached (bridge not running?)")
    return asyncio.run_coroutine_threadsafe(coro, _loop).result(timeout)


# --------------------------------------------------------------------------
# Async core (runs on the bridge loop)
# --------------------------------------------------------------------------
async def _record(msg, chat_id: int, download: bool = True) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "id": msg.id,
        "date": msg.date.astimezone().isoformat(timespec="seconds") if msg.date else None,
        "direction": "out" if msg.out else "in",
        "text": msg.message or "",
    }
    f = getattr(msg, "file", None)
    if f is not None:
        name = f.name or f"{msg.id}{f.ext or ''}"
        rec["file_name"] = name
        rec["file_size"] = f.size
        rec["mime"] = f.mime_type
        if download and (f.size or 0) <= _max_download_bytes():
            target = store.person_dir(chat_id) / "files" / f"{msg.id}_{name}"
            if not target.exists():
                try:
                    await msg.download_media(file=str(target))
                except Exception as e:
                    log.info("download failed chat=%s msg=%s err=%s", chat_id, msg.id, e)
            if target.exists():
                rec["file"] = str(target.relative_to(store.root()))
    return rec


async def resolve_target(to: str | int) -> int:
    """Telegram user id from an id, @username, or a phone number in HRM's contacts.

    A bare numeric id only works for users this account has already seen (chats,
    contacts, shared groups); Telegram needs their access hash. We load dialogs
    and contacts once to find it, and otherwise explain what to use instead.
    """
    raw = str(to).strip()
    if raw.lstrip("-").isdigit() and not raw.startswith("+"):
        uid = int(raw)
        try:
            await _client.get_input_entity(uid)
            return uid
        except (ValueError, TypeError):
            pass
        try:
            await _client.get_dialogs(limit=None)  # fills the entity cache
            from telethon.tl.functions.contacts import GetContactsRequest

            await _client(GetContactsRequest(hash=0))
            await _client.get_input_entity(uid)
            return uid
        except (ValueError, TypeError):
            raise ValueError(
                f"Telegram does not know user {uid} from this account yet. Use their "
                "@username or a phone number saved in your contacts, or message them once first."
            ) from None
    try:
        ent = await _client.get_entity(raw)
    except (ValueError, TypeError):
        raise ValueError(
            f"Could not find {raw!r} on Telegram. Phone numbers must be saved in your "
            "Telegram contacts; usernames need the @."
        ) from None
    return int(ent.id)


async def save_profile(chat_id: int) -> None:
    try:
        ent = await _client.get_entity(chat_id)
        name = " ".join(x for x in [getattr(ent, "first_name", None), getattr(ent, "last_name", None)] if x)
        store.save_profile(
            chat_id,
            name=name or None,
            username=getattr(ent, "username", None),
            phone=getattr(ent, "phone", None),
        )
    except Exception as e:
        store.save_profile(chat_id)
        log.info("profile lookup failed chat=%s err=%s", chat_id, e)


async def sync_chat(chat_id: int, limit: int = 50) -> int:
    msgs = await _client.get_messages(chat_id, limit=limit)
    records = [await _record(m, chat_id) for m in reversed(list(msgs))]
    return store.merge_chat(chat_id, records)


async def store_message(msg, chat_id: int) -> dict[str, Any]:
    rec = await _record(msg, chat_id)
    store.merge_chat(chat_id, [rec])
    return rec


async def send(chat_id: int, text: str | None = None, file: str | None = None) -> dict[str, Any]:
    text = (text or "").strip() or None
    if file:
        path = store.inside_root(file)
        if path is None or not path.is_file():
            raise ValueError(f"file not found inside {store.root()}: {file}")
        msg = await _client.send_file(chat_id, str(path), caption=text)
    elif text:
        msg = await _client.send_message(chat_id, text)
    else:
        raise ValueError("nothing to send: give text and/or file")
    if isinstance(msg, list):
        msg = msg[-1]
    rec = await _record(msg, chat_id, download=False)
    if file:
        rec["file"] = str(store.inside_root(file).relative_to(store.root()))
    store.merge_chat(chat_id, [rec])
    return rec


async def outbox_loop(interval: float = 2.0) -> None:
    """Send what Chitragupta drops into outbox/ (JSON: chat_id, text, file)."""
    box = store.outbox_dir()
    while True:
        try:
            for job in sorted(box.glob("*.json")):
                await _send_outbox_item(job)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.info("outbox loop error: %s", e)
        await asyncio.sleep(interval)


async def _send_outbox_item(job: Path) -> None:
    box = job.parent
    try:
        data = json.loads(job.read_text(encoding="utf-8"))
    except Exception:
        # Possibly still being written; retry next pass unless it is stale.
        if time.time() - job.stat().st_mtime < 30:
            return
        data = {"error": "invalid JSON"}
    try:
        if data.get("error"):
            raise ValueError(data["error"])
        chat_id = int(data["chat_id"])
        if not store.is_known_person(chat_id):
            raise ValueError(f"chat_id {chat_id} is not a known person (no people/{chat_id}/)")
        rec = await send(chat_id, data.get("text"), data.get("file"))
        data.update({"sent": store.now_iso(), "message_id": rec.get("id")})
        dest = box / "sent" / job.name
        log.info("outbox sent %s -> chat=%s", job.name, chat_id)
    except Exception as e:
        data.update({"error": str(e)[:500], "failed": store.now_iso()})
        dest = box / "failed" / job.name
        log.info("outbox failed %s: %s", job.name, e)
    dest.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    job.unlink(missing_ok=True)


# --------------------------------------------------------------------------
# Voice tools (worker threads; scoped to the caller on the line)
# --------------------------------------------------------------------------
def _caller_chat_id() -> int:
    from voice_caller_policy import get_active_caller_policy

    pol = get_active_caller_policy() or {}
    if not pol.get("chat_id"):
        raise RuntimeError("no caller on the line")
    return int(pol["chat_id"])


def _brief(rec: dict[str, Any]) -> dict[str, Any]:
    out = {
        "from": "caller" if rec.get("direction") == "in" else "HRM",
        "date": rec.get("date"),
        "text": (rec.get("text") or "")[:1500],
    }
    if rec.get("file_name"):
        out["file"] = rec.get("file") or rec.get("file_name")
    return out


def chat_read(limit: int = 15) -> dict[str, Any]:
    chat_id = _caller_chat_id()
    limit = max(1, min(int(limit or 15), 50))
    try:
        _run(sync_chat(chat_id, limit=max(limit, 20)), timeout=60)
    except Exception as e:
        log.info("chat sync failed chat=%s err=%s", chat_id, e)
    msgs = [_brief(r) for r in store.recent_chat(chat_id, limit)]
    return {"ok": True, "count": len(msgs), "messages": msgs}


def chat_send(text: str) -> dict[str, Any]:
    chat_id = _caller_chat_id()
    rec = _run(send(chat_id, text=text), timeout=60)
    return {"ok": True, "sent": True, "message_id": rec.get("id")}


def chat_send_file(path: str, caption: str | None = None) -> dict[str, Any]:
    chat_id = _caller_chat_id()
    rec = _run(send(chat_id, text=caption, file=path), timeout=180)
    return {"ok": True, "sent": True, "message_id": rec.get("id"), "file": rec.get("file")}


def recall_calls(limit: int = 5) -> dict[str, Any]:
    chat_id = _caller_chat_id()
    calls = list(reversed(store.recall_calls(chat_id, max(1, min(int(limit or 5), 20)))))
    return {
        "ok": True,
        "count": len(calls),
        "order": "most recent first",
        "calls": [
            {"when": c.get("started"), "duration_s": c.get("duration_s"), "summary": c.get("summary"),
             **({"most_recent": True} if i == 0 else {})}
            for i, c in enumerate(calls)
        ],
        "note": "For details from an earlier call, hand off to Chitragupta (it has the full transcripts and audio).",
    }


def set_message_style(style: str) -> dict[str, Any]:
    """Remember how this caller wants Telegram messages formatted (empty = default)."""
    chat_id = _caller_chat_id()
    store.set_message_style(chat_id, style)
    return {"ok": True, "message_style": store.message_style(chat_id)}


TOOL_FUNCS = {
    "chat_read": chat_read,
    "chat_send": chat_send,
    "chat_send_file": chat_send_file,
    "recall_calls": recall_calls,
    "set_message_style": set_message_style,
}


def tool_schemas(schema) -> list[dict[str, Any]]:
    """Build tool schemas with agent_backends._schema (passed in to avoid a cycle)."""
    return [
        schema(
            "chat_read",
            "Read the latest messages in the Telegram chat with the caller on this call "
            "(theirs and yours), including files they sent.",
            {"limit": {"type": "integer", "minimum": 1, "maximum": 50}},
        ),
        schema(
            "chat_send",
            "Send a Telegram text message to the caller on this call. Use for things better "
            "read than heard: links, lists, numbers, addresses, code, long answers. Write it "
            "short and clear in the caller's message style (see MESSAGE STYLE in your "
            "instructions): by default one line saying what it is, then a few bullet points.",
            {"text": {"type": "string"}},
            ["text"],
        ),
        schema(
            "chat_send_file",
            "Send a file to the caller on this call. The path must be inside the Chitragupta "
            "folder (e.g. a file Chitragupta made under work/).",
            {"path": {"type": "string"}, "caption": {"type": "string"}},
            ["path"],
        ),
        schema(
            "set_message_style",
            "Save how this caller wants ALL future Telegram messages formatted, when they ask "
            "for that permanently (e.g. 'always send me a table', 'just one line from now on'). "
            "For a one-off format, just follow it without saving. Empty style = back to default.",
            {"style": {"type": "string", "description": "The format, as a clear instruction."}},
            ["style"],
        ),
        schema(
            "recall_calls",
            "Summaries of earlier calls with this caller, most recent first. Use when they ask what "
            "you talked about before.",
            {"limit": {"type": "integer", "minimum": 1, "maximum": 20}},
        ),
    ]
