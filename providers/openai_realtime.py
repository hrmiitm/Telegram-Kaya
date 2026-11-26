"""OpenAI Realtime provider — pcm16 24 kHz mono both ways.

Docs: https://platform.openai.com/docs/guides/realtime

Voice front-end for Telegram private calls. Deep work goes to Hermes only
(hermes_send / hermes_check) — OpenClaw is not on this path.
"""
from __future__ import annotations
import asyncio
import base64
import json
import logging
import os
import time
from pathlib import Path
from typing import AsyncIterator

import websockets

ROOT = Path(__file__).resolve().parent.parent
log = logging.getLogger("telecall.openai")
EVENT_LOG = ROOT / "recordings" / "tool_events.jsonl"

from .base import Provider

try:
    from agent_backends import (
        CALENDAR_TOOL_SCHEMAS,
        dispatch_tool,
        hermes_check,
        list_running_hermes_jobs,
    )
except Exception:  # calendar tools are optional
    CALENDAR_TOOL_SCHEMAS = []
    dispatch_tool = None
    hermes_check = None
    list_running_hermes_jobs = None

LOCAL_TOOL_NAMES = {"request_call_end"}
# Default voice surface: Hermes handoff + Composio calendar/email (+ hangup).
# Full calendar/memory set still available when VOICE_OPENAI_TOOL_MODE=all|full.
HANDOFF_TOOL_NAMES = {
    "hermes_send",
    "hermes_check",
    "hermes_list_jobs",
    "hermes_list_sessions",
    "get_handoff_status",
    "hangup_job_snapshot",
    "chat_read",
    "chat_send",
    "chat_send_file",
    "recall_calls",
    "task_status",
    "task_cancel",
    "task_amend",
    "set_message_style",
}
# gpt-live-1 is a Live API model (wss://api.openai.com/v1/live/sessions), NOT a
# Realtime model. Putting it in this URL gets invalid_request_error.invalid_model.
# Newest model on wss://api.openai.com/v1/realtime (verified by live handshake).
DEFAULT_REALTIME_MODEL = "gpt-realtime-2.1"

CALL_END_TOOL_SCHEMA = {
    "type": "function",
    "name": "request_call_end",
    "description": (
        "Gracefully end the current Telegram voice call after giving a brief spoken closing. "
        "Use when the owner says bye/goodbye/end the call, or when the conversation is finished. "
        "If Hermes jobs are still lifecycle=active, say once that those tasks CONTINUE after hangup "
        "(not paused/cancelled), then close. Do not use if a finished Hermes result still needs to be spoken."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "reason": {
                "type": "string",
                "description": "Short reason for ending the call, e.g. 'the owner said goodbye'.",
            },
        },
        "additionalProperties": False,
    },
}

SYSTEM_PROMPT = os.environ.get(
    "VOICE_SYSTEM_PROMPT",
    "You are a real-time voice assistant answering a Telegram call. Speak naturally, warmly "
    "and at a brisk pace. "
    "For quick chat and simple questions, answer yourself. For real work - research, current "
    "information, code, files, data, anything multi-step - use hermes_send to hand it to the "
    "background agent with a clear, complete goal; infer this from the request, the caller "
    "does not have to ask. You have no data until a result arrives: never invent facts, "
    "numbers or results. hermes_send returns quickly; while a job runs, say briefly that it "
    "is being worked on and keep the conversation going. Results arrive as system updates: "
    "summarize them in a sentence or two. If a result says ok=false, failed or timed_out, "
    "say it failed. Several jobs can run at once (use different session names or "
    "parallel=true). Use hermes_list_jobs or hermes_check when asked what is running. "
    "Handed-off jobs keep running after the call ends and their results are sent to the "
    "caller by Telegram message; if any are still running when the caller says goodbye, "
    "say so in one short sentence. "
    "When the caller says bye or asks to end the call, give a short closing and use "
    "request_call_end.",
)


def _append_event(event: str, **data) -> None:
    try:
        EVENT_LOG.parent.mkdir(parents=True, exist_ok=True)
        record = {"ts": time.time(), "event": event, **data}
        with EVENT_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
    except Exception:
        pass


def _realtime_speed(policy: dict | None = None) -> float:
    """Global default ~1.08; per-caller override via policy.realtime_speed."""
    try:
        from voice_caller_policy import realtime_speed_for_policy
        return realtime_speed_for_policy(policy, default=1.08)
    except Exception:
        raw = os.environ.get("OPENAI_REALTIME_SPEED", "1.08")
        try:
            speed = float(raw)
        except ValueError:
            log.warning("invalid OPENAI_REALTIME_SPEED=%r; using 1.08", raw)
            return 1.08
        return min(1.5, max(0.25, speed))


def _voice_tool_schemas(policy: dict | None = None) -> list[dict]:
    mode = os.environ.get("VOICE_OPENAI_TOOL_MODE", "handoff_only").strip().lower()
    if mode in {"all", "full"}:
        return [*CALENDAR_TOOL_SCHEMAS, CALL_END_TOOL_SCHEMA]
    # handoff_only (default): only the agent-handoff tools are exposed. Any extra
    # local tools belong to your own deployment and are not part of this package.
    allowed = set(HANDOFF_TOOL_NAMES)
    return [
        schema for schema in CALENDAR_TOOL_SCHEMAS
        if schema.get("name") in allowed
    ] + [CALL_END_TOOL_SCHEMA]


class OpenAIRealtimeProvider:
    name = "openai"
    input_rate = 24000
    output_rate = 24000

    def __init__(self) -> None:
        from .openai_endpoint import openai_bearer

        self.api_key = openai_bearer()  # OPENAI_API_KEY, or LLMFOUNDRY_TOKEN[:project]
        if not self.api_key:
            raise RuntimeError("No credential: set LLMFOUNDRY_TOKEN or OPENAI_API_KEY.")
        self.model = os.environ.get("OPENAI_REALTIME_MODEL", DEFAULT_REALTIME_MODEL)
        self.voice = os.environ.get("OPENAI_REALTIME_VOICE", "alloy")
        self.ws = None
        self._response_active = False
        self._pending_response_create = False
        self._first_message_sent = False
        self._call_end_requested = False
        self._call_end_reason = ""
        self._call_end_spoke_closing = False
        self._call_end_ts = 0.0
        self._call_end_sent = False
        self._tool_work_in_flight = 0
        self._watched_jobs: set[str] = set()
        self._job_watch_task: asyncio.Task | None = None
        self._closing = False
        self._caller_policy: dict | None = None

    def configure_caller(self, policy: dict | None) -> None:
        """Set per-caller agent allowlist / prompt (owner=all agents, other callers=self-only)."""
        self._caller_policy = policy
        try:
            from voice_caller_policy import set_active_caller_policy
            set_active_caller_policy(policy)
        except Exception:
            pass

    def _instructions(self) -> str:
        try:
            from voice_caller_policy import build_system_prompt_for_policy
        except Exception:
            return SYSTEM_PROMPT
        base = SYSTEM_PROMPT
        restricted = bool(self._caller_policy) and self._caller_policy.get("allowed_agents") is not None
        if restricted:
            # Remove the owner-centric direct calendar/email sections for non-owner peers.
            start = base.find("CALENDAR (Composio, direct)")
            if start != -1:
                end_marker = "For anything else actionable"
                end = base.find(end_marker, start)
                if end == -1:
                    end = len(base)
                base = base[:start] + base[end:]
            base += (
                " You do NOT have direct calendar/email tools on this call. "
                "All calendar/email/ERP data access goes through the caller's "
                "allowed agent via hermes_send."
            )
        try:
            from agent_backends import voice_agent_prompt_note
            base += voice_agent_prompt_note()
        except Exception:
            pass
        if os.environ.get("VOICE_VIDEO", "1").strip().lower() not in {"0", "false", "no"}:
            base += (
                "\n\nVIDEO: if the caller turns on their camera or shares their screen, you "
                "receive snapshots of it as images (the newest is what they show now, at most a "
                "few seconds old). Use them whenever the caller refers to what they are showing "
                "('what is this', 'can you see', 'read this'). Do not describe the video unless "
                "asked or relevant. You see still snapshots, not motion. For detailed analysis, "
                "hand off to the background agent: the snapshots are saved in the call folder."
            )
        return build_system_prompt_for_policy(self._caller_policy, base)

    async def open(self) -> None:
        self._closing = False
        # Re-apply policy so hermes_send enforcement sees the active caller.
        if self._caller_policy is not None:
            self.configure_caller(self._caller_policy)
        from .openai_endpoint import describe, realtime_target

        # Via LLM Foundry this mints a short-lived ek_ key and connects straight
        # to api.openai.com (Foundry cannot proxy WebSockets).
        url, headers = await realtime_target(self.model)
        log.info("openai realtime connecting via %s model=%s", describe(), self.model)
        self.ws = await websockets.connect(url, additional_headers=headers)
        await self.ws.send(json.dumps({
            "type": "session.update",
            "session": {
                "type": "realtime",
                "model": self.model,
                "output_modalities": ["audio"],
                "instructions": self._instructions(),
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": self.input_rate},
                        "turn_detection": {
                            "type": "server_vad",
                            "threshold": float(os.environ.get("OPENAI_VAD_THRESHOLD", "0.70")),
                            "prefix_padding_ms": int(os.environ.get("OPENAI_VAD_PREFIX_PADDING_MS", "400")),
                            "silence_duration_ms": int(os.environ.get("OPENAI_VAD_SILENCE_DURATION_MS", "900")),
                            "interrupt_response": True,
                        },
                        "transcription": {"model": "whisper-1"},
                    },
                    "output": {
                        "format": {"type": "audio/pcm", "rate": self.output_rate},
                        "voice": self.voice,
                        "speed": _realtime_speed(self._caller_policy),
                    },
                },
                "tools": _voice_tool_schemas(self._caller_policy),
                "tool_choice": "auto",
            },
        }))
        log.info(
            "openai realtime session opened speed=%s caller=%s",
            _realtime_speed(self._caller_policy),
            (self._caller_policy or {}).get("name"),
        )
        self._job_watch_task = asyncio.create_task(self._watch_hermes_jobs())

    async def send_audio(self, pcm16: bytes) -> None:
        if not self.ws:
            return
        await self.ws.send(json.dumps({
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(pcm16).decode("ascii"),
        }))

    async def queue_first_message(self, *, outbound: bool = False) -> None:
        """Start outbound calls with spoken audio after Telegram is armed.

        Server VAD waits for caller speech by default. For outbound calls we
        need to explicitly create the first model response, otherwise the owner hears
        silence until he speaks and short calls produce no useful transcript.
        """
        if not self.ws or self._first_message_sent:
            return
        self._first_message_sent = True
        if outbound:
            try:
                from voice_caller_policy import default_agent_for_policy
                name = (self._caller_policy or {}).get("greeting_name") or "there"
                agent = default_agent_for_policy(self._caller_policy)
                default_outbound = (
                    f"You placed an outbound call to {name}. "
                    "If system instructions include a Topic and CONTEXT, open by delivering that briefing now "
                    f"(do not wait for them to ask; do not say you will look it up). "
                    f"Otherwise greet briefly and ask how you can help via the {agent} agent. "
                    "Stay within their agent allowlist. Do not invent facts not in instructions."
                )
            except Exception:
                default_outbound = (
                    "Start the outbound call now. Give a short friendly greeting and ask how you can help. "
                    "Do not invent an agenda."
                )
            if (self._caller_policy or {}).get("outbound_task"):
                # Call placed from a call request: open with the intro + its task.
                from voice_caller_policy import build_outbound_first_message
                default_outbound = build_outbound_first_message(self._caller_policy)
                prompt = default_outbound
            else:
                prompt = os.environ.get("VOICE_FIRST_MESSAGE", default_outbound)
        else:
            try:
                from voice_caller_policy import build_inbound_first_message
                default_inbound = build_inbound_first_message(self._caller_policy)
            except Exception:
                default_inbound = (
                    "Give one short friendly greeting and ask what they want to work on. "
                    "Do not mention an agenda unless they provide one."
                )
            prompt = os.environ.get("VOICE_INBOUND_FIRST_MESSAGE", default_inbound)
        await self.ws.send(json.dumps({
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": prompt}],
            },
        }))
        if self._response_active:
            self._pending_response_create = True
        else:
            await self.ws.send(json.dumps({"type": "response.create"}))

    def _maybe_watch_job(self, output: str) -> None:
        try:
            parsed = json.loads(output or "{}")
        except Exception:
            return
        job_id = str(parsed.get("job_id") or "").strip()
        status = str(parsed.get("status") or parsed.get("handoff_status") or "").lower()
        if job_id and status in {"running", "pending"}:
            self._watched_jobs.add(job_id)
            _append_event("hermes_job_watch", job_id=job_id)

    async def _watch_hermes_jobs(self) -> None:
        """Poll Hermes jobs and inject a system update when one finishes (HELM-style)."""
        if not hermes_check:
            return
        poll_s = float(os.environ.get("VOICE_HERMES_JOB_POLL_SECONDS", "5") or "5")
        poll_s = max(2.0, min(poll_s, 30.0))
        while not self._closing and self.ws:
            try:
                await asyncio.sleep(poll_s)
                # Also pick up this caller's jobs started elsewhere (never other callers').
                if list_running_hermes_jobs:
                    try:
                        from agent_backends import _refresh_job_from_disk

                        mine = (self._caller_policy or {}).get("chat_id")
                        for jid in await asyncio.to_thread(list_running_hermes_jobs):
                            if jid in self._watched_jobs:
                                continue
                            job = await asyncio.to_thread(_refresh_job_from_disk, jid) or {}
                            if mine and int(job.get("chat_id") or 0) == int(mine):
                                self._watched_jobs.add(jid)
                    except Exception:
                        pass
                if not self._watched_jobs:
                    continue
                finished: list[str] = []
                for job_id in list(self._watched_jobs):
                    try:
                        data = await asyncio.to_thread(hermes_check, job_id)
                    except Exception as e:
                        log.info("hermes_check poll failed job=%s err=%s", job_id, e)
                        continue
                    status = str(data.get("status") or "").lower()
                    if status in {"running", "pending"}:
                        await self._check_memory_hit(job_id)
                        continue
                    finished.append(job_id)
                    if data.get("retried_as"):
                        # Crashed (out of memory) and restarted automatically: follow the
                        # retry and let Chitragupta tell Kaya.
                        self._watched_jobs.add(str(data["retried_as"]))
                        await self._crash_notice(
                            "my last attempt crashed because it ran out of memory. "
                            "I'm trying again with a lighter approach."
                        )
                        continue
                    if data.get("reported"):
                        continue  # already delivered (e.g. by message)
                    ok = status in {"done", "completed"} or bool(data.get("ok"))
                    report = (
                        str(data.get("text") or "")[:3500]
                        if ok
                        else f"FAILED: {data.get('error') or 'unknown error'}"
                    )
                    await self._announce_hermes_result(job_id, status, report)
                for job_id in finished:
                    self._watched_jobs.discard(job_id)
            except asyncio.CancelledError:
                break
            except Exception as e:
                log.info("hermes job watcher err: %s", e)

    async def add_image(self, jpeg: bytes, note: str = "") -> None:
        """Add a camera/screen snapshot to the conversation (no response triggered).

        Only the newest VOICE_VIDEO_KEEP_IMAGES snapshots stay in the
        conversation; older ones are deleted to keep context and cost small.
        """
        if not self.ws:
            return
        import base64 as _b64

        self._image_seq = getattr(self, "_image_seq", 0) + 1
        item_id = f"img_{int(time.time())}_{self._image_seq}"[:32]
        content = [{"type": "input_image", "image_url": "data:image/jpeg;base64," + _b64.b64encode(jpeg).decode()}]
        if note:
            content.append({"type": "input_text", "text": note})
        try:
            await self.ws.send(json.dumps({
                "type": "conversation.item.create",
                "item": {"id": item_id, "type": "message", "role": "user", "content": content},
            }))
        except Exception as e:
            log.info("add_image failed: %s", e)
            return
        ids = getattr(self, "_image_items", [])
        ids.append(item_id)
        keep = max(1, int(os.environ.get("VOICE_VIDEO_KEEP_IMAGES", "2") or "2"))
        while len(ids) > keep:
            old_id = ids.pop(0)
            try:
                await self.ws.send(json.dumps({"type": "conversation.item.delete", "item_id": old_id}))
            except Exception:
                pass
        self._image_items = ids

    async def clear_images(self) -> None:
        for item_id in getattr(self, "_image_items", []):
            try:
                await self.ws.send(json.dumps({"type": "conversation.item.delete", "item_id": item_id}))
            except Exception:
                pass
        self._image_items = []

    async def notify(self, text: str, respond: bool = True) -> None:
        """Inject a system update into the live conversation (optionally let the model react)."""
        if not self.ws:
            return
        try:
            await self.ws.send(json.dumps({
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": f"[SYSTEM UPDATE - not spoken by the caller] {text}"}],
                },
            }))
            if not respond:
                return
            if self._response_active:
                self._pending_response_create = True
            else:
                await self.ws.send(json.dumps({"type": "response.create"}))
        except Exception as e:
            log.info("notify failed: %s", e)

    def _chitragupta_busy(self) -> bool:
        busy = getattr(self, "external_busy", None)
        return bool(getattr(self, "_chitra_streaming", False) or (busy and busy()))

    def _stop_chitragupta(self, reason: str) -> None:
        """Kaya or the caller is talking: silence Chitragupta now, acknowledge later."""
        if not self._chitragupta_busy():
            return
        self._chitra_cancel = True
        stop = getattr(self, "external_stop", None)
        if stop:
            stop()
        self._chitra_ack_pending = getattr(self, "_chitra_text", "")
        _append_event("chitragupta_interrupted", reason=reason)

    async def _chitragupta_ack(self) -> None:
        """After Kaya's reply: one short line acknowledging Chitragupta's cut-off message."""
        text = getattr(self, "_chitra_ack_pending", "")
        self._chitra_ack_pending = ""
        if not text or not self.ws:
            return
        await asyncio.sleep(0.4)
        if self._response_active:
            self._chitra_ack_pending = text  # Kaya is talking again; try after that
            return
        await self.notify(
            "Chitragupta's spoken message was cut off because you or the caller started "
            f"talking. Its full message: \"{text}\". Now acknowledge it in ONE short "
            "sentence, e.g. 'Got your message, Chitragupta - <the gist>', then stop and "
            "let the caller talk."
        )

    def _chitragupta_voice_ready(self) -> bool:
        if getattr(self, "external_speaker", None) is None:
            return False
        try:
            import chitragupta_voice as cv
        except Exception:
            return False
        return cv.enabled()

    async def _chitragupta_say(self, text: str, job_id: str = "") -> int:
        """Stream ``text`` in Chitragupta's voice into the call. Returns audio bytes sent.

        Chitragupta yields: if Kaya starts speaking or the caller talks, it stops
        at once (see _stop_chitragupta) and Kaya acknowledges the message briefly
        after her reply. A cut-off message still counts as delivered.
        """
        import chitragupta_voice as cv

        speaker = getattr(self, "external_speaker", None)
        if speaker is None or not text.strip():
            return 0
        loop = asyncio.get_running_loop()
        self._chitra_cancel = False
        self._chitra_streaming = True
        self._chitra_text = text

        class _Stopped(Exception):
            pass

        def on_chunk(pcm: bytes) -> None:
            if self._chitra_cancel:
                raise _Stopped()
            loop.call_soon_threadsafe(speaker, pcm, cv.TTS_RATE)

        try:
            sent = await asyncio.to_thread(cv.stream_tts, text, on_chunk)
        except _Stopped:
            sent = 1  # interrupted mid-stream: handled by the acknowledgement
        except Exception as e:
            log.info("chitragupta voice failed job=%s err=%s", job_id, e)
            return 0
        finally:
            self._chitra_streaming = False
        if self._chitra_cancel:
            return max(sent, 1)
        if sent:
            log_fn = getattr(self, "external_log", None)
            if log_fn:
                try:
                    log_fn(text)
                except Exception:
                    pass
            _append_event("chitragupta_spoke", job_id=job_id, chars=len(text), audio_bytes=sent)
        return sent

    async def _crash_notice(self, what: str) -> None:
        """Chitragupta tells Kaya about a crash/retry (or Kaya says it, without the voice)."""
        name = os.environ.get("VOICE_ASSISTANT_NAME", "Kaya") or "Kaya"
        if self._chitragupta_voice_ready():
            for _ in range(25):
                if not self._response_active:
                    break
                await asyncio.sleep(0.2)
            line = f"{name}, {what}"
            await self.notify(f"Chitragupta is telling the caller: \"{line}\" Do not repeat it.", respond=False)
            if await self._chitragupta_say(line, job_id="crash"):
                return
        await self.notify(f"Chitragupta reports: {what} Tell the caller in one short sentence.")

    async def _check_memory_hit(self, job_id: str) -> None:
        """A step inside a running task was killed for memory: mention it once per task."""
        seen = getattr(self, "_memory_hits_announced", set())
        if job_id in seen:
            return
        try:
            from agent_backends import _read_progress

            _, recent = await asyncio.to_thread(_read_progress, job_id, 40)
        except Exception:
            return
        if any(e.get("kind") == "memory_hit" for e in recent):
            seen.add(job_id)
            self._memory_hits_announced = seen
            await self._crash_notice(
                "one step ran out of memory, so I'm redoing it with a lighter approach. "
                "It may take a little longer."
            )

    async def _status_in_chitragupta_voice(self, summary: str) -> None:
        for _ in range(25):  # let any in-progress assistant sentence finish
            if not self._response_active:
                break
            await asyncio.sleep(0.2)
        if not await self._chitragupta_say(summary, job_id="status"):
            # Voice failed: let the assistant say it instead.
            await self.notify(f"Chitragupta could not speak. Tell the caller this status briefly: {summary}")

    async def _speak_as_chitragupta(self, job_id: str, report: str) -> bool:
        """Play the result in Chitragupta's own voice. False = not spoken (fall back)."""
        speaker = getattr(self, "external_speaker", None)
        if speaker is None or not report.strip():
            return False
        try:
            import chitragupta_voice as cv
        except Exception:
            return False
        if not cv.enabled():
            return False
        # Let the assistant finish its current sentence first.
        for _ in range(40):
            if not self._response_active:
                break
            await asyncio.sleep(0.2)
        text, shortened = cv.spoken_text(report)
        if shortened:
            # Long result: the full text goes to the chat; Chitragupta says so.
            try:
                import telegram_chat

                from agent_backends import format_for_telegram

                chat_id = (self._caller_policy or {}).get("chat_id")
                msg = await asyncio.to_thread(format_for_telegram, report, chat_id, "📜 Chitragupta")
                await asyncio.to_thread(telegram_chat.chat_send, msg)
            except Exception as e:
                log.info("full-result message failed job=%s err=%s", job_id, e)
                text = text.replace(cv._env("CHITRAGUPTA_VOICE_MORE", "I've sent you the full details as a message."), "").strip()
        await self.notify(
            "A background task finished. Chitragupta (a separate voice) is now telling the "
            f"caller this directly: \"{text}\". Full result for your reference: {report[:3000]} "
            "Do not repeat what Chitragupta said. Stay quiet until the caller speaks; then "
            "answer follow-ups from the full result.",
            respond=False,
        )
        sent = await self._chitragupta_say(text, job_id=job_id)
        if not sent:
            return False
        try:
            from agent_backends import mark_job_reported

            await asyncio.to_thread(mark_job_reported, job_id, "voice")
        except Exception:
            pass
        return True

    async def _announce_hermes_result(self, job_id: str, status: str, report: str) -> None:
        if not self.ws:
            return
        if status in {"done", "completed"} and await self._speak_as_chitragupta(job_id, report):
            return
        text = (
            f"[SYSTEM UPDATE — not spoken by the user] Background job {job_id} finished ({status}). "
            f"Result:\n{report}\n\nTell the caller the result naturally and briefly."
        )
        try:
            await self.ws.send(json.dumps({
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": text}],
                },
            }))
            if self._response_active:
                self._pending_response_create = True
            else:
                await self.ws.send(json.dumps({"type": "response.create"}))
            _append_event("hermes_job_announced", job_id=job_id, status=status)
            try:
                from agent_backends import mark_job_reported

                await asyncio.to_thread(mark_job_reported, job_id, "voice")
            except Exception:
                pass
        except Exception as e:
            log.info("hermes announce failed job=%s err=%s", job_id, e)

    async def _run_tool(self, call_id: str, name: str, arguments: str) -> None:
        """Dispatch a tool off the recv loop and post the result back.

        dispatch_tool can block (an agent soft-wait). Running it inline
        would freeze the recv loop, so we use a worker thread.
        """
        voiced_status = ""
        try:
            _append_event("realtime_tool_start", call_id=call_id, name=name, args_preview=arguments[:500])
            if name == "request_call_end":
                try:
                    args = json.loads(arguments or "{}")
                except Exception:
                    args = {}
                self._call_end_requested = True
                self._call_end_ts = time.time()
                self._call_end_reason = str(args.get("reason") or "call end requested")[:300]
                self._call_end_spoke_closing = True
                output = json.dumps({
                    "ok": True,
                    "call_end_requested": True,
                    "message": (
                        "Call end acknowledged. Do not say another closing; "
                        "the bridge will end the Telegram call now."
                    ),
                })
            else:
                self._tool_work_in_flight += 1
                try:
                    if not dispatch_tool:
                        output = json.dumps({"ok": False, "error": "tools unavailable"})
                    else:
                        # Bind caller policy for hermes_send allowlist (thread-safe via contextvars).
                        if self._caller_policy is not None:
                            try:
                                from voice_caller_policy import set_active_caller_policy
                                set_active_caller_policy(self._caller_policy)
                            except Exception:
                                pass
                        output = await asyncio.to_thread(dispatch_tool, name, arguments)
                        if name == "hermes_send":
                            self._maybe_watch_job(output)
                        elif name == "task_status" and self._chitragupta_voice_ready():
                            try:
                                summary = str(json.loads(output).get("status_summary") or "")
                            except Exception:
                                summary = ""
                            if summary:
                                voiced_status = summary
                                output = json.dumps({
                                    "ok": True,
                                    "spoken_by_chitragupta": True,
                                    "status_summary": summary,
                                    "note": "Chitragupta is telling the caller this right now in its own "
                                            "voice. Do not repeat it; wait for the caller.",
                                })
                finally:
                    self._tool_work_in_flight = max(0, self._tool_work_in_flight - 1)
            _append_event("realtime_tool_done", call_id=call_id, name=name, output_preview=output[:700])
        except Exception as e:
            log.info("tool dispatch failed name=%s err=%s", name, e)
            output = json.dumps({"ok": False, "error": f"tool {name} failed: {e}"})
            _append_event("realtime_tool_error", call_id=call_id, name=name, error=str(e)[:500])
        if not self.ws:
            return
        try:
            await self.ws.send(json.dumps({
                "type": "conversation.item.create",
                "item": {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": output,
                },
            }))
            if voiced_status:
                # No response from the assistant: Chitragupta answers in its own voice.
                asyncio.create_task(self._status_in_chitragupta_voice(voiced_status))
                return
            if self._response_active:
                self._pending_response_create = True
            else:
                await self.ws.send(json.dumps({"type": "response.create"}))
        except Exception as e:
            log.info("tool result send failed name=%s err=%s", name, e)

    async def _flush_pending_response_create(self) -> None:
        if not (self.ws and self._pending_response_create and not self._response_active):
            return
        self._pending_response_create = False
        try:
            await self.ws.send(json.dumps({"type": "response.create"}))
        except Exception as e:
            log.info("pending response.create failed: %s", e)
            self._pending_response_create = True

    async def recv(self) -> AsyncIterator[dict]:
        assert self.ws is not None
        tool_calls = {}
        dispatched: set[str] = set()
        tasks: set[asyncio.Task] = set()

        def _dispatch(call_id: str, name: str, arguments: str) -> None:
            if not (self.ws and call_id and name):
                return
            if name not in LOCAL_TOOL_NAMES and not dispatch_tool:
                return
            if call_id in dispatched:
                return
            dispatched.add(call_id)
            _append_event(
                "realtime_tool_dispatch",
                call_id=call_id,
                name=name,
                args_preview=arguments[:500],
            )
            task = asyncio.create_task(self._run_tool(call_id, name, arguments))
            tasks.add(task)
            task.add_done_callback(tasks.discard)

        async for msg in self.ws:
            d = json.loads(msg)
            t = d.get("type", "")
            if t == "response.created":
                self._response_active = True
            elif t in ("response.done", "response.cancelled"):
                self._response_active = False
                # Deliberately NOT gated on _tool_work_in_flight. A long
                # hermes_send soft-wait (~90s) used to pin the call open long
                # after the owner said "hang up". Handed-off jobs CONTINUE after
                # hangup by contract, so in-flight tool work must never delay
                # the hangup.
                if self._call_end_requested and self._call_end_spoke_closing:
                    self._call_end_sent = True
                    self._call_end_requested = False
                    self._call_end_spoke_closing = False
                    yield {"type": "end_call", "reason": self._call_end_reason}
                await self._flush_pending_response_create()
                if (
                    t == "response.done"
                    and getattr(self, "_chitra_ack_pending", "")
                    and (d.get("response") or {}).get("status") == "completed"
                    and not self._pending_response_create
                ):
                    asyncio.create_task(self._chitragupta_ack())
            elif t in ("response.audio.delta", "response.output_audio.delta"):
                self._response_active = True
                self._stop_chitragupta("kaya")
                yield {"type": "audio", "pcm": base64.b64decode(d["delta"])}
            elif t == "input_audio_buffer.speech_started":
                self._stop_chitragupta("caller")
                yield {"type": "interrupt"}
            elif t == "conversation.item.input_audio_transcription.completed":
                yield {"type": "user_text", "text": d.get("transcript", "")}
            elif t in ("response.audio_transcript.done", "response.output_audio_transcript.done"):
                text = d.get("transcript", "")
                if self._call_end_requested and text:
                    self._call_end_spoke_closing = True
                yield {"type": "agent_text", "text": text}
            elif t in ("response.function_call_arguments.delta", "response.tool_call_arguments.delta"):
                call_id = d.get("call_id") or d.get("item_id")
                if call_id:
                    entry = tool_calls.setdefault(call_id, {"name": d.get("name", ""), "arguments": ""})
                    entry["arguments"] += d.get("delta", "")
            elif t in ("response.function_call_arguments.done", "response.tool_call_arguments.done"):
                call_id = d.get("call_id") or d.get("item_id")
                name = d.get("name") or tool_calls.get(call_id, {}).get("name")
                arguments = d.get("arguments") or tool_calls.get(call_id, {}).get("arguments", "{}")
                _dispatch(call_id, name, arguments)
            elif t == "response.output_item.done":
                item = d.get("item") or {}
                if item.get("type") in ("function_call", "tool_call"):
                    call_id = item.get("call_id") or item.get("id")
                    name = item.get("name")
                    arguments = item.get("arguments") or "{}"
                    _dispatch(call_id, name, arguments)
            elif t == "error":
                err = d.get("error", d)
                if isinstance(err, dict) and err.get("code") == "conversation_already_has_active_response":
                    self._response_active = True
                    self._pending_response_create = True
                yield {"type": "error", "error": d.get("error", d)}

    async def close(self) -> None:
        self._closing = True
        if self._job_watch_task:
            self._job_watch_task.cancel()
            try:
                await self._job_watch_task
            except (Exception, asyncio.CancelledError):
                pass
            self._job_watch_task = None
        if self.ws:
            try:
                await self.ws.close()
            except Exception:
                pass
            self.ws = None
