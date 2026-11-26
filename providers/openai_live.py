"""OpenAI GPT-Live provider — the Live API, not the Realtime API.

gpt-live-1 is *not* a Realtime model. It is served by the Live API
(wss://api.openai.com/v1/live/sessions) and is a full-duplex voice model that
**delegates reasoning and tool use to a backend agent** while it keeps running
the spoken conversation.

We use **Responses delegation**: gpt-live-1 talks; a backend Responses model
(default gpt-5.6-terra) plans and calls the Hermes tool surface
(hermes_send / hermes_check / hangup_job_snapshot / request_call_end /
Composio calendar+email). This process executes those functions and hands the
results back with `response.item.create` + `response.create`.

That split is the point: the voice layer owns the conversation, and the backend
gets the full Hermes capability set — same tool schemas the Realtime path used,
so `dispatch_tool` and the caller allowlist are reused unchanged.

Docs:
  getting started : https://developers.openai.com/api/docs/guides/live
  delegation      : https://developers.openai.com/api/docs/guides/live-delegation
  websockets      : https://developers.openai.com/api/docs/guides/voice-websockets?api=live
  sessions        : https://developers.openai.com/api/docs/guides/live-conversations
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

from .base import Provider
from .openai_endpoint import (
    describe as _endpoint_desc,
    openai_auth_headers,
    openai_bearer,
    openai_ws_url,
    using_llmfoundry,
)
from .openai_realtime import (
    LOCAL_TOOL_NAMES,
    SYSTEM_PROMPT,
    _append_event,
    _voice_tool_schemas,
)

try:
    from hermes_api_client import hermes_api_run
except Exception:  # Hermes API client is optional (CLI handoff still works)
    hermes_api_run = None

try:
    from agent_backends import dispatch_tool, hermes_check, list_running_hermes_jobs
except Exception:  # agent tools are optional
    dispatch_tool = None
    hermes_check = None
    list_running_hermes_jobs = None

log = logging.getLogger("telecall.openai_live")

LIVE_WS_PATH = "/live/sessions"  # appended to the configured OpenAI base URL

# Short prompt for the *voice* model: conversation style + when to delegate.
# Detailed business rules and tool workflows live in the backend prompt.
LIVE_INSTRUCTIONS = os.environ.get(
    "OPENAI_LIVE_INSTRUCTIONS",
    "You are the backend agent, a calm, friendly voice assistant answering a Telegram private "
    "call with the owner. Speak warmly and naturally, at a brisk but unhurried pace. Be "
    "clear and direct, not overly cheerful. If the owner is frustrated, acknowledge it "
    "briefly and focus on the next helpful step.\n\n"
    "Backchannel policy: Use moderate backchannels. Acknowledge naturally without "
    "competing with the main response.\n\n"
    "Interruption policy: Stop speaking when the user interrupts. Listen to what "
    "they say.\n\n"
    "Delegation policy:\n"
    "Backend tools:\n"
    "- Hermes agent handoff: start background work on a named agent (one of the configured agents) for planning, code, files, "
    "research, ERP/CRM and multi-step tasks; also check on jobs already started.\n"
    "- Calendar: read the schedule and create solo focus blocks (Asia/Singapore).\n"
    "- Email (read-only): search Gmail and NTU/work Outlook.\n"
    "- Web search: current information from the web.\n\n"
    "Delegate to the backend when:\n"
    "- The request needs real information or changes something: schedule, email, "
    "ERP, research, code, files, or any multi-step task.\n"
    "- the owner asks about a job or task already handed off.\n"
    "- A correction changes work already requested.\n\n"
    "Do not delegate to the backend when:\n"
    "- the owner greets you, makes small talk, or asks you to repeat a result you already have.\n"
    "- You need a brief clarification to understand the request.\n\n"
    "Delegate before giving an answer that depends on backend work. Do not guess "
    "the result while waiting.\n"
    "Never invent a fact or claim an action succeeded before the backend confirms "
    "it. If the backend says a task is still running, say so briefly and that it "
    "keeps running and will report back, even after the call ends.",
)

# Preamble the docs recommend putting in front of an existing text-agent prompt.
VOICE_CONTEXT_PREAMBLE = (
    "## Voice conversation context\n"
    "You are helping an assistant in a live voice conversation. Transcripts can "
    "contain mistakes, unfinished phrases, and later corrections. Use the latest "
    "context and verified records. If a needed detail is still unclear, ask for "
    "that detail instead of guessing.\n\n"
    "## Task instructions\n"
)
VOICE_CONTEXT_FOOTER = (
    "\n\n## Return the result\n"
    "Return the relevant facts, whether the task is complete, and what comes next. "
    "Use confirmed values. Do not invent a successful action. Keep the answer short "
    "enough to be spoken aloud and do not use markdown."
)

# Prompt sent to the Hermes agent for a client delegation. GPT-Live gives us only
# delegation metadata (no task text), so the request is assembled from the
# transcript we own.
CLIENT_DELEGATION_PROMPT = os.environ.get(
    "OPENAI_LIVE_DELEGATION_PROMPT",
    "Live voice call with the owner. You are the backend agent behind the voice layer, and "
    "your answer is read aloud, so write for speech.\n\n"
    "Rules:\n"
    "- Answer in at most three short sentences, plain text. No markdown, no lists, no "
    "preamble, no reasoning steps.\n"
    "- Make the MINIMUM number of tool calls needed. Do NOT load skills, do NOT browse, "
    "and do NOT search session history unless the request is explicitly about past "
    "conversations. A slow answer is worse than a short one — the caller is waiting "
    "in silence.\n"
    "- Lead with the answer.\n"
    "- Never invent values. If you cannot get the data, say so plainly.\n"
    "- If the work genuinely needs longer than a minute, say it is still running and "
    "that it continues after the call.\n\n"
    "## Caller's request\n{task}\n\n"
    "## What the caller has already heard\n{context}",
)


class OpenAILiveProvider(Provider):
    name = "openai_live"

    def __init__(self) -> None:
        rate = int(os.environ.get("OPENAI_LIVE_RATE", "24000") or "24000")
        self.input_rate = rate
        self.output_rate = rate
        self.model = os.environ.get("OPENAI_LIVE_MODEL", "gpt-live-1.1").strip() or "gpt-live-1.1"
        self.backend_model = (
            os.environ.get("OPENAI_LIVE_DELEGATION_MODEL", "gpt-5.6-terra").strip()
            or "gpt-5.6-terra"
        )
        self.voice = (
            os.environ.get("OPENAI_LIVE_VOICE")
            or os.environ.get("OPENAI_REALTIME_VOICE")
            or "marin"
        ).strip()
        # Default to responses delegation; "client" is accepted by the API but
        # this process only implements the Responses tool loop.
        self.delegation_mode = os.environ.get("OPENAI_LIVE_DELEGATION", "responses").strip().lower()
        self.api_key = openai_bearer()  # OPENAI_API_KEY, or LLMFOUNDRY_TOKEN[:project]
        self.ws = None
        self._closing = False
        self._first_message_sent = False
        self._started = False
        self._caller_policy: dict | None = None
        self._job_watch_task: asyncio.Task | None = None
        self._watched_jobs: set[str] = set()
        self._call_end_requested = False
        self._call_end_reason = "call end requested"
        self._call_end_spoke_closing = False
        self._call_end_ts = 0.0
        self._end_call_sent = False
        self._last_agent_speech_ts = 0.0
        # Client delegation: GPT-Live hands the task straight to the Hermes agent
        # (delegation.type == "client"), so this process owns the context and
        # returns the agent's answer to be spoken.
        self._user_fragments: list[tuple[float, str]] = []
        self._agent_fragments: list[tuple[float, str]] = []
        self._user_watermark = 0
        self._prev_response_id: str | None = None
        self._delegation_tasks: set[asyncio.Task] = set()
        self._hermes_session_key = (
            os.environ.get("OPENAI_LIVE_SESSION_KEY")
            or os.environ.get("VOICE_HERMES_SESSION_KEY")
            or "voice-live-hermes"
        ).strip()
        # Tool plumbing: calls still awaiting a submitted function_call_output.
        self._open_calls: set[str] = set()
        self._submitted_calls: set[str] = set()
        self._tool_tasks: set[asyncio.Task] = set()
        self._inflight_tools = 0
        self._continue_pending = False
        self._last_agent_audio_ts = 0.0
        self._last_interrupt_ts = 0.0
        self._barge_in_cues = os.environ.get("OPENAI_LIVE_BARGE_IN_CUES", "0") in ("1", "true", "yes")
        self._event_seq = 0

    # ------------------------------------------------------------------ helpers
    def _event_id(self, prefix: str) -> str:
        self._event_seq += 1
        return f"{prefix}_{self._event_seq}"

    def configure_caller(self, policy: dict | None) -> None:
        """Per-caller agent allowlist / prompt (owner=all agents, other callers=self-only)."""
        self._caller_policy = policy
        try:
            from voice_caller_policy import set_active_caller_policy

            set_active_caller_policy(policy)
        except Exception:
            pass

    def _voice_prompt(self) -> str:
        base = LIVE_INSTRUCTIONS
        if self.delegation_mode in ("client", "hermes", "agent"):
            # In client delegation the backend IS the Hermes agent on this call
            # (the backend agent) — there is no separate "route to a named agent" step, so
            # don't describe tools the voice layer no longer has.
            base = "\n".join(
                "- the backend agent, your Hermes agent backend: the owner's calendar, email, "
                "ERP data, research, code, files, and any multi-step task."
                if ln.startswith("- Hermes agent handoff:") else ln
                for ln in base.splitlines()
            )
            # Meta questions ("how are you getting that?") were burning a whole
            # delegation round-trip and leaving the caller in filler. Teach the
            # voice layer its own wiring so it just answers.
            base = base.replace(
                "- You need a brief clarification to understand the request.",
                "- You need a brief clarification to understand the request.\n"
                "- The question is about how you work, what backs you, or how you got an "
                "earlier answer — answer it yourself from 'How you are wired'.",
            )
            base += (
                "\n\nHow you are wired — answer questions about this yourself, never delegate them:\n"
                f"- Your voice is OpenAI {self.model} on the Live API, full duplex, voice {self.voice}.\n"
                "- Real work is handed to your Hermes agent backend, the backend agent, over the Hermes "
                "gateway responses endpoint. the backend agent runs its own tools: calendar and email via "
                "the Composio GoogleSuper connector, plus ERP, research, code and files.\n"
                "- A delegated answer takes roughly five to twenty seconds (it is a couple of "
                "API round-trips). While one is in flight say at most ONE short line such as "
                "'one moment', then stop talking until the result arrives — never narrate the "
                "wait twice, and never fill the pause with chit-chat.\n"
            )
        restricted = bool(self._caller_policy) and self._caller_policy.get("allowed_agents") is not None
        if restricted:
            base += (
                " This caller's agent allowlist is restricted; the backend enforces it. "
                "Never claim work was routed to an agent outside their allowlist."
            )
        try:
            from voice_caller_policy import build_system_prompt_for_policy

            return build_system_prompt_for_policy(self._caller_policy, base)
        except Exception:
            return base

    def _backend_prompt(self) -> str:
        """Backend (Responses) prompt — this is where Hermes capability lives."""
        base = SYSTEM_PROMPT
        restricted = bool(self._caller_policy) and self._caller_policy.get("allowed_agents") is not None
        if restricted:
            start = base.find("CALENDAR (Composio, direct)")
            if start != -1:
                end = base.find("For anything else actionable", start)
                base = base[:start] + base[end if end != -1 else len(base):]
            base += (
                " You do NOT have direct calendar/email tools for this caller. "
                "All calendar/email/ERP data access goes through the caller's "
                "allowed agent via hermes_send."
            )
        try:
            from voice_caller_policy import build_system_prompt_for_policy

            base = build_system_prompt_for_policy(self._caller_policy, base)
        except Exception:
            pass
        return VOICE_CONTEXT_PREAMBLE + base + VOICE_CONTEXT_FOOTER

    def _delegation_tools(self) -> list[dict]:
        """Function tools the backend may call (Responses supports function + web_search)."""
        tools: list[dict] = list(_voice_tool_schemas(self._caller_policy))
        if os.environ.get("OPENAI_LIVE_WEB_SEARCH", "1") not in ("0", "false", "no"):
            tools.append({"type": "web_search"})
        return tools

    # -------------------------------------------------------------------- open
    async def open(self) -> None:
        self._closing = False
        self._started = False
        self._first_message_sent = False
        self._open_calls.clear()
        self._submitted_calls.clear()
        self._continue_pending = False
        if self._caller_policy is not None:
            self.configure_caller(self._caller_policy)

        if not self.api_key:
            raise RuntimeError(
                "No credential: set LLMFOUNDRY_TOKEN or OPENAI_API_KEY — cannot open a Live session."
            )
        if using_llmfoundry():
            raise RuntimeError(
                "GPT-Live cannot run through LLM Foundry: Foundry does not proxy the "
                "/live/sessions WebSocket and the Live API rejects ek_ client secrets. "
                "Use VOICE_PROVIDER=openai (gpt-realtime via Foundry), or clear "
                "LLMFOUNDRY_TOKEN and set OPENAI_API_KEY for GPT-Live."
            )

        log.info("live session connecting via %s model=%s", _endpoint_desc(), self.model)
        self.ws = await websockets.connect(
            openai_ws_url(LIVE_WS_PATH),  # no query parameters on the Live socket
            additional_headers=openai_auth_headers(),
            max_size=None,
        )

        if self.delegation_mode in ("client", "hermes", "agent"):
            # GPT-Live hands work straight to our own harness. The harness IS the
            # Hermes agent (the backend agent) reached over the gateway api_server /responses
            # endpoint — no OpenAI backend model, no extra hop.
            delegation: dict = {"type": "client"}
        else:
            delegation = {
                "type": "responses",
                "responses": {
                    "model": self.backend_model,
                    "instructions": self._backend_prompt(),
                    "tools": self._delegation_tools(),
                    "tool_choice": os.environ.get("OPENAI_LIVE_TOOL_CHOICE", "auto"),
                    "parallel_tool_calls": os.environ.get("OPENAI_LIVE_PARALLEL_TOOLS", "true")
                    not in ("0", "false", "no"),
                },
            }
            if os.environ.get("OPENAI_LIVE_FAST_MODE", "").strip() in ("1", "true", "yes"):
                delegation["responses"]["service_tier"] = "priority"

        session = {
            "model": self.model,
            "instructions": self._voice_prompt(),
            "audio": {
                "format": {"type": "audio/pcm", "rate": self.input_rate},
                "output": {"voice": self.voice},
            },
            "delegation": delegation,
        }

        await self.ws.send(json.dumps({
            "type": "session.start",
            "event_id": self._event_id("start"),
            "session": session,
        }))

        # `session.start` must be answered before audio/commands may be sent.
        deadline = time.time() + float(os.environ.get("OPENAI_LIVE_START_TIMEOUT", "30") or "30")
        while time.time() < deadline:
            try:
                raw = await asyncio.wait_for(self.ws.recv(), timeout=max(1.0, deadline - time.time()))
            except asyncio.TimeoutError:
                break
            msg = json.loads(raw)
            t = msg.get("type", "")
            if t == "session.started":
                self._started = True
                sess = msg.get("session", {}) or {}
                # Report what actually backs this session — in client mode the
                # backend is the Hermes agent, NOT the responses-mode model
                # (logging backend_model there was misleading).
                backend_desc = (
                    f"hermes-agent:{self._hermes_session_key}"
                    if self.delegation_mode in ("client", "hermes", "agent")
                    else f"responses:{self.backend_model}"
                )
                log.info(
                    "openai live session started id=%s model=%s voice=%s delegation=%s backend=%s",
                    sess.get("id"), sess.get("model") or self.model, self.voice,
                    self.delegation_mode, backend_desc,
                )
                _append_event(
                    "live_session_started",
                    session_id=sess.get("id"),
                    model=sess.get("model") or self.model,
                    voice=self.voice,
                    delegation_mode=self.delegation_mode,
                    backend=backend_desc,
                    audio_rate=self.input_rate,
                )
                break
            if t == "error":
                err = msg.get("error", msg)
                raise RuntimeError(f"Live session.start rejected: {err}")

        if not self._started:
            raise RuntimeError("Live session did not reach session.started within timeout.")

        self._job_watch_task = asyncio.create_task(self._watch_hermes_jobs())

    # -------------------------------------------------------------------- audio
    async def send_audio(self, pcm16: bytes) -> None:
        if not (self.ws and self._started):
            return
        await self.ws.send(json.dumps({
            "type": "session.input_audio.append",
            "audio": base64.b64encode(pcm16).decode("ascii"),
        }))

    # ---------------------------------------------------------------- greeting
    async def queue_first_message(self, *, outbound: bool = False) -> None:
        """Ask GPT-Live to open the call.

        Live has no Realtime-style response.create voice turn; the greeting is
        requested with `session.instructions.append` (delegation_id null) plus a
        short `session.commentary.append` to prompt it to begin.
        """
        if not (self.ws and self._started) or self._first_message_sent:
            return
        self._first_message_sent = True

        if outbound:
            try:
                from voice_caller_policy import default_agent_for_policy

                name = (self._caller_policy or {}).get("greeting_name") or "there"
                agent = default_agent_for_policy(self._caller_policy)
                prompt = (
                    f"You placed an outbound call to {name}. "
                    "If system instructions include a Topic and CONTEXT, open by delivering that "
                    "briefing now — do not wait for them to ask and do not say you will look it up. "
                    f"Otherwise greet briefly and ask how you can help via the {agent} agent. "
                    "Stay within their agent allowlist. Do not invent facts not in the instructions."
                )
            except Exception:
                prompt = (
                    "Start the outbound call now. Give a short friendly greeting and ask how you "
                    "can help. Do not invent an agenda."
                )
            prompt = os.environ.get("VOICE_FIRST_MESSAGE", prompt)
        else:
            try:
                from voice_caller_policy import build_inbound_first_message

                prompt = build_inbound_first_message(self._caller_policy)
            except Exception:
                prompt = (
                    "Give one short friendly greeting and ask what they want to work on. "
                    "Do not mention an agenda unless they provide one."
                )
            prompt = os.environ.get("VOICE_INBOUND_FIRST_MESSAGE", prompt)

        try:
            await self.ws.send(json.dumps({
                "type": "session.instructions.append",
                "event_id": self._event_id("greet"),
                "delegation_id": None,
                "content": prompt,
            }))
            await self.ws.send(json.dumps({
                "type": "session.commentary.append",
                "event_id": self._event_id("begin"),
                "delegation_id": None,
                "content": "Begin the conversation now, following the instructions provided.",
            }))
            _append_event("live_first_message_queued", outbound=bool(outbound))
        except Exception as e:
            log.info("live first message failed: %s", e)

    # ------------------------------------------------------------------- recv
    async def recv(self) -> AsyncIterator[dict]:
        assert self.ws is not None
        tool_calls: dict[str, dict] = {}
        dispatched: set[str] = set()

        def _dispatch(
            call_id: str | None, name: str | None, arguments: str, delegation_id: str | None
        ) -> None:
            if not call_id or not name:
                return
            if not (self.ws and call_id and name):
                return
            if name not in LOCAL_TOOL_NAMES and not dispatch_tool:
                return
            if call_id in dispatched:
                return
            dispatched.add(call_id)
            self._open_calls.add(call_id)
            _append_event(
                "live_tool_dispatch",
                call_id=call_id,
                name=name,
                delegation_id=delegation_id,
                args_preview=arguments[:500],
            )
            task = asyncio.create_task(self._run_tool(call_id, name, arguments))
            self._tool_tasks.add(task)
            task.add_done_callback(self._tool_tasks.discard)

        async for raw in self.ws:
            d = json.loads(raw)
            t = d.get("type", "")

            # Hangup. Once the closing has been spoken (or the hard grace
            # expires), tell the bridge to end the Telegram call. In-flight
            # handed-off Hermes jobs deliberately do NOT block this — they
            # continue after hangup by contract. (Missing entirely in the first
            # cut of this provider: request_call_end was acked but nothing ever
            # took the call down.)
            if self._call_end_requested and not self._end_call_sent:
                now_c = time.time()
                spoke_after = self._last_agent_speech_ts > self._call_end_ts
                quiet = now_c - max(self._call_end_ts, self._last_agent_speech_ts)
                grace = float(os.environ.get("OPENAI_LIVE_CALL_END_GRACE", "2.0") or "2.0")
                hard = float(os.environ.get("OPENAI_LIVE_CALL_END_HARD", "8.0") or "8.0")
                if (spoke_after and quiet > grace) or (now_c - self._call_end_ts) > hard:
                    self._end_call_sent = True
                    _append_event("live_end_call", reason=self._call_end_reason)
                    yield {"type": "end_call", "reason": self._call_end_reason}

            if t == "session.output_audio.delta":
                self._last_agent_audio_ts = time.time()
                self._interrupted_turn = False
                yield {"type": "audio", "pcm": base64.b64decode(d["delta"])}

            elif t == "session.output_transcript.delta":
                text = d.get("delta", "")
                if text:
                    self._last_agent_speech_ts = time.time()
                    self._agent_fragments.append((time.time(), text))
                    if self._call_end_requested:
                        self._call_end_spoke_closing = True
                    yield {"type": "agent_text", "text": text}

            elif t == "session.input_transcript.delta":
                text = d.get("delta", "")
                if text:
                    # GPT-Live is full duplex and handles barge-in server-side, so
                    # these transcript cues are OFF by default. Guessing from
                    # transcript fragments clears locally buffered audio far too
                    # eagerly and chops the assistant mid-sentence.
                    if self._barge_in_cues:
                        now = time.time()
                        if (
                            (now - self._last_agent_audio_ts) < 1.2
                            and (now - self._last_interrupt_ts) > 2.5
                        ):
                            self._last_interrupt_ts = now
                            yield {"type": "interrupt"}
                    yield {"type": "user_text", "text": text}
                    self._user_fragments.append((time.time(), text))

            elif t == "session.delegation.created":
                deleg = d.get("delegation", {}) or {}
                delegation_id = deleg.get("id")
                target = deleg.get("target")
                _append_event(
                    "live_delegation_created",
                    delegation_id=delegation_id,
                    target=target,
                    offset_ms=d.get("offset_ms"),
                )
                if str(target or "") == "client" and delegation_id:
                    task = asyncio.create_task(self._run_client_delegation(delegation_id))
                    self._delegation_tasks.add(task)
                    task.add_done_callback(self._delegation_tasks.discard)

            elif t == "response.event":
                nested = d.get("event", {}) or {}
                et = nested.get("type", "")
                delegation_id = d.get("delegation_id")
                if et == "response.output_item.done":
                    item = nested.get("item") or {}
                    if item.get("type") in ("function_call", "tool_call"):
                        call_id = item.get("call_id") or item.get("id")
                        _dispatch(call_id, item.get("name"), item.get("arguments") or "{}", delegation_id)
                elif et in ("response.function_call_arguments.done", "response.tool_call_arguments.done"):
                    call_id = nested.get("call_id") or nested.get("item_id")
                    known = tool_calls.get(call_id, {})
                    _dispatch(
                        call_id,
                        nested.get("name") or known.get("name"),
                        nested.get("arguments") or known.get("arguments", "{}"),
                        delegation_id,
                    )
                elif et in ("response.function_call_arguments.delta", "response.tool_call_arguments.delta"):
                    call_id = nested.get("call_id") or nested.get("item_id")
                    if call_id:
                        entry = tool_calls.setdefault(call_id, {"name": "", "arguments": ""})
                        entry["name"] = nested.get("name") or entry["name"]
                        entry["arguments"] += nested.get("delta", "")
                elif et in ("response.completed", "response.done", "response.incomplete"):
                    _append_event("live_backend_response_done", delegation_id=delegation_id)
                    if not self._open_calls and not self._inflight_tools:
                        self._continue_pending = False

            elif t == "session.usage.updated":
                usage = d.get("usage", {}) or {}
                log.debug("live usage seconds=%s ratio=%s", usage.get("seconds"),
                          (d.get("context_window") or {}).get("usage_ratio"))

            elif t == "session.closed":
                usage = d.get("usage", {}) or {}
                _append_event("live_session_closed", reason=d.get("reason"), usage=usage)
                log.info("live session closed reason=%s usage=%s", d.get("reason"), usage)
                yield {"type": "end_call", "reason": str(d.get("reason") or "live session closed")}
                return

            elif t == "error":
                err = d.get("error", d)
                code = err.get("code") if isinstance(err, dict) else None
                _append_event("live_error", code=code, message=str(err)[:800])
                log.info("live error code=%s err=%s", code, err)
                yield {"type": "error", "error": err}

    # ------------------------------------------------------------ tool plumbing
    async def _run_tool(self, call_id: str, name: str, arguments: str) -> None:
        """Execute one delegated function call, then continue the backend response."""
        try:
            _append_event("live_tool_start", call_id=call_id, name=name, args_preview=arguments[:500])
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
                self._inflight_tools += 1
                try:
                    if not dispatch_tool:
                        output = json.dumps({"ok": False, "error": "tools unavailable"})
                    else:
                        if self._caller_policy is not None:
                            try:
                                from voice_caller_policy import set_active_caller_policy

                                set_active_caller_policy(self._caller_policy)
                            except Exception:
                                pass
                        output = await asyncio.to_thread(dispatch_tool, name, arguments)
                        if name == "hermes_send":
                            self._maybe_watch_job(output)
                finally:
                    self._inflight_tools = max(0, self._inflight_tools - 1)
            _append_event("live_tool_done", call_id=call_id, name=name, output_preview=output[:700])
        except Exception as e:
            log.info("live tool dispatch failed name=%s err=%s", name, e)
            output = json.dumps({"ok": False, "error": f"tool {name} failed: {e}"})
            _append_event("live_tool_error", call_id=call_id, name=name, error=str(e)[:500])

        if not self.ws:
            return
        try:
            await self.ws.send(json.dumps({
                "type": "response.item.create",
                "event_id": self._event_id("toolresult"),
                "item": {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": output,
                },
            }))
            self._open_calls.discard(call_id)
            self._submitted_calls.add(call_id)
            # Continue only once every collected call has a submitted result.
            asyncio.create_task(self._maybe_continue())
        except Exception as e:
            log.info("live tool result send failed name=%s err=%s", name, e)

    async def _maybe_continue(self) -> None:
        """Submit results before continuing; debounce so parallel calls batch."""
        if self._continue_pending:
            return
        self._continue_pending = True
        try:
            await asyncio.sleep(float(os.environ.get("OPENAI_LIVE_CONTINUE_DEBOUNCE", "0.25") or "0.25"))
            if self._open_calls or self._inflight_tools:
                return
            if not self.ws:
                return
            await self.ws.send(json.dumps({
                "type": "response.create",
                "event_id": self._event_id("continue"),
            }))
            _append_event("live_backend_response_continued", submitted=len(self._submitted_calls))
        except Exception as e:
            log.info("live response.create failed: %s", e)
        finally:
            self._continue_pending = False

    # ------------------------------------------------------- hermes job watcher
    def _maybe_watch_job(self, output: str) -> None:
        try:
            parsed = json.loads(output or "{}")
        except Exception:
            return
        job_id = str(parsed.get("job_id") or "").strip()
        status = str(parsed.get("status") or parsed.get("handoff_status") or "").lower()
        if job_id and status in {"running", "pending"}:
            self._watched_jobs.add(job_id)
            _append_event("live_hermes_job_watch", job_id=job_id)

    async def _watch_hermes_jobs(self) -> None:
        """Speak a finished Hermes job via commentary.append (delegation_id null)."""
        if not hermes_check:
            return
        poll_s = float(os.environ.get("VOICE_HERMES_JOB_POLL_SECONDS", "5") or "5")
        poll_s = max(2.0, min(poll_s, 30.0))
        while not self._closing and self.ws:
            try:
                await asyncio.sleep(poll_s)
                if list_running_hermes_jobs:
                    try:
                        for jid in await asyncio.to_thread(list_running_hermes_jobs):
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
                        log.info("live hermes_check poll failed job=%s err=%s", job_id, e)
                        continue
                    status = str(data.get("status") or "").lower()
                    if status in {"running", "pending"}:
                        continue
                    finished.append(job_id)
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
                log.info("live hermes job watcher err: %s", e)

    async def _announce_hermes_result(self, job_id: str, status: str, report: str) -> None:
        if not self.ws:
            return
        text = (
            f"Hermes job {job_id} finished ({status}). Result:\n{report}\n\n"
            "Tell the owner this result now, naturally and briefly. Use confirmed values only."
        )
        try:
            await self.ws.send(json.dumps({
                "type": "session.commentary.append",
                "event_id": self._event_id("jobresult"),
                "delegation_id": None,
                "content": text,
            }))
            _append_event("live_hermes_job_announced", job_id=job_id, status=status)
        except Exception as e:
            log.info("live hermes announce failed job=%s err=%s", job_id, e)

    # ------------------------------------------------- client delegation (Hermes)
    def _take_user_request(self) -> str:
        """Assemble the caller's request from the transcript we own.

        GPT-Live's delegation event carries metadata only — no task text — so the
        request has to be reconstructed from `session.input_transcript.delta`.
        """
        frags = self._user_fragments[self._user_watermark:]
        self._user_watermark = len(self._user_fragments)
        text = "".join(t for _ts, t in frags).strip()
        if not text:
            # Nothing new since the last delegation: fall back to the recent tail
            # so a repeated delegation still has something to work from.
            text = "".join(t for _ts, t in self._user_fragments[-30:]).strip()
        return text

    def _recent_agent_context(self, limit: int = 20) -> str:
        return "".join(t for _ts, t in self._agent_fragments[-limit:]).strip()

    async def _append_commentary(self, delegation_id: str, content: str) -> None:
        """Return delegated work to GPT-Live as something it should speak."""
        if not self.ws:
            return
        try:
            await self.ws.send(json.dumps({
                "type": "session.commentary.append",
                "event_id": self._event_id("deleg"),
                "delegation_id": delegation_id,
                "content": content,
            }))
        except Exception as e:
            log.info("live commentary append failed delegation=%s err=%s", delegation_id, e)

    async def _run_client_delegation(self, delegation_id: str) -> None:
        """Run a delegated task on the Hermes agent (the backend agent) and speak the result.

        This is the direct path the owner asked for: GPT-Live does the talking, the
        Hermes agent reached over the gateway api_server `/responses` endpoint does
        the work with its normal tool surface, and the answer goes back as
        commentary for GPT-Live to speak. No OpenAI backend model, no handoff hop.
        """
        if not hermes_api_run:
            await self._append_commentary(
                delegation_id, "The backend agent is unavailable — tell the owner you cannot reach it."
            )
            return
        task = self._take_user_request()
        if not task:
            _append_event("live_delegation_skipped", delegation_id=delegation_id,
                          reason="no_user_transcript")
            return

        prompt = CLIENT_DELEGATION_PROMPT.format(
            context=self._recent_agent_context() or "(nothing yet)",
            task=task,
        )
        timeout = int(os.environ.get("OPENAI_LIVE_DELEGATION_TIMEOUT", "60") or "60")
        _append_event("live_delegation_start", delegation_id=delegation_id,
                      task_preview=task[:400], session_key=self._hermes_session_key)

        # Hard anti-fabrication guard. On a real call the voice model, left with no
        # result and a waiting caller, invented a calendar count ("5, 7, 8
        # events"). Tell it plainly that it holds no data yet.
        try:
            if self.ws:
                await self.ws.send(json.dumps({
                    "type": "session.thinking.append",
                    "event_id": self._event_id("nodata"),
                    "delegation_id": delegation_id,
                    "content": (
                        "You do NOT have the answer yet. Do not state, guess, or approximate "
                        "any number, name, date, or event until the result arrives. If the "
                        "caller asks again, say only that you are still waiting on it."
                    ),
                }))
        except Exception as e:
            log.info("live thinking append failed: %s", e)

        # Avoid dead air: if the agent is still working after a few seconds, have
        # the voice layer say it is looking it up.
        ack_s = float(os.environ.get("OPENAI_LIVE_DELEGATION_ACK_SECONDS", "6") or "6")
        started = time.time()
        done = asyncio.Event()

        async def ack_later() -> None:
            try:
                await asyncio.wait_for(done.wait(), timeout=ack_s)
            except asyncio.TimeoutError:
                await self._append_commentary(
                    delegation_id,
                    "Briefly tell the owner this is still being looked up and you will have it in a "
                    "moment. One short sentence only.",
                )

        ack_task = asyncio.create_task(ack_later())
        try:
            result = await asyncio.to_thread(
                hermes_api_run,
                prompt,
                session_key=self._hermes_session_key,
                timeout=timeout,
                previous_response_id=self._prev_response_id,
            )
        except Exception as e:
            result = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        finally:
            done.set()
            ack_task.cancel()

        if result.get("response_id"):
            self._prev_response_id = str(result["response_id"])

        text = (result.get("text") or "").strip()
        if result.get("ok") and text:
            _append_event("live_delegation_done", delegation_id=delegation_id,
                          elapsed_s=round(time.time() - started, 1),
                          text_preview=text[:400])
            await self._append_commentary(delegation_id, text)
        else:
            err = str(result.get("error") or "no result")[:300]
            timed_out = str(result.get("handoff_status") or "") == "timed_out"
            _append_event("live_delegation_failed", delegation_id=delegation_id,
                          elapsed_s=round(time.time() - started, 1),
                          timed_out=timed_out, error=err)
            if timed_out:
                # The work may well still be running server-side; don't call it a
                # failure to the caller.
                await self._append_commentary(
                    delegation_id,
                    "Briefly tell the owner this is taking longer than expected and is still "
                    "running in the background, and that you will report back. One short "
                    "sentence. Do not invent any result.",
                )
            else:
                await self._append_commentary(
                    delegation_id,
                    "Briefly tell the owner that lookup failed and you do not have the answer yet. "
                    "Do not invent one.",
                )

    # ------------------------------------------------------------------- close
    async def close(self) -> None:
        self._closing = True
        if self._job_watch_task:
            self._job_watch_task.cancel()
            try:
                await self._job_watch_task
            except (Exception, asyncio.CancelledError):
                pass
            self._job_watch_task = None
        for task in list(self._tool_tasks):
            task.cancel()
        self._tool_tasks.clear()
        for task in list(self._delegation_tasks):
            task.cancel()
        self._delegation_tasks.clear()
        if self.ws:
            ws, self.ws = self.ws, None
            try:
                # Graceful close: the API replies with session.closed + final usage.
                await ws.send(json.dumps({"type": "session.close", "event_id": self._event_id("close")}))
                deadline = time.time() + float(os.environ.get("OPENAI_LIVE_CLOSE_TIMEOUT", "15") or "15")
                while time.time() < deadline:
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=max(0.5, deadline - time.time()))
                    except Exception:
                        break
                    if json.loads(raw).get("type") == "session.closed":
                        break
            except Exception:
                pass
            try:
                await ws.close()
            except Exception:
                pass
