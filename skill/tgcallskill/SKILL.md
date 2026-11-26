---
name: tgcallskill
description: >
  Answer (or place) Telegram private voice calls with a GPT-Live voice agent, and
  hand the real work to an agent backend. Use when the user wants their Telegram
  number answered by an AI, a Telegram voicebot, "answer my Telegram calls", "call
  me on Telegram", a realtime voice-to-voice model wired to Telegram phone calls,
  or GPT-Live / gpt-live-1 on Telegram. Do not use the OpenClaw voice-call plugin,
  Twilio or Telnyx for Telegram private calls.
---

# tgcallskill — a voice agent for your Telegram number

Local Python service. It signs in to a Telegram account over MTProto, answers
incoming private calls, and bridges the call audio to a realtime voice model.
The voice model can be given tools, or it can delegate every request to an agent
backend you already run.

**Default stack: OpenAI GPT-Live (`gpt-live-1`) on the Live API** — not Realtime.
`gpt-live-1` only exists on `wss://api.openai.com/v1/live/sessions`; pointing it
at `/v1/realtime` fails with `invalid_model`.

| | |
|---|---|
| Telegram | MTProto user account via Telethon; media via py-tgcalls / ntgcalls |
| Audio | 48 kHz on the Telegram side, resampled to the provider rate |
| Voice default | `VOICE_PROVIDER=openai_live`, `OPENAI_LIVE_MODEL=gpt-live-1`, voice `marin` |
| Recording | One mixed WAV per call under `CALL_RECORDINGS_DIR` (default `recordings/`) |
| Platform | macOS and Linux. Windows needs WSL2 (Unix FIFOs and `/tmp` are required) |

## When to use this skill

Trigger on any of:

- "answer my Telegram calls with an AI"
- "make my Telegram account a voice agent"
- "hook a realtime voice model to Telegram phone calls"
- "call me on Telegram" / an outbound AI call to an allowlisted person
- "GPT-Live on Telegram", "gpt-live-1 voice bot"

## How calls flow

```
Telegram call ──► bridge.py ──► provider (openai_live)
                                   │
                                   ├─ delegation: client    → YOUR agent backend
                                   └─ delegation: responses → OpenAI Responses model
```

- **`client`** — the voice layer delegates straight to an agent you already run,
  over its HTTP responses endpoint. No OpenAI backend model, no handoff hop.
  This is the tightest option and the one to use when you have your own agent.
  It needs `HERMES_API_URL` (or your own client) reachable from the bridge.
- **`responses`** — the voice layer calls an OpenAI Responses model
  (`OPENAI_LIVE_DELEGATION_MODEL`) and runs the declared function tools locally.
  Self-contained: an `OPENAI_API_KEY` is enough.

Set with `OPENAI_LIVE_DELEGATION`. Use `responses` if you are not already running
an agent backend; use `client` when you are.

## Wiring the agent

The voice model can talk forever, but the work happens on an agent. Before
finishing setup, ask the user which agent should receive the calls, then follow
`docs/AGENT-BACKENDS.md` in the repo. Three cases:

1. **Hermes.** Enable the profile's `api_server` platform and set `HERMES_API_URL`,
   `HERMES_PROFILE` and `VOICE_HERMES_TRANSPORT=auto`. The bridge prefers HTTP and
   falls back to `hermes chat -q`.
2. **OpenClaw.** Set `VOICE_HANDOFF_RUNNER=openclaw` and `VOICE_OPENCLAW_AGENT_ID`.
   The bridge shells out to `openclaw agent --local --json`.
3. **Anything else that speaks HTTP.** Point `HERMES_API_URL` at it and set
   `VOICE_HERMES_TRANSPORT=http` — the endpoint just needs the OpenAI Responses
   shape (`{"model", "input"}` → text).

To route to more than one agent, register them in `VOICE_HERMES_AGENTS_JSON`
(`kind`: `local_profile`, `ssh`, or `ssh_docker`) and set `VOICE_DEFAULT_AGENT`.
`VOICE_AGENT_SSH_HOST` points every `ssh_docker` agent at one host.

A handed-off job keeps running after the caller hangs up; that is the contract the
voice prompt relies on. Do not gate the hangup on in-flight work.

## Who may call

Nobody is answered until they are allowlisted. Set `OWNER_USER_ID` and
`WHITELIST_USER_IDS`, or add per-caller entries in `VOICE_CALLER_POLICIES_JSON`
with their own `allowed_agents`. A caller without a policy is refused before any
voice session opens, and per-caller agent scope is enforced in code.

## Credentials checklist

Collect these **one at a time**, not as a form. Confirm each before asking the next.

1. **Telegram API ID** — https://my.telegram.org → *API development tools* → `App api_id`.
2. **Telegram API hash** — same page, `App api_hash`. Treat as a secret.
3. **Telegram phone number** — with country code, for the account that answers.
4. **Model and voice** — recommend GPT-Live: `VOICE_PROVIDER=openai_live`,
   `OPENAI_LIVE_MODEL=gpt-live-1`, `OPENAI_LIVE_VOICE=marin`. Ask once; accept the
   default unless the user names a different model or voice.
5. **OpenAI API key** — `OPENAI_API_KEY`.
6. **Telegram login code** — after `uv run python login.py` starts, Telegram sends
   an OTP. Ask for it when it arrives.
7. **Telegram 2FA password** — only if Telegram asks for two-step verification.

## Setup

```bash
git clone https://github.com/hrmiitm/Telegram-Kaya.git
cd Telegram-Kaya
uv sync
cp .env.example .env      # GPT-Live is already the default
uv run python login.py    # one-time; enter the Telegram OTP (and 2FA if set)
uv run python bridge.py
```

System dependencies:

- macOS: `brew install ffmpeg uv python@3.12`
- Debian/Ubuntu, incl. WSL2: `sudo apt install -y ffmpeg python3.12 && curl -LsSf https://astral.sh/uv/install.sh | sh`

Test the voice path **without ringing anyone**:

```bash
uv run python scripts/live_path_selftest.py --peer <your-telegram-id>
```

It asserts the resolved provider and delegation mode, checks the greeting
produces real audio (RMS, not just bytes), exercises a delegation round-trip, and
can check that `request_call_end` actually hangs up.

## The audio plumbing, and why it is built this way

- **Outbound (agent → caller):** provider websocket emits PCM at
  `provider.output_rate` → `audioop.ratecv` upsamples to 48 kHz → `pytgcalls.send_frame`
  in 10 ms / 960-byte chunks.
- **Inbound (caller → agent):** `pytgcalls.record(RecordStream(audio="/tmp/peer_<id>.mp3"))`
  makes ntgcalls' ffmpeg pipeline write the peer audio into a FIFO → a child
  `ffmpeg` decodes it to PCM at `provider.input_rate` on stdout → a reader task
  forwards chunks to `provider.send_audio`.
- The `on_frames` callback is **not** used: ntgcalls does not deliver private-call
  peer PCM through it. The FIFO + ffmpeg detour is the workaround.

## Failure modes worth knowing

| Symptom | Cause / fix |
|---|---|
| `accept_failed … invalid_model` | `gpt-live-1` pointed at `/v1/realtime`. It only exists on `/v1/live/sessions`. |
| "Exchanging encryption keys" forever | Signaling accepted but media never started — `pytgcalls.play(...)` must run inside the `INCOMING_CALL` handler. |
| Agent can't hear the caller | `pytgcalls.record(...)` was not given a FIFO path; `on_frames` does not work for private calls. |
| Session starts but the agent never speaks | No input audio. Keep streaming input audio, silence included. |
| No greeting | `instructions` alone is not enough — append a short commentary to start the turn. |
| Agent cuts itself off mid-sentence | Transcript-based barge-in cues clear the buffer too eagerly; Live is full duplex, so leave them off. |
| Config change seems ignored | `load_dotenv()` does not override already-exported variables; a shell that sourced `.env` wins. |
| `Future attached to a different loop` | `PyTgCalls(...)` built at import time; move it into the async `main()`. |
| Choppy outbound audio | Variable frame sizes — standardise on 10 ms / 960 bytes at 48 kHz mono. |
| Handoff returns an empty answer | A long agent turn can make the backend's own background "review" turn the thing that gets serialised. Keep the delegated turn short. |
| `Invalid session ID` (OpenClaw) | A session **key** was passed where a session id was expected. |
| Outgoing calls work, incoming fail with `CALL_PROTOCOL_COMPAT_LAYER_INVALID` | Telegram rejected our accept: the protocol layer from `ntgcalls` 2.1.0 does not overlap with the caller's app. Seen with `py-tgcalls` 2.2.11. Workaround: place the call yourself with `scripts/call.py`. `py-tgcalls` 3.x (needs `ntgcalls` 3.x) may fix it; untested against a live call. |
| Call request sits in `calls/failed/` with "Call declined" | The person declined or was busy. Retry later. |

## Safety

- Answer only allowlisted Telegram user IDs. `voice_caller_policy.py` is empty by
  default: nobody is answered until you configure `OWNER_USER_ID` /
  `WHITELIST_USER_IDS` / `VOICE_CALLER_POLICIES_JSON`.
- Tell callers they are talking to an AI.

## References

- `references/openai-live-api.md` — the GPT-Live contract: endpoints, event list,
  both delegation modes, greeting recipe, and which endpoint a model belongs to.
  Read before touching `providers/openai_live.py`.
- `scripts/live_path_selftest.py` — offline harness (provider assertion, greeting
  RMS, delegation round-trip, hangup). Run it before placing a real call.
- Code: https://github.com/hrmiitm/Telegram-Kaya
