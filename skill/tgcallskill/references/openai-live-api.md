# OpenAI GPT-Live API — condensed contract

Knowledge bank distilled from the OpenAI docs while wiring `providers/openai_live.py`
(2026-09-12). Fetch `.md` variants if you need more detail — appending `.md` to any
`developers.openai.com/api/docs/...` URL returns the markdown source, which is far more
useful than the JS-rendered HTML.

| Doc | URL |
|-----|-----|
| Getting started | `.../guides/live.md` |
| Delegation + tools | `.../guides/live-delegation.md` |
| Prompting | `.../guides/live-prompting.md` |
| Managing sessions | `.../guides/live-conversations.md` |
| WebSockets transport | `.../guides/voice-websockets.md` |
| Full doc index | `/api/docs/llms.txt` |
| Model page | `/api/docs/models/gpt-live-1` |

## What it is

`gpt-live-1` is a **full-duplex voice model on the Live API** — a *different API* from
Realtime. It runs the spoken conversation and **delegates reasoning and tool use to a
backend**. Billing: $0.05/min of voice, billed per second; backend model + tool usage
billed separately.

## Which endpoint does a model belong to?

| Endpoint | Models |
|----------|--------|
| `wss://api.openai.com/v1/realtime?model=…` | `gpt-realtime`, `-1.5`, `-2`, `-2.1`, `-2.1-mini`, `gpt-realtime-mini` |
| `wss://api.openai.com/v1/live/sessions` | `gpt-live-1` |

`GET /v1/models` lists **both** families, so presence in that list proves nothing about
which endpoint serves a model. A model on the wrong endpoint closes with
`invalid_request_error.invalid_model`. The only reliable test is probing the socket.

Also: `POST /v1/realtime/sessions` is gone (404). Client secrets now come from
`POST /v1/realtime/client_secrets`. `POST /v1/realtime/transcription_sessions` → 404.

## Connection / lifecycle

1. Connect `wss://api.openai.com/v1/live/sessions` — **no query parameters**.
   `Authorization: Bearer <KEY>`.
2. Send `session.start` as the first message; **wait for `session.started`** before any
   audio or commands. `session.update` (Realtime) does not apply here.
3. Audio in: `session.input_audio.append`, base64 of *raw* bytes (no WAV header). PCM16
   chunks must have even byte length — carry a trailing byte to the next chunk.
4. Close: install the `session.closed` listener first, send `session.close`, keep receiving.

## `session.start` shape

```json
{"type": "session.start", "event_id": "start_1", "session": {
  "model": "gpt-live-1",
  "instructions": "<short conversation style + delegation policy>",
  "audio": {"format": {"type": "audio/pcm", "rate": 24000},
            "output": {"voice": "marin"}},
  "delegation": {"type": "client"}
}}
```

Audio formats: `audio/pcm` @24000 / @16000, `audio/pcmu` @8000, `audio/pcma` @8000.
**One format applies to both directions and is fixed at startup** — you resample yourself.
Voice, model, audio format and delegation mode are all fixed at session creation.

## Server events

| Event | Meaning |
|-------|---------|
| `session.started` | ready; carries resolved session config + `session.id` |
| `session.output_audio.delta` | base64 audio to play; **also emits trailing silence frames** |
| `session.input_transcript.delta` / `session.output_transcript.delta` | transcripts with `delta`, `start_ms`, `end_ms` |
| `session.delegation.created` | backend work requested: `delegation.id`, `delegation.target`, `offset_ms` |
| `response.event` | envelope wrapping nested Responses events (responses mode) |
| `session.usage.updated` | cumulative voice seconds (`{seconds}`, snapshot not increment) |
| `session.closed` | terminal; final usage + reason |
| `error` | rejected command / session error; correlate via `error.client_event_id` |
| `session.instructions.appended` / `session.commentary.appended` | ack for appends (match `client_event_id`) |

**There are no VAD events.** Live does not use Realtime's input-buffer commit or the
`response.create` voice-turn loop — in Live, `response.create` means "start or continue
delegated backend work". There is also no output-audio-done event: track your own playback
queue.

## Delegation modes

### `client` — our production path

`"delegation": {"type": "client"}`. Your application runs any model, agent harness, or
service (for us: the Hermes agent over the gateway `/responses` endpoint).

- `session.delegation.created` carries **metadata only — no task text**. Rebuild the
  request from the transcripts you collected yourself.
- Return the result with `session.commentary.append {event_id, delegation_id, content}` —
  the model **speaks it, and paraphrases** (it is "trained to paraphrase the appended
  text"). `session.thinking.append` adds to internal reasoning without speaking.
- Both appends require `delegation_id`; `null` is only for steering the live model.
  Repeated appends continue the same delegation.
- You own patience/context: keep the transcript, and keep long records in the backend.
- Interrupting speech does **not** cancel backend work.

### `responses` — managed OpenAI backend

```json
"delegation": {"type": "responses", "responses": {
  "model": "gpt-5.6-terra",
  "instructions": "[backend prompt]",
  "tools": [{"type": "function", "name": "…", "parameters": {…}}, {"type": "web_search"}],
  "tool_choice": "auto",
  "parallel_tool_calls": true
}}
```

- Tools support **`function` definitions and `web_search` only**. Your app still executes
  the custom functions.
- Trick when reading events: forwarded lifecycle snapshots deliberately carry
  `response.output: []`, empty `tools`, `instructions: null`. An empty terminal output list
  does **not** mean there are no pending function calls. Collect calls from nested
  `response.output_item.done`, and read `call_id` / `name` / `arguments` from the finished
  item (an arguments-done event alone cannot identify the call).
- Submit **every** required result before continuing: per call send
  `response.item.create` with `item.type="function_call_output"`, then send a single
  `response.create`. Submitting a result does not auto-continue the response.
- Mode is chosen at session creation; switching errors with `immutable_field_update`.
- Fast mode: `delegation.responses.service_tier: "priority"`.

## Greeting before the caller speaks

1. `session.instructions.append` with `delegation_id: null` containing the greeting, its
   language, and an explicit "greet immediately without waiting, then pause and listen".
2. Then a short `session.commentary.append` ("Begin the conversation now, following the
   instructions provided") to actually prompt speech. **Instructions alone did not reliably
   start speech** in testing.
3. Keep `input_audio.append` flowing, **silence included** — a Live session that receives no
   input audio never speaks.

There is no opening-completed event, and an append ack does not mean the greeting was heard.

## Prompt shape that actually triggers delegation

The voice prompt needs a **Delegation policy** with three labelled lists and *concrete
conditions* (the docs warn against "delegate when needed"):

```
Delegation policy:
Backend tools:
- <capability the backend really has>
Delegate to the backend when:
- <concrete trigger>
Do not delegate to the backend when:
- <e.g. greetings, small talk, need a clarification>
Delegate before giving an answer that depends on backend work.
Do not guess the result while waiting.
```

Keep detailed procedure and tool schemas in the **backend** prompt, not the voice prompt.
The live model only needs the short handoff rules. Also useful: an explicit
`Interruption policy` and a `Backchannel policy` block.

## Using an app-owned "Responses-shaped" backend

If your own service already speaks the Responses format (as the Hermes gateway
`api_server` does at `/v1/responses`), you do **not** need `delegation.type: "responses"` —
that mode makes *OpenAI* call the backend model. Point `client` delegation at your own
endpoint instead: you get the full agent (its own tools, memory, policy) with no extra hop.
Continuity is yours to manage (`previous_response_id` plus whatever session-key header your
service scopes memory by).

## Payload traps (hit live 2026-09-12 — read before trusting a delegation)

- **HTTP 200 with a 0-byte body** from an app-owned Responses backend (Hermes gateway
  `api_server`). Cause: the delegated turn ran long enough to trip the background
  skill-review nudge (`skills.creation_nudge_interval`, default 10 tool iterations). The
  review turn's empty result is what gets serialised, so the real answer — which *was*
  produced — is discarded. Measured: 120s→0 B, 35.9s→0 B, vs 9.4s→13219 B for a short turn.
  **Fix: keep the delegated turn short.** Tell the backend to make the minimum tool calls
  and explicitly NOT to load skills, browse, or search sessions.
- **A waiting voice model fabricates.** With no data yet and a caller waiting, GPT-Live
  invented a calendar count ("5, 7, 8 events"). Send a `thinking.append` immediately after
  `delegation.created`: *"You do NOT have the answer yet. Do not state, guess, or
  approximate any number, name, date, or event until the result arrives."* Also cap the
  wait and report a timeout to the caller as *still running*, never as a failure.
- **Bytes ≠ speech.** `session.output_audio.delta` emits trailing silence, so a byte count
  (or an 18s "greeting") can be mostly zeros. Verify audio with RMS, not length.

## Debugging playbook

```bash
# request durations + response sizes; arrival time is inside the brackets
grep -ah "POST /v1/responses" ~/.hermes/profiles/<profile>/logs/agent.log | tail

# what a slow delegation actually did — look for a SECOND "conversation turn"
# containing "Review the conversation above and update the skill library"
grep -a "<session-id>" ~/.hermes/profiles/<profile>/logs/agent.log \
  | grep -a "conversation turn\|Turn ended"
```

`recordings/tool_events.jsonl` holds the provider's own trail:
`live_session_started` → `live_first_message_queued` → `live_delegation_created` →
`live_delegation_start` → `live_delegation_done` (`elapsed_s`, `text_preview`) or
`live_delegation_failed` (`timed_out`).

A "Live" call logging `realtime_tool_*` events is **not** on the Live path — the tool-event
prefix is the fastest provider tell (`live_*` vs `realtime_*`).
