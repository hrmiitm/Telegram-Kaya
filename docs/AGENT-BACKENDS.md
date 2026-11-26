# Wiring a call to your agent

The bridge answers the call and runs the voice model. **The agent is optional but
it is where the real work happens** — files, tools, memory, multi-step tasks.
This page is the wiring contract: what the voice layer calls, what it expects
back, and the exact settings for each backend.

Written to be followed by a coding agent. If you are an agent setting this up for
someone, read the whole page before editing `.env`.

## Two shapes

| Shape | Function | Use for | Behaviour |
|---|---|---|---|
| **Detached job** | `hermes_send` | anything multi-step: research, planning, code, files, writes | Returns a job id immediately. The worker is a separate process, so **the task keeps running after the call ends**. Poll it, or let it call back. |
| **Inline ask** | `ask_agent`, `ask_openclaw`, `ask_hermes` | short questions | Blocks the conversation until the agent answers. Keep the timeout small. |

The hangup contract matters: a detached job is **not** paused or cancelled when
the caller hangs up. Before hanging up, the voice layer can read
`hangup_job_snapshot()` to say what is still running.

## Pick a runner

```bash
VOICE_HANDOFF_RUNNER=hermes     # default
VOICE_HANDOFF_RUNNER=openclaw
```

## Backend: Hermes

A Hermes agent can be reached two ways. **HTTP is preferred** — it is a service
endpoint, so it survives restarts and does not fork a CLI per request.

### HTTP (preferred)

Enable the agent's API server (the `api_server` platform in your Hermes profile).
The bridge then does:

```
POST {HERMES_API_URL}/responses
Authorization: Bearer {HERMES_API_KEY or API_SERVER_KEY from the profile .env}
X-Hermes-Session-Key: <session key>     # maps a call to one conversation
{"model": "<model>", "input": "<prompt>"}
```

| Variable | Default | Notes |
|---|---|---|
| `HERMES_API_URL` | `http://127.0.0.1:8645/v1` | Your api_server base URL |
| `HERMES_API_KEY` | — | Optional; otherwise the key is read from the profile `.env` |
| `HERMES_API_PROFILE` | `HERMES_PROFILE` | Which profile the api_server serves |
| `HERMES_API_ALLOW_REMOTE` | `0` | Keep loopback-only unless you tunnel it |
| `VOICE_HERMES_TRANSPORT` | `auto` | `auto` = HTTP when reachable, else CLI · `http` = never fall back · `cli` = always use the CLI |

`auto` probes the endpoint **with** the bearer token, and only falls back to the
CLI when the probe fails or the target profile is not the one the api_server
serves. One api_server serves one profile; other agents go over the CLI.

### CLI fallback

| Variable | Default | Notes |
|---|---|---|
| `HERMES_BIN` | `hermes` on `PATH` | Path to the binary |
| `HERMES_PROFILE` | `default` | Profile to run |
| `VOICE_HERMES_MODEL` | profile default | Use a **bare** model name. A `provider/` prefix makes the CLI pass `--provider` and bypass the profile's own provider. |
| `VOICE_HERMES_MAX_TURNS` | `90` | Per-turn cap |
| `VOICE_HERMES_TIMEOUT` | `900` | Seconds |
| `VOICE_HERMES_SOFT_WAIT_SECONDS` | `25` | How long `hermes_send` waits inline before returning "still running" |
| `VOICE_HERMES_MAX_PARALLEL` | `4` | Concurrent detached jobs (1–8) |
| `VOICE_HERMES_SESSION_KEY` | `voice-telegram-hermes` | Base key; per-session suffixes are added automatically |

### Registering more than one agent

With no configuration there is exactly one agent: the default. To route to
several, set `VOICE_DEFAULT_AGENT` and describe the rest in
`VOICE_HERMES_AGENTS_JSON`:

```bash
VOICE_DEFAULT_AGENT=assistant
VOICE_HERMES_AGENTS_JSON='{
  "assistant": {"kind": "local_profile", "hermes_profile": "assistant",
                "display": "Assistant", "description": "Personal agent"},
  "work":      {"kind": "ssh_docker", "host": "10.0.0.5", "user": "root", "port": 22,
                "container": "hermes-work", "hermes_bin": "/opt/hermes/bin/hermes",
                "display": "Work agent", "description": "Company agent"}
}'
```

`kind` selects the transport:

| `kind` | Transport |
|---|---|
| `local_profile` | Hermes profile on this machine (CLI, or HTTP if it is the api_server profile) |
| `ssh` | `ssh <user>@<host> -p <port> hermes chat -q …` |
| `ssh_docker` | `ssh … docker exec <container> <hermes_bin> chat -q …` |

All `ssh_docker` agents can share one host via `VOICE_AGENT_SSH_HOST`, so a fleet
on a single box needs no per-agent JSON.

Callers are then routed by name: the voice model passes `agent="work"`, and the
spoken routing rules come from `voice_caller_policy.py`. Alias spellings are
extended with `VOICE_MODEL_ALIASES_JSON` and the caller policy.

`VOICE_AGENT_TARGETS_JSON` registers the targets used by the **inline** path
(`ask_agent`), which is separate from the detached `hermes_send` registry.

## Backend: OpenClaw

OpenClaw is driven as a subprocess:

```
openclaw agent --local --agent <id> --session-key <key> --message <prompt> --json --timeout <secs>
```

| Variable | Default | Notes |
|---|---|---|
| `VOICE_OPENCLAW_AGENT_ID` | `main` | Which OpenClaw agent handles the work |
| `VOICE_OPENCLAW_SESSION_ID` | `voice-agent` | Session id |
| `VOICE_OPENCLAW_MODEL` | — | Optional model override |
| `OPENCLAW_WORKSPACE` | `~/.openclaw/workspace` | Working directory for the subprocess |

Two things that will bite you:

- **`--session-key` is not `--session-id`.** A key like
  `agent:main:telegram:direct:<chat-id>` is what continues a conversation; passing
  it as a session id fails with "Invalid session ID".
- The JSON reply nests the text (`payloads[0].text`); the parser handles both the
  flat and nested shapes.

## Backend: Claude Code

Runs `claude -p` headless with your existing Claude Code login — no API key.
Register it as an agent (it works with any `VOICE_HANDOFF_RUNNER`):

```bash
VOICE_DEFAULT_AGENT=claude
VOICE_HERMES_AGENTS_JSON={"claude": {"kind": "claude_code", "display": "Claude Code", "description": "Coding, web search, data, files, any multi-step task"}}
VOICE_HERMES_SOFT_WAIT_SECONDS=2   # answer "on it" immediately; the result is announced later
```

Each handoff gets the goal plus the tail of the live call transcript
(`VOICE_HANDOFF_TRANSCRIPT_CHARS`). Each voice session label maps to one Claude
Code session, resumed with `--resume` (state: `recordings/claude_code_sessions.json`).

| Variable | Default | Notes |
|---|---|---|
| `CLAUDE_CODE_WORKDIR` | `~/tgcall-claude-workspace` | Working folder; created if missing |
| `CLAUDE_CODE_PERMISSION_MODE` | `acceptEdits` | Edits auto-approved inside the workdir only. `bypassPermissions` removes every check |
| `CLAUDE_CODE_SANDBOX` | `1` | Shell commands auto-approved inside Claude Code's OS sandbox (needs `bwrap` + `socat` on Linux); writes confined to the workdir |
| `CLAUDE_CODE_ALLOWED_DOMAINS` | `*` | Domains sandboxed shell commands may reach |
| `CLAUDE_CODE_MODEL` | — | Optional model override |
| `CLAUDE_CODE_BIN` | `claude` on `PATH` | |

Reads of known secret files (`~/.ssh`, `~/.claude/.credentials.json`, every
`.env`, this bridge's `.env` and Telegram session) are denied, and the bridge's
own variables (Telegram, OpenAI, Foundry, tokens) are removed from Claude Code's
environment. Whoever may use the `claude` agent (see caller policies) can make
it run code on this machine.

### Chitragupta: the Claude Code agent with a memory of every caller

With `CHITRAGUPTA_STORE=1` the Claude Code backend runs as "Chitragupta" and
`CLAUDE_CODE_WORKDIR` (default `~/chitragupta`) becomes its data store:
`people/<chat_id>/` holds each caller's profile, Telegram chat history
(`chat.jsonl`), downloaded attachments, and a folder per call (recording,
transcript, summary, camera/screen `frames/`). The agent reads all of it and
writes only inside it. Its own `CLAUDE.md` in that folder tells it how.

- **Telegram chat.** `telegram_chat.py` gives the voice model `chat_read`,
  `chat_send`, `chat_send_file` and `recall_calls`, scoped to the caller on the
  line. Chitragupta sends by dropping JSON into the store's `outbox/`.
- **Its own voice.** Background results are spoken with OpenAI TTS in a different
  voice (`CHITRAGUPTA_OWN_VOICE`, `CHITRAGUPTA_VOICE`). Set `CHITRAGUPTA_OWN_VOICE=0`
  to have the voice assistant read them out instead.
- **Caller video.** `video_tap.py` turns camera or screen-share frames into small
  JPEG snapshots for the voice model and saves them in the call folder.
- **Browser.** `CHITRAGUPTA_CHROME=1` lets it drive your logged-in Chrome.
- **Limits.** `CHITRAGUPTA_MAX_PARALLEL`, `CHITRAGUPTA_TASK_MEMORY_MAX` and the other
  `CHITRAGUPTA_*` variables in `.env.example` cap concurrent tasks and their memory.

**Access.** `VOICE_ACCEPT_ANY_CALLER=1` and `VOICE_OPEN_CALLER_AGENTS=*` let any
caller use Chitragupta, which can run code on this machine and read the whole
store. Fine for local testing; for anything shared, list callers explicitly.

#### Placing a call yourself

```bash
uv run python scripts/call.py --to @username --wait \
  --task "Why you are calling; the assistant opens with this" \
  --context "Facts it should know"
```

`--to` takes a Telegram id, an `@username` or a saved phone number. The command
queues a JSON request in `<store>/calls/`; the running bridge places it when no
call is active and moves it to `placed/` or `failed/`. `--wait` prints the
outcome and the call folder.

## Backend: anything else

If your agent already exposes an HTTP endpoint, you do not need new code: point
`HERMES_API_URL` at it and set `VOICE_HERMES_TRANSPORT=http`. The endpoint must
accept the OpenAI Responses shape (`{"model", "input"}`) and return text.

To integrate more deeply, write a module that mirrors the two shapes and call it
from `ask_agent` / `hermes_send`:

```python
def run_inline(task: str, *, session_key: str, timeout: int) -> dict:
    """Return {"ok": bool, "text": str, "error": str|None}."""

def spawn_detached(job: dict) -> str:
    """Start a worker that survives this process; return a job id."""
```

Detached jobs are launched as `agent_job_worker.py <job.json>` and their state is
written under `recordings/hermes_voice_jobs/<job_id>.json`, so a job survives the
call process exiting (`EXIT_AFTER_CALL=1` included).

## How calls reach the agent

**Inbound.** The bridge auto-answers private calls from allowlisted Telegram user
ids only. Nobody is allowlisted by default:

```bash
OWNER_USER_ID=<your telegram id>
WHITELIST_USER_IDS=<id>,<id>
VOICE_CALLER_POLICIES_JSON='{"<id>": {"name": "sam", "display": "Sam",
    "default_agent": "assistant", "allowed_agents": ["assistant"], "greeting_name": "Sam"}}'
```

A caller with no policy is refused before any voice session opens. Per-caller
`allowed_agents` is enforced in code, not just in the prompt — a restricted caller
cannot reach another caller's agent even if the model tries.

**Outbound.** `voice_intake_call.py` places the call and starts the same bridge in
one-shot mode:

```bash
uv run python voice_intake_call.py --target <telegram-id> \
  --topic "..." --question "..." --timeout-seconds 900
```

## Verify it works

```bash
# provider + delegation + greeting + delegation round-trip + hangup, no call placed
uv run python scripts/live_path_selftest.py --peer <your-telegram-id> --check-hangup

# what the voice layer actually did
tail -f recordings/tool_events.jsonl
tail -f recordings/call_events.jsonl
```

A healthy detached handoff shows `live_delegation_created` →
`live_delegation_start` → `live_delegation_done` with an `elapsed_s`.

## When it goes wrong

| Symptom | Cause |
|---|---|
| Handoff returns an empty answer | The agent turn was long. If the backend runs a background "review/consolidate" turn inside the same request, its empty result can be what gets serialised. Keep the delegated turn short and tell the backend to make the minimum tool calls. |
| Caller hears "still looking that up" then silence | Normal for a slow tool loop. Tune `OPENAI_LIVE_DELEGATION_ACK_SECONDS` and `..._TIMEOUT`. A timeout is reported as *still running*, not as a failure. |
| Agent answers with invented numbers | The model spoke before the delegation returned. Keep the "you have no data until the result arrives" rule in the voice prompt. |
| `Invalid session ID` (OpenClaw) | Session **key** passed where an id was expected. See above. |
| Config edits ignored | `load_dotenv()` does not override variables already exported in the shell. Start a fresh shell, or unset them. |
| Everything hangs on hangup | Do not gate the hangup on in-flight tool work. Handed-off jobs continue by contract. |
