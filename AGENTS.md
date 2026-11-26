# AGENTS.md

Telegram voice agent: `bridge.py` connects a Telegram private call to a realtime
voice model ("Kaya"), which hands longer work to "Chitragupta" (Claude Code).

## Commands

```bash
uv sync
uv run python login.py       # one-time Telegram login
uv run python bridge.py      # run; only one bridge per Telegram session
uv run python scripts/call.py --to @username --task "..." --wait   # rings a real person
uv run python -m compileall -q -x '\.venv' .                      # basic check
uv run python scripts/live_path_selftest.py --peer <id>           # no call placed
```

## Layout

| Path | Role |
|---|---|
| `bridge.py` | Call handling, audio pipes, recording, result delivery |
| `providers/` | Voice providers; `openai_realtime.py` is the one in use |
| `providers/openai_endpoint.py` | Direct OpenAI or proxy (short-lived client secret) |
| `voice_caller_policy.py` | Who may call, guest rules, prompts, identity |
| `agent_backends.py`, `agent_job_worker.py` | Voice tools and detached background jobs |
| `chitragupta_store.py`, `telegram_chat.py` | Per-caller memory and chat history |
| `chitragupta_voice.py`, `video_tap.py` | Chitragupta's voice, video snapshots |
| `docs/AGENT-BACKENDS.md` | Backend wiring and settings |

## How it works

- `VOICE_PROVIDER=openai` uses `gpt-realtime-2.1`. A proxy cannot carry GPT-Live,
  so `openai_live` with a proxy token falls back to Realtime.
- Voice tools: `hermes_send` (start a job), `task_status`, `task_cancel`,
  `request_call_end`. Jobs run in their own process and outlive the call.
- Chitragupta's data lives in `~/chitragupta`; logs and recordings in `recordings/`.

## Gotchas

- Exported shell variables override `.env`. Check them when a setting seems ignored.
- Restart the bridge after changing code or `.env`.
- Numeric user IDs can only be called if the account has already seen them.
- Some incoming calls fail with `CALL_PROTOCOL_COMPAT_LAYER_INVALID`
  (py-tgcalls/ntgcalls version limit; outgoing calls still work).
- The Claude Code sandbox cannot read the system keyring, so `gh` looks logged
  out inside Chitragupta tasks. Do not copy tokens in to work around it.
- Heavy models in a task can run the machine out of memory; tasks are capped.

## Rules

- Never commit `.env`, `*.session`, recordings, transcripts or caller data.
- Use fake phone numbers, IDs and URLs in code and docs. No company names.
- Do not place real calls or send messages to test without being asked.
- Keep access closed by default in `.env.example`
  (`VOICE_ACCEPT_ANY_CALLER=0`, empty `VOICE_OPEN_CALLER_AGENTS`).
