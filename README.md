# Telegram Kaya

![Telegram call goes through bridge.py to the realtime voice model Kaya, which hands tasks to the Chitragupta agent](docs/media/architecture.svg)

A voice agent on your Telegram account. It answers and places private calls,
talks using OpenAI Realtime (`gpt-realtime-2.1`), and hands longer tasks to a
background agent, Chitragupta (Claude Code).

## Features

- Incoming and outgoing Telegram calls, with optional video snapshots
- Background tasks: start, check progress, cancel
- Memory of each caller: past calls, chat messages and files
- Results spoken on the call, or sent as a short Telegram message after you hang up
- Other voice providers (including GPT-Live) and agent backends (Hermes, OpenClaw)

## Requirements

Linux, macOS or WSL2, with Python 3.12+, [uv](https://docs.astral.sh/uv/) and
`ffmpeg`. You also need a Telegram API ID and hash
([my.telegram.org](https://my.telegram.org)) and an OpenAI API key or an LLM
proxy token. Chitragupta needs Claude Code installed and logged in.

## Setup

```bash
git clone https://github.com/hrmiitm/Telegram-Kaya.git
cd Telegram-Kaya
uv sync
cp .env.example .env
uv run python login.py     # one-time Telegram login
uv run python bridge.py
```

Set these in `.env`:

| Variable | Value |
|---|---|
| `TG_API_ID`, `TG_API_HASH`, `TG_PHONE` | Your Telegram account |
| `VOICE_PROVIDER` | `openai` (Realtime) |
| `OPENAI_API_KEY` | Direct OpenAI access |
| `LLMFOUNDRY_TOKEN`, `LLMFOUNDRY_BASE_URL` | Or an LLM proxy that can issue Realtime client secrets |
| `VOICE_CALLER_POLICIES_JSON` | Who may call, e.g. `{"123456789": {"name": "sam"}}` |
| `VOICE_DEFAULT_AGENT`, `VOICE_HERMES_AGENTS_JSON` | Set up Chitragupta, see the [guide](docs/AGENT-BACKENDS.md#backend-claude-code) |

## Call someone

With the bridge running:

```bash
uv run python scripts/call.py --to @username --task "What to say" --wait
```

## Safety

- Only listed callers are answered by default. `VOICE_ACCEPT_ANY_CALLER=1`
  answers everyone.
- Anyone allowed to use Chitragupta can run tasks on your computer, and in your
  Chrome browser unless `CHITRAGUPTA_CHROME=0`.
- Calls are recorded locally. Tell callers they are talking to an AI.

## License

[MIT](LICENSE). Based on [tgcallskill](https://github.com/vasanthsreeram/tgcallskill) by Sreeram Vasanth.
