#!/usr/bin/env python3
"""Ask the running bridge to call someone, optionally with a task to open with.

    uv run python scripts/call.py --to 9072540821 --task "Tell them the report is ready"
    uv run python scripts/call.py --to @username --task "Ask if Friday 3 pm works" --wait
    uv run python scripts/call.py --to +919876543210 --task "Just check in" \
        --context "They asked yesterday for the Q3 numbers: revenue 4.2 Cr, up 12%."

--to accepts a Telegram user id, an @username, or a phone number saved in your
Telegram contacts. The bridge must be running: it places the call as soon as no
other call is active. With --wait this script waits and prints the outcome.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

import chitragupta_store as store  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--to", required=True, help="Telegram user id, @username, or phone number in your contacts")
    ap.add_argument("--task", default="Say hello, check in and ask how you can help.",
                    help="Why you are calling; the assistant opens with this")
    ap.add_argument("--context", default="", help="Facts the assistant should know on this call")
    ap.add_argument("--wait", action="store_true", help="Wait for the call to be placed and finish")
    ap.add_argument("--timeout", type=int, default=1800, help="Seconds to wait with --wait")
    args = ap.parse_args()

    box = store.calls_dir()
    name = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}.json"
    req = {"to": args.to, "task": args.task}
    if args.context:
        req["context"] = args.context
    tmp = box / (name + ".tmp")
    tmp.write_text(json.dumps(req, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.rename(box / name)  # atomic: the bridge never sees a half-written file
    print(f"Call request queued: {box / name}")
    if not args.wait:
        print("The running bridge will place it as soon as no other call is active.")
        return 0

    deadline = time.time() + args.timeout
    placed_shown = False
    while time.time() < deadline:
        failed, placed = box / "failed" / name, box / "placed" / name
        if failed.exists():
            print("FAILED:", json.loads(failed.read_text()).get("error"))
            return 1
        if placed.exists():
            data = json.loads(placed.read_text())
            if not placed_shown:
                print(f"Calling {args.to} (user {data.get('chat_id')}) ...")
                placed_shown = True
            if data.get("ended"):
                print(f"Call ended. Recording, transcript and summary: {data.get('call_folder')}")
                return 0
        time.sleep(2)
    print("Timed out waiting. Is the bridge running? (the request stays queued)")
    return 2


if __name__ == "__main__":
    sys.exit(main())
