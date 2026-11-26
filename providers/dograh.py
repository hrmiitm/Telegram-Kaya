"""Dograh voice provider for tgcallskill via Twilio-compatible media websocket.

This deliberately mirrors the ElevenLabs provider shape: tgcallskill streams PCM in,
Dograh streams PCM out. Internally we speak Dograh's existing Twilio-compatible
telephony websocket protocol, which avoids browser/WebRTC microphone issues.
"""
from __future__ import annotations

import asyncio
import audioop
import base64
import json
import os
import subprocess
import re
import time
from typing import AsyncIterator

import websockets


class DograhProvider:
    name = "dograh"
    # Dograh's Twilio serializer expects 8 kHz μ-law media frames. The bridge
    # will resample Telegram audio to this input_rate before calling send_audio.
    input_rate = 8000
    output_rate = 8000

    def __init__(self) -> None:
        self.api_base = os.environ.get("DOGRAH_API_BASE", "http://localhost:8000").rstrip("/")
        self.workflow_id = int(os.environ.get("DOGRAH_WORKFLOW_ID", "1"))
        self.user_id = int(os.environ.get("DOGRAH_USER_ID", "1"))
        self.org_id = int(os.environ.get("DOGRAH_ORG_ID", "1"))
        self.config_name = os.environ.get("DOGRAH_TELEPHONY_CONFIG_NAME", "tgcallskill-twilio-shim")
        self.stream_sid = f"MZTG{int(time.time())}"
        self.call_sid = f"CATG{int(time.time())}"
        self.ws = None
        self.run_id: int | None = None

    @property
    def _ws_url(self) -> str:
        base = self.api_base.replace("http://", "ws://").replace("https://", "wss://")
        return f"{base}/api/v1/telephony/ws/{self.workflow_id}/{self.user_id}/{self.run_id}"

    def _psql(self, sql: str) -> str:
        """Run SQL inside the local Dograh Postgres container.

        This provider is for the owner's local Dograh stack. Keeping run creation here
        lets tgcallskill connect without needing browser auth/API tokens.
        """
        cmd = [
            "docker", "exec", "-i", "dograh-local-postgres-1",
            "psql", "-U", "postgres", "-d", "postgres", "-t", "-A",
        ]
        proc = subprocess.run(cmd, input=sql, text=True, capture_output=True, check=True)
        return proc.stdout.strip()

    def _ensure_twilio_shim_config(self) -> int:
        sql = f"""
WITH upsert AS (
  INSERT INTO telephony_configurations
    (organization_id, name, provider, credentials, is_default_outbound, created_at, updated_at)
  VALUES
    ({self.org_id}, '{self.config_name}', 'twilio',
     '{{"account_sid":"ACtgcallskillshim","auth_token":"tgcallskillshim","phone_numbers":[]}}'::json,
     true, now(), now())
  ON CONFLICT (organization_id, name) DO UPDATE SET
    provider='twilio',
    credentials='{{"account_sid":"ACtgcallskillshim","auth_token":"tgcallskillshim","phone_numbers":[]}}'::json,
    updated_at=now()
  RETURNING id
)
SELECT id FROM upsert
UNION ALL
SELECT id FROM telephony_configurations
 WHERE organization_id={self.org_id} AND name='{self.config_name}'
LIMIT 1;
"""
        out = self._psql(sql)
        nums = re.findall(r"^\d+$", out, flags=re.MULTILINE)
        if not nums:
            raise RuntimeError(f"Could not create/find Dograh telephony config; psql output: {out}")
        return int(nums[-1])

    def _create_run(self, config_id: int) -> int:
        run_name = f"TG-DOGRAH-{int(time.time())}"
        sql = f"""
INSERT INTO workflow_runs
  (name, workflow_id, mode, created_at, is_completed, usage_info, cost_info,
   initial_context, gathered_context, definition_id, annotations, logs, state, call_type)
SELECT
  '{run_name}', w.id, 'web_call', now(), false, '{{}}'::json, '{{}}'::json,
  json_build_object('provider','twilio','telephony_configuration_id',{config_id},'caller_number','telegram','called_number','dograh'),
  json_build_object('call_id','{self.call_sid}'),
  w.released_definition_id, '{{}}'::json, '{{}}'::json, 'initialized', 'inbound'
FROM workflows w WHERE w.id={self.workflow_id}
RETURNING id;
"""
        out = self._psql(sql)
        nums = re.findall(r"^\d+$", out, flags=re.MULTILINE)
        if not nums:
            raise RuntimeError(f"Could not create Dograh workflow run; psql output: {out}")
        return int(nums[-1])

    async def open(self) -> None:
        config_id = await asyncio.to_thread(self._ensure_twilio_shim_config)
        self.run_id = await asyncio.to_thread(self._create_run, config_id)
        self.ws = await websockets.connect(self._ws_url, ping_interval=None, max_size=None)
        await self.ws.send(json.dumps({"event": "connected", "protocol": "Call", "version": "1.0.0"}))
        await self.ws.send(json.dumps({
            "event": "start",
            "streamSid": self.stream_sid,
            "start": {
                "streamSid": self.stream_sid,
                "callSid": self.call_sid,
                "accountSid": "ACtgcallskillshim",
                "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": 8000, "channels": 1},
            },
        }))

    async def send_audio(self, pcm16: bytes) -> None:
        if not self.ws or not pcm16:
            return
        ulaw = audioop.lin2ulaw(pcm16, 2)
        await self.ws.send(json.dumps({
            "event": "media",
            "streamSid": self.stream_sid,
            "media": {"payload": base64.b64encode(ulaw).decode("ascii")},
        }))

    async def recv(self) -> AsyncIterator[dict]:
        assert self.ws is not None
        async for msg in self.ws:
            if isinstance(msg, bytes):
                continue
            try:
                d = json.loads(msg)
            except json.JSONDecodeError:
                continue
            event = d.get("event")
            if event == "media":
                payload = d.get("media", {}).get("payload", "")
                if payload:
                    pcm = audioop.ulaw2lin(base64.b64decode(payload), 2)
                    yield {"type": "audio", "pcm": pcm}
            elif event == "clear":
                yield {"type": "interrupt"}
            elif event in {"mark", "connected", "start"}:
                continue
            else:
                yield {"type": "metadata", "metadata": d}

    async def close(self) -> None:
        if self.ws:
            try:
                await self.ws.send(json.dumps({"event": "stop", "streamSid": self.stream_sid}))
                await self.ws.close()
            except Exception:
                pass
            self.ws = None
