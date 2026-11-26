"""Per-caller voice policy: who may connect, which agents they may use.

Configure callers through the environment — no IDs are hardcoded:

  OWNER_USER_ID=123456789
  WHITELIST_USER_IDS=123456789,987654321
  VOICE_CALLER_POLICIES_JSON='{"987654321": {"name": "sam", "display": "Sam",
      "default_agent": "default", "allowed_agents": ["default"],
      "greeting_name": "Sam"}}'

Anyone without a policy entry is refused the call (no voice session, no handoff),
unless VOICE_ACCEPT_ANY_CALLER=1: then every caller is answered. Callers with a
policy entry keep it; everyone else gets a guest policy whose agent handoff is
limited to VOICE_OPEN_CALLER_AGENTS (default: none - talk only).
"""
from __future__ import annotations

import contextvars
import json
import os
from copy import deepcopy
from typing import Any

# Active call policy for tool dispatch (set when a call session opens).
_ACTIVE_POLICY: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "voice_caller_policy",
    default=None,
)

# Default allowlist of callers who may use the private-call voice line.
# Start with an empty allowlist: callers are configured entirely through env
# (VOICE_CALLER_POLICIES_JSON) so no personal IDs live in the code.
_DEFAULT_CALLER_POLICIES: dict[int, dict[str, Any]] = {}

# Shape of one policy entry (all keys optional except name/display):
#   {
#     "name": "owner", "display": "Owner", "role": "owner",
#     "default_agent": "default",       # agent used when the caller does not name one
#     "allowed_agents": None,           # None = every configured agent
#     "post_call_dispatch": True, "personal_context": True,
#     "greeting_name": "Owner",
#   }


def _env_str(key: str, default: str = "") -> str:
    return (os.environ.get(key, default) or default).strip()


def _parse_int_ids(raw: str) -> set[int]:
    out: set[int] = set()
    for part in (raw or "").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            out.add(int(part))
        except ValueError:
            continue
    return out


def caller_policies() -> dict[int, dict[str, Any]]:
    """Return chat_id → policy. Env VOICE_CALLER_POLICIES_JSON can override/extend."""
    policies = {cid: deepcopy(meta) for cid, meta in _DEFAULT_CALLER_POLICIES.items()}
    raw = _env_str("VOICE_CALLER_POLICIES_JSON")
    if not raw:
        return policies
    try:
        extra = json.loads(raw)
    except Exception:
        return policies
    if not isinstance(extra, dict):
        return policies
    for key, val in extra.items():
        if not isinstance(val, dict):
            continue
        try:
            cid = int(key)
        except (TypeError, ValueError):
            continue
        base = policies.get(cid, {})
        merged = {**base, **val}
        if "allowed_agents" in val and val["allowed_agents"] is not None:
            if isinstance(val["allowed_agents"], str):
                merged["allowed_agents"] = [
                    a.strip() for a in val["allowed_agents"].split(",") if a.strip()
                ]
        policies[cid] = merged
    return policies


def allowed_caller_ids() -> set[int]:
    """Callers who may connect. Intersect with WHITELIST_USER_IDS if set."""
    policy_ids = set(caller_policies().keys())
    # OWNER_USER_ID is always included when it has a policy
    owner_raw = _env_str("OWNER_USER_ID")
    try:
        owner = int(owner_raw)
        if owner in caller_policies():
            policy_ids.add(owner)
    except ValueError:
        pass

    whitelist_raw = _env_str("WHITELIST_USER_IDS")
    if whitelist_raw:
        # Explicit whitelist further restricts; cannot add unknown callers
        # without a policy entry.
        wl = _parse_int_ids(whitelist_raw)
        # Union the configured whitelist with the policy set so a caller added
        # by env is not silently dropped (unless VOICE_STRICT_WHITELIST=1).
        if _env_str("VOICE_STRICT_WHITELIST", "").lower() in {"1", "true", "yes"}:
            return policy_ids & wl if wl else policy_ids
        # Default: union policy IDs with configured whitelist, then keep only
        # IDs that have a policy (never open to strangers).
        return {cid for cid in (policy_ids | wl) if cid in caller_policies()}
    return policy_ids


def accepts_any_caller() -> bool:
    """VOICE_ACCEPT_ANY_CALLER=1: answer every caller (guest policy if none)."""
    return _env_str("VOICE_ACCEPT_ANY_CALLER", "").lower() in {"1", "true", "yes"}


def _open_caller_policy(cid: int) -> dict[str, Any]:
    """Policy for a caller with no entry, when accepts_any_caller() is on.

    VOICE_OPEN_CALLER_AGENTS: comma list of agents guests may hand work to;
    empty (default) = none, "*" = every agent. Guests never get the owner's
    personal context or post-call dispatch.
    """
    raw = _env_str("VOICE_OPEN_CALLER_AGENTS")
    if raw == "*":
        agents: list[str] | None = None
    else:
        agents = [a.strip().lower() for a in raw.split(",") if a.strip()]
    pol: dict[str, Any] = {
        "name": f"caller_{cid}",
        "display": "Caller",
        "role": "guest",
        "allowed_agents": agents,
        "post_call_dispatch": False,
        "personal_context": False,
    }
    if agents:
        pol["default_agent"] = agents[0]
    return pol


def resolve_caller_policy(chat_id: int | None) -> dict[str, Any] | None:
    """Return policy for this Telegram user, or None if call must be refused."""
    if chat_id is None:
        return None
    try:
        cid = int(chat_id)
    except (TypeError, ValueError):
        return None
    if cid not in allowed_caller_ids():
        if not accepts_any_caller():
            return None
        out = _open_caller_policy(cid)
        out["chat_id"] = cid
        return out
    policies = caller_policies()
    pol = policies.get(cid)
    if not pol:
        return None
    out = deepcopy(pol)
    out["chat_id"] = cid
    return out


def is_caller_allowed(chat_id: int | None) -> bool:
    return resolve_caller_policy(chat_id) is not None


def set_active_caller_policy(policy: dict[str, Any] | None) -> contextvars.Token:
    return _ACTIVE_POLICY.set(policy)


def get_active_caller_policy() -> dict[str, Any] | None:
    return _ACTIVE_POLICY.get()


def clear_active_caller_policy() -> None:
    _ACTIVE_POLICY.set(None)


def agent_allowed_for_policy(agent: str, policy: dict[str, Any] | None) -> bool:
    """Whether hermes agent key is permitted for this caller policy."""
    if not policy:
        # No active call context (CLI smoke / unit tests): allow.
        # Live bridge always sets a policy before tools run.
        if _env_str("VOICE_REQUIRE_CALLER_POLICY", "").lower() in {"1", "true", "yes"}:
            return False
        return True
    allowed = policy.get("allowed_agents")
    if allowed is None:
        return True  # owner / all agents
    agent_key = (agent or "").strip().lower()
    return agent_key in {str(a).strip().lower() for a in allowed}


def default_agent_for_policy(policy: dict[str, Any] | None) -> str:
    fallback = _env_str("VOICE_DEFAULT_AGENT", "default") or "default"
    if not policy:
        return fallback
    return str(policy.get("default_agent") or fallback).strip().lower() or fallback


def realtime_speed_for_policy(policy: dict[str, Any] | None, default: float = 1.08) -> float:
    """OpenAI Realtime output speed for this peer (0.25–1.5)."""
    raw_default = _env_str("OPENAI_REALTIME_SPEED", str(default)) or str(default)
    try:
        base = float(raw_default)
    except ValueError:
        base = default
    if policy and policy.get("realtime_speed") is not None:
        try:
            base = float(policy["realtime_speed"])
        except (TypeError, ValueError):
            pass
    return min(1.5, max(0.25, base))


DEFAULT_ASSISTANT_INTRO = "I'm Kaya, an HRM agent. I have Chitragupta with me, so I can do anything for you."
DEFAULT_REPLY_STYLE = (
    "Be brief. Answer in one or two short sentences (about 25 words or fewer) unless the "
    "caller asks for more detail. Get straight to the point: no filler, no restating the "
    "question, no long lists read aloud (send those by message instead). Ask at most one "
    "short question at a time. Pause and let the caller talk."
)


def assistant_name() -> str:
    return _env_str("VOICE_ASSISTANT_NAME", "Kaya") or "Kaya"


def assistant_intro() -> str:
    return _env_str("VOICE_ASSISTANT_INTRO", DEFAULT_ASSISTANT_INTRO) or DEFAULT_ASSISTANT_INTRO


def _message_style_note(policy: dict[str, Any]) -> str:
    try:
        import chitragupta_store

        style = chitragupta_store.message_style(policy.get("chat_id"))
    except Exception:
        return ""
    return (
        f"\nMESSAGE STYLE for Telegram messages you send this caller: {style} If they ask "
        "for a particular format for one message, follow it; if they want it for all "
        "future messages, save it with set_message_style."
    )


def voice_identity_and_style() -> str:
    style = _env_str("VOICE_REPLY_STYLE", DEFAULT_REPLY_STYLE) or DEFAULT_REPLY_STYLE
    return (
        f"\n\nIDENTITY: your name is {assistant_name()}, a voice assistant set up by HRM. "
        "Chitragupta is your background agent and speaks in its own voice, addressing you by "
        "name; it is a colleague, not you. When you introduce yourself "
        f"or are asked who you are, say: \"{assistant_intro()}\" Do not claim to be HRM, and "
        "do not name the underlying AI models or companies.\n"
        f"STYLE (mandatory): {style}"
    )


def build_system_prompt_for_policy(policy: dict[str, Any] | None, base_prompt: str = "") -> str:
    """Append / replace routing rules based on who is on the call."""
    if not policy:
        return (
            (base_prompt or "")
            + " This call has no authorized caller policy — refuse tool work and end the call."
        )

    name = str(policy.get("greeting_name") or policy.get("display") or "the caller")
    role = str(policy.get("role") or "caller")
    default_agent = default_agent_for_policy(policy)
    allowed = policy.get("allowed_agents")

    if allowed is None:
        route = (
            f"You are on a private Telegram voice call with {name} (owner). "
            f"Default handoff agent='{default_agent}'. "
            "When the caller names another configured agent or system, pass that name as agent=<name>. "
            "Confirm routing in one short phrase whenever you use a non-default agent."
        )
    else:
        only = ", ".join(str(a) for a in allowed)
        persona = str(policy.get("persona") or "").strip()
        voice_as = (
            f"Speak as {persona}. "
            if persona
            else ""
        )
        route = (
            f"You are on a private Telegram voice call with {name} ({role}). "
            f"{voice_as}"
            f"You may ONLY use hermes_send with agent in [{only}]. "
            f"Default agent='{default_agent}'. "
            "Never route to any agent outside that list. "
            "If they ask for another agent or someone else's data, politely refuse and "
            "offer to help via their own agent only."
        )

    extra = (
        f" Caller id={policy.get('chat_id')}. "
        "Be warm, concise, and useful. For actionable work use hermes_send. "
        "When they say bye, use request_call_end after a short closing."
        + voice_identity_and_style()
        + _message_style_note(policy)
        + (
            "\n\nOUTBOUND CALL: you placed this call; they did not call you. Why you are "
            f"calling (your task): {policy['outbound_task']}"
            + (f"\nContext for this call: {policy['outbound_context']}" if policy.get("outbound_context") else "")
            + "\nCarry out the task, then follow the conversation. If it needs background "
            "work, hand it to Chitragupta as usual."
            if policy.get("outbound_task") else ""
        )
        + (
            "\n\nPAST CONTEXT - summaries of earlier calls with this caller, MOST RECENT FIRST "
            "(the first entry, marked LAST CALL, is the previous call):\n"
            f"{policy['past_context']}\nUse it naturally when relevant (follow-ups, open items); "
            "do not recite it. For details of an earlier call, use recall_calls or ask Chitragupta."
            if policy.get("past_context") else ""
        )
    )

    if base_prompt and "VOICE_SYSTEM_PROMPT" in os.environ:
        # User supplied full prompt — still inject hard routing rules at the end.
        return f"{base_prompt.strip()}\n\nCALLER POLICY (mandatory):\n{route}{extra}"

    # Built-in compact prompt when no override
    if base_prompt:
        return f"{base_prompt.strip()}\n\nCALLER POLICY (mandatory):\n{route}{extra}"

    return (
        f"You are answering a Telegram private voice call with {name}. "
        "Speak at a brisk natural pace. You are the real-time voice front-end; "
        "Hermes is the deep work layer. "
        f"{route}{extra}"
    )


def build_outbound_first_message(policy: dict[str, Any]) -> str:
    """Opening of a call we placed: intro, then the reason for calling."""
    name = str(policy.get("greeting_name") or "").strip()
    return (
        f"You placed this call{' to ' + name if name else ''} and they just picked up. "
        f"Open by saying: \"{('Hi ' + name + ', ') if name else 'Hi, '}{assistant_intro()}\" "
        f"then say why you are calling and start on it: {policy.get('outbound_task')}. "
        "Keep the opening under 15 seconds, then pause for their reply."
    )


def build_inbound_first_message(policy: dict[str, Any] | None) -> str:
    if not policy:
        return "This call is not authorized. End the call politely."
    past = ""
    if policy.get("past_context") and _env_str("VOICE_GREETING_MENTION_PAST", "1").lower() not in {"0", "false", "no"}:
        past = (
            "Then, in one short phrase, mention what you talked about on the most recent call "
            "(the PAST CONTEXT entry marked LAST CALL - not older ones), e.g. 'Last time we "
            "worked on X.' "
        )
    return (
        f"Someone called you. Greet them by saying exactly: \"{assistant_intro()}\" "
        + past
        + "Then ask in a few words how you can help. Nothing else."
    )