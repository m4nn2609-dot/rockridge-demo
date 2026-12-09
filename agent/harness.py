"""Harness services shared by the A5 agents: tracing and permissioned actions.

Trace
    One timeline per ticket: every step (agent, tool, LLM call, verifier, human)
    with its duration, tokens and a short summary of what it decided.

Actions
    Agents don't just write text, they *do* things: create return labels, issue
    refunds, send replacements, cancel orders. Each action has a permission tier
    enforced here, not in a prompt:
      AUTO      - executed immediately
      APPROVAL  - queued until a human approves it
      FORBIDDEN - never executed by the AI, whatever it asks for
    Actions are simulated (recorded, not sent anywhere).
"""

import time
from dataclasses import dataclass, field
from enum import Enum

from data.generate import REFUND_APPROVAL_LIMIT


class Tier(str, Enum):
    AUTO = "auto"
    APPROVAL = "needs_approval"
    FORBIDDEN = "forbidden"


@dataclass
class Trace:
    events: list[dict] = field(default_factory=list)
    _t0: float = field(default_factory=time.perf_counter)

    def log(self, step: str, summary: str, ms: float = 0.0, tokens: int = 0, **data) -> None:
        self.events.append({"t_ms": round((time.perf_counter() - self._t0) * 1000, 2),
                            "step": step, "summary": summary, "ms": round(ms, 2),
                            "tokens": tokens, **data})

    def render(self) -> str:
        return "\n".join(f"{e['t_ms']:>9.1f} ms  {e['step']:<14} {e['summary']}"
                         + (f"  [{e['tokens']} tok]" if e["tokens"] else "") for e in self.events)


def tier_for(action: str, args: dict) -> Tier:
    """Permission policy. Code, not prompt: the LLM cannot talk its way past it."""
    if action in ("update_account", "change_address", "edit_order"):
        return Tier.FORBIDDEN
    if action == "authorize_refund":
        return Tier.AUTO if args.get("amount", 0) <= REFUND_APPROVAL_LIMIT else Tier.APPROVAL
    if action in ("create_return_label", "send_replacement", "cancel_order"):
        return Tier.AUTO
    return Tier.APPROVAL  # unknown actions are never auto-executed


@dataclass
class ActionLog:
    executed: list[dict] = field(default_factory=list)
    pending: list[dict] = field(default_factory=list)
    blocked: list[dict] = field(default_factory=list)

    def request(self, action: str, args: dict, trace: Trace) -> Tier:
        tier = tier_for(action, args)
        entry = {"action": action, "args": args, "tier": tier.value}
        {Tier.AUTO: self.executed, Tier.APPROVAL: self.pending, Tier.FORBIDDEN: self.blocked}[tier].append(entry)
        trace.log("action", f"{action} {args} -> {tier.value}")
        return tier
