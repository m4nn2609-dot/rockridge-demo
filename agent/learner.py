"""Offline learner for A5, run between rounds (never in a ticket's critical path).

From each round's reviewed results it:
  1. updates the router: reward 1 if the reply was approved by review (here: the
     evaluator's correctness checks stand in for QA review), else 0;
  2. learns templates: an approved LLM reply for an outcome that has no template
     is turned into one by replacing its facts with placeholders. It is kept only
     if re-filling it reproduces the original reply exactly and no other
     customer's facts remain in it.
"""

import json
import re
from pathlib import Path

from agent.router import Router
from agent.templates import TEMPLATES
from agent.verifier import ISO_DATE, MONEY, ORDER_ID, TRACKING

TEMPLATES_PATH = Path(__file__).resolve().parent.parent / "data" / "learned_templates.json"
_FACT_PATTERNS = [ISO_DATE, MONEY, ORDER_ID, TRACKING]


def load_learned() -> dict[str, str]:
    return json.loads(TEMPLATES_PATH.read_text()) if TEMPLATES_PATH.exists() else {}


def templatize(reply: str, values: dict) -> str | None:
    """Replace fact values with {placeholders}; None if the result isn't a safe template."""
    template = reply.replace("{", "{{").replace("}", "}}")
    # longest values first, so "ORD-10034" is replaced before a substring of it could be
    for key, val in sorted(values.items(), key=lambda kv: -len(str(kv[1]))):
        if val is None or isinstance(val, bool) or key in ("reason", "eligible", "valid", "needs_approval"):
            continue
        text = f"{val:.2f}" if isinstance(val, float) else str(val)
        if len(text) >= 3 and text in template:
            template = template.replace(text, "{" + key + (":.2f" if isinstance(val, float) else "") + "}")
    try:
        if template.format(**values) != reply:
            return None
    except (KeyError, ValueError, IndexError):
        return None
    leftover = re.sub(r"(?<!\{)\{[^{}]+\}(?!\})", "", template)  # drop placeholders, keep the wording
    if any(p.search(leftover) for p in _FACT_PATTERNS):
        return None  # a date/price/id that isn't a placeholder: specific to one customer
    return template


def learn(results: list[dict], router: Router, learned: dict[str, str]) -> dict:
    stats = {"router_updates": 0, "new_templates": []}
    for r in results:
        out = r["output"]
        ctx, arm = out.get("context"), out.get("arm")
        if out.get("escalated") or not ctx or not arm:
            continue
        router.update(ctx, arm, bool(r["correct"]))
        stats["router_updates"] += 1
        outcome = out.get("outcome")
        if (r["correct"] and arm != "template" and outcome and outcome not in learned and outcome not in TEMPLATES
                and out.get("values") is not None):
            if template := templatize(out["reply"], out["values"]):
                learned[outcome] = template
                stats["new_templates"].append(outcome)
    router.save()
    TEMPLATES_PATH.write_text(json.dumps(learned, indent=1))
    return stats
