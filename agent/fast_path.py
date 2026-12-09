"""A1: fast path + template cache.

    ticket -> rule-based triage (regex/keywords, no LLM)
              confident?  -> tools -> rules -> approved template filled with fresh facts   (0 LLM calls)
              not sure    -> fall back to the A0 LLM graph

Templates hold wording only; every fact (status, dates, prices, tracking) is
filled in from the tools at request time, so a cached reply is never stale and
can never leak another customer's data.
"""

import re
import time

from agent import tools
from agent.graph import run_ticket as llm_agent
from agent.templates import TEMPLATES

ORDER_ID = re.compile(r"\bORD-\d{4,6}\b", re.IGNORECASE)

KEYWORDS = {
    "damaged_item": ["broken", "damaged", "damage", "crack", "defective", "shattered", "smashed"],
    "return_request": ["return", "send back", "send it back", "refund"],
    "order_status": ["where is", "status", "tracking", "shipped", "arrive", "update", "news on",
                     "late", "not here", "hasn't come", "haven't received"],
    "product_question": ["how much", "price", "cost", "in stock", "available"],
}
ANGER_WORDS = ["ridiculous", "worst", "disputing", "dispute", "chargeback", "lawyer",
               "1 star", "one star", "scam", "unacceptable"]

# Template-cache statistics, so the hit rate can be reported.
STATS = {"hits": 0, "misses": 0}


def _norm(text: str) -> str:
    return re.sub(r"\s*[-‐-―]\s*", " - ", text.lower())


def is_angry(text: str) -> bool:
    text = ORDER_ID.sub("", text)  # order ids are upper-case but not shouting
    letters = [c for c in text if c.isalpha()]
    caps_ratio = sum(c.isupper() for c in letters) / max(len(letters), 1)
    shouting = any(w.isupper() and len(w) >= 4 for w in text.split())
    return (any(w in text.lower() for w in ANGER_WORDS) or "!!" in text
            or caps_ratio > 0.3 or shouting)


def triage(text: str) -> dict | None:
    """Return a classification if the rules are sure, else None (-> LLM)."""
    low = text.lower()
    matched = [intent for intent, words in KEYWORDS.items() if any(w in low for w in words)]
    # Damage words are the strongest signal: "arrived broken, I want a refund"
    # is a damage claim, not an order-status question or a return.
    if "damaged_item" in matched:
        matched = ["damaged_item"]
    if len(matched) != 1:
        return None
    intent = matched[0]
    m = ORDER_ID.search(text)
    order_id = m.group(0).upper() if m else None

    item = None
    if intent == "product_question":
        norm = _norm(text)
        exact = [p for p in tools._products() if _norm(p["name"]) in norm]
        if len(exact) != 1:
            return None  # unclear which product: let the LLM handle it
        item = exact[0]["name"]
    elif order_id and intent in ("return_request", "damaged_item"):
        order = tools.look_up_order(order_id)
        if order:
            hits = [i["name"] for i in order["items"] if i["name"].split(" - ")[0].lower() in low]
            item = hits[0] if hits else None
    return {"intent": intent, "order_id": order_id, "item": item, "angry": is_angry(text)}


def _order_outcome(c: dict, facts: dict) -> tuple[str, dict]:
    """Pick the template key and the values to fill in."""
    if not c["order_id"]:
        return "missing_order_id", {}
    order = tools.look_up_order(c["order_id"])
    if order is None:
        return "order_not_found", {"order_id": c["order_id"]}
    facts["order"] = order
    values = {"order_id": order["order_id"], "carrier": order["carrier"],
              "tracking": order["tracking_number"], "shipped": order["shipped_date"],
              "delivered": order["delivered_date"]}
    if c["intent"] == "order_status":
        return f"status_{order['status']}", values
    if c["intent"] == "return_request":
        check = tools.check_return(order, c["item"])
        facts["return_check"] = check
        values |= check
        if check["eligible"]:
            return "return_eligible", values
        if "final sale" in check["reason"]:
            return "return_final_sale", values
        if "not delivered" in check["reason"]:
            return "return_not_delivered", values
        return "return_window_expired", values
    check = tools.check_damage_claim(order, c["item"])  # damaged_item
    facts["damage_check"] = check
    values |= check
    if check["needs_approval"]:
        return "ESCALATE", values
    if order["status"] != "delivered":
        return "damage_not_delivered", values  # no template yet -> LLM fallback
    return ("damage_valid" if check["valid"] else "damage_invalid"), values


async def run_ticket(text: str) -> dict:
    start = time.perf_counter()
    c = triage(text)
    if c is None:
        STATS["misses"] += 1
        out = await llm_agent(text)
        return out | {"path": "llm", "latency_s": time.perf_counter() - start}

    facts: dict = {}
    escalation_reason = ""
    if c["angry"]:
        key, values = "ESCALATE", {}
        escalation_reason = "angry customer / threatens chargeback or reviews"
    elif c["intent"] == "product_question":
        p = next(p for p in tools._products() if p["name"] == c["item"])
        facts["products"] = [p]
        key = "product_in_stock" if p["in_stock"] else "product_out_of_stock"
        values = {"name": p["name"], "price": p["price"]}
    else:
        key, values = _order_outcome(c, facts)
        if key == "ESCALATE":
            escalation_reason = "damaged-item refund above approval limit"

    if key != "ESCALATE" and key not in TEMPLATES:
        STATS["misses"] += 1
        out = await llm_agent(text)
        return out | {"path": "llm", "latency_s": time.perf_counter() - start}

    STATS["hits"] += 1
    escalated = key == "ESCALATE"
    return {
        "intent": c["intent"],
        "escalated": escalated,
        "escalation_reason": escalation_reason,
        "reply": "" if escalated else TEMPLATES[key].format(**values),
        "facts": facts,
        "classification": c,
        "llm_calls": 0,
        "tokens": 0,
        "path": "fast",
        "latency_s": time.perf_counter() - start,
    }
