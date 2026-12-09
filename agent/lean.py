"""A2: lean prompts + model split.

Same flow and business rules as A0, but every LLM call is made cheaper:
  - classify on gpt-oss-20b, reply on gpt-oss-120b: each model has its own
    tokens-per-minute budget, so splitting doubles the usable throughput
  - reasoning_effort="low": gpt-oss "thinks" before answering, and those hidden
    tokens count against the budget; triage and short replies need little of it
  - only the policy section for the ticket's intent goes in the prompt
  - facts are sent as compact JSON with only the fields the reply needs
  - if the customer's item is unclear in a multi-item order, ask instead of
    guessing (A0 silently picked the first item)
"""

import json
import operator
import os
import time
from typing import Annotated

from langgraph.graph import END, START, StateGraph

from agent import tools
from agent.fast_path import is_angry
from agent.graph import Classification, State, escalate
from agent.graph import decide as base_decide
from agent.llm_call import call
from agent.models import chat

CLASSIFY_MODEL = os.getenv("A2_CLASSIFY_MODEL", "openai/gpt-oss-20b")
RESPOND_MODEL = os.getenv("A2_RESPOND_MODEL", "openai/gpt-oss-120b")

# No fixed requests/sec cap: llm_call.TokenBudget paces calls by real token usage.
CLASSIFY_MODEL, _classifier = chat(CLASSIFY_MODEL, "small", reasoning_effort="low")
_classifier = _classifier.with_structured_output(Classification, include_raw=True)
RESPOND_MODEL, _writer = chat(RESPOND_MODEL, "large", reasoning_effort="low", max_tokens=700)

CLASSIFY_SYSTEM = (
    "Triage a store support ticket. intent: order_status (shipping/tracking/delays), "
    "return_request (return or refund an unwanted item), damaged_item (broken/defective), "
    "product_question (price/stock/details), other. sentiment: calm|frustrated|angry. "
    "Describing a problem (damaged, late, wrong item) is NOT anger: use calm or frustrated. "
    "angry only for shouting (CAPS, !!!), insults, or threats (chargeback, lawyer, bad reviews). "
    "Extract order id (ORD-12345) and item name if given."
)

BASE_RULES = ("You are a concise, friendly store support agent. Use ONLY the facts given; never "
              "invent dates, prices, tracking numbers or policies. Under 90 words. "
              "Sign off as \"The Support Team\".")
INTENT_RULES = {
    "order_status": "State the order status in plain words; include carrier and tracking number if present.",
    "return_request": "Say whether the item is eligible for return and why; if eligible give the return-by date.",
    "damaged_item": "If the claim is valid offer a replacement or refund; otherwise explain why not.",
    "product_question": "Give the exact price and whether it is in stock.",
}
ORDER_FIELDS = ("order_id", "status", "shipped_date", "delivered_date", "carrier", "tracking_number")


def _policy_sections() -> dict[str, str]:
    sections, current = {}, None
    for line in tools.policies().splitlines():
        if line.startswith("## "):
            current = line[3:].strip()
            sections[current] = ""
        elif current:
            sections[current] += line + "\n"
    return sections


POLICY_FOR_INTENT = {
    "order_status": "Shipping",
    "return_request": "Returns",
    "damaged_item": "Damaged or defective items",
}


def _usage(msg) -> dict:
    u = getattr(msg, "usage_metadata", None) or {}
    return {"tokens": u.get("total_tokens", 0), "tokens_in": u.get("input_tokens", 0),
            "tokens_out": u.get("output_tokens", 0)}


def _match_item(order: dict, *hints: str | None) -> dict | None:
    """The order line the customer means, or None if it is genuinely unclear."""
    if len(order["items"]) == 1:
        return order["items"][0]
    for hint in filter(None, hints):
        h = hint.lower()
        for item in order["items"]:
            if item["name"].split(" - ")[0].lower() in h or h in item["name"].lower():
                return item
    return None


async def classify(state: State) -> State:
    out, cached = await call(_classifier, [("system", CLASSIFY_SYSTEM), ("human", state["ticket"])],
                             model=CLASSIFY_MODEL, kind="classify",
                             usage_of=lambda o: _usage(o["raw"])["tokens"])
    if out["parsed"] is None:
        raise ValueError(f"classifier output did not parse: {out['parsing_error']}")
    c = out["parsed"].model_dump()
    # Small models read "damaged" or "late" as anger and escalate calm customers. Keep the
    # LLM's "angry" only if the rule-based detector agrees or the customer actually threatens.
    if c["sentiment"] == "angry" and not (is_angry(state["ticket"]) or c["threatens_escalation"]):
        c["sentiment"] = "frustrated"
    return {"classification": c, "llm_calls": 1, "cached_calls": int(cached), **_usage(out["raw"])}


async def gather(state: State) -> State:
    c = state["classification"]
    facts: dict = {}
    if c["intent"] in ("order_status", "return_request", "damaged_item"):
        order = tools.look_up_order(c["order_id"])
        if not c["order_id"]:
            facts["order"] = "MISSING: ask for the order number"
        elif order is None:
            facts["order"] = f"NOT FOUND: ask to double-check order number {c['order_id']}"
        else:
            facts["order"] = {k: order[k] for k in ORDER_FIELDS if order[k] is not None}
            if c["intent"] != "order_status":
                item = _match_item(order, c["item"], state["ticket"])
                if item is None:
                    facts["item"] = ("UNCLEAR: ask which item they mean: "
                                     + ", ".join(i["name"] for i in order["items"]))
                elif c["intent"] == "return_request":
                    facts["return_check"] = tools.check_return(order, item["name"])
                else:
                    facts["damage_check"] = tools.check_damage_claim(order, item["name"])
    elif c["intent"] == "product_question":
        facts["products"] = [{k: p[k] for k in ("name", "price", "in_stock")}
                             for p in tools.search_products(c["item"] or state["ticket"])]
    return {"facts": facts}


def decide(state: State) -> State:
    """A0's rules, plus: a "product question" that matches no product is probably not
    one (account, invoice, wholesale...), so a human takes it instead of a guess."""
    out = base_decide(state)
    c, facts = state["classification"], state["facts"]
    if not out["escalate"] and c["intent"] == "product_question" and not facts.get("products"):
        return {"escalate": True, "escalation_reason": "no matching product: likely not a product question"}
    return out


async def respond(state: State) -> State:
    intent = state["classification"]["intent"]
    system = BASE_RULES + " " + INTENT_RULES.get(intent, "")
    section = POLICY_FOR_INTENT.get(intent)
    if section:
        system += f"\n\nPolicy ({section}):\n" + _policy_sections()[section].strip()
    msg, cached = await call(_writer, [
        ("system", system),
        ("human", f"Customer: {state['ticket']}\nFacts: "
                  + json.dumps(state["facts"], separators=(",", ":"))),
    ], model=RESPOND_MODEL, kind="respond", usage_of=lambda m: _usage(m)["tokens"])
    return {"reply": msg.content.strip(), "llm_calls": 1, "cached_calls": int(cached), **_usage(msg)}


class LeanState(State, total=False):
    tokens_in: Annotated[int, operator.add]
    tokens_out: Annotated[int, operator.add]
    cached_calls: Annotated[int, operator.add]


def build_graph():
    g = StateGraph(LeanState)
    for name, fn in [("classify", classify), ("gather", gather), ("decide", decide),
                     ("respond", respond), ("escalate", escalate)]:
        g.add_node(name, fn)
    g.add_edge(START, "classify")
    g.add_edge("classify", "gather")
    g.add_edge("gather", "decide")
    g.add_conditional_edges("decide", lambda s: "escalate" if s["escalate"] else "respond")
    g.add_edge("respond", END)
    g.add_edge("escalate", END)
    return g.compile()


GRAPH = build_graph()


async def run_ticket(text: str) -> dict:
    start = time.perf_counter()
    s = await GRAPH.ainvoke({"ticket": text, "llm_calls": 0, "tokens": 0, "tokens_in": 0, "tokens_out": 0,
                               "cached_calls": 0})
    return {
        "intent": s["classification"]["intent"],
        "escalated": s["escalate"],
        "escalation_reason": s["escalation_reason"],
        "reply": s.get("reply", ""),
        "facts": s["facts"],
        "classification": s["classification"],
        "llm_calls": s["llm_calls"],
        "tokens": s["tokens"],
        "tokens_in": s["tokens_in"],
        "tokens_out": s["tokens_out"],
        "cached_calls": s["cached_calls"],
        "latency_s": time.perf_counter() - start,
    }
