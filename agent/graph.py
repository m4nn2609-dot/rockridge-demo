"""Baseline support agent.

    classify (LLM) -> gather facts (tools) -> decide (rules) -> respond (LLM)
                                                            `-> escalate (handoff to a human)

The LLM classifies and writes. Facts come from tools; the escalation decision is
plain code so it is predictable and testable.
"""

import json
import operator
import os
import time
from typing import Annotated, Literal, Optional, TypedDict

from langchain_core.rate_limiters import InMemoryRateLimiter
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from agent import tools
from agent.models import chat, is_local
from agent.prompts import CLASSIFY_SYSTEM, RESPOND_SYSTEM

MODEL = os.getenv("AGENT_MODEL", "openai/gpt-oss-20b")
MIN_CONFIDENCE = 0.6

Intent = Literal["order_status", "return_request", "damaged_item", "product_question", "other"]


class Classification(BaseModel):
    intent: Intent
    sentiment: Literal["calm", "frustrated", "angry"]
    order_id: Optional[str] = Field(None, description="Order id like ORD-12345 if the customer gave one")
    item: Optional[str] = Field(None, description="Product or item the customer refers to, if any")
    threatens_escalation: bool = Field(
        description="Customer threatens a chargeback, legal action, or public bad reviews")
    confidence: float = Field(ge=0, le=1, description="How sure you are about the intent")


class State(TypedDict, total=False):
    ticket: str
    classification: dict
    facts: dict
    escalate: bool
    escalation_reason: str
    reply: str
    llm_calls: Annotated[int, operator.add]
    tokens: Annotated[int, operator.add]


# Groq's free tier allows ~8k tokens/min per model and each call is ~800 tokens,
# so space calls out client-side instead of hammering the API into 429 errors.
_rate_limiter = None if is_local() else InMemoryRateLimiter(
    requests_per_second=float(os.getenv("AGENT_RPS", "0.15")), check_every_n_seconds=0.1)
MODEL, _llm = chat(MODEL, "small", rate_limiter=_rate_limiter)  # BACKEND=ollama -> local model
_classifier = _llm.with_structured_output(Classification, include_raw=True)


def _tokens(msg) -> int:
    usage = getattr(msg, "usage_metadata", None) or {}
    return usage.get("total_tokens", 0)


async def classify(state: State) -> State:
    out = await _classifier.ainvoke([("system", CLASSIFY_SYSTEM), ("human", state["ticket"])])
    if out["parsed"] is None:
        raise ValueError(f"classifier output did not parse: {out['parsing_error']}")
    return {"classification": out["parsed"].model_dump(), "llm_calls": 1,
            "tokens": _tokens(out["raw"])}


async def gather(state: State) -> State:
    c = state["classification"]
    facts: dict = {}
    if c["intent"] in ("order_status", "return_request", "damaged_item"):
        if not c["order_id"]:
            facts["order"] = "MISSING: customer did not give an order id"
        else:
            order = tools.look_up_order(c["order_id"])
            if order is None:
                facts["order"] = f"NOT FOUND: no order with id {c['order_id']}"
            else:
                facts["order"] = {k: order[k] for k in (
                    "order_id", "status", "order_date", "shipped_date", "delivered_date",
                    "carrier", "tracking_number", "total", "items")}
                if c["intent"] == "return_request":
                    facts["return_check"] = tools.check_return(order, c["item"])
                elif c["intent"] == "damaged_item":
                    facts["damage_check"] = tools.check_damage_claim(order, c["item"])
    elif c["intent"] == "product_question":
        facts["products"] = tools.search_products(c["item"] or state["ticket"])
    return {"facts": facts}


def decide(state: State) -> State:
    c, facts = state["classification"], state["facts"]
    reason = None
    if c["intent"] == "other":
        reason = "request outside what the agent handles"
    elif c["sentiment"] == "angry" or c["threatens_escalation"]:
        reason = "angry customer / threatens chargeback or reviews"
    elif c["confidence"] < MIN_CONFIDENCE:
        reason = f"low confidence ({c['confidence']:.2f})"
    elif facts.get("damage_check", {}).get("needs_approval"):
        reason = "damaged-item refund above approval limit"
    return {"escalate": reason is not None, "escalation_reason": reason or ""}


async def respond(state: State) -> State:
    msg = await _llm.ainvoke([
        ("system", RESPOND_SYSTEM.format(policies=tools.policies())),
        ("human", f"Customer message:\n{state['ticket']}\n\n"
                  f"Facts from our systems (JSON):\n{json.dumps(state['facts'], indent=1)}"),
    ])
    return {"reply": msg.content.strip(), "llm_calls": 1, "tokens": _tokens(msg)}


def escalate(state: State) -> State:
    """Hand off to a human. Later rounds pause here with interrupt() and draft a reply."""
    return {"reply": ""}


def build_graph():
    g = StateGraph(State)
    g.add_node("classify", classify)
    g.add_node("gather", gather)
    g.add_node("decide", decide)
    g.add_node("respond", respond)
    g.add_node("escalate", escalate)
    g.add_edge(START, "classify")
    g.add_edge("classify", "gather")
    g.add_edge("gather", "decide")
    g.add_conditional_edges("decide", lambda s: "escalate" if s["escalate"] else "respond")
    g.add_edge("respond", END)
    g.add_edge("escalate", END)
    return g.compile()


GRAPH = build_graph()


async def run_ticket(text: str) -> dict:
    """The agent interface the evaluator uses: ticket text in, result dict out."""
    start = time.perf_counter()
    state = await GRAPH.ainvoke({"ticket": text, "llm_calls": 0, "tokens": 0})
    return {
        "intent": state["classification"]["intent"],
        "escalated": state["escalate"],
        "escalation_reason": state["escalation_reason"],
        "reply": state.get("reply", ""),
        "facts": state["facts"],
        "classification": state["classification"],
        "llm_calls": state["llm_calls"],
        "tokens": state["tokens"],
        "latency_s": time.perf_counter() - start,
    }
