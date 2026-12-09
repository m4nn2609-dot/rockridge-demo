"""A5: multi-agent harness with a learning router.

    triage ─ rules (0 tokens) ─┐
           └ LLM if rules unsure┤
                                v
    specialist (code) ── facts, decision, proposed actions ──> harness permissions
                                │                               (auto / needs approval / forbidden)
          guardrails ── angry, unknown request, action needs approval ──> draft ─> human (interrupt)
                                │
    router (bandit) ── template | small LLM | large LLM
                                │
    verifier ── pass ─> send
              └ fail ─> retry on the large model once ─> still failing ─> human

Every step is written to a per-ticket trace. The learner (agent/learner.py)
updates the router between rounds and turns human-approved replies into new
templates, so cheap paths cover more tickets over time.
"""

import json
import operator
import os
import time
import uuid
from typing import Annotated

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from agent import tools
from agent.a4 import A4State, _system, draft, human, run_on, resume_on
from agent.fast_path import is_angry, triage as rule_triage
from agent.harness import ActionLog, Tier, Trace, tier_for
from agent.lean import CLASSIFY_MODEL, RESPOND_MODEL, _match_item, _usage, classify as llm_classify
from agent.learner import load_learned
from agent.llm_call import call
from agent.models import chat
from agent.router import Router
from agent.templates import TEMPLATES
from agent.verifier import verify

SMALL_MODEL = os.getenv("A5_SMALL_MODEL", CLASSIFY_MODEL)
LARGE_MODEL = os.getenv("A5_LARGE_MODEL", RESPOND_MODEL)
MIN_CONFIDENCE = 0.6

_writers = {
    "small": chat(SMALL_MODEL, "small", reasoning_effort="low", max_tokens=700),
    "large": chat(LARGE_MODEL, "large", reasoning_effort="low", max_tokens=700),
}
ROUTER = Router()
LEARNED_TEMPLATES: dict[str, str] = load_learned()  # grown by agent/learner.py between rounds


class A5State(A4State, total=False):
    source: str          # "rules" or "llm" triage
    outcome: str         # specialist's decision key, e.g. "return_eligible"
    values: dict         # facts to fill a template with
    actions: list[dict]
    arm: str
    context: str
    trace: Annotated[list[dict], operator.add]


def _ev(step: str, summary: str, ms: float = 0.0, tokens: int = 0) -> list[dict]:
    return [{"step": step, "summary": summary, "ms": round(ms, 2), "tokens": tokens,
             "at": time.perf_counter()}]


# --------------------------------------------------------------------------- triage

async def triage(state: A5State) -> A5State:
    t0 = time.perf_counter()
    c = rule_triage(state["ticket"])
    if c is not None:
        c = c | {"sentiment": "angry" if c["angry"] else "calm", "threatens_escalation": False,
                 "confidence": 1.0}
        return {"classification": c, "source": "rules",
                "trace": _ev("triage", f"rules: {c['intent']}, angry={c['angry']}",
                             (time.perf_counter() - t0) * 1000)}
    out = await llm_classify(state)
    c = out["classification"]
    c["angry"] = c["sentiment"] == "angry" or c["threatens_escalation"] or is_angry(state["ticket"])
    return {**out, "classification": c, "source": "llm",
            "trace": _ev("triage", f"LLM: {c['intent']} ({c['confidence']:.2f}), angry={c['angry']}",
                         (time.perf_counter() - t0) * 1000, out.get("tokens", 0))}


# --------------------------------------------------------------------------- specialists

def _order_specialist(c: dict, ticket: str) -> tuple[str, dict, dict, list[dict]]:
    """Returns (outcome, template values, facts, proposed actions)."""
    if not c.get("order_id"):
        return "missing_order_id", {}, {"order": "MISSING: ask for the order number"}, []
    order = tools.look_up_order(c["order_id"])
    if order is None:
        return ("order_not_found", {"order_id": c["order_id"]},
                {"order": f"NOT FOUND: ask to double-check order number {c['order_id']}"}, [])
    facts = {"order": {k: order[k] for k in ("order_id", "status", "order_date", "shipped_date",
                                             "delivered_date", "carrier", "tracking_number")
                       if order[k] is not None},
             "customer_first_name": order["customer_name"].split()[0]}
    values = {"first_name": facts["customer_first_name"],
              "order_id": order["order_id"], "carrier": order["carrier"],
              "tracking": order["tracking_number"], "shipped": order["shipped_date"],
              "delivered": order["delivered_date"]}
    if c["intent"] == "order_status":
        return f"status_{order['status']}", values, facts, []
    item = _match_item(order, c.get("item"), ticket)
    if item is None:
        facts["item"] = "UNCLEAR: ask which item: " + ", ".join(i["name"] for i in order["items"])
        return "item_unclear", values, facts, []
    if c["intent"] == "return_request":
        check = tools.check_return(order, item["name"])
        facts["return_check"] = check
        if check["eligible"]:
            return ("return_eligible", values | check, facts,
                    [{"action": "create_return_label", "args": {"order_id": order["order_id"],
                                                                "item": item["name"]}}])
        key = ("return_final_sale" if "final sale" in check["reason"] else
               "return_not_delivered" if "not delivered" in check["reason"] else "return_window_expired")
        return key, values | check, facts, []
    check = tools.check_damage_claim(order, item["name"])  # damaged_item
    facts["damage_check"] = check
    if check["valid"]:
        # The customer may pick a refund: pre-authorise it so the permission tier decides.
        return ("damage_valid", values | check, facts,
                [{"action": "authorize_refund", "args": {"order_id": order["order_id"],
                                                     "amount": item["price"]}}])
    if order["status"] != "delivered":
        return "damage_not_delivered", values | check, facts, []
    return "damage_invalid", values | check, facts, []


def _product_specialist(c: dict, ticket: str) -> tuple[str, dict, dict, list[dict]]:
    exact = [p for p in tools._products() if p["name"].lower() in ticket.lower()]
    scored = tools.search_products_scored(ticket) or tools.search_products_scored(c.get("item"))
    if not exact and not scored:
        # No product matches at all: probably not a product question (account, invoice,
        # wholesale...). Guessing would answer the wrong question, so a human takes it.
        return "no_product_match", {}, {}, []
    if len(exact) == 1:
        p = exact[0]
    elif len(scored) == 1 or (len(scored) > 1 and scored[0][0] > scored[1][0]):
        p = scored[0][1]  # one product matches clearly best
    else:
        return ("product_unclear", {}, {"products": [{k: x[k] for k in ("name", "price", "in_stock")}
                                                      for _, x in scored]}, [])
    facts = {"products": [{k: p[k] for k in ("name", "price", "in_stock")}]}
    return ("product_in_stock" if p["in_stock"] else "product_out_of_stock",
            {"name": p["name"], "price": p["price"]}, facts, [])


def specialist(state: A5State) -> A5State:
    t0 = time.perf_counter()
    c = state["classification"]
    reason = ""
    if c["intent"] == "other":
        outcome, values, facts, actions = "other", {}, {}, []
        reason = "request outside what the agents handle"
    elif c["intent"] == "product_question":
        outcome, values, facts, actions = _product_specialist(c, state["ticket"])
        if outcome == "no_product_match":
            reason = "no matching product: likely not a product question"
    else:
        outcome, values, facts, actions = _order_specialist(c, state["ticket"])

    log, trace = ActionLog(), Trace()
    for a in actions:
        if log.request(a["action"], a["args"], trace) is not Tier.AUTO and not reason:
            reason = f"action {a['action']} {a['args']} needs human approval"
    if not reason and c.get("angry"):
        reason = "angry customer / threatens chargeback or reviews"
    if not reason and c.get("confidence", 1.0) < MIN_CONFIDENCE:
        reason = f"low triage confidence ({c['confidence']:.2f})"

    actions_out = ([a | {"tier": "auto"} for a in log.executed]
                   + [a | {"tier": "needs_approval"} for a in log.pending]
                   + [a | {"tier": "forbidden"} for a in log.blocked])
    summary = f"{c['intent']} specialist -> {outcome}" + (f"; actions: {[a['action'] + ':' + a['tier'] for a in actions_out]}" if actions_out else "")
    return {"outcome": outcome, "values": values, "facts": facts, "actions": actions_out,
            "escalate": bool(reason), "escalation_reason": reason,
            "trace": _ev("specialist", summary, (time.perf_counter() - t0) * 1000)
            + ([] if not reason else _ev("guardrail", f"to human: {reason}"))}


# --------------------------------------------------------------------------- router + writers

def route(state: A5State) -> A5State:
    ctx = Router.context(state["classification"]["intent"], state["outcome"])
    available = (["template"] if state["outcome"] in TEMPLATES or state["outcome"] in LEARNED_TEMPLATES
                 else []) + ["small", "large"]
    arm, samples = ROUTER.choose(ctx, available)
    return {"arm": arm, "context": ctx,
            "trace": _ev("router", f"{ctx}: {arm}  (sampled " +
                         ", ".join(f"{a}={p:.2f}" for a, p in samples.items()) + ")")}


async def write(state: A5State) -> A5State:
    t0 = time.perf_counter()
    arm = state["arm"]
    if arm == "template":
        template = TEMPLATES.get(state["outcome"]) or LEARNED_TEMPLATES[state["outcome"]]
        reply = template.format(**state["values"])
        return {"reply": reply, "trace": _ev("writer", "template filled", (time.perf_counter() - t0) * 1000)}
    model, llm = _writers[arm]
    msg, cached = await call(llm, [
        ("system", _system(state["classification"]["intent"], state.get("examples"))),
        ("human", f"Customer: {state['ticket']}\nFacts: "
                  + json.dumps(state["facts"], separators=(",", ":"))),
    ], model=model, kind=f"write_{arm}", usage_of=lambda m: _usage(m)["tokens"])
    usage = _usage(msg)
    return {"reply": msg.content.strip(), "llm_calls": 1, "cached_calls": int(cached), **usage,
            "trace": _ev("writer", f"{arm} model wrote reply", (time.perf_counter() - t0) * 1000,
                         usage["tokens"])}


def check(state: A5State) -> A5State:
    problems = verify(state["reply"], state["facts"])
    return {"problems": problems, "verifier_flags": int(bool(problems)),
            "trace": _ev("verifier", "pass" if not problems else "FAIL: " + "; ".join(problems))}


def after_check(state: A5State) -> str:
    if not state["problems"]:
        return "send"
    return "escalate_model" if state["arm"] != "large" else "to_human"


def escalate_model(state: A5State) -> A5State:
    return {"arm": "large", "revisions": 1,
            "trace": _ev("router", f"{state['arm']} failed verification: retry on large model")}


def verifier_to_human(state: A5State) -> A5State:
    return {"escalate": True, "draft": state["reply"], "reply": "",
            "escalation_reason": "verifier: " + "; ".join(state["problems"]),
            "trace": _ev("guardrail", "large model also failed verification: to human")}


async def draft_traced(state: A5State) -> A5State:
    out = await draft(state)
    return out | {"trace": _ev("draft", "suggested reply for specialist", 0, out.get("tokens", 0))
                  if out else _ev("draft", "using failed reply as draft")}


def human_traced(state: A5State) -> A5State:
    out = human(state)
    return out | {"trace": _ev("human", f"specialist: {out['human_action']}")}


def build_graph(retrieve=None):
    """A5 graph. With `retrieve` (A6), tickets routed to an LLM writer first fetch
    approved past replies as style examples; template-routed tickets skip it (0 cost)."""
    g = StateGraph(A5State)
    for name, fn in [("triage", triage), ("specialist", specialist), ("route", route),
                     ("write", write), ("check", check), ("escalate_model", escalate_model),
                     ("verifier_to_human", verifier_to_human), ("draft", draft_traced),
                     ("human", human_traced)]:
        g.add_node(name, fn)
    g.add_edge(START, "triage")
    g.add_edge("triage", "specialist")
    g.add_conditional_edges("specialist", lambda s: "draft" if s["escalate"] else "route")
    if retrieve:
        g.add_node("retrieve", retrieve)
        g.add_conditional_edges("route", lambda s: "write" if s["arm"] == "template" else "retrieve")
        g.add_edge("retrieve", "write")
    else:
        g.add_edge("route", "write")
    g.add_edge("write", "check")
    g.add_conditional_edges("check", after_check, {"send": END, "escalate_model": "escalate_model",
                                                   "to_human": "verifier_to_human"})
    g.add_edge("escalate_model", "write")
    g.add_edge("verifier_to_human", "draft")
    g.add_edge("draft", "human")
    g.add_edge("human", END)
    return g.compile(checkpointer=InMemorySaver())


GRAPH = build_graph()


def render_trace(events: list[dict]) -> str:
    t0 = events[0]["at"] if events else 0
    return "\n".join(f"{(e['at'] - t0) * 1000:>8.1f} ms  {e['step']:<11} {e['summary']}"
                     + (f"  [{e['tokens']} tok]" if e["tokens"] else "") for e in events)


async def run_ticket(text: str) -> dict:
    out = await run_on(GRAPH, text)
    values = (await GRAPH.aget_state({"configurable": {"thread_id": out["thread_id"]}})).values
    return out | {k: values.get(k) for k in ("source", "outcome", "values", "arm", "context", "actions", "trace")} \
               | {"path": "fast" if values.get("arm") == "template" and values.get("source") == "rules"
                  and not values.get("escalate") else "llm"}


async def resume(thread_id: str, decision: dict) -> dict:
    return await resume_on(GRAPH, thread_id, decision)
