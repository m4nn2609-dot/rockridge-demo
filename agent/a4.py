"""A4: A2 + fact verifier + human-in-the-loop.

    classify -> gather -> decide --ok--> respond -> verify --pass--> send
                             |                        |fail (1st time)
                             |                        v
                             |                     revise (LLM, told exactly what was wrong) -> verify
                             |                        |fail again
                             v                        v
                          draft: suggested reply (own node) -> human: verify it, PAUSE with
                          interrupt() until a human approves, edits or rewrites it

A paused ticket is checkpointed, so a specialist can pick it up later with
`resume(thread_id, decision)`. Nothing unverified ever reaches the customer
without a human seeing it.
"""

import json
import operator
import time
import uuid
from typing import Annotated

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from agent.graph import decide
from agent.lean import (BASE_RULES, INTENT_RULES, POLICY_FOR_INTENT, RESPOND_MODEL, LeanState,
                        _policy_sections, _usage, _writer, classify, gather)
from agent.llm_call import call
from agent.verifier import verify as verify_reply

MAX_REVISIONS = 1


class A4State(LeanState, total=False):
    problems: list[str]
    revisions: Annotated[int, operator.add]
    verifier_flags: Annotated[int, operator.add]
    draft: str
    human_action: str
    examples: list[dict]  # retrieved past replies (A3 only)
    retrieval_ms: float


def _system(intent: str, examples: list[dict] | None = None) -> str:
    system = BASE_RULES + " " + INTENT_RULES.get(intent, "")
    if section := POLICY_FOR_INTENT.get(intent):
        system += f"\n\nPolicy ({section}):\n" + _policy_sections()[section].strip()
    if examples:
        system += ("\n\nApproved replies from our team to similar past tickets. Match their tone, "
                   "greeting and structure. NEVER copy names, order ids, dates, prices or tracking "
                   "numbers from them: those belong to other customers. Use only this ticket's facts."
                   + "".join(f"\n\n--- Example {i}\nCustomer: {e['text']}\nReply: {e['reply']}"
                             for i, e in enumerate(examples, 1)))
    return system


def _facts_json(state) -> str:
    return json.dumps(state["facts"], separators=(",", ":"))


async def _write(state, extra: str, kind: str) -> tuple[str, dict]:
    msg, cached = await call(_writer, [
        ("system", _system(state["classification"]["intent"], state.get("examples")) + extra),
        ("human", f"Customer: {state['ticket']}\nFacts: {_facts_json(state)}"),
    ], model=RESPOND_MODEL, kind=kind, usage_of=lambda m: _usage(m)["tokens"])
    return msg.content.strip(), {"llm_calls": 1, "cached_calls": int(cached), **_usage(msg)}


async def respond(state: A4State) -> A4State:
    reply, usage = await _write(state, "", "respond")
    return {"reply": reply, **usage}


def check(state: A4State) -> A4State:
    problems = verify_reply(state["reply"], state["facts"])
    return {"problems": problems, "verifier_flags": int(bool(problems))}


def after_check(state: A4State) -> str:
    if not state["problems"]:
        return "send"
    return "revise" if state.get("revisions", 0) < MAX_REVISIONS else "to_human"


async def revise(state: A4State) -> A4State:
    feedback = ("\n\nYour previous reply contained claims not supported by the facts:\n- "
                + "\n- ".join(state["problems"])
                + f"\nPrevious reply:\n{state['reply']}\nWrite a corrected reply.")
    reply, usage = await _write(state, feedback, "revise")
    return {"reply": reply, "revisions": 1, **usage}


def verifier_escalation(state: A4State) -> A4State:
    return {"escalate": True, "draft": state["reply"], "reply": "",
            "escalation_reason": "verifier: " + "; ".join(state["problems"])}


async def draft(state: A4State) -> A4State:
    """Suggested reply for the specialist. Kept in its own node: on resume LangGraph
    re-runs the interrupted node from the top, so an LLM call inside `human` would run
    twice and could produce a different draft from the one the specialist saw."""
    if state.get("draft"):
        return {}  # verifier escalation: the failed reply is the draft
    text, usage = await _write(
        state,
        f"\n\nThis ticket was escalated to a human specialist ({state['escalation_reason']}). "
        "Draft a reply for the specialist to review: acknowledge the issue, be empathetic, "
        "and do not promise refunds, compensation or anything not in the facts.",
        "draft")
    return {"draft": text, **usage}


def human(state: A4State) -> A4State:
    """Pause until a specialist decides. No side effects: this node re-runs on resume."""
    decision = interrupt({
        "ticket": state["ticket"],
        "reason": state["escalation_reason"],
        "classification": state["classification"],
        "facts": state["facts"],
        "draft": state["draft"],
        "draft_problems": verify_reply(state["draft"], state["facts"]),
    })
    # decision: {"action": "approve" | "edit" | "rewrite", "reply": str (for edit/rewrite)}
    reply = state["draft"] if decision["action"] == "approve" else decision["reply"]
    return {"reply": reply, "human_action": decision["action"]}


def build_graph(retrieve=None):
    """A4 graph. With `retrieve` (a node function) it becomes A3: retrieval runs after
    gathering facts, and its examples go into every writer prompt."""
    g = StateGraph(A4State)
    for name, fn in [("classify", classify), ("gather", gather), ("decide", decide),
                     ("respond", respond), ("check", check), ("revise", revise),
                     ("verifier_escalation", verifier_escalation), ("draft", draft),
                     ("human", human)]:
        g.add_node(name, fn)
    g.add_edge(START, "classify")
    g.add_edge("classify", "gather")
    if retrieve:
        g.add_node("retrieve", retrieve)
        g.add_edge("gather", "retrieve")
        g.add_edge("retrieve", "decide")
    else:
        g.add_edge("gather", "decide")
    g.add_conditional_edges("decide", lambda s: "draft" if s["escalate"] else "respond")
    g.add_edge("respond", "check")
    g.add_conditional_edges("check", after_check,
                            {"send": END, "revise": "revise", "to_human": "verifier_escalation"})
    g.add_edge("revise", "check")
    g.add_edge("verifier_escalation", "draft")
    g.add_edge("draft", "human")
    g.add_edge("human", END)
    return g.compile(checkpointer=InMemorySaver())


GRAPH = build_graph()
_ZERO = {"llm_calls": 0, "tokens": 0, "tokens_in": 0, "tokens_out": 0, "cached_calls": 0,
         "revisions": 0, "verifier_flags": 0}


def _result(values: dict, thread_id: str, paused: dict | None, start: float) -> dict:
    return {
        "intent": values["classification"]["intent"],
        "escalated": values["escalate"],
        "escalation_reason": values.get("escalation_reason", ""),
        "reply": "" if paused else values.get("reply", ""),
        "draft": paused["draft"] if paused else values.get("draft"),
        "pending_human": paused is not None,
        "thread_id": thread_id,
        "facts": values["facts"],
        "classification": values["classification"],
        **{k: values.get(k, 0) for k in _ZERO},
        "retrieval_ms": values.get("retrieval_ms"),
        "latency_s": time.perf_counter() - start,
    }


async def run_on(graph, text: str) -> dict:
    """Run one ticket through `graph`. Escalated tickets come back paused."""
    start = time.perf_counter()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    out = await graph.ainvoke({"ticket": text, **_ZERO}, config)
    paused = out["__interrupt__"][0].value if "__interrupt__" in out else None
    values = (await graph.aget_state(config)).values
    return _result(values, config["configurable"]["thread_id"], paused, start)


async def resume_on(graph, thread_id: str, decision: dict) -> dict:
    """A specialist's decision on a paused ticket: approve, edit or rewrite."""
    start = time.perf_counter()
    config = {"configurable": {"thread_id": thread_id}}
    await graph.ainvoke(Command(resume=decision), config)
    values = (await graph.aget_state(config)).values
    return _result(values, thread_id, None, start) | {"human_action": values.get("human_action")}


async def run_ticket(text: str) -> dict:
    """Agent interface for the evaluator."""
    return await run_on(GRAPH, text)


async def resume(thread_id: str, decision: dict) -> dict:
    return await resume_on(GRAPH, thread_id, decision)
