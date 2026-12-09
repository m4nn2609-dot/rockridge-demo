"""A6: the combined system = A5 harness + RAG examples for LLM-written replies.

Components (each measured on its own in A1-A5):
  rule triage + code specialists + templates (A1)   -> most tickets with 0 tokens
  lean prompts, low reasoning, model split (A2)     -> cheap LLM calls when needed
  RAG over approved past replies (A3)               -> house style for LLM replies   [A6_RAG=0 to drop]
  verifier + human-in-the-loop (A4)                 -> nothing unverified is sent
  permissioned actions, traces, bandit router,
  learned templates (A5)                            -> gets cheaper as it learns

Protocol: the router and templates are learned on the main eval set
(eval.run_rounds), then A6 is scored on the held-out set it never trained on.
"""

import os
import time

from agent import a5
from agent.a4 import resume_on, run_on
from agent.rag import default_retriever

USE_RAG = os.getenv("A6_RAG", "1") == "1"


async def retrieve(state: a5.A5State) -> a5.A5State:
    import asyncio
    t0 = time.perf_counter()
    examples, ms = await asyncio.to_thread(default_retriever().search, state["ticket"],
                                           state["classification"]["intent"])
    return {"examples": [{"text": e["text"], "reply": e["reply"]} for e in examples],
            "retrieval_ms": ms,
            "trace": a5._ev("retrieve", f"{len(examples)} approved past replies as style examples",
                            (time.perf_counter() - t0) * 1000)}


GRAPH = a5.build_graph(retrieve=retrieve if USE_RAG else None)
if USE_RAG:
    default_retriever().search("warm-up", "order_status")


async def run_ticket(text: str) -> dict:
    out = await run_on(GRAPH, text)
    values = (await GRAPH.aget_state({"configurable": {"thread_id": out["thread_id"]}})).values
    return out | {k: values.get(k) for k in ("source", "outcome", "values", "arm", "context",
                                             "actions", "trace")} \
               | {"path": "fast" if values.get("arm") == "template" and values.get("source") == "rules"
                  and not values.get("escalate") else "llm"}


async def resume(thread_id: str, decision: dict) -> dict:
    return await resume_on(GRAPH, thread_id, decision)
