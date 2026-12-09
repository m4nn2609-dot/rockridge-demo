"""A3: A4 + retrieval of approved past replies (RAG).

Same graph as A4 with one extra node after `gather`:
  retrieve -> top-3 approved past replies for this intent (FAISS over local
              bge-small embeddings), plus the customer's first name from the
              order so the reply can greet them like the team's replies do.

The examples teach tone and structure only. Facts still come from tools, and the
verifier rejects any name, date, price or tracking number copied from an example.
"""

import asyncio

from agent import tools
from agent.a4 import A4State, build_graph, resume_on, run_on
from agent.rag import default_retriever


async def retrieve(state: A4State) -> A4State:
    c = state["classification"]
    facts = dict(state["facts"])
    order = tools.look_up_order(c.get("order_id"))
    if order:
        facts["customer_first_name"] = order["customer_name"].split()[0]
    examples, ms = await asyncio.to_thread(default_retriever().search, state["ticket"], c["intent"])
    return {"facts": facts, "retrieval_ms": ms,
            "examples": [{"text": e["text"], "reply": e["reply"]} for e in examples]}


GRAPH = build_graph(retrieve=retrieve)
default_retriever().search("warm-up", "order_status")  # load model + index now, not on ticket 1


async def run_ticket(text: str) -> dict:
    return await run_on(GRAPH, text)


async def resume(thread_id: str, decision: dict) -> dict:
    return await resume_on(GRAPH, thread_id, decision)
