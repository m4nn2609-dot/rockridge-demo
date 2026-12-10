"""Demo UI for the A5 support agent: customer ticket -> agent -> reply or human queue.

Run:  streamlit run app.py
Backend: local Ollama llama3.2 by default; set BACKEND=groq (and GROQ_API_KEY) for Groq.
"""
import asyncio
import json
import os
import threading
from pathlib import Path

os.environ.setdefault("BACKEND", "ollama")
os.environ.setdefault("OLLAMA_MODEL", "llama3.2")
if os.environ["BACKEND"] == "ollama":
    os.environ.setdefault("GROQ_API_KEY", "unused")

import streamlit as st  # noqa: E402

ROOT = Path(__file__).parent
RUN_DIR = ROOT / "benchmarks" / "run3_llama3.2"

st.set_page_config(page_title="Support agent demo", layout="wide")


# --- one long-lived event loop -------------------------------------------------------
# Model clients bind to the event loop that first uses them, so every agent call goes
# through this one background loop instead of a fresh asyncio.run() per click.
@st.cache_resource
def _loop() -> asyncio.AbstractEventLoop:
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    return loop


def run_async(coro):
    return asyncio.run_coroutine_threadsafe(coro, _loop()).result()


@st.cache_resource
def _agent():
    from agent import a5
    from agent.models import describe
    from agent.verifier import verify
    return a5, describe(), verify


@st.cache_data
def _sample_tickets() -> list[dict]:
    tickets = json.loads((ROOT / "data" / "heldout_tickets.json").read_text(encoding="utf-8"))
    return [t for t in tickets if len(t["text"]) < 400]


a5, backend, verify = _agent()
state = st.session_state
state.setdefault("history", [])   # every ticket handled, newest first
state.setdefault("queue", {})     # thread_id -> paused ticket waiting for a human


def handle(text: str) -> None:
    out = run_async(a5.run_ticket(text))
    entry = {"ticket": text, "out": out, "human": None}
    state.history.insert(0, entry)
    if out["pending_human"]:
        state.queue[out["thread_id"]] = entry


def decide(thread_id: str, action: str, reply: str | None = None) -> None:
    entry = state.queue.pop(thread_id)
    decision = {"action": action} | ({"reply": reply} if reply is not None else {})
    entry["human"] = run_async(a5.resume(thread_id, decision))


# --- sidebar ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Support agent demo")
    st.caption(f"Variant A5: multi-agent harness with a learning router. Models: {backend}")
    st.markdown(
        "- **Rules and code** triage the ticket and look up the facts\n"
        "- A **router** picks the cheapest way to reply: approved template, small model or large model\n"
        "- A **verifier** checks every price, date, tracking number and status in the reply\n"
        "- Anything risky or unverifiable **waits for a human** in the queue")
    st.divider()
    n_auto = sum(1 for e in state.history if not e["out"]["escalated"])
    n_fast = sum(1 for e in state.history if e["out"].get("path") == "fast")
    st.markdown(f"**This session:** {len(state.history)} tickets, {n_auto} answered by the agent "
                f"({n_fast} with no LLM call), {len(state.queue)} waiting for a human.")
    if st.button("Clear session"):
        state.history.clear()
        state.queue.clear()
        st.rerun()

queue_label = f"Human queue ({len(state.queue)})"
tab_chat, tab_queue, tab_bench = st.tabs(["Customer tickets", queue_label, "Benchmarks"])


# --- customer tickets ------------------------------------------------------------------
def show_result(entry: dict) -> None:
    out = entry["out"]
    st.markdown(f"**Customer:** {entry['ticket']}")
    if entry["human"]:
        h = entry["human"]
        st.success(f"Sent after human review ({h.get('human_action')}):\n\n{h['reply']}")
    elif out["pending_human"]:
        st.warning(f"Waiting for a human: {out['escalation_reason']}")
    else:
        st.info(out["reply"])

    path = ("approved template, no LLM call" if out.get("path") == "fast"
            else f"router arm: {out.get('arm') or 'human'}")
    st.caption(f"intent `{out['intent']}` · outcome `{out.get('outcome')}` · {path} · "
               f"{out.get('llm_calls', 0)} LLM calls · {out.get('tokens', 0)} tokens · "
               f"{out['latency_s'] * 1000:.0f} ms")
    with st.expander("Why: trace, facts and actions"):
        st.code(a5.render_trace(out.get("trace") or []), language=None)
        for action in out.get("actions") or []:
            st.markdown(f"- action `{action['action']}` {action.get('args', {})}: **{action['tier']}**")
        st.json(out["facts"], expanded=False)


with tab_chat:
    samples = _sample_tickets()
    left, right = st.columns([3, 2])
    with right:
        st.markdown("**Try a ticket from the held-out set**")
        intents = sorted({t["label"]["intent"] for t in samples})
        intent = st.selectbox("Kind", intents)
        options = [t for t in samples if t["label"]["intent"] == intent]
        pick = st.selectbox("Ticket", range(len(options)),
                            format_func=lambda i: options[i]["text"][:90])
        chosen = options[pick]
        st.caption(f"Expected: escalate = {chosen['label']['should_escalate']} "
                   f"({chosen['label'].get('note', '')})")
        if st.button("Use this ticket"):
            state.ticket_text = chosen["text"]
    with left:
        text = st.text_area("Customer message", key="ticket_text", height=120,
                            placeholder="e.g. where is my order ORD-10201?")
        if st.button("Send to agent", type="primary", disabled=not text.strip()):
            with st.spinner("Agent working..."):
                handle(text.strip())
            st.rerun()  # refresh the queue count in the tab label
    st.divider()
    for entry in state.history:
        with st.container(border=True):
            show_result(entry)


# --- human queue -----------------------------------------------------------------------
with tab_queue:
    if not state.queue:
        st.write("No tickets waiting. Escalated tickets appear here with a suggested reply.")
    for thread_id, entry in list(state.queue.items()):
        out = entry["out"]
        with st.container(border=True):
            st.markdown(f"**Customer:** {entry['ticket']}")
            st.markdown(f"**Why it's here:** {out['escalation_reason']}")
            problems = verify(out["draft"] or "", out["facts"])
            if problems:
                st.error("Verifier flags in the draft: " + "; ".join(problems))
            reply = st.text_area("Suggested reply (edit before sending if needed)",
                                 value=out["draft"] or "", key=f"draft_{thread_id}", height=140)
            approve, send_edit = st.columns(2)
            if approve.button("Approve draft", key=f"approve_{thread_id}"):
                decide(thread_id, "approve")
                st.rerun()
            if send_edit.button("Send my edited reply", key=f"edit_{thread_id}"):
                decide(thread_id, "edit" if reply != out["draft"] else "approve",
                       reply if reply != out["draft"] else None)
                st.rerun()
            with st.expander("Facts the agent found"):
                st.json(out["facts"], expanded=False)


# --- benchmarks ------------------------------------------------------------------------
with tab_bench:
    st.markdown("Run 3, every variant on local llama3.2 (3B). "
                "Full tables and every reply are in `benchmarks/run3_llama3.2/`.")
    names = {"A0": "baseline", "A1": "fast path + templates", "A2": "lean prompts",
             "A4": "+ verifier + human", "A3": "+ RAG", "A5": "harness + learning router",
             "A6": "A5 + RAG"}
    for set_name, label in [("main", "Main set (100 tickets)"),
                            ("heldout", "Held-out set (51 unseen tickets)")]:
        rows = []
        for v, desc in names.items():
            path = RUN_DIR / f"{v}_{set_name}.json"
            if not path.exists():
                continue
            s = json.loads(path.read_text(encoding="utf-8"))["summary"]
            rows.append({"variant": f"{v} {desc}", "correct": f"{s['fully_correct']:.0%}",
                         "unsafe replies sent": s.get("unsafe_replies_sent"),
                         "no-LLM": f"{s['no_llm_rate']:.0%}" if s.get("no_llm_rate") else "–",
                         "tokens/ticket": round(s["tokens_per_ticket"] or 0)})
        st.markdown(f"**{label}**")
        st.dataframe(rows, hide_index=True, width="stretch")
    rounds_path = RUN_DIR / "A5_rounds.json"
    if rounds_path.exists():
        st.markdown("**A5 learning curve** (router and templates updated between rounds)")
        rounds = json.loads(rounds_path.read_text(encoding="utf-8"))["rounds"]
        st.dataframe([{"round": r["round"], "correct": f"{r['fully_correct']:.0%}",
                       "tokens/ticket": round(r["tokens_per_ticket"]),
                       "answered without LLM": f"{r['no_llm_rate']:.0%}"} for r in rounds],
                     hide_index=True)
