"""Demo UI for the A5 support agent: customer ticket -> agent -> reply or human queue.

Run:  streamlit run app.py
Backend: local Ollama llama3.2 by default; set BACKEND=groq (and GROQ_API_KEY) for Groq.
"""
import asyncio
import datetime
import html
import statistics
import json
import os
import threading
from pathlib import Path

import streamlit as st  # noqa: E402


def _cloud_key() -> str | None:
    """The Groq key from Streamlit secrets (set in the Streamlit Cloud dashboard)."""
    try:
        return st.secrets.get("GROQ_API_KEY")
    except Exception:  # no secrets file: running locally
        return None


# Deployed (key in Streamlit secrets): Groq. Locally: Ollama, unless BACKEND says otherwise.
# Assign, don't setdefault: secrets can be added while the server process is already
# running, and an earlier run without them will have set BACKEND=ollama.
if _cloud_key():
    os.environ["GROQ_API_KEY"] = _cloud_key()
    os.environ["BACKEND"] = "groq"
os.environ.setdefault("BACKEND", "ollama")
os.environ.setdefault("OLLAMA_MODEL", "llama3.2")
if os.environ["BACKEND"] == "ollama":
    os.environ.setdefault("GROQ_API_KEY", "unused")

# A public demo shares one free API quota: cap tickets per visitor and per day.
TICKETS_PER_SESSION = int(os.getenv("DEMO_TICKETS_PER_SESSION", "20"))
TICKETS_PER_DAY = int(os.getenv("DEMO_TICKETS_PER_DAY", "400"))

ROOT = Path(__file__).parent
RUN_DIR = ROOT / "benchmarks" / "run3_llama3.2"

st.set_page_config(page_title="Support desk demo", layout="wide", initial_sidebar_state="collapsed")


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


@st.cache_resource
def _daily_counter() -> dict:
    """Shared by every visitor of this server process."""
    return {"day": None, "count": 0, "lock": threading.Lock()}


def take_quota() -> str | None:
    """Reserve one ticket; returns a message if a limit is reached."""
    if len(state.history) >= TICKETS_PER_SESSION:
        return (f"This demo allows {TICKETS_PER_SESSION} tickets per visitor, to share a free API quota. "
                "Reload the page to start a new session, or run it locally (see the README).")
    counter = _daily_counter()
    with counter["lock"]:
        today = datetime.date.today()
        if counter["day"] != today:
            counter["day"], counter["count"] = today, 0
        if counter["count"] >= TICKETS_PER_DAY:
            return "The demo has used today's free API quota. Please try again tomorrow."
        counter["count"] += 1
    return None


def _ollama_up() -> bool:
    import urllib.request
    try:
        urllib.request.urlopen(os.getenv("OLLAMA_URL", "http://localhost:11434") + "/api/tags", timeout=3)
        return True
    except Exception:
        return False


if os.environ["BACKEND"] == "ollama" and not _ollama_up():
    st.error("No model backend available. On Streamlit Cloud, add your Groq key under "
             "App settings → Secrets as a TOML line, with the quotes:\n\n"
             '`GROQ_API_KEY = "gsk_..."`\n\nthen choose **Reboot app**. Locally, start Ollama '
             "(`ollama serve`) or set BACKEND=groq and GROQ_API_KEY.")
    st.stop()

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


# --- look and feel -------------------------------------------------------------------
# Forest green on white and mist, square corners, no shadows, a serif display face.
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600&display=swap');
:root { --brand:#01291b; --brand-lift:#065b3d; --ink:#0e1b17; --ink-muted:#546d65;
        --ink-faint:#819890; --mist:#f3f7f5; --mist-2:#e8edeb; --line:rgba(1,41,27,.14);
        --mint:#e1f4ee; --mint-2:#b0e8d4; --on-brand:#f9fbfa; --cream:#f5f1e2; }
html, body, [class*="css"], .stMarkdown, .stTextArea textarea, .stButton button, .stSelectbox {
  font-family: "Helvetica Neue", Helvetica, Inter, Arial, sans-serif !important; color: var(--ink); }
.block-container { padding-top: 0 !important; max-width: 1180px; }
header[data-testid="stHeader"] { background: transparent; }
.serif { font-family: Fraunces, Georgia, serif !important; font-weight: 400; letter-spacing: -.01em; }
.topnav { display:flex; align-items:center; justify-content:space-between; padding:18px 0;
          border-bottom:1px solid var(--line); margin-bottom:40px; }
.brandmark { display:flex; align-items:center; gap:10px; font-weight:600; font-size:17px; }
.brandmark i { width:18px; height:18px; background:var(--brand); display:inline-block; }
.navlinks { display:flex; gap:28px; color:var(--ink-muted); font-size:14px; }
.tag { font-size:12px; border:1px solid var(--line); padding:6px 10px; color:var(--ink-muted); }
.hero h1 { font-size:54px; line-height:1.05; margin:0 0 14px; color:var(--ink); }
.hero p { font-size:18px; color:var(--ink-muted); max-width:640px; margin:0 0 28px; }
.stats { display:grid; grid-template-columns:repeat(5,1fr); border:1px solid var(--line); margin-bottom:36px; }
.stat { padding:18px 20px; border-right:1px solid var(--line); }
.stat:last-child { border-right:0; }
.stat .label { font-size:13px; color:var(--ink-muted); }
.stat .value { font-size:30px; margin-top:6px; color:var(--ink); }
.stat .sub { font-size:12px; color:var(--ink-faint); margin-top:2px; }
.thread { border:1px solid var(--line); padding:22px; margin-bottom:18px; background:#fff; }
.meta { display:flex; justify-content:space-between; align-items:center; margin-bottom:14px;
        font-size:13px; color:var(--ink-muted); }
.pill { font-size:12px; padding:4px 10px; border:1px solid var(--line); }
.pill.ok { background:var(--mint); color:#03402a; border-color:var(--mint-2); }
.pill.wait { background:var(--cream); color:var(--ink); }
.pill.human { background:var(--brand); color:var(--on-brand); border-color:var(--brand); }
.bubble { padding:14px 16px; margin:8px 0; max-width:78%; font-size:15px; line-height:1.5; white-space:pre-wrap; }
.bubble .who { font-size:12px; margin-bottom:6px; opacity:.72; }
.customer { background:var(--mist); border:1px solid var(--line); }
.agent { background:var(--brand); color:var(--on-brand); margin-left:auto; }
.agent.human-sent { background:var(--brand-lift); }
.steps { list-style:none; padding:0; margin:0 0 10px; font-size:13px; color:var(--mint-2); white-space:normal; }
.steps li { margin:3px 0; }
.steps li.bad { color:#f3c5b8; }
.handoff { border:1px dashed var(--line-strong, rgba(1,41,27,.34)); background:var(--cream);
           padding:12px 16px; margin:8px 0 0 auto; max-width:78%; font-size:14px; }
.footnote { font-size:12px; color:var(--ink-faint); margin-top:6px; }
div[data-testid="stTabs"] button p { font-size:15px; }
.stButton button[kind="primary"] { background:var(--brand); border-color:var(--brand); color:var(--on-brand); }
.stButton button[kind="primary"]:hover { background:var(--brand-lift); border-color:var(--brand-lift); }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

MODELS = ("Groq gpt-oss-20b (triage, small writer) and gpt-oss-120b (large writer)"
          if backend.get("backend") == "groq" else f"local {backend.get('small')} via Ollama")

STEP_LABEL = {"triage": "Read the ticket", "specialist": "Looked up the order and policy",
              "guardrail": "Guardrail", "router": "Chose how to reply", "writer": "Wrote the reply",
              "verifier": "Checked every fact in the reply", "draft": "Drafted a reply for a specialist",
              "human": "Specialist decision", "action": "Action"}


def esc(text) -> str:
    return html.escape(str(text or ""))


def steps_html(trace: list[dict]) -> str:
    items = []
    for e in trace or []:
        bad = e["step"] == "verifier" and e["summary"].startswith("FAIL")
        mark = "✕" if bad else "✓"
        items.append(f'<li class="{"bad" if bad else ""}">{mark} {esc(STEP_LABEL.get(e["step"], e["step"]))}'
                     f' · {esc(e["summary"])}</li>')
    return f'<ul class="steps">{"".join(items)}</ul>'


# --- header ------------------------------------------------------------------------------
st.markdown(
    '<div class="topnav"><div class="brandmark"><i></i>Support desk</div>'
    '<div class="navlinks"><span>Conversations</span><span>Escalations</span><span>Benchmarks</span></div>'
    '<div class="tag">Independent demo · fictional store</div></div>'
    '<div class="hero"><h1 class="serif">Every ticket answered,<br>or handed to a person.</h1>'
    '<p>An AI support agent that looks up the facts, checks its own reply before sending it, '
    'and stops for a specialist whenever it is not sure.</p></div>'
    f'<div class="footnote" style="margin:-16px 0 22px">Models: {esc(MODELS)}</div>',
    unsafe_allow_html=True)

done = [e for e in state.history if not e["out"]["escalated"]]
n_fast = sum(1 for e in done if e["out"].get("path") == "fast")
first_response = statistics.median([e["out"]["latency_s"] for e in done]) if done else None
tokens = sum(e["out"].get("tokens", 0) for e in state.history)
stats = [("Conversations", len(state.history), "this session"),
         ("Resolved by AI", len(done), f"{len(done) / len(state.history):.0%} of tickets" if state.history else "–"),
         ("No LLM needed", n_fast, "approved templates, facts filled live"),
         ("Waiting for a specialist", len(state.queue), "in the escalation queue"),
         ("Median first response", f"{first_response:.1f} s" if first_response is not None else "–",
          f"{tokens} tokens used")]
st.markdown('<div class="stats">' + "".join(
    f'<div class="stat"><div class="label">{esc(a)}</div><div class="value serif">{esc(b)}</div>'
    f'<div class="sub">{esc(c)}</div></div>' for a, b, c in stats) + '</div>', unsafe_allow_html=True)

tab_chat, tab_queue, tab_bench = st.tabs(
    ["Conversations", f"Escalations ({len(state.queue)})", "Benchmarks"])


# --- conversations -----------------------------------------------------------------------
def thread_html(entry: dict) -> str:
    out = entry["out"]
    if entry["human"]:
        pill = f'<span class="pill human">Replied by specialist · {esc(entry["human"].get("human_action"))}</span>'
    elif out["pending_human"]:
        pill = '<span class="pill wait">Waiting for a specialist</span>'
    else:
        pill = '<span class="pill ok">Resolved by AI</span>'
    how = ("approved template, no LLM call" if out.get("path") == "fast"
           else f"{out.get('llm_calls', 0)} LLM calls, {out.get('tokens', 0)} tokens")
    parts = [f'<div class="thread"><div class="meta"><span>{esc(out["intent"]).replace("_", " ")} · '
             f'{how} · {out["latency_s"] * 1000:.0f} ms</span>{pill}</div>',
             f'<div class="bubble customer"><div class="who">Customer</div>{esc(entry["ticket"])}</div>']
    steps = steps_html(out.get("trace"))
    if entry["human"]:
        parts.append(f'<div class="bubble agent human-sent"><div class="who">Specialist, with AI draft</div>'
                     f'{steps}{esc(entry["human"]["reply"])}</div>')
    elif out["pending_human"]:
        parts.append(f'<div class="bubble agent"><div class="who">AI agent</div>{steps}</div>'
                     f'<div class="handoff">Handed to a specialist: {esc(out["escalation_reason"])}</div>')
    else:
        parts.append(f'<div class="bubble agent"><div class="who">AI agent</div>{steps}{esc(out["reply"])}</div>')
    for action in out.get("actions") or []:
        parts.append(f'<div class="footnote">Action {esc(action["action"])} {esc(action.get("args", {}))}: '
                     f'{esc(action["tier"])}</div>')
    return "".join(parts) + "</div>"


with tab_chat:
    samples = _sample_tickets()
    left, right = st.columns([3, 2], gap="large")
    with right:
        st.markdown('<div class="serif" style="font-size:22px;margin-bottom:6px">Try a real-looking ticket</div>'
                    '<div class="footnote" style="margin-bottom:10px">From the held-out set: messy wording '
                    'the agent was never tuned on.</div>', unsafe_allow_html=True)
        intents = sorted({t["label"]["intent"] for t in samples})
        intent = st.selectbox("Kind", intents, format_func=lambda i: i.replace("_", " "))
        options = [t for t in samples if t["label"]["intent"] == intent]
        pick = st.selectbox("Ticket", range(len(options)), format_func=lambda i: options[i]["text"][:90])
        chosen = options[pick]
        st.caption(f"Expected: {'hand to a specialist' if chosen['label']['should_escalate'] else 'AI answers'}"
                   f" ({chosen['label'].get('note', '')})")
        if st.button("Use this ticket"):
            state.ticket_text = chosen["text"]
    with left:
        st.markdown('<div class="serif" style="font-size:22px;margin-bottom:10px">New message</div>',
                    unsafe_allow_html=True)
        text = st.text_area("Customer message", key="ticket_text", height=130, label_visibility="collapsed",
                            placeholder="e.g. where is my order ORD-10201?")
        if st.button("Send to agent", type="primary", disabled=not text.strip()):
            limit = take_quota()
            if limit:
                st.warning(limit)
            else:
                with st.spinner("Agent working..."):
                    handle(text.strip())
                st.rerun()  # refresh the counts in the header and tab label
    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
    if not state.history:
        st.markdown('<div class="footnote">Conversations appear here, newest first, with every step '
                    'the agent took.</div>', unsafe_allow_html=True)
    for entry in state.history:
        st.markdown(thread_html(entry), unsafe_allow_html=True)


# --- escalations -------------------------------------------------------------------------
with tab_queue:
    if not state.queue:
        st.markdown('<div class="footnote">No tickets waiting. Escalated tickets land here with the '
                    'reason and a suggested reply.</div>', unsafe_allow_html=True)
    for thread_id, entry in list(state.queue.items()):
        out = entry["out"]
        st.markdown(
            f'<div class="thread"><div class="meta"><span>{esc(out["intent"]).replace("_", " ")}</span>'
            f'<span class="pill wait">Waiting</span></div>'
            f'<div class="bubble customer"><div class="who">Customer</div>{esc(entry["ticket"])}</div>'
            f'<div class="footnote" style="font-size:14px;color:#546d65">Why it is here: '
            f'{esc(out["escalation_reason"])}</div></div>', unsafe_allow_html=True)
        problems = verify(out["draft"] or "", out["facts"])
        if problems:
            st.error("The verifier flagged the draft: " + "; ".join(problems))
        reply = st.text_area("Suggested reply, edit before sending if needed", value=out["draft"] or "",
                             key=f"draft_{thread_id}", height=150)
        approve, send_edit, _ = st.columns([1, 1, 2])
        if approve.button("Approve draft", key=f"approve_{thread_id}", type="primary"):
            decide(thread_id, "approve")
            st.rerun()
        if send_edit.button("Send my edit", key=f"edit_{thread_id}"):
            changed = reply != out["draft"]
            decide(thread_id, "edit" if changed else "approve", reply if changed else None)
            st.rerun()
        with st.expander("Facts the agent found"):
            st.json(out["facts"], expanded=False)
        st.markdown("<div style='height:22px'></div>", unsafe_allow_html=True)


# --- benchmarks --------------------------------------------------------------------------
with tab_bench:
    st.markdown('<div class="serif" style="font-size:28px">Seven designs, same tickets</div>'
                '<div class="footnote" style="margin-bottom:16px">Run 3, every variant on local llama3.2 (3B). '
                'Every reply is saved in benchmarks/run3_llama3.2/.</div>', unsafe_allow_html=True)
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
