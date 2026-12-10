# AI support agent for an online store: 7 architectures, benchmarked

An AI customer-support agent for a fictional ecommerce store, built with LangGraph,
in seven variants that are measured against each other on the same labelled tickets.
It is an independent demo of the "AI agent + human specialist" support model: the AI
answers what it can verify, and anything risky or unverifiable goes to a human.

The question it answers: **for a given accuracy, how much LLM do you actually need?**
On this task, less than you would think. Deterministic code (rule triage, tools,
approved templates, a fact verifier) does most of the work, and the LLM is a fallback.

## Try it

**Live demo: [support-desk-demo.streamlit.app](https://support-desk-demo.streamlit.app/)** (Streamlit Community Cloud, running A5 on Groq `gpt-oss`).
Send a ticket or pick one from the held-out set, watch the steps the agent takes, and approve or
edit the drafts it hands to a human in the Escalations tab. To share a free API quota, the live
demo allows 20 tickets per visitor. If it has been idle, it takes about 30 seconds to wake up.

**Run it locally** (uses a local Ollama model, no API key needed):

```bash
pip install -r requirements.txt
ollama pull llama3.2
streamlit run app.py
```

Set `BACKEND=groq` and `GROQ_API_KEY` to use Groq instead. The app runs variant A5 with the
router state learned in the benchmark (`data/router_state.json`).

## Results

Local `llama3.2` (3B) via Ollama, every variant on the same model, run 3 (2026-12-09/10)
([full table](benchmarks/run3_llama3.2/COMPARISON.md), every reply in the JSON files next to it).
0 runtime errors in every run. Every variant escalated 100% of the tickets that needed a human.

*Unsafe sent* = a wrong reply, or one a human should have handled, that reached the customer.
*Verifier catches* = a bad LLM reply stopped by the verifier and handed to a human.

**Main set (100 tickets)**

| variant | correct | correct or safely escalated | unsafe sent | verifier catches | no-LLM | LLM calls/ticket | tokens/ticket | p50 s | p95 s |
|---|---|---|---|---|---|---|---|---|---|
| A0 baseline: LLM classify + LLM reply | 94% | 94% | 2 | – | – | 1.78 | 729 | 5.66 | 7.25 |
| A1 rule fast path + templates, A0 fallback | **100%** | 100% | 0 | – | 92% | 0.08 | **18** | 0.00 | 2.52 |
| A2 lean prompts, low reasoning, model split | 93% | 93% | 0 | – | – | 1.79 | 427 | 5.26 | 6.29 |
| A4 A2 + verifier + human-in-the-loop | 91% | 93% | 0 | 2 | – | 2.02 | 498 | 6.16 | 9.09 |
| A3 A4 + RAG examples | 90% | 93% | 0 | 3 | – | 2.07 | 805 | 7.25 | 9.10 |
| A5 multi-agent harness + learning router | 94% | **96%** | 0 | 2 | 57% | 0.52 | 141 | 0.05 | 8.48 |

**Held-out set (51 tickets: new scenarios, messy wording, rules never tuned on it)**

| variant | correct | correct or safely escalated | unsafe sent | verifier catches | no-LLM | LLM calls/ticket | tokens/ticket | p50 s | p95 s |
|---|---|---|---|---|---|---|---|---|---|
| A0 baseline | 92% | 92% | 3 | – | – | 1.80 | 814 | 5.87 | 7.46 |
| A1 fast path + templates | 94% | 94% | 3 | – | 78% | 0.27 | **100** | 0.00 | 4.88 |
| A2 lean prompts | 94% | 94% | 1 | – | – | 1.82 | 510 | 5.85 | 7.69 |
| A4 verifier + HITL | 92% | 94% | 1 | 1 | – | 2.08 | 605 | 6.85 | 9.20 |
| A3 + RAG | **96%** | **96%** | 0 | 0 | – | 2.06 | 868 | 7.44 | 10.05 |
| A5 harness + router | 90% | 94% | 1 | 2 | 45% | 0.75 | 227 | 2.49 | 9.76 |
| A6 A5 + RAG (trained on main) | 92% | 94% | 1 | 1 | 45% | 0.75 | 327 | 3.31 | 9.15 |

A6 is learned on the main set and only scored on held-out, so it has no main-set row.

**A5 learning curve** (3 rounds on the main set, learner updating the router between rounds,
[A5_rounds.json](benchmarks/run3_llama3.2/A5_rounds.json)):

| round | correct | tokens/ticket | answered without LLM |
|---|---|---|---|
| 1 | 85% | 256 | 17% |
| 2 | 88% | 211 | 35% |
| 3 | 91% | 173 | 46% |

### Key findings

- **Deterministic code beats a weak LLM on cost and matches or beats it on accuracy.**
  A1 answers 92% of main-set tickets with no LLM call, at 18 tokens/ticket and 100% accuracy.
  A5 matches A0's accuracy (94%) at about 1/5 of the tokens (141 vs 729).
- **The verifier makes the LLM variants safe.** A0 sent 2-3 wrong replies to customers per set.
  Variants with the verifier sent at most 1, because it stops replies whose prices, dates,
  statuses or eligibility don't match the facts and hands them to a human instead.
- **Lean prompts are free savings.** A2 (only the relevant policy section, compact facts,
  short prompts) uses ~40% fewer tokens than A0 at the same accuracy.
- **RAG is not proven on a 3B model.** On the main set it added 62% tokens (A4 -> A3) and lost
  1 point. On held-out it gained 4 points (2 tickets) for 43% more tokens. Not enough evidence
  to pay for it by default. Retrieved examples also teach style *including their gaps*: in
  run 2, history replies without tracking numbers made the model drop them too.
- **Mind the noise.** The held-out set has 51 tickets, so one ticket is ~2 points. Differences
  of 2-4 points between variants there are noise, not signal. Between runs 2 and 3, A0, A2,
  A3 (main) and A4 reproduced within one ticket.
- **The verifier is cheap and precise.** Offline (`eval/verifier_bench.py`, no API calls):
  0 false alarms on 310 real replies that passed the evaluator, and 97% of injected factual
  errors caught.

### Earlier runs

- **Groq (gpt-oss):** the first runs used `gpt-oss-20b` / `gpt-oss-120b`. A0 on the main set:
  96% correct at ~1300 tokens/ticket. A1: 100% correct, 92% answered without the LLM, 39
  tokens/ticket. The other variants were stopped by the free tier's daily token cap, which is
  why the full comparison moved to a local model.
- **Run 1** ([benchmarks/run1_llama3.2_buggy](benchmarks/run1_llama3.2_buggy)) understated
  A2-A6 by 10-25 points because of runner and prompt bugs (see Lessons). **Run 2**
  ([benchmarks/run2_llama3.2_fixed](benchmarks/run2_llama3.2_fixed)) fixed them. Run 3 added
  the product no-match handoff, whole-word product search and the safety metrics.

## The setup

**Store** (`data/generate.py`, Faker, seeded so it is reproducible): 48 products, 1000 orders,
and a written policy (`data/policies.md`: 30-day returns, final-sale categories, 14-day
damage reports, refunds above $200 need a human).

**Eval sets**
- Main: 100 labelled tickets (order status, returns, damaged items, product questions, and
  cases that must go to a human). Labels are computed from the data and the policy, never by an LLM.
- Held-out: 51 tickets from fresh scenarios (different seed), with the wording rewritten by
  `gpt-oss-120b` in 8 messy styles (all lowercase, rambling, typos and text-speak, non-native
  English, order id buried mid-sentence, ...). The LLM only rewrites text; labels still come
  from ground truth.
- History: 2000 past resolved tickets for RAG, 190 of them marked rejected (wrong facts,
  wrong policy, rude, over-promising) so retrieval has to filter them out.

**Scoring** (`eval/run_eval.py`): a ticket is correct only if intent, escalation decision,
required facts in the reply, asking for an order id when needed, and the return / damage
decision are all right. Reported: accuracy, escalation precision and recall, share of tickets
answered with no LLM, LLM calls and tokens per ticket, p50/p95 latency, unsafe replies sent,
and verifier catches. In the benchmark there is no human, so a ticket paused for a human
counts as escalated.

## Variants

| | what it adds |
|---|---|
| **A0** | Baseline. LLM classifies -> tools fetch facts -> rules decide -> LLM writes the reply, or escalates. |
| **A1** | Regex/keyword triage. When confident: tools -> rules -> approved template filled with fresh facts (0 LLM calls). Templates hold wording only; facts are never cached. Falls back to A0 when unsure. |
| **A2** | Lean per-intent prompts, low reasoning effort, small model classifies / large model writes. Asks which item when a multi-item order is ambiguous (A0 guessed). The LLM's "angry customer" flag is gated by a rule detector. |
| **A4** | A2 + a code verifier that checks every price, date, tracking number, order status and eligibility claim against the tool facts. Fail -> one revision with the exact violations -> still failing -> human. Human-in-the-loop via LangGraph `interrupt()`: the ticket is checkpointed and a specialist approves, edits or rewrites the draft. |
| **A3** | A4 + RAG: top-3 approved past replies for the same intent (fastembed `bge-small-en-v1.5` + FAISS, one index per intent). Examples teach tone; the verifier rejects any fact copied from them. |
| **A5** | Multi-agent harness: rule triage (LLM only if unsure), code specialists per intent, permissioned actions (auto / needs approval / forbidden; e.g. refunds over $200 need approval, account edits are forbidden), per-ticket traces, a Thompson-sampling bandit router choosing template / small LLM / large LLM per (intent, outcome), and an offline learner that updates the router and turns verified replies into templates. |
| **A6** | A5 + RAG for LLM-written replies. Router and templates learned on the main set, scored on held-out. |

A5 / A6 flow:

```
ticket
  -> triage: rules (0 tokens), LLM only if rules are unsure
  -> specialist (code): facts, decision, proposed actions
  -> harness permissions: auto | needs approval | forbidden
  -> guardrails: angry customer, unknown request, action needs approval ---> draft -> human (interrupt)
  -> router (bandit): template | small LLM | large LLM
  -> verifier: pass -> send
               fail -> retry on the large model once -> still failing -> human
  (every step written to a per-ticket trace; learner runs between rounds)
```

Safety guardrails run *before* the router, so the bandit can never trade safety for cost.

## Infrastructure

- **Model factory** (`agent/models.py`): `BACKEND=groq` (default) or `BACKEND=ollama`, with
  `OLLAMA_MODEL` or separate `OLLAMA_SMALL` / `OLLAMA_LARGE`. The backend is recorded in every result.
- **Token-aware rate limiter** (`agent/llm_call.py`): 60 s sliding window of actual token usage
  per model; reserves an estimate before each call and settles with the real usage after.
- **Dev response cache** (`DEV_CACHE=1`): SQLite cache for temperature-0 calls during development.
  Cached calls are flagged so their latency is never reported; off for benchmark runs.
- **Evaluator** takes any agent: `python -m eval.run_eval --agent mypkg.mymod:my_agent`.
- **Runner** (`eval/run_all.py`): runs each variant in its own process, writes results and
  `COMPARISON.md` after every step so a crash never loses finished work.

## Repo layout

```
agent/
  graph.py        A0 baseline graph          fast_path.py  A1
  lean.py         A2                         a4.py         A4 (verifier + HITL)
  a3.py           A3 (RAG)                   a5.py         A5 harness
  a6.py           A6 (A5 + RAG)
  tools.py        deterministic store tools  verifier.py   fact/policy verifier
  templates.py    approved templates         rag.py        FAISS retrieval
  router.py       Thompson-sampling router   learner.py    offline learner
  harness.py      traces + action permissions
  models.py       backend factory            llm_call.py   rate limiter + dev cache
data/             generators, store data, policies, eval sets, history
eval/             run_eval.py, run_all.py, run_rounds.py, verifier_bench.py
benchmarks/       saved runs (results JSON with every reply, COMPARISON.md, logs)
kaggle/           notebook to run the whole benchmark on a Kaggle GPU
run_benchmark_local.ps1
```

## Running it

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m data.generate              # store, policies, main eval set (data is also committed)
python -m data.generate_history      # past tickets for RAG (no API calls)
# python -m data.generate_heldout    # held-out set; needs GROQ_API_KEY (already committed)

# local model via Ollama (ollama pull llama3.2 first)
BACKEND=ollama OLLAMA_MODEL=llama3.2 python -m eval.run_all

# or Groq
GROQ_API_KEY=... python -m eval.run_all

# subsets
python -m eval.run_all --only A0,A1 --sets main
python -m eval.run_rounds --rounds 3            # A5 learning rounds on their own
```

Results go to `eval/results/` (`<variant>_<set>.json` and `COMPARISON.md`).

- **Windows:** `.\run_benchmark_local.ps1 [-Only A2,A4]` runs the full local benchmark on
  Ollama and logs to `eval\results\benchmark_log.txt`.
- **Kaggle:** `kaggle/run_benchmark.ipynb` installs Ollama on a Kaggle GPU, pulls a model and
  runs the whole benchmark in the background.

## Branches

`main` has everything: every variant, the runner, the saved benchmarks and the demo app.
The history is also kept as one branch per variant, each building on the previous one:
`a0-baseline`, `a1-fast-path`, `a2-lean-prompts`, `a4-verifier-hitl`, `a3-rag`, `a5-harness`,
`a6-combined`.

## Lessons / bugs found

- **Event loop reuse.** The Ollama client binds to the first event loop that uses it; running
  several `asyncio.run()` calls in one process raised "Event loop is closed". Each variant now runs
  in its own process, and the learning rounds share one loop. Run 1 is kept in
  `benchmarks/run1_llama3.2_buggy` for the before/after.
- **Small model calls calm customers angry.** llama3.2 labelled ordinary complaints "angry",
  which sent them to a human. The LLM's flag now only counts when a rule-based detector agrees.
- **`interrupt()` re-runs the node on resume.** LangGraph restarts the interrupted node from the
  top, so the LLM draft call inside the human node ran twice. The draft moved to its own node.
- **Substring product search.** "the" matched "Leather". Product search is now whole-word, and
  questions that match no product go to a human instead of guessing.
- **RAG copies gaps, not just style.** Delivered-order replies in the history had no tracking
  number, and RAG-based variants dropped it too. Fixed in the history generator.

## Limits

- Synthetic store and tickets: four intents plus "other", a short policy, clean structured data. Real
  support traffic is messier and has a long tail of requests.
- Small eval sets (100 + 51): good enough to see 5x cost differences, not 2-point accuracy ones.
- Benchmarks here use a 3B local model; a stronger model would narrow the gap between the
  LLM-heavy variants and the code-heavy ones on accuracy (but not on cost).
- The evaluator's correctness checks stand in for human QA review when training the router.
- Actions (refunds, return labels, replacements) are simulated and recorded, not executed.
