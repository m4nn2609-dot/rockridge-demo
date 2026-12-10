# AI support agent for an online store: 7 architectures, benchmarked

An AI customer-support agent for a fictional ecommerce store, built with LangGraph,
in seven variants that are measured against each other on the same labelled tickets.
It is an independent demo of the "AI agent + human specialist" support model: the AI
answers what it can verify, and anything risky or unverifiable goes to a human.

The question it answers: **for a given accuracy, how much LLM do you actually need?**
On this task, less than you would think. Deterministic code (rule triage, tools,
approved templates, a fact verifier) does most of the work, and the LLM is a fallback.

## Results

Local `llama3.2` (3B) via Ollama, every variant on the same model
([full table](benchmarks/run2_llama3.2_fixed/COMPARISON.md), per-ticket replies in the JSON files next to it).

**Main set (100 tickets)**

| variant | correct | esc. recall | esc. precision | no-LLM | LLM calls/ticket | tokens/ticket | p50 s | p95 s |
|---|---|---|---|---|---|---|---|---|
| A0 baseline: LLM classify + LLM reply | 94% | 100% | 82% | – | 1.78 | 729 | 5.59 | 7.90 |
| A1 rule fast path + templates, A0 fallback | **98%** | 89% | 100% | 94% | 0.06 | **14** | 0.00 | 1.56 |
| A2 lean prompts, low reasoning, model split | 93% | 78% | 82% | – | 1.83 | 433 | 5.40 | 6.37 |
| A4 A2 + verifier + human-in-the-loop | 92% | 78% | 78% | – | 2.02 | 495 | 5.82 | 7.91 |
| A3 A4 + RAG examples | 90% | 78% | 70% | – | 2.07 | 802 | 6.35 | 8.98 |
| A5 multi-agent harness + learning router | 94% | 78% | 88% | 63% | 0.47 | 125 | 0.02 | 7.97 |

**Held-out set (51 tickets: new scenarios, messy wording, rules never tuned on it)**

| variant | correct | esc. recall | esc. precision | no-LLM | LLM calls/ticket | tokens/ticket | p50 s | p95 s |
|---|---|---|---|---|---|---|---|---|
| A0 baseline | 88% | 100% | 90% | – | 1.80 | 816 | 5.55 | 7.41 |
| A1 fast path + templates | 90% | 78% | 100% | 82% | 0.24 | 95 | 0.00 | 3.74 |
| A2 lean prompts | 94% | 89% | 100% | – | 1.84 | 515 | 5.99 | 7.61 |
| A4 verifier + HITL | 92% | 89% | 89% | – | 2.08 | 605 | 6.38 | 8.96 |
| A3 + RAG | 94% | 100% | 90% | – | 2.10 | 895 | 8.12 | 11.99 |
| A5 harness + router | 88% | 89% | 80% | 41% | 0.82 | 244 | 2.89 | 9.91 |
| A6 A5 + RAG (trained on main) | 88% | 100% | 75% | 41% | 0.80 | 359 | 2.63 | 9.32 |

A6 is learned on the main set and only scored on held-out, so it has no main-set row.
A0 and A1 held-out each had 2 runtime errors (counted as wrong).

**A5 learning curve** (3 rounds on the main set, learner updating the router between rounds,
[A5_rounds.json](benchmarks/run2_llama3.2_fixed/A5_rounds.json)):

| round | correct | tokens/ticket | answered without LLM |
|---|---|---|---|
| 1 | 83% | 262 | 17% |
| 2 | 83% | 205 | 36% |
| 3 | 88% | 128 | 61% |

### Key findings

- **Deterministic code beats a weak LLM on cost and matches or beats it on accuracy.**
  A1 answers 94% of main-set tickets with no LLM call at 14 tokens/ticket and the highest
  accuracy (98%). A5 matches A0's accuracy (94%) at about 1/6 of the tokens (125 vs 729).
- **Lean prompts are free savings.** A2 (only the relevant policy section, compact facts,
  short prompts) uses ~40% fewer tokens than A0 at the same accuracy.
- **RAG did not pay off on a 3B model.** It added 50-60% tokens (A4 -> A3, A5 -> A6) for
  roughly zero accuracy gain. Part of the reason: retrieved examples teach style *including
  their gaps*. Delivered-order replies in the history had no tracking numbers, and the model
  copied that omission (fixed in the history generator, see below).
- **Mind the noise.** The held-out set has 51 tickets, so one ticket is ~2 points. Differences
  of 2-4 points between variants there are noise, not signal.
- **The verifier is cheap and precise.** Offline (`eval/verifier_bench.py`, no API calls):
  0 false alarms on 310 real replies that passed the evaluator, and 97% of injected factual
  errors caught.

### Earlier runs on Groq (gpt-oss)

The first runs used Groq's `gpt-oss-20b` / `gpt-oss-120b`. A0 on the main set: 96% correct at
~1300 tokens/ticket. A1: 100% correct, 92% answered without the LLM, 39 tokens/ticket. The
remaining variants were stopped by the free tier's daily token cap, which is why the full
comparison moved to a local model.

### Latest run (run 3)

Run 3 is in progress after further fixes (no-match product questions go to a human,
whole-word product search, unsafe-reply and verifier-catch metrics, one event loop for the
learning rounds). Its table will be added here when it finishes; a partial run is saved in
[benchmarks/run3_llama3.2_partial](benchmarks/run3_llama3.2_partial).

<!-- RUN3_TABLE -->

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

One branch per variant, each building on the previous one: `main` (A0), `a1-fast-path`,
`a2-lean-prompts`, `a4-verifier-hitl`, `a3-rag`, `a5-harness`, `a6-combined`.
`a6-combined` (the default branch) contains every variant, the runner and the saved benchmarks.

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
