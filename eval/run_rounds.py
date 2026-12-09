"""Run A5 for several rounds with the learner in between, and show it getting cheaper.

    python -m eval.run_rounds --rounds 3              # starts from a fresh router
    python -m eval.run_rounds --rounds 3 --tickets heldout_tickets.json --keep

Each round: evaluate A5 on the ticket set -> learner updates the router from the
reviewed results and learns templates -> next round. Per-round accuracy, tokens,
LLM-free rate and the router's arm choices are printed and saved.
"""

import argparse
import asyncio
import collections
import json
import time

from agent import a5
from agent.learner import TEMPLATES_PATH, learn
from agent.router import STATE_PATH, Router
from eval.run_eval import RESULTS_DIR, ROOT, evaluate, summarize


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--tickets", default="eval_tickets.json")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--keep", action="store_true", help="keep router/templates learned earlier")
    parser.add_argument("--name", default="A5_rounds")
    args = parser.parse_args()

    if not args.keep:
        for path in (STATE_PATH, TEMPLATES_PATH):
            path.unlink(missing_ok=True)
        a5.ROUTER.posteriors.clear()
        a5.LEARNED_TEMPLATES.clear()
    tickets = json.loads((ROOT / "data" / args.tickets).read_text())

    rounds = asyncio.run(run_rounds(tickets, args.rounds, args.concurrency))
    RESULTS_DIR.mkdir(exist_ok=True)
    out = {"rounds": rounds, "router": a5.ROUTER.summary(), "learned_templates": a5.LEARNED_TEMPLATES}
    (RESULTS_DIR / f"{args.name}.json").write_text(json.dumps(out, indent=1))
    print("\nround  correct  tokens/ticket  llm_calls/ticket  no-LLM  arms")
    for r in rounds:
        print(f"{r['round']:>5}  {r['fully_correct']:>7.0%}  {r['tokens_per_ticket'] or 0:>13.0f}"
              f"  {r['llm_calls_per_ticket'] or 0:>16.2f}  {r['no_llm_rate'] or 0:>6.0%}  {r['arms']}")


async def run_rounds(tickets: list[dict], n_rounds: int, concurrency: int) -> list[dict]:
    """All rounds in ONE event loop: model clients bind to the loop that first uses them,
    so a fresh asyncio.run() per round made later rounds fail with "Event loop is closed"."""
    rounds = []
    for n in range(1, n_rounds + 1):
        start = time.perf_counter()
        results = await evaluate(a5.run_ticket, tickets, concurrency)
        summary = summarize(results, time.perf_counter() - start)
        arms = collections.Counter(r["output"].get("arm") or "human" for r in results)
        stats = learn(results, a5.ROUTER, a5.LEARNED_TEMPLATES)
        row = {"round": n, "fully_correct": summary["fully_correct"],
               "tokens_per_ticket": summary["tokens_per_ticket"],
               "llm_calls_per_ticket": summary["llm_calls_per_ticket"],
               "no_llm_rate": summary["no_llm_rate"], "arms": dict(arms),
               "errors": summary["errors"], "new_templates": stats["new_templates"],
               "wall_time_s": summary["wall_time_s"]}
        rounds.append(row)
        print(json.dumps(row), flush=True)
    return rounds


if __name__ == "__main__":
    main()
