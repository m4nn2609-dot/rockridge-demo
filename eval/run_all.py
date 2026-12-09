"""Run every variant on both ticket sets and write the comparison table.

    BACKEND=ollama OLLAMA_MODEL=gpt-oss:20b python -m eval.run_all
    python -m eval.run_all --only A0,A1 --sets main

Runs one variant at a time (they share the model), prints progress, and writes
eval/results/<variant>_<set>.json plus eval/results/COMPARISON.md after every
step, so a crash or timeout never loses finished results.

A5 is evaluated after learning rounds on the main set; A6 is trained the same way
on the main set and then scored on the held-out set it never saw.
"""

import argparse
import asyncio
import importlib
import json
import subprocess
import sys
import time

from eval.run_eval import RESULTS_DIR, ROOT, evaluate, summarize

VARIANTS = {
    "A0": ("agent.graph", "baseline: LLM classify + LLM reply"),
    "A1": ("agent.fast_path", "rule fast path + templates, A0 fallback"),
    "A2": ("agent.lean", "lean prompts, low reasoning, model split"),
    "A4": ("agent.a4", "A2 + verifier + human-in-the-loop"),
    "A3": ("agent.a3", "A4 + RAG examples"),
    "A5": ("agent.a5", "multi-agent harness + learning router (after rounds)"),
    "A6": ("agent.a6", "A5 + RAG, trained on main, tested on held-out"),
}
SETS = {"main": "eval_tickets.json", "heldout": "heldout_tickets.json"}
COLUMNS = [("fully_correct", "correct", "{:.0%}"),
           ("correct_or_safely_escalated", "correct or safely escalated", "{:.0%}"),
           ("unsafe_replies_sent", "unsafe replies sent", "{}"),
           ("verifier_catches", "verifier catches", "{}"), ("escalation_recall", "esc. recall", "{:.0%}"),
           ("escalation_precision", "esc. precision", "{:.0%}"), ("no_llm_rate", "no-LLM", "{:.0%}"),
           ("llm_calls_per_ticket", "LLM calls/ticket", "{:.2f}"),
           ("tokens_per_ticket", "tokens/ticket", "{:.0f}"), ("latency_p50_s", "p50 s", "{:.2f}"),
           ("latency_p95_s", "p95 s", "{:.2f}"), ("errors", "errors", "{}")]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_variant(name: str, set_name: str, concurrency: int) -> dict:
    tickets = json.loads((ROOT / "data" / SETS[set_name]).read_text())
    agent = importlib.import_module(VARIANTS[name][0]).run_ticket
    start = time.perf_counter()
    results = asyncio.run(evaluate(agent, tickets, concurrency))
    summary = summarize(results, time.perf_counter() - start)
    from agent.models import describe
    summary["models"] = describe()
    (RESULTS_DIR / f"{name}_{set_name}.json").write_text(
        json.dumps({"summary": summary, "results": results}, indent=1, default=str))
    return summary


def run_variant_isolated(name: str, set_name: str, concurrency: int) -> dict:
    """Run one variant in a fresh Python process. Model clients (e.g. the Ollama HTTP
    client) bind to the event loop that first uses them; reusing them across
    asyncio.run() calls in one process raised "Event loop is closed" errors."""
    proc = subprocess.run([sys.executable, "-u", "-m", "eval.run_all", "--worker", name, set_name,
                           "--concurrency", str(concurrency)], cwd=ROOT)
    if proc.returncode != 0:
        raise RuntimeError(f"worker exited with code {proc.returncode}")
    return json.loads((RESULTS_DIR / f"{name}_{set_name}.json").read_text())["summary"]


def load_existing() -> dict:
    """Earlier results for variants not rerun this time, so the table stays complete."""
    table = {}
    for name in VARIANTS:
        for set_name in SETS:
            path = RESULTS_DIR / f"{name}_{set_name}.json"
            if path.exists():
                table[(name, set_name)] = json.loads(path.read_text())["summary"]
    return table


def train_rounds(rounds: int) -> None:
    """Learning rounds for A5/A6 on the main set (fresh router), in a subprocess so the
    variant modules imported afterwards load the learned router and templates."""
    log(f"training router/templates: {rounds} rounds on the main set")
    subprocess.run([sys.executable, "-m", "eval.run_rounds", "--rounds", str(rounds),
                    "--name", "A5_rounds"], check=True, cwd=ROOT)


def write_table(table: dict) -> None:
    lines = ["# Variant comparison", ""]
    for set_name in SETS:
        rows = [(v, table[(v, set_name)]) for v in VARIANTS if (v, set_name) in table]
        if not rows:
            continue
        models = rows[0][1].get("models")
        lines += [f"## {set_name} set" + (f" — {models}" if models else ""), "",
                  "| variant | " + " | ".join(c[1] for c in COLUMNS) + " |",
                  "|---|" + "---|" * len(COLUMNS)]
        for v, s in rows:
            cells = [fmt.format(s[k]) if s.get(k) is not None else "–" for k, _, fmt in COLUMNS]
            lines.append(f"| **{v}** {VARIANTS[v][1]} | " + " | ".join(cells) + " |")
        lines.append("")
    (RESULTS_DIR / "COMPARISON.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default=",".join(VARIANTS))
    parser.add_argument("--sets", default="main,heldout")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--worker", nargs=2, metavar=("VARIANT", "SET"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    RESULTS_DIR.mkdir(exist_ok=True)
    if args.worker:
        run_variant(*args.worker, args.concurrency)
        return

    names = [v for v in VARIANTS if v in args.only.split(",")]
    if {"A5", "A6"} & set(names):
        train_rounds(args.rounds)

    table = load_existing()
    for name in names:
        for set_name in args.sets.split(","):
            if name == "A6" and set_name == "main":
                continue  # A6 trained on main: only the held-out score is meaningful
            log(f"{name} on {set_name} ...")
            t0 = time.perf_counter()
            try:
                s = run_variant_isolated(name, set_name, args.concurrency)
            except Exception as exc:  # keep going: one broken variant must not stop the rest
                log(f"{name} on {set_name} FAILED: {type(exc).__name__}: {exc}")
                continue
            table[(name, set_name)] = s
            write_table(table)
            log(f"{name} on {set_name}: correct {s['fully_correct']:.0%}, "
                f"tokens/ticket {s['tokens_per_ticket'] or 0:.0f}, errors {s['errors']} "
                f"({time.perf_counter() - t0:.0f}s)")
    log("done -> eval/results/COMPARISON.md")


if __name__ == "__main__":
    main()
