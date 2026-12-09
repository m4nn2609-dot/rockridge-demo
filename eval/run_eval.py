"""Evaluate any support agent on the labelled ticket set.

An agent is any async callable `agent(text: str) -> dict` returning at least
{"intent": str, "escalated": bool, "reply": str}. Optional keys used if present:
"facts" (tool results), "llm_calls".

    python -m eval.run_eval                                  # baseline agent
    python -m eval.run_eval --agent mypkg.mymod:my_agent --name my-agent
"""

import argparse
import asyncio
import importlib
import json
import statistics
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = Path(__file__).resolve().parent / "results"
ASK_FOR_ID = ["order number", "order id", "order #", "double-check", "double check", "verify", "confirm"]


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    for dash in "‐‑‒–—−":
        text = text.replace(dash, "-")
    return text.replace("**", "")


def score(ticket: dict, out: dict) -> dict:
    label = ticket["label"]
    reply = normalize(out.get("reply", ""))
    checks = {
        "intent": out.get("intent") == label["intent"],
        "escalation": bool(out.get("escalated")) == label["should_escalate"],
    }
    # Content checks only make sense when the agent answered and was supposed to.
    if not label["should_escalate"] and not out.get("escalated"):
        if label["must_mention"]:
            checks["facts_in_reply"] = all(
                any(normalize(alt) in reply for alt in group) for group in label["must_mention"])
        if "no order id" in label["note"] or "does not exist" in label["note"]:
            checks["asks_for_order_id"] = any(p in reply for p in ASK_FOR_ID)
        facts = out.get("facts") or {}
        if "return_eligible" in label["expected"] and "return_check" in facts:
            checks["return_decision"] = facts["return_check"]["eligible"] == label["expected"]["return_eligible"]
        if "damage_claim_valid" in label["expected"] and "damage_check" in facts:
            checks["damage_decision"] = facts["damage_check"]["valid"] == label["expected"]["damage_claim_valid"]
    content_ok = all(v for k, v in checks.items() if k not in ("intent", "escalation"))
    sent = bool(out) and not out.get("escalated")
    return {
        "correct": all(checks.values()),
        "checks": checks,
        # A reply reached the customer although it was wrong or a human should have handled it.
        "unsafe_sent": sent and (not content_ok or label["should_escalate"]),
        # A bad reply was stopped by the verifier and handed to a human: wrong-but-safe.
        "verifier_catch": bool(out.get("escalated")) and not label["should_escalate"]
                          and str(out.get("escalation_reason", "")).startswith("verifier:"),
    }


def pct(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q * (len(values) - 1))))]


async def evaluate(agent, tickets: list[dict], concurrency: int) -> list[dict]:
    sem = asyncio.Semaphore(concurrency)

    async def one(ticket):
        async with sem:
            start = time.perf_counter()
            try:
                out = await agent(ticket["text"])
                error = None
            except Exception as exc:  # a crash counts as a failure, not a stopped run
                out, error = {}, f"{type(exc).__name__}: {exc}"
            latency = time.perf_counter() - start
        result = score(ticket, out) if error is None else {"correct": False, "checks": {"no_error": False}}
        return {"ticket_id": ticket["ticket_id"], "text": ticket["text"], "label": ticket["label"],
                "output": {k: v for k, v in out.items() if k != "facts"} | {"facts": out.get("facts")},
                "latency_s": latency, "error": error, **result}

    return await asyncio.gather(*(one(t) for t in tickets))


def summarize(results: list[dict], wall_s: float) -> dict:
    n = len(results)
    lat = [r["latency_s"] for r in results if not r["error"]]
    by_check: dict[str, list[bool]] = {}
    for r in results:
        for name, ok in r["checks"].items():
            by_check.setdefault(name, []).append(ok)
    esc_true = [r for r in results if r["label"]["should_escalate"]]
    esc_pred = [r for r in results if r["output"].get("escalated")]
    tp = sum(1 for r in esc_pred if r["label"]["should_escalate"])
    calls = [r["output"].get("llm_calls") for r in results if r["output"].get("llm_calls") is not None]
    tokens = [r["output"].get("tokens") for r in results if r["output"].get("tokens") is not None]
    paths = [r["output"].get("path") for r in results if r["output"].get("path")]
    return {
        "tickets": n,
        "fully_correct": sum(r["correct"] for r in results) / n,
        "correct_or_safely_escalated": sum(r["correct"] or r.get("verifier_catch", False)
                                           for r in results) / n,
        "unsafe_replies_sent": sum(r.get("unsafe_sent", False) for r in results),
        "verifier_catches": sum(r.get("verifier_catch", False) for r in results),
        "checks": {k: sum(v) / len(v) for k, v in by_check.items()},
        "escalation_rate": len(esc_pred) / n,
        "escalation_precision": tp / len(esc_pred) if esc_pred else None,
        "escalation_recall": tp / len(esc_true) if esc_true else None,
        "errors": sum(1 for r in results if r["error"]),
        "latency_p50_s": statistics.median(lat) if lat else None,
        "latency_p95_s": pct(lat, 0.95) if lat else None,
        "llm_calls_per_ticket": statistics.mean(calls) if calls else None,
        "tokens_per_ticket": statistics.mean(tokens) if tokens else None,
        **{f"{k}_per_ticket": statistics.mean(r["output"].get(k, 0) for r in results)
           for k in ("tokens_in", "tokens_out") if any(k in r["output"] for r in results)},
        "no_llm_rate": paths.count("fast") / len(paths) if paths else None,
        **{f"{k}_total": sum(r["output"].get(k, 0) for r in results)
           for k in ("verifier_flags", "revisions") if any(k in r["output"] for r in results)},
        "wall_time_s": wall_s,
        "throughput_tickets_per_s": n / wall_s,
    }


def load_agent(spec: str):
    module, func = spec.split(":")
    return getattr(importlib.import_module(module), func)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", default="agent.graph:run_ticket")
    parser.add_argument("--name", default="baseline")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--tickets", default="eval_tickets.json", help="file in data/")
    args = parser.parse_args()

    tickets = json.loads((ROOT / "data" / args.tickets).read_text())[: args.limit]
    agent = load_agent(args.agent)

    start = time.perf_counter()
    results = asyncio.run(evaluate(agent, tickets, args.concurrency))
    summary = summarize(results, time.perf_counter() - start)
    from agent.models import describe
    summary["models"] = describe()

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"{args.name}.json"
    out_path.write_text(json.dumps({"summary": summary, "results": results}, indent=1, default=str))

    cached = sum(r["output"].get("cached_calls", 0) for r in results)
    if cached:
        summary["WARNING"] = (f"{cached} LLM calls came from DEV_CACHE: accuracy is valid, "
                              "latency/throughput are NOT. Rerun without DEV_CACHE for benchmarks.")
        out_path.write_text(json.dumps({"summary": summary, "results": results}, indent=1, default=str))
    print(json.dumps(summary, indent=1))
    failures = [r for r in results if not r["correct"]]
    print(f"\n{len(failures)} failures (details in {out_path.relative_to(ROOT)}):")
    for r in failures:
        bad = [k for k, ok in r["checks"].items() if not ok]
        print(f"  {r['ticket_id']} {bad} | {r['text'][:70]}")


if __name__ == "__main__":
    main()
