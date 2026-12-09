"""Benchmark the verifier offline on real agent replies (no API calls).

- False-alarm rate: replies that passed the evaluator should pass the verifier.
- Detection rate: inject one factual error into each reply; the verifier must flag it.

    python -m eval.verifier_bench eval/results/A0_baseline.json eval/results/A2_lean.json
"""

import json
import random
import re
import sys
from collections import Counter

from agent.verifier import ISO_DATE, MONEY, TEXT_DATE, TRACKING, verify


def mutations(reply: str, facts: dict, rng: random.Random) -> dict[str, str]:
    """One mutated copy of the reply per error type that applies to it."""
    out = {}
    if m := MONEY.search(reply):
        wrong = f"{float(m.group(1).replace(',', '')) + rng.choice([1, 5, 10.5]):.2f}"
        out["wrong_price"] = reply[:m.start(1)] + wrong + reply[m.end(1):]
    if m := ISO_DATE.search(reply):
        out["wrong_date"] = reply[:m.start(3)] + f"{(int(m.group(3)) % 27) + 1:02d}" + reply[m.end(3):]
    elif m := TEXT_DATE.search(reply.lower()):
        day = int(m.group(2))
        out["wrong_date"] = reply[:m.start(2)] + str(day % 27 + 1) + reply[m.end(2):]
    if m := TRACKING.search(reply):
        digits = list(m.group(0)[2:])
        rng.shuffle(digits)
        if "".join(digits) != m.group(0)[2:]:
            out["wrong_tracking"] = reply.replace(m.group(0), "1Z" + "".join(digits))
    rc = facts.get("return_check") or {}
    if rc.get("eligible") is True:
        out["flipped_eligibility"] = reply + "\nUnfortunately, this item can't be returned."
    elif rc.get("eligible") is False:
        out["flipped_eligibility"] = "Good news, your item can be returned! " + reply
    order = facts.get("order")
    if isinstance(order, dict) and order.get("status") in ("processing", "shipped"):
        out["wrong_status"] = reply + "\nYour order was delivered yesterday."
    elif isinstance(order, dict) and order.get("status") == "delivered":
        out["wrong_status"] = reply + "\nYour order is still processing."
    return out


def main(paths: list[str]) -> None:
    rng = random.Random(0)
    clean, false_alarms = 0, []
    caught, total = Counter(), Counter()
    for path in paths:
        for r in json.load(open(path, encoding="utf-8"))["results"]:
            reply, facts = r["output"].get("reply"), r["output"].get("facts") or {}
            if not reply or not r["correct"]:
                continue
            clean += 1
            if problems := verify(reply, facts):
                false_alarms.append((r["ticket_id"], problems, reply))
            for kind, bad in mutations(reply, facts, rng).items():
                total[kind] += 1
                caught[kind] += bool(verify(bad, facts))

    print(f"correct replies checked: {clean}")
    print(f"false alarms: {len(false_alarms)} ({len(false_alarms) / max(clean, 1):.1%})")
    for tid, problems, reply in false_alarms[:10]:
        print(f"  {tid}: {problems}\n     {re.sub(r'\s+', ' ', reply)[:160]}")
    print("injected-error detection:")
    for kind in sorted(total):
        print(f"  {kind:20s} {caught[kind]}/{total[kind]}  ({caught[kind] / total[kind]:.0%})")
    print(f"  {'ALL':20s} {sum(caught.values())}/{sum(total.values())}"
          f"  ({sum(caught.values()) / max(sum(total.values()), 1):.0%})")


if __name__ == "__main__":
    main(sys.argv[1:])
