"""Held-out eval set: messy, realistic rewrites of fresh ticket scenarios.

Scenarios and labels come from the same ground-truth logic as the main set (with
a different seed, so different orders and products). An LLM only rewrites the
wording in varied customer styles; it never decides a label. The rules in
agent/fast_path.py were NOT tuned on this set, so it measures how well they
generalise.

    python -m data.generate_heldout --n 50
"""

import argparse
import asyncio
import json
import random
import re

from faker import Faker
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_groq import ChatGroq

from data.generate import DATA_DIR, make_eval

STYLES = [
    "very short, all lowercase, no punctuation",
    "long and rambling with unrelated personal details",
    "polite and formal, like a business email",
    "with several typos and text-speak (u, pls, thx)",
    "non-native English speaker, simple grammar",
    "annoyed but still polite",
    "mentions the order id in the middle of a sentence",
    "starts with a greeting and ends with a thank-you",
]

PROMPT = """Rewrite this customer support message in a different style.

Original: {text}
Style: {style}

Rules:
- Keep the exact same request and meaning. Do not add new requests or questions.
- If the original contains an order id like ORD-12345, include it exactly, character for character.
- Keep the product name recognizable (you may change capitalization).
- Do not make the customer more or less angry than the original.
- Output only the rewritten message, nothing else."""


async def rewrite(llm, ticket: dict, style: str) -> str | None:
    for _ in range(3):
        msg = await llm.ainvoke(PROMPT.format(text=ticket["text"], style=style))
        text = msg.content.strip().strip('"')
        oid = ticket["label"]["order_id"]
        if oid and not re.search(re.escape(oid), text, re.IGNORECASE):
            continue  # the id got lost or mangled: retry
        return text
    return None


async def main_async(n: int, seed: int) -> None:
    fake = Faker()
    Faker.seed(seed)
    rng = random.Random(seed)
    products = json.loads((DATA_DIR / "products.json").read_text())
    orders = json.loads((DATA_DIR / "orders.json").read_text())
    scenarios = make_eval(rng, orders, products, n)

    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.9, max_retries=6,
                   rate_limiter=InMemoryRateLimiter(requests_per_second=0.3))
    styles = [rng.choice(STYLES) for _ in scenarios]
    texts = await asyncio.gather(*(rewrite(llm, t, s) for t, s in zip(scenarios, styles)))

    heldout = []
    for t, style, text in zip(scenarios, styles, texts):
        if text is None:
            continue
        heldout.append({"ticket_id": f"H{len(heldout) + 1:03d}", "text": text, "style": style,
                        "original": t["text"], "label": t["label"]})
    (DATA_DIR / "heldout_tickets.json").write_text(json.dumps(heldout, indent=1))
    print(f"{len(heldout)}/{len(scenarios)} held-out tickets written")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    asyncio.run(main_async(args.n, args.seed))


if __name__ == "__main__":
    main()
