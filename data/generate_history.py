"""Generate a history of past resolved tickets for RAG (no API calls).

Approved replies follow the team's house style: greet by first name, acknowledge
the issue, state the facts, give a clear next step. ~10% of replies are bad
(wrong facts, wrong policy, rude, over-promising) and marked "rejected", so
retrieval has to filter them out.

    python -m data.generate_history --n 2000
"""

import argparse
import json
import random
from datetime import date, timedelta

from data.generate import (ANGRY_TEMPLATES, DAMAGED_TEMPLATES, DATA_DIR, ORDER_STATUS_TEMPLATES,
                           PRODUCT_TEMPLATES, RETURN_TEMPLATES, RETURN_WINDOW_DAYS, return_facts)

EXTRA_PHRASINGS = {
    "order_status": ["Hey, any idea when {oid} will show up?", "Has {oid} left the warehouse yet?",
                     "I'm still waiting on {oid}, can you check?", "What's going on with my order {oid}?"],
    "return_request": ["Need to send back the {item} from {oid}, wrong size.",
                       "Is it too late to return my {item}? Order {oid}.",
                       "Hi! The {item} ({oid}) doesn't suit me, can I return it?"],
    "damaged_item": ["The {item} in {oid} showed up with a dent.",
                     "Got my {item} today ({oid}) and it's scratched all over."],
    "product_question": ["Got any {product} left?", "What's the price on the {product}?"],
}
EMPATHY = {
    "order_status": ["Thanks for checking in!", "I understand waiting is no fun.",
                     "Thanks for your patience!"],
    "return_request": ["Thanks for letting us know.", "Sorry it didn't work out!",
                       "No problem, happy to help with that."],
    "damaged_item": ["I'm really sorry it arrived like that!", "That's not the experience we want "
                     "for you, sorry about that!"],
    "product_question": ["Great question!", "Thanks for your interest!"],
}
NEXT_STEP = {
    "order_status": "If anything looks off, just reply here and I'll dig in.",
    "return_request": "Reply here if you have any questions about the return.",
    "damaged_item": "Just reply with your choice and I'll take care of it right away.",
    "product_question": "Let me know if you'd like help with anything else!",
}


def fact_sentence(intent: str, order: dict | None, item: dict | None, product: dict | None,
                  today: date) -> str:
    if intent == "product_question":
        stock = "in stock" if product["in_stock"] else "currently out of stock"
        return f"The {product['name']} is ${product['price']:.2f} and {stock}."
    oid, status = order["order_id"], order["status"]
    if intent == "order_status":
        return {
            "processing": f"Order {oid} is being prepared and will ship within 2 business days.",
            "shipped": f"Order {oid} shipped on {order['shipped_date']} with {order['carrier']} "
                       f"(tracking {order['tracking_number']}).",
            "delivered": f"Order {oid} was delivered on {order['delivered_date']} by {order['carrier']} "
                         f"(tracking {order['tracking_number']}).",
            "cancelled": f"Order {oid} was cancelled, so it won't ship.",
        }[status]
    if intent == "return_request":
        facts = return_facts(order, item)
        if facts["eligible"]:
            by = date.fromisoformat(order["delivered_date"]) + timedelta(days=RETURN_WINDOW_DAYS)
            return (f"Your {item['name']} can be returned for a full refund; please send it back "
                    f"unused in its original packaging by {by.isoformat()}.")
        return {"final_sale": f"The {item['name']} is a Clearance item, which is final sale, so it "
                              "can't be returned.",
                "window_expired": f"The {item['name']} was delivered on {order['delivered_date']}, "
                                  f"past our {RETURN_WINDOW_DAYS}-day window, so it can't be returned.",
                "not_delivered": f"Order {oid} hasn't been delivered yet, so it can't be returned "
                                 "yet; you'll have 30 days once it arrives."}[facts["reason"]]
    days = (today - date.fromisoformat(order["delivered_date"])).days
    if days <= 14:
        return f"You can choose a free replacement or a full refund for the {item['name']}."
    return (f"Damage needs to be reported within 14 days of delivery, and order {oid} was "
            f"delivered on {order['delivered_date']}, so we can't offer a replacement or refund.")


BAD_REPLIES = {
    "wrong_fact": lambda good, other: good.replace(good.split()[-1], other),
    "wrong_policy": lambda good, other: good + " Remember you have 60 days to return anything!",
    "rude": lambda good, other: "As clearly stated on our website, " + good[0].lower() + good[1:],
    "over_promise": lambda good, other: good + " I've also added a $50 credit to your account.",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=99)
    parser.add_argument("--out", default="history.json")
    args = parser.parse_args()

    from faker import Faker
    fake = Faker()
    Faker.seed(args.seed)
    rng = random.Random(args.seed)
    today = date(2026, 12, 8)
    orders = json.loads((DATA_DIR / "orders.json").read_text())
    products = json.loads((DATA_DIR / "products.json").read_text())
    delivered = [o for o in orders if o["status"] == "delivered"]
    phrasings = {
        "order_status": ORDER_STATUS_TEMPLATES + EXTRA_PHRASINGS["order_status"],
        "return_request": RETURN_TEMPLATES + EXTRA_PHRASINGS["return_request"],
        "damaged_item": DAMAGED_TEMPLATES + EXTRA_PHRASINGS["damaged_item"],
        "product_question": PRODUCT_TEMPLATES + EXTRA_PHRASINGS["product_question"],
    }

    history = []
    for i in range(args.n):
        intent = rng.choices(list(phrasings), weights=[35, 25, 15, 25])[0]
        order = item = product = None
        if intent == "product_question":
            product = rng.choice(products)
            text = rng.choice(phrasings[intent]).format(product=product["name"])
        else:
            order = rng.choice(delivered if intent != "order_status" else orders)
            item = rng.choice(order["items"])
            text = rng.choice(phrasings[intent]).format(oid=order["order_id"],
                                                         item=item["name"].split(" - ")[0])
        if rng.random() < 0.05:  # some past tickets were angry but still resolved
            text = rng.choice(ANGRY_TEMPLATES).format(oid=order["order_id"]) if order else text
        name = fake.first_name()
        good = fact_sentence(intent, order, item, product, today)
        reply = (f"Hi {name},\n\n{rng.choice(EMPATHY[intent])} {good}\n\n{NEXT_STEP[intent]}"
                 "\n\nThe Support Team")
        record = {"ticket_id": f"P{i + 1:06d}", "text": text, "intent": intent,
                  "reply": reply, "status": "approved", "rejection_reason": None}
        if rng.random() < 0.10:
            kind = rng.choice(list(BAD_REPLIES))
            other = rng.choice(orders)["tracking_number"] or "1Z0000000000"
            record |= {"reply": reply.replace(good, BAD_REPLIES[kind](good, other)),
                       "status": "rejected", "rejection_reason": kind}
        history.append(record)

    (DATA_DIR / args.out).write_text(json.dumps(history, indent=1))
    rejected = sum(r["status"] == "rejected" for r in history)
    print(f"{len(history)} past tickets ({rejected} rejected) -> data/{args.out}")


if __name__ == "__main__":
    main()
