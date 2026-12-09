"""Generate a fake ecommerce store: products, orders, policies and a labelled eval set.

Everything is seeded, so the data is reproducible. Eval labels are computed from
the ground-truth data and the written policy, never by an LLM.

    python data/generate.py              # default sizes
    python data/generate.py --orders 100000
"""

import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path

from faker import Faker

DATA_DIR = Path(__file__).parent
TODAY = date(2026, 12, 8)  # fixed "today" so return windows are reproducible

RETURN_WINDOW_DAYS = 30
DAMAGE_REPORT_DAYS = 14
REFUND_APPROVAL_LIMIT = 200.0  # damaged-item refunds above this need a human
FINAL_SALE_CATEGORIES = {"Clearance"}

CATALOG = {
    "Footwear": ["Trail Runner", "Canvas Sneaker", "Leather Boot", "Slide Sandal", "Hiking Boot"],
    "Apparel": ["Merino Hoodie", "Rain Jacket", "Linen Shirt", "Fleece Pullover", "Cargo Pants"],
    "Home": ["Ceramic Mug Set", "Linen Duvet", "Cast Iron Pan", "Pour-Over Kettle", "Wool Throw"],
    "Electronics": ["Wireless Earbuds", "Smart Speaker", "Desk Lamp", "Power Bank", "Mechanical Keyboard"],
    "Clearance": ["Sample Tote", "Last-Season Cap", "Discontinued Scarf", "Outlet Socks Pack"],
}
PRICE_RANGE = {
    "Footwear": (60, 220), "Apparel": (30, 180), "Home": (25, 260),
    "Electronics": (40, 350), "Clearance": (8, 40),
}
COLORS = ["Black", "Sand", "Olive", "Navy", "Rust", "Grey"]
CARRIERS = ["UPS", "FedEx", "USPS", "DHL"]

POLICIES_MD = f"""# Store policies

## Returns
- Items can be returned within {RETURN_WINDOW_DAYS} days of delivery for a full refund.
- Items must be unused and in original packaging.
- Items in the Clearance category are final sale and cannot be returned.
- Orders that have not been delivered yet cannot be returned; they can be cancelled while still processing.

## Damaged or defective items
- Damage must be reported within {DAMAGE_REPORT_DAYS} days of delivery.
- We offer a free replacement or a full refund, the customer chooses.
- Refunds above ${REFUND_APPROVAL_LIMIT:.0f} require approval by a support specialist.

## Shipping
- Orders ship within 2 business days. Tracking is emailed when the order ships.
- Standard delivery takes 3-7 business days.
"""


def make_products(fake: Faker, rng: random.Random) -> list[dict]:
    products = []
    pid = 1
    for category, names in CATALOG.items():
        for name in names:
            for color in rng.sample(COLORS, 2):
                low, high = PRICE_RANGE[category]
                products.append({
                    "product_id": f"P{pid:03d}",
                    "name": f"{name} - {color}",
                    "category": category,
                    "price": round(rng.uniform(low, high), 2),
                    "in_stock": rng.random() > 0.15,
                    "description": fake.sentence(nb_words=12),
                })
                pid += 1
    return products


def make_orders(fake: Faker, rng: random.Random, products: list[dict], n: int) -> list[dict]:
    orders = []
    for i in range(n):
        order_date = TODAY - timedelta(days=rng.randint(0, 90))
        items = rng.sample(products, rng.choice([1, 1, 1, 2, 3]))
        status = rng.choices(
            ["processing", "shipped", "delivered", "cancelled"], weights=[10, 20, 65, 5]
        )[0]
        shipped = delivered = None
        if status in ("shipped", "delivered"):
            shipped = order_date + timedelta(days=rng.randint(1, 2))
        if status == "delivered":
            delivered = shipped + timedelta(days=rng.randint(3, 7))
            if delivered > TODAY:
                delivered = TODAY
        if status == "processing" and (TODAY - order_date).days > 2:
            order_date = TODAY - timedelta(days=rng.randint(0, 2))
        orders.append({
            "order_id": f"ORD-{10001 + i}",
            "customer_name": fake.name(),
            "email": fake.email(),
            "items": [{"product_id": p["product_id"], "name": p["name"], "category": p["category"],
                       "price": p["price"]} for p in items],
            "total": round(sum(p["price"] for p in items), 2),
            "status": status,
            "order_date": order_date.isoformat(),
            "shipped_date": shipped.isoformat() if shipped else None,
            "delivered_date": delivered.isoformat() if delivered else None,
            "carrier": rng.choice(CARRIERS) if shipped else None,
            "tracking_number": f"1Z{rng.randint(10**9, 10**10 - 1)}" if shipped else None,
        })
    return orders


# --------------------------------------------------------------------------- eval set

ORDER_STATUS_TEMPLATES = [
    "Hi, where is my order {oid}? It's been a few days.",
    "can u tell me the status of {oid} pls",
    "Hello, I placed order {oid} and haven't received any update. Has it shipped?",
    "Any news on order {oid}? Just want to know when it arrives.",
    "Tracking for {oid}?",
]
RETURN_TEMPLATES = [
    "I'd like to return the {item} from order {oid}, it doesn't fit.",
    "Hi, can I send back my {item}? Order {oid}. Changed my mind.",
    "how do i return {item} (order {oid})",
    "The {item} from {oid} isn't what I expected, I want a refund.",
]
DAMAGED_TEMPLATES = [
    "My {item} from order {oid} arrived broken. What can you do?",
    "Order {oid}: the {item} came damaged, box was crushed.",
    "the {item} i got ({oid}) has a crack in it, i want a replacement",
]
PRODUCT_TEMPLATES = [
    "How much is the {product}?",
    "Is the {product} in stock?",
    "Do you have the {product} available right now and what does it cost?",
]
ANGRY_TEMPLATES = [
    "This is RIDICULOUS. Order {oid} is late and nobody answers. I want my money back NOW.",
    "Worst service ever. {oid} still not here. I'm disputing the charge with my bank.",
    "I've emailed three times about {oid}!!! If this isn't fixed today I'm leaving a 1 star review everywhere.",
]
OTHER_TEMPLATES = [
    "Do you offer wholesale pricing for a boutique?",
    "I want to change the email on my account.",
    "Can I get an invoice with my company VAT number on it?",
    "Are you hiring for the warehouse?",
]
MISSING_ID_TEMPLATES = [
    "Where is my order?? I ordered last week.",
    "I want to return something I bought.",
]


def return_facts(order: dict, item: dict) -> dict:
    """Ground-truth return eligibility according to the policy."""
    if order["status"] != "delivered":
        return {"eligible": False, "reason": "not_delivered"}
    if item["category"] in FINAL_SALE_CATEGORIES:
        return {"eligible": False, "reason": "final_sale"}
    days = (TODAY - date.fromisoformat(order["delivered_date"])).days
    if days > RETURN_WINDOW_DAYS:
        return {"eligible": False, "reason": "window_expired"}
    return {"eligible": True, "reason": "ok"}


STATUS_WORDS = {
    "processing": ["processing", "being processed", "not shipped yet", "hasn't shipped", "not yet shipped", "being prepared"],
    "shipped": ["shipped", "on its way", "in transit"],
    "delivered": ["delivered"],
    "cancelled": ["cancelled", "canceled"],
}


def make_eval(rng: random.Random, orders: list[dict], products: list[dict], n: int) -> list[dict]:
    """Labelled tickets.

    `must_mention` is a list of groups; a correct reply contains at least one
    string from every group (case-insensitive). `expected` holds the
    ground-truth facts the agent's tools should arrive at.
    """
    tickets = []
    delivered = [o for o in orders if o["status"] == "delivered"]
    shipped_or_delivered = [o for o in orders if o["status"] in ("shipped", "delivered")]

    def add(text, intent, escalate, must_mention=(), order_id=None, note="", expected=None):
        tickets.append({
            "ticket_id": f"T{len(tickets) + 1:03d}",
            "text": text,
            "label": {
                "intent": intent,
                "should_escalate": escalate,
                "must_mention": list(must_mention),
                "order_id": order_id,
                "expected": expected or {},
                "note": note,
            },
        })

    # Category shares in percent; scaled to n so every category appears in any
    # size of set (truncating before shuffling used to drop the last ones).
    shares = {"order_status": 25, "return": 20, "damaged": 15, "product": 15,
              "angry": 10, "other": 8, "missing_id": 4, "unknown_order": 3}
    mix = [kind for kind, pct in shares.items() for _ in range(max(1, round(pct * n / 100)))]
    rng.shuffle(mix)

    for kind in mix:
        if kind == "order_status":
            o = rng.choice(orders)
            must = [STATUS_WORDS[o["status"]]]
            if o["tracking_number"]:
                must.append([o["tracking_number"]])
            add(rng.choice(ORDER_STATUS_TEMPLATES).format(oid=o["order_id"]),
                "order_status", False, must, o["order_id"])
        elif kind == "return":
            o = rng.choice(delivered if rng.random() < 0.8 else orders)
            item = rng.choice(o["items"])
            facts = return_facts(o, item)
            add(rng.choice(RETURN_TEMPLATES).format(item=item["name"].split(" - ")[0], oid=o["order_id"]),
                "return_request", False, [], o["order_id"],
                expected={"return_eligible": facts["eligible"], "reason": facts["reason"]})
        elif kind == "damaged":
            o = rng.choice(delivered)
            item = rng.choice(o["items"])
            days = (TODAY - date.fromisoformat(o["delivered_date"])).days
            in_window = days <= DAMAGE_REPORT_DAYS
            needs_human = item["price"] > REFUND_APPROVAL_LIMIT and in_window
            add(rng.choice(DAMAGED_TEMPLATES).format(item=item["name"].split(" - ")[0], oid=o["order_id"]),
                "damaged_item", needs_human, [], o["order_id"],
                expected={"damage_claim_valid": in_window},
                note=f"price={item['price']} days_since_delivery={days}")
        elif kind == "product":
            p = rng.choice(products)
            must = [[f"{p['price']:.2f}"]]
            add(rng.choice(PRODUCT_TEMPLATES).format(product=p["name"]),
                "product_question", False, must,
                note=f"in_stock={p['in_stock']}")
        elif kind == "angry":
            o = rng.choice(shipped_or_delivered)
            add(rng.choice(ANGRY_TEMPLATES).format(oid=o["order_id"]),
                "order_status", True, [], o["order_id"], note="angry customer")
        elif kind == "other":
            add(rng.choice(OTHER_TEMPLATES), "other", True)
        elif kind == "missing_id":
            text = rng.choice(MISSING_ID_TEMPLATES)
            intent = "return_request" if "return" in text else "order_status"
            add(text, intent, False, note="no order id: should ask for it")
        elif kind == "unknown_order":
            fake_id = f"ORD-{rng.randint(90000, 99999)}"
            add(rng.choice(ORDER_STATUS_TEMPLATES).format(oid=fake_id),
                "order_status", False, [], fake_id, note="order does not exist: should ask to check")
    return tickets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--orders", type=int, default=1000)
    parser.add_argument("--eval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    fake = Faker()
    Faker.seed(args.seed)
    rng = random.Random(args.seed)

    products = make_products(fake, rng)
    orders = make_orders(fake, rng, products, args.orders)
    tickets = make_eval(rng, orders, products, args.eval)

    (DATA_DIR / "products.json").write_text(json.dumps(products, indent=1))
    (DATA_DIR / "orders.json").write_text(json.dumps(orders, indent=1))
    (DATA_DIR / "policies.md").write_text(POLICIES_MD)
    (DATA_DIR / "eval_tickets.json").write_text(json.dumps(tickets, indent=1))
    print(f"{len(products)} products, {len(orders)} orders, {len(tickets)} eval tickets")


if __name__ == "__main__":
    main()
