"""Deterministic store tools. Facts come from here, never from the LLM."""

import json
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

from data.generate import (
    DAMAGE_REPORT_DAYS,
    FINAL_SALE_CATEGORIES,
    REFUND_APPROVAL_LIMIT,
    RETURN_WINDOW_DAYS,
    TODAY,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@lru_cache
def _orders() -> dict[str, dict]:
    return {o["order_id"]: o for o in json.loads((DATA_DIR / "orders.json").read_text())}


@lru_cache
def _products() -> list[dict]:
    return json.loads((DATA_DIR / "products.json").read_text())


@lru_cache
def policies() -> str:
    return (DATA_DIR / "policies.md").read_text()


def look_up_order(order_id: str | None) -> dict | None:
    if not order_id:
        return None
    return _orders().get(order_id.strip().upper())


def _find_item(order: dict, item_hint: str | None) -> dict:
    """Pick the order line the customer means; default to the first one."""
    if item_hint:
        hint = item_hint.lower()
        for item in order["items"]:
            if hint in item["name"].lower() or item["name"].split(" - ")[0].lower() in hint:
                return item
    return order["items"][0]


def check_return(order: dict, item_hint: str | None) -> dict:
    item = _find_item(order, item_hint)
    result = {"item": item["name"], "price": item["price"]}
    if order["status"] != "delivered":
        return result | {"eligible": False, "reason": f"order is {order['status']}, not delivered yet"}
    if item["category"] in FINAL_SALE_CATEGORIES:
        return result | {"eligible": False, "reason": "Clearance items are final sale"}
    delivered = date.fromisoformat(order["delivered_date"])
    days = (TODAY - delivered).days
    if days > RETURN_WINDOW_DAYS:
        return result | {"eligible": False,
                         "reason": f"delivered {days} days ago, past the {RETURN_WINDOW_DAYS}-day window"}
    return_by = delivered + timedelta(days=RETURN_WINDOW_DAYS)
    return result | {"eligible": True, "reason": f"delivered {days} days ago, within the window",
                     "return_by": return_by.isoformat()}


def check_damage_claim(order: dict, item_hint: str | None) -> dict:
    item = _find_item(order, item_hint)
    result = {"item": item["name"], "price": item["price"]}
    if order["status"] != "delivered":
        return result | {"valid": False, "needs_approval": False,
                         "reason": f"order is {order['status']}, not delivered yet"}
    days = (TODAY - date.fromisoformat(order["delivered_date"])).days
    if days > DAMAGE_REPORT_DAYS:
        return result | {"valid": False, "needs_approval": False,
                         "reason": f"delivered {days} days ago, damage must be reported within "
                                   f"{DAMAGE_REPORT_DAYS} days"}
    return result | {"valid": True, "needs_approval": item["price"] > REFUND_APPROVAL_LIMIT,
                     "reason": "reported within the window; customer can choose replacement or refund"}


def search_products(query: str | None, limit: int = 3) -> list[dict]:
    """Naive keyword match; swapped for vector search in a later round."""
    if not query:
        return []
    words = [w for w in query.lower().replace("-", " ").split() if len(w) > 2]
    scored = []
    for p in _products():
        name = p["name"].lower().replace("-", " ")
        score = sum(w in name for w in words)
        if score:
            scored.append((score, p))
    scored.sort(key=lambda sp: -sp[0])
    return [p for _, p in scored[:limit]]
