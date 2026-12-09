"""Policy/fact verifier: every factual claim in a reply must be backed by the facts.

Pure code, no LLM: it extracts prices, dates, tracking numbers, order ids, order
status claims and eligibility claims from the reply text and checks each one
against the tool results for this ticket. Anything unsupported is a violation.
"""

import re
import unicodedata
from datetime import date, timedelta

from data.generate import REFUND_APPROVAL_LIMIT

MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], start=1)}
MONTHS |= {m[:3]: i for m, i in list(MONTHS.items())}
MONTHS["sept"] = 9

MONEY = re.compile(r"\$\s?(\d{1,6}(?:,\d{3})*(?:\.\d{1,2})?)")
ISO_DATE = re.compile(r"\b(20\d\d)-(\d\d)-(\d\d)\b")
MONTH_NAMES = "|".join(sorted(MONTHS, key=len, reverse=True))
TEXT_DATE = re.compile(rf"\b({MONTH_NAMES})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(20\d\d))?\b")
TEXT_DATE_DM = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({MONTH_NAMES})\.?(?:,?\s+(20\d\d))?\b")
TRACKING = re.compile(r"\b1Z\d{10}\b")
ORDER_ID = re.compile(r"\bORD-\d{4,6}\b", re.IGNORECASE)
GREETING = re.compile(r"^\W*(?:hi|hello|hey|dear)\s+(?:(?:mr|mrs|ms|miss|dr)\.?\s+)?([A-Za-z][A-Za-z'-]+)",
                      re.IGNORECASE)
GENERIC_GREETINGS = {"there", "team", "customer", "friend", "all", "and", "again"}

# Words that negate a claim within the same sentence.
NEGATION = re.compile(r"\b(not|no|cannot|unable|unfortunately|outside|past|expired|beyond)\b|n't")
# Sentences with these words state an estimate, where a policy-derived date window is fine.
ESTIMATE = re.compile(r"\b(expect\w*|estimat\w*|should|arriv\w*|between|within|around|by|approximately)\b")

NEGATIVE = ["can't be returned", "cannot be returned", "can not be returned", "not eligible",
            "isn't eligible", "is not eligible", "unable to accept", "unable to process",
            "won't be able to", "can't accept", "cannot accept", "unable to offer",
            "can't offer", "cannot offer", "not able to"]
POSITIVE_RETURN = ["can be returned", "is eligible", "eligible for a return", "eligible for return",
                   "eligible for a full refund"]
POSITIVE_DAMAGE = ["replacement or a full refund", "replacement or refund", "free replacement",
                   "replacement or a refund"]
STATUS_CLAIMS = {
    "delivered": ["was delivered", "has been delivered", "been delivered on", "delivered on"],
    "shipped": ["has shipped", "shipped on", "is on its way", "in transit"],
    "cancelled": ["was cancelled", "was canceled", "has been cancelled", "has been canceled"],
    "processing": ["still processing", "is processing", "hasn't shipped", "has not shipped",
                   "not shipped yet", "being processed"],
}


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower().replace("’", "'")
    for dash in "‐‑‒–—":
        text = text.replace(dash, "-")
    return text


def _walk(obj):
    """Yield every scalar value in nested facts."""
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _walk(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v)
    else:
        yield obj


def _span(start: str, first: int, last: int) -> set[tuple[int, int]]:
    d0 = date.fromisoformat(start)
    return {((d0 + timedelta(days=i)).month, (d0 + timedelta(days=i)).day) for i in range(first, last + 1)}


def _estimate_windows(facts: dict) -> set[tuple[int, int]]:
    """Dates the policy implies: shipping within 2 business days of ordering, delivery
    3-7 business days after shipping (calendar spans cover weekends)."""
    order, dates = facts.get("order"), set()
    if isinstance(order, dict):
        if order.get("order_date"):
            dates |= _span(order["order_date"], 0, 4)
        if order.get("shipped_date"):
            dates |= _span(order["shipped_date"], 3, 11)
    return dates


def _allowed(facts: dict) -> tuple[set, set, set, set]:
    """Exact values present in the facts."""
    money, dates, tracking, orders = {float(REFUND_APPROVAL_LIMIT)}, set(), set(), set()
    for v in _walk(facts):
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            money.add(round(float(v), 2))
        elif isinstance(v, str):
            for y, m, d in ISO_DATE.findall(v):
                dates.add((int(m), int(d)))
            tracking.update(TRACKING.findall(v))
            orders.update(o.upper() for o in ORDER_ID.findall(v))
    return money, dates, tracking, orders


def _dates_in(text: str) -> set[tuple[int, int]]:
    found = {(int(m), int(d)) for _, m, d in ISO_DATE.findall(text)}
    for mon, d, _ in TEXT_DATE.findall(text):
        found.add((MONTHS[mon], int(d)))
    for d, mon, _ in TEXT_DATE_DM.findall(text):
        found.add((MONTHS[mon], int(d)))
    return {(m, d) for m, d in found if 1 <= m <= 12 and 1 <= d <= 31}


def _has(text: str, phrases: list[str]) -> bool:
    return any(p in text for p in phrases)


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def _affirms(text: str, phrases: list[str]) -> bool:
    """Some sentence makes the positive claim without negating it."""
    return any(_has(s, phrases) and not NEGATION.search(s) for s in _sentences(text))


def _denies(text: str) -> bool:
    return any(_has(s, NEGATIVE) for s in _sentences(text))


def verify(reply: str, facts: dict) -> list[str]:
    """Return a list of violations; empty means every claim is supported."""
    if not reply:
        return []
    text = _norm(reply)
    money, dates, tracking, orders = _allowed(facts)
    problems = []

    for amount in MONEY.findall(reply):
        if round(float(amount.replace(",", "")), 2) not in money:
            problems.append(f"price ${amount} is not in the facts")
    windows = _estimate_windows(facts)
    for sentence in _sentences(text):
        # Facts ("delivered on X") must match exactly; estimates may fall in the policy window.
        ok = dates | windows if ESTIMATE.search(sentence) else dates
        for m, d in _dates_in(sentence):
            if (m, d) not in ok:
                problems.append(f"date {date(2000, m, d):%B} {d} is not supported by the facts")
    for t in TRACKING.findall(reply):
        if t not in tracking:
            problems.append(f"tracking number {t} is not in the facts")
    if m := GREETING.match(reply):
        name = m.group(1).lower()
        known = str(facts.get("customer_first_name", "")).lower()
        if name not in GENERIC_GREETINGS and name != known:
            problems.append(f"greets the customer as '{m.group(1)}', a name not in the facts")
    for o in ORDER_ID.findall(reply):
        if o.upper() not in orders and orders:
            problems.append(f"order id {o} does not match the customer's order")

    order = facts.get("order")
    if isinstance(order, dict):
        status = order.get("status")
        for claimed, phrases in STATUS_CLAIMS.items():
            if claimed == "shipped" and status == "delivered":
                # A delivered order did ship; only "still on its way" contradicts it.
                phrases = ["is on its way", "in transit"]
            if claimed != status and _affirms(text, phrases):
                problems.append(f"claims the order is {claimed}, but it is {status}")

    rc = facts.get("return_check")
    if rc:
        if rc["eligible"] and _denies(text):
            problems.append("says the item can't be returned, but it is eligible")
        if not rc["eligible"] and _affirms(text, POSITIVE_RETURN):
            problems.append(f"says the item can be returned, but it is not ({rc['reason']})")
    dc = facts.get("damage_check")
    if dc:
        if not dc["valid"] and _affirms(text, POSITIVE_DAMAGE):
            problems.append(f"offers a replacement/refund, but the claim is not valid ({dc['reason']})")
        if dc["valid"] and _denies(text):
            problems.append("refuses the damage claim, but it is valid")
    return problems
