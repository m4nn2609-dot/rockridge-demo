"""Contextual-bandit router: learns the cheapest way to answer each kind of ticket.

Arms (how to produce the reply):
    template  - fill an approved template with tool facts (0 tokens)
    small     - gpt-oss-20b writes it
    large     - gpt-oss-120b writes it

Context: (intent, outcome). Hard guardrails (angry customer, refund above the
limit, unknown request) send a ticket to a human *before* the router is asked:
safety is never something the bandit can trade away for cost.

Learning: Thompson sampling with a Beta(successes, failures) posterior per
(context, arm). Reward is 1 if the reply was correct (verifier pass + reviewer
approval), 0 otherwise. Among arms, the cheapest one whose sampled success
probability clears TARGET is chosen, so the router spends tokens only where
cheap arms have been seen to fail. The learner updates posteriors between rounds.
"""

import json
import random
from pathlib import Path

ARMS = ["template", "small", "large"]
COST = {"template": 0.0, "small": 1.0, "large": 3.0}  # relative cost, cheapest first
TARGET = 0.9  # required (sampled) success probability
STATE_PATH = Path(__file__).resolve().parent.parent / "data" / "router_state.json"


class Router:
    def __init__(self, path: Path = STATE_PATH, seed: int = 0):
        self.path = path
        self.rng = random.Random(seed)
        self.posteriors: dict[str, dict[str, list[float]]] = (
            json.loads(path.read_text()) if path.exists() else {})

    @staticmethod
    def context(intent: str, outcome: str) -> str:
        return f"{intent}|{outcome}"

    @staticmethod
    def prior(arm: str) -> list[float]:
        # An untried arm is uncertain (Beta(1,1)); the large model starts optimistic.
        return [2.0, 1.0] if arm == "large" else [1.0, 1.0]

    def _beta(self, ctx: str, arm: str) -> list[float]:
        return self.posteriors.setdefault(ctx, {}).setdefault(arm, self.prior(arm))

    def choose(self, ctx: str, available: list[str]) -> tuple[str, dict[str, float]]:
        samples = {arm: self.rng.betavariate(*self._beta(ctx, arm)) for arm in available}
        for arm in sorted(available, key=COST.get):
            if samples[arm] >= TARGET:
                return arm, samples
        return max(available, key=samples.get), samples  # nothing clears the bar: best guess

    def update(self, ctx: str, arm: str, success: bool) -> None:
        a, b = self._beta(ctx, arm)
        self.posteriors[ctx][arm] = [a + success, b + (not success)]

    def save(self) -> None:
        self.path.write_text(json.dumps(self.posteriors, indent=1))

    def summary(self) -> dict[str, dict[str, str]]:
        return {ctx: {arm: f"{a / (a + b):.2f} (n={int(a + b - sum(self.prior(arm)))})"
                      for arm, (a, b) in arms.items()}
                for ctx, arms in sorted(self.posteriors.items())}
