"""A fake judge with known biases, so every metric can be checked against a known answer."""

from __future__ import annotations

import math
import random
from fractions import Fraction

from .data import ORDERS, Judgment


class MockJudge:
    """Decides each call by the first rule that fires:

    1. with prob `position_bias`, pick whichever response was shown first;
    2. else, if lengths differ, with prob `length_bias` pick the longer one;
    3. else, with prob `tie_rate`, say "tie";
    4. else, with prob `noise`, pick A or B uniformly at random;
    5. else, return the human label.
    """

    def __init__(self, position_bias=0.0, length_bias=0.0, noise=0.0, tie_rate=0.0, seed=0):
        for name, p in [
            ("position_bias", position_bias),
            ("length_bias", length_bias),
            ("noise", noise),
            ("tie_rate", tie_rate),
        ]:
            if not 0.0 <= p <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        self.position_bias, self.length_bias, self.noise = position_bias, length_bias, noise
        self.tie_rate = tie_rate
        self.rng = random.Random(seed)

    def judge(self, human: str, order: str, len_a: int, len_b: int) -> str:
        r = self.rng.random
        if r() < self.position_bias:
            return order[0]
        if len_a != len_b and r() < self.length_bias:
            return "A" if len_a > len_b else "B"
        # only draw when on, so tie-free judges keep their exact random stream
        if self.tie_rate and r() < self.tie_rate:
            return "tie"
        if r() < self.noise:
            return self.rng.choice("AB")
        return human


def simulate(judge: MockJudge, n_items=400, runs=3, seed=0, share_a=0.5) -> list[Judgment]:
    """Every item judged in both orders on every run. Human labels are A for exactly
    `share_a` of items, spread evenly (0.5 alternates A, B, A, ...); lengths are
    drawn independently of the label."""
    if not 0.0 <= share_a <= 1.0:
        raise ValueError("share_a must be in [0, 1]")
    share = Fraction(share_a).limit_denominator(10_000)  # exact, no float drift
    rng = random.Random(seed)
    rows = []
    for i in range(n_items):
        human = "A" if math.ceil((i + 1) * share) > math.ceil(i * share) else "B"
        len_a, len_b = rng.randint(50, 1000), rng.randint(50, 1000)
        for run in range(runs):
            for order in ORDERS:
                verdict = judge.judge(human, order, len_a, len_b)
                rows.append(Judgment(f"q{i}", run, order, verdict, human, len_a, len_b))
    return rows
