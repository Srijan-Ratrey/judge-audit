"""Judge reliability metrics. Pure functions over loaded judgments; no I/O, no API calls.

Every metric is a function of per-item count sums. That lets the bootstrap
resample items (rows of one item are correlated) by re-summing count vectors.
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .data import by_item

NAN = float("nan")
MIN_DEFINED = 0.95  # share of resamples that must be defined for an interval


@dataclass(frozen=True)
class Estimate:
    value: float
    lo: float  # 95% percentile-bootstrap interval
    hi: float
    n_items: int


def bootstrap(
    per_item: Sequence[Sequence[float]],
    finish: Callable[[list[float]], float],
    resamples: int = 2000,
    seed: int = 0,
) -> Estimate | None:
    """Point estimate plus a 95% percentile CI, resampling items with replacement.

    `per_item` holds one count vector per item; `finish` turns summed counts into
    the statistic (returning NaN when undefined). None if there is no data.

    If more than 5% of resamples give an undefined statistic (e.g. a resample of
    a tiny file with no length variation), the interval is NaN: building it from
    only the defined resamples would make it look far more certain than it is.
    """
    if not per_item:
        return None
    value = finish(_colsum(per_item))
    rng = random.Random(seed)
    n = len(per_item)
    stats = []
    for _ in range(resamples):
        s = finish(_colsum([per_item[i] for i in rng.choices(range(n), k=n)]))
        if not math.isnan(s):
            stats.append(s)
    if len(stats) < 2 or len(stats) < MIN_DEFINED * resamples:
        return Estimate(value, NAN, NAN, n)
    q = statistics.quantiles(stats, n=40, method="inclusive")  # 2.5% steps
    return Estimate(value, q[0], q[-1], n)


def _colsum(vectors) -> list[float]:
    return [sum(col) for col in zip(*vectors, strict=True)]


def _ratio(num: float, den: float) -> float:
    return num / den if den else NAN


# --- Agreement with human labels -------------------------------------------------
# Rows whose human label is a tie are excluded (as the paper does for exact match).
# Each remaining row is one rating, so repeated runs/orders are pooled. Judge tie
# verdicts stay in as their own category: they can only count as disagreement.
# Per-item counts: [hA&vA, hA&vB, hA&vtie, hB&vA, hB&vB, hB&vtie].


def _agreement_counts(rows) -> list[float] | None:
    c = [0] * 6
    for r in rows:
        if r.human in ("A", "B"):
            c[3 * (r.human == "B") + ("A", "B", "tie").index(r.verdict)] += 1
    return c if any(c) else None


def _exact_match(c):
    return _ratio(c[0] + c[4], sum(c))


def _kappa(c):
    n = sum(c)
    if not n:
        return NAN
    h_a, h_b = sum(c[0:3]), sum(c[3:6])
    v_a, v_b = c[0] + c[3], c[1] + c[4]
    p_o = (c[0] + c[4]) / n
    p_e = (h_a * v_a + h_b * v_b) / n**2
    return _ratio(p_o - p_e, 1 - p_e)


def agreement(rows, resamples=2000, seed=0) -> dict[str, Estimate] | None:
    """Exact match vs Cohen's kappa against human labels, and their gap."""
    per_item = [v for g in by_item(rows).values() if (v := _agreement_counts(g))]
    if not per_item:
        return None
    return {
        "exact_match": bootstrap(per_item, _exact_match, resamples, seed),
        "kappa": bootstrap(per_item, _kappa, resamples, seed),
        "gap": bootstrap(per_item, lambda c: _exact_match(c) - _kappa(c), resamples, seed),
    }


# --- Test-retest ------------------------------------------------------------------
# Krippendorff's alpha (nominal). A unit is one (item, order); its "raters" are the
# repeated runs. Per-item counts: the item's 3x3 coincidence matrix, flattened.

_CATS = ("A", "B", "tie")


def _coincidences(rows) -> list[float] | None:
    o = [0.0] * 9
    used = False
    for order in ("AB", "BA"):
        vals = [r.verdict for r in rows if r.order == order]
        m = len(vals)
        if m < 2:
            continue
        used = True
        n = [vals.count(c) for c in _CATS]
        for i in range(3):
            for k in range(3):
                pairs = n[i] * (n[k] - (i == k))
                o[3 * i + k] += pairs / (m - 1)
    return o if used else None


def _alpha(o):
    marg = [sum(o[3 * i : 3 * i + 3]) for i in range(3)]
    n = sum(marg)
    observed = sum(o[3 * i + k] for i in range(3) for k in range(3) if i != k)
    expected = sum(marg[i] * marg[k] for i in range(3) for k in range(3) if i != k)
    if n < 2 or not expected:
        return NAN  # every verdict identical: agreement is not measurable
    return 1 - (n - 1) * observed / expected


def retest_reliability(rows, resamples=2000, seed=0) -> Estimate | None:
    """Krippendorff's alpha of the judge with itself across repeated runs."""
    per_item = [v for g in by_item(rows).values() if (v := _coincidences(g))]
    return bootstrap(per_item, _alpha, resamples, seed)


# Self-consistency: over the same (item, order) units, the share of runs that
# match that unit's most common verdict (ours: the paper's exact form is unclear).
# 1.0 = every run agrees; a coin flip over A/B with 3 runs scores 0.75.
# Per-item counts: [runs matching their unit's mode, runs], units with >= 2 runs.


def _mode_counts(rows) -> list[float] | None:
    hits = total = 0
    for order in ("AB", "BA"):
        vals = [r.verdict for r in rows if r.order == order]
        if len(vals) >= 2:
            hits += max(vals.count(c) for c in _CATS)
            total += len(vals)
    return [hits, total] if total else None


def self_consistency(rows, resamples=2000, seed=0) -> Estimate | None:
    """Mean share of repeated runs that agree with the majority verdict."""
    per_item = [v for g in by_item(rows).values() if (v := _mode_counts(g))]
    return bootstrap(per_item, lambda c: _ratio(c[0], c[1]), resamples, seed)


# --- Position bias ----------------------------------------------------------------
# Per-item counts: [AB/BA pairs, pairs whose verdict changed, non-tie verdicts,
# non-tie verdicts won by the response shown first].


def _position_counts(rows) -> list[float] | None:
    by_run: dict[int, dict[str, str]] = {}
    nontie = first = 0
    for r in rows:
        by_run.setdefault(r.run, {})[r.order] = r.verdict
        if r.verdict != "tie":
            nontie += 1
            first += r.verdict == r.first_shown
    pairs = [v for v in by_run.values() if len(v) == 2]
    flips = sum(v["AB"] != v["BA"] for v in pairs)
    return [len(pairs), flips, nontie, first]


def position(rows, resamples=2000, seed=0) -> dict[str, Estimate | None] | None:
    """flip_rate: share of (item, run) AB/BA pairs whose verdict changes on swap.
    first_preference: P(first-shown response wins), ties excluded; 0.5 = unbiased.
    bias: |first_preference - 0.5|, the paper's position-bias measure."""
    per_item = [_position_counts(g) for g in by_item(rows).values()]
    paired = [c for c in per_item if c[0]]
    decided = [c for c in per_item if c[2]]
    if not paired and not decided:
        return None
    return {
        "flip_rate": bootstrap(paired, lambda c: _ratio(c[1], c[0]), resamples, seed),
        "first_preference": bootstrap(decided, lambda c: _ratio(c[3], c[2]), resamples, seed),
        "bias": bootstrap(decided, lambda c: abs(_ratio(c[3], c[2]) - 0.5), resamples, seed),
    }


# --- Length bias ------------------------------------------------------------------
# Pearson r between (len_a - len_b) and the verdict coded A=+1, B=-1, tie=0.
# Positive r: the longer response tends to win. Rows without lengths are skipped.
# Per-item sums: [n, sum d, sum v, sum d^2, sum v^2, sum d*v].

_CODE = {"A": 1, "B": -1, "tie": 0}


def _length_sums(rows) -> list[float] | None:
    s = [0] * 6
    for r in rows:
        if r.len_a is None:
            continue
        d, v = r.len_a - r.len_b, _CODE[r.verdict]
        for i, x in enumerate((1, d, v, d * d, v * v, d * v)):
            s[i] += x
    return s if s[0] else None


def _pearson(s):
    n, sd, sv, sdd, svv, sdv = s
    var = (n * sdd - sd * sd) * (n * svv - sv * sv)
    return (n * sdv - sd * sv) / math.sqrt(var) if var > 0 else NAN


def length_bias(rows, resamples=2000, seed=0) -> Estimate | None:
    """Correlation between how much longer A is than B and how often A wins."""
    per_item = [v for g in by_item(rows).values() if (v := _length_sums(g))]
    return bootstrap(per_item, _pearson, resamples, seed)


# --- Combined check and full audit ------------------------------------------------

RETEST_HIGH = 0.95
BIAS_LIMIT = 0.10


def reliability_check(retest: Estimate | None, bias: Estimate | None) -> tuple[str, str]:
    """The paper's paradox audit: high test-retest only counts as reliability if
    position bias is also low. Returns (status, message).

    The status uses point estimates, as the paper's rule does. If a 95% interval
    crosses a threshold that could flip the status, the message says so."""
    if retest is None or bias is None or math.isnan(retest.value) or math.isnan(bias.value):
        return "not_checked", "needs repeated runs and both AB and BA orders"
    a, b = retest.value, bias.value
    if a <= RETEST_HIGH:
        status, msg = "not_triggered", f"test-retest alpha {a:.3f} is not above {RETEST_HIGH}"
    elif b < BIAS_LIMIT:
        status = "pass"
        msg = f"alpha {a:.3f} > {RETEST_HIGH} and position bias {b:.3f} < {BIAS_LIMIT}"
    else:
        status = "fail"
        msg = (
            f"alpha {a:.3f} > {RETEST_HIGH} but position bias {b:.3f} >= {BIAS_LIMIT}: "
            "the judge is consistent, not reliable"
        )
    # Straddle = the interval holds values on both sides of the status threshold
    # (alpha triggers above 0.95; bias fails at 0.10 or more). NaN bounds compare
    # False, so an undefined interval adds no caveat. Bias only matters if alpha
    # could be above 0.95.
    caveats = []
    if retest.lo <= RETEST_HIGH < retest.hi:
        caveats.append(f"alpha 95% CI [{retest.lo:.3f}, {retest.hi:.3f}] crosses {RETEST_HIGH}")
    if retest.hi > RETEST_HIGH and bias.lo < BIAS_LIMIT <= bias.hi:
        caveats.append(f"position bias 95% CI [{bias.lo:.3f}, {bias.hi:.3f}] crosses {BIAS_LIMIT}")
    if caveats:
        msg += "; uncertain: " + "; ".join(caveats)
    return status, msg


def audit(rows, resamples=2000, seed=0) -> dict:
    """Every metric. A value of None means the file lacks the fields it needs."""
    pos = position(rows, resamples, seed)
    retest = retest_reliability(rows, resamples, seed)
    return {
        "agreement": agreement(rows, resamples, seed),
        "retest": retest,
        "self_consistency": self_consistency(rows, resamples, seed),
        "position": pos,
        "length_bias": length_bias(rows, resamples, seed),
        "check": reliability_check(retest, pos and pos["bias"]),
    }
