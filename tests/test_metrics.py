"""Each metric against a known answer: hand-computed cases and MockJudge closed forms."""

import itertools
import math
import statistics

import pytest

from judge_audit.data import Judgment
from judge_audit.metrics import (
    agreement,
    audit,
    length_bias,
    position,
    retest_reliability,
    self_consistency,
)
from judge_audit.mock import MockJudge, simulate

R = 300  # bootstrap resamples in tests; enough for a stable interval


def rows_from(pairs):
    """(human, verdict) pairs -> one AB row per item."""
    return [Judgment(f"q{i}", 0, "AB", v, h) for i, (h, v) in enumerate(pairs)]


def assert_recovers(est, truth, tol):
    """Point estimate near the truth, inside its own interval. Whether the interval
    covers the truth is checked across seeds in test_ci_coverage."""
    assert est.value == pytest.approx(truth, abs=tol)
    assert est.lo <= est.value <= est.hi


# --- agreement / kappa ---


def test_kappa_hand_computed():
    a = agreement(rows_from([("A", "A"), ("A", "B"), ("B", "B"), ("B", "B")]), resamples=R)
    # p_o = 3/4, p_e = (2*1 + 2*3)/16 = 1/2, kappa = (3/4 - 1/2)/(1/2)
    assert a["exact_match"].value == pytest.approx(0.75)
    assert a["kappa"].value == pytest.approx(0.5)
    assert a["gap"].value == pytest.approx(0.25)


def test_always_A_judge_has_chance_agreement_and_zero_kappa():
    a = agreement(rows_from([("A", "A"), ("B", "A")] * 50), resamples=R)
    assert a["exact_match"].value == pytest.approx(0.5)
    assert a["kappa"].value == pytest.approx(0.0)


def test_human_ties_excluded_judge_ties_count_as_misses():
    a = agreement(rows_from([("tie", "A"), ("A", "A"), ("B", "tie")]), resamples=R)
    assert a["exact_match"].n_items == 2
    assert a["exact_match"].value == pytest.approx(0.5)


def test_agreement_none_without_human_labels():
    assert agreement([Judgment("q1", 0, "AB", "A")]) is None


@pytest.mark.parametrize("noise", [0.0, 0.2, 0.5])
def test_kappa_recovers_mock_noise(noise):
    rows = simulate(MockJudge(noise=noise, seed=1), n_items=400, runs=3)
    a = agreement(rows, resamples=R)
    # balanced binary labels: agreement = 1 - n/2, chance = 1/2, kappa = 1 - n
    if noise == 0:
        assert a["kappa"].value == pytest.approx(1.0)
        return
    assert_recovers(a["exact_match"], 1 - noise / 2, 0.04)
    assert_recovers(a["kappa"], 1 - noise, 0.06)
    assert_recovers(a["gap"], noise / 2, 0.04)


def kappa_truth(share_a, noise):
    """Closed form for MockJudge(noise) under human label share `share_a`.
    The judge keeps the human label w.p. q = 1 - noise/2, else flips it."""
    q = 1 - noise / 2
    judge_a = share_a * q + (1 - share_a) * (1 - q)
    p_e = share_a * judge_a + (1 - share_a) * (1 - judge_a)
    kappa = (q - p_e) / (1 - p_e)
    return q, kappa, q - kappa


def test_simulate_label_share_is_exact():
    humans = [r.human for r in simulate(MockJudge(), n_items=10, runs=1) if r.order == "AB"]
    assert humans == list("ABABABABAB")  # default keeps the original alternation
    skewed = [r.human for r in simulate(MockJudge(), 10, 1, share_a=0.8) if r.order == "AB"]
    assert skewed.count("A") == 8
    with pytest.raises(ValueError):
        simulate(MockJudge(), share_a=1.2)


@pytest.mark.parametrize("share_a", [0.7, 0.9])
def test_kappa_recovers_mock_noise_under_label_skew(share_a):
    rows = simulate(MockJudge(noise=0.4, seed=6), n_items=400, runs=3, share_a=share_a)
    a = agreement(rows, resamples=R)
    em, kappa, gap = kappa_truth(share_a, 0.4)
    assert_recovers(a["exact_match"], em, 0.04)
    assert_recovers(a["kappa"], kappa, 0.07)
    assert_recovers(a["gap"], gap, 0.07)


def test_gap_widens_with_label_skew_for_a_fixed_error_judge():
    """gap = p_e * (1 - p_o) / (1 - p_e): with the error rate held fixed, skewed
    labels raise chance agreement p_e and so widen the gap. A gap that shrinks on
    skewed benchmarks therefore has to come from something else, such as higher
    judge accuracy there."""
    gaps = []
    for share_a in (0.5, 0.7, 0.9):
        rows = simulate(MockJudge(noise=0.4, seed=7), n_items=400, runs=3, share_a=share_a)
        gaps.append(agreement(rows, resamples=R)["gap"].value)
    assert gaps[0] < gaps[1] < gaps[2]
    # and at fixed balance, a more accurate judge has a smaller gap
    accurate = simulate(MockJudge(noise=0.1, seed=7), n_items=400, runs=3)
    assert agreement(accurate, resamples=R)["gap"].value < gaps[0]


# --- test-retest ---


def runs_from(units):
    """List of per-item verdict lists across runs, all in AB order."""
    return [
        Judgment(f"q{i}", run, "AB", v) for i, vs in enumerate(units) for run, v in enumerate(vs)
    ]


def test_alpha_hand_computed():
    assert retest_reliability(runs_from([["A", "A"], ["B", "B"]]), resamples=R).value == 1.0
    # o_AB = o_BA = 2, n_A = n_B = 2, n = 4: alpha = 1 - 3 * 4 / 8
    assert retest_reliability(runs_from([["A", "B"], ["A", "B"]]), resamples=R).value == -0.5


def test_alpha_undefined_when_every_verdict_identical():
    assert math.isnan(retest_reliability(runs_from([["A", "A"]] * 5), resamples=R).value)


def test_alpha_none_with_single_run():
    assert retest_reliability(runs_from([["A"], ["B"]])) is None


@pytest.mark.parametrize("noise", [0.1, 0.3])
def test_alpha_recovers_mock_noise(noise):
    rows = simulate(MockJudge(noise=noise, seed=2), n_items=400, runs=5)
    # two runs disagree w.p. n(1 - n/2); expected disagreement 1/2 -> alpha = (1 - n)^2
    assert_recovers(retest_reliability(rows, resamples=R), (1 - noise) ** 2, 0.05)


# --- self-consistency ---


def test_self_consistency_hand_computed():
    # units: AAA (3/3), AAB (2/3), AB (1/2): (3 + 2 + 1) / (3 + 3 + 2)
    rows = runs_from([["A", "A", "A"], ["A", "A", "B"], ["A", "B"]])
    assert self_consistency(rows, resamples=R).value == pytest.approx(6 / 8)


def test_self_consistency_counts_ties_and_skips_single_runs():
    rows = runs_from([["tie", "tie", "A"], ["B"]])
    est = self_consistency(rows, resamples=R)
    assert est.value == pytest.approx(2 / 3) and est.n_items == 1
    assert self_consistency(runs_from([["A"], ["B"]])) is None


def mode_share_truth_3_runs(noise):
    """3 runs, each keeping the human label w.p. q = 1 - noise/2: the majority
    covers all 3 runs w.p. q^3 + (1-q)^3, else 2 of them."""
    q = 1 - noise / 2
    unanimous = q**3 + (1 - q) ** 3
    return unanimous + (1 - unanimous) * 2 / 3


@pytest.mark.parametrize("noise", [0.0, 0.4, 1.0])
def test_self_consistency_recovers_mock_noise(noise):
    rows = simulate(MockJudge(noise=noise, seed=8), n_items=400, runs=3)
    assert_recovers(self_consistency(rows, resamples=R), mode_share_truth_3_runs(noise), 0.03)


def test_self_consistency_is_blind_to_deterministic_position_bias():
    """The paradox in miniature: a judge that always picks the first slot is
    perfectly self-consistent."""
    rows = simulate(MockJudge(position_bias=1.0), n_items=50, runs=3)
    assert self_consistency(rows, resamples=R).value == 1.0


# --- position bias ---


def test_position_hand_computed():
    rows = [
        Judgment("q1", 0, "AB", "A"),  # first shown wins
        Judgment("q1", 0, "BA", "A"),  # second shown wins; no flip
        Judgment("q2", 0, "AB", "A"),  # first wins
        Judgment("q2", 0, "BA", "B"),  # first wins; flip
        Judgment("q3", 0, "AB", "tie"),  # unpaired, tie: counts toward nothing
    ]
    p = position(rows, resamples=R)
    assert p["flip_rate"].value == 0.5 and p["flip_rate"].n_items == 2
    assert p["first_preference"].value == 0.75
    assert p["bias"].value == 0.25


def test_position_unpaired_rows_give_no_flip_rate():
    p = position([Judgment("q1", 0, "AB", "A"), Judgment("q1", 1, "BA", "A")], resamples=R)
    assert p["flip_rate"] is None
    assert p["first_preference"].value == 0.5


def test_unbiased_mock_has_no_position_effect():
    p = position(simulate(MockJudge(seed=3), n_items=200, runs=1), resamples=R)
    assert p["flip_rate"].value == 0 and p["first_preference"].value == 0.5


@pytest.mark.parametrize("bias", [0.1, 0.4])
def test_position_recovers_mock_bias(bias):
    rows = simulate(MockJudge(position_bias=bias, seed=4), n_items=400, runs=3)
    p = position(rows, resamples=R)
    # AB and BA disagree exactly when the bias fires in the order whose first slot
    # is not the human winner: flip = b. P(first wins) = b + (1 - b)/2.
    assert_recovers(p["flip_rate"], bias, 0.04)
    assert_recovers(p["first_preference"], 0.5 + bias / 2, 0.03)
    assert_recovers(p["bias"], bias / 2, 0.03)


# --- length bias ---


def lengths_from(triples):
    """(len_a, len_b, verdict) -> one AB row per item."""
    return [Judgment(f"q{i}", 0, "AB", v, None, a, b) for i, (a, b, v) in enumerate(triples)]


def test_length_hand_computed():
    perfect = lengths_from([(20, 10, "A"), (10, 20, "B")])
    assert length_bias(perfect, resamples=R).value == pytest.approx(1.0)
    none = lengths_from([(20, 10, "A"), (10, 20, "A"), (15, 10, "B"), (10, 15, "B")])
    assert length_bias(none, resamples=R).value == pytest.approx(0.0)


def test_length_skips_rows_without_lengths_and_handles_no_variance():
    assert length_bias([Judgment("q1", 0, "AB", "A")]) is None
    flat = lengths_from([(10, 10, "A"), (10, 10, "B")])
    assert math.isnan(length_bias(flat, resamples=R).value)


@pytest.mark.parametrize("bias", [0.0, 0.3, 0.6])
def test_length_recovers_mock_bias(bias):
    rows = simulate(MockJudge(length_bias=bias, seed=5), n_items=400, runs=3)
    # v = sign(d) w.p. q, else independent of d with mean 0 and variance 1:
    # cov(d, v) = q * E|d|, var(v) = 1, so r = q * E|d| / sd(d).
    d = [r.len_a - r.len_b for r in rows]
    truth = bias * statistics.fmean(map(abs, d)) / statistics.pstdev(d)
    assert_recovers(length_bias(rows, resamples=R), truth, 0.04)


def test_length_codes_judge_ties_as_zero():
    rows = lengths_from([(20, 10, "A"), (10, 20, "B"), (30, 10, "tie"), (10, 30, "tie")])
    # d = 10, -10, 20, -20; v = 1, -1, 0, 0: r = 4*20 / sqrt(4*1000 * 4*2) = 1/sqrt(5)
    assert length_bias(rows, resamples=R).value == pytest.approx(1 / math.sqrt(5))


# --- ties and mixed biases: an exact oracle for MockJudge ---
# With several knobs on, closed forms get unwieldy. Instead, list every kind of
# judge call (human label x longer response x order, all equally likely in
# `simulate`), take the exact verdict distribution MockJudge gives each, and
# derive every metric's population value from those. test_oracle_matches_hand_
# closed_forms checks the oracle against the hand-derived formulas first.

CATS = ("A", "B", "tie")
CODE = {"A": 1, "B": -1, "tie": 0}
UNITS = [(h, longer, o) for h in "AB" for longer in "AB" for o in ("AB", "BA")]
RT6_3 = math.sqrt(6) / 3  # E|d| / sd(d) for d = difference of two iid uniforms


def call_dist(knobs, human, longer, order):
    """P(verdict) for one MockJudge call, following its rule order exactly."""
    p, q, t, n = (knobs.get(k, 0.0) for k in ("position_bias", "length_bias", "tie_rate", "noise"))
    d = dict.fromkeys(CATS, 0.0)
    d[order[0]] += p
    rest = 1 - p
    d[longer] += rest * q
    rest *= 1 - q
    d["tie"] += rest * t
    rest *= 1 - t
    d["A"] += rest * n / 2
    d["B"] += rest * n / 2
    d[human] += rest * (1 - n)
    return d


def truths(knobs):
    P = {u: call_dist(knobs, *u) for u in UNITS}

    def mean(f):
        return statistics.fmean(f(u) for u in UNITS)

    marg = {c: mean(lambda u, c=c: P[u][c]) for c in CATS}
    em = mean(lambda u: P[u][u[0]])
    p_e = 0.5 * marg["A"] + 0.5 * marg["B"]  # human labels are exactly balanced
    kappa = (em - p_e) / (1 - p_e)
    flip = statistics.fmean(
        1 - sum(P[(h, lg, "AB")][c] * P[(h, lg, "BA")][c] for c in CATS)
        for h in "AB"
        for lg in "AB"
    )
    pref = mean(lambda u: P[u][u[2][0]]) / mean(lambda u: 1 - P[u]["tie"])
    d_o = mean(lambda u: 1 - sum(P[u][c] ** 2 for c in CATS))
    d_e = 1 - sum(x**2 for x in marg.values())
    mode3 = mean(
        lambda u: sum(
            math.prod(P[u][c] for c in trip) * max(trip.count(c) for c in CATS) / 3
            for trip in itertools.product(CATS, repeat=3)
        )
    )
    ev = {
        lg: statistics.fmean(sum(P[u][c] * CODE[c] for c in CATS) for u in UNITS if u[1] == lg)
        for lg in "AB"
    }
    var_v = mean(lambda u: 1 - P[u]["tie"]) - mean(lambda u: P[u]["A"] - P[u]["B"]) ** 2
    return {
        "exact_match": em,
        "kappa": kappa,
        "gap": em - kappa,
        "flip_rate": flip,
        "first_preference": pref,
        "bias": abs(pref - 0.5),
        "alpha": 1 - d_o / d_e,
        "self_consistency": mode3,  # for 3 runs
        "length_r": RT6_3 * (ev["A"] - ev["B"]) / 2 / math.sqrt(var_v),
    }


def measured(rows):
    a, pos = agreement(rows, resamples=R), position(rows, resamples=R)
    return {
        **a,
        **pos,
        "alpha": retest_reliability(rows, resamples=R),
        "self_consistency": self_consistency(rows, resamples=R),
        "length_r": length_bias(rows, resamples=R),
    }


def test_oracle_matches_hand_closed_forms():
    approx = pytest.approx
    t = truths({"noise": 0.4})
    assert t["kappa"] == approx(0.6) and t["alpha"] == approx(0.36)
    assert t["self_consistency"] == approx(mode_share_truth_3_runs(0.4))
    t = truths({"position_bias": 0.3})
    assert t["flip_rate"] == approx(0.3) and t["first_preference"] == approx(0.65)
    assert truths({"length_bias": 0.4})["length_r"] == approx(0.4 * RT6_3)
    # ties only: kappa = (1-t)/(1+t), flips = 2t(1-t), ties drop out of preference
    tr = 0.3
    t = truths({"tie_rate": tr})
    assert t["exact_match"] == approx(1 - tr)
    assert t["kappa"] == approx((1 - tr) / (1 + tr))
    assert t["flip_rate"] == approx(2 * tr * (1 - tr))
    assert t["first_preference"] == approx(0.5)
    assert t["alpha"] == approx(1 - 2 * tr * (1 - tr) / (1 - (1 - tr) ** 2 / 2 - tr**2))
    # all three non-tie knobs: each keeps the human signal independently
    p, q, n = 0.2, 0.3, 0.2
    t = truths({"position_bias": p, "length_bias": q, "noise": n})
    assert t["kappa"] == approx((1 - p) * (1 - q) * (1 - n))
    assert t["first_preference"] == approx(0.5 + p / 2)
    assert t["length_r"] == approx((1 - p) * q * RT6_3)
    # ties with position bias: ties are excluded from the preference denominator
    p, tr = 0.3, 0.2
    pref = (p + (1 - p) * (1 - tr) / 2) / (p + (1 - p) * (1 - tr))
    assert truths({"position_bias": p, "tie_rate": tr})["first_preference"] == approx(pref)
    # ties with length bias: ties shrink var(v), raising r
    q, tr = 0.4, 0.3
    r = q * RT6_3 / math.sqrt(1 - tr * (1 - q))
    assert truths({"length_bias": q, "tie_rate": tr})["length_r"] == approx(r)


MIXES = [
    {"tie_rate": 0.3},
    {"tie_rate": 0.2, "position_bias": 0.3},
    {"tie_rate": 0.3, "length_bias": 0.4, "noise": 0.2},
    {"position_bias": 0.2, "length_bias": 0.3, "noise": 0.2},
    {"position_bias": 0.15, "length_bias": 0.25, "tie_rate": 0.15, "noise": 0.2},
]


@pytest.mark.parametrize("knobs", MIXES, ids=lambda k: "+".join(k))
def test_every_metric_recovers_ties_and_mixed_biases(knobs):
    got = measured(simulate(MockJudge(**knobs, seed=9), n_items=400, runs=3, seed=19))
    for name, truth in truths(knobs).items():
        est = got[name]
        assert est.value == pytest.approx(truth, abs=0.05), f"{name}: {est.value} vs {truth}"
        assert est.lo <= est.value <= est.hi


# --- bootstrap interval calibration, every metric ---
# Each case: MockJudge settings, a function picking one Estimate, and the true value.
# For each of 200 seeds we draw a fresh dataset and bootstrap it. A calibrated 95%
# interval contains the truth in ~95% of seeds, and its mean width matches the real
# spread of the estimate across datasets (2 * 1.96 * sd). With 200 seeds the
# coverage rate has SE ~1.5% and the width/spread ratio SE ~5%, so the bounds below
# sit ~3 SE from nominal. (At 40 seeds the ratio swung 0.75-1.02 by seed block
# alone: too noisy to test anything.)

SEEDS = range(200)

COVERAGE_CASES = {
    "exact_match": ({"noise": 0.4}, lambda r, s: agreement(r, 200, s)["exact_match"], 0.8),
    "kappa": ({"noise": 0.4}, lambda r, s: agreement(r, 200, s)["kappa"], 0.6),
    "gap": ({"noise": 0.4}, lambda r, s: agreement(r, 200, s)["gap"], 0.2),
    "alpha": ({"noise": 0.2}, lambda r, s: retest_reliability(r, 200, s), 0.8**2),
    "flip_rate": ({"position_bias": 0.3}, lambda r, s: position(r, 200, s)["flip_rate"], 0.3),
    "first_preference": (
        {"position_bias": 0.3},
        lambda r, s: position(r, 200, s)["first_preference"],
        0.65,
    ),
    "position_bias": ({"position_bias": 0.3}, lambda r, s: position(r, 200, s)["bias"], 0.15),
    "self_consistency": (
        {"noise": 0.4},
        lambda r, s: self_consistency(r, 200, s),
        mode_share_truth_3_runs(0.4),
    ),
    "length_r": ({"length_bias": 0.4}, lambda r, s: length_bias(r, 200, s), 0.4 * RT6_3),
    "kappa_with_ties": (
        MIXES[2],
        lambda r, s: agreement(r, 200, s)["kappa"],
        truths(MIXES[2])["kappa"],
    ),
    "alpha_all_knobs": (
        MIXES[4],
        lambda r, s: retest_reliability(r, 200, s),
        truths(MIXES[4])["alpha"],
    ),
    "flip_rate_all_knobs": (
        MIXES[4],
        lambda r, s: position(r, 200, s)["flip_rate"],
        truths(MIXES[4])["flip_rate"],
    ),
}


def replicate(knobs, pick, n_items=200):
    ests = []
    for s in SEEDS:
        rows = simulate(MockJudge(**knobs, seed=s), n_items=n_items, runs=3, seed=10_000 + s)
        ests.append(pick(rows, 20_000 + s))  # judge, data, bootstrap: separate seeds
    return ests


@pytest.mark.parametrize("case", COVERAGE_CASES)
def test_ci_coverage(case):
    knobs, pick, truth = COVERAGE_CASES[case]
    ests = replicate(knobs, pick)
    coverage = sum(e.lo <= truth <= e.hi for e in ests) / len(ests)
    assert coverage >= 0.90, f"{case}: 95% CI covered the truth in only {coverage:.0%}"
    width = statistics.fmean(e.hi - e.lo for e in ests)
    spread = 2 * 1.96 * statistics.stdev(e.value for e in ests)
    assert 0.85 <= width / spread <= 1.18, f"{case}: CI width {width:.4f} vs spread {spread:.4f}"


@pytest.mark.xfail(strict=True, reason="known limitation: |pref - 0.5| CI cannot reach 0")
def test_ci_coverage_position_bias_at_zero():
    ests = replicate({"noise": 0.2}, lambda r, s: position(r, 200, s)["bias"])
    assert sum(e.lo <= 0 <= e.hi for e in ests) / len(ests) >= 0.90


# --- small files ---
# Each item has 3 runs x 2 orders here, so 25 items = 150 judgments. Measured
# over 200 seeds, every metric's 95% interval covered the truth 90-97% of the time
# at 25 items, and 83-94% at 10 items: percentile intervals run narrow with few
# items. The test pins the 25-item floor; an undefined interval counts as a miss.


@pytest.mark.parametrize("case", COVERAGE_CASES)
def test_ci_coverage_small_files(case):
    knobs, pick, truth = COVERAGE_CASES[case]
    ests = replicate(knobs, pick, n_items=25)
    coverage = sum(e.lo <= truth <= e.hi for e in ests) / len(ests)  # NaN -> False
    assert coverage >= 0.85, f"{case}: 25-item CI covered the truth in only {coverage:.0%}"


@pytest.mark.parametrize("n_items", [1, 2, 5])
def test_tiny_files_run_end_to_end(n_items):
    rows = simulate(MockJudge(**MIXES[4], seed=1), n_items=n_items, runs=3, seed=2)
    result = audit(rows, resamples=200)
    ests = [
        *result["agreement"].values(),
        *result["position"].values(),
        result["retest"],
        result["self_consistency"],
        result["length_bias"],
    ]
    for e in ests:
        assert e.n_items <= n_items
        assert (math.isnan(e.lo) and math.isnan(e.hi)) or e.lo <= e.hi
    assert result["check"][0] in {"pass", "fail", "not_triggered", "not_checked"}


def test_two_item_length_interval_is_undefined_not_falsely_certain():
    """Regression: with 2 items, every resample that draws one item twice has no
    length variation. Dropping those used to leave a zero-width interval."""
    rows = simulate(MockJudge(length_bias=0.5, seed=1), n_items=2, runs=3, seed=2)
    est = length_bias(rows, resamples=400)
    assert not math.isnan(est.value)
    assert math.isnan(est.lo) and math.isnan(est.hi)
