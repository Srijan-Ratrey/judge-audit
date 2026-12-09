# judge-audit

[![CI](https://github.com/Srijan-Ratrey/judge-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/Srijan-Ratrey/judge-audit/actions/workflows/ci.yml)

> **Status: v0.1, early.** Validated against simulated judges only (see
> [MockJudge](#mockjudge)); not yet run on a real LLM judge's verdicts.

Check whether an LLM-as-a-judge setup is reliable, from a file of its verdicts.
No model calls: you run your judge however you like, save the verdicts as JSONL,
and `judge-audit` computes the numbers. Stdlib only, no runtime dependencies.
The metrics follow the paper
[*Reliability without Validity*](https://arxiv.org/abs/2606.19544v1)
(arXiv:2606.19544); see [Background](#background).

```console
$ pip install -e .
$ judge-audit report judgments.jsonl
```

prints a markdown table of every metric with a 95% bootstrap interval, followed by
a combined consistency-vs-bias check.

## Background

This project takes its metric choices from *Reliability without Validity: A
Systematic, Large-Scale Evaluation of LLM-as-a-Judge Models Across Agreement,
Consistency, and Bias* by Justin D. Norman, Michael U. Rivera and D. Alex Hughes,
[arXiv:2606.19544v1](https://arxiv.org/abs/2606.19544v1) (June 2026). The paper
has no public code; everything here is an independent implementation. Note that
arXiv withdrew the paper in v2, citing its research-content quality standards,
so treat its claims with corresponding care.

In summary:

- The paper reports that exact-match agreement with human labels makes judges
  look much better than chance-corrected agreement (Cohen's kappa) does, and
  that the gap is largest when the label classes are balanced.
- The paper reports that which judge ranks best depends heavily on the benchmark.
- The paper reports that some judges give almost the same verdicts on every rerun
  while still strongly favoring whichever response is shown first: high
  test-retest reliability does not imply the judge is deciding on content.
- The paper reports that verbosity bias was small under its single pairwise
  rubric, and cautions against generalizing that.

This repository has not reproduced any of the paper's benchmark results and
quotes none of its numbers.

## Input format

One JSON object per line, one line per judge call:

```json
{"item_id": "q17", "run": 0, "order": "AB", "verdict": "A", "human": "A", "len_a": 812, "len_b": 340}
```

| field | required | meaning |
|---|---|---|
| `item_id` | yes | one comparison: a prompt with two candidate responses, A and B |
| `run` | yes | repetition index (0, 1, ...) for test-retest |
| `order` | yes | `"AB"` if A was shown first, `"BA"` if B was |
| `verdict` | yes | `"A"`, `"B"` or `"tie"`: the winner **by identity, not by slot** |
| `human` | no | reference label, same values; needed for agreement |
| `len_a`, `len_b` | no | response lengths in any unit, both or neither; needed for length bias |

Other keys (reasoning, latency, ...) are ignored. Malformed rows and duplicate
`(item_id, run, order)` keys are rejected with the line number. A metric whose
fields are missing is shown as skipped in the report.

To get every metric, judge each item in both orders on each of 3-5 runs, ideally
at temperature 0 with any response caching turned off.

## Metrics

The paper's v1 text defines most of these. Where it leaves a detail open, the
choice made here is marked *(ours)*.

| metric | definition |
|---|---|
| Exact-match agreement | share of rows where verdict = human label; rows with a human tie are excluded |
| Cohen's kappa | unweighted, on the same rows; judge ties are kept as a third category *(ours)*; every run and order counts as a rating *(ours)* |
| Gap | exact match − kappa |
| Test-retest | Krippendorff's alpha (nominal); a unit is one (item, order), its raters are the runs |
| Self-consistency | share of runs that match their unit's majority verdict *(form ours)*; not chance-corrected, so read it next to alpha |
| Flip rate | among (item, run) pairs having both orders, the share whose verdict changes on swap |
| First-position preference | P(the response shown first wins), tie verdicts excluded *(ours)* |
| Position bias | \|first-position preference − 0.5\| |
| Length bias | Pearson r between `len_a − len_b` and the verdict coded A = +1, B = −1, tie = 0 *(coding ours)* |
| Combined check | if test-retest alpha > 0.95, position bias must be < 0.10; decided on point estimates, with a warning when a 95% interval crosses a threshold that could change the outcome *(warning ours)* |

**Confidence intervals** are this repo's addition (the paper reports point
estimates). Each one is a 95% percentile bootstrap that resamples *items* with
replacement, because rows of the same item are not independent. Defaults: 2000
resamples, seed 0 (`--resamples`, `--seed`). A statistic that is undefined
(for example alpha when every verdict is identical) prints as `undefined`.

Caveat: the interval for position bias, an absolute value, is biased upward when
the true bias is near zero and usually excludes 0 even for an unbiased judge.
Read the first-position preference interval instead: it is unbiased, and
contains 0.5 when there is no detectable bias.

**Small files.** Intervals run narrow when there are few items. Measured with
MockJudge (3 runs × 2 orders per item, 200 seeds), coverage of the nominal 95%
intervals was 90–96% at 25 items, 83–94% at 10, and 68–84% at 5. Below about 25
items, treat the intervals as optimistic. When more than 5% of bootstrap resamples
give an undefined statistic (common in tiny files: for example, no length
variation), the interval prints as `undefined` instead of being built from the
rest, which would overstate certainty.

**Reading the gap.** Algebraically, gap = p_e(1 − p_o)/(1 − p_e), where p_o is
observed agreement and p_e is chance agreement. It grows with the judge's error
rate and with chance agreement. Skewed labels raise chance agreement, so for a
judge with a fixed error rate the gap is *wider* on a skewed label set, not
narrower (the tests check this with MockJudge). If the gap differs between two
benchmarks, look at accuracy as well as label balance.

The combined check reports one of: PASS, FAIL (consistent but position-biased),
NOT TRIGGERED (alpha not above 0.95), or NOT CHECKED (no repeated runs or
swapped orders).

## Python API

```python
from judge_audit.data import load_jsonl
from judge_audit.metrics import audit, agreement, retest_reliability, self_consistency

rows = load_jsonl("judgments.jsonl")
result = audit(rows, resamples=2000, seed=0)
result["agreement"]["kappa"]  # Estimate(value, lo, hi, n_items)
```

## MockJudge

`judge_audit.mock.MockJudge(position_bias, length_bias, noise, tie_rate, seed)`
is a fake judge with known flaws. For each call, the first rule that fires
decides: with probability `position_bias` it picks the first-shown response;
otherwise, with probability `length_bias`, the longer one; otherwise, with
probability `tie_rate`, "tie"; otherwise, with probability `noise`, a coin flip;
otherwise, the human label.
`simulate(judge, n_items, runs, share_a=0.5)` produces a dataset in both orders
where exactly `share_a` of human labels are A.

With one knob on, the true values are known in closed form, and the tests check
each metric against them:

| knob = p | truth |
|---|---|
| `noise` | kappa = 1 − p; exact match = 1 − p/2; alpha = (1 − p)²; with 3 runs, self-consistency = u + (1 − u)·2/3 where u = q³ + (1 − q)³, q = 1 − p/2 |
| `noise` with `share_a` = π | kappa = (q − p_e)/(1 − p_e), p_e = πv + (1 − π)(1 − v), v = πq + (1 − π)(1 − q) |
| `position_bias` | flip rate = p; first-position preference = 0.5 + p/2 |
| `length_bias` | r = p · E\|Δlen\| / sd(Δlen) |
| `tie_rate` | exact match = 1 − p; kappa = (1 − p)/(1 + p); flip rate = 2p(1 − p); first-position preference = 0.5 |

With several knobs on at once, the tests use an exact oracle instead. It lists
every kind of call (human label × longer response × order), takes MockJudge's
verdict distribution for each, and derives every metric's true value. The oracle
is itself checked against the single-knob formulas above.

## Development

```console
$ pip install -e ".[dev]"
$ pytest
$ ruff check . && ruff format --check .
```

Tests are seeded and deterministic, make no network calls, and never assert on
timing. For every metric, a calibration test draws 200 MockJudge datasets and
checks that the 95% interval contains the true value at least 90% of the time,
and that its width matches the real spread of the estimate across datasets.
A second pass at 25 items requires at least 85% coverage, and files of 1, 2 and 5
items are run end to end.

## Citation

If you use the metrics, cite the paper they come from. Mention that you used
version 1: arXiv later withdrew the paper (see [Background](#background)).

```bibtex
@misc{norman2026reliability,
  title         = {Reliability without Validity: A Systematic, Large-Scale Evaluation of
                   LLM-as-a-Judge Models Across Agreement, Consistency, and Bias},
  author        = {Norman, Justin D. and Rivera, Michael U. and Hughes, D. Alex},
  year          = {2026},
  eprint        = {2606.19544},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  note          = {Version 1. Withdrawn by arXiv in version 2},
  url           = {https://arxiv.org/abs/2606.19544v1}
}
```

If you use this software, cite it as well. The same details are in
[CITATION.cff](CITATION.cff), which powers GitHub's "Cite this repository" button:

```bibtex
@software{ratrey2026judgeaudit,
  author  = {Ratrey, Srijan},
  title   = {judge-audit: Reliability and Bias Audit for LLM-as-a-Judge Verdicts},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/Srijan-Ratrey/judge-audit}
}
```

## License

MIT
