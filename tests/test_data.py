import json
import math

import pytest

from judge_audit.data import Judgment, load_jsonl
from judge_audit.metrics import bootstrap
from judge_audit.mock import MockJudge, simulate


def write(tmp_path, rows):
    p = tmp_path / "j.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return p


def test_load_roundtrip_ignores_extra_keys(tmp_path):
    p = write(
        tmp_path,
        [
            {
                "item_id": "q1",
                "run": 0,
                "order": "AB",
                "verdict": "A",
                "human": "A",
                "len_a": 10,
                "len_b": 5,
                "reasoning": "ignored",
            },
            {"item_id": "q1", "run": 0, "order": "BA", "verdict": "tie"},
        ],
    )
    rows = load_jsonl(p)
    assert rows[0] == Judgment("q1", 0, "AB", "A", "A", 10, 5)
    assert rows[1].human is None and rows[1].first_shown == "B"


@pytest.mark.parametrize(
    "bad",
    [
        {"item_id": "q1", "run": 0, "order": "AC", "verdict": "A"},
        {"item_id": "q1", "run": 0, "order": "AB", "verdict": "a"},
        {"item_id": "q1", "run": -1, "order": "AB", "verdict": "A"},
        {"item_id": "q1", "run": True, "order": "AB", "verdict": "A"},
        {"item_id": "q1", "run": 0, "order": "AB", "verdict": "A", "len_a": 3},
        {"item_id": "q1", "run": 0, "order": "AB"},
        {"item_id": "", "run": 0, "order": "AB", "verdict": "A"},
    ],
)
def test_load_rejects_bad_rows_with_line_number(tmp_path, bad):
    with pytest.raises(ValueError, match=":1:"):
        load_jsonl(write(tmp_path, [bad]))


def test_load_rejects_duplicates(tmp_path):
    row = {"item_id": "q1", "run": 0, "order": "AB", "verdict": "A"}
    with pytest.raises(ValueError, match="duplicate"):
        load_jsonl(write(tmp_path, [row, row]))


def test_load_rejects_empty_file(tmp_path):
    p = tmp_path / "e.jsonl"
    p.write_text("\n")
    with pytest.raises(ValueError, match="no judgments"):
        load_jsonl(p)


def test_simulate_is_deterministic_and_unbiased_judge_matches_human():
    rows = simulate(MockJudge(seed=1), n_items=10, runs=2)
    assert rows == simulate(MockJudge(seed=1), n_items=10, runs=2)
    assert len(rows) == 10 * 2 * 2
    assert all(r.verdict == r.human for r in rows)


def test_mock_rejects_out_of_range_probabilities():
    with pytest.raises(ValueError):
        MockJudge(noise=1.5)


def test_bootstrap_proportion():
    per_item = [(1, 1)] * 30 + [(0, 1)] * 70  # 30% successes
    est = bootstrap(per_item, lambda s: s[0] / s[1], resamples=500, seed=0)
    assert est.value == pytest.approx(0.3)
    assert est.lo < 0.3 < est.hi
    assert 0.15 < est.lo and est.hi < 0.45
    assert est == bootstrap(per_item, lambda s: s[0] / s[1], resamples=500, seed=0)


def test_bootstrap_empty_and_undefined():
    assert bootstrap([], lambda s: 0.0) is None
    est = bootstrap([(0,)], lambda s: float("nan"), resamples=10)
    assert math.isnan(est.value) and math.isnan(est.lo)


def test_bootstrap_refuses_interval_when_many_resamples_undefined():
    # two items: a resample is defined only if it draws both (about half the time)
    per_item = [(0,), (1,)]
    est = bootstrap(per_item, lambda s: 1.0 if s[0] == 1 else float("nan"), resamples=400)
    assert est.value == 1.0
    assert math.isnan(est.lo) and math.isnan(est.hi)
