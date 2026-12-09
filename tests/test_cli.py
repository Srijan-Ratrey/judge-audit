import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from judge_audit.cli import main
from judge_audit.data import Judgment
from judge_audit.metrics import Estimate, reliability_check
from judge_audit.mock import MockJudge, simulate


def dump(tmp_path, rows, name="j.jsonl"):
    p = tmp_path / name
    p.write_text("".join(json.dumps(asdict(r)) + "\n" for r in rows))
    return p


def report(capsys, path):
    assert main(["report", str(path), "--resamples", "100"]) == 0
    return capsys.readouterr().out


def est(v):
    return Estimate(v, v, v, 10)


@pytest.mark.parametrize(
    "alpha, bias, status",
    [(0.99, 0.02, "pass"), (0.99, 0.10, "fail"), (0.95, 0.30, "not_triggered")],
)
def test_reliability_check_thresholds(alpha, bias, status):
    assert reliability_check(est(alpha), est(bias))[0] == status


def test_reliability_check_without_data():
    assert reliability_check(None, est(0.0))[0] == "not_checked"
    assert reliability_check(est(float("nan")), est(0.0))[0] == "not_checked"


def ci(v, lo, hi):
    return Estimate(v, lo, hi, 10)


@pytest.mark.parametrize(
    "retest, bias, status, crossing",
    [
        # alpha straddles 0.95: status from the point estimate, plus a caveat
        (ci(0.97, 0.94, 0.99), ci(0.02, 0.01, 0.03), "pass", ["alpha 95% CI [0.940, 0.990]"]),
        (ci(0.94, 0.92, 0.96), ci(0.30, 0.25, 0.35), "not_triggered", ["alpha"]),
        # bias straddles 0.10 while alpha is clearly high
        (ci(0.99, 0.98, 1.0), ci(0.12, 0.08, 0.16), "fail", ["position bias"]),
        (ci(0.99, 0.98, 1.0), ci(0.08, 0.05, 0.11), "pass", ["position bias"]),
        # both straddle
        (ci(0.96, 0.93, 0.98), ci(0.11, 0.07, 0.15), "fail", ["alpha", "position bias"]),
        # bias straddles but alpha can't reach 0.95: bias is irrelevant
        (ci(0.90, 0.85, 0.93), ci(0.10, 0.05, 0.15), "not_triggered", []),
        # clear-cut cases
        (ci(0.99, 0.98, 1.0), ci(0.02, 0.01, 0.04), "pass", []),
        (ci(0.99, 0.98, 1.0), ci(0.30, 0.25, 0.35), "fail", []),
        # boundaries follow the status rules: alpha triggers only above 0.95,
        # bias fails at exactly 0.10
        (ci(0.99, 0.98, 1.0), ci(0.05, 0.02, 0.10), "pass", ["position bias"]),
        (ci(0.94, 0.90, 0.95), ci(0.30, 0.25, 0.35), "not_triggered", []),
        (ci(0.99, 0.95, 1.0), ci(0.02, 0.01, 0.03), "pass", ["alpha"]),
    ],
)
def test_reliability_check_flags_intervals_straddling_a_threshold(retest, bias, status, crossing):
    got, msg = reliability_check(retest, bias)
    assert got == status
    caveat = msg.partition("; uncertain: ")[2]
    assert ("alpha" in caveat) == any(c.startswith("alpha") for c in crossing)
    assert ("position bias" in caveat) == ("position bias" in crossing)
    for c in crossing:
        assert c in caveat


def test_reliability_check_undefined_interval_adds_no_caveat():
    nan = float("nan")
    status, msg = reliability_check(ci(0.97, nan, nan), ci(0.12, nan, nan))
    assert status == "fail" and "uncertain" not in msg


def test_report_flags_consistent_but_position_biased_judge(tmp_path, capsys):
    # always picks the first-shown response: perfectly repeatable, maximally biased
    out = report(capsys, dump(tmp_path, simulate(MockJudge(position_bias=1.0), 50, runs=3)))
    assert "| Test-retest (Krippendorff's alpha) | 1.000 |" in out
    assert "| Position flip rate | 1.000 |" in out
    assert "**FAIL**" in out


def test_report_passes_clean_judge(tmp_path, capsys):
    out = report(capsys, dump(tmp_path, simulate(MockJudge(), 50, runs=3)))
    assert "| Cohen's kappa | 1.000 |" in out
    assert "**PASS**" in out
    assert "skipped" not in out


def test_report_skips_metrics_missing_fields(tmp_path, capsys):
    out = report(capsys, dump(tmp_path, [Judgment("q1", 0, "AB", "A")]))
    assert out.count("skipped") == 7  # agreement x3, retest, self-consistency, flips, length
    assert "**NOT CHECKED**" in out


def test_report_on_one_item_file(tmp_path, capsys):
    out = report(capsys, dump(tmp_path, simulate(MockJudge(length_bias=0.5), 1, runs=3)))
    assert "1 items" in out
    assert "undefined" in out  # e.g. length r: one item has no length variation


def test_report_bad_file_exits_2(tmp_path, capsys):
    p = tmp_path / "bad.jsonl"
    p.write_text('{"item_id": "q1"}\n')
    assert main(["report", str(p)]) == 2
    assert "bad.jsonl:1:" in capsys.readouterr().err
    assert main(["report", str(tmp_path / "missing.jsonl")]) == 2


def test_console_script_installed(tmp_path):
    p = dump(tmp_path, simulate(MockJudge(noise=0.2), 20, runs=2))
    exe = Path(sys.executable).parent / "judge-audit"
    out = subprocess.run(
        [exe, "report", p, "--resamples", "50"], capture_output=True, text=True, check=True
    ).stdout
    assert out.startswith("# Judge audit:")
