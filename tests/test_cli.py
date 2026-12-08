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
