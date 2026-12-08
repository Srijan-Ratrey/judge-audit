"""judge-audit report FILE: print a markdown reliability report."""

from __future__ import annotations

import argparse
import math
import sys

from .data import load_jsonl
from .metrics import Estimate, audit


def _fmt(x: float) -> str:
    return "undefined" if math.isnan(x) else f"{x:.3f}"


def _row(name: str, e: Estimate | None, why: str) -> str:
    if e is None:
        return f"| {name} | skipped | | | {why} |"
    return f"| {name} | {_fmt(e.value)} | [{_fmt(e.lo)}, {_fmt(e.hi)}] | {e.n_items} | |"


def render(path: str, rows, result: dict, resamples: int, seed: int) -> str:
    agr, pos = result["agreement"] or {}, result["position"] or {}
    runs = len({r.run for r in rows})
    no_human = "no `human` labels (other than tie)"
    no_pairs = "no item has both AB and BA in one run"
    table = [
        _row("Exact-match agreement", agr.get("exact_match"), no_human),
        _row("Cohen's kappa", agr.get("kappa"), no_human),
        _row("Gap (exact match - kappa)", agr.get("gap"), no_human),
        _row("Test-retest (Krippendorff's alpha)", result["retest"], "fewer than 2 runs"),
        _row(
            "Self-consistency (share of runs = majority)",
            result["self_consistency"],
            "fewer than 2 runs",
        ),
        _row("Position flip rate", pos.get("flip_rate"), no_pairs),
        _row("First-position preference", pos.get("first_preference"), "only tie verdicts"),
        _row("Position bias, abs(pref - 0.5)", pos.get("bias"), "only tie verdicts"),
        _row("Length bias (Pearson r)", result["length_bias"], "no `len_a`/`len_b`"),
    ]
    status, msg = result["check"]
    return "\n".join(
        [
            f"# Judge audit: `{path}`",
            "",
            f"{len(rows)} judgments, {len({r.item_id for r in rows})} items, {runs} run(s).",
            "",
            "| Metric | Value | 95% CI | Items | Note |",
            "|---|---|---|---|---|",
            *table,
            "",
            f"CIs: percentile bootstrap over items, {resamples} resamples, seed {seed}.",
            "",
            "## Consistency vs. position bias",
            "",
            f"**{status.replace('_', ' ').upper()}**: {msg}.",
            "",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="judge-audit", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    rep = sub.add_parser("report", help="print a markdown report for a judgments JSONL file")
    rep.add_argument("file")
    rep.add_argument("--resamples", type=int, default=2000)
    rep.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.resamples < 1:
        parser.error("--resamples must be >= 1")
    try:
        rows = load_jsonl(args.file)
    except (OSError, ValueError) as e:
        print(f"judge-audit: {e}", file=sys.stderr)
        return 2
    result = audit(rows, args.resamples, args.seed)
    print(render(args.file, rows, result, args.resamples, args.seed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
