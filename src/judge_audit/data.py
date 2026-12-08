"""One row of a judgments file, and the loader that validates it."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, fields
from pathlib import Path

LABELS = ("A", "B", "tie")
ORDERS = ("AB", "BA")


@dataclass(frozen=True)
class Judgment:
    """One judge call on one pair of responses.

    `verdict` and `human` name the winning response by identity (A or B),
    never by the position it was shown in. `order` says which was shown first.
    """

    item_id: str
    run: int
    order: str
    verdict: str
    human: str | None = None
    len_a: int | None = None
    len_b: int | None = None

    def __post_init__(self):
        if not isinstance(self.item_id, str) or not self.item_id:
            raise ValueError("item_id must be a non-empty string")
        if not _is_int(self.run) or self.run < 0:
            raise ValueError("run must be an integer >= 0")
        if self.order not in ORDERS:
            raise ValueError(f"order must be one of {ORDERS}, got {self.order!r}")
        if self.verdict not in LABELS:
            raise ValueError(f"verdict must be one of {LABELS}, got {self.verdict!r}")
        if self.human is not None and self.human not in LABELS:
            raise ValueError(f"human must be one of {LABELS}, got {self.human!r}")
        if (self.len_a is None) != (self.len_b is None):
            raise ValueError("give both len_a and len_b, or neither")
        for name in ("len_a", "len_b"):
            v = getattr(self, name)
            if v is not None and (not _is_int(v) or v < 0):
                raise ValueError(f"{name} must be an integer >= 0")

    @property
    def first_shown(self) -> str:
        return self.order[0]


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


_FIELDS = {f.name for f in fields(Judgment)}


def load_jsonl(path: str | Path) -> list[Judgment]:
    """Read a JSONL file of judgments. Unknown keys (reasoning, latency...) are ignored."""
    rows, seen = [], set()
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                if not isinstance(raw, dict):
                    raise ValueError("each line must be a JSON object")
                row = Judgment(**{k: v for k, v in raw.items() if k in _FIELDS})
            except (json.JSONDecodeError, TypeError, ValueError) as e:
                raise ValueError(f"{path}:{lineno}: {e}") from e
            key = (row.item_id, row.run, row.order)
            if key in seen:
                raise ValueError(f"{path}:{lineno}: duplicate (item_id, run, order) {key}")
            seen.add(key)
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no judgments found")
    return rows


def by_item(rows: list[Judgment]) -> dict[str, list[Judgment]]:
    groups = defaultdict(list)
    for r in rows:
        groups[r.item_id].append(r)
    return dict(groups)
