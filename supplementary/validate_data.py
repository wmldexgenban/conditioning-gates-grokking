"""Validate and summarize the frozen run-record files.

This is a lightweight consistency check for the packaged JSON records. It does
not retrain models or modify any files.
"""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def summarize(path: Path) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(records, list) or not records:
        return
    required = {"conditioning", "coverage", "event", "max_step", "onset"}
    missing = required.difference(records[0])
    if missing:
        print(f"{path.relative_to(ROOT)}: {len(records)} records (summary schema)")
        return
    conditioning = [float(row["conditioning"]) for row in records]
    coverage = [float(row["coverage"]) for row in records]
    events = sum(bool(row["event"]) for row in records)
    print(
        f"{path.relative_to(ROOT)}: records={len(records)}, events={events}, "
        f"censored={len(records)-events}, "
        f"conditioning={min(conditioning):.6g}..{max(conditioning):.6g}, "
        f"coverage={min(coverage):.6g}..{max(coverage):.6g}"
    )


def main() -> None:
    for path in sorted((ROOT / "data").rglob("*.json")):
        summarize(path)


if __name__ == "__main__":
    main()
