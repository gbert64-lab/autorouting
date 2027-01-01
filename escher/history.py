"""Append-only path history, and lookup of paths already reverted."""
from __future__ import annotations

import json
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"


def append_history(history_path: Path, row: dict) -> None:
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("a") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")


def reverted_keys(target_sha: str) -> set[str]:
    keys: set[str] = set()
    if not RUNS.is_dir():
        return keys
    for history in RUNS.glob("*/history.jsonl"):
        for line in history.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("target_sha") == target_sha and row.get("result") == "revert":
                keys.add(row.get("path_key", ""))
    keys.discard("")
    return keys
