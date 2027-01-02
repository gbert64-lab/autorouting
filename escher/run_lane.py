#!/usr/bin/env python3
"""Desk lane for the program loop.

Stages a copy of the handed source, including the Escher folder itself,
and runs the search with Meta-RSI installed. Live files stay unchanged
until a tap. This lane does not stub meta and does not refuse a self-target.

  python3 escher/run_lane.py run --source PATH
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from escher import cmd_run  # noqa: E402

WORK = HERE / "runs" / "lane-work"


def stage(source: Path) -> Path:
    source = source.resolve()
    if not source.exists():
        raise SystemExit(f"missing source {source}")
    dest = WORK / source.name
    if dest.exists():
        if dest.is_dir():
            shutil.rmtree(dest)
        else:
            dest.unlink()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if source.is_file():
        shutil.copy2(source, dest)
    else:
        shutil.copytree(
            source,
            dest,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "runs"),
        )
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Escher program loop on a staged copy.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    run_p = sub.add_parser("run")
    run_p.add_argument("--source", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.cmd != "run":
        return 2
    staged = stage(args.source)
    print(json.dumps({
        "staged_copy": str(staged),
        "self_target": args.source.resolve() == HERE,
        "meta_installed": (HERE / "meta.py").is_file(),
        "live_files": "unchanged_until_tap",
    }))
    return cmd_run(staged)


if __name__ == "__main__":
    raise SystemExit(main())
