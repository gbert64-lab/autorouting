#!/usr/bin/env python3
"""Run Escher on a handed target. Search copies, keep a measured improvement, revert the rest.

  python3 escher/escher.py run [--target PATH]
  python3 escher/escher.py apply --run ID
  python3 escher/escher.py revert --run ID
  python3 escher/escher.py meta
  python3 escher/escher.py verify
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from meta import run_meta  # noqa: E402
from search import refresh_copy_manifest, search  # noqa: E402
from snapshot import restore_snapshot, write_snapshot  # noqa: E402
from tcb import verify_manifest  # noqa: E402

RUNS = HERE / "runs"


def _run_id(prefix: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}-{stamp}-{uuid.uuid4().hex[:8]}"


def cmd_verify() -> int:
    report = verify_manifest()
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 2


def _is_escher_lane(target: Path) -> bool:
    """A folder that holds the program loop, including a staged copy of it."""
    if not target.is_dir():
        return False
    return all((target / name).is_file() for name in ("escher.py", "operators.py", "search.py", "score.py", "meta.py"))


def cmd_run(target: Path | None) -> int:
    report = verify_manifest()
    if not report["ok"]:
        print(json.dumps({"fault": "ring0", "report": report}, indent=2))
        return 2
    target = (target or Path.cwd()).resolve()
    if not target.exists():
        print(json.dumps({"fault": "missing_target", "target": str(target)}))
        return 2
    kind = "file" if target.is_file() else "folder"
    run_id = _run_id("run")
    run_dir = RUNS / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_snapshot(target, run_dir / "snapshot")
    search_policy = None
    meta_result = None
    self_lane = target == HERE or _is_escher_lane(target)
    if self_lane:
        self_dir = run_dir / "self_meta"
        self_dir.mkdir()
        meta_result = run_meta(self_dir)
        shadow = self_dir / "shadow_policy.py"
        if meta_result.get("packet") and shadow.is_file():
            namespace: dict = {}
            exec(shadow.read_text(), namespace)
            search_policy = namespace.get("POLICY")
    result = search(run_dir, target, kind, policy=search_policy)
    result["run_id"] = run_id
    if kind == "file" and target.suffix != ".py":
        result["note"] = "Non-Python target searched for a measured text improvement."
    elif kind == "folder":
        result["note"] = "Every file in the item was inspected. Python files were eligible for measured improvement."
    if self_lane:
        result["self_lane"] = {
            "live_ring0": "frozen_until_tap",
            "copy_searched": True,
            "meta_installed": True,
            "shadow_policy_used": search_policy is not None,
            "meta": meta_result,
        }
        result["note"] = (
            "Self-run: the copy of the whole item was searched, including Ring 0 copies. "
            "Live files stay unchanged until a tap. Meta-RSI ran on a shadow policy before the search."
        )
    if result.get("still_open") and not result.get("search_finished"):
        result["note"] = (
            (result.get("note") + " " if result.get("note") else "")
            + "Search is not finished: open kinds or functions remain."
        )
    (run_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if result.get("packet"):
        print(f"Winner written under {run_dir / 'best'}. Status PENDING_DESK_AUDIT_AND_HUMAN_TAP.")
        print(f"Apply with: python3 escher/escher.py apply --run {run_id}")
    else:
        print("No measurable program improvement. Target bytes were left unchanged.")
    return 0


def _load_run(run_id: str) -> Path:
    run_dir = RUNS / run_id
    if not run_dir.is_dir():
        raise SystemExit(f"unknown run {run_id}")
    return run_dir


def cmd_apply(run_id: str) -> int:
    run_dir = _load_run(run_id)
    packet_path = run_dir / "packet.json"
    if not packet_path.is_file():
        print("No winner packet. Nothing to apply.")
        return 2
    packet = json.loads(packet_path.read_text())
    if packet.get("applied"):
        print("Packet already applied.")
        return 2
    if packet.get("packet_kind") == "ESCHER_SELF_PACKET":
        shadow = run_dir / "shadow_policy.py"
        shutil.copy2(shadow, HERE / "policy.py")
    else:
        target = Path(packet["target"])
        best = run_dir / "best"
        if packet["kind"] == "file":
            shutil.copy2(best / target.name, target)
            if target.parent == HERE and (HERE / "manifest.json").is_file():
                refresh_copy_manifest(HERE)
        else:
            for path in best.rglob("*"):
                if path.is_file():
                    dest = target / path.relative_to(best)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, dest)
    packet["applied"] = True
    packet["audit_status"] = "APPLIED_AFTER_TAP"
    packet_path.write_text(json.dumps(packet, indent=2) + "\n")
    print(json.dumps({"applied": True, "run_id": run_id}, indent=2))
    return 0


def cmd_revert(run_id: str) -> int:
    run_dir = _load_run(run_id)
    result = json.loads((run_dir / "result.json").read_text())
    packet_path = run_dir / "packet.json"
    packet = json.loads(packet_path.read_text()) if packet_path.is_file() else {}
    if packet.get("packet_kind") == "ESCHER_SELF_PACKET":
        snapshot = run_dir / "snapshot" / "policy.py"
        if snapshot.is_file():
            shutil.copy2(snapshot, HERE / "policy.py")
        else:
            print("Self-packet run has no policy snapshot.")
            return 2
    else:
        target = Path(result["target"])
        restore_snapshot(run_dir / "snapshot", target)
    if packet:
        packet["applied"] = False
        packet["audit_status"] = "REVERTED"
        packet_path.write_text(json.dumps(packet, indent=2) + "\n")
    print(json.dumps({"reverted": True, "run_id": run_id}, indent=2))
    return 0


def cmd_meta() -> int:
    report = verify_manifest()
    if not report["ok"]:
        print(json.dumps({"fault": "ring0", "report": report}, indent=2))
        return 2
    run_id = _run_id("meta")
    run_dir = RUNS / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    snap = run_dir / "snapshot"
    snap.mkdir()
    shutil.copy2(HERE / "policy.py", snap / "policy.py")
    result = run_meta(run_dir)
    result["run_id"] = run_id
    print(json.dumps(result, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Escher on a handed program.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    run_p = sub.add_parser("run")
    run_p.add_argument("--target", type=Path, default=None)
    apply_p = sub.add_parser("apply")
    apply_p.add_argument("--run", required=True)
    revert_p = sub.add_parser("revert")
    revert_p.add_argument("--run", required=True)
    sub.add_parser("meta")
    sub.add_parser("verify")
    args = parser.parse_args(argv)
    if args.cmd == "run":
        return cmd_run(args.target)
    if args.cmd == "apply":
        return cmd_apply(args.run)
    if args.cmd == "revert":
        return cmd_revert(args.run)
    if args.cmd == "meta":
        return cmd_meta()
    if args.cmd == "verify":
        return cmd_verify()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
