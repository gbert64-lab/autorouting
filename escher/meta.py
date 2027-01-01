"""Meta-RSI: try a policy self-edit on a shadow copy, revert if holdout does not improve."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from policy import POLICY
from search import search
from snapshot import write_snapshot

HERE = Path(__file__).resolve().parent
HOLDOUT = HERE / "holdout"


def _holdout_score(policy: dict) -> float:
    total = 0.0
    if not HOLDOUT.is_dir():
        return 0.0
    for path in sorted(HOLDOUT.glob("*.py")):
        with tempfile.TemporaryDirectory(prefix="escher-holdout-") as tmp:
            run_dir = Path(tmp) / "run"
            run_dir.mkdir()
            write_snapshot(path, run_dir / "snapshot")
            result = search(run_dir, path, "file", policy=policy)
            total += float(result["quality_after"]) - float(result["quality_before"])
    return round(total, 4)


def run_meta(run_dir: Path) -> dict:
    live = dict(POLICY)
    baseline = _holdout_score(live)
    candidates = []
    stricter = dict(live)
    stricter["policy_version"] = "escher-v1-strict"
    stricter["min_quality_gain"] = 50.0
    candidates.append(stricter)
    without_fix = dict(live)
    without_fix["policy_version"] = "escher-v1-no-mutable"
    without_fix["operators"] = [name for name in live["operators"] if name != "mutable_default"]
    candidates.append(without_fix)
    eager = dict(live)
    eager["policy_version"] = "escher-v2-eager"
    eager["min_quality_gain"] = 0.0
    candidates.append(eager)

    history = run_dir / "history.jsonl"
    best = None
    best_score = baseline
    rows = []
    for cand in candidates:
        score = _holdout_score(cand)
        improved = score > best_score
        rows.append({
            "policy_version": cand["policy_version"],
            "holdout_gain": score,
            "result": "keep" if improved else "revert",
        })
        with history.open("a") as fh:
            fh.write(json.dumps({
                "operator": "meta_policy",
                "policy_version": cand["policy_version"],
                "holdout_gain": score,
                "baseline_gain": baseline,
                "result": "keep" if improved else "revert",
            }, sort_keys=True) + "\n")
        if improved:
            best = cand
            best_score = score

    result = {
        "baseline_holdout_gain": baseline,
        "best_holdout_gain": best_score,
        "reverted": best is None,
        "tried": rows,
    }
    shadow = run_dir / "shadow_policy.py"
    live_src = (HERE / "policy.py").read_text()
    if best is None:
        shadow.write_text(live_src)
        (run_dir / "REVERTED.txt").write_text(
            "No policy self-edit beat the holdout. Live policy was left unchanged.\n"
        )
    else:
        shadow.write_text(_render_policy(best))
        packet = {
            "audit_status": "PENDING_DESK_AUDIT_AND_HUMAN_TAP",
            "packet_kind": "ESCHER_SELF_PACKET",
            "applied": False,
            "holdout_gain_before": baseline,
            "holdout_gain_after": best_score,
            "forward_diff": _policy_diff(live_src, shadow.read_text()),
            "inverse_diff": _policy_diff(shadow.read_text(), live_src),
            "requires_human_tap": True,
        }
        (run_dir / "packet.json").write_text(json.dumps(packet, indent=2) + "\n")
        result["packet"] = "PENDING_DESK_AUDIT_AND_HUMAN_TAP"
    (run_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def _render_policy(policy: dict) -> str:
    body = json.dumps(policy, indent=4)
    return (
        '"""Shadow policy proposed by Meta-RSI. Live policy.py is unchanged until apply."""\n'
        "from __future__ import annotations\n\n"
        f"POLICY = {body}\n"
    )


def _policy_diff(before: str, after: str) -> str:
    import difflib
    return "".join(difflib.unified_diff(
        before.splitlines(keepends=True),
        after.splitlines(keepends=True),
        fromfile="a/policy.py",
        tofile="b/policy.py",
    ))
