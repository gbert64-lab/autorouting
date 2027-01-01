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


def _candidates(base: dict, round_no: int) -> list[dict]:
    out = []
    stricter = dict(base)
    stricter["policy_version"] = f"escher-r{round_no}-strict"
    stricter["min_quality_gain"] = float(base["min_quality_gain"]) + 0.05
    out.append(stricter)
    wider = dict(base)
    wider["policy_version"] = f"escher-r{round_no}-wider"
    wider["barren_generations"] = int(base.get("barren_generations", 3)) + 1
    wider["max_generations"] = int(base["max_generations"]) + 2
    out.append(wider)
    eager = dict(base)
    eager["policy_version"] = f"escher-r{round_no}-eager"
    eager["min_quality_gain"] = 0.0
    out.append(eager)
    return out


def run_meta(run_dir: Path) -> dict:
    live = dict(POLICY)
    baseline = _holdout_score(live)
    history = run_dir / "history.jsonl"
    current = dict(live)
    best = None
    best_score = baseline
    rows = []
    barren = 0
    rounds_run = 0
    stop_reason = "round_cap"
    for round_no in range(1, int(live.get("meta_rounds", 4)) + 1):
        rounds_run = round_no
        kept_this_round = False
        for cand in _candidates(current, round_no):
            score = _holdout_score(cand)
            improved = score > best_score
            row = {
                "round": round_no,
                "policy_version": cand["policy_version"],
                "holdout_gain": score,
                "result": "keep" if improved else "revert",
            }
            rows.append(row)
            with history.open("a") as fh:
                fh.write(json.dumps({
                    "operator": "meta_policy",
                    "round": round_no,
                    "policy_version": cand["policy_version"],
                    "holdout_gain": score,
                    "baseline_gain": best_score,
                    "result": "keep" if improved else "revert",
                }, sort_keys=True) + "\n")
            if improved:
                best = cand
                best_score = score
                current = dict(cand)
                kept_this_round = True
        if kept_this_round:
            barren = 0
        else:
            barren += 1
            if barren >= int(live.get("meta_barren_rounds", 2)):
                stop_reason = "barren"
                break

    live_ops = (HERE / "operators.py").read_text()
    shadow_ops = run_dir / "shadow_operators.py"
    needle = "params = sorted((_loaded_names(stmt) - assigned) & _function_locals(node))"
    op_candidate = live_ops.replace(needle, needle + "[:8]", 1)
    ops_score = baseline
    ops_kept = False
    if op_candidate != live_ops:
        shadow_ops.write_text(op_candidate)
        op_policy = dict(current)
        op_policy["operators_file"] = str(shadow_ops)
        op_policy["policy_version"] = "escher-operators-param-cap"
        ops_score = _holdout_score(op_policy)
        ops_kept = ops_score > best_score
        rows.append({
            "round": rounds_run,
            "policy_version": "escher-operators-param-cap",
            "holdout_gain": ops_score,
            "result": "keep" if ops_kept else "revert",
        })
        with history.open("a") as fh:
            fh.write(json.dumps({
                "operator": "meta_operators",
                "policy_version": "escher-operators-param-cap",
                "holdout_gain": ops_score,
                "baseline_gain": best_score,
                "result": "keep" if ops_kept else "revert",
            }, sort_keys=True) + "\n")
        if ops_kept:
            best_score = ops_score
    if not ops_kept and shadow_ops.exists():
        shadow_ops.write_text(live_ops)

    result = {
        "baseline_holdout_gain": baseline,
        "best_holdout_gain": best_score,
        "reverted": best is None and not ops_kept,
        "operators_kept": ops_kept,
        "rounds_run": rounds_run,
        "stop_reason": stop_reason,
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
