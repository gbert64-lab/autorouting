"""Locked follow-up from multi-model consensus.

LOCK (do not change after seeing results):
  arm = funding_gate × both sides × cool=24 × fixed size 3
  benchmark = frozen S55 (cool=24, size 3)
  sealed window = 2026-12-01 .. data_end
  also report outside + heldout as reference only
  grain stress on sealed window for grains 56..60

Pass rule (pre-registered):
  sealed_net > S55 sealed_net
  AND sealed_trades >= 10
  AND sealed_dsr >= S55 sealed_dsr
  AND grain_sign_agreement >= 0.8 (sign of sealed net across grains)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
import bakeoff as B
import engine as E
import iterate100 as I
import sim
import stats

ROOT = Path(__file__).resolve().parent
PROTO = json.loads((ROOT / "protocol.json").read_text())

LOCK = {
    "arm": "funding_gate_both_fixed3_cool24",
    "entry": "funding_gate",
    "side": "both",
    "size_kind": "fixed",
    "size_col": None,
    "size_k": 3.0,
    "cool": 24,
    "sealed_start": "2026-12-01",
    "min_sealed_trades": 10,
    "grain_minutes": [56, 57, 58, 59, 60],
}


def rebuild_prep():
    # force rebuild after data extend
    if os.path.exists("prep.pkl"):
        os.remove("prep.pkl")
    B.ensure_prep()


def score_pair(M, base, G, a, b, cool_s55=24):
    reg = {**LOCK}
    S_arm = I.make_signals(M, base, reg)
    S_s55 = I.make_signals(
        M,
        base,
        {"entry": "raw", "side": "both", "size_kind": "fixed", "size_col": None, "size_k": 3.0, "cool": cool_s55},
    )
    arm = I.score_window(S_arm, G, a, b, 12, int(LOCK["cool"]))
    bench = I.score_window(S_s55, G, a, b, 12, cool_s55)
    return arm, bench


def grain_stress(G, base_builder, a, b):
    """Rebuild features at neighbor grains; score sealed window only."""
    out = {}
    for g in LOCK["grain_minutes"]:
        E.STEP = int(g) * 60
        bdf, fdf = E.load()
        M = {}
        for t in E.TK:
            x = bdf[bdf.ticker == t].sort_values("bend").reset_index(drop=True)
            if x.empty:
                continue
            fr = fdf[fdf.ticker == t]
            FX, mid = E.features(x, fr)
            M[t] = dict(
                x=x,
                FX=FX,
                mid=mid,
                days=np.array([E.et_day(v) for v in x.bend]),
                fdays=set(E.et_day(v) for v in fr.fts) if len(fr) else set(),
                fr=fr.sort_values("fts") if len(fr) else fr,
            )
        sim.M = M
        base = {t: E.signals(G, m["FX"]) for t, m in M.items()}
        arm, bench = score_pair(M, base, G, a, b)
        out[str(g)] = {"arm": arm, "s55": bench}
        print("grain", g, "arm", arm["net"], "s55", bench["net"], flush=True)
    E.STEP = 3480
    return out


def main():
    os.chdir(ROOT)
    rebuild_prep()
    G = json.loads((ROOT / "genome.json").read_text())
    base = {t: E.signals(G, m["FX"]) for t, m in sim.M.items()}

    # sealed end = last date in data
    last_ts = max(int(m["x"].bend.max()) for m in sim.M.values())
    sealed_end = pd.Timestamp(last_ts, unit="s", tz="UTC").tz_convert("America/New_York").date().isoformat()
    sealed_start = LOCK["sealed_start"]

    windows = {
        "sealed": (sealed_start, sealed_end),
        "outside": (PROTO["windows"]["outside"]["start"], PROTO["windows"]["outside"]["end"]),
        "heldout": (PROTO["windows"]["heldout"]["start"], PROTO["windows"]["heldout"]["end"]),
    }

    results = {"lock": LOCK, "sealed_end": sealed_end, "windows": {}}
    for name, (a, b) in windows.items():
        if a > sealed_end:
            results["windows"][name] = {"skipped": True, "reason": "start after data end"}
            continue
        b_use = min(b, sealed_end) if name == "sealed" else b
        if a > b_use:
            results["windows"][name] = {"skipped": True, "reason": f"empty {a}..{b_use}"}
            continue
        arm, bench = score_pair(sim.M, base, G, a, b_use)
        results["windows"][name] = {"arm": arm, "s55": bench, "range": [a, b_use]}
        print(name, "arm", arm, "s55", bench, flush=True)

    # grain stress on sealed
    print("grain stress…", flush=True)
    grains = grain_stress(G, base, sealed_start, sealed_end)
    # restore default prep
    rebuild_prep()

    signs = []
    for g, v in grains.items():
        n = v["arm"]["net"]
        if n != 0:
            signs.append(np.sign(n))
    agree = float(max(signs.count(s) for s in (+1, -1)) / len(signs)) if signs else float("nan")

    sealed = results["windows"].get("sealed", {})
    arm_s = sealed.get("arm") or {}
    s55_s = sealed.get("s55") or {}
    passed = bool(
        arm_s
        and s55_s
        and arm_s["net"] > s55_s["net"]
        and arm_s["trades"] >= LOCK["min_sealed_trades"]
        and (arm_s.get("dsr") or 0) >= (s55_s.get("dsr") or 0)
        and (agree == agree and agree >= 0.8)
    )

    out = {
        **results,
        "grains": grains,
        "grain_sign_agreement": agree,
        "pass_rule": {
            "sealed_net_gt_s55": bool(arm_s and s55_s and arm_s["net"] > s55_s["net"]),
            "sealed_trades_ge_10": bool(arm_s and arm_s["trades"] >= 10),
            "sealed_dsr_ge_s55": bool(arm_s and s55_s and (arm_s.get("dsr") or 0) >= (s55_s.get("dsr") or 0)),
            "grain_sign_agreement_ge_0_8": bool(agree == agree and agree >= 0.8),
        },
        "passed": passed,
        "verdict": "PASS_LOCKED_FOLLOWUP" if passed else "FAIL_LOCKED_FOLLOWUP_NO_PROMOTE",
    }
    (ROOT / "locked_followup.json").write_text(json.dumps(out, indent=2, default=float))

    # chart
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), facecolor="#0f1419")
    for ax in axes:
        ax.set_facecolor("#151b22")
        ax.tick_params(colors="#aaa")
        for sp in ax.spines.values():
            sp.set_color("#333")
    names = [n for n in ("heldout", "outside", "sealed") if "arm" in results["windows"].get(n, {})]
    x = np.arange(len(names))
    arm_nets = [results["windows"][n]["arm"]["net"] for n in names]
    s55_nets = [results["windows"][n]["s55"]["net"] for n in names]
    axes[0].bar(x - 0.2, s55_nets, 0.4, label="S55", color="#4fc3f7")
    axes[0].bar(x + 0.2, arm_nets, 0.4, label="funding_gate c24", color="#ff8a65")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, color="#ccc")
    axes[0].set_ylabel("Book net $", color="#ddd")
    axes[0].set_title("Locked arm vs S55 by window", color="#eee")
    axes[0].legend(facecolor="#1a222c", labelcolor="#eee")

    gs = sorted(grains)
    axes[1].plot([int(g) for g in gs], [grains[g]["arm"]["net"] for g in gs], "o-", color="#ff8a65", label="arm")
    axes[1].plot([int(g) for g in gs], [grains[g]["s55"]["net"] for g in gs], "o-", color="#4fc3f7", label="S55")
    axes[1].axhline(0, color="#666", lw=1)
    axes[1].set_xlabel("Grain minutes", color="#ddd")
    axes[1].set_ylabel("Sealed net $", color="#ddd")
    axes[1].set_title(f"Grain stress on sealed (agree={agree:.2f})", color="#eee")
    axes[1].legend(facecolor="#1a222c", labelcolor="#eee")
    fig.suptitle(f"Locked follow-up — {out['verdict']}", color="#eee")
    fig.tight_layout()
    fig.savefig(ROOT / "locked_followup.png", dpi=140, facecolor=fig.get_facecolor())
    fig.savefig("/opt/cursor/artifacts/s55_locked_followup.png", dpi=140, facecolor=fig.get_facecolor())
    print(json.dumps({"verdict": out["verdict"], "passed": passed, "pass_rule": out["pass_rule"],
                      "sealed": sealed, "grain_sign_agreement": agree}, indent=2, default=float))


if __name__ == "__main__":
    main()
