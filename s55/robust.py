"""Robustness / anti-overfit suite for the frozen S55 genome.

Requires prep.pkl (build with: python run.py). Never edits genome.json.
Exits 0 always; writes robust.json and prints a PASS/FAIL gate summary.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
import engine as E  # noqa: E402
import sim  # noqa: E402
import stats  # noqa: E402


def _daily_from_run(G, a, b, fee, book, S, cool=24, start_eq=500.0):
    tr, eq, _ = sim.run(G, a, b, fee, book=book, start_eq=start_eq if book else 0.0, S=S, cool=cool)
    o, daily = sim.summarize(tr, eq, start_eq if book else 0.0, a, b, "")
    dp = daily.diff()
    dp.iloc[0] = daily.iloc[0] - (start_eq if book else 0.0)
    return o, dp.values.astype(float), tr


def main():
    if not os.path.exists("prep.pkl"):
        print("prep.pkl missing — run: python run.py")
        sys.exit(2)

    sim.load_prep("prep.pkl")
    proto = json.load(open("protocol.json"))
    G = json.load(open(proto["genome"]))
    Gmin = json.load(open(proto["genome_simplified"]))
    n_trials = int(proto["n_trials_declared"])
    held = proto["windows"]["heldout"]
    a, b = held["start"], held["end"]
    fee = int(proto["fee_bp_primary"])

    S = sim.prep_sig(G)
    Smin = sim.prep_sig(Gmin)

    out = {
        "protocol": proto["name"],
        "n_trials_declared": n_trials,
        "complexity": {
            "full": {
                k: stats.genome_complexity(G[k])
                for k in ("entry_long", "entry_short", "exit_rule", "size")
            },
            "min_entry_long": stats.genome_complexity(Gmin["entry_long"]),
        },
        "walk_forward_plan": stats.walk_forward_folds(**proto["walk_forward"]),
    }

    # Primary OOS book form
    o, dp, tr = _daily_from_run(G, a, b, fee, True, S)
    rep = stats.report_from_daily(dp, n_trials)
    out["heldout_book"] = {"summary": o, "stats": rep}

    # Simplified genome same window
    omin, dpmin, _ = _daily_from_run(Gmin, a, b, fee, True, Smin)
    out["heldout_book_min"] = {
        "summary": omin,
        "stats": stats.report_from_daily(dpmin, n_trials),
        "same_sign_as_full": bool(np.sign(o["net"]) == np.sign(omin["net"])),
    }

    # Fee stress (frozen genome)
    fee_stress = {}
    for fbp in proto["fee_bp_stress"]:
        of, dpf, _ = _daily_from_run(G, a, b, int(fbp), True, S)
        fee_stress[str(fbp)] = {"net": of["net"], "t_daily": of["t_daily"], "trades": of["trades"]}
    out["fee_stress_heldout_book"] = fee_stress

    # Grain neighbors on heldout per-market (path chaos check)
    grain = {}
    for g in proto["grain_minutes_neighbors"]:
        E.STEP = int(g) * 60
        # rebuild features for this grain
        bdf, fdf = E.load()
        M = {}
        for t in E.TK:
            x = bdf[bdf.ticker == t].sort_values("bend").reset_index(drop=True)
            fr = fdf[fdf.ticker == t]
            FX, mid = E.features(x, fr)
            M[t] = dict(
                x=x,
                FX=FX,
                mid=mid,
                days=np.array([E.et_day(v) for v in x.bend]),
                fdays=set(E.et_day(v) for v in fr.fts),
                fr=fr.sort_values("fts"),
            )
        sim.M = M
        Sg = sim.prep_sig(G)
        og, _, _ = _daily_from_run(G, a, b, fee, False, Sg, start_eq=0.0)
        grain[str(g)] = {"net": og["net"], "t_daily": og["t_daily"], "trades": og["trades"]}
    out["grain_heldout_permkt"] = grain
    signs = [np.sign(v["net"]) for v in grain.values() if v["net"] != 0]
    if signs:
        out["grain_sign_agreement"] = float(max(signs.count(s) for s in (+1, -1)) / len(signs))
    else:
        out["grain_sign_agreement"] = float("nan")

    # Restore default prep for any follow-on
    if os.path.exists("prep.pkl"):
        sim.load_prep("prep.pkl")
        E.STEP = 3480

    # Walk-forward test folds only (train listed for audit; not used to pick params)
    wf = []
    S = sim.prep_sig(G)
    for fold in out["walk_forward_plan"]:
        ts, te = fold["test"].split("..")
        ot, dpt, _ = _daily_from_run(G, ts, te, fee, True, S)
        wf.append(
            {
                "fold": fold,
                "net": ot["net"],
                "t_daily": ot["t_daily"],
                "stats": stats.report_from_daily(dpt, n_trials),
            }
        )
    out["walk_forward_results"] = wf
    if wf:
        out["walk_forward_frac_positive"] = float(np.mean([x["net"] > 0 for x in wf]))

    gates = proto["pass_gates"]
    checks = {
        "heldout_dsr": rep.get("dsr_dsr", float("nan")) >= gates["heldout_dsr_min"],
        "heldout_boot": rep.get("boot_p_mean_le_0", 1.0) <= gates["heldout_boot_p_mean_le_0_max"],
        "grain_agreement": out["grain_sign_agreement"] >= gates["grain_sign_agreement_min"]
        if out["grain_sign_agreement"] == out["grain_sign_agreement"]
        else False,
        "fee_stress_positive": all(v["net"] > 0 for v in fee_stress.values())
        if gates["fee_stress_net_positive"]
        else True,
        "simplified_same_sign": out["heldout_book_min"]["same_sign_as_full"],
    }
    out["gates"] = checks
    out["verdict"] = "PASS" if all(checks.values()) else "FAIL_NO_EDGE_CLAIM"

    json.dump(out, open("robust.json", "w"), indent=2, default=float)
    print(json.dumps({"verdict": out["verdict"], "gates": checks, "heldout_dsr": rep.get("dsr_dsr"), "heldout_net": o["net"]}, indent=2))


if __name__ == "__main__":
    main()
