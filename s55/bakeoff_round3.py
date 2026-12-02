"""Round 3 bake-off: outside-primary win rule, no new free thresholds."""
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
import stats
from challengers import build_all

ROOT = Path(__file__).resolve().parent
PROTO = json.loads((ROOT / "protocol.json").read_text())


def main():
    os.chdir(ROOT)
    B.ensure_prep()
    spec, signals, genomes = build_all(B.sim.M, "challengers_round3.json")
    shared = spec["shared_sim"]
    held = PROTO["windows"]["heldout"]
    outw = PROTO["windows"]["outside"]
    fee, fee2 = int(shared["fee_bp"]), int(shared["fee_stress_bp"])
    cool = int(shared["cool"])

    results, curves = {}, {}
    for c in spec["challengers"]:
        cid = c["id"]
        S, G = signals[cid], genomes[cid]
        print("scoring", cid, flush=True)
        o, rep, daily = B.score_signals(S, G, cid, held["start"], held["end"], fee, cool)
        o20, _, _ = B.score_signals(S, G, cid + "_f20", held["start"], held["end"], fee2, cool)
        oo, _, _ = B.score_signals(S, G, cid + "_out", outw["start"], outw["end"], fee, cool)
        wf = []
        for fold in stats.walk_forward_folds(**PROTO["walk_forward"]):
            ts, te = fold["test"].split("..")
            ot, _, _ = B.score_signals(S, G, f"{cid}_{fold['fold']}", ts, te, fee, cool)
            wf.append(float(ot["net"]))
        results[cid] = {
            "role": c["role"],
            "hypothesis": c["hypothesis"],
            "heldout_book_net": o["net"],
            "outside_book_net": oo["net"],
            "heldout_dsr": rep.get("dsr_dsr"),
            "heldout_t": o["t_daily"],
            "heldout_trades": o["trades"],
            "fee20_heldout_net": o20["net"],
            "wf_nets": wf,
            "wf_median": float(np.median(wf)) if wf else None,
            "wf_worst": float(np.min(wf)) if wf else None,
            "wf_frac_pos": float(np.mean([x > 0 for x in wf])) if wf else None,
            "summary_heldout": o,
            "stats": rep,
        }
        curves[cid] = daily

    bench = results["s55_frozen"]
    winners = []
    for cid, r in results.items():
        if cid == "s55_frozen":
            r["beats_s55"] = False
            continue
        ok = (
            r["outside_book_net"] > bench["outside_book_net"]
            and r["wf_median"] >= bench["wf_median"]
            and r["heldout_book_net"] >= 0.9 * bench["heldout_book_net"]
            and (r["heldout_dsr"] or 0) >= (bench["heldout_dsr"] or 0)
            and r["fee20_heldout_net"] > 0
        )
        r["beats_s55"] = bool(ok)
        if ok:
            winners.append(cid)

    out = {
        "round": 3,
        "win_rule": spec["win_rule"],
        "data_note": "OKX PROXY ≠ Kalshi",
        "benchmark": {
            "outside": bench["outside_book_net"],
            "heldout": bench["heldout_book_net"],
            "dsr": bench["heldout_dsr"],
            "wf_median": bench["wf_median"],
            "wf_worst": bench["wf_worst"],
        },
        "winners": winners,
        "verdict": f"BEATS_S55_R3: {', '.join(winners)}" if winners else "NO_ROUND3_WINNER",
        "results": results,
    }
    (ROOT / "bakeoff_round3.json").write_text(json.dumps(out, indent=2, default=float))

    ids = [c["id"] for c in spec["challengers"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), facecolor="#0f1419")
    for ax in axes:
        ax.set_facecolor("#151b22")
        ax.tick_params(colors="#aaa")
        for sp in ax.spines.values():
            sp.set_color("#333")
    y = np.arange(len(ids))
    cols = ["#4fc3f7" if i == "s55_frozen" else ("#66bb6a" if results[i]["beats_s55"] else "#ff8a65") for i in ids]
    axes[0].barh(y, [results[i]["outside_book_net"] for i in ids], color=cols)
    axes[0].axvline(bench["outside_book_net"], color="#4fc3f7", ls="--")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(ids, color="#ccc")
    axes[0].set_xlabel("Outside book net $", color="#ddd")
    axes[0].set_title("Round 3 primary: outside window", color="#eee")

    axes[1].barh(y, [results[i]["wf_median"] for i in ids], color=cols)
    axes[1].axvline(bench["wf_median"], color="#4fc3f7", ls="--")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(ids, color="#ccc")
    axes[1].set_xlabel("Walk-forward median test net $", color="#ddd")
    axes[1].set_title("Stability (WF median)", color="#eee")
    fig.suptitle("Round 3 vs S55 — no new thresholds; outside-primary win rule", color="#eee")
    fig.tight_layout()
    fig.savefig(ROOT / "bakeoff_round3.png", dpi=140, facecolor=fig.get_facecolor())
    fig.savefig("/opt/cursor/artifacts/s55_bakeoff_round3.png", dpi=140, facecolor=fig.get_facecolor())
    print(json.dumps({"verdict": out["verdict"], "winners": winners,
                      "outside": {k: results[k]["outside_book_net"] for k in ids},
                      "wf_median": {k: results[k]["wf_median"] for k in ids},
                      "heldout": {k: results[k]["heldout_book_net"] for k in ids}}, indent=2))


if __name__ == "__main__":
    main()
