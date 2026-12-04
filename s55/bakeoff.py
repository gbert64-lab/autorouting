"""Fair bake-off: pre-registered challengers vs frozen S55 on PROXY data.

Primary goal: beat s55_frozen on heldout book net without losing DSR / fee stress.
Does not retune challenger params after seeing results.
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
import engine as E
import sim
import stats
from challengers import build_all

ROOT = Path(__file__).resolve().parent
PROTO = json.loads((ROOT / "protocol.json").read_text())


def ensure_prep():
    if os.path.exists("prep.pkl"):
        sim.load_prep("prep.pkl")
        return
    print("building prep.pkl from parquet…", flush=True)
    b, f = E.load()
    M = {}
    for t in E.TK:
        x = b[b.ticker == t].sort_values("bend").reset_index(drop=True)
        if x.empty:
            continue
        fr = f[f.ticker == t]
        FX, mid = E.features(x, fr)
        M[t] = dict(
            x=x,
            FX=FX,
            mid=mid,
            days=np.array([E.et_day(v) for v in x.bend]),
            fdays=set(E.et_day(v) for v in fr.fts) if len(fr) else set(),
            fr=fr.sort_values("fts") if len(fr) else fr,
        )
    import pickle

    pickle.dump((b, f, M), open("prep.pkl", "wb"))
    sim.load_prep("prep.pkl")
    print("prep tickers", sorted(M), flush=True)


def score_signals(S, G, label, a, b, fee, cool, start_eq=500.0, book=True):
    tr, eq, _ = sim.run(
        G,
        a,
        b,
        fee,
        book=book,
        start_eq=start_eq if book else 0.0,
        S=S,
        cool=cool,
    )
    o, daily = sim.summarize(tr, eq, start_eq if book else 0.0, a, b, label)
    dp = daily.diff()
    dp.iloc[0] = daily.iloc[0] - (start_eq if book else 0.0)
    rep = stats.report_from_daily(dp.values.astype(float), int(PROTO["n_trials_declared"]))
    return o, rep, daily


def main():
    os.chdir(ROOT)
    ensure_prep()
    spec, signals, genomes = build_all(sim.M)
    shared = spec["shared_sim"]
    held = PROTO["windows"]["heldout"]
    a, b = held["start"], held["end"]
    fee = int(shared["fee_bp"])
    fee2 = int(shared["fee_stress_bp"])
    cool = int(shared["cool"])
    # blind_short uses cool 0 in original tests; keep that for that id only
    results = {}
    curves = {}

    for c in spec["challengers"]:
        cid = c["id"]
        S = signals[cid]
        G = genomes[cid]
        ccool = 0 if cid == "blind_short" else cool
        print("scoring", cid, flush=True)
        o, rep, daily = score_signals(S, G, cid, a, b, fee, ccool)
        o20, _, _ = score_signals(S, G, cid + "_f20", a, b, fee2, ccool)
        outw = PROTO["windows"]["outside"]
        oo, _, _ = score_signals(S, G, cid + "_out", outw["start"], outw["end"], fee, ccool)
        # walk-forward test folds only
        wf = []
        for fold in stats.walk_forward_folds(**PROTO["walk_forward"]):
            ts, te = fold["test"].split("..")
            ot, _, _ = score_signals(S, G, f"{cid}_{fold['fold']}", ts, te, fee, ccool)
            wf.append(ot["net"])
        results[cid] = {
            "role": c["role"],
            "hypothesis": c["hypothesis"],
            "heldout_book_net": o["net"],
            "heldout_t": o["t_daily"],
            "heldout_trades": o["trades"],
            "heldout_dsr": rep.get("dsr_dsr"),
            "heldout_sharpe_daily": rep.get("sharpe_daily"),
            "fee20_heldout_net": o20["net"],
            "outside_book_net": oo["net"],
            "walk_forward_frac_positive": float(np.mean([x > 0 for x in wf])) if wf else None,
            "walk_forward_nets": wf,
            "summary": o,
            "stats": rep,
        }
        curves[cid] = daily

    bench = results["s55_frozen"]["heldout_book_net"]
    bench_dsr = results["s55_frozen"]["heldout_dsr"]
    winners = []
    for cid, r in results.items():
        if cid == "s55_frozen":
            r["beats_s55"] = False
            continue
        ok = (
            r["heldout_book_net"] > bench
            and (r["heldout_dsr"] is not None and bench_dsr is not None and r["heldout_dsr"] >= bench_dsr)
            and r["fee20_heldout_net"] > 0
        )
        r["beats_s55"] = bool(ok)
        if ok:
            winners.append(cid)

    out = {
        "data_note": "PROXY Binance USDM mapped to KX*PERP — not Kalshi Everline tape",
        "benchmark_heldout_net": bench,
        "benchmark_heldout_dsr": bench_dsr,
        "winners": winners,
        "verdict": (
            f"BEATS_S55: {', '.join(winners)}" if winners else "NO_CHALLENGER_BEAT_S55_UNDER_WIN_RULE"
        ),
        "win_rule": spec["win_rule"],
        "results": results,
    }
    (ROOT / "bakeoff.json").write_text(json.dumps(out, indent=2, default=float))

    # chart
    ids = [c["id"] for c in spec["challengers"]]
    nets = [results[i]["heldout_book_net"] for i in ids]
    dsrs = [results[i]["heldout_dsr"] or 0 for i in ids]
    colors = ["#4fc3f7" if i == "s55_frozen" else ("#66bb6a" if results[i]["beats_s55"] else "#ff8a65") for i in ids]

    fig, axes = plt.subplots(2, 1, figsize=(10, 9), facecolor="#0f1419")
    for ax in axes:
        ax.set_facecolor("#151b22")
        ax.tick_params(colors="#aaa")
        for sp in ax.spines.values():
            sp.set_color("#333")

    ax = axes[0]
    y = np.arange(len(ids))
    outs = [results[i]["outside_book_net"] for i in ids]
    ax.barh(y + 0.2, nets, 0.4, color=colors, label="held-out")
    ax.barh(y - 0.2, outs, 0.4, color="#81c784", alpha=0.7, label="outside")
    ax.axvline(bench, color="#4fc3f7", ls="--", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(ids, color="#ccc")
    ax.set_xlabel("Book net $ (12 bp, $500 start)", color="#ddd")
    ax.set_title("Bake-off vs frozen S55 (OKX PROXY ≠ Kalshi)\nBlue dash = S55 held-out; green bars = outside window", color="#eee")
    ax.legend(facecolor="#1a222c", labelcolor="#eee")

    ax = axes[1]
    for cid in ids:
        d = curves[cid]
        ax.plot(pd.to_datetime(d.index), d.values, lw=2, label=cid)
    ax.axhline(500, color="#666", lw=1)
    ax.legend(fontsize=8, facecolor="#1a222c", labelcolor="#eee", ncol=2)
    ax.set_ylabel("Book equity $", color="#ddd")
    ax.set_title("Held-out equity curves", color="#eee")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(ROOT / "bakeoff.png", dpi=140, facecolor=fig.get_facecolor())
    fig.savefig("/opt/cursor/artifacts/s55_bakeoff.png", dpi=140, facecolor=fig.get_facecolor())
    print(
        json.dumps(
            {
                "verdict": out["verdict"],
                "winners": winners,
                "heldout_nets": {k: results[k]["heldout_book_net"] for k in ids},
                "outside_nets": {k: results[k]["outside_book_net"] for k in ids},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
