"""100 pre-registered discrete overlays vs frozen S55.

LOCKED BEFORE SCORING. No continuous search. No post-hoc param edits.
Primary insight metric: outside book net. Held-out is confirmation only.
Emits iterate100.json + charts. Research / PROXY data only.
"""
from __future__ import annotations

import json
import os
import sys
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, ".")
import bakeoff as B
import engine as E
import sim
import stats

ROOT = Path(__file__).resolve().parent
PROTO = json.loads((ROOT / "protocol.json").read_text())
N_TRIALS = int(PROTO["n_trials_declared"])

# Discrete space declared up front (order fixed). Take first 100 combos.
SIZE_MODES = [
    ("fixed", None, 3.0),
    ("vol", 9, 1.0),
    ("vol", 9, 1.5),
    ("vol", 9, 2.0),
    ("vol", 8, 1.0),
    ("vol", 8, 1.5),
    ("vol", 8, 2.0),
]
ENTRY_MODES = ["raw", "funding_gate"]
SIDE_MODES = ["both", "short_only"]
COOLS = [12, 24, 36, 48]
# 7 * 2 * 2 * 4 = 112 → first 100


def build_registry(n=100):
    regs = []
    for size_mode, side, entry, cool in product(SIZE_MODES, SIDE_MODES, ENTRY_MODES, COOLS):
        kind, col, k = size_mode
        regs.append(
            {
                "id": f"v{len(regs):03d}_{entry}_{side}_{kind}{'' if col is None else f'{col}'}_k{k}_c{cool}",
                "entry": entry,
                "side": side,
                "size_kind": kind,
                "size_col": col,
                "size_k": k,
                "cool": cool,
            }
        )
        if len(regs) >= n:
            break
    assert len(regs) == n
    (ROOT / "iterate100_registry.json").write_text(json.dumps({"n": n, "variants": regs}, indent=2))
    return regs


def make_signals(M, base, reg):
    S = {}
    for t, m in M.items():
        L0, S0, X0, _ = base[t]
        FX = m["FX"]
        f7 = FX[:, 7]
        L, Sh, X = L0.copy(), S0.copy(), X0.copy()
        if reg["entry"] == "funding_gate":
            L = L & (f7 < 0)
            Sh = Sh & (f7 > 0)
        if reg["side"] == "short_only":
            L = np.zeros_like(L)
        if reg["size_kind"] == "fixed":
            sz = np.full(len(FX), float(reg["size_k"]))
        else:
            v = FX[:, int(reg["size_col"])]
            with np.errstate(all="ignore"):
                sz = np.clip(float(reg["size_k"]) / np.maximum(v, 1e-3), 0.5, 3.0)
            sz = np.where(np.isfinite(sz), sz, 0.0)
        S[t] = (L, Sh, X, sz)
    return S


def score_window(S, G, a, b, fee, cool):
    o, rep, _ = B.score_signals(S, G, "x", a, b, fee, cool)
    return {
        "net": o["net"],
        "t": o["t_daily"],
        "trades": o["trades"],
        "dsr": rep.get("dsr_dsr"),
        "sharpe_daily": rep.get("sharpe_daily"),
        "worst_day": o["worst_day"],
        "max_dd": o["max_dd"],
    }


def main():
    os.chdir(ROOT)
    B.ensure_prep()
    regs = build_registry(100)
    G = json.loads((ROOT / "genome.json").read_text())
    base = {}
    for t, m in sim.M.items():
        base[t] = E.signals(G, m["FX"])

    held = PROTO["windows"]["heldout"]
    outw = PROTO["windows"]["outside"]
    fee = 12

    # benchmark
    Sb = make_signals(sim.M, base, {"entry": "raw", "side": "both", "size_kind": "fixed", "size_col": None, "size_k": 3.0, "cool": 24})
    bench_out = score_window(Sb, G, outw["start"], outw["end"], fee, 24)
    bench_held = score_window(Sb, G, held["start"], held["end"], fee, 24)

    rows = []
    for i, reg in enumerate(regs):
        if i % 10 == 0:
            print(f"scoring {i}/100 {reg['id']}", flush=True)
        S = make_signals(sim.M, base, reg)
        o = score_window(S, G, outw["start"], outw["end"], fee, int(reg["cool"]))
        h = score_window(S, G, held["start"], held["end"], fee, int(reg["cool"]))
        rows.append({**reg, "outside": o, "heldout": h})

    # ranks by outside net
    rows_sorted = sorted(rows, key=lambda r: r["outside"]["net"], reverse=True)
    for rank, r in enumerate(rows_sorted, 1):
        r["rank_outside"] = rank

    outs = np.array([r["outside"]["net"] for r in rows], dtype=float)
    helds = np.array([r["heldout"]["net"] for r in rows], dtype=float)
    dsrs = np.array([r["heldout"]["dsr"] or 0 for r in rows], dtype=float)

    # confirmation: outside > bench, heldout >= 0.9*bench, dsr >= bench dsr
    survivors = [
        r
        for r in rows
        if r["outside"]["net"] > bench_out["net"]
        and r["heldout"]["net"] >= 0.9 * bench_held["net"]
        and (r["heldout"]["dsr"] or 0) >= (bench_held["dsr"] or 0)
    ]
    survivors = sorted(survivors, key=lambda r: (r["outside"]["net"], r["heldout"]["dsr"] or 0), reverse=True)

    # factor effects (mean outside by factor) — descriptive, not selection
    def avg(key, val):
        xs = [r["outside"]["net"] for r in rows if r[key] == val]
        return float(np.mean(xs)) if xs else None

    effects = {
        "entry": {e: avg("entry", e) for e in ENTRY_MODES},
        "side": {s: avg("side", s) for s in SIDE_MODES},
        "cool": {str(c): avg("cool", c) for c in COOLS},
        "size": {},
    }
    for kind, col, k in SIZE_MODES:
        label = f"{kind}:{col}:{k}"
        xs = [
            r["outside"]["net"]
            for r in rows
            if r["size_kind"] == kind and r["size_col"] == col and float(r["size_k"]) == float(k)
        ]
        effects["size"][label] = float(np.mean(xs)) if xs else None

    out = {
        "n": 100,
        "data_note": "OKX PROXY ≠ Kalshi",
        "benchmark": {"outside": bench_out, "heldout": bench_held},
        "distribution": {
            "outside_mean": float(outs.mean()),
            "outside_std": float(outs.std(ddof=1)),
            "outside_p10": float(np.quantile(outs, 0.10)),
            "outside_p50": float(np.quantile(outs, 0.50)),
            "outside_p90": float(np.quantile(outs, 0.90)),
            "outside_max": float(outs.max()),
            "outside_min": float(outs.min()),
            "frac_outside_gt_bench": float(np.mean(outs > bench_out["net"])),
            "heldout_mean": float(helds.mean()),
            "dsr_mean": float(dsrs.mean()),
            "dsr_max": float(dsrs.max()),
            "corr_outside_heldout": float(np.corrcoef(outs, helds)[0, 1]),
        },
        "factor_mean_outside": effects,
        "n_survivors_strict": len(survivors),
        "survivors_top": survivors[:10],
        "top10_outside": rows_sorted[:10],
        "bottom5_outside": rows_sorted[-5:],
        "all": rows_sorted,
    }
    (ROOT / "iterate100.json").write_text(json.dumps(out, indent=2, default=float))

    # charts
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), facecolor="#0f1419")
    for ax in axes:
        ax.set_facecolor("#151b22")
        ax.tick_params(colors="#aaa")
        for sp in ax.spines.values():
            sp.set_color("#333")
    axes[0].hist(outs, bins=20, color="#4fc3f7", edgecolor="#0f1419")
    axes[0].axvline(bench_out["net"], color="#ff8a65", ls="--", label="S55 outside")
    axes[0].set_xlabel("Outside net $", color="#ddd")
    axes[0].set_ylabel("Count of 100 variants", color="#ddd")
    axes[0].set_title("Outside PnL distribution (locked 100)", color="#eee")
    axes[0].legend(facecolor="#1a222c", labelcolor="#eee")

    axes[1].scatter(helds, outs, c="#81c784", s=28, alpha=0.8)
    axes[1].axhline(bench_out["net"], color="#ff8a65", ls="--", lw=1)
    axes[1].axvline(bench_held["net"], color="#4fc3f7", ls="--", lw=1)
    axes[1].set_xlabel("Held-out net $", color="#ddd")
    axes[1].set_ylabel("Outside net $", color="#ddd")
    axes[1].set_title("Held-out vs outside (overfit smoke)", color="#eee")
    fig.suptitle("iterate100 — pre-registered discrete overlays on OKX proxy", color="#eee")
    fig.tight_layout()
    fig.savefig(ROOT / "iterate100.png", dpi=140, facecolor=fig.get_facecolor())
    fig.savefig("/opt/cursor/artifacts/s55_iterate100.png", dpi=140, facecolor=fig.get_facecolor())

    summary = {
        "bench_outside": bench_out["net"],
        "bench_heldout": bench_held["net"],
        "bench_dsr": bench_held["dsr"],
        "frac_beat_outside": out["distribution"]["frac_outside_gt_bench"],
        "n_survivors_strict": len(survivors),
        "best_outside": rows_sorted[0]["id"],
        "best_outside_net": rows_sorted[0]["outside"]["net"],
        "best_outside_held": rows_sorted[0]["heldout"]["net"],
        "best_outside_dsr": rows_sorted[0]["heldout"]["dsr"],
        "factor_mean_outside": effects,
        "top3": [
            {
                "id": r["id"],
                "outside": r["outside"]["net"],
                "heldout": r["heldout"]["net"],
                "dsr": r["heldout"]["dsr"],
            }
            for r in rows_sorted[:3]
        ],
    }
    (ROOT / "iterate100_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
