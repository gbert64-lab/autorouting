"""Diagnostic battery after failed overlay searches.

Locked null baselines + PnL attribution for S55 and funding_gate arm.
Does NOT search new overlays. Does NOT promote.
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
import sim
import stats

ROOT = Path(__file__).resolve().parent
REG = json.loads((ROOT / "diagnose_registry.json").read_text())
PROTO = json.loads((ROOT / "protocol.json").read_text())
N_TRIALS = int(REG["n_trials_dsr"])


def make_genome_signals(M, base, reg):
    S = {}
    for t, m in M.items():
        L0, S0, X0, _ = base[t]
        FX = m["FX"]
        L, Sh, X = L0.copy(), S0.copy(), X0.copy()
        if reg["entry"] == "funding_gate":
            f7 = FX[:, 7]
            L = L & (f7 < 0)
            Sh = Sh & (f7 > 0)
        sz = np.full(len(FX), float(reg["size_k"]))
        S[t] = (L, Sh, X, sz)
    return S


def make_blind(M, base, side, size_k):
    """Always-long or always-short whenever genome exit stack exists; enter every cool-eligible bar via genome OR of L|Sh as mask of 'active market'."""
    S = {}
    for t, m in M.items():
        L0, S0, X0, _ = base[t]
        n = len(m["FX"])
        # fire continuously (sim still respects cool/maxhold/exit)
        if side > 0:
            L = np.ones(n, dtype=bool)
            Sh = np.zeros(n, dtype=bool)
        else:
            L = np.zeros(n, dtype=bool)
            Sh = np.ones(n, dtype=bool)
        X = X0.copy()  # keep genome exits so we don't hold forever without exit logic
        sz = np.full(n, float(size_k))
        S[t] = (L, Sh, X, sz)
    return S


def make_funding_carry(M, base, size_k):
    """Long when funding MA3 < 0, short when > 0; genome exits."""
    S = {}
    for t, m in M.items():
        L0, S0, X0, _ = base[t]
        f7 = m["FX"][:, 7]
        L = f7 < 0
        Sh = f7 > 0
        X = X0.copy()
        sz = np.full(len(f7), float(size_k))
        S[t] = (L, Sh, X, sz)
    return S


def make_shuffle(M, base, seed):
    """Time-shuffle S55 long/short entry bits per ticker (exit+size fixed)."""
    rng = np.random.default_rng(seed)
    S0 = make_genome_signals(M, base, {"entry": "raw", "size_k": 3.0})
    S = {}
    for t, (L, Sh, X, sz) in S0.items():
        idx = rng.permutation(len(L))
        S[t] = (L[idx], Sh[idx], X, sz)
    return S


def make_random(M, base, seed, p_long, p_short, size_k):
    rng = np.random.default_rng(seed)
    S = {}
    for t, m in M.items():
        _, _, X0, _ = base[t]
        n = len(m["FX"])
        u = rng.random(n)
        L = u < p_long
        Sh = (u >= p_long) & (u < p_long + p_short)
        sz = np.full(n, float(size_k))
        S[t] = (L, Sh, X0.copy(), sz)
    return S


def build_S(arm, M, base):
    k = arm["kind"]
    if k == "genome":
        return make_genome_signals(M, base, arm)
    if k == "blind":
        return make_blind(M, base, int(arm["side"]), float(arm["size_k"]))
    if k == "funding_carry":
        return make_funding_carry(M, base, float(arm["size_k"]))
    if k == "shuffle":
        return make_shuffle(M, base, int(arm["seed"]))
    if k == "random":
        return make_random(M, base, int(arm["seed"]), float(arm["p_long"]), float(arm["p_short"]), float(arm["size_k"]))
    raise ValueError(k)


def score(S, G, a, b, fee, cool):
    tr, eq, _ = sim.run(G, a, b, fee, book=True, start_eq=500.0, S=S, cool=cool)
    o, daily = sim.summarize(tr, eq, 500.0, a, b, "")
    dp = daily.diff()
    dp.iloc[0] = daily.iloc[0] - 500.0
    rep = stats.report_from_daily(dp.values.astype(float), N_TRIALS)
    return o, rep, tr, daily, dp.values.astype(float)


def attribute(tr, daily, start_eq=500.0):
    if tr is None or len(tr) == 0:
        return {
            "by_coin": {},
            "by_side": {},
            "components": {"gross": 0, "fees": 0, "funding": 0, "net": 0},
            "top5_trade_share": None,
            "n_trades": 0,
            "herfindahl_coin": None,
        }
    by_coin = tr.groupby("mkt").net.sum().sort_values(ascending=False)
    total = float(tr.net.sum())
    share = (by_coin / total).abs() if total != 0 else by_coin * 0
    hhi = float((share ** 2).sum()) if len(share) else None
    top5 = tr.net.abs().sort_values(ascending=False).head(5).sum()
    top5_share = float(top5 / tr.net.abs().sum()) if tr.net.abs().sum() else None
    return {
        "by_coin": {k: round(float(v), 2) for k, v in by_coin.items()},
        "by_side": {
            "long_net": round(float(tr[tr.side == "long"].net.sum()), 2),
            "short_net": round(float(tr[tr.side == "short"].net.sum()), 2),
            "long_n": int((tr.side == "long").sum()),
            "short_n": int((tr.side == "short").sum()),
        },
        "components": {
            "gross": round(float(tr.gross.sum()), 2),
            "fees": round(float(tr.fees.sum()), 2),
            "funding": round(float(tr.funding.sum()), 2),
            "net": round(float(tr.net.sum()), 2),
        },
        "top5_trade_share": top5_share,
        "n_trades": int(len(tr)),
        "herfindahl_coin": hhi,
    }


def monthly_nets(daily, start_eq=500.0):
    s = pd.Series(daily)
    # daily is DatetimeIndex date objects from summarize
    idx = pd.to_datetime(list(s.index))
    s.index = idx
    # month-end equity change
    eq = s  # already equity levels
    # rebuild monthly net from equity
    m = eq.groupby([eq.index.year, eq.index.month]).last()
    # approximate month nets via first-of-month baselines
    out = {}
    prev = start_eq
    for (y, mo), v in m.items():
        out[f"{y}-{mo:02d}"] = round(float(v - prev), 2)
        prev = float(v)
    return out


def null_signflip(dp, seed=7, n=500):
    x = np.asarray(dp, dtype=float)
    rng = np.random.default_rng(seed)
    nulls = np.array([(x * rng.choice([-1.0, 1.0], size=len(x))).sum() for _ in range(n)])
    real = float(x.sum())
    return {
        "real": real,
        "null_p95": float(np.quantile(nulls, 0.95)),
        "empirical_p": float(np.mean(nulls >= real)),
        "beats_p95": real > float(np.quantile(nulls, 0.95)),
    }


def main():
    os.chdir(ROOT)
    # refresh prep after extend
    if os.path.exists("prep.pkl"):
        os.remove("prep.pkl")
    B.ensure_prep()
    G = json.loads((ROOT / "genome.json").read_text())
    base = {t: E.signals(G, m["FX"]) for t, m in sim.M.items()}
    fee = int(REG["fee_bp"])
    windows = REG["windows"]

    results = {}
    attributions = {}
    for arm in REG["arms"]:
        print("arm", arm["id"], flush=True)
        S = build_S(arm, sim.M, base)
        cool = int(arm.get("cool", 24))
        arm_out = {"id": arm["id"], "kind": arm["kind"], "windows": {}}
        for wname, w in windows.items():
            o, rep, tr, daily, dp = score(S, G, w["start"], w["end"], fee, cool)
            arm_out["windows"][wname] = {
                "net": o["net"],
                "trades": o["trades"],
                "t": o["t_daily"],
                "dsr": rep.get("dsr_dsr"),
                "hit": o.get("hit"),
                "max_dd": o["max_dd"],
                "long_net": o.get("long_net"),
                "short_net": o.get("short_net"),
                "fees": o.get("fees"),
                "funding": o.get("funding"),
            }
            if wname == "heldout":
                arm_out["heldout_null"] = null_signflip(dp)
                attributions[arm["id"]] = {
                    "heldout": attribute(tr, daily),
                    "heldout_monthly": monthly_nets(daily),
                }
        results[arm["id"]] = arm_out

    # ranking tables
    def rank_window(wname):
        rows = [(aid, results[aid]["windows"][wname]["net"]) for aid in results]
        rows.sort(key=lambda x: x[1], reverse=True)
        return [{"id": a, "net": n, "rank": i + 1} for i, (a, n) in enumerate(rows)]

    s55_h = results["s55"]["windows"]["heldout"]["net"]
    arm_h = results["funding_gate_arm"]["windows"]["heldout"]["net"]
    null_ids = ["blind_long", "blind_short", "funding_carry", "shuffle_s55", "random_fire"]

    summary = {
        "question": "Do S55 or funding_gate_arm beat locked null baselines on heldout/outside/sealed?",
        "heldout_rank": rank_window("heldout"),
        "outside_rank": rank_window("outside"),
        "sealed_rank": rank_window("sealed"),
        "s55_beats_all_nulls_heldout": all(
            s55_h > results[n]["windows"]["heldout"]["net"] for n in null_ids
        ),
        "arm_beats_all_nulls_heldout": all(
            arm_h > results[n]["windows"]["heldout"]["net"] for n in null_ids
        ),
        "s55_heldout_null_signflip": results["s55"]["heldout_null"],
        "arm_heldout_null_signflip": results["funding_gate_arm"]["heldout_null"],
        "s55_dsr_heldout": results["s55"]["windows"]["heldout"]["dsr"],
        "arm_dsr_heldout": results["funding_gate_arm"]["windows"]["heldout"]["dsr"],
        "promote": False,
        "verdict": "DIAGNOSE_NO_PROMOTE",
        "note": "Attribution + null baselines only. Overlay search already failed. PROXY≠Kalshi.",
    }

    # tighten verdict language
    if summary["s55_beats_all_nulls_heldout"] and results["s55"]["heldout_null"]["beats_p95"]:
        summary["s55_vs_nulls"] = "beats_locked_nulls_and_signflip_p95_on_heldout_but_DSR_gate_still_required"
    elif summary["s55_beats_all_nulls_heldout"]:
        summary["s55_vs_nulls"] = "beats_locked_nulls_on_heldout_but_fails_signflip_p95"
    else:
        summary["s55_vs_nulls"] = "does_not_beat_all_locked_nulls_on_heldout"

    out = {
        "registry": REG,
        "summary": summary,
        "results": results,
        "attributions": attributions,
    }
    (ROOT / "diagnose.json").write_text(json.dumps(out, indent=2, default=float))
    (ROOT / "diagnose_summary.json").write_text(json.dumps(summary, indent=2, default=float))

    # charts
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), facecolor="#0f1419")
    for ax in axes.ravel():
        ax.set_facecolor("#151b22")
        ax.tick_params(colors="#aaa")
        for sp in ax.spines.values():
            sp.set_color("#333")

    ids = list(results.keys())
    colors = ["#ff8a65" if i in ("s55", "funding_gate_arm") else "#4fc3f7" for i in ids]
    for ax, wname, title in zip(
        [axes[0, 0], axes[0, 1], axes[1, 0]],
        ["heldout", "outside", "sealed"],
        ["Heldout", "Outside", "Sealed"],
    ):
        nets = [results[i]["windows"][wname]["net"] for i in ids]
        ax.barh(ids, nets, color=colors)
        ax.axvline(0, color="#666", lw=1)
        ax.set_title(f"{title} net $", color="#eee")

    # coin attribution for s55 heldout
    coins = attributions["s55"]["heldout"]["by_coin"]
    if coins:
        items = list(coins.items())[:12]
        axes[1, 1].barh([k for k, _ in items][::-1], [v for _, v in items][::-1], color="#81c784")
        axes[1, 1].axvline(0, color="#666", lw=1)
        axes[1, 1].set_title("S55 heldout PnL by coin", color="#eee")

    fig.suptitle(
        f"diagnose — {summary['s55_vs_nulls']} | promote=False",
        color="#eee",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(ROOT / "diagnose.png", dpi=140, facecolor=fig.get_facecolor())
    fig.savefig("/opt/cursor/artifacts/s55_diagnose.png", dpi=140, facecolor=fig.get_facecolor())
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
