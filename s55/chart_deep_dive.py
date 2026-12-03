"""4-Panel Visual Deep Dive on Live S55 & Real Kalshi Market Structure.

  1. Per-Coin Equity Curves (all 10 Live S55 coins over Jun 8 - Dec 2, 2026)
  2. Monthly Return Heatmap (Live S55, Bagged-30, Hybrid, S7 Master, BTC)
  3. Trade-Level MFE (Peak Unrealized Gain) vs. Realized Return Scatter (exit giveback visual)
  4. Live Kalshi Orderbook Liquidity Depth Curves (0 to 150 bp from mid, showing SILVER's air pocket)

Saves s55/kalshi_deep_dive.png and /opt/cursor/artifacts/s55_kalshi_deep_dive.png.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_live_s55 as CL
import kalshi_alpha_suite as KAS
import overfit_to_improve as OTI
import s55_v2_lab as V2L
import sim_v2

ROOT = Path(__file__).resolve().parent


def main():
    os.chdir(ROOT)
    G = json.loads((ROOT / "genome.json").read_text())
    eq0 = 10_000.0
    a, b = "2026-06-08", "2026-12-02"
    common = pd.date_range(a, b, freq="1D", tz="UTC")

    panel = KAS.load_bidask_panel(CL.LIVE_TOP10)
    p19 = KAS.load_bidask_panel(KAS.CRYPTO_19)
    pm3 = KAS.load_bidask_panel(CL.COMPANION_METALS)
    L, S, X, _ = sim_v2.extract_s55_signals(panel, G)
    sc = np.where(np.isfinite(panel["fr24"]), np.abs(panel["fr24"]), 0.0)
    tks = panel["tickers"]
    dt = panel["dt"]

    # Run Live S55 full 6mo
    tr_lv, eq_lv, _, _ = OTI.score_cfg(panel, L, S, X, sc, a, b)
    s_lv = eq_lv.resample("1D").last().reindex(common).ffill().bfill()

    # Build Bagged-30 full curve
    pool = []
    for stop in (0.08, 0.12, 0.15, 0.25):
        for mh in (72, 120, 168):
            for trail in (None, 4.0):
                for vs in (False, True):
                    _, eq_t, _, _ = OTI.score_cfg(panel, L, S, X, sc, a, "2026-09-30", maxhold=mh, stop=stop, trail=trail, vol_scale=vs)
                    _, eq_f, _, _ = OTI.score_cfg(panel, L, S, X, sc, a, b, maxhold=mh, stop=stop, trail=trail, vol_scale=vs)
                    rt = eq_t.resample("1D").last().pct_change().dropna().values
                    rf = eq_f.resample("1D").last().reindex(common).ffill().bfill().pct_change().fillna(0.0)
                    pool.append({"rt": rt, "rf": rf})
    rng = np.random.default_rng(42)
    n_days = len(pool[0]["rt"])
    block = 10
    n_blocks = (n_days + block - 1) // block
    chosen = []
    for _ in range(30):
        starts = rng.integers(0, max(1, n_days - block), size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n_days]
        best_j, best_sh = 0, -1e9
        for j, item in enumerate(pool):
            r = item["rt"][idx]
            sd = float(np.std(r, ddof=1))
            sh = (float(np.mean(r)) / sd * math.sqrt(365.0)) if sd > 1e-12 else -99.0
            if sh > best_sh:
                best_sh, best_j = sh, j
        chosen.append(best_j)
    bag_r = pd.concat([pool[j]["rf"].rename(f"b{k}") for k, j in enumerate(chosen)], axis=1).mean(axis=1)
    s_bag = pd.Series(eq0 * np.cumprod(1.0 + bag_r.values), index=common)

    # Hybrid & BTC
    _, eq_lv_mkr, _, _ = OTI.score_cfg(panel, L, S, X, sc, a, b, maker=True)
    W_xs_raw = V2L.build_xs_carry_mom_weights(p19, k=4)
    a7 = 1.0 - 0.5 ** (1.0 / (7 * 24.0))
    W_xs7 = np.zeros_like(W_xs_raw)
    for i in range(1, len(W_xs_raw)):
        W_xs7[i] = (1.0 - a7) * W_xs7[i - 1] + a7 * W_xs_raw[i]
        g = np.sum(np.abs(W_xs7[i]))
        if g > 1.0:
            W_xs7[i] /= g
    e_xs, _ = sim_v2.run_weights(p19, W_xs7, a, b, fee_bp=2.0, start_eq=eq0, rebal_every=24)
    W_m3 = KAS.build_metals_trend_carry_weights(pm3)
    e_m3, _ = sim_v2.run_weights(pm3, W_m3, "2026-09-24", b, fee_bp=4.4, start_eq=eq0, rebal_every=24)
    dfh = pd.concat([eq_lv_mkr.resample("1D").last().rename("a"), e_xs.resample("1D").last().rename("b"), e_m3.resample("1D").last().rename("c")], axis=1, sort=True).reindex(common).ffill().bfill()
    ra, rb, rc = dfh["a"].pct_change().fillna(0.0), dfh["b"].pct_change().fillna(0.0), dfh["c"].pct_change().fillna(0.0)
    has_m = common >= pd.Timestamp("2026-09-25", tz="UTC")
    s_hyb = pd.Series(eq0 * np.cumprod(1.0 + np.where(has_m, 0.50 * ra + 0.30 * rb + 0.20 * rc, 0.65 * ra + 0.35 * rb)), index=common)
    s_xs = e_xs.resample("1D").last().reindex(common).ffill().bfill()

    W_btc = np.zeros((len(p19["ts"]), len(p19["tickers"])))
    W_btc[:, p19["tickers"].index("KXBTCPERP")] = 1.0
    e_btc, _ = sim_v2.run_weights(p19, W_btc, a, b, fee_bp=4.5, start_eq=eq0, rebal_every=24)
    s_btc = e_btc.resample("1D").last().reindex(common).ffill().bfill()

    # Load live Kalshi orderbook depth summary from kalshi_explore.json
    ke = json.loads((ROOT / "kalshi_explore.json").read_text())

    # Compute trade MFE vs Realized Return (%)
    H, Lo = panel["H"], panel["L"]
    mfe_pct, real_pct, is_stop = [], [], []
    for _, row in tr_lv.iterrows():
        j = tks.index(row["mkt"])
        i0, i1 = int(row["open_i"]), int(row["close_i"])
        if row["side"] == "long":
            best = float(np.nanmax(H[i0:i1 + 1, j]))
            mfe = (best / row["entry"] - 1.0) * 100.0
        else:
            best = float(np.nanmin(Lo[i0:i1 + 1, j]))
            mfe = (1.0 - best / row["entry"]) * 100.0
        mfe_pct.append(max(0.0, mfe))
        real_pct.append(float(row["net"] / row["notional"] * 100.0))
        is_stop.append(row["reason"] == "stop")

    # Build 4-panel visual deep dive
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10), facecolor="#0f1419")
    for ax in axes.ravel():
        ax.set_facecolor("#151b22")
        ax.tick_params(colors="#ccc", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#333")
        ax.grid(color="#242e3a", lw=0.6, alpha=0.7)

    # Panel 1: Per-Coin Cumulative PnL Lines (all 10 Live S55 coins!)
    coin_colors = {
        "KXSUIPERP": "#66bb6a", "KXLINKPERP": "#4fc3f7", "KXAAVEPERP": "#ffd54f",
        "KXNEARPERP": "#ce93d8", "KXXRPPERP": "#26a69a", "KXETHPERP": "#81d4fa",
        "KXSILVERPERP": "#e0e0e0", "KXSOLPERP": "#ffab91", "KXBCHPERP": "#90a4ae",
        "KXZECPERP": "#ef5350",
    }
    by_coin_end = tr_lv.groupby("mkt")["net"].sum().sort_values(ascending=False)
    for mkt in by_coin_end.index:
        sub = tr_lv[tr_lv["mkt"] == mkt]
        daily_pnl = pd.Series(0.0, index=common)
        for _, r in sub.iterrows():
            cd = dt[int(r["close_i"])].floor("1D")
            if cd in daily_pnl.index:
                daily_pnl.loc[cd] += float(r["net"])
        cum = daily_pnl.cumsum()
        nm = mkt.replace("KX", "").replace("PERP", "")
        lw = 2.5 if nm in ("SUI", "LINK", "SILVER", "ZEC") else 1.5
        axes[0, 0].plot(cum.index, cum.values, color=coin_colors.get(mkt, "#ccc"), lw=lw, label=f"{nm} ({by_coin_end[mkt]:+,.0f} USD)")
    axes[0, 0].axhline(0, color="#666", lw=0.9)
    axes[0, 0].axvline(pd.Timestamp("2026-10-01", tz="UTC"), color="#ef5350", ls="--", lw=0.9, alpha=0.7)
    axes[0, 0].set_ylabel("Cumulative Realized PnL (USD on 10k book)", color="#ddd")
    axes[0, 0].set_title("1. Live S55 Cumulative PnL by Coin (9 of 10 Positive; ZEC Only Drag)", color="#eee", fontweight="bold")
    axes[0, 0].legend(facecolor="#1a222c", labelcolor="#eee", fontsize=7.3, ncol=2, loc="upper left")

    # Panel 2: Monthly Return Heatmap (Jun - Dec 2026)
    hm_strats = [
        ("Live S55 (Top-10)", s_lv),
        ("Bagged-30 Overfit", s_bag),
        ("Hybrid (Live+XS+Mt)", s_hyb),
        ("XS Carry (Mkr)", s_xs),
        ("BTC Buy & Hold", s_btc),
    ]
    months = sorted(set(common.tz_localize(None).to_period("M")))
    mat = np.zeros((len(hm_strats), len(months)))
    for ri, (sname, s) in enumerate(hm_strats):
        prev = float(s.iloc[0])
        ml = s.index.tz_localize(None).to_period("M")
        for ci, mo in enumerate(months):
            grp = s[ml == mo]
            if len(grp):
                end_v = float(grp.iloc[-1])
                mat[ri, ci] = (end_v / prev - 1.0) * 100.0
                prev = end_v
    axes[0, 1].grid(False)
    axes[0, 1].imshow(mat, aspect="auto", cmap="RdYlGn", vmin=-25, vmax=25)
    axes[0, 1].set_yticks(range(len(hm_strats)))
    axes[0, 1].set_yticklabels([k for k, _ in hm_strats], color="#ddd", fontsize=8.5)
    axes[0, 1].set_xticks(range(len(months)))
    axes[0, 1].set_xticklabels([str(m) for m in months], color="#ddd", fontsize=8.5)
    for ri in range(len(hm_strats)):
        for ci in range(len(months)):
            axes[0, 1].text(ci, ri, f"{mat[ri, ci]:+.1f}%", ha="center", va="center", color="#111", fontsize=8, fontweight="bold")
    axes[0, 1].set_title("2. Monthly Return Heatmap (Real Kalshi, Jun - Dec 2026)", color="#eee", fontweight="bold")

    # Panel 3: Trade MFE (Peak Unrealized Gain) vs. Realized Return Scatter
    mfe_a, real_a, stop_a = np.array(mfe_pct), np.array(real_pct), np.array(is_stop)
    axes[1, 0].scatter(mfe_a[~stop_a], real_a[~stop_a], c="#66bb6a", alpha=0.8, s=42, label="Normal Exit / Maxhold")
    axes[1, 0].scatter(mfe_a[stop_a], real_a[stop_a], c="#ef5350", marker="x", s=65, lw=2.0, label="15% Protective Stop")
    mx = max(50.0, float(mfe_a.max()))
    axes[1, 0].plot([0, mx], [0, mx], color="#ffd54f", ls="--", lw=1.1, label="Perfect MFE Exit (0% giveback)")
    axes[1, 0].axhline(0, color="#666", lw=0.8)
    axes[1, 0].set_xlabel("Peak Unrealized Gain During Trade — MFE (%)", color="#ddd")
    axes[1, 0].set_ylabel("Final Realized Trade Return (%)", color="#ddd")
    axes[1, 0].set_title("3. Live S55 Exit Giveback: Peak Gain (MFE) vs Final Return", color="#eee", fontweight="bold")
    axes[1, 0].legend(facecolor="#1a222c", labelcolor="#eee", fontsize=8, loc="upper left")

    # Panel 4: Live Kalshi Orderbook Depth Curves (0 -> 10 -> 50 -> 150 bp from mid, log scale!)
    ob = ke["orderbooks"]
    dists = [1, 10, 50, 150]
    ob_lines = [
        ("BTC (0.5bp sp)", "KXBTCPERP", "#ffd54f", 2.2),
        ("ETH (0.6bp sp)", "KXETHPERP", "#4fc3f7", 2.2),
        ("GOLD (1.6bp sp)", "KXGOLDPERP", "#ffb74d", 2.0),
        ("NVDA (2.7bp sp)", "KXNVDAPERP", "#ce93d8", 1.8),
        ("NEAR (8.2bp sp)", "KXNEARPERP", "#26a69a", 1.8),
        ("SILVER (3.6bp sp — Air Pocket!)", "KXSILVERPERP", "#ef5350", 2.8),
    ]
    for lbl, tk, col, lw in ob_lines:
        if tk not in ob or "bbo_bid_usd" not in ob[tk]:
            continue
        b = ob[tk]
        # Total two-sided cumulative depth at BBO, ±10bp, ±50bp, ±150bp
        ys = [
            max(1.0, b["bbo_bid_usd"] + b["bbo_ask_usd"]) / 1e3,
            max(1.0, b["depth_10bp_bid_usd"] + b["depth_10bp_ask_usd"]) / 1e3,
            max(1.0, b["depth_50bp_bid_usd"] + b["depth_50bp_ask_usd"]) / 1e3,
            max(1.0, b["depth_150bp_bid_usd"] + b["depth_150bp_ask_usd"]) / 1e3,
        ]
        axes[1, 1].plot(dists, ys, "o-", color=col, lw=lw, label=lbl)
    axes[1, 1].set_yscale("log")
    axes[1, 1].set_xticks(dists)
    axes[1, 1].set_xticklabels(["BBO", "±10bp", "±50bp", "±150bp"], color="#ddd")
    axes[1, 1].set_ylabel("Cumulative Two-Sided Depth (USD Thousands, log)", color="#ddd")
    axes[1, 1].set_title("4. Live Kalshi L2 Book Depth Profile (Why SILVER Sweeps)", color="#eee", fontweight="bold")
    axes[1, 1].legend(facecolor="#1a222c", labelcolor="#eee", fontsize=7.6, loc="lower right")

    fig.suptitle("Kalshi Perpetuals Visual Deep Dive — Coins, Monthly Consistency, Exit Giveback & Live L2 Depth", color="#eee", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ROOT / "kalshi_deep_dive.png", dpi=145, facecolor=fig.get_facecolor())
    fig.savefig("/opt/cursor/artifacts/s55_kalshi_deep_dive.png", dpi=145, facecolor=fig.get_facecolor())
    print("Saved s55/kalshi_deep_dive.png and /opt/cursor/artifacts/s55_kalshi_deep_dive.png")


if __name__ == "__main__":
    main()
