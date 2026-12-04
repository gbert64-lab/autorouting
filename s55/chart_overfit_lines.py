"""All-line-graph comparison of Controlled Overfitting Lab + Live S55 + Hybrid on 100% Real Kalshi Data.

4 line-graph panels:
  1. Full 6-Month Cumulative Return (%) — Jun 8 to Dec 2, 2026
  2. OOS Cumulative Return (%) — Oct 1 to Dec 2, 2026 (including Meta-Labeling & Rolling Bandit lines!)
  3. Underwater Drawdown Lines (%) — Full 6 Months
  4. Rolling 30-Day Annualized Sharpe Lines — Regime Stability (Bull Jul-Sep -> Crash Oct-Nov)

Saves s55/overfit_lines.png and /opt/cursor/artifacts/s55_overfit_lines.png.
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


def trade_stream_to_daily_curve(tr_df: pd.DataFrame, mults: np.ndarray, dt_index: pd.DatetimeIndex, start_date: str, end_date: str) -> pd.Series:
    """Map trade-level multipliers onto daily equity curve (realized on trade close day) for clean line plotting."""
    days = pd.date_range(start_date, end_date, freq="1D", tz="UTC")
    # Build daily PnL increments from scaled trades
    daily_r = pd.Series(0.0, index=days)
    for k, (_, row) in enumerate(tr_df.iterrows()):
        c_day = dt_index[int(row["close_i"])].floor("1D")
        if c_day in daily_r.index:
            r_tr = float(row["net"] / row["notional"]) * float(mults[k])
            daily_r.loc[c_day] += 0.25 * r_tr  # 4-slot 25% allocation per trade
    return pd.Series(10_000.0 * np.cumprod(1.0 + daily_r.values), index=days)


def main():
    os.chdir(ROOT)
    G = json.loads((ROOT / "genome.json").read_text())
    eq0 = 10_000.0
    a, b = "2026-06-08", "2026-12-02"
    common_full = pd.date_range(a, b, freq="1D", tz="UTC")
    common_oos = pd.date_range("2026-10-01", b, freq="1D", tz="UTC")

    panel = KAS.load_bidask_panel(CL.LIVE_TOP10)
    p19 = KAS.load_bidask_panel(KAS.CRYPTO_19)
    pm3 = KAS.load_bidask_panel(CL.COMPANION_METALS)
    L, S, X, _ = sim_v2.extract_s55_signals(panel, G)
    sc = np.where(np.isfinite(panel["fr24"]), np.abs(panel["fr24"]), 0.0)
    tks = panel["tickers"]

    # 1. Base Frozen Live S55 (Full 6m)
    tr_base, eq_base, _, _ = OTI.score_cfg(panel, L, S, X, sc, a, b)
    s_base = eq_base.resample("1D").last().reindex(common_full).ffill().bfill()

    # 2. Hard Coin-Drop Overfit (drop coins negative on Train Jun8-Sep30)
    tr_trn, _, _, _ = OTI.score_cfg(panel, L, S, X, sc, a, "2026-09-30")
    by_c = tr_trn.groupby("mkt")["net"].sum()
    good_c = set(by_c[by_c > 0].index)
    mask_g = np.array([t in good_c for t in tks])[None, :]
    _, eq_drop, _, _ = OTI.score_cfg(panel, L & mask_g, S & mask_g, X, sc, a, b)
    s_drop = eq_drop.resample("1D").last().reindex(common_full).ffill().bfill()

    # 3. Single Train-Overfit Winner (stop=6%, maxhold=168)
    _, eq_single, _, _ = OTI.score_cfg(panel, L, S, X, sc, a, b, stop=0.06, maxhold=168, trail=None, vol_scale=False)
    s_single = eq_single.resample("1D").last().reindex(common_full).ffill().bfill()

    # 4. Bagged-30 Bootstrapped Overfit Ensemble (trained STRICTLY on Train Jun8-Sep30, run full 6m!)
    pool = []
    for stop in (0.08, 0.12, 0.15, 0.25):
        for mh in (72, 120, 168):
            for trail in (None, 4.0):
                for vs in (False, True):
                    _, eq_t, _, _ = OTI.score_cfg(panel, L, S, X, sc, a, "2026-09-30", maxhold=mh, stop=stop, trail=trail, vol_scale=vs)
                    _, eq_f, _, _ = OTI.score_cfg(panel, L, S, X, sc, a, b, maxhold=mh, stop=stop, trail=trail, vol_scale=vs)
                    rt = eq_t.resample("1D").last().pct_change().dropna().values
                    rf = eq_f.resample("1D").last().reindex(common_full).ffill().bfill().pct_change().fillna(0.0)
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
    bag_r_full = pd.concat([pool[j]["rf"].rename(f"b{k}") for k, j in enumerate(chosen)], axis=1).mean(axis=1)
    s_bag = pd.Series(eq0 * np.cumprod(1.0 + bag_r_full.values), index=common_full)

    # 5. Hybrid (50% Live S55 Maker + 30% XS Carry + 20% Ex-Silver Metals)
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
    dfh = pd.concat([eq_lv_mkr.resample("1D").last().rename("a"), e_xs.resample("1D").last().rename("b"), e_m3.resample("1D").last().rename("c")], axis=1, sort=True).reindex(common_full).ffill().bfill()
    ra, rb, rc = dfh["a"].pct_change().fillna(0.0), dfh["b"].pct_change().fillna(0.0), dfh["c"].pct_change().fillna(0.0)
    has_m = common_full >= pd.Timestamp("2026-09-25", tz="UTC")
    s_hyb = pd.Series(eq0 * np.cumprod(1.0 + np.where(has_m, 0.50 * ra + 0.30 * rb + 0.20 * rc, 0.65 * ra + 0.35 * rb)), index=common_full)

    # 6. OOS trade-level lines for Bandit (Shrunk 0.75-1.25x & Aggressive) + Meta-Labeling (Raw 0/1 & Shrunk Bagged)
    dt = panel["dt"]
    oos_cut = int(np.where(dt >= pd.Timestamp("2026-10-01", tz="UTC"))[0][0])
    open_i, close_i, mkts = tr_base["open_i"].values, tr_base["close_i"].values, tr_base["mkt"].values
    rets_tr = (tr_base["net"] / tr_base["notional"]).values
    # Pre-entry causal features
    feats = []
    for _, row in tr_base.iterrows():
        j = tks.index(row["mkt"])
        i = max(1, int(row["open_i"]) - 1)
        feats.append([
            1.0 if row["side"] == "long" else -1.0,
            float(panel["SP_O"][i, j]) if np.isfinite(panel["SP_O"][i, j]) else 8.0,
            float(panel["vol72"][i, j] * 1e4) if np.isfinite(panel["vol72"][i, j]) else 50.0,
            float(panel["ret24"][i, j] * 100.0) if np.isfinite(panel["ret24"][i, j]) else 0.0,
            float(panel["ret168"][i, j] * 100.0) if np.isfinite(panel["ret168"][i, j]) else 0.0,
            float(panel["fr24"][i, j] * 1e4) if np.isfinite(panel["fr24"][i, j]) else 0.0,
        ])
    X_tr = np.array(feats, dtype=float)
    y_tr = (tr_base["net"].values > 0).astype(float)

    def fit_r(Xt, yt, lam):
        mu = Xt.mean(axis=0)
        sd = np.where(Xt.std(axis=0) > 1e-8, Xt.std(axis=0), 1.0)
        Z1 = np.column_stack([np.ones(len(Xt)), (Xt - mu) / sd])
        reg = np.eye(Z1.shape[1]) * lam; reg[0, 0] = 0.0
        return mu, sd, np.linalg.solve(Z1.T @ Z1 + reg, Z1.T @ yt)

    oos_mask_tr = open_i >= oos_cut
    tr_oos_sub = tr_base[oos_mask_tr].reset_index(drop=True)
    m_base_o, m_band_sh, m_band_ag, m_meta_raw, m_meta_bag = [], [], [], [], []
    rng2 = np.random.default_rng(7)
    for k in np.where(oos_mask_tr)[0]:
        m_base_o.append(1.0)
        # Bandit (past 45d closed coin trades)
        past = np.where((mkts == mkts[k]) & (close_i <= open_i[k] - 1) & (close_i >= open_i[k] - 1080))[0]
        if len(past) < 2:
            m_band_sh.append(1.0); m_band_ag.append(1.0)
        else:
            ps = float(np.sum(rets_tr[past]))
            m_band_sh.append(0.75 if ps < 0 else 1.25)
            m_band_ag.append(0.0 if ps < 0 else 1.5)
        # Meta-labeling (24h purged closed trades)
        avail = np.where(close_i <= open_i[k] - 24)[0]
        if len(avail) < 20:
            m_meta_raw.append(1.0); m_meta_bag.append(1.0)
        else:
            mu, sd, w = fit_r(X_tr[avail], y_tr[avail], 0.01)
            p_ov = float(np.clip(w[0] + np.dot(w[1:], (X_tr[k] - mu) / sd), 0.05, 0.95))
            m_meta_raw.append(1.0 if p_ov >= 0.55 else 0.0)
            pbs = []
            for _ in range(30):
                bi = rng2.choice(avail, size=len(avail), replace=True)
                mb, sb, wb = fit_r(X_tr[bi], y_tr[bi], 25.0)
                pbs.append(float(np.clip(wb[0] + np.dot(wb[1:], (X_tr[k] - mb) / sb), 0.05, 0.95)))
            pb = float(np.mean(pbs))
            m_meta_bag.append(0.5 + 0.5 * float(np.clip(0.5 + (pb - 0.35) * 1.5, 0.5, 1.25)))

    s_o_base_tr = trade_stream_to_daily_curve(tr_oos_sub, np.array(m_base_o), dt, "2026-10-01", b)
    s_o_band_sh = trade_stream_to_daily_curve(tr_oos_sub, np.array(m_band_sh), dt, "2026-10-01", b)
    s_o_band_ag = trade_stream_to_daily_curve(tr_oos_sub, np.array(m_band_ag), dt, "2026-10-01", b)
    s_o_meta_raw = trade_stream_to_daily_curve(tr_oos_sub, np.array(m_meta_raw), dt, "2026-10-01", b)
    s_o_meta_bag = trade_stream_to_daily_curve(tr_oos_sub, np.array(m_meta_bag), dt, "2026-10-01", b)

    # BTC benchmark
    W_btc = np.zeros((len(p19["ts"]), len(p19["tickers"])))
    W_btc[:, p19["tickers"].index("KXBTCPERP")] = 1.0
    e_btc, _ = sim_v2.run_weights(p19, W_btc, a, b, fee_bp=4.5, start_eq=eq0, rebal_every=24)
    s_btc = e_btc.resample("1D").last().reindex(common_full).ffill().bfill()

    # Plot 4 pure LINE GRAPH panels!
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10), facecolor="#0f1419")
    for ax in axes.ravel():
        ax.set_facecolor("#151b22")
        ax.tick_params(colors="#ccc", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#333")
        ax.grid(color="#242e3a", lw=0.6, alpha=0.75)

    full_lines = [
        ("Frozen Live S55 (Base)", s_base, "#ff8a65", 2.4, "-"),
        ("Single Overfit (6% stop)", s_single, "#ffd54f", 1.9, "--"),
        ("Bagged-30 Overfit Ensemble", s_bag, "#66bb6a", 2.6, "-"),
        ("Hybrid (50% Live + 30% XS + 20% Metals)", s_hyb, "#4fc3f7", 2.3, "-"),
        ("Hard Coin-Drop Overfit (Trap!)", s_drop, "#ce93d8", 1.8, ":"),
        ("BTC Buy & Hold (Kalshi)", s_btc, "#78909c", 1.3, "-."),
    ]

    # Panel 1: Full 6-Month Cumulative Return Line Graph
    for lbl, s, col, lw, ls in full_lines:
        r_end = (s.iloc[-1] / s.iloc[0] - 1.0) * 100.0
        axes[0, 0].plot(s.index, (s / s.iloc[0] - 1.0) * 100.0, color=col, lw=lw, ls=ls, label=f"{lbl} ({r_end:+.0f}%)")
    axes[0, 0].axvline(pd.Timestamp("2026-10-01", tz="UTC"), color="#ef5350", ls="--", lw=1.0, alpha=0.8)
    axes[0, 0].axhline(0, color="#555", lw=0.8)
    axes[0, 0].set_ylabel("Cumulative Return (%)", color="#ddd")
    axes[0, 0].set_title("1. Full 6-Month Return Lines (Jun 8 - Dec 2, Real Kalshi)", color="#eee", fontweight="bold")
    axes[0, 0].legend(facecolor="#1a222c", labelcolor="#eee", fontsize=7.6, loc="upper left")

    # Panel 2: OOS Zoom Line Graph (ALL Overfitting Methods Compared on Oct 1 - Dec 2!)
    oos_lines = [
        ("Base Live S55 (Equal Slot)", s_o_base_tr, "#ff8a65", 2.2, "-"),
        ("Shrunk Rolling Bandit (0.75x-1.25x)", s_o_band_sh, "#66bb6a", 2.6, "-"),
        ("Aggressive Chase Bandit (0x/1.5x)", s_o_band_ag, "#ffd54f", 1.8, "--"),
        ("Bagged-30 Overfit (Full Path)", s_bag.loc["2026-10-01":], "#4fc3f7", 2.2, "-"),
        ("Shrunk Bagged Meta-Sizer", s_o_meta_bag, "#26a69a", 1.7, "-."),
        ("Raw Overfit 0/1 Meta-Filter", s_o_meta_raw, "#ef5350", 1.8, "--"),
        ("Hard Coin-Drop Overfit", s_drop.loc["2026-10-01":], "#ce93d8", 1.8, ":"),
    ]
    for lbl, s, col, lw, ls in oos_lines:
        r_end = (s.iloc[-1] / s.iloc[0] - 1.0) * 100.0
        axes[0, 1].plot(s.index, (s / s.iloc[0] - 1.0) * 100.0, color=col, lw=lw, ls=ls, label=f"{lbl} ({r_end:+.1f}%)")
    axes[0, 1].axhline(0, color="#555", lw=0.8)
    axes[0, 1].set_ylabel("OOS Return from Oct 1 (%)", color="#ddd")
    axes[0, 1].set_title("2. Out-of-Sample Lines: Every Overfitting Method (Oct 1 - Dec 2)", color="#eee", fontweight="bold")
    axes[0, 1].legend(facecolor="#1a222c", labelcolor="#eee", fontsize=7.4, loc="upper left")

    # Panel 3: Underwater Drawdown Line Graph (Full 6 Months)
    for lbl, s, col, lw, ls in full_lines:
        if "BTC" in lbl:
            continue
        dd = (s / s.cummax() - 1.0) * 100.0
        axes[1, 0].plot(s.index, dd, color=col, lw=lw, ls=ls, label=f"{lbl} (Max {dd.min():.1f}%)")
    axes[1, 0].axvline(pd.Timestamp("2026-10-01", tz="UTC"), color="#ef5350", ls="--", lw=1.0, alpha=0.8)
    axes[1, 0].set_ylabel("Drawdown from Peak (%)", color="#ddd")
    axes[1, 0].set_title("3. Underwater Drawdown Lines (Risk & Survival)", color="#eee", fontweight="bold")
    axes[1, 0].legend(facecolor="#1a222c", labelcolor="#eee", fontsize=7.5, loc="lower left")

    # Panel 4: Rolling 30-Day Annualized Sharpe Line Graph
    for lbl, s, col, lw, ls in full_lines:
        if "BTC" in lbl:
            continue
        r = s.pct_change()
        roll_sh = (r.rolling(30).mean() / r.rolling(30).std(ddof=1)) * math.sqrt(365.0)
        roll_sh = roll_sh.clip(-8.0, 12.0)
        axes[1, 1].plot(roll_sh.index, roll_sh, color=col, lw=lw, ls=ls, label=lbl)
    axes[1, 1].axvline(pd.Timestamp("2026-10-01", tz="UTC"), color="#ef5350", ls="--", lw=1.0, alpha=0.8)
    axes[1, 1].axhline(0, color="#666", lw=0.9)
    axes[1, 1].set_ylabel("Rolling 30-Day Annualized Sharpe", color="#ddd")
    axes[1, 1].set_title("4. Rolling 30-Day Sharpe Lines (Bull Jul-Sep vs Crash Oct-Nov)", color="#eee", fontweight="bold")
    axes[1, 1].legend(facecolor="#1a222c", labelcolor="#eee", fontsize=7.5, loc="upper left")

    fig.suptitle("Controlled Overfitting Lab — Full Line-Graph Comparison (100% Real Kalshi Data)", color="#eee", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ROOT / "overfit_lines.png", dpi=145, facecolor=fig.get_facecolor())
    fig.savefig("/opt/cursor/artifacts/s55_overfit_lines.png", dpi=145, facecolor=fig.get_facecolor())
    print("Saved s55/overfit_lines.png and /opt/cursor/artifacts/s55_overfit_lines.png")


if __name__ == "__main__":
    main()
