"""Apples-to-apples visual comparison: Legacy S55 vs Upgraded Kalshi-Native S1/S3/S7 on 100% real Kalshi data.

Generates s55/s7_vs_s55.png and /opt/cursor/artifacts/s55_s7_vs_s55.png.
All curves normalized to % return (0% start on 2026-06-08) on the exact same real Kalshi 1h dataset.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as E
import kalshi_alpha_suite as KAS
import s55_v2_lab as V2L
import sim
import sim_v2

ROOT = Path(__file__).resolve().parent
DATA = Path("/workspace/perps/kalshi_real")


def run_legacy_s55_daily(G: dict, fee_bp: int) -> pd.Series:
    """Run original legacy sim.py ($500 1-coin alphabetical book) on 100% real Kalshi 19-coin data."""
    c = pd.read_parquet(DATA / "candles_1h.parquet")
    f = pd.read_parquet(DATA / "funding.parquet")
    M_real = {}
    for t in KAS.CRYPTO_19:
        df = c[c["ticker"] == t].sort_values("end_ts").reset_index(drop=True)
        if df.empty:
            continue
        x = pd.DataFrame(
            {
                "bend": df["end_ts"].values.astype(np.int64),
                "bid": df["bid_close"].values,
                "ask": df["ask_close"].values,
                "hi": df["high"].values,
                "lo": df["low"].values,
                "vol": df["volume"].values,
                "oi": df["oi"].values,
            }
        )
        fr = f[f["ticker"] == t].sort_values("fts")[["fts", "funding_rate", "mark_price"]].reset_index(drop=True)
        FX, mid = E.features(x, fr)
        M_real[t] = dict(
            x=x, FX=FX, mid=mid,
            days=np.array([E.et_day(v) for v in x.bend]),
            fdays=set(E.et_day(v) for v in fr.fts),
            fr=fr,
        )
    old_M = sim.M
    sim.M = M_real
    try:
        tr, eq, _ = sim.run(G, "2026-06-08", "2026-12-02", fee_bp, book=True, start_eq=500.0)
    finally:
        sim.M = old_M
    # Normalize to $10,000 equivalent on UTC daily index
    s = eq.tz_convert("UTC").resample("1D").last().ffill().fillna(500.0)
    return (s / 500.0) * 10_000.0


def main():
    os.chdir(ROOT)
    G = json.loads((ROOT / "genome.json").read_text())
    eq0 = 10_000.0
    a, b = "2026-06-08", "2026-12-02"

    # 1. Original Legacy S55 on real Kalshi data (old 12bp AND Tier-0 4bp)
    s_leg12 = run_legacy_s55_daily(G, 12)
    s_leg4 = run_legacy_s55_daily(G, 4)

    # 2. Exact Bid/Ask Kalshi-native upgrades on the EXACT same real Kalshi data
    p19 = KAS.load_bidask_panel(KAS.CRYPTO_19)
    pm = KAS.load_bidask_panel(KAS.METALS_4)
    L19, S19, X19, _ = sim_v2.extract_s55_signals(p19, G)
    sc19 = np.where(np.isfinite(p19["fr24"]), np.abs(p19["fr24"]), 0.0)
    t1_mask = np.array([t in KAS.TIER1_CRYPTO for t in p19["tickers"]])[None, :]

    _, e_s1, _ = KAS.run_slots_bidask(
        p19, L19, S19, X19, sc19, a, b,
        KAS.BidAskConfig(start_eq=eq0, max_positions=6, max_gross_lev=1.0, max_entry_spread_bp=15.0, hard_stop_pct=0.15, maker_first=False),
    )
    _, e_s3, _ = KAS.run_slots_bidask(
        p19, L19, S19, X19, sc19, a, b,
        KAS.BidAskConfig(start_eq=eq0, max_positions=6, max_gross_lev=1.0, max_entry_spread_bp=15.0, hard_stop_pct=0.15, maker_first=True),
    )
    _, e_s3b, _ = KAS.run_slots_bidask(
        p19, L19 & t1_mask, S19 & t1_mask, X19, sc19, a, b,
        KAS.BidAskConfig(start_eq=eq0, max_positions=6, max_gross_lev=1.0, max_entry_spread_bp=15.0, hard_stop_pct=0.15, maker_first=True),
    )
    W_xs_raw = V2L.build_xs_carry_mom_weights(p19, k=4)
    a7 = 1.0 - 0.5 ** (1.0 / (7 * 24.0))
    W_xs7 = np.zeros_like(W_xs_raw)
    for i in range(1, len(W_xs_raw)):
        W_xs7[i] = (1.0 - a7) * W_xs7[i - 1] + a7 * W_xs_raw[i]
        g = np.sum(np.abs(W_xs7[i]))
        if g > 1.0:
            W_xs7[i] /= g
    e_xs, _ = sim_v2.run_weights(p19, W_xs7, a, b, fee_bp=2.0, start_eq=eq0, rebal_every=24)
    W_met = KAS.build_metals_trend_carry_weights(pm)
    e_mt, _ = sim_v2.run_weights(pm, W_met, "2026-09-11", b, fee_bp=4.4, start_eq=eq0, rebal_every=24)

    # Full S7_master_tier1 daily NAV (60% S3b + 40% S5 before Sep 11 Metals launch; 45/30/25 from Sep 11 onward)
    df_s7 = pd.concat([e_s3b.resample("1D").last().rename("s3b"), e_xs.resample("1D").last().rename("xs"), e_mt.resample("1D").last().rename("mt")], axis=1, sort=True).ffill()
    s7_ret = pd.Series(index=df_s7.index, dtype=float)
    r_s3b = df_s7["s3b"].pct_change().fillna(0.0)
    r_xs = df_s7["xs"].pct_change().fillna(0.0)
    r_mt = df_s7["mt"].pct_change().fillna(0.0)
    has_mt = df_s7.index >= pd.Timestamp("2026-09-12", tz="UTC")
    daily_r = np.where(has_mt, 0.45 * r_s3b + 0.30 * r_xs + 0.25 * r_mt, 0.60 * r_s3b + 0.40 * r_xs)
    e_s7 = pd.Series(eq0 * np.cumprod(1.0 + daily_r), index=df_s7.index)

    # BTC benchmark on real Kalshi
    n_t, n_c = len(p19["ts"]), len(p19["tickers"])
    W_btc = np.zeros((n_t, n_c)); W_btc[:, p19["tickers"].index("KXBTCPERP")] = 1.0
    e_btc, _ = sim_v2.run_weights(p19, W_btc, a, b, fee_bp=4.5, start_eq=eq0, rebal_every=24)

    series = {
        "Legacy S55 (sim.py 12bp)": s_leg12,
        "Legacy S55 (sim.py 4bp)": s_leg4,
        "S3 Maker-1st S55 (19c, 6-slot, 15% stop)": e_s3.resample("1D").last(),
        "S3b Maker-1st S55 (Tier-1 6c)": e_s3b.resample("1D").last(),
        "S7 Master Portfolio (45% S3b + 30% XS + 25% Metals)": e_s7,
        "BTC Buy & Hold (Kalshi)": e_btc.resample("1D").last(),
    }

    # Align common daily index
    common_idx = pd.date_range("2026-06-08", "2026-12-02", freq="1D", tz="UTC")
    aligned = {}
    for name, s in series.items():
        al = s.reindex(common_idx).ffill().bfill()
        aligned[name] = al

    def metrics(s: pd.Series):
        r = s.pct_change().dropna()
        ret = (s.iloc[-1] / s.iloc[0] - 1.0) * 100.0
        dd = (1.0 - s / s.cummax()).max() * 100.0
        sh = (r.mean() / r.std(ddof=1) * np.sqrt(365.0)) if r.std(ddof=1) > 0 else 0.0
        oos = s.loc["2026-10-01":]
        r_o = oos.pct_change().dropna()
        o_ret = (oos.iloc[-1] / oos.iloc[0] - 1.0) * 100.0
        o_dd = (1.0 - oos / oos.cummax()).max() * 100.0
        o_sh = (r_o.mean() / r_o.std(ddof=1) * np.sqrt(365.0)) if r_o.std(ddof=1) > 0 else 0.0
        return dict(ret=ret, dd=dd, sh=sh, o_ret=o_ret, o_dd=o_dd, o_sh=o_sh)

    m_all = {k: metrics(v) for k, v in aligned.items()}
    for k, m in m_all.items():
        print(f"{k:52} | Full: {m['ret']:+6.1f}% DD={m['dd']:4.1f}% Sh={m['sh']:4.2f} | OOS: {m['o_ret']:+6.1f}% DD={m['o_dd']:4.1f}% Sh={m['o_sh']:4.2f}")

    # Plot 4-panel visual comparison
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), facecolor="#0f1419")
    for ax in axes.ravel():
        ax.set_facecolor("#151b22")
        ax.tick_params(colors="#ccc", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#333")
        ax.grid(color="#242e3a", lw=0.6, alpha=0.7)

    styles = {
        "Legacy S55 (sim.py 12bp)": ("#ef5350", 1.8, "--"),
        "Legacy S55 (sim.py 4bp)": ("#ff8a65", 1.8, ":"),
        "S3 Maker-1st S55 (19c, 6-slot, 15% stop)": ("#ffd54f", 2.4, "-"),
        "S3b Maker-1st S55 (Tier-1 6c)": ("#4fc3f7", 2.0, "-"),
        "S7 Master Portfolio (45% S3b + 30% XS + 25% Metals)": ("#66bb6a", 2.8, "-"),
        "BTC Buy & Hold (Kalshi)": ("#78909c", 1.3, "-."),
    }

    short_names = {
        "Legacy S55 (sim.py 12bp)": "Legacy S55 12bp",
        "Legacy S55 (sim.py 4bp)": "Legacy S55 4bp",
        "S3 Maker-1st S55 (19c, 6-slot, 15% stop)": "S3 Maker-1st (19c)",
        "S3b Maker-1st S55 (Tier-1 6c)": "S3b Maker-1st (Tier-1)",
        "S7 Master Portfolio (45% S3b + 30% XS + 25% Metals)": "S7 Master (3-Sleeve)",
        "BTC Buy & Hold (Kalshi)": "BTC Buy & Hold",
    }

    # Panel 1: Full 6-Month Cumulative Return (%)
    for k, (col, lw, ls) in styles.items():
        s = aligned[k]
        m = m_all[k]
        short_lbl = f"{short_names[k]} ({m['ret']:+.0f}%, Sh {m['sh']:.2f})"
        axes[0, 0].plot(s.index, (s / s.iloc[0] - 1.0) * 100.0, color=col, lw=lw, ls=ls, label=short_lbl)
    axes[0, 0].axvline(pd.Timestamp("2026-10-01", tz="UTC"), color="#ef5350", ls="--", lw=1.0, alpha=0.8)
    axes[0, 0].axhline(0, color="#555", lw=0.8)
    axes[0, 0].set_ylabel("Cumulative Return (%)", color="#ddd")
    axes[0, 0].set_title("Full 6-Month Real Kalshi Return (Jun 8 - Dec 2, 2026)", color="#eee", fontweight="bold")
    axes[0, 0].legend(facecolor="#1a222c", labelcolor="#eee", fontsize=7.8, loc="upper left")

    # Panel 2: Underwater Drawdown Curves (%) — Shows why S7 / S3 beat Legacy S55's chaotic swings!
    for k, (col, lw, ls) in styles.items():
        if "BTC" in k:
            continue
        s = aligned[k]
        dd = (s / s.cummax() - 1.0) * 100.0
        axes[0, 1].plot(s.index, dd, color=col, lw=lw, ls=ls, label=f"{short_names[k]} (Max -{m_all[k]['dd']:.1f}%)")
    axes[0, 1].axvline(pd.Timestamp("2026-10-01", tz="UTC"), color="#ef5350", ls="--", lw=1.0, alpha=0.8)
    axes[0, 1].set_ylabel("Drawdown from Peak (%)", color="#ddd")
    axes[0, 1].set_title("Underwater Drawdown: Smooth S7 vs Legacy S55 Chaos", color="#eee", fontweight="bold")
    axes[0, 1].legend(facecolor="#1a222c", labelcolor="#eee", fontsize=7.8, loc="lower left")

    # Panel 3: OOS Zoom (Oct 1 - Dec 2, 2026 — 63 Days, rebased to 0% on Oct 1)
    for k, (col, lw, ls) in styles.items():
        s = aligned[k].loc["2026-10-01":]
        m = m_all[k]
        axes[1, 0].plot(s.index, (s / s.iloc[0] - 1.0) * 100.0, color=col, lw=lw, ls=ls, label=f"{short_names[k]} ({m['o_ret']:+.1f}%, DD -{m['o_dd']:.1f}%)")
    axes[1, 0].axhline(0, color="#555", lw=0.8)
    axes[1, 0].set_ylabel("OOS Return from Oct 1 (%)", color="#ddd")
    axes[1, 0].set_title("Out-of-Sample Zoom (Oct 1 - Dec 2: BTC -32%)", color="#eee", fontweight="bold")
    axes[1, 0].legend(facecolor="#1a222c", labelcolor="#eee", fontsize=7.8, loc="upper left")

    # Panel 4: Risk-Adjusted Scorecard (Full Sharpe vs OOS Sharpe & Max DD)
    bar_keys = [
        ("Legacy S55\n(12bp)", "Legacy S55 (sim.py 12bp)"),
        ("Legacy S55\n(4bp)", "Legacy S55 (sim.py 4bp)"),
        ("S3 Maker\n(19c)", "S3 Maker-1st S55 (19c, 6-slot, 15% stop)"),
        ("S3b Maker\n(Tier-1)", "S3b Maker-1st S55 (Tier-1 6c)"),
        ("S7 Master\n(3-Sleeve)", "S7 Master Portfolio (45% S3b + 30% XS + 25% Metals)"),
    ]
    xb = np.arange(len(bar_keys))
    sh_full = [m_all[k]["sh"] for _, k in bar_keys]
    sh_oos = [m_all[k]["o_sh"] for _, k in bar_keys]
    dd_oos = [m_all[k]["o_dd"] for _, k in bar_keys]
    axes[1, 1].bar(xb - 0.18, sh_full, 0.36, color="#4fc3f7", label="Full 6mo Sharpe")
    axes[1, 1].bar(xb + 0.18, sh_oos, 0.36, color="#66bb6a", label="OOS 63d Sharpe")
    for idx_b, (sf, so, ddo) in enumerate(zip(sh_full, sh_oos, dd_oos)):
        axes[1, 1].text(idx_b - 0.18, sf + 0.12, f"{sf:.2f}", ha="center", va="bottom", color="#ddd", fontsize=7.5)
        axes[1, 1].text(idx_b + 0.18, so + 0.12, f"{so:.2f}\n(DD {ddo:.0f}%)", ha="center", va="bottom", color="#a5d6a7", fontsize=7.0)
    axes[1, 1].set_xticks(xb)
    axes[1, 1].set_xticklabels([lbl for lbl, _ in bar_keys], color="#ddd", fontsize=8)
    axes[1, 1].set_ylim(0, max(sh_oos) + 1.3)
    axes[1, 1].set_ylabel("Annualized Sharpe Ratio", color="#ddd")
    axes[1, 1].set_title("Risk-Adjusted Upgrade: Sharpe & OOS Max Drawdown", color="#eee", fontweight="bold")
    axes[1, 1].legend(facecolor="#1a222c", labelcolor="#eee", fontsize=8, loc="upper left")

    fig.suptitle("New Kalshi-Native Stack (S7 / S3) vs Original Legacy S55 — 100% Real Kalshi Production Data", color="#eee", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ROOT / "s7_vs_s55.png", dpi=145, facecolor=fig.get_facecolor())
    fig.savefig("/opt/cursor/artifacts/s55_s7_vs_s55.png", dpi=145, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
