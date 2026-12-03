"""Head-to-head comparison: Live S55 Book (S55_live__full_copy_65bc.txt) vs Our Best Kalshi-Native Setups.

Runs everything on the EXACT same 100% real Kalshi production 1h dataset (/workspace/perps/kalshi_real/),
with exact per-bar ask_open/bid_open fills, Tier-0 per-asset fees (4bp/2bp crypto, 2.4bp/1.2bp metals),
whole-contract quantization, and 15bp spread guard.

Generates:
  - s55/compare_live_s55.json
  - s55/live_vs_best.png & /opt/cursor/artifacts/s55_live_vs_best.png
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
import kalshi_alpha_suite as KAS
import s55_v2_lab as V2L
import sim_v2

ROOT = Path(__file__).resolve().parent
LIVE_TOP10 = [
    "KXSUIPERP", "KXXRPPERP", "KXLINKPERP", "KXNEARPERP", "KXZECPERP",
    "KXETHPERP", "KXBCHPERP", "KXSILVERPERP", "KXSOLPERP", "KXAAVEPERP",
]
COMPANION_METALS = ["KXGOLDPERP", "KXPLATINUMPERP", "KXPALLADIUMPERP"]  # excludes KXSILVERPERP (no overlap with S55 Live!)


def verify_genome_bytes(txt_path: Path, genome_path: Path) -> bool:
    txt = txt_path.read_text()
    line = [ln.strip() for ln in txt.splitlines() if ln.strip().startswith('{"born_generation"')][0]
    g_live = json.loads(line)
    g_repo = json.loads(genome_path.read_text())
    return g_live == g_repo


def main():
    os.chdir(ROOT)
    live_txt = Path("/home/ubuntu/.cursor/projects/workspace/uploads/S55_live__full_copy_65bc.txt")
    same_json = verify_genome_bytes(live_txt, ROOT / "genome.json")
    print(f"Live genome JSON == repo genome.json (exact match): {same_json}")

    G = json.loads((ROOT / "genome.json").read_text())
    eq0 = 10_000.0
    a, b = "2026-06-08", "2026-12-02"

    # Load panels (100% real Kalshi data, exact sanitized bid/ask)
    p_live10 = KAS.load_bidask_panel(LIVE_TOP10)
    p19 = KAS.load_bidask_panel(KAS.CRYPTO_19)
    pm4 = KAS.load_bidask_panel(KAS.METALS_4)
    pm3 = KAS.load_bidask_panel(COMPANION_METALS)

    L10, S10, X10, _ = sim_v2.extract_s55_signals(p_live10, G)
    sc10 = np.where(np.isfinite(p_live10["fr24"]), np.abs(p_live10["fr24"]), 0.0)

    L19, S19, X19, _ = sim_v2.extract_s55_signals(p19, G)
    sc19 = np.where(np.isfinite(p19["fr24"]), np.abs(p19["fr24"]), 0.0)
    t1_mask = np.array([t in KAS.TIER1_CRYPTO for t in p19["tickers"]])[None, :]

    # Precompute S5 (dollar-neutral EMA7d) and S6 (Metals 4 & Companion Metals 3)
    W_xs_raw = V2L.build_xs_carry_mom_weights(p19, k=4)
    a7 = 1.0 - 0.5 ** (1.0 / (7 * 24.0))
    W_xs7 = np.zeros_like(W_xs_raw)
    for i in range(1, len(W_xs_raw)):
        W_xs7[i] = (1.0 - a7) * W_xs7[i - 1] + a7 * W_xs_raw[i]
        g = np.sum(np.abs(W_xs7[i]))
        if g > 1.0:
            W_xs7[i] /= g
    W_met4 = KAS.build_metals_trend_carry_weights(pm4)
    W_met3 = KAS.build_metals_trend_carry_weights(pm3)

    splits = [
        ("train", "2026-06-08", "2026-09-30"),
        ("oos", "2026-10-01", "2026-12-02"),
        ("full", "2026-06-08", "2026-12-02"),
    ]

    results = {}
    daily_full = {}
    trade_tables = {}

    def eval_and_save(name: str, runner, p_ref):
        results[name] = {}
        for sname, wa, wb in splits:
            tr, eq, meta = runner(wa, wb)
            ev = sim_v2.evaluate_equity(eq, p_ref, eq0, n_trials_study=6, n_trials_cum=1000, label=f"{name}_{sname}")
            results[name][sname] = {**ev, "meta": meta}
            if sname == "full":
                df_d = eq.resample("1D").last()
                daily_full[name] = df_d
                trade_tables[name] = tr
                # Also compute Nov 30 - Dec 2 (live window since launch) return from full curve!
                sub_lv = df_d.loc["2026-11-29":]
                lv_ret = float((sub_lv.iloc[-1] / sub_lv.iloc[0] - 1.0) * 100.0) if len(sub_lv) >= 2 else 0.0
                results[name]["live_window"] = {"ret_pct": round(lv_ret, 2)}

    # 1. Exact model of Gilbert's LIVE S55 book (Top-10 incl. SILVER, max 4 slots, compounding equity, exact bid/ask, 15% protective stop)
    eval_and_save(
        "LIVE_S55_Top10_4slot",
        lambda wa, wb: KAS.run_slots_bidask(
            p_live10, L10, S10, X10, sc10, wa, wb,
            KAS.BidAskConfig(start_eq=eq0, max_positions=4, max_gross_lev=1.0, max_entry_spread_bp=15.0, hard_stop_pct=0.15, maker_first=False),
        ),
        p_live10,
    )
    # 1b. LIVE S55 sensitivity: NO stop vs 15% stop (shows impact of protective stop)
    eval_and_save(
        "LIVE_S55_NoStop",
        lambda wa, wb: KAS.run_slots_bidask(
            p_live10, L10, S10, X10, sc10, wa, wb,
            KAS.BidAskConfig(start_eq=eq0, max_positions=4, max_gross_lev=1.0, max_entry_spread_bp=15.0, hard_stop_pct=None, maker_first=False),
        ),
        p_live10,
    )
    # 2. LIVE S55 upgraded ONLY with Maker-First 1h limit entry
    eval_and_save(
        "LIVE_S55_Maker1st",
        lambda wa, wb: KAS.run_slots_bidask(
            p_live10, L10, S10, X10, sc10, wa, wb,
            KAS.BidAskConfig(start_eq=eq0, max_positions=4, max_gross_lev=1.0, max_entry_spread_bp=15.0, hard_stop_pct=0.15, maker_first=True),
        ),
        p_live10,
    )
    # 3. Our highest-return single sleeve: S3 Maker-First 19 cryptos, 6 slots, 15% stop
    eval_and_save(
        "OUR_S3_Maker_19c",
        lambda wa, wb: KAS.run_slots_bidask(
            p19, L19, S19, X19, sc19, wa, wb,
            KAS.BidAskConfig(start_eq=eq0, max_positions=6, max_gross_lev=1.0, max_entry_spread_bp=15.0, hard_stop_pct=0.15, maker_first=True),
        ),
        p19,
    )
    # 4. Our liquid-only Tier-1 S55: S3b Maker-First (6 Tier-1 coins, 6 slots, 15% stop)
    eval_and_save(
        "OUR_S3b_Tier1_Mkr",
        lambda wa, wb: KAS.run_slots_bidask(
            p19, L19 & t1_mask, S19 & t1_mask, X19, sc19, wa, wb,
            KAS.BidAskConfig(start_eq=eq0, max_positions=6, max_gross_lev=1.0, max_entry_spread_bp=15.0, hard_stop_pct=0.15, maker_first=True),
        ),
        p19,
    )
    # 5. Our best risk-adjusted all-weather portfolio: S7 Master (45% S3b + 30% S5 XS + 25% S6 Metals)
    def run_s7(wa, wb):
        _, e_s3b, _ = KAS.run_slots_bidask(
            p19, L19 & t1_mask, S19 & t1_mask, X19, sc19, wa, wb,
            KAS.BidAskConfig(start_eq=eq0, max_positions=6, max_gross_lev=1.0, max_entry_spread_bp=15.0, hard_stop_pct=0.15, maker_first=True),
        )
        e_xs, _ = sim_v2.run_weights(p19, W_xs7, wa, wb, fee_bp=2.0, start_eq=eq0, rebal_every=24)
        if wa >= "2026-09-11":
            e_mt, _ = sim_v2.run_weights(pm4, W_met4, wa, wb, fee_bp=4.4, start_eq=eq0, rebal_every=24)
            dfb = pd.concat([e_s3b.rename("a"), e_xs.rename("b"), e_mt.rename("c")], axis=1, sort=True).ffill().bfill()
            eq = 0.45 * dfb["a"] + 0.30 * dfb["b"] + 0.25 * dfb["c"]
        else:
            e_mt, _ = sim_v2.run_weights(pm4, W_met4, "2026-09-11", wb, fee_bp=4.4, start_eq=eq0, rebal_every=24) if wb >= "2026-09-12" else (None, None)
            if e_mt is not None:
                dfb = pd.concat([e_s3b.resample("1D").last().rename("a"), e_xs.resample("1D").last().rename("b"), e_mt.resample("1D").last().rename("c")], axis=1, sort=True).ffill()
                ra, rb, rc = dfb["a"].pct_change().fillna(0.0), dfb["b"].pct_change().fillna(0.0), dfb["c"].pct_change().fillna(0.0)
                has_m = dfb.index >= pd.Timestamp("2026-09-12", tz="UTC")
                dr = np.where(has_m, 0.45 * ra + 0.30 * rb + 0.25 * rc, 0.60 * ra + 0.40 * rb)
                eq = pd.Series(eq0 * np.cumprod(1.0 + dr), index=dfb.index)
            else:
                dfb = pd.concat([e_s3b.rename("a"), e_xs.rename("b")], axis=1, sort=True).ffill().bfill()
                eq = 0.60 * dfb["a"] + 0.40 * dfb["b"]
        return pd.DataFrame(), eq, {"sleeves": "45% S3b + 30% XS + 25% Metals"}

    eval_and_save("OUR_S7_Master", run_s7, p19)

    # 6. HYBRID: Keep LIVE S55 (50%) + Pair with Non-Overlapping XS Carry (30%) + Ex-Silver Metals GOLD/PLAT/PALL (20%)!
    def run_hybrid(wa, wb):
        _, e_lv, _ = KAS.run_slots_bidask(
            p_live10, L10, S10, X10, sc10, wa, wb,
            KAS.BidAskConfig(start_eq=eq0, max_positions=4, max_gross_lev=1.0, max_entry_spread_bp=15.0, hard_stop_pct=0.15, maker_first=True),
        )
        e_xs, _ = sim_v2.run_weights(p19, W_xs7, wa, wb, fee_bp=2.0, start_eq=eq0, rebal_every=24)
        if wa >= "2026-09-24":
            e_m3, _ = sim_v2.run_weights(pm3, W_met3, wa, wb, fee_bp=4.4, start_eq=eq0, rebal_every=24)
            dfb = pd.concat([e_lv.rename("a"), e_xs.rename("b"), e_m3.rename("c")], axis=1, sort=True).ffill().bfill()
            eq = 0.50 * dfb["a"] + 0.30 * dfb["b"] + 0.20 * dfb["c"]
        else:
            e_m3, _ = sim_v2.run_weights(pm3, W_met3, "2026-09-24", wb, fee_bp=4.4, start_eq=eq0, rebal_every=24) if wb >= "2026-09-25" else (None, None)
            if e_m3 is not None:
                dfb = pd.concat([e_lv.resample("1D").last().rename("a"), e_xs.resample("1D").last().rename("b"), e_m3.resample("1D").last().rename("c")], axis=1, sort=True).ffill()
                ra, rb, rc = dfb["a"].pct_change().fillna(0.0), dfb["b"].pct_change().fillna(0.0), dfb["c"].pct_change().fillna(0.0)
                has_m = dfb.index >= pd.Timestamp("2026-09-25", tz="UTC")
                dr = np.where(has_m, 0.50 * ra + 0.30 * rb + 0.20 * rc, 0.65 * ra + 0.35 * rb)
                eq = pd.Series(eq0 * np.cumprod(1.0 + dr), index=dfb.index)
            else:
                dfb = pd.concat([e_lv.rename("a"), e_xs.rename("b")], axis=1, sort=True).ffill().bfill()
                eq = 0.65 * dfb["a"] + 0.35 * dfb["b"]
        return pd.DataFrame(), eq, {"sleeves": "50% LIVE_S55_Maker + 30% XS_Carry + 20% Ex-Silver Metals"}

    eval_and_save("HYBRID_Live_Plus", run_hybrid, p19)

    # Print clean comparison table
    print("\n=== HEAD-TO-HEAD: YOUR LIVE S55 vs OUR BEST (100% REAL KALSHI DATA, EXACT BID/ASK, TIER-0 FEES) ===")
    hdr = f"{'Strategy':22} | {'Trn%':>7} {'TrnDD':>5} {'aT':>5} | {'OOS%':>7} {'OOSSh':>6} {'OOSDD':>5} {'aT':>5} {'Beta':>5} | {'Full%':>7} {'FullDD':>6} {'FullSh':>6} {'Live3d':>7}"
    print(hdr)
    print("-" * len(hdr))
    for k, v in results.items():
        tr, oo, fu, lv = v["train"], v["oos"], v["full"], v["live_window"]
        print(f"{k:22} | {tr['ret_pct']:+6.1f}% {tr['max_dd_pct']:4.1f}% {tr['alpha_t']:+5.2f} | "
              f"{oo['ret_pct']:+6.1f}% {oo['sharpe_ann']:6.2f} {oo['max_dd_pct']:4.1f}% {oo['alpha_t']:+5.2f} {oo['beta_mkt']:+5.2f} | "
              f"{fu['ret_pct']:+6.1f}% {fu['max_dd_pct']:5.1f}% {fu['sharpe_ann']:6.2f} {lv['ret_pct']:+6.2f}%")

    # Coin attribution of LIVE_S55_Top10_4slot
    tr_lv = trade_tables["LIVE_S55_Top10_4slot"]
    print("\n=== LIVE_S55_Top10_4slot COIN ATTRIBUTION (FULL 6mo) ===")
    print(tr_lv.groupby("mkt").agg(n=("net", "count"), net=("net", "sum"), hit=("net", lambda s: (s > 0).mean()), stops=("reason", lambda s: (s == "stop").sum())).sort_values("net", ascending=False).to_string())

    # Daily correlation matrix vs LIVE_S55_Top10_4slot over full 6mo & OOS
    common_idx = pd.date_range(a, b, freq="1D", tz="UTC")
    dfc = pd.DataFrame({k: daily_full[k].reindex(common_idx).ffill().bfill() for k in daily_full})
    corr_full = dfc.pct_change().dropna().corr().round(3)
    print("\n=== CORRELATION WITH LIVE_S55_Top10_4slot (FULL 6mo) ===")
    print(corr_full["LIVE_S55_Top10_4slot"].to_string())

    # Save JSON
    out = {
        "genome_exact_match": same_json,
        "live_top10": LIVE_TOP10,
        "results": results,
        "corr_with_live": corr_full["LIVE_S55_Top10_4slot"].to_dict(),
    }
    (ROOT / "compare_live_s55.json").write_text(json.dumps(out, indent=2, default=float))

    # Build crisp 4-panel chart
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), facecolor="#0f1419")
    for ax in axes.ravel():
        ax.set_facecolor("#151b22")
        ax.tick_params(colors="#ccc", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#333")
        ax.grid(color="#242e3a", lw=0.6, alpha=0.7)

    styles = {
        "LIVE_S55_Top10_4slot": ("#ff8a65", 2.5, "-"),
        "LIVE_S55_NoStop": ("#ef5350", 1.5, "--"),
        "LIVE_S55_Maker1st": ("#ffb74d", 1.9, ":"),
        "OUR_S3_Maker_19c": ("#ffd54f", 2.3, "-"),
        "OUR_S7_Master": ("#4fc3f7", 2.3, "-"),
        "HYBRID_Live_Plus": ("#66bb6a", 2.8, "-"),
    }
    labels = {
        "LIVE_S55_Top10_4slot": "Your Live S55 (Top10, 4-slot, 15% stop)",
        "LIVE_S55_NoStop": "Your Live S55 (No stop)",
        "LIVE_S55_Maker1st": "Your Live S55 + Maker-1st",
        "OUR_S3_Maker_19c": "Our Best Single: S3 Maker (19c, 6-slot)",
        "OUR_S7_Master": "Our Best Low-DD: S7 Master (Tier-1 3-Sleeve)",
        "HYBRID_Live_Plus": "Hybrid: 50% Live S55 + 30% XS + 20% Metals",
    }

    # Panel 1: Full 6-Month Cumulative Return (%)
    for k, (col, lw, ls) in styles.items():
        s = dfc[k]
        fu = results[k]["full"]
        axes[0, 0].plot(s.index, (s / s.iloc[0] - 1.0) * 100.0, color=col, lw=lw, ls=ls, label=f"{labels[k]} ({fu['ret_pct']:+.0f}%, Sh {fu['sharpe_ann']:.2f})")
    axes[0, 0].axvline(pd.Timestamp("2026-10-01", tz="UTC"), color="#ef5350", ls="--", lw=1.0, alpha=0.8)
    axes[0, 0].axhline(0, color="#555", lw=0.8)
    axes[0, 0].set_ylabel("Cumulative Return (%)", color="#ddd")
    axes[0, 0].set_title("Full 6-Month Return (100% Real Kalshi, Exact Bid/Ask)", color="#eee", fontweight="bold")
    axes[0, 0].legend(facecolor="#1a222c", labelcolor="#eee", fontsize=7.4, loc="upper left")

    # Panel 2: Underwater Drawdown (%)
    for k, (col, lw, ls) in styles.items():
        if k == "LIVE_S55_Maker1st":
            continue
        s = dfc[k]
        dd = (s / s.cummax() - 1.0) * 100.0
        axes[0, 1].plot(s.index, dd, color=col, lw=lw, ls=ls, label=f"{labels[k].split('(')[0].strip()} (Max -{results[k]['full']['max_dd_pct']:.1f}%)")
    axes[0, 1].axvline(pd.Timestamp("2026-10-01", tz="UTC"), color="#ef5350", ls="--", lw=1.0, alpha=0.8)
    axes[0, 1].set_ylabel("Drawdown from Peak (%)", color="#ddd")
    axes[0, 1].set_title("Drawdown Risk Comparison (Lower = Safer to Size Up)", color="#eee", fontweight="bold")
    axes[0, 1].legend(facecolor="#1a222c", labelcolor="#eee", fontsize=7.6, loc="lower left")

    # Panel 3: OOS Zoom (Oct 1 - Dec 2, rebased to 0%)
    for k, (col, lw, ls) in styles.items():
        if k == "LIVE_S55_NoStop":
            continue
        s = dfc[k].loc["2026-10-01":]
        oo = results[k]["oos"]
        axes[1, 0].plot(s.index, (s / s.iloc[0] - 1.0) * 100.0, color=col, lw=lw, ls=ls, label=f"{labels[k].split('(')[0].strip()} ({oo['ret_pct']:+.1f}%, DD -{oo['max_dd_pct']:.1f}%)")
    axes[1, 0].axhline(0, color="#555", lw=0.8)
    axes[1, 0].set_ylabel("OOS Return from Oct 1 (%)", color="#ddd")
    axes[1, 0].set_title("Out-of-Sample Zoom (Oct 1 - Dec 2, SILVER Active)", color="#eee", fontweight="bold")
    axes[1, 0].legend(facecolor="#1a222c", labelcolor="#eee", fontsize=7.6, loc="upper left")

    # Panel 4: Sharpe & Return-to-MaxDD (Calmar-style) Bar Comparison
    bkeys = [
        ("Live S55\n(No Stop)", "LIVE_S55_NoStop"),
        ("Live S55\n(15% Stop)", "LIVE_S55_Top10_4slot"),
        ("Live S55\n+ Maker", "LIVE_S55_Maker1st"),
        ("Our S3\n(19c Mkr)", "OUR_S3_Maker_19c"),
        ("Our S7\n(Tier-1)", "OUR_S7_Master"),
        ("Hybrid\nLive+XS+Mt", "HYBRID_Live_Plus"),
    ]
    xb = np.arange(len(bkeys))
    f_sh = [results[k]["full"]["sharpe_ann"] for _, k in bkeys]
    o_sh = [results[k]["oos"]["sharpe_ann"] for _, k in bkeys]
    f_dd = [results[k]["full"]["max_dd_pct"] for _, k in bkeys]
    axes[1, 1].bar(xb - 0.18, f_sh, 0.36, color="#4fc3f7", label="Full 6mo Sharpe")
    axes[1, 1].bar(xb + 0.18, o_sh, 0.36, color="#66bb6a", label="OOS 63d Sharpe")
    for idx_b, (sf, so, df_v) in enumerate(zip(f_sh, o_sh, f_dd)):
        axes[1, 1].text(idx_b - 0.18, sf + 0.12, f"{sf:.2f}\n(DD {df_v:.0f}%)", ha="center", va="bottom", color="#ddd", fontsize=6.6)
        axes[1, 1].text(idx_b + 0.18, so + 0.12, f"{so:.2f}", ha="center", va="bottom", color="#a5d6a7", fontsize=7.0)
    axes[1, 1].set_xticks(xb)
    axes[1, 1].set_xticklabels([lbl for lbl, _ in bkeys], color="#ddd", fontsize=7.6)
    axes[1, 1].set_ylim(0, max(o_sh) + 1.5)
    axes[1, 1].set_ylabel("Annualized Sharpe Ratio", color="#ddd")
    axes[1, 1].set_title("Risk-Adjusted Efficiency: Full & OOS Sharpe (with Full Max DD)", color="#eee", fontweight="bold")
    axes[1, 1].legend(facecolor="#1a222c", labelcolor="#eee", fontsize=8, loc="upper left")

    fig.suptitle("Your Live S55 (Top-10, 4-Slot) vs Our Best Kalshi-Native Books — 100% Real Kalshi Data", color="#eee", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ROOT / "live_vs_best.png", dpi=145, facecolor=fig.get_facecolor())
    fig.savefig("/opt/cursor/artifacts/s55_live_vs_best.png", dpi=145, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
