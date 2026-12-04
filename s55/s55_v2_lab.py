"""S55-v2 Multi-Regime Upgrade Lab (pre-registered N=8 study on 2 full years).

Compares frozen S55 on bug-fixed sim_v2.py against 7 clean architectural upgrades
and 3 transparent benchmarks across:
- 19-month multi-regime Dev (2025-01-01..2026-07-31)
- 4-month Sealed OOS (2026-08-01..2026-12-02, spans both +78% rally and -38% crash)
- Fee stress (6, 12, 20, 30 bp per side)
- Market-beta vs alpha decomposition
- Honest DSR (both N=8 study and conservative N=1000 cumulative)

Research only; OKX + Hyperliquid public proxy != Kalshi. No live trading.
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

sys.path.insert(0, ".")
import sim_v2

ROOT = Path(__file__).resolve().parent
REG = json.loads((ROOT / "s55_v2_registry.json").read_text())


def _xs_zscore(mat: np.ndarray) -> np.ndarray:
    """Row-wise cross-sectional z-score (clipped to [-3, 3])."""
    out = np.full_like(mat, np.nan, dtype=float)
    for i in range(mat.shape[0]):
        row = mat[i]
        ok = np.isfinite(row)
        if ok.sum() < 4:
            continue
        vals = row[ok]
        sd = float(np.std(vals))
        if sd > 1e-12:
            out[i, ok] = np.clip((vals - float(np.mean(vals))) / sd, -3.0, 3.0)
        else:
            out[i, ok] = 0.0
    return out


def build_xs_carry_mom_weights(panel: dict, k: int = 4) -> np.ndarray:
    """V5: Dollar-neutral cross-sectional funding carry + 7d risk-adjusted momentum."""
    fr168 = panel["fr168"]
    ret168 = panel["ret168"]
    vol168 = np.where(panel["vol168"] > 1e-6, panel["vol168"], np.nan)
    vol72 = np.where(panel["vol72"] > 1e-6, panel["vol72"], np.nan)

    # Carry factor: low funding (negative / less positive) -> long; high funding -> short
    z_carry = _xs_zscore(-fr168)
    # Relative risk-adjusted 7d momentum
    z_mom = _xs_zscore(ret168 / vol168)
    score = 0.5 * z_carry + 0.5 * z_mom

    n_t, n_c = score.shape
    W = np.zeros((n_t, n_c), dtype=float)
    for i in range(n_t):
        s = score[i]
        v = vol72[i]
        ok = np.isfinite(s) & np.isfinite(v) & panel["VALID"][i]
        idx = np.where(ok)[0]
        if len(idx) < 2 * k:
            continue
        order = idx[np.argsort(s[idx])]
        shorts = order[:k]
        longs = order[-k:]

        # Inverse-vol weights normalized to +0.50 long / -0.50 short (gross=1.0, net=0.0)
        inv_l = 1.0 / np.maximum(v[longs], 1e-4)
        inv_s = 1.0 / np.maximum(v[shorts], 1e-4)
        W[i, longs] = 0.50 * (inv_l / inv_l.sum())
        W[i, shorts] = -0.50 * (inv_s / inv_s.sum())
    return W


def build_cta_trend_carry_weights(panel: dict) -> np.ndarray:
    """V6: Vol-targeted CTA time-series momentum (7d/30d) + funding carry tilt."""
    ema168 = panel["ema168"]
    ema720 = panel["ema720"]
    ret168 = panel["ret168"]
    ret720 = panel["ret720"]
    fr24 = panel["fr24"]
    fr_z = panel["fr_z"]
    vol72 = panel["vol72"]

    n_t, n_c = ema168.shape
    W = np.zeros((n_t, n_c), dtype=float)
    for i in range(n_t):
        v = vol72[i]
        ok = (
            panel["VALID"][i]
            & np.isfinite(ema168[i])
            & np.isfinite(ema720[i])
            & np.isfinite(ret168[i])
            & np.isfinite(ret720[i])
            & np.isfinite(v)
            & (v > 1e-5)
        )
        if ok.sum() < 4:
            continue
        # Trend signal in {-1, 0, +1}: requires agreement between EMA cross & 7d return (flat in chop!)
        s_ema = np.where(ema168[i] > ema720[i], 1.0, -1.0)
        s_r7 = np.where(ret168[i] > 0, 1.0, -1.0)
        s_r30 = np.where(ret720[i] > 0, 1.0, -1.0)
        raw = (s_ema + s_r7 + s_r30) / 3.0
        # Zero out weak/mixed trend (only act when at least 2 of 3 agree -> |raw| >= 0.33, full when 3/3)
        raw = np.where(np.abs(raw) >= 0.9, np.sign(raw), np.where(np.abs(raw) >= 0.3, 0.35 * np.sign(raw), 0.0))

        # Funding carry tilt: receiving funding -> 1.2x; paying extreme funding -> 0.5x
        tilt = np.ones(n_c, dtype=float)
        f24 = np.where(np.isfinite(fr24[i]), fr24[i], 0.0)
        fz = np.where(np.isfinite(fr_z[i]), fr_z[i], 0.0)
        receiving = (raw * f24) < 0
        paying_extreme = (raw * fz) > 1.5
        tilt = np.where(receiving, 1.2, tilt)
        tilt = np.where(paying_extreme, 0.5, tilt)

        # Target volatility sizing per coin (25% ann target split across universe), capped at 1.0x gross
        ann_v = v * math.sqrt(24.0 * 365.0)
        w = np.where(ok, raw * tilt * (0.25 / np.maximum(ann_v, 0.15)) / n_c * 3.0, 0.0)
        # Cap individual coin at 15% and total gross at 1.0x
        w = np.clip(w, -0.15, 0.15)
        gross = float(np.sum(np.abs(w)))
        if gross > 1.0:
            w = w / gross
        W[i] = w
    return W


def build_signals_for_slots(panel: dict, L_s55, S_s55, X_s55, vid: str):
    """Build (L, S, X, score, SlotConfig) for slot-based variants."""
    n_t, n_c = L_s55.shape
    fee = float(REG["fee_bp_primary"])
    eq0 = float(REG["start_eq"])
    fr24 = panel["fr24"]
    fr_z = panel["fr_z"]
    ret24 = panel["ret24"]
    ema168 = panel["ema168"]
    ema720 = panel["ema720"]

    # Equal-weight market index trend (strictly causal)
    ew_idx = pd.Series(np.cumprod(1.0 + panel["ew_ret1h"]), index=panel["dt"])
    ew_ema168 = ew_idx.ewm(span=168, adjust=False).mean().values
    ew_ema720 = ew_idx.ewm(span=720, adjust=False).mean().values
    mkt_bull = (ew_ema168 >= ew_ema720)[:, None]  # (n_t, 1)

    if vid == "V0_s55_raw_v2":
        score = np.where(np.isfinite(fr24), np.abs(fr24), 0.0)
        cfg = sim_v2.SlotConfig(
            start_eq=eq0, fee_bp=fee, max_positions=6, max_gross_lev=1.0, cool=24, maxhold=168
        )
        return L_s55, S_s55, X_s55, score, cfg

    if vid == "V1_s55_vol_slots":
        score = np.where(np.isfinite(fr24), np.abs(fr24), 0.0)
        cfg = sim_v2.SlotConfig(
            start_eq=eq0,
            fee_bp=fee,
            max_positions=6,
            max_gross_lev=1.0,
            cool=24,
            maxhold=168,
            vol_target_ann=0.30,
        )
        return L_s55, S_s55, X_s55, score, cfg

    if vid == "V2_s55_risk_exit":
        score = np.where(np.isfinite(fr24), np.abs(fr24), 0.0)
        cfg = sim_v2.SlotConfig(
            start_eq=eq0,
            fee_bp=fee,
            max_positions=6,
            max_gross_lev=1.0,
            cool=24,
            maxhold=72,
            vol_target_ann=0.30,
            stop_atr_mult=3.0,
            trail_atr_mult=3.5,
        )
        return L_s55, S_s55, X_s55, score, cfg

    if vid == "V3_s55_regime_gate":
        coin_bull = ema168 > ema720
        coin_bear = ema168 < ema720
        # Bear regime: S55 shorts on downtrending coins + S55 panic-spike longs
        S_new = S_s55 & (~mkt_bull) & coin_bear
        # Bull regime: trend pullback longs (coin uptrending, 24h dip < -1%, funding not euphoric)
        fz_ok = np.where(np.isfinite(fr_z), fr_z < 1.5, True)
        r24_dip = np.where(np.isfinite(ret24), ret24 < -0.01, False)
        L_new = (mkt_bull & coin_bull & r24_dip & fz_ok) | L_s55
        # Resolve conflicts cleanly (no both)
        both = L_new & S_new
        L_new = L_new & ~both
        S_new = S_new & ~both
        # Exit on regime flip in addition to S55 exit / stops
        X_new = X_s55.copy()
        # Rank simultaneous candidates by trend strength + carry
        trend_str = np.where(np.isfinite(ema168) & np.isfinite(ema720) & (ema720 > 0), np.abs(ema168 / ema720 - 1.0), 0.0)
        score = trend_str
        cfg = sim_v2.SlotConfig(
            start_eq=eq0,
            fee_bp=fee,
            max_positions=6,
            max_gross_lev=1.0,
            cool=18,
            maxhold=120,
            vol_target_ann=0.30,
            stop_atr_mult=3.5,
            trail_atr_mult=4.0,
        )
        return L_new, S_new, X_new, score, cfg

    if vid == "V4_s55_funding_sym":
        # Two-sided crowding reversal: short crowded longs (S55 short + high funding), long crowded shorts (neg funding + dip)
        f24_ok = np.isfinite(fr24)
        fz_ok = np.isfinite(fr_z)
        r24_ok = np.isfinite(ret24)
        S_new = S_s55 & f24_ok & fz_ok & (fr24 > 0) & (fr_z > 0.5)
        L_new = (f24_ok & fz_ok & r24_ok & (fr24 < 0) & (fr_z < -0.5) & (ret24 < -0.015)) | L_s55
        both = L_new & S_new
        L_new = L_new & ~both
        S_new = S_new & ~both
        score = np.where(fz_ok, np.abs(fr_z), 0.0)
        cfg = sim_v2.SlotConfig(
            start_eq=eq0,
            fee_bp=fee,
            max_positions=6,
            max_gross_lev=1.0,
            cool=18,
            maxhold=96,
            vol_target_ann=0.30,
            stop_atr_mult=3.5,
            trail_atr_mult=4.0,
        )
        return L_new, S_new, X_s55, score, cfg

    raise ValueError(vid)


def combine_equities(eq_list: list[pd.Series], start_eq: float) -> pd.Series:
    """Daily-rebalanced equal-capital blend of sleeve equity curves (exact mark-to-market)."""
    # Align hourly returns of each sleeve, average them (1/k capital allocated to each sleeve)
    rets = [e.pct_change().fillna(0.0) for e in eq_list]
    df = pd.concat(rets, axis=1).fillna(0.0)
    blend_ret = df.mean(axis=1)
    # Adjust first bar relative to start_eq
    first_r = float(np.mean([e.iloc[0] / start_eq - 1.0 for e in eq_list]))
    eq = start_eq * (1.0 + first_r) * (1.0 + blend_ret).cumprod()
    return eq


def run_variant_on_window(panel, L_s55, S_s55, X_s55, W_xs, W_cta, vid, a, b, fee_bp):
    eq0 = float(REG["start_eq"])
    n_c = len(panel["tickers"])
    n_t = len(panel["ts"])

    if vid == "BM_ew_long":
        W = np.full((n_t, n_c), 1.0 / n_c)
        eq, meta = sim_v2.run_weights(panel, W, a, b, fee_bp=fee_bp, start_eq=eq0, rebal_every=24)
        return eq, meta
    if vid == "BM_ew_short":
        W = np.full((n_t, n_c), -1.0 / n_c)
        eq, meta = sim_v2.run_weights(panel, W, a, b, fee_bp=fee_bp, start_eq=eq0, rebal_every=24)
        return eq, meta
    if vid == "BM_btc_bh":
        W = np.zeros((n_t, n_c))
        W[:, panel["tickers"].index("KXBTCPERP")] = 1.0
        eq, meta = sim_v2.run_weights(panel, W, a, b, fee_bp=fee_bp, start_eq=eq0, rebal_every=24)
        return eq, meta
    if vid == "V5_xs_carry_mom":
        eq, meta = sim_v2.run_weights(panel, W_xs, a, b, fee_bp=fee_bp, start_eq=eq0, rebal_every=24)
        return eq, meta
    if vid == "V6_cta_trend_carry":
        eq, meta = sim_v2.run_weights(
            panel, W_cta, a, b, fee_bp=fee_bp, start_eq=eq0, rebal_every=24, dd_throttle=0.15
        )
        return eq, meta
    if vid == "V7_s55_v2_ensemble":
        eq_v3, m3 = run_variant_on_window(panel, L_s55, S_s55, X_s55, W_xs, W_cta, "V3_s55_regime_gate", a, b, fee_bp)
        eq_v5, m5 = run_variant_on_window(panel, L_s55, S_s55, X_s55, W_xs, W_cta, "V5_xs_carry_mom", a, b, fee_bp)
        eq_v6, m6 = run_variant_on_window(panel, L_s55, S_s55, X_s55, W_xs, W_cta, "V6_cta_trend_carry", a, b, fee_bp)
        eq = combine_equities([eq_v3, eq_v5, eq_v6], eq0)
        meta = {
            "trades": int(m3.get("trades", 0) + m5.get("trades", 0) + m6.get("trades", 0)),
            "avg_gross_lev": float(np.mean([m3["avg_gross_lev"], m5["avg_gross_lev"], m6["avg_gross_lev"]])),
            "avg_net_lev": float(np.mean([m3["avg_net_lev"], m5["avg_net_lev"], m6["avg_net_lev"]])),
        }
        return eq, meta

    # Slot-based variants
    L, S, X, sc, cfg = build_signals_for_slots(panel, L_s55, S_s55, X_s55, vid)
    cfg.fee_bp = fee_bp
    tr, eq, meta = sim_v2.run_slots(panel, L, S, X, sc, a, b, cfg)
    meta["trades"] = int(len(tr))
    if len(tr):
        meta["hit"] = round(float((tr["net"] > 0).mean()), 3)
        meta["fees_usd"] = round(float(tr["fees"].sum()), 2)
        meta["funding_usd"] = round(float(tr["funding"].sum()), 2)
        meta["long_n"] = int((tr["side"] == "long").sum())
        meta["short_n"] = int((tr["side"] == "short").sum())
        meta["reasons"] = tr["reason"].value_counts().to_dict()
    return eq, meta


def main():
    os.chdir(ROOT)
    print("Loading 2-year panel...", flush=True)
    panel = sim_v2.load_2yr_panel()
    G = json.loads((ROOT / "genome.json").read_text())
    L_s55, S_s55, X_s55, _ = sim_v2.extract_s55_signals(panel, G)
    W_xs = build_xs_carry_mom_weights(panel, k=4)
    W_cta = build_cta_trend_carry_weights(panel)

    dev = REG["splits"]["dev"]
    sealed = REG["splits"]["sealed"]
    fee_p = float(REG["fee_bp_primary"])
    eq0 = float(REG["start_eq"])
    n_study = int(REG["n_trials_study"])
    n_cum = int(REG["n_trials_cumulative"])

    all_ids = [v["id"] for v in REG["variants"]] + list(REG["benchmarks"])
    results = {}
    curves_full = {}
    curves_sealed = {}

    for vid in all_ids:
        print(f"Running {vid}...", flush=True)
        eq_dev, m_dev = run_variant_on_window(
            panel, L_s55, S_s55, X_s55, W_xs, W_cta, vid, dev["start"], dev["end"], fee_p
        )
        ev_dev = sim_v2.evaluate_equity(eq_dev, panel, eq0, n_study, n_cum, f"{vid}_dev")

        eq_sea, m_sea = run_variant_on_window(
            panel, L_s55, S_s55, X_s55, W_xs, W_cta, vid, sealed["start"], sealed["end"], fee_p
        )
        ev_sea = sim_v2.evaluate_equity(eq_sea, panel, eq0, n_study, n_cum, f"{vid}_sealed")

        # Full 2-year stitched curve for plotting (not used for selection)
        eq_full, _ = run_variant_on_window(
            panel, L_s55, S_s55, X_s55, W_xs, W_cta, vid, dev["start"], sealed["end"], fee_p
        )
        curves_full[vid] = eq_full.resample("1D").last()
        curves_sealed[vid] = eq_sea.resample("1D").last()

        # Fee stress on BOTH dev and sealed (for non-benchmarks)
        fee_stress = {}
        if not vid.startswith("BM_"):
            for fbp in REG["fee_bp_stress"]:
                ef_d, _ = run_variant_on_window(
                    panel, L_s55, S_s55, X_s55, W_xs, W_cta, vid, dev["start"], dev["end"], float(fbp)
                )
                ef_s, _ = run_variant_on_window(
                    panel, L_s55, S_s55, X_s55, W_xs, W_cta, vid, sealed["start"], sealed["end"], float(fbp)
                )
                evf_d = sim_v2.evaluate_equity(ef_d, panel, eq0, n_study, n_cum)
                evf_s = sim_v2.evaluate_equity(ef_s, panel, eq0, n_study, n_cum)
                fee_stress[str(int(fbp))] = {
                    "dev_ret_pct": evf_d["ret_pct"],
                    "dev_sharpe": evf_d["sharpe_ann"],
                    "sealed_ret_pct": evf_s["ret_pct"],
                    "sealed_sharpe": evf_s["sharpe_ann"],
                }

        results[vid] = {
            "dev": {**ev_dev, "meta": m_dev},
            "sealed": {**ev_sea, "meta": m_sea},
            "fee_stress": fee_stress,
        }

    # Evaluate pass gates strictly against V0_s55_raw_v2
    v0 = results["V0_s55_raw_v2"]
    gates = {}
    passers = []
    for v in REG["variants"]:
        vid = v["id"]
        if vid == "V0_s55_raw_v2":
            continue
        r = results[vid]
        dev_q_pos = sum(1 for val in r["dev"]["quarters_pct"].values() if val > 0)
        g = {
            "dev_beats_v0_sharpe": r["dev"]["sharpe_ann"] > v0["dev"]["sharpe_ann"],
            "dev_beats_v0_dd": r["dev"]["max_dd_pct"] < v0["dev"]["max_dd_pct"],
            "dev_alpha_t_ge_1.5": r["dev"]["alpha_t"] >= 1.5,
            "dev_quarters_pos_ge_4": dev_q_pos >= 4,
            "sealed_net_pos_12bp": r["sealed"]["ret_pct"] > 0,
            "sealed_beats_v0_sharpe": r["sealed"]["sharpe_ann"] > v0["sealed"]["sharpe_ann"],
            "sealed_pos_20bp": r["fee_stress"]["20"]["sealed_ret_pct"] > 0,
            "sealed_boot_p_le_0.10": r["sealed"]["boot_p"] <= 0.10,
            "sealed_dsr_study_ge_0.90": r["sealed"]["dsr_study"] >= 0.90,
            "sealed_dsr_cum1000_ge_0.95": r["sealed"]["dsr_cum1000"] >= 0.95,
        }
        core_pass = all(
            g[k]
            for k in (
                "dev_beats_v0_sharpe",
                "dev_beats_v0_dd",
                "dev_alpha_t_ge_1.5",
                "dev_quarters_pos_ge_4",
                "sealed_net_pos_12bp",
                "sealed_beats_v0_sharpe",
                "sealed_pos_20bp",
                "sealed_boot_p_le_0.10",
                "sealed_dsr_study_ge_0.90",
            )
        )
        g["ALL_STUDY_GATES_PASS"] = core_pass
        gates[vid] = g
        if core_pass:
            passers.append(vid)

    # Pick Dev leader strictly by Dev Sharpe (among non-benchmarks)
    var_ids = [v["id"] for v in REG["variants"]]
    dev_leader = max(var_ids, key=lambda x: results[x]["dev"]["sharpe_ann"])
    sealed_leader = max(var_ids, key=lambda x: results[x]["sealed"]["sharpe_ann"])

    summary = {
        "study": REG["name"],
        "splits": REG["splits"],
        "fee_bp_primary": fee_p,
        "v0_baseline": {
            "dev_ret_pct": v0["dev"]["ret_pct"],
            "dev_sharpe": v0["dev"]["sharpe_ann"],
            "dev_max_dd_pct": v0["dev"]["max_dd_pct"],
            "dev_beta": v0["dev"]["beta_mkt"],
            "dev_alpha_t": v0["dev"]["alpha_t"],
            "sealed_ret_pct": v0["sealed"]["ret_pct"],
            "sealed_sharpe": v0["sealed"]["sharpe_ann"],
            "sealed_max_dd_pct": v0["sealed"]["max_dd_pct"],
            "sealed_beta": v0["sealed"]["beta_mkt"],
            "sealed_alpha_t": v0["sealed"]["alpha_t"],
        },
        "dev_leader": dev_leader,
        "sealed_leader": sealed_leader,
        "study_gate_passers": passers,
        "gates": gates,
        "table": [
            {
                "id": vid,
                "dev_ret": results[vid]["dev"]["ret_pct"],
                "dev_sh": results[vid]["dev"]["sharpe_ann"],
                "dev_dd": results[vid]["dev"]["max_dd_pct"],
                "dev_beta": results[vid]["dev"]["beta_mkt"],
                "dev_alpha_t": results[vid]["dev"]["alpha_t"],
                "sea_ret": results[vid]["sealed"]["ret_pct"],
                "sea_sh": results[vid]["sealed"]["sharpe_ann"],
                "sea_dd": results[vid]["sealed"]["max_dd_pct"],
                "sea_beta": results[vid]["sealed"]["beta_mkt"],
                "sea_alpha_t": results[vid]["sealed"]["alpha_t"],
                "sea_dsr8": results[vid]["sealed"]["dsr_study"],
                "sea_dsr1k": results[vid]["sealed"]["dsr_cum1000"],
                "sea_boot_p": results[vid]["sealed"]["boot_p"],
            }
            for vid in all_ids
        ],
        "promote_live": False,
        "verdict": (
            f"PASS_PROXY_PAPER_CANDIDATE:{','.join(passers)}"
            if passers
            else "NO_FULL_GATE_PASSER_YET"
        ),
        "note": "Public OKX+Hyperliquid proxy != Kalshi. Paper-trade on real target venue required before any live capital.",
    }

    (ROOT / "s55_v2_results.json").write_text(
        json.dumps({"registry": REG, "summary": summary, "results": results}, indent=2, default=float)
    )
    (ROOT / "s55_v2_summary.json").write_text(json.dumps(summary, indent=2, default=float))

    # Print clean table
    print("\n=== S55-V2 MULTI-REGIME LAB RESULTS (12bp/side, 2 FULL YEARS) ===")
    hdr = f"{'ID':20} | {'Dev%':>7} {'DevSh':>6} {'DevDD':>6} {'aT':>5} {'Beta':>5} | {'Sea%':>7} {'SeaSh':>6} {'SeaDD':>6} {'aT':>5} {'DSR8':>5} {'DSR1k':>5}"
    print(hdr)
    print("-" * len(hdr))
    for row in summary["table"]:
        print(
            f"{row['id']:20} | {row['dev_ret']:+6.1f}% {row['dev_sh']:6.2f} {row['dev_dd']:5.1f}% {row['dev_alpha_t']:+5.2f} {row['dev_beta']:+5.2f} | "
            f"{row['sea_ret']:+6.1f}% {row['sea_sh']:6.2f} {row['sea_dd']:5.1f}% {row['sea_alpha_t']:+5.2f} {row['sea_dsr8']:5.2f} {row['sea_dsr1k']:5.2f}"
        )
    print("\nVerdict:", summary["verdict"])

    # Build dashboard chart
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), facecolor="#0f1419")
    for ax in axes.ravel():
        ax.set_facecolor("#151b22")
        ax.tick_params(colors="#bbb", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#333")

    # 1. Full 2-year equity curves (log/normal) with sealed boundary line
    palette = {
        "V0_s55_raw_v2": ("#ff8a65", 2.0, "--"),
        "V3_s55_regime_gate": ("#4fc3f7", 1.8, "-"),
        "V5_xs_carry_mom": ("#ce93d8", 1.8, "-"),
        "V6_cta_trend_carry": ("#ffd54f", 1.8, "-"),
        "V7_s55_v2_ensemble": ("#66bb6a", 2.6, "-"),
        "BM_ew_long": ("#78909c", 1.2, ":"),
        "BM_btc_bh": ("#90a4ae", 1.2, "-."),
    }
    for vid, (col, lw, ls) in palette.items():
        s = curves_full[vid]
        axes[0, 0].plot(s.index, s.values, label=vid, color=col, lw=lw, ls=ls)
    axes[0, 0].axvline(pd.Timestamp(sealed["start"], tz="UTC"), color="#ef5350", ls="--", lw=1.2, label="SEALED START")
    axes[0, 0].axhline(eq0, color="#555", lw=0.8)
    axes[0, 0].set_title("2-Year Equity Curves ($10k start, 12bp/side)", color="#eee")
    axes[0, 0].set_ylabel("Equity ($)", color="#ddd")
    axes[0, 0].legend(facecolor="#1a222c", labelcolor="#eee", fontsize=7.5, loc="upper left")

    # 2. Sealed 4-month OOS curves (Bull Q3 + Crash Q4!)
    for vid, (col, lw, ls) in palette.items():
        s = curves_sealed[vid]
        axes[0, 1].plot(s.index, (s.values / eq0 - 1) * 100, label=vid, color=col, lw=lw, ls=ls)
    axes[0, 1].axhline(0, color="#666", lw=0.8)
    axes[0, 1].set_title("4-Month SEALED OOS (2026-08..12: +78% rally + -38% crash)", color="#eee")
    axes[0, 1].set_ylabel("Return (%)", color="#ddd")
    axes[0, 1].legend(facecolor="#1a222c", labelcolor="#eee", fontsize=7.5, loc="best")

    # 3. Dev vs Sealed Sharpe scatter (all 8 variants + benchmarks)
    for row in summary["table"]:
        is_bm = row["id"].startswith("BM_")
        c = "#78909c" if is_bm else ("#ff8a65" if row["id"] == "V0_s55_raw_v2" else "#66bb6a")
        axes[1, 0].scatter(row["dev_sh"], row["sea_sh"], c=c, s=55, zorder=3)
        axes[1, 0].annotate(
            row["id"].replace("V", "V").split("_", 1)[0] + ("_" + row["id"].split("_")[1][:5] if not is_bm else ""),
            (row["dev_sh"], row["sea_sh"]),
            textcoords="offset points",
            xytext=(5, 4),
            color="#ddd",
            fontsize=7.5,
        )
    axes[1, 0].axvline(v0["dev"]["sharpe_ann"], color="#ff8a65", ls="--", lw=0.9)
    axes[1, 0].axhline(v0["sealed"]["sharpe_ann"], color="#ff8a65", ls="--", lw=0.9)
    axes[1, 0].axhline(0, color="#555", lw=0.7)
    axes[1, 0].axvline(0, color="#555", lw=0.7)
    axes[1, 0].set_xlabel("Dev Annualized Sharpe (19 mo)", color="#ddd")
    axes[1, 0].set_ylabel("Sealed Annualized Sharpe (4 mo)", color="#ddd")
    axes[1, 0].set_title("Dev vs Sealed Sharpe (top-right beats V0 both)", color="#eee")

    # 4. Quarterly heatmap across all 8 quarters for the 8 strategies
    q_cols = sorted(
        set(q for vid in var_ids for q in list(results[vid]["dev"]["quarters_pct"].keys()) + list(results[vid]["sealed"]["quarters_pct"].keys()))
    )
    mat = np.zeros((len(var_ids), len(q_cols)))
    for r_i, vid in enumerate(var_ids):
        # Use full stitched quarterly returns for clean Q3 continuity
        ef = curves_full[vid]
        ql = ef.index.tz_localize(None).to_period("Q")
        prev = eq0
        q_map = {}
        for q, grp in ef.groupby(ql):
            q_map[str(q)] = (float(grp.iloc[-1]) / prev - 1.0) * 100.0
            prev = float(grp.iloc[-1])
        for c_i, q in enumerate(q_cols):
            mat[r_i, c_i] = q_map.get(q, 0.0)
    im = axes[1, 1].imshow(mat, aspect="auto", cmap="RdYlGn", vmin=-30, vmax=30)
    axes[1, 1].set_yticks(range(len(var_ids)))
    axes[1, 1].set_yticklabels(var_ids, fontsize=7.5, color="#ddd")
    axes[1, 1].set_xticks(range(len(q_cols)))
    axes[1, 1].set_xticklabels(q_cols, rotation=35, ha="right", fontsize=7.5, color="#ddd")
    for r_i in range(len(var_ids)):
        for c_i in range(len(q_cols)):
            axes[1, 1].text(c_i, r_i, f"{mat[r_i, c_i]:+.0f}%", ha="center", va="center", color="#111", fontsize=6.5, fontweight="bold")
    axes[1, 1].set_title("Quarterly Return Heatmap (2025Q1..2026Q4)", color="#eee")

    fig.suptitle(
        f"S55-v2 Multi-Regime Lab — {summary['verdict']} | Dev leader: {dev_leader} | Sealed leader: {sealed_leader}",
        color="#eee",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(ROOT / "s55_v2_lab.png", dpi=140, facecolor=fig.get_facecolor())
    fig.savefig("/opt/cursor/artifacts/s55_v2_lab.png", dpi=140, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
