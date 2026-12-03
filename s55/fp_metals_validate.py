#!/usr/bin/env python3
"""Step 3 & Step 4 (Kalshi Precious Metals): Validation Suite (HOLDOUT STRICTLY QUARANTINED)."""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pandas as pd

from fp_metals_step2 import load_metals_splits, METALS
from fp_step4_validate import build_aligned_matrices, backtest_weights, buy_and_hold_benchmark, random_entry_benchmark, fmt_row

COST_KALSHI_METALS = 0.000072 + 0.0002  # 0.72bp FCM Metals fee + 2bp slippage = 2.72bp/side (5.44bp RT)
COST_GENERIC_7BP = 0.0005 + 0.0002      # 5bp fee + 2bp slippage = 7.0bp/side (14.0bp RT)


def fit_metals_quantiles(mats_tr: dict) -> dict:
    h, l, c = mats_tr["high"], mats_tr["low"], mats_tr["close"]
    rho = np.log(h / l)
    r6 = np.full_like(c, np.nan)
    r6[6:] = np.log(c[6:] / c[:-6])
    rel_r6 = r6 - np.nanmean(r6, axis=1, keepdims=True)
    return {
        "r6_q75": float(np.quantile(np.abs(r6[np.isfinite(r6)]), 0.75)),
        "rel_r6_q60": float(np.quantile(np.abs(rel_r6[np.isfinite(rel_r6)]), 0.60)),
        "rho_q10": float(np.quantile(rho[np.isfinite(rho) & (rho > 0)], 0.10)),
        "rho_q50": float(np.quantile(rho[np.isfinite(rho) & (rho > 0)], 0.50)),
        "rho_q90": float(np.quantile(rho[np.isfinite(rho) & (rho > 0)], 0.90)),
    }


def weights_m1(mats: dict, q: dict, thresh: float = 0.40, hold: int = 24) -> np.ndarray:
    """M1_TailAsym_24h: pure intra-bar tail asymmetry a_t = tau_dn - tau_up."""
    o, h, l, c = mats["open"], mats["high"], mats["low"], mats["close"]
    T, N = c.shape
    rng = h - l
    pos = rng > 0
    tau_up = np.where(pos, (h - np.maximum(o, c)) / np.where(pos, rng, 1.0), np.nan)
    tau_dn = np.where(pos, (np.minimum(o, c) - l) / np.where(pos, rng, 1.0), np.nan)
    asym = tau_dn - tau_up

    W = np.zeros((T, N), dtype=float)
    for j in range(N):
        pos_w, rem = 0.0, 0
        for t in range(T):
            v = asym[t, j]
            sig = 1 if (np.isfinite(v) and v >= thresh) else (-1 if (np.isfinite(v) and v <= -thresh) else 0)
            if rem > 0:
                rem -= 1
                if rem == 0:
                    if sig != 0 and np.sign(sig) == np.sign(pos_w):
                        pos_w, rem = sig / N, hold
                    else:
                        pos_w = 0.0
            if pos_w == 0.0 and sig != 0:
                pos_w, rem = sig / N, hold
            W[t, j] = pos_w
    return W


def weights_m2(mats: dict, q: dict, k: int = 6, thresh_mult: float = 1.0, hold: int = 6) -> np.ndarray:
    """M2_PairSpread_RelR6: dollar-neutral Gold-Silver relative k-step log-difference."""
    c = mats["close"]
    T, N = c.shape
    rk = np.full((T, N), np.nan)
    rk[k:] = np.log(c[k:] / c[:-k])
    rel = rk - np.nanmean(rk, axis=1, keepdims=True)
    th = q["rel_r6_q60"] * thresh_mult

    W = np.zeros((T, N), dtype=float)
    pos_vec = np.zeros(N)
    rem = 0
    for t in range(T):
        ok = np.all(np.isfinite(rel[t]))
        sig_vec = np.zeros(N)
        if ok and abs(rel[t, 0]) >= th:
            sig_vec = np.sign(rel[t]) / N  # +0.5 / -0.5 -> 1.0x gross, 0.0 net!
        if rem > 0:
            rem -= 1
            if rem == 0:
                if np.any(sig_vec != 0) and np.all(np.sign(sig_vec) == np.sign(pos_vec)):
                    pos_vec, rem = sig_vec, hold
                else:
                    pos_vec = np.zeros(N)
        if not np.any(pos_vec != 0) and np.any(sig_vec != 0):
            pos_vec, rem = sig_vec, hold
        W[t] = pos_vec
    return W


def weights_m3(mats: dict, q: dict, k: int = 6, thresh_mult: float = 1.0, hold: int = 6) -> np.ndarray:
    """M3_Diff6_Persist: single-series k-step log-difference with 1/rho scale normalization."""
    h, l, c = mats["high"], mats["low"], mats["close"]
    T, N = c.shape
    rk = np.full((T, N), np.nan)
    rk[k:] = np.log(c[k:] / c[:-k])
    rho = np.log(h / l)
    th = q["r6_q75"] * thresh_mult
    inv_rho = np.where(np.isfinite(rho), np.clip(q["rho_q50"] / np.clip(rho, q["rho_q10"], q["rho_q90"]), 0.25, 1.0), 0.0)

    W = np.zeros((T, N), dtype=float)
    for j in range(N):
        pos_w, rem = 0.0, 0
        for t in range(T):
            v = rk[t, j]
            sig = 1 if (np.isfinite(v) and v >= th) else (-1 if (np.isfinite(v) and v <= -th) else 0)
            if rem > 0:
                rem -= 1
                if rem == 0:
                    if sig != 0 and np.sign(sig) == np.sign(pos_w):
                        pos_w, rem = sig * (inv_rho[t, j] / N), hold
                    else:
                        pos_w = 0.0
            if pos_w == 0.0 and sig != 0:
                pos_w, rem = sig * (inv_rho[t, j] / N), hold
            W[t, j] = pos_w
    return W


def main():
    df, ts_val, ts_tst, _ = load_metals_splits()
    # STRICT QUARANTINE: exclude Holdout completely!
    df_tv = df[df["ts"] < ts_tst].copy()
    assert int(df_tv["ts"].max()) < ts_tst
    mats = build_aligned_matrices(df_tv)
    idx_val = int(np.searchsorted(mats["ts"], ts_val))
    idx_end = len(mats["ts"])
    mats_tr = {k: (v[:idx_val] if isinstance(v, np.ndarray) and k != "tickers" else v) for k, v in mats.items()}
    q = fit_metals_quantiles(mats_tr)

    cands = [
        ("M1_TailAsym_24h", weights_m1(mats, q, 0.40, 24), 24, False),
        ("M2_PairSpread_RelR6", weights_m2(mats, q, 6, 1.0, 6), 6, True),
        ("M3_Diff6_Persist", weights_m3(mats, q, 6, 1.0, 6), 6, False),
    ]

    for cost_lbl, cost in [("Kalshi Metals Actual (2.72 bp/side)", COST_KALSHI_METALS), ("Generic Benchmark (7.00 bp/side)", COST_GENERIC_7BP)]:
        print("=" * 114)
        print(f"STEP 4 METALS VALIDATION — {cost_lbl} (HOLDOUT QUARANTINED)")
        print("=" * 114)
        print("TRAIN (60%):")
        print(fmt_row("Buy & Hold (EW-2)", buy_and_hold_benchmark(mats, 12, idx_val, cost)))
        for name, W, _, _ in cands:
            print(fmt_row(name, backtest_weights(mats, W, 12, idx_val, cost)))

        print("\nVALIDATION (20%):")
        bh_v = buy_and_hold_benchmark(mats, idx_val, idx_end, cost)
        print(fmt_row("Buy & Hold (EW-2)", bh_v))
        va = {}
        for name, W, hold, cm in cands:
            va[name] = backtest_weights(mats, W, idx_val, idx_end, cost)
            print(fmt_row(name, va[name]))

        if cost == COST_KALSHI_METALS:
            print("\n--- VALIDATION MATCHED RANDOM-ENTRY BENCHMARK (300 SIMS, 2.72 bp/side) ---")
            for name, W, hold, cm in cands:
                m = va[name]
                rb = random_entry_benchmark(mats, idx_val, idx_end, m["long_exp"], m["short_exp"], hold, common_mode=cm, n_sims=300, seed=42, cost_per_side=cost)
                p_sh = float((np.sum(rb["sh_all"] >= m["sharpe"]) + 1) / (len(rb["sh_all"]) + 1))
                p_rt = float((np.sum(rb["ret_all"] >= m["net_ret"]) + 1) / (len(rb["ret_all"]) + 1))
                print(f"  {name:22s}: Obs Sh={m['sharpe']:+5.2f} vs Rand={rb['sh_mean']:+5.2f} (p95={rb['sh_p95']:+5.2f}) p_Sh={p_sh:.3f} | Obs Ret={m['net_ret']*100:+6.2f}% vs Rand={rb['ret_mean']*100:+6.2f}% (p_Ret={p_rt:.3f})")

            print("\n--- VALIDATION +/-20% PARAMETER PERTURBATION (2.72 bp/side) ---")
            # M1: thresh in {0.32, 0.40, 0.48}, hold in {19, 24, 29}
            s1 = [backtest_weights(mats, weights_m1(mats, q, th, ho), idx_val, idx_end, cost) for th in (0.32, 0.40, 0.48) for ho in (19, 24, 29)]
            print(f"  M1_TailAsym_24h (9g)  : Sh min={min(x['sharpe'] for x in s1):+.2f}, med={np.median([x['sharpe'] for x in s1]):+.2f}, max={max(x['sharpe'] for x in s1):+.2f} | %pos={np.mean([x['net_ret']>0 for x in s1])*100:.0f}%")
            # M2: k in {5, 6, 7}, tm in {0.8, 1.0, 1.2}, hold in {5, 6, 7}
            s2 = [backtest_weights(mats, weights_m2(mats, q, kk, tm, ho), idx_val, idx_end, cost) for kk in (5, 6, 7) for tm in (0.8, 1.0, 1.2) for ho in (5, 6, 7)]
            print(f"  M2_PairSpread_RelR6(27): Sh min={min(x['sharpe'] for x in s2):+.2f}, med={np.median([x['sharpe'] for x in s2]):+.2f}, max={max(x['sharpe'] for x in s2):+.2f} | %pos={np.mean([x['net_ret']>0 for x in s2])*100:.0f}%")
            # M3: k in {5, 6, 7}, tm in {0.8, 1.0, 1.2}, hold in {5, 6, 7}
            s3 = [backtest_weights(mats, weights_m3(mats, q, kk, tm, ho), idx_val, idx_end, cost) for kk in (5, 6, 7) for tm in (0.8, 1.0, 1.2) for ho in (5, 6, 7)]
            print(f"  M3_Diff6_Persist (27g): Sh min={min(x['sharpe'] for x in s3):+.2f}, med={np.median([x['sharpe'] for x in s3]):+.2f}, max={max(x['sharpe'] for x in s3):+.2f} | %pos={np.mean([x['net_ret']>0 for x in s3])*100:.0f}%")

            print("\n--- VALIDATION 4 SUB-PERIODS (2.72 bp/side) ---")
            cuts = np.linspace(idx_val, idx_end, 5, dtype=int)
            for name, W, _, _ in [("Buy & Hold (EW-2)", np.full((len(mats["ts"]), 2), 0.5), 0, False)] + cands:
                cells, npos = [], 0
                for i in range(4):
                    mq = backtest_weights(mats, W, int(cuts[i]), int(cuts[i + 1]), cost)
                    if mq["net_ret"] > 0:
                        npos += 1
                    cells.append(f"Q{i+1}:{mq['net_ret']*100:+5.2f}%(Sh{mq['sharpe']:+4.1f})")
                print(f"  {name:22s}: " + " | ".join(cells) + f" | {npos}/4 pos")


if __name__ == "__main__":
    main()
