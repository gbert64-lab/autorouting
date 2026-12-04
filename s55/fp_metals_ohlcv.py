#!/usr/bin/env python3
"""Complete Reproducible First-Principles Raw OHLCV Study: Kalshi Precious Metals (Steps 1-5).

Series: KXGOLDPERP, KXSILVERPERP (1,994 aligned 1h bars, 3,984 raw (o,h,l,c,v) tuples).
Zero textbook indicators; strict chronological 60% / 20% / 20% split; zero lookahead
(decisions from bar t execute at open_{t+1}, open-to-open accounting).
Evaluates Frozen M3_Diff6_Persist ONCE on the final 20% Holdout under both:
  - Actual Kalshi Metals FCM Tier-0 friction: 0.0072% fee + 0.02% slippage = 2.72 bp/side
  - Generic benchmark friction              : 0.05%   fee + 0.02% slippage = 7.00 bp/side
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd

from fp_metals_step2 import load_metals_splits
from fp_step4_validate import build_aligned_matrices, backtest_weights

COST_KALSHI_METALS = 0.000072 + 0.0002
COST_GENERIC_7BP = 0.0005 + 0.0002


def fit_train_quantiles(mats: dict, idx_val: int) -> dict:
    h, l, c = mats["high"][:idx_val], mats["low"][:idx_val], mats["close"][:idx_val]
    rho = np.log(h / l)
    r6 = np.full_like(c, np.nan)
    r6[6:] = np.log(c[6:] / c[:-6])
    return {
        "r6_q75": float(np.quantile(np.abs(r6[np.isfinite(r6)]), 0.75)),
        "rho_q10": float(np.quantile(rho[np.isfinite(rho) & (rho > 0)], 0.10)),
        "rho_q50": float(np.quantile(rho[np.isfinite(rho) & (rho > 0)], 0.50)),
        "rho_q90": float(np.quantile(rho[np.isfinite(rho) & (rho > 0)], 0.90)),
    }


def weights_m3_frozen(mats: dict, q: dict, k: int = 6, hold: int = 6) -> np.ndarray:
    """Frozen M3_Diff6_Persist: 6-step raw log-difference with 1/rho scale normalization."""
    h, l, c = mats["high"], mats["low"], mats["close"]
    T, N = c.shape
    rk = np.full((T, N), np.nan)
    rk[k:] = np.log(c[k:] / c[:-k])
    rho = np.log(h / l)
    th = q["r6_q75"]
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
    mats = build_aligned_matrices(df)
    T, N = mats["open"].shape
    idx_val = int(np.searchsorted(mats["ts"], ts_val))
    idx_tst = int(np.searchsorted(mats["ts"], ts_tst))
    q = fit_train_quantiles(mats, idx_val)

    W_bh = np.full((T, N), 1.0 / N)
    W_m3 = weights_m3_frozen(mats, q, k=6, hold=6)

    splits = [
        ("TRAIN (60%)", 12, idx_val),
        ("VAL   (20%)", idx_val, idx_tst),
        ("HOLD  (20%)", idx_tst, T),
    ]
    out = {"quantiles": q, "results": {}}
    for cost_lbl, cost in [("Kalshi Metals Actual (2.72 bp/side)", COST_KALSHI_METALS), ("Generic Benchmark (7.00 bp/side)", COST_GENERIC_7BP)]:
        print("=" * 124)
        print(f"STEP 5 METALS HOLDOUT (RUN ONCE) — {cost_lbl}")
        print(f"Frozen M3_Diff6_Persist: k=6, r6_q75={q['r6_q75']*1e4:.1f}bp, rho=[{q['rho_q10']*1e4:.1f}, {q['rho_q50']*1e4:.1f}, {q['rho_q90']*1e4:.1f}]bp, hold=6h")
        print("=" * 124)
        hdr = f"{'Split':11s} | {'Strategy':20s} | {'NetRet':>8s} | {'Sharpe':>6s} | {'Sortino':>7s} | {'Calmar':>6s} | {'MaxDD':>6s} | {'PF':>5s} | {'Trades':>6s} | {'AvgTr':>8s} | {'WR':>5s} | {'Payoff':>6s} | {'Exp%':>5s} | {'WStrk':>5s} | {'WBar':>7s} | {'WTrd':>7s}"
        print(hdr)
        print("-" * len(hdr))
        for s_lbl, i0, i1 in splits:
            for name, W in [("Buy & Hold (EW-2)", W_bh), ("M3_Diff6 (FROZEN)", W_m3)]:
                m = backtest_weights(mats, W, i0, i1, cost)
                ms = {k: v for k, v in m.items() if k not in ("bar_rets", "eq_curve")}
                out["results"][f"{cost_lbl}|{s_lbl.strip()}|{name.strip()}"] = ms
                print(
                    f"{s_lbl:11s} | {name:20s} | {m['net_ret']*100:+7.2f}% | {m['sharpe']:+6.2f} | {m['sortino']:+7.2f} | "
                    f"{m['calmar']:+6.2f} | {m['max_dd']*100:5.2f}% | {m['pf']:5.2f} | {m['n_trades']:6d} | "
                    f"{m['avg_trade_bp']:+6.1f}bp | {m['win_rate']*100:4.1f}% | {m['payoff']:6.2f} | {m['exposure']*100:4.1f}% | "
                    f"{m['worst_streak']:5d} | {m['worst_bar']*100:+6.2f}% | {m['worst_trade']*100:+6.2f}%"
                )

    # Also check gross (0 bp) on Holdout ONCE
    m0 = backtest_weights(mats, W_m3, idx_tst, T, 0.0)
    print(f"\nHoldout Gross (0.0 bp/side) M3_Diff6_Persist: NetRet={m0['net_ret']*100:+.2f}%, Sharpe={m0['sharpe']:+.2f}, PF={m0['pf']:.2f}, AvgTr={m0['avg_trade_bp']:+.1f}bp")
    Path("/workspace/s55/fp_metals_results.json").write_text(json.dumps(out, indent=2))
    print("Saved /workspace/s55/fp_metals_results.json")


if __name__ == "__main__":
    main()
