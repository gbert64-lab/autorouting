#!/usr/bin/env python3
"""Step 3 & Step 4: Candidate Strategy Construction & Validation (ZERO HOLDOUT ACCESS).

Strictly excludes ts >= ts_tst.
Execution model:
  - Decisions computed strictly from raw OHLCV tuples up to bar t.
  - Trades execute strictly at next bar open o_{t+1} (open-to-open portfolio accounting).
  - Friction: 0.05% fee + 0.02% slippage = 0.07% (7 bp) per side (14 bp round-trip) on |dw|.
  - Shorting allowed: Yes (symmetric long/short, max portfolio gross leverage = 1.0x).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd

from fp_step2_explore import load_splits, UNIV

COST_PER_SIDE = 0.0005 + 0.0002  # 0.05% fee + 0.02% slippage = 7 bp per side


def build_aligned_matrices(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Pivot OHLCV onto the common hourly timestamp grid (T x N), strictly raw tuples."""
    ts_grid = np.sort(df["ts"].unique())
    tickers = sorted(df["ticker"].unique())
    mats = {"ts": ts_grid, "tickers": tickers}
    for col in ("open", "high", "low", "close", "volume"):
        piv = df.pivot(index="ts", columns="ticker", values=col).reindex(index=ts_grid, columns=tickers)
        mats[col] = piv.values.astype(float)
    return mats


def fit_train_quantiles(mats_tr: dict) -> dict:
    """Estimate ALL frozen empirical distribution scalars strictly on Train 60%."""
    o, h, l, c = mats_tr["open"], mats_tr["high"], mats_tr["low"], mats_tr["close"]
    rho = np.log(h / l)
    r12 = np.full_like(c, np.nan)
    r12[12:] = np.log(c[12:] / c[:-12])
    mkt_r12 = np.nanmean(r12, axis=1)
    mkt_rho = np.nanmean(rho, axis=1)

    abs_r12 = np.abs(r12[np.isfinite(r12)])
    abs_mr12 = np.abs(mkt_r12[np.isfinite(mkt_r12)])
    rho_v = rho[np.isfinite(rho) & (rho > 0)]
    mrho_v = mkt_rho[np.isfinite(mkt_rho) & (mkt_rho > 0)]

    return {
        "r12_q75": float(np.quantile(abs_r12, 0.75)),
        "mkt_r12_q75": float(np.quantile(abs_mr12, 0.75)),
        "rho_q10": float(np.quantile(rho_v, 0.10)),
        "rho_q50": float(np.quantile(rho_v, 0.50)),
        "rho_q90": float(np.quantile(rho_v, 0.90)),
        "mrho_q10": float(np.quantile(mrho_v, 0.10)),
        "mrho_q50": float(np.quantile(mrho_v, 0.50)),
        "mrho_q90": float(np.quantile(mrho_v, 0.90)),
    }


def generate_weights_s1(mats: dict, q: dict, k: int = 12, thresh_mult: float = 1.0, hold: int = 12) -> np.ndarray:
    """S1_Diff12_Persist: Single-series k-step raw log-difference persistence + 1/rho scale."""
    h, l, c = mats["high"], mats["low"], mats["close"]
    T, N = c.shape
    rk = np.full((T, N), np.nan)
    rk[k:] = np.log(c[k:] / c[:-k])
    rho = np.log(h / l)
    th = q["r12_q75"] * thresh_mult

    # Scale factor from raw single-bar rho (normalized so median rho -> 1.0, capped at 1.0 per slot)
    inv_rho = np.clip(q["rho_q50"] / np.clip(rho, q["rho_q10"], q["rho_q90"]), 0.25, 1.0)
    inv_rho = np.where(np.isfinite(inv_rho), inv_rho, 0.0)

    W = np.zeros((T, N), dtype=float)
    for j in range(N):
        pos = 0.0
        rem = 0
        for t in range(T):
            val = rk[t, j]
            sig = 0
            if np.isfinite(val):
                if val >= th:
                    sig = 1
                elif val <= -th:
                    sig = -1
            if rem > 0:
                rem -= 1
                if rem == 0:
                    # Roll-through only if same trigger persists; else exit cleanly
                    if sig != 0 and np.sign(sig) == np.sign(pos):
                        pos = sig * (inv_rho[t, j] / N)
                        rem = hold
                    else:
                        pos = 0.0
            if pos == 0.0 and sig != 0:
                pos = sig * (inv_rho[t, j] / N)
                rem = hold
            W[t, j] = pos
    return W


def generate_weights_s2(mats: dict, q: dict, k: int = 12, thresh_mult: float = 1.0, hold: int = 12) -> np.ndarray:
    """S2_CommonMode_Diff12: Cross-sectional mean k-step log-difference + 1/mkt_rho scale."""
    h, l, c = mats["high"], mats["low"], mats["close"]
    T, N = c.shape
    rk = np.full((T, N), np.nan)
    rk[k:] = np.log(c[k:] / c[:-k])
    mkt_rk = np.nanmean(rk, axis=1)
    mkt_rho = np.nanmean(np.log(h / l), axis=1)
    th = q["mkt_r12_q75"] * thresh_mult
    inv_mrho = np.clip(q["mrho_q50"] / np.clip(mkt_rho, q["mrho_q10"], q["mrho_q90"]), 0.25, 1.0)
    inv_mrho = np.where(np.isfinite(inv_mrho), inv_mrho, 0.0)

    W = np.zeros((T, N), dtype=float)
    pos_side = 0
    pos_sz = 0.0
    rem = 0
    for t in range(T):
        val = mkt_rk[t]
        sig = 0
        if np.isfinite(val):
            if val >= th:
                sig = 1
            elif val <= -th:
                sig = -1
        if rem > 0:
            rem -= 1
            if rem == 0:
                if sig != 0 and sig == pos_side:
                    pos_sz = inv_mrho[t]
                    rem = hold
                else:
                    pos_side = 0
                    pos_sz = 0.0
        if pos_side == 0 and sig != 0:
            pos_side = sig
            pos_sz = inv_mrho[t]
            rem = hold
        if pos_side != 0:
            valid = np.isfinite(c[t])
            cnt = int(valid.sum())
            if cnt > 0:
                W[t, valid] = pos_side * (pos_sz / cnt)
    return W


def generate_weights_s3(mats: dict, q: dict, delta_phi: float = 0.15, rho_mult: float = 1.0, hold: int = 6) -> np.ndarray:
    """S3_GeoPhi_CloseLoc: Pure single-bar dimensionless geometry phi=(c-l)/(h-l) gated by raw rho."""
    h, l, c = mats["high"], mats["low"], mats["close"]
    T, N = c.shape
    rng = h - l
    rho = np.log(h / l)
    phi = np.where(rng > 0, (c - l) / np.where(rng > 0, rng, 1.0), np.nan)
    rho_min = q["rho_q50"] * rho_mult

    W = np.zeros((T, N), dtype=float)
    for j in range(N):
        pos = 0.0
        rem = 0
        for t in range(T):
            ph, rh = phi[t, j], rho[t, j]
            sig = 0
            if np.isfinite(ph) and np.isfinite(rh) and rh >= rho_min:
                if ph <= delta_phi:
                    sig = 1
                elif ph >= 1.0 - delta_phi:
                    sig = -1
            if rem > 0:
                rem -= 1
                if rem == 0:
                    if sig != 0 and np.sign(sig) == np.sign(pos):
                        pos = sig / N
                        rem = hold
                    else:
                        pos = 0.0
            if pos == 0.0 and sig != 0:
                pos = sig / N
                rem = hold
            W[t, j] = pos
    return W


def backtest_weights(
    mats: dict,
    W_full: np.ndarray,
    idx_start: int,
    idx_end: int,
    cost_per_side: float = COST_PER_SIDE,
) -> dict:
    """Exact open-to-open portfolio backtest on slice [idx_start, idx_end).

    Signal W[t] computed after bar t closes executes at open[t+1] and earns open[t+1] -> open[t+2].
    Start flat (prev_w = 0) at idx_start and liquidate at idx_end-1 open so each split is self-contained.
    """
    o = mats["open"]
    ts = mats["ts"]
    T, N = o.shape
    # Active return steps: signal at t in [idx_start, idx_end - 2], executes at o[t+1], earns o[t+1]->o[t+2]
    # Note: W_full[t] is strictly causal from <= t (we pass full history up to idx_end only for lagging!)
    prev_w = np.zeros(N, dtype=float)
    eq = 1.0
    eq_curve = [1.0]
    bar_rets = []
    exposures = []
    long_exp = []
    short_exp = []
    turnovers = []

    # Track individual asset trades for trade-level stats
    open_tr = {}  # j -> (entry_t, side, w_abs, cum_net_on_trade)
    closed_trades = []  # net return per unit notional (or weighted pnl)

    last_t = min(idx_end - 2, T - 3)
    for t in range(idx_start, last_t + 1):
        # Target weight decided at bar t, executed at o[t+1]
        w_tgt = W_full[t].copy()
        # Require valid o[t+1] and o[t+2] to trade/mark; otherwise hold prev_w at 0 return
        o1, o2 = o[t + 1], o[t + 2]
        ok = np.isfinite(o1) & np.isfinite(o2) & (o1 > 0) & (o2 > 0)
        w = np.where(ok, w_tgt, prev_w)
        # Enforce 1.0x gross cap
        gross = float(np.sum(np.abs(w)))
        if gross > 1.0 + 1e-12:
            w = w / gross
            gross = 1.0

        dw = np.abs(w - prev_w)
        # Turnover cost at o[t+1]
        to = float(np.sum(dw))
        cost = to * cost_per_side

        # Return from o[t+1] to o[t+2]
        step_r = np.where(ok, (o2 / o1) - 1.0, 0.0)
        gross_pnl = float(np.dot(w, step_r))
        net_r = gross_pnl - cost

        # Track discrete asset-level trades
        for j in range(N):
            pj, wj = prev_w[j], w[j]
            if abs(pj) > 1e-12 and (abs(wj) <= 1e-12 or np.sign(wj) != np.sign(pj)):
                # Close previous trade at o[t+1]
                tr = open_tr.pop(j, None)
                if tr is not None:
                    tr["pnl"] -= abs(pj) * cost_per_side  # exit cost
                    tr["ret_on_notional"] = tr["pnl"] / max(tr["notional"], 1e-12)
                    closed_trades.append(tr)
            if abs(wj) > 1e-12 and (abs(pj) <= 1e-12 or np.sign(wj) != np.sign(pj)):
                open_tr[j] = {
                    "ticker_idx": j, "open_t": t + 1, "side": int(np.sign(wj)),
                    "notional": abs(wj), "pnl": -abs(wj) * cost_per_side, "bars": 0,
                }
            if j in open_tr:
                open_tr[j]["pnl"] += wj * step_r[j]
                open_tr[j]["bars"] += 1

        eq *= (1.0 + net_r)
        eq_curve.append(eq)
        bar_rets.append(net_r)
        exposures.append(gross)
        long_exp.append(float(np.sum(np.maximum(w, 0.0))))
        short_exp.append(float(np.sum(np.maximum(-w, 0.0))))
        turnovers.append(to)
        prev_w = w

    # Close any open positions at end of slice
    end_to = float(np.sum(np.abs(prev_w)))
    if end_to > 0:
        end_cost = end_to * cost_per_side
        eq *= (1.0 - end_cost)
        eq_curve[-1] = eq
        bar_rets[-1] -= end_cost
        for j, tr in list(open_tr.items()):
            tr["pnl"] -= abs(prev_w[j]) * cost_per_side
            tr["ret_on_notional"] = tr["pnl"] / max(tr["notional"], 1e-12)
            closed_trades.append(tr)

    eq_arr = np.array(eq_curve, dtype=float)
    r_arr = np.array(bar_rets, dtype=float)
    tot_ret = float(eq_arr[-1] - 1.0)
    n_bars = len(r_arr)
    years = n_bars / 8760.0
    cagr = (eq_arr[-1] ** (1.0 / max(years, 1e-6)) - 1.0) if eq_arr[-1] > 0 else -1.0

    # Daily resampled Sharpe / Sortino (standard industry metric, avoids 1h zero-bar distortion)
    ts_slice = ts[idx_start + 1:last_t + 2]
    eq_s = pd.Series(eq_arr[1:], index=pd.to_datetime(ts_slice, unit="s", utc=True))
    d_eq = eq_s.resample("1D").last().ffill()
    d_ret = d_eq.pct_change().dropna().values
    # Hourly Sharpe & Daily Sharpe (report hourly annualized + daily annualized for transparency)
    r_sd = float(np.std(r_arr, ddof=1)) if n_bars > 1 else 0.0
    ann_sh = (float(np.mean(r_arr)) / r_sd * math.sqrt(8760.0)) if r_sd > 1e-12 else 0.0
    down = r_arr[r_arr < 0]
    down_sd = math.sqrt(float(np.mean(down ** 2))) if len(down) > 0 else 0.0
    ann_sort = (float(np.mean(r_arr)) / down_sd * math.sqrt(8760.0)) if down_sd > 1e-12 else 0.0

    peak = np.maximum.accumulate(eq_arr)
    dd = 1.0 - eq_arr / peak
    max_dd = float(np.max(dd)) if len(dd) else 0.0
    calmar = (cagr / max_dd) if max_dd > 1e-9 else 0.0

    # Trade metrics
    n_tr = len(closed_trades)
    tr_rets = np.array([tr["ret_on_notional"] for tr in closed_trades], dtype=float) if n_tr else np.array([])
    tr_pnls = np.array([tr["pnl"] for tr in closed_trades], dtype=float) if n_tr else np.array([])
    wins = tr_pnls[tr_pnls > 0]
    losses = tr_pnls[tr_pnls <= 0]
    pf = float(np.sum(wins) / max(-np.sum(losses), 1e-12)) if len(losses) else (99.0 if len(wins) else 0.0)
    wr = float(np.mean(tr_pnls > 0)) if n_tr else 0.0
    avg_win = float(np.mean(tr_rets[tr_rets > 0])) if np.any(tr_rets > 0) else 0.0
    avg_loss = float(np.mean(-tr_rets[tr_rets <= 0])) if np.any(tr_rets <= 0) else 0.0
    payoff = (avg_win / avg_loss) if avg_loss > 1e-12 else 0.0
    avg_tr_bp = float(np.mean(tr_rets) * 1e4) if n_tr else 0.0

    # Worst losing streak & worst single trade / bar
    worst_streak = cur = 0
    for p_v in tr_pnls:
        if p_v <= 0:
            cur += 1
            worst_streak = max(worst_streak, cur)
        else:
            cur = 0
    worst_bar = float(np.min(r_arr)) if n_bars else 0.0
    worst_tr = float(np.min(tr_rets)) if n_tr else 0.0

    return {
        "net_ret": tot_ret, "cagr": cagr, "sharpe": ann_sh, "sortino": ann_sort, "calmar": calmar,
        "max_dd": max_dd, "pf": pf, "n_trades": n_tr, "avg_trade_bp": avg_tr_bp,
        "win_rate": wr, "payoff": payoff, "exposure": float(np.mean(exposures)) if exposures else 0.0,
        "long_exp": float(np.mean(long_exp)) if long_exp else 0.0,
        "short_exp": float(np.mean(short_exp)) if short_exp else 0.0,
        "turnover_day": float(np.mean(turnovers) * 24.0) if turnovers else 0.0,
        "worst_streak": worst_streak, "worst_bar": worst_bar, "worst_trade": worst_tr,
        "bar_rets": r_arr, "eq_curve": eq_arr,
    }


def buy_and_hold_benchmark(mats: dict, idx_start: int, idx_end: int, cost_per_side: float = COST_PER_SIDE) -> dict:
    T, N = mats["open"].shape
    W = np.full((T, N), 1.0 / N, dtype=float)
    return backtest_weights(mats, W, idx_start, idx_end, cost_per_side)


def random_entry_benchmark(
    mats: dict,
    idx_start: int,
    idx_end: int,
    target_long_exp: float,
    target_short_exp: float,
    hold: int,
    common_mode: bool = False,
    n_sims: int = 300,
    seed: int = 42,
    cost_per_side: float = COST_PER_SIDE,
) -> dict:
    """Random-entry Monte Carlo benchmark matched to exposure, L/S mix, and holding period."""
    rng = np.random.default_rng(seed)
    T, N = mats["open"].shape
    o = mats["open"]
    # Fast vectorized open-to-open return matrix on slice
    last_t = min(idx_end - 2, T - 3)
    M = last_t - idx_start + 1
    o1 = o[idx_start + 1:last_t + 2]
    o2 = o[idx_start + 2:last_t + 3]
    ok = np.isfinite(o1) & np.isfinite(o2) & (o1 > 0) & (o2 > 0)
    R = np.where(ok, o2 / np.where(ok, o1, 1.0) - 1.0, 0.0)

    tot_exp = target_long_exp + target_short_exp
    p_long_given_active = target_long_exp / max(tot_exp, 1e-9)
    # Probability of entering a new hold-bar block when flat so steady-state occupancy ≈ tot_exp:
    # occupancy = p * H / (1 + p * (H - 1)) -> p = occ / (H * (1 - occ) + occ)
    p_enter = min(0.99, tot_exp / max(hold * (1.0 - tot_exp) + tot_exp, 1e-9))

    sh_list, ret_list = [], []
    for _ in range(n_sims):
        W = np.zeros((M, N), dtype=float)
        if common_mode:
            t = 0
            while t < M:
                if rng.random() < p_enter:
                    sd = 1.0 if rng.random() < p_long_given_active else -1.0
                    W[t:min(M, t + hold), :] = sd / N
                    t += hold
                else:
                    t += 1
        else:
            for j in range(N):
                t = 0
                while t < M:
                    if rng.random() < p_enter:
                        sd = 1.0 if rng.random() < p_long_given_active else -1.0
                        W[t:min(M, t + hold), j] = sd / N
                        t += hold
                    else:
                        t += 1
        prev = np.vstack([np.zeros((1, N)), W[:-1]])
        to = np.sum(np.abs(W - prev), axis=1)
        r = np.sum(W * R, axis=1) - to * cost_per_side
        r[-1] -= float(np.sum(np.abs(W[-1]))) * cost_per_side
        eq_end = float(np.prod(1.0 + r))
        sd = float(np.std(r, ddof=1))
        sh = (float(np.mean(r)) / sd * math.sqrt(8760.0)) if sd > 1e-12 else 0.0
        sh_list.append(sh)
        ret_list.append(eq_end - 1.0)
    return {
        "sh_mean": float(np.mean(sh_list)), "sh_p95": float(np.quantile(sh_list, 0.95)),
        "ret_mean": float(np.mean(ret_list)), "ret_p95": float(np.quantile(ret_list, 0.95)),
        "sh_all": np.array(sh_list), "ret_all": np.array(ret_list),
    }


def fmt_row(name: str, m: dict) -> str:
    return (
        f"  {name:22s} | Ret {m['net_ret']*100:+6.2f}% | Sh {m['sharpe']:+5.2f} | So {m['sortino']:+5.2f} | "
        f"DD {m['max_dd']*100:5.2f}% | PF {m['pf']:4.2f} | Tr {m['n_trades']:4d} | Avg {m['avg_trade_bp']:+6.1f}bp | "
        f"WR {m['win_rate']*100:4.1f}% | Exp {m['exposure']*100:4.1f}% (L{m['long_exp']*100:3.0f}/S{m['short_exp']*100:3.0f})"
    )


def main():
    df, ts_val, ts_tst, uniq_ts = load_splits()
    # HARD QUARANTINE: drop Holdout 20% completely before building matrices!
    df_tv = df[df["ts"] < ts_tst].copy()
    assert int(df_tv["ts"].max()) < ts_tst, "HOLDOUT LEAKAGE!"

    mats = build_aligned_matrices(df_tv)
    idx_val = int(np.searchsorted(mats["ts"], ts_val))
    idx_end = len(mats["ts"])
    mats_tr = {k: (v[:idx_val] if isinstance(v, np.ndarray) and k != "tickers" else v) for k, v in mats.items()}
    q = fit_train_quantiles(mats_tr)

    print("=" * 116)
    print("STEP 4: ANTI-OVERFITTING & VALIDATION (TRAIN 60% vs VALIDATION 20% — HOLDOUT QUARANTINED)")
    print(f"Friction: 0.05% fee + 0.02% slippage = {COST_PER_SIDE*1e4:.1f} bp/side ({COST_PER_SIDE*2e4:.1f} bp RT) | Shorting: YES")
    print(f"Frozen Train Quantiles: " + ", ".join(f"{k}={v*1e4:.1f}bp" for k, v in q.items()))
    print("=" * 116)

    cands = [
        ("S1_Diff12_Persist", generate_weights_s1(mats, q, k=12, thresh_mult=1.0, hold=12), 12, False),
        ("S2_CommonMode_Diff12", generate_weights_s2(mats, q, k=12, thresh_mult=1.0, hold=12), 12, True),
        ("S3_GeoPhi_CloseLoc", generate_weights_s3(mats, q, delta_phi=0.15, rho_mult=1.0, hold=6), 6, False),
    ]

    bh_tr = buy_and_hold_benchmark(mats, 12, idx_val)
    bh_va = buy_and_hold_benchmark(mats, idx_val, idx_end)

    print("\n--- 4.1 HEAD-TO-HEAD PERFORMANCE: TRAIN (60%) vs VALIDATION (20%) ---")
    print("TRAIN (60%):")
    print(fmt_row("Buy & Hold (EW-11)", bh_tr))
    tr_res, va_res = {}, {}
    for name, W, hold, cm in cands:
        tr_res[name] = backtest_weights(mats, W, 12, idx_val)
        print(fmt_row(name, tr_res[name]))

    print("\nVALIDATION (20%):")
    print(fmt_row("Buy & Hold (EW-11)", bh_va))
    for name, W, hold, cm in cands:
        va_res[name] = backtest_weights(mats, W, idx_val, idx_end)
        print(fmt_row(name, va_res[name]))

    # Check orthogonality on Validation
    print("\n--- 4.2 PAIRWISE CORRELATION OF VALIDATION HOURLY RETURNS ---")
    r_mat = np.column_stack([va_res[n]["bar_rets"] for n, _, _, _ in cands] + [bh_va["bar_rets"]])
    lbls = [n for n, _, _, _ in cands] + ["BuyHold"]
    C = np.corrcoef(r_mat.T)
    print("  " + f"{'':22s}" + "".join(f"{l[:12]:>14s}" for l in lbls))
    for i, l in enumerate(lbls):
        print("  " + f"{l:22s}" + "".join(f"{C[i, j]:+14.3f}" for j in range(len(lbls))))

    # Benchmark 2: Random-Entry Monte Carlo (300 matched sims per candidate on Validation)
    print("\n--- 4.3 MATCHED RANDOM-ENTRY BENCHMARK ON VALIDATION (300 SIMS EACH) ---")
    for name, W, hold, cm in cands:
        m = va_res[name]
        rb = random_entry_benchmark(mats, idx_val, idx_end, m["long_exp"], m["short_exp"], hold, common_mode=cm, n_sims=300, seed=42)
        p_sh = float((np.sum(rb["sh_all"] >= m["sharpe"]) + 1) / (len(rb["sh_all"]) + 1))
        p_ret = float((np.sum(rb["ret_all"] >= m["net_ret"]) + 1) / (len(rb["ret_all"]) + 1))
        print(f"  {name:22s}: Obs Sh={m['sharpe']:+5.2f} vs Rand mean={rb['sh_mean']:+5.2f} (p95={rb['sh_p95']:+5.2f}) -> p_Sh={p_sh:.3f} | Obs Ret={m['net_ret']*100:+6.2f}% vs Rand={rb['ret_mean']*100:+6.2f}% (p_Ret={p_ret:.3f})")

    # Benchmark 3: +/-20% Parameter Perturbation Test on Validation
    print("\n--- 4.4 +/-20% PARAMETER PERTURBATION ROBUSTNESS TEST ON VALIDATION ---")
    # S1: k in {10, 12, 14}, thresh_mult in {0.8, 1.0, 1.2}, hold in {10, 12, 14}
    s1_sh, s1_rt = [], []
    for k in (10, 12, 14):
        for tm in (0.8, 1.0, 1.2):
            for ho in (10, 12, 14):
                m = backtest_weights(mats, generate_weights_s1(mats, q, k=k, thresh_mult=tm, hold=ho), idx_val, idx_end)
                s1_sh.append(m["sharpe"]); s1_rt.append(m["net_ret"])
    print(f"  S1_Diff12_Persist (27 grids): Sh min={min(s1_sh):+.2f}, med={np.median(s1_sh):+.2f}, max={max(s1_sh):+.2f} | %pos={(np.mean(np.array(s1_rt)>0))*100:.0f}% | Ret med={np.median(s1_rt)*100:+.2f}%")

    # S2: k in {10, 12, 14}, thresh_mult in {0.8, 1.0, 1.2}, hold in {10, 12, 14}
    s2_sh, s2_rt = [], []
    for k in (10, 12, 14):
        for tm in (0.8, 1.0, 1.2):
            for ho in (10, 12, 14):
                m = backtest_weights(mats, generate_weights_s2(mats, q, k=k, thresh_mult=tm, hold=ho), idx_val, idx_end)
                s2_sh.append(m["sharpe"]); s2_rt.append(m["net_ret"])
    print(f"  S2_CommonMode_Diff12 (27 g) : Sh min={min(s2_sh):+.2f}, med={np.median(s2_sh):+.2f}, max={max(s2_sh):+.2f} | %pos={(np.mean(np.array(s2_rt)>0))*100:.0f}% | Ret med={np.median(s2_rt)*100:+.2f}%")

    # S3: delta_phi in {0.12, 0.15, 0.18}, rho_mult in {0.8, 1.0, 1.2}, hold in {5, 6, 7}
    s3_sh, s3_rt = [], []
    for dp in (0.12, 0.15, 0.18):
        for rm in (0.8, 1.0, 1.2):
            for ho in (5, 6, 7):
                m = backtest_weights(mats, generate_weights_s3(mats, q, delta_phi=dp, rho_mult=rm, hold=ho), idx_val, idx_end)
                s3_sh.append(m["sharpe"]); s3_rt.append(m["net_ret"])
    print(f"  S3_GeoPhi_CloseLoc (27 g)   : Sh min={min(s3_sh):+.2f}, med={np.median(s3_sh):+.2f}, max={max(s3_sh):+.2f} | %pos={(np.mean(np.array(s3_rt)>0))*100:.0f}% | Ret med={np.median(s3_rt)*100:+.2f}%")

    # Benchmark 4: Walk-Forward Sub-Period Stability across 4 equal Validation sub-windows (~8.75d each)
    print("\n--- 4.5 VALIDATION SUB-PERIOD STABILITY (4 CHRONOLOGICAL QUARTERS OF VAL) ---")
    cuts = np.linspace(idx_val, idx_end, 5, dtype=int)
    for name, W, _, _ in [("Buy & Hold (EW-11)", np.full((len(mats["ts"]), len(mats["tickers"])), 1.0/len(mats["tickers"])), 0, False)] + cands:
        cells = []
        n_pos = 0
        for i in range(4):
            m = backtest_weights(mats, W, int(cuts[i]), int(cuts[i+1]))
            if m["net_ret"] > 0:
                n_pos += 1
            cells.append(f"Q{i+1}:{m['net_ret']*100:+5.2f}%(Sh{m['sharpe']:+4.1f})")
        print(f"  {name:22s}: " + " | ".join(cells) + f" | {n_pos}/4 pos")

    # Friction sensitivity on Validation (0bp gross, 2bp Kalshi maker, 7bp primary, 14bp Kalshi FCM taker)
    print("\n--- 4.6 VALIDATION FRICTION SENSITIVITY (GROSS 0bp / MAKER 2bp / PRIMARY 7bp / FCM 14bp PER SIDE) ---")
    for name, W, _, _ in cands:
        cells = []
        for bps in (0.0, 2.0, 7.0, 14.0):
            m = backtest_weights(mats, W, idx_val, idx_end, cost_per_side=bps / 1e4)
            cells.append(f"{bps:2.0f}bp:{m['net_ret']*100:+6.2f}%(Sh{m['sharpe']:+5.2f})")
        print(f"  {name:22s}: " + " | ".join(cells))


if __name__ == "__main__":
    main()
