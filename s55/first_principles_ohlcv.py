#!/usr/bin/env python3
"""First-Principles Quantitative Discovery from Raw OHLCV Candles (Steps 1-5 Reproducible Pipeline).

Hard Constraints Enforced:
  - Strictly raw discrete-time tuples (open_t, high_t, low_t, close_t, volume_t).
  - Zero textbook indicators (no SMA/EMA/WMA, MACD, RSI, Stochastics, Bollinger, ATR,
    ADX, Ichimoku, VWAP, Fibonacci, Pivots, Donchian/Keltner, candlestick/chart patterns).
  - Strict chronological 60% / 20% / 20% split on aligned 1h grid across 11 full-span
    24/7 Kalshi perpetual series (46,202 bars total).
  - Zero look-ahead: signal at bar t executes strictly at open_{t+1}; PnL is open-to-open.
  - Explicit friction: 0.05% fee + 0.02% slippage = 0.07% (7 bp) per side (14 bp RT).
  - Shorting allowed: Yes (symmetric long/short, max portfolio gross leverage = 1.0x).
  - Holdout (final 20%) is evaluated ONCE ONLY at Step 5 on the single frozen strategy.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd

DATA_PATH = Path("/workspace/perps/kalshi_real/candles_1h.parquet")
UNIV = [
    "KXBTCPERP", "KXETHPERP", "KXSOLPERP", "KXXRPPERP", "KXHYPEPERP",
    "KXLINKPERP", "KXSUIPERP", "KXLTCPERP", "KXKSHIBPERP", "KXBCHPERP", "KXDOGEPERP",
]
COST_PER_SIDE = 0.0005 + 0.0002  # 0.05% fee + 0.02% slippage = 7 bp/side (14 bp RT)


def load_raw_ohlcv_panel():
    df = pd.read_parquet(DATA_PATH)[["ticker", "ts", "open", "high", "low", "close", "volume"]].copy()
    df = df[df["ticker"].isin(UNIV)].copy()
    t0 = df.groupby("ticker")["ts"].min().max()
    t1 = df.groupby("ticker")["ts"].max().min()
    df = df[(df["ts"] >= t0) & (df["ts"] <= t1)].sort_values(["ticker", "ts"]).reset_index(drop=True)

    ts_grid = np.sort(df["ts"].unique())
    tickers = sorted(df["ticker"].unique())
    n_ts = len(ts_grid)
    idx_val = int(round(0.60 * n_ts))
    idx_tst = int(round(0.80 * n_ts))

    mats = {"ts": ts_grid, "tickers": tickers}
    for col in ("open", "high", "low", "close", "volume"):
        mats[col] = df.pivot(index="ts", columns="ticker", values=col).reindex(index=ts_grid, columns=tickers).values.astype(float)
    return df, mats, idx_val, idx_tst


def safe_row_mean(arr: np.ndarray) -> np.ndarray:
    cnt = np.sum(np.isfinite(arr), axis=1)
    s = np.nansum(arr, axis=1)
    out = np.full(arr.shape[0], np.nan)
    ok = cnt > 0
    out[ok] = s[ok] / cnt[ok]
    return out


def fit_train_quantiles(mats: dict, idx_val: int) -> dict:
    """Estimate ALL empirical quantiles strictly on Train [0, idx_val)."""
    h, l, c = mats["high"][:idx_val], mats["low"][:idx_val], mats["close"][:idx_val]
    rho = np.log(h / l)
    r12 = np.full_like(c, np.nan)
    r12[12:] = np.log(c[12:] / c[:-12])
    mkt_r12 = safe_row_mean(r12)
    mkt_rho = safe_row_mean(rho)

    return {
        "r12_q75": float(np.quantile(np.abs(r12[np.isfinite(r12)]), 0.75)),
        "mkt_r12_q75": float(np.quantile(np.abs(mkt_r12[np.isfinite(mkt_r12)]), 0.75)),
        "rho_q10": float(np.quantile(rho[np.isfinite(rho) & (rho > 0)], 0.10)),
        "rho_q50": float(np.quantile(rho[np.isfinite(rho) & (rho > 0)], 0.50)),
        "rho_q90": float(np.quantile(rho[np.isfinite(rho) & (rho > 0)], 0.90)),
        "mrho_q10": float(np.quantile(mkt_rho[np.isfinite(mkt_rho) & (mkt_rho > 0)], 0.10)),
        "mrho_q50": float(np.quantile(mkt_rho[np.isfinite(mkt_rho) & (mkt_rho > 0)], 0.50)),
        "mrho_q90": float(np.quantile(mkt_rho[np.isfinite(mkt_rho) & (mkt_rho > 0)], 0.90)),
    }


def weights_s1(mats: dict, q: dict, k: int = 12, thresh_mult: float = 1.0, hold: int = 12) -> np.ndarray:
    h, l, c = mats["high"], mats["low"], mats["close"]
    T, N = c.shape
    rk = np.full((T, N), np.nan)
    rk[k:] = np.log(c[k:] / c[:-k])
    rho = np.log(h / l)
    th = q["r12_q75"] * thresh_mult
    inv_rho = np.where(np.isfinite(rho), np.clip(q["rho_q50"] / np.clip(rho, q["rho_q10"], q["rho_q90"]), 0.25, 1.0), 0.0)

    W = np.zeros((T, N), dtype=float)
    for j in range(N):
        pos, rem = 0.0, 0
        for t in range(T):
            v = rk[t, j]
            sig = 1 if (np.isfinite(v) and v >= th) else (-1 if (np.isfinite(v) and v <= -th) else 0)
            if rem > 0:
                rem -= 1
                if rem == 0:
                    if sig != 0 and np.sign(sig) == np.sign(pos):
                        pos, rem = sig * (inv_rho[t, j] / N), hold
                    else:
                        pos = 0.0
            if pos == 0.0 and sig != 0:
                pos, rem = sig * (inv_rho[t, j] / N), hold
            W[t, j] = pos
    return W


def weights_s2(mats: dict, q: dict, k: int = 12, thresh_mult: float = 1.0, hold: int = 12) -> np.ndarray:
    h, l, c = mats["high"], mats["low"], mats["close"]
    T, N = c.shape
    rk = np.full((T, N), np.nan)
    rk[k:] = np.log(c[k:] / c[:-k])
    mkt_rk = safe_row_mean(rk)
    mkt_rho = safe_row_mean(np.log(h / l))
    th = q["mkt_r12_q75"] * thresh_mult
    inv_m = np.where(np.isfinite(mkt_rho), np.clip(q["mrho_q50"] / np.clip(mkt_rho, q["mrho_q10"], q["mrho_q90"]), 0.25, 1.0), 0.0)

    W = np.zeros((T, N), dtype=float)
    ps, sz, rem = 0, 0.0, 0
    for t in range(T):
        v = mkt_rk[t]
        sig = 1 if (np.isfinite(v) and v >= th) else (-1 if (np.isfinite(v) and v <= -th) else 0)
        if rem > 0:
            rem -= 1
            if rem == 0:
                if sig != 0 and sig == ps:
                    sz, rem = inv_m[t], hold
                else:
                    ps, sz = 0, 0.0
        if ps == 0 and sig != 0:
            ps, sz, rem = sig, inv_m[t], hold
        if ps != 0:
            valid = np.isfinite(c[t])
            cnt = int(valid.sum())
            if cnt > 0:
                W[t, valid] = ps * (sz / cnt)
    return W


def weights_s3(mats: dict, q: dict, delta_phi: float = 0.15, rho_mult: float = 1.0, hold: int = 6) -> np.ndarray:
    """Frozen S3_GeoPhi_CloseLoc: pure intra-bar close location phi=(c-l)/(h-l) gated by raw rho."""
    h, l, c = mats["high"], mats["low"], mats["close"]
    T, N = c.shape
    rng = h - l
    rho = np.log(h / l)
    phi = np.where(rng > 0, (c - l) / np.where(rng > 0, rng, 1.0), np.nan)
    rho_min = q["rho_q50"] * rho_mult

    W = np.zeros((T, N), dtype=float)
    for j in range(N):
        pos, rem = 0.0, 0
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
                        pos, rem = sig / N, hold
                    else:
                        pos = 0.0
            if pos == 0.0 and sig != 0:
                pos, rem = sig / N, hold
            W[t, j] = pos
    return W


def backtest_slice(mats: dict, W: np.ndarray, i0: int, i1: int, cost_per_side: float = COST_PER_SIDE) -> dict:
    o = mats["open"]
    T, N = o.shape
    prev_w = np.zeros(N, dtype=float)
    eq = 1.0
    eq_curve = [1.0]
    bar_rets, exposures, l_exp, s_exp = [], [], [], []
    open_tr, closed = {}, []

    last_t = min(i1 - 2, T - 3)
    for t in range(i0, last_t + 1):
        w_tgt = W[t].copy()
        o1, o2 = o[t + 1], o[t + 2]
        ok = np.isfinite(o1) & np.isfinite(o2) & (o1 > 0) & (o2 > 0)
        w = np.where(ok, w_tgt, prev_w)
        gross = float(np.sum(np.abs(w)))
        if gross > 1.0 + 1e-12:
            w /= gross
            gross = 1.0
        to = float(np.sum(np.abs(w - prev_w)))
        step_r = np.where(ok, o2 / np.where(ok, o1, 1.0) - 1.0, 0.0)
        net_r = float(np.dot(w, step_r)) - to * cost_per_side

        for j in range(N):
            pj, wj = prev_w[j], w[j]
            if abs(pj) > 1e-12 and (abs(wj) <= 1e-12 or np.sign(wj) != np.sign(pj)):
                tr = open_tr.pop(j, None)
                if tr is not None:
                    tr["pnl"] -= abs(pj) * cost_per_side
                    tr["ret"] = tr["pnl"] / max(tr["notional"], 1e-12)
                    closed.append(tr)
            if abs(wj) > 1e-12 and (abs(pj) <= 1e-12 or np.sign(wj) != np.sign(pj)):
                open_tr[j] = {"notional": abs(wj), "pnl": -abs(wj) * cost_per_side}
            if j in open_tr:
                open_tr[j]["pnl"] += wj * step_r[j]

        eq *= (1.0 + net_r)
        eq_curve.append(eq)
        bar_rets.append(net_r)
        exposures.append(gross)
        l_exp.append(float(np.sum(np.maximum(w, 0.0))))
        s_exp.append(float(np.sum(np.maximum(-w, 0.0))))
        prev_w = w

    end_to = float(np.sum(np.abs(prev_w)))
    if end_to > 0:
        ec = end_to * cost_per_side
        eq *= (1.0 - ec)
        eq_curve[-1] = eq
        bar_rets[-1] -= ec
        for j, tr in list(open_tr.items()):
            tr["pnl"] -= abs(prev_w[j]) * cost_per_side
            tr["ret"] = tr["pnl"] / max(tr["notional"], 1e-12)
            closed.append(tr)

    eq_arr = np.array(eq_curve)
    r_arr = np.array(bar_rets)
    n_b = len(r_arr)
    yrs = n_b / 8760.0
    cagr = (eq_arr[-1] ** (1.0 / max(yrs, 1e-6)) - 1.0) if eq_arr[-1] > 0 else -1.0
    sd = float(np.std(r_arr, ddof=1)) if n_b > 1 else 0.0
    sh = (float(np.mean(r_arr)) / sd * math.sqrt(8760.0)) if sd > 1e-12 else 0.0
    dn = r_arr[r_arr < 0]
    dn_sd = math.sqrt(float(np.mean(dn ** 2))) if len(dn) else 0.0
    sortino = (float(np.mean(r_arr)) / dn_sd * math.sqrt(8760.0)) if dn_sd > 1e-12 else 0.0
    max_dd = float(np.max(1.0 - eq_arr / np.maximum.accumulate(eq_arr)))
    calmar = cagr / max_dd if max_dd > 1e-9 else 0.0

    n_tr = len(closed)
    rets = np.array([tr["ret"] for tr in closed]) if n_tr else np.array([])
    pnls = np.array([tr["pnl"] for tr in closed]) if n_tr else np.array([])
    wins, losses = pnls[pnls > 0], pnls[pnls <= 0]
    pf = float(np.sum(wins) / max(-np.sum(losses), 1e-12)) if len(losses) else (99.0 if len(wins) else 0.0)
    wr = float(np.mean(pnls > 0)) if n_tr else 0.0
    aw = float(np.mean(rets[rets > 0])) if np.any(rets > 0) else 0.0
    al = float(np.mean(-rets[rets <= 0])) if np.any(rets <= 0) else 0.0
    payoff = aw / al if al > 1e-12 else 0.0
    worst_streak = cur = 0
    for pv in pnls:
        cur = cur + 1 if pv <= 0 else 0
        worst_streak = max(worst_streak, cur)

    return {
        "net_ret": float(eq_arr[-1] - 1.0), "cagr": cagr, "sharpe": sh, "sortino": sortino, "calmar": calmar,
        "max_dd": max_dd, "pf": pf, "n_trades": n_tr, "avg_trade_bp": float(np.mean(rets) * 1e4) if n_tr else 0.0,
        "win_rate": wr, "payoff": payoff, "exposure": float(np.mean(exposures)),
        "long_exp": float(np.mean(l_exp)), "short_exp": float(np.mean(s_exp)),
        "worst_streak": worst_streak, "worst_bar": float(np.min(r_arr)),
        "worst_trade": float(np.min(rets)) if n_tr else 0.0,
    }


def main():
    _, mats, idx_val, idx_tst = load_raw_ohlcv_panel()
    T, N = mats["open"].shape
    q = fit_train_quantiles(mats, idx_val)

    W_bh = np.full((T, N), 1.0 / N)
    W_s1 = weights_s1(mats, q, k=12, thresh_mult=1.0, hold=12)
    W_s2 = weights_s2(mats, q, k=12, thresh_mult=1.0, hold=12)
    # SINGLE FROZEN STRATEGY SELECTED FOR STEP 5 (least-failing on Val; zero post-Val edits!):
    W_s3 = weights_s3(mats, q, delta_phi=0.15, rho_mult=1.0, hold=6)

    splits = [
        ("TRAIN (60%)", 12, idx_val),
        ("VAL   (20%)", idx_val, idx_tst),
        ("HOLD  (20%)", idx_tst, T),
    ]

    print("=" * 124)
    print("STEP 5: SINGLE FROZEN HOLDOUT EVALUATION (RUN ONCE — ZERO POST-HOLDOUT TUNING)")
    print(f"Dataset: 11 full-span Kalshi 1h OHLCV series | Train={idx_val}h, Val={idx_tst-idx_val}h, Holdout={T-idx_tst}h")
    print(f"Frozen S3_GeoPhi_CloseLoc: delta_phi=0.15, rho_min={q['rho_q50']*1e4:.1f}bp (Train q50), hold=6h | Cost=7bp/side (14bp RT)")
    print("=" * 124)

    hdr = f"{'Split':11s} | {'Strategy':21s} | {'NetRet':>8s} | {'Sharpe':>6s} | {'Sortino':>7s} | {'Calmar':>6s} | {'MaxDD':>6s} | {'PF':>5s} | {'Trades':>6s} | {'AvgTr':>8s} | {'WR':>5s} | {'Payoff':>6s} | {'Exp%':>5s} | {'WStrk':>5s} | {'WBar':>7s} | {'WTrd':>7s}"
    print(hdr)
    print("-" * len(hdr))

    summary = {}
    for s_lbl, i0, i1 in splits:
        rows_to_run = [("Buy & Hold (EW-11)", W_bh), ("S3_GeoPhi (FROZEN)", W_s3)]
        if s_lbl != "HOLD  (20%)":
            rows_to_run += [("S1_Diff12 (rejected)", W_s1), ("S2_Mkt12  (rejected)", W_s2)]
        for name, W in rows_to_run:
            m = backtest_slice(mats, W, i0, i1, COST_PER_SIDE)
            summary[f"{s_lbl.strip()}|{name.strip()}"] = m
            print(
                f"{s_lbl:11s} | {name:21s} | {m['net_ret']*100:+7.2f}% | {m['sharpe']:+6.2f} | {m['sortino']:+7.2f} | "
                f"{m['calmar']:+6.2f} | {m['max_dd']*100:5.2f}% | {m['pf']:5.2f} | {m['n_trades']:6d} | "
                f"{m['avg_trade_bp']:+6.1f}bp | {m['win_rate']*100:4.1f}% | {m['payoff']:6.2f} | {m['exposure']*100:4.1f}% | "
                f"{m['worst_streak']:5d} | {m['worst_bar']*100:+6.2f}% | {m['worst_trade']*100:+6.2f}%"
            )

    # Also report exact gross (0bp) and Kalshi Maker (2bp) / FCM Taker (14bp) on Holdout ONCE for S3_GeoPhi
    print("\n--- HOLDOUT FRICTION SENSITIVITY FOR FROZEN S3_GeoPhi_CloseLoc ---")
    for bps in (0.0, 2.0, 7.0, 14.0):
        m = backtest_slice(mats, W_s3, idx_tst, T, cost_per_side=bps / 1e4)
        print(f"  Cost {bps:4.1f} bp/side ({bps*2:4.1f} bp RT): NetRet={m['net_ret']*100:+6.2f}%, Sharpe={m['sharpe']:+5.2f}, MaxDD={m['max_dd']*100:5.2f}%, PF={m['pf']:.2f}, AvgTr={m['avg_trade_bp']:+5.1f}bp")

    Path("/workspace/s55/first_principles_results.json").write_text(json.dumps({"quantiles": q, "summary": summary}, indent=2))
    print("\nSaved reproducible Step 1-5 results to /workspace/s55/first_principles_results.json")


if __name__ == "__main__":
    main()
