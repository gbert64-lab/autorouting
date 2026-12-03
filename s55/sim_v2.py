"""Clean, bug-free multi-asset perpetuals portfolio simulator (v2).

Fixes every structural bug found in legacy sim.py:
1. Fractional quantities (BTC/ETH actually trade; no integer rounding spikes).
2. Fair slot budgeting & simultaneous-entry splitting (no alphabetical monopoly).
3. Real exit controls (vol-scaled stop-loss, trailing stop, take-profit, maxhold).
4. Fast exact matrix weight-rebalance simulator for dollar-neutral & factor books.
5. Beta-adjusted alpha decomposition (OLS vs equal-weight crypto market) + honest DSR.

No lookahead: decisions at bar t close fill at bar t+1 open.
Research only; no live trading or keys.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

import engine as E
import stats


def load_2yr_panel(parquet_dir: str = "/workspace/perps/parquet_2yr"):
    """Load 2-year aligned hourly panel + 8h-aggregated funding features for S55 compatibility."""
    c = pd.read_parquet(f"{parquet_dir}/candles_1h.parquet")
    f = pd.read_parquet(f"{parquet_dir}/funding_1h.parquet")

    tickers = sorted(c["ticker"].unique().tolist())
    # Align all coins onto common hourly timestamp grid (inner/union with forward-fill price only for marking; mask valid bars)
    all_ts = np.sort(c["ts"].unique())
    n_t = len(all_ts)
    n_c = len(tickers)
    ts_to_i = {int(t): i for i, t in enumerate(all_ts)}

    O = np.full((n_t, n_c), np.nan)
    H = np.full((n_t, n_c), np.nan)
    L = np.full((n_t, n_c), np.nan)
    C = np.full((n_t, n_c), np.nan)
    V = np.full((n_t, n_c), np.nan)
    FR1H = np.zeros((n_t, n_c), dtype=float)
    PREM = np.full((n_t, n_c), np.nan)
    VALID = np.zeros((n_t, n_c), dtype=bool)

    per_ticker = {}
    for j, t in enumerate(tickers):
        df = c[c["ticker"] == t].sort_values("ts").reset_index(drop=True)
        idx = np.array([ts_to_i[int(v)] for v in df["ts"].values], dtype=int)
        O[idx, j] = df["open"].values
        H[idx, j] = df["high"].values
        L[idx, j] = df["low"].values
        C[idx, j] = df["close"].values
        V[idx, j] = df["volume"].values
        PREM[idx, j] = df["hl_premium"].values
        VALID[idx, j] = True

        # Map hourly funding onto bars
        ft = f[f["ticker"] == t].sort_values("fts").reset_index(drop=True)
        if len(ft):
            # Snap each funding ts to nearest hourly bar <= fts + 60s
            f_bar = (ft["fts"].values // 3600) * 3600
            f_map = pd.Series(ft["funding_rate"].values, index=f_bar).groupby(level=0).sum()
            for bts, rate in f_map.items():
                ii = ts_to_i.get(int(bts))
                if ii is not None:
                    FR1H[ii, j] = float(rate)

        # Build legacy-compatible S55 feature matrix using 8h-summed funding so F6/F7/F16 match 8h scale
        x_leg = pd.DataFrame(
            {
                "bend": df["ts"].values.astype(np.int64) + 3600,
                "bid": df["bid_close"].values,
                "ask": df["ask_close"].values,
                "hi": df["high"].values,
                "lo": df["low"].values,
                "vol": df["volume"].values,
                "oi": df["oi"].values,
            }
        )
        if len(ft):
            ft8 = ft.copy()
            ft8["bucket8"] = (ft8["fts"] // (8 * 3600)) * (8 * 3600) + 8 * 3600
            g8 = (
                ft8.groupby("bucket8")
                .agg(funding_rate=("funding_rate", "sum"), mark_price=("mark_price", "last"))
                .reset_index()
                .rename(columns={"bucket8": "fts"})
            )
        else:
            g8 = pd.DataFrame(columns=["fts", "funding_rate", "mark_price"])
        FX, mid = E.features(x_leg, g8)
        per_ticker[t] = {"idx": idx, "FX": FX, "df": df, "fr8": g8}

    # Build aligned S55 signal tensors (n_t, n_c) + rich indicator tensors
    dt_index = pd.to_datetime(all_ts, unit="s", utc=True)
    # 1h log returns & rolling stats
    ret1h = np.zeros_like(C)
    with np.errstate(all="ignore"):
        ret1h[1:] = C[1:] / C[:-1] - 1.0
    ret1h = np.where(np.isfinite(ret1h), ret1h, 0.0)

    # Realized vol (24h, 72h, 168h) using pandas rolling for clarity
    c_df = pd.DataFrame(C, index=dt_index, columns=tickers)
    r_df = c_df.pct_change()
    vol24 = r_df.rolling(24, min_periods=12).std().values
    vol72 = r_df.rolling(72, min_periods=24).std().values
    vol168 = r_df.rolling(168, min_periods=48).std().values
    # ATR proxy (24h mean true range / close)
    tr_pct = np.where(np.isfinite(C) & (C > 0), (H - L) / C, np.nan)
    atr24 = pd.DataFrame(tr_pct, index=dt_index).rolling(24, min_periods=12).mean().values

    # Funding rolling 24h & 168h sums (annualized or raw)
    fr_df = pd.DataFrame(FR1H, index=dt_index, columns=tickers)
    fr24 = fr_df.rolling(24, min_periods=8).sum().values
    fr168 = fr_df.rolling(168, min_periods=24).sum().values
    fr_mean30d = fr_df.rolling(720, min_periods=72).mean()
    fr_std30d = fr_df.rolling(720, min_periods=72).std()
    fr_z = ((fr_df - fr_mean30d) / fr_std30d.replace(0, np.nan)).values

    # Price momentum & trend
    ret24 = c_df.pct_change(24).values
    ret168 = c_df.pct_change(168).values
    ret720 = c_df.pct_change(720).values
    ema168 = c_df.ewm(span=168, adjust=False).mean().values
    ema720 = c_df.ewm(span=720, adjust=False).mean().values

    # Equal-weight market index (for beta decomposition & macro regime)
    ew_ret1h = np.nanmean(r_df.values, axis=1)
    ew_ret1h = np.where(np.isfinite(ew_ret1h), ew_ret1h, 0.0)

    return {
        "tickers": tickers,
        "ts": all_ts,
        "dt": dt_index,
        "O": O,
        "H": H,
        "L": L,
        "C": C,
        "V": V,
        "FR1H": FR1H,
        "PREM": PREM,
        "VALID": VALID,
        "per_ticker": per_ticker,
        "vol24": vol24,
        "vol72": vol72,
        "vol168": vol168,
        "atr24": atr24,
        "fr24": fr24,
        "fr168": fr168,
        "fr_z": fr_z,
        "ret1h": ret1h,
        "ret24": ret24,
        "ret168": ret168,
        "ret720": ret720,
        "ema168": ema168,
        "ema720": ema720,
        "ew_ret1h": ew_ret1h,
    }


def extract_s55_signals(panel: dict, G: dict):
    """Evaluate frozen S55 genome on panel -> aligned (n_t, n_c) arrays."""
    n_t = len(panel["ts"])
    n_c = len(panel["tickers"])
    L_arr = np.zeros((n_t, n_c), dtype=bool)
    S_arr = np.zeros((n_t, n_c), dtype=bool)
    X_arr = np.zeros((n_t, n_c), dtype=bool)
    SZ_arr = np.zeros((n_t, n_c), dtype=float)
    for j, t in enumerate(panel["tickers"]):
        pt = panel["per_ticker"][t]
        idx = pt["idx"]
        L, Sh, X, sz = E.signals(G, pt["FX"])
        L_arr[idx, j] = L
        S_arr[idx, j] = Sh
        X_arr[idx, j] = X
        SZ_arr[idx, j] = sz
    return L_arr, S_arr, X_arr, SZ_arr


@dataclass
class SlotConfig:
    start_eq: float = 10_000.0
    fee_bp: float = 12.0  # per side (entry + exit = 2 * fee_bp)
    max_positions: int = 6
    max_gross_lev: float = 1.0
    cool: int = 24
    maxhold: int = 168
    vol_target_ann: float | None = None  # e.g. 0.25 for 25% annualized target per slot; None = equal slot
    stop_atr_mult: float | None = None  # e.g. 3.0 * atr24
    trail_atr_mult: float | None = None  # trailing stop from peak favorable close
    tp_atr_mult: float | None = None  # fixed take profit


def run_slots(
    panel: dict,
    L_sig: np.ndarray,
    S_sig: np.ndarray,
    X_sig: np.ndarray,
    score_sig: np.ndarray | None,
    start_date: str,
    end_date: str,
    cfg: SlotConfig,
):
    """Fractional, fair-allocation slot portfolio simulator.

    Signals at bar i close execute at bar i+1 open.
    Simultaneous entries on bar i+1 split available slots/budget by score_sig (no alphabetical bias).
    """
    dt = panel["dt"]
    mask = (dt >= pd.Timestamp(start_date, tz="UTC")) & (
        dt <= pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(hours=23, minutes=59)
    )
    idxs = np.where(mask)[0]
    if len(idxs) < 2:
        raise ValueError(f"Window {start_date}..{end_date} too short")
    i0, i1 = int(idxs[0]), int(idxs[-1])

    O, H, L, C = panel["O"], panel["H"], panel["L"], panel["C"]
    FR1H, VALID = panel["FR1H"], panel["VALID"]
    atr24, vol72 = panel["atr24"], panel["vol72"]
    n_c = len(panel["tickers"])
    fee = cfg.fee_bp / 1e4

    # Position state arrays
    pos = np.zeros(n_c, dtype=int)  # -1, 0, +1
    qty = np.zeros(n_c, dtype=float)  # fractional units
    entry_px = np.zeros(n_c, dtype=float)
    entry_i = np.zeros(n_c, dtype=int)
    peak_px = np.zeros(n_c, dtype=float)  # best favorable price seen since entry
    entry_atr = np.zeros(n_c, dtype=float)
    cool_until = np.full(n_c, -10**9, dtype=int)
    trade_fee = np.zeros(n_c, dtype=float)
    trade_fund = np.zeros(n_c, dtype=float)

    # Pending orders decided at i-1 close -> fill at i open
    pend_close = [None] * n_c  # reason str or None
    pend_open = []  # list of (j, side, score)

    cash = float(cfg.start_eq)
    trades = []
    eq_ts = []
    eq_vals = []
    gross_hist = []
    net_hist = []

    def close_pos(j: int, i: int, px: float, reason: str):
        nonlocal cash
        q = qty[j]
        p = pos[j]
        fe = abs(q) * px * fee
        gross = p * q * (px - entry_px[j])
        cash += gross - fe
        trades.append(
            {
                "mkt": panel["tickers"][j],
                "side": "long" if p > 0 else "short",
                "open_i": int(entry_i[j]),
                "close_i": int(i),
                "bars": int(i - entry_i[j]),
                "entry": float(entry_px[j]),
                "exit": float(px),
                "notional": float(abs(q) * entry_px[j]),
                "gross": float(gross),
                "fees": float(trade_fee[j] + fe),
                "funding": float(trade_fund[j]),
                "net": float(gross - trade_fee[j] - fe + trade_fund[j]),
                "reason": reason,
            }
        )
        pos[j] = 0
        qty[j] = 0.0
        entry_px[j] = 0.0
        peak_px[j] = 0.0
        trade_fee[j] = 0.0
        trade_fund[j] = 0.0
        cool_until[j] = i + cfg.cool

    def mark_equity(i: int) -> float:
        eq = cash
        for j in range(n_c):
            if pos[j] != 0 and np.isfinite(C[i, j]):
                eq += pos[j] * qty[j] * (C[i, j] - entry_px[j])
        return eq

    for i in range(i0, i1 + 1):
        # 1. Execute pending closes at bar i open
        for j in range(n_c):
            if pend_close[j] is not None and pos[j] != 0 and np.isfinite(O[i, j]):
                close_pos(j, i, float(O[i, j]), pend_close[j])
            pend_close[j] = None

        # 2. Execute pending opens at bar i open (fair ranking / budget split, no alphabetical bias!)
        if pend_open and i < i1:
            open_cnt = int(np.count_nonzero(pos))
            slots_avail = max(0, cfg.max_positions - open_cnt)
            if slots_avail > 0:
                # Filter valid & flat
                cands = [
                    (sc, j, sd)
                    for (j, sd, sc) in pend_open
                    if pos[j] == 0 and VALID[i, j] and np.isfinite(O[i, j]) and O[i, j] > 0
                ]
                # Sort strictly by descending score; ties broken deterministically by (i + j) % n_c rotation
                cands.sort(key=lambda x: (-x[0], (x[1] + i) % n_c))
                chosen = cands[:slots_avail]
                if chosen:
                    # Current equity marked at open
                    cur_eq = cash + sum(
                        pos[u] * qty[u] * (O[i, u] - entry_px[u])
                        for u in range(n_c)
                        if pos[u] != 0 and np.isfinite(O[i, u])
                    )
                    cur_gross = sum(
                        abs(qty[u]) * O[i, u]
                        for u in range(n_c)
                        if pos[u] != 0 and np.isfinite(O[i, u])
                    )
                    budget_rem = max(0.0, cur_eq * cfg.max_gross_lev - cur_gross)
                    slot_base = cur_eq * cfg.max_gross_lev / cfg.max_positions

                    # Compute raw targets per chosen coin
                    raw_tgts = []
                    for sc, j, sd in chosen:
                        if cfg.vol_target_ann is not None:
                            # Use bar i-1 realized vol (strictly no lookahead!)
                            v = vol72[i - 1, j] if i > 0 else np.nan
                            if np.isfinite(v) and v > 1e-6:
                                ann_v = v * math.sqrt(24.0 * 365.0)
                                w = (cfg.vol_target_ann / ann_v) / cfg.max_positions
                                tgt = cur_eq * min(w, 1.5 * cfg.max_gross_lev / cfg.max_positions)
                            else:
                                tgt = slot_base * 0.5
                        else:
                            tgt = slot_base
                        raw_tgts.append(max(0.0, tgt))

                    tot_req = sum(raw_tgts)
                    scale = min(1.0, budget_rem / tot_req) if tot_req > 0 else 0.0
                    for (sc, j, sd), tgt in zip(chosen, raw_tgts):
                        notional = tgt * scale
                        if notional < 1.0:
                            continue
                        px = float(O[i, j])
                        q = notional / px
                        fe = notional * fee
                        cash -= fe
                        pos[j] = sd
                        qty[j] = q
                        entry_px[j] = px
                        entry_i[j] = i
                        peak_px[j] = px
                        a_prev = atr24[i - 1, j] if i > 0 else np.nan
                        entry_atr[j] = float(a_prev) if (np.isfinite(a_prev) and a_prev > 1e-4) else 0.015
                        trade_fee[j] = fe
                        trade_fund[j] = 0.0
        pend_open = []

        # 3. Accrue hourly funding & check intrabar stop-loss / take-profit / liquidation
        for j in range(n_c):
            if pos[j] == 0 or not np.isfinite(C[i, j]):
                continue
            # Hourly funding payment
            if FR1H[i, j] != 0.0:
                pay = -pos[j] * qty[j] * C[i, j] * FR1H[i, j]
                trade_fund[j] += pay
                cash += pay

            # Update peak favorable price (conservatively check stop BEFORE raising trail on same bar)
            stop_hit = False
            tp_hit = False
            stop_px = np.nan
            tp_px = np.nan

            if cfg.stop_atr_mult is not None:
                dist = cfg.stop_atr_mult * entry_atr[j]
                if pos[j] > 0:
                    spx = entry_px[j] * (1.0 - dist)
                    if np.isfinite(L[i, j]) and L[i, j] <= spx:
                        stop_hit = True
                        stop_px = min(float(O[i, j]), spx) if np.isfinite(O[i, j]) else spx
                else:
                    spx = entry_px[j] * (1.0 + dist)
                    if np.isfinite(H[i, j]) and H[i, j] >= spx:
                        stop_hit = True
                        stop_px = max(float(O[i, j]), spx) if np.isfinite(O[i, j]) else spx

            if not stop_hit and cfg.trail_atr_mult is not None and i > entry_i[j]:
                tdist = cfg.trail_atr_mult * entry_atr[j]
                if pos[j] > 0:
                    tpx = peak_px[j] * (1.0 - tdist)
                    if np.isfinite(L[i, j]) and L[i, j] <= tpx:
                        stop_hit = True
                        stop_px = min(float(O[i, j]), tpx) if np.isfinite(O[i, j]) else tpx
                else:
                    tpx = peak_px[j] * (1.0 + tdist)
                    if np.isfinite(H[i, j]) and H[i, j] >= tpx:
                        stop_hit = True
                        stop_px = max(float(O[i, j]), tpx) if np.isfinite(O[i, j]) else tpx

            if not stop_hit and cfg.tp_atr_mult is not None:
                tpdist = cfg.tp_atr_mult * entry_atr[j]
                if pos[j] > 0:
                    tpx = entry_px[j] * (1.0 + tpdist)
                    if np.isfinite(H[i, j]) and H[i, j] >= tpx:
                        tp_hit = True
                        tp_px = max(float(O[i, j]), tpx) if np.isfinite(O[i, j]) else tpx
                else:
                    tpx = entry_px[j] * (1.0 - tpdist)
                    if np.isfinite(L[i, j]) and L[i, j] <= tpx:
                        tp_hit = True
                        tp_px = min(float(O[i, j]), tpx) if np.isfinite(O[i, j]) else tpx

            # Liquidation approx (1x isolated)
            if pos[j] < 0 and np.isfinite(H[i, j]) and H[i, j] >= 2.0 * entry_px[j]:
                close_pos(j, i, 2.0 * entry_px[j], "liq")
                continue

            if stop_hit:
                close_pos(j, i, float(stop_px), "stop")
                continue
            if tp_hit:
                close_pos(j, i, float(tp_px), "tp")
                continue

            # Update trailing peak using bar close/high/low after stop check
            if pos[j] > 0 and np.isfinite(H[i, j]):
                peak_px[j] = max(peak_px[j], float(H[i, j]))
            elif pos[j] < 0 and np.isfinite(L[i, j]):
                peak_px[j] = min(peak_px[j], float(L[i, j]))

        # 4. Close everything at final bar
        if i == i1:
            for j in range(n_c):
                if pos[j] != 0 and np.isfinite(C[i, j]):
                    close_pos(j, i, float(C[i, j]), "end")
            eq_ts.append(dt[i])
            eq_vals.append(mark_equity(i))
            gross_hist.append(0.0)
            net_hist.append(0.0)
            break

        # 5. Bar-close decisions -> queued for i+1 open
        for j in range(n_c):
            if pos[j] != 0:
                if i - entry_i[j] >= cfg.maxhold:
                    pend_close[j] = "maxhold"
                elif X_sig[i, j]:
                    pend_close[j] = "exit"
            else:
                if i >= cool_until[j] and VALID[i, j]:
                    l_on = bool(L_sig[i, j])
                    s_on = bool(S_sig[i, j])
                    if l_on != s_on:
                        sd = 1 if l_on else -1
                        sc = float(score_sig[i, j]) if (score_sig is not None and np.isfinite(score_sig[i, j])) else 0.0
                        pend_open.append((j, sd, sc))

        cur_eq = mark_equity(i)
        eq_ts.append(dt[i])
        eq_vals.append(cur_eq)
        if cur_eq > 0:
            g = sum(abs(qty[u]) * C[i, u] for u in range(n_c) if pos[u] != 0 and np.isfinite(C[i, u])) / cur_eq
            nv = sum(pos[u] * qty[u] * C[i, u] for u in range(n_c) if pos[u] != 0 and np.isfinite(C[i, u])) / cur_eq
        else:
            g, nv = 0.0, 0.0
        gross_hist.append(g)
        net_hist.append(nv)

    eq = pd.Series(eq_vals, index=pd.DatetimeIndex(eq_ts))
    tr_df = pd.DataFrame(trades)
    meta = {
        "avg_gross_lev": float(np.mean(gross_hist)) if gross_hist else 0.0,
        "avg_net_lev": float(np.mean(net_hist)) if net_hist else 0.0,
    }
    return tr_df, eq, meta


def run_weights(
    panel: dict,
    W_target: np.ndarray,
    start_date: str,
    end_date: str,
    fee_bp: float = 12.0,
    start_eq: float = 10_000.0,
    rebal_every: int = 24,
    dd_throttle: float | None = None,
):
    """Exact target-weight portfolio simulator.

    W_target[i, j] = desired fraction of equity in coin j decided at bar i close,
    executed at bar i+1 open (zero lookahead!).
    Charges fee_bp per side on dollar turnover and accrues exact hourly funding.
    """
    dt = panel["dt"]
    mask = (dt >= pd.Timestamp(start_date, tz="UTC")) & (
        dt <= pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(hours=23, minutes=59)
    )
    idxs = np.where(mask)[0]
    i0, i1 = int(idxs[0]), int(idxs[-1])

    O, C, FR1H, VALID = panel["O"], panel["C"], panel["FR1H"], panel["VALID"]
    n_c = len(panel["tickers"])
    fee = fee_bp / 1e4

    qty = np.zeros(n_c, dtype=float)  # signed units
    last_px = np.zeros(n_c, dtype=float)  # carry forward last valid mark price across weekend/halt gaps
    cash = float(start_eq)
    peak_eq = float(start_eq)

    eq_ts = []
    eq_vals = []
    gross_hist = []
    net_hist = []
    tot_turnover = 0.0
    tot_fees = 0.0
    tot_funding = 0.0
    rebal_trades = 0

    for step, i in enumerate(range(i0, i1 + 1)):
        # Update last known valid open/close mark prices (never mark open positions to 0 on weekend NaNs!)
        ok_o = np.isfinite(O[i]) & (O[i] > 0)
        last_px = np.where(ok_o, O[i], last_px)

        # Rebalance at bar i open using bar i-1 target weights
        if step % rebal_every == 0 and i > i0 and i < i1:
            px = O[i]
            valid = VALID[i] & ok_o
            mark_o = np.where(ok_o, px, last_px)
            eq_open = cash + float(np.sum(qty * mark_o))
            if eq_open <= 0:
                qty[:] = 0.0
            else:
                peak_eq = max(peak_eq, eq_open)
                # Keep existing positions untouched on closed/non-valid bars; rebalance only valid bars
                w = np.where(valid, W_target[i - 1], 0.0)
                w = np.where(np.isfinite(w), w, 0.0)
                if dd_throttle is not None and peak_eq > 0:
                    dd = 1.0 - eq_open / peak_eq
                    if dd > dd_throttle:
                        w = w * 0.5
                tgt_usd = w * eq_open
                cur_usd = qty * mark_o
                delta_usd = np.where(valid, tgt_usd - cur_usd, 0.0)
                # Skip tiny dust trades (< 0.5% of eq) to avoid churn
                small = np.abs(delta_usd) < (0.005 * eq_open)
                delta_usd = np.where(small, 0.0, delta_usd)
                turn = float(np.sum(np.abs(delta_usd)))
                if turn > 0:
                    fe = turn * fee
                    cash -= float(np.sum(delta_usd)) + fe
                    qty = np.where(valid, qty + delta_usd / np.where(valid, px, 1.0), qty)
                    tot_turnover += turn
                    tot_fees += fe
                    rebal_trades += int(np.count_nonzero(delta_usd))

        # Accrue hourly funding at bar i close
        px_c = C[i]
        ok_c = np.isfinite(px_c) & (px_c > 0)
        last_px = np.where(ok_c, px_c, last_px)
        fund_pay = float(np.sum(-qty * np.where(ok_c, px_c, last_px) * FR1H[i]))
        cash += fund_pay
        tot_funding += fund_pay

        # Close all at final bar (at last known valid mark price)
        if i == i1:
            close_usd = qty * last_px
            turn = float(np.sum(np.abs(close_usd)))
            fe = turn * fee
            cash += float(np.sum(close_usd)) - fe
            tot_turnover += turn
            tot_fees += fe
            qty[:] = 0.0

        cur_eq = cash + float(np.sum(qty * last_px))
        peak_eq = max(peak_eq, cur_eq)
        eq_ts.append(dt[i])
        eq_vals.append(cur_eq)
        if cur_eq > 0:
            gross_hist.append(float(np.sum(np.abs(qty) * last_px)) / cur_eq)
            net_hist.append(float(np.sum(qty * last_px)) / cur_eq)
        else:
            gross_hist.append(0.0)
            net_hist.append(0.0)

    eq = pd.Series(eq_vals, index=pd.DatetimeIndex(eq_ts))
    meta = {
        "trades": rebal_trades,
        "turnover_usd": round(tot_turnover, 2),
        "fees_usd": round(tot_fees, 2),
        "funding_usd": round(tot_funding, 2),
        "avg_gross_lev": float(np.mean(gross_hist)) if gross_hist else 0.0,
        "avg_net_lev": float(np.mean(net_hist)) if net_hist else 0.0,
    }
    return eq, meta


def evaluate_equity(
    eq: pd.Series,
    panel: dict,
    start_eq: float,
    n_trials_study: int = 8,
    n_trials_cum: int = 1000,
    label: str = "",
) -> dict[str, Any]:
    """Comprehensive anti-overfit + beta/alpha evaluation on daily returns."""
    # Daily equity curve (UTC day end)
    daily_eq = eq.resample("1D").last().ffill().fillna(start_eq)
    daily_ret = daily_eq.pct_change().dropna()
    daily_pnl = daily_eq.diff().dropna()
    # Include day-0 return relative to start_eq
    first_ret = (daily_eq.iloc[0] / start_eq) - 1.0
    r = np.concatenate([[first_ret], daily_ret.values.astype(float)])
    dp = np.concatenate([[daily_eq.iloc[0] - start_eq], daily_pnl.values.astype(float)])
    n_days = len(r)

    end_eq = float(daily_eq.iloc[-1])
    net_usd = end_eq - start_eq
    ret_pct = (end_eq / start_eq - 1.0) * 100.0
    years = max(n_days / 365.0, 1e-6)
    cagr_pct = ((max(end_eq, 1e-6) / start_eq) ** (1.0 / years) - 1.0) * 100.0
    dd_series = 1.0 - daily_eq / daily_eq.cummax()
    max_dd_pct = float(dd_series.max() * 100.0)
    calmar = (cagr_pct / max_dd_pct) if max_dd_pct > 1e-6 else np.nan

    sd = float(np.std(r, ddof=1)) if n_days > 2 else 0.0
    sharpe_ann = float(np.mean(r) / sd * math.sqrt(365.0)) if sd > 0 else 0.0
    downside = r[r < 0]
    dsd = float(np.std(downside, ddof=1)) if len(downside) > 2 else 0.0
    sortino_ann = float(np.mean(r) / dsd * math.sqrt(365.0)) if dsd > 0 else 0.0

    rep_study = stats.report_from_daily(r, n_trials_study)
    rep_cum = stats.report_from_daily(r, n_trials_cum)

    # Sign-flip null test (500 draws, fixed seed)
    rng = np.random.default_rng(42)
    real_sum = float(np.sum(r))
    flips = rng.choice([-1.0, 1.0], size=(500, n_days))
    null_sums = flips @ r
    signflip_p = float(np.mean(null_sums >= real_sum))

    # Beta-adjusted alpha vs equal-weight crypto market
    mkt_s = pd.Series(panel["ew_ret1h"], index=panel["dt"])
    mkt_daily = (1.0 + mkt_s).resample("1D").prod() - 1.0
    # Align to daily_eq dates
    aligned_mkt = mkt_daily.reindex(daily_eq.index).fillna(0.0).values.astype(float)
    if len(aligned_mkt) == n_days and np.std(aligned_mkt) > 1e-9 and n_days > 10:
        x = aligned_mkt
        y = r
        xm = x - x.mean()
        ym = y - y.mean()
        beta = float(np.dot(xm, ym) / np.dot(xm, xm))
        alpha_d = float(y.mean() - beta * x.mean())
        resid = y - (alpha_d + beta * x)
        se_resid = float(np.std(resid, ddof=2))
        # SE of intercept in OLS
        se_alpha = se_resid * math.sqrt(1.0 / n_days + (x.mean() ** 2) / np.dot(xm, xm))
        alpha_t = float(alpha_d / se_alpha) if se_alpha > 0 else 0.0
        alpha_ann_pct = alpha_d * 365.0 * 100.0
        alpha_ir = float(alpha_d / se_resid * math.sqrt(365.0)) if se_resid > 0 else 0.0
        corr_mkt = float(np.corrcoef(x, y)[0, 1]) if np.std(y) > 0 else 0.0
    else:
        beta = alpha_ann_pct = alpha_t = alpha_ir = corr_mkt = 0.0

    # Quarterly breakdown
    quarters = {}
    q_eq = daily_eq.copy()
    q_labels = q_eq.index.tz_localize(None).to_period("Q")
    prev_val = start_eq
    for q, grp in q_eq.groupby(q_labels):
        q_ret = (float(grp.iloc[-1]) / prev_val - 1.0) * 100.0
        quarters[str(q)] = round(q_ret, 2)
        prev_val = float(grp.iloc[-1])

    # Up-market vs down-market daily performance (based on equal-weight crypto market day)
    up_mask = aligned_mkt > 0
    dn_mask = aligned_mkt < 0
    up_mean_bps = float(np.mean(r[up_mask]) * 1e4) if up_mask.any() else 0.0
    dn_mean_bps = float(np.mean(r[dn_mask]) * 1e4) if dn_mask.any() else 0.0

    return {
        "label": label,
        "days": n_days,
        "end_eq": round(end_eq, 2),
        "net_usd": round(net_usd, 2),
        "ret_pct": round(ret_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "calmar": round(calmar, 2) if np.isfinite(calmar) else None,
        "sharpe_ann": round(sharpe_ann, 3),
        "sortino_ann": round(sortino_ann, 3),
        "t_daily": round(float(rep_study.get("t_daily", 0.0)), 2),
        "psr": round(float(rep_study.get("psr", 0.0)), 4),
        "dsr_study": round(float(rep_study.get("dsr_dsr", 0.0)), 4),
        "dsr_cum1000": round(float(rep_cum.get("dsr_dsr", 0.0)), 4),
        "boot_p": round(float(rep_study.get("boot_p_mean_le_0", 1.0)), 4),
        "signflip_p": round(signflip_p, 4),
        "beta_mkt": round(beta, 3),
        "corr_mkt": round(corr_mkt, 3),
        "alpha_ann_pct": round(alpha_ann_pct, 2),
        "alpha_t": round(alpha_t, 2),
        "alpha_ir": round(alpha_ir, 3),
        "up_day_bps": round(up_mean_bps, 2),
        "dn_day_bps": round(dn_mean_bps, 2),
        "quarters_pct": quarters,
    }
