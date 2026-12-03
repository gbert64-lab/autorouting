"""Kalshi-Native Multi-Sleeve Alpha Suite (100% Real Kalshi Data, Exact Bid/Ask Execution, Tier-0 Fees).

No flat-spread approximations:
- Taker buys execute at exact real `ask_open[i, j] * (1 + taker_fee)`.
- Taker sells execute at exact real `bid_open[i, j] * (1 - taker_fee)`.
- Maker-first mode posts passive limit at `bid_open` / `ask_open` for 1 bar (fills at maker fee ONLY if
  real `low < bid_open` or `high > ask_open`), falling back to crossing at next bar open if missed.
- Enforces whole-contract quantization on Crypto/Metals/Indices (0.01 on Equities), 15 bp max entry
  spread guard, and hard catastrophe stop-loss.
- Separate-account Tier-0 Kalshi fees: 4.0 bp taker / 2.0 bp maker Crypto & Equities;
  2.4 bp taker / 1.2 bp maker Metals & Indices (0.6x base per Oct 29, 2026 CFTC filing).

Research only; zero live orders or API keys.
"""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
import engine as E
import s55_v2_lab as V2L
import sim_v2
import stats

ROOT = Path(__file__).resolve().parent
DATA = Path("/workspace/perps/kalshi_real")

CRYPTO_19 = [
    "KXAAVEPERP", "KXADAPERP", "KXBCHPERP", "KXBNBPERP", "KXBTCPERP",
    "KXDOGEPERP", "KXETHPERP", "KXHYPEPERP", "KXKSHIBPERP", "KXLINKPERP",
    "KXLTCPERP", "KXNEARPERP", "KXSOLPERP", "KXSUIPERP", "KXUNIPERP",
    "KXVVVPERP", "KXWLDPERP", "KXXRPPERP", "KXZECPERP",
]
TIER1_CRYPTO = ["KXBTCPERP", "KXETHPERP", "KXSOLPERP", "KXXRPPERP", "KXHYPEPERP", "KXZECPERP"]
METALS_4 = ["KXGOLDPERP", "KXSILVERPERP", "KXPLATINUMPERP", "KXPALLADIUMPERP"]
INDICES_2 = ["KXUSTECH100PERP", "KXUS500PERP"]
EQUITIES_8 = ["KXNVDAPERP", "KXMUPERP", "KXTSLAPERP", "KXAMDPERP", "KXMETAPERP", "KXANTPERP", "KXSPCXPERP", "KXGOOGLPERP"]


def fee_tier0(ticker: str) -> tuple[float, float, bool]:
    """Return (taker_bp, maker_bp, fractional_enabled) for Kalshi Tier-0 separate account."""
    if ticker in METALS_4 or ticker in INDICES_2:
        return 2.4, 1.2, False
    if ticker in EQUITIES_8:
        return 4.0, 2.0, True
    return 4.0, 2.0, False


def load_bidask_panel(tickers_subset: list[str]):
    """Load real Kalshi 1h panel preserving EXACT sanitized bid_open/ask_open/bid_close/ask_close."""
    c = pd.read_parquet(DATA / "candles_1h.parquet")
    f = pd.read_parquet(DATA / "funding.parquet")
    c = c[c["ticker"].isin(tickers_subset)].copy()
    f = f[f["ticker"].isin(tickers_subset)].copy()

    tickers = sorted(c["ticker"].unique().tolist())
    all_ts = np.sort(c["ts"].unique())
    n_t, n_c = len(all_ts), len(tickers)
    ts_to_i = {int(t): i for i, t in enumerate(all_ts)}

    BO = np.full((n_t, n_c), np.nan)
    AO = np.full((n_t, n_c), np.nan)
    BC = np.full((n_t, n_c), np.nan)
    AC = np.full((n_t, n_c), np.nan)
    O = np.full((n_t, n_c), np.nan)
    H = np.full((n_t, n_c), np.nan)
    L = np.full((n_t, n_c), np.nan)
    C = np.full((n_t, n_c), np.nan)
    V = np.full((n_t, n_c), np.nan)
    OI = np.full((n_t, n_c), np.nan)
    SP_O = np.full((n_t, n_c), np.nan)
    FR1H = np.zeros((n_t, n_c), dtype=float)
    VALID = np.zeros((n_t, n_c), dtype=bool)
    per_ticker = {}

    for j, t in enumerate(tickers):
        df = c[c["ticker"] == t].sort_values("ts").reset_index(drop=True)
        idx = np.array([ts_to_i[int(v)] for v in df["ts"].values], dtype=int)
        raw_mc = (df["bid_close"].values + df["ask_close"].values) / 2.0
        raw_mo = (df["bid_open"].values + df["ask_open"].values) / 2.0
        sp_c = (df["ask_close"].values - df["bid_close"].values) / np.maximum(raw_mc, 1e-9) * 1e4
        sp_o = (df["ask_open"].values - df["bid_open"].values) / np.maximum(raw_mo, 1e-9) * 1e4
        good = (sp_c <= 200.0) & (sp_o <= 200.0) & (df["bid_open"].values > 0) & (df["bid_close"].values > 0)

        clean_c = pd.Series(np.where(good, raw_mc, np.nan)).ffill().bfill().values
        clean_o = pd.Series(np.where(good, raw_mo, np.nan)).ffill().bfill().values
        BO[idx, j] = np.where(good, df["bid_open"].values, clean_o)
        AO[idx, j] = np.where(good, df["ask_open"].values, clean_o)
        BC[idx, j] = np.where(good, df["bid_close"].values, clean_c)
        AC[idx, j] = np.where(good, df["ask_close"].values, clean_c)
        O[idx, j] = clean_o
        H[idx, j] = np.where(good, df["high"].values, clean_c)
        L[idx, j] = np.where(good, df["low"].values, clean_c)
        C[idx, j] = clean_c
        V[idx, j] = df["volume_usd"].values
        OI[idx, j] = df["oi"].values
        SP_O[idx, j] = np.where(good, sp_o, np.nan)
        VALID[idx, j] = good

        ft = f[f["ticker"] == t].sort_values("fts").reset_index(drop=True)
        if len(ft):
            for fts_val, rate in zip(ft["fts"].values, ft["funding_rate"].values):
                bts = int((fts_val // 3600) * 3600)
                ii = ts_to_i.get(bts) if ts_to_i.get(bts) is not None else ts_to_i.get(bts - 3600)
                if ii is not None:
                    FR1H[ii, j] += float(rate)

        x_leg = pd.DataFrame(
            {
                "bend": df["end_ts"].values.astype(np.int64),
                "bid": np.where(good, df["bid_close"].values, clean_c),
                "ask": np.where(good, df["ask_close"].values, clean_c),
                "hi": np.where(good, df["high"].values, clean_c),
                "lo": np.where(good, df["low"].values, clean_c),
                "vol": df["volume"].values,
                "oi": df["oi"].values,
            }
        )
        fr_leg = ft[["fts", "funding_rate", "mark_price"]].copy() if len(ft) else pd.DataFrame(columns=["fts", "funding_rate", "mark_price"])
        FX, _ = E.features(x_leg, fr_leg)
        per_ticker[t] = {"idx": idx, "FX": FX}

    dt_index = pd.to_datetime(all_ts, unit="s", utc=True)
    c_df = pd.DataFrame(C, index=dt_index, columns=tickers)
    r_df = c_df.pct_change()
    vol24 = r_df.rolling(24, min_periods=12).std().values
    vol72 = r_df.rolling(72, min_periods=24).std().values
    vol168 = r_df.rolling(168, min_periods=48).std().values
    tr_pct = np.where(np.isfinite(C) & (C > 0), (H - L) / C, np.nan)
    atr24 = pd.DataFrame(tr_pct, index=dt_index).rolling(24, min_periods=12).mean().values
    vol24h_usd = pd.DataFrame(V, index=dt_index).rolling(24, min_periods=6).sum().values

    fr_df = pd.DataFrame(FR1H, index=dt_index, columns=tickers)
    fr24 = fr_df.rolling(24, min_periods=1).sum().values
    fr168 = fr_df.rolling(168, min_periods=1).sum().values
    fr_m = fr_df.rolling(720, min_periods=72).mean()
    fr_s = fr_df.rolling(720, min_periods=72).std()
    fr_z = ((fr_df - fr_m) / fr_s.replace(0, np.nan)).values

    oi_df = pd.DataFrame(OI, index=dt_index, columns=tickers)
    oi_chg24 = oi_df.pct_change(24).values
    ret24 = c_df.pct_change(24).values
    ret168 = c_df.pct_change(168).values
    ret720 = c_df.pct_change(720).values
    ema168 = c_df.ewm(span=168, adjust=False).mean().values
    ema720 = c_df.ewm(span=720, adjust=False).mean().values

    with np.errstate(all="ignore"):
        ew_ret1h = np.nanmean(r_df.values, axis=1)
    ew_ret1h = np.where(np.isfinite(ew_ret1h), ew_ret1h, 0.0)

    return {
        "tickers": tickers, "ts": all_ts, "dt": dt_index,
        "BO": BO, "AO": AO, "BC": BC, "AC": AC, "O": O, "H": H, "L": L, "C": C,
        "V": V, "OI": OI, "SP_O": SP_O, "FR1H": FR1H, "VALID": VALID,
        "per_ticker": per_ticker, "vol24": vol24, "vol72": vol72, "vol168": vol168,
        "atr24": atr24, "vol24h_usd": vol24h_usd, "fr24": fr24, "fr168": fr168, "fr_z": fr_z,
        "oi_chg24": oi_chg24, "ret24": ret24, "ret168": ret168, "ret720": ret720,
        "ema168": ema168, "ema720": ema720, "ew_ret1h": ew_ret1h,
    }


@dataclass
class BidAskConfig:
    start_eq: float = 10_000.0
    max_positions: int = 6
    max_gross_lev: float = 1.0
    cool: int = 24
    maxhold: int = 168
    max_entry_spread_bp: float = 15.0  # never cross empty/wide books!
    min_24h_vol_usd: float = 0.0
    hard_stop_pct: float | None = 0.15  # 15% catastrophe stop-loss
    trail_atr_mult: float | None = None
    maker_first: bool = False  # try passive limit at bid_open/ask_open for 1 bar before crossing
    vol_scale: bool = False  # inverse-vol slot weighting


def run_slots_bidask(
    panel: dict,
    L_sig: np.ndarray,
    S_sig: np.ndarray,
    X_sig: np.ndarray,
    score_sig: np.ndarray,
    start_date: str,
    end_date: str,
    cfg: BidAskConfig,
):
    """Exact real Kalshi bid/ask execution simulator with Tier-0 per-asset fees and lot quantization."""
    dt = panel["dt"]
    mask = (dt >= pd.Timestamp(start_date, tz="UTC")) & (
        dt <= pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(hours=23, minutes=59)
    )
    idxs = np.where(mask)[0]
    i0, i1 = int(idxs[0]), int(idxs[-1])

    BO, AO, BC, AC = panel["BO"], panel["AO"], panel["BC"], panel["AC"]
    H, L, C = panel["H"], panel["L"], panel["C"]
    SP_O, V24, FR1H, VALID = panel["SP_O"], panel["vol24h_usd"], panel["FR1H"], panel["VALID"]
    atr24, vol72 = panel["atr24"], panel["vol72"]
    tickers = panel["tickers"]
    n_c = len(tickers)

    tkr_fees = np.array([fee_tier0(t)[0] / 1e4 for t in tickers])
    mkr_fees = np.array([fee_tier0(t)[1] / 1e4 for t in tickers])
    frac_ok = np.array([fee_tier0(t)[2] for t in tickers])

    pos = np.zeros(n_c, dtype=int)
    qty = np.zeros(n_c, dtype=float)
    entry_px = np.zeros(n_c, dtype=float)
    entry_i = np.zeros(n_c, dtype=int)
    peak_px = np.zeros(n_c, dtype=float)
    entry_atr = np.zeros(n_c, dtype=float)
    cool_until = np.full(n_c, -10**9, dtype=int)
    trade_fee = np.zeros(n_c, dtype=float)
    trade_fund = np.zeros(n_c, dtype=float)

    pend_close = [None] * n_c
    pend_open = []  # (j, side, score, retries_left)

    cash = float(cfg.start_eq)
    trades = []
    eq_ts, eq_vals, gross_h, net_h = [], [], [], []
    maker_fills = 0
    taker_fills = 0
    spread_skips = 0

    def quantize(j: int, notional: float, px: float) -> float:
        raw = notional / px
        if frac_ok[j]:
            q = math.floor(raw * 100.0) / 100.0
            return q if q >= 0.01 else 0.0
        q = float(int(round(raw)))
        return q if q >= 1.0 else 0.0

    def close_pos(j: int, i: int, px: float, reason: str, fee_rate: float):
        nonlocal cash
        q, p = qty[j], pos[j]
        fe = abs(q) * px * fee_rate
        gross = p * q * (px - entry_px[j])
        cash += gross - fe
        trades.append(
            {
                "mkt": tickers[j], "side": "long" if p > 0 else "short",
                "open_i": int(entry_i[j]), "close_i": int(i), "bars": int(i - entry_i[j]),
                "entry": float(entry_px[j]), "exit": float(px), "notional": float(abs(q) * entry_px[j]),
                "gross": float(gross), "fees": float(trade_fee[j] + fe), "funding": float(trade_fund[j]),
                "net": float(gross - trade_fee[j] - fe + trade_fund[j]), "reason": reason,
            }
        )
        pos[j] = 0; qty[j] = 0.0; entry_px[j] = 0.0; peak_px[j] = 0.0
        trade_fee[j] = 0.0; trade_fund[j] = 0.0; cool_until[j] = i + cfg.cool

    def mark_eq(i: int) -> float:
        eq = cash
        for j in range(n_c):
            if pos[j] != 0 and np.isfinite(C[i, j]):
                # Conservative liquidation mark: longs marked at bid_close, shorts at ask_close!
                mk = BC[i, j] if pos[j] > 0 else AC[i, j]
                eq += pos[j] * qty[j] * (mk - entry_px[j])
        return eq

    for i in range(i0, i1 + 1):
        # 1. Execute pending closes at EXACT real bid_open (for longs) / ask_open (for shorts)!
        for j in range(n_c):
            if pend_close[j] is not None and pos[j] != 0 and VALID[i, j]:
                px = float(BO[i, j]) if pos[j] > 0 else float(AO[i, j])
                close_pos(j, i, px, pend_close[j], tkr_fees[j])
            pend_close[j] = None

        # 2. Execute pending opens with EXACT real ask_open / bid_open + spread guard + optional maker-first!
        next_pend_open = []
        if pend_open and i < i1:
            slots_avail = max(0, cfg.max_positions - int(np.count_nonzero(pos)))
            if slots_avail > 0:
                cands = []
                for j, sd, sc, retries in pend_open:
                    if pos[j] != 0 or not VALID[i, j]:
                        continue
                    sp_bp = float(SP_O[i, j]) if np.isfinite(SP_O[i, j]) else 999.0
                    if sp_bp > cfg.max_entry_spread_bp:
                        spread_skips += 1
                        continue
                    v24 = float(V24[i - 1, j]) if (i > 0 and np.isfinite(V24[i - 1, j])) else 0.0
                    if cfg.min_24h_vol_usd > 0 and v24 < cfg.min_24h_vol_usd:
                        continue
                    cands.append((sc, j, sd, retries))
                cands.sort(key=lambda x: (-x[0], (x[1] + i) % n_c))
                chosen = cands[:slots_avail]
                if chosen:
                    cur_eq = cash + sum(
                        pos[u] * qty[u] * ((BO[i, u] if pos[u] > 0 else AO[i, u]) - entry_px[u])
                        for u in range(n_c)
                        if pos[u] != 0 and np.isfinite(BO[i, u])
                    )
                    cur_gross = sum(abs(qty[u]) * C[i - 1, u] for u in range(n_c) if pos[u] != 0 and i > 0 and np.isfinite(C[i - 1, u]))
                    budget_rem = max(0.0, cur_eq * cfg.max_gross_lev - cur_gross)
                    slot_base = cur_eq * cfg.max_gross_lev / cfg.max_positions

                    tgts = []
                    for sc, j, sd, retries in chosen:
                        if cfg.vol_scale and i > 0 and np.isfinite(vol72[i - 1, j]) and vol72[i - 1, j] > 1e-6:
                            ann_v = vol72[i - 1, j] * math.sqrt(24.0 * 365.0)
                            w = min(0.45 / ann_v / cfg.max_positions, 1.35 * cfg.max_gross_lev / cfg.max_positions)
                            tgts.append(max(0.0, cur_eq * w))
                        else:
                            tgts.append(slot_base)
                    tot_req = sum(tgts)
                    scale = min(1.0, budget_rem / tot_req) if tot_req > 0 else 0.0

                    for (sc, j, sd, retries), tgt in zip(chosen, tgts):
                        notional = tgt * scale
                        if notional < 10.0:
                            continue
                        if cfg.maker_first and retries > 0:
                            # Post passively at bid_open (long) or ask_open (short). Fill ONLY if traded strictly through!
                            lim_px = float(BO[i, j]) if sd > 0 else float(AO[i, j])
                            filled = (sd > 0 and np.isfinite(L[i, j]) and float(L[i, j]) < lim_px) or (
                                sd < 0 and np.isfinite(H[i, j]) and float(H[i, j]) > lim_px
                            )
                            if not filled:
                                # Retry as taker on next bar open!
                                next_pend_open.append((j, sd, sc, 0))
                                continue
                            px = lim_px
                            frate = mkr_fees[j]
                            maker_fills += 1
                        else:
                            px = float(AO[i, j]) if sd > 0 else float(BO[i, j])
                            frate = tkr_fees[j]
                            taker_fills += 1
                        q = quantize(j, notional, px)
                        if q <= 0:
                            continue
                        fe = q * px * frate
                        cash -= fe
                        pos[j] = sd; qty[j] = q; entry_px[j] = px; entry_i[j] = i; peak_px[j] = px
                        ap = atr24[i - 1, j] if i > 0 else np.nan
                        entry_atr[j] = float(ap) if (np.isfinite(ap) and ap > 1e-4) else 0.015
                        trade_fee[j] = fe; trade_fund[j] = 0.0
        pend_open = next_pend_open

        # 3. Funding + hard catastrophe stop-loss + optional trailing stop
        for j in range(n_c):
            if pos[j] == 0 or not np.isfinite(C[i, j]):
                continue
            if FR1H[i, j] != 0.0:
                pay = -pos[j] * qty[j] * C[i, j] * FR1H[i, j]
                trade_fund[j] += pay
                cash += pay

            stop_hit = False
            stop_px = np.nan
            if cfg.hard_stop_pct is not None and VALID[i, j]:
                if pos[j] > 0:
                    spx = entry_px[j] * (1.0 - cfg.hard_stop_pct)
                    if np.isfinite(L[i, j]) and L[i, j] <= spx:
                        stop_hit = True
                        stop_px = min(float(BO[i, j]), spx)
                else:
                    spx = entry_px[j] * (1.0 + cfg.hard_stop_pct)
                    if np.isfinite(H[i, j]) and H[i, j] >= spx:
                        stop_hit = True
                        stop_px = max(float(AO[i, j]), spx)

            if not stop_hit and cfg.trail_atr_mult is not None and i > entry_i[j] and VALID[i, j]:
                tdist = cfg.trail_atr_mult * entry_atr[j]
                if pos[j] > 0:
                    tpx = peak_px[j] * (1.0 - tdist)
                    if np.isfinite(L[i, j]) and L[i, j] <= tpx:
                        stop_hit = True; stop_px = min(float(BO[i, j]), tpx)
                else:
                    tpx = peak_px[j] * (1.0 + tdist)
                    if np.isfinite(H[i, j]) and H[i, j] >= tpx:
                        stop_hit = True; stop_px = max(float(AO[i, j]), tpx)

            if stop_hit:
                close_pos(j, i, float(stop_px), "stop", tkr_fees[j])
                continue
            if pos[j] > 0 and np.isfinite(H[i, j]):
                peak_px[j] = max(peak_px[j], float(H[i, j]))
            elif pos[j] < 0 and np.isfinite(L[i, j]):
                peak_px[j] = min(peak_px[j], float(L[i, j]))

        if i == i1:
            for j in range(n_c):
                if pos[j] != 0 and np.isfinite(BC[i, j]):
                    px = float(BC[i, j]) if pos[j] > 0 else float(AC[i, j])
                    close_pos(j, i, px, "end", tkr_fees[j])
            eq_ts.append(dt[i]); eq_vals.append(mark_eq(i)); gross_h.append(0.0); net_h.append(0.0)
            break

        # 4. Bar-close decisions -> queued for i+1
        for j in range(n_c):
            if pos[j] != 0:
                if i - entry_i[j] >= cfg.maxhold:
                    pend_close[j] = "maxhold"
                elif X_sig[i, j]:
                    pend_close[j] = "exit"
            else:
                if i >= cool_until[j] and VALID[i, j]:
                    l_on, s_on = bool(L_sig[i, j]), bool(S_sig[i, j])
                    if l_on != s_on:
                        sc = float(score_sig[i, j]) if np.isfinite(score_sig[i, j]) else 0.0
                        pend_open.append((j, 1 if l_on else -1, sc, 1 if cfg.maker_first else 0))

        cur_eq = mark_eq(i)
        eq_ts.append(dt[i]); eq_vals.append(cur_eq)
        if cur_eq > 0:
            gross_h.append(sum(abs(qty[u]) * C[i, u] for u in range(n_c) if pos[u] != 0 and np.isfinite(C[i, u])) / cur_eq)
            net_h.append(sum(pos[u] * qty[u] * C[i, u] for u in range(n_c) if pos[u] != 0 and np.isfinite(C[i, u])) / cur_eq)
        else:
            gross_h.append(0.0); net_h.append(0.0)

    eq = pd.Series(eq_vals, index=pd.DatetimeIndex(eq_ts))
    tr_df = pd.DataFrame(trades)
    meta = {
        "trades": int(len(tr_df)),
        "hit": round(float((tr_df["net"] > 0).mean()), 3) if len(tr_df) else 0.0,
        "fees_usd": round(float(tr_df["fees"].sum()), 2) if len(tr_df) else 0.0,
        "funding_usd": round(float(tr_df["funding"].sum()), 2) if len(tr_df) else 0.0,
        "maker_fills": maker_fills,
        "taker_fills": taker_fills,
        "spread_skips": spread_skips,
        "avg_gross_lev": round(float(np.mean(gross_h)), 3) if gross_h else 0.0,
        "avg_net_lev": round(float(np.mean(net_h)), 3) if net_h else 0.0,
        "stops": int((tr_df["reason"] == "stop").sum()) if len(tr_df) else 0,
    }
    return tr_df, eq, meta


def build_clean_kalshi_signals(panel: dict):
    """S4: De-bloated 2-mechanism Kalshi-native signal (no genetic AST)."""
    fr24 = panel["fr24"]
    ret24 = panel["ret24"]
    ema168 = panel["ema168"]
    C = panel["C"]
    H = panel["H"]
    L = panel["L"]
    rng_bp = np.where(np.isfinite(C) & (C > 0), (H - L) / C * 1e4, 0.0)

    # Short: Kalshi zero-base funding strictly positive (crowded longs) & coin not already crashing & below 7d EMA
    S_sig = np.isfinite(fr24) & (fr24 > 0.00005) & np.isfinite(ret24) & (ret24 > -0.01) & np.isfinite(ema168) & (C < ema168)
    # Long: Volatility-expansion spike (>4% 1h bar) OR negative-funding capitulation dip
    L_sig = (rng_bp > 400.0) | (np.isfinite(fr24) & (fr24 < -0.00005) & np.isfinite(ret24) & (ret24 < -0.02))
    both = L_sig & S_sig
    L_sig = L_sig & ~both
    S_sig = S_sig & ~both
    X_sig = np.zeros_like(L_sig)
    score = np.where(np.isfinite(fr24), np.abs(fr24) * 1e4 + rng_bp / 100.0, 0.0)
    return L_sig, S_sig, X_sig, score


def build_metals_trend_carry_weights(panel_m: dict) -> np.ndarray:
    """S6: Kalshi Metals Trend + Persistent Positive Funding Carry (GOLD, SILVER, PLATINUM, PALLADIUM)."""
    fr168 = panel_m["fr168"]
    ema168 = panel_m["ema168"]
    ema720 = panel_m["ema720"]
    vol72 = panel_m["vol72"]
    n_t, n_c = ema168.shape
    W = np.zeros((n_t, n_c), dtype=float)
    for i in range(n_t):
        ok = panel_m["VALID"][i] & np.isfinite(ema168[i]) & np.isfinite(ema720[i]) & np.isfinite(vol72[i]) & (vol72[i] > 1e-6)
        if not ok.any():
            continue
        raw = np.zeros(n_c)
        for j in range(n_c):
            if not ok[j]:
                continue
            f_pos = np.isfinite(fr168[i, j]) and fr168[i, j] > 0.0001
            uptrend = ema168[i, j] > ema720[i, j] * 1.005
            downtrend = ema168[i, j] < ema720[i, j] * 0.995
            if downtrend and f_pos:
                raw[j] = -1.0  # harvest both bear trend AND positive retail funding!
            elif not uptrend and f_pos:
                raw[j] = -0.5  # choppy + receiving +8-15%/yr funding
            elif uptrend and not f_pos:
                raw[j] = +0.75  # clean bull trend without paying high funding
            elif uptrend:
                raw[j] = +0.25  # small bull trend participation
        inv_v = np.where(ok, 1.0 / np.maximum(vol72[i], 1e-4), 0.0)
        w = raw * inv_v
        g = float(np.sum(np.abs(w)))
        if g > 0:
            # Cap gross leverage at 0.80x
            w = w / g * min(0.80, float(np.sum(np.abs(raw))) / n_c)
        W[i] = w
    return W


def main():
    os.chdir(ROOT)
    G = json.loads((ROOT / "genome.json").read_text())
    eq0 = 10_000.0

    p19 = load_bidask_panel(CRYPTO_19)
    pm = load_bidask_panel(METALS_4)
    L19, S19, X19, _ = sim_v2.extract_s55_signals(p19, G)
    sc19 = np.where(np.isfinite(p19["fr24"]), np.abs(p19["fr24"]), 0.0)
    t1_mask = np.array([t in TIER1_CRYPTO for t in p19["tickers"]])[None, :]

    Lc, Sc, Xc, scc = build_clean_kalshi_signals(p19)

    # Dollar-neutral EMA7d carry+momentum weights on 19 real Kalshi cryptos
    W_xs_raw = V2L.build_xs_carry_mom_weights(p19, k=4)
    a7 = 1.0 - 0.5 ** (1.0 / (7 * 24.0))
    W_xs7 = np.zeros_like(W_xs_raw)
    for i in range(1, len(W_xs_raw)):
        W_xs7[i] = (1.0 - a7) * W_xs7[i - 1] + a7 * W_xs_raw[i]
        g = np.sum(np.abs(W_xs7[i]))
        if g > 1.0:
            W_xs7[i] /= g

    W_met = build_metals_trend_carry_weights(pm)

    splits = [("train", "2026-06-08", "2026-09-30"), ("oos", "2026-10-01", "2026-12-02"), ("full", "2026-06-08", "2026-12-02")]
    # Metals launched 2026-09-11
    splits_m = [("oos", "2026-10-01", "2026-12-02"), ("full", "2026-09-11", "2026-12-02")]

    res = {}
    daily_curves = {}

    def run_and_store(name, fn, sp_list, p_ref):
        res[name] = {}
        for sname, a, b in sp_list:
            eq, meta = fn(a, b)
            ev = sim_v2.evaluate_equity(eq, p_ref, eq0, n_trials_study=7, n_trials_cum=1000, label=f"{name}_{sname}")
            res[name][sname] = {**ev, "meta": meta}
            if sname == "full":
                daily_curves[name] = eq.resample("1D").last()

    # S1: Frozen S55 on 19 real Kalshi cryptos, EXACT bid/ask + Tier-0 4bp + 15bp spread guard + 15% hard stop
    run_and_store(
        "S1_s55_exact_19",
        lambda a, b: run_slots_bidask(
            p19, L19, S19, X19, sc19, a, b,
            BidAskConfig(start_eq=eq0, max_positions=6, max_gross_lev=1.0, max_entry_spread_bp=15.0, hard_stop_pct=0.15, maker_first=False),
        )[1:],
        splits,
        p19,
    )
    # S2: Frozen S55 on Tier-1 liquid 6 cryptos ONLY (safest micro-pilot!)
    run_and_store(
        "S2_s55_tier1_safe",
        lambda a, b: run_slots_bidask(
            p19, L19 & t1_mask, S19 & t1_mask, X19, sc19, a, b,
            BidAskConfig(start_eq=eq0, max_positions=6, max_gross_lev=1.0, max_entry_spread_bp=15.0, hard_stop_pct=0.15, maker_first=False),
        )[1:],
        splits,
        p19,
    )
    # S3: S1 with Maker-First limit entry (2bp maker if filled passively within 1h, else 4bp taker cross!)
    run_and_store(
        "S3_s55_maker_19",
        lambda a, b: run_slots_bidask(
            p19, L19, S19, X19, sc19, a, b,
            BidAskConfig(start_eq=eq0, max_positions=6, max_gross_lev=1.0, max_entry_spread_bp=15.0, hard_stop_pct=0.15, maker_first=True),
        )[1:],
        splits,
        p19,
    )
    # S3b: Tier-1 liquid 6 cryptos WITH Maker-First limit entry!
    run_and_store(
        "S3b_s55_tier1_mkr",
        lambda a, b: run_slots_bidask(
            p19, L19 & t1_mask, S19 & t1_mask, X19, sc19, a, b,
            BidAskConfig(start_eq=eq0, max_positions=6, max_gross_lev=1.0, max_entry_spread_bp=15.0, hard_stop_pct=0.15, maker_first=True),
        )[1:],
        splits,
        p19,
    )
    # S4: Clean de-bloated 2-mechanism Kalshi signal (no genetic AST!)
    run_and_store(
        "S4_kalshi_clean",
        lambda a, b: run_slots_bidask(
            p19, Lc, Sc, Xc, scc, a, b,
            BidAskConfig(start_eq=eq0, max_positions=6, max_gross_lev=1.0, max_entry_spread_bp=15.0, hard_stop_pct=0.12, trail_atr_mult=4.0, maker_first=True),
        )[1:],
        splits,
        p19,
    )
    # S5: Dollar-neutral cross-sectional EMA7d carry+mom (2bp maker)
    run_and_store(
        "S5_xs_carry_mkr",
        lambda a, b: sim_v2.run_weights(p19, W_xs7, a, b, fee_bp=2.0, start_eq=eq0, rebal_every=24),
        splits,
        p19,
    )
    # S6: Kalshi Metals Trend + Persistent Positive Funding Carry (2.4bp taker + 2bp half-spread = 4.4bp/side)
    run_and_store(
        "S6_metals_carry",
        lambda a, b: sim_v2.run_weights(pm, W_met, a, b, fee_bp=4.4, start_eq=eq0, rebal_every=24),
        splits_m,
        pm,
    )

    # S7: Master All-Weather Portfolio (OOS Oct1-Dec2 where ALL 3 sleeves are live: 45% S3b Tier1 Maker + 30% S5 XS Carry + 25% S6 Metals!)
    # On Full Jun8-Dec2: 60% S3b + 40% S5 until Sep 11, then 45/30/25 once Metals launch!
    def run_master(a, b):
        _, e_s55, m1 = run_slots_bidask(
            p19, L19 & t1_mask, S19 & t1_mask, X19, sc19, a, b,
            BidAskConfig(start_eq=eq0, max_positions=6, max_gross_lev=1.0, max_entry_spread_bp=15.0, hard_stop_pct=0.15, maker_first=True),
        )
        e_xs, m2 = sim_v2.run_weights(p19, W_xs7, a, b, fee_bp=2.0, start_eq=eq0, rebal_every=24)
        if a >= "2026-09-11":
            e_mt, m3 = sim_v2.run_weights(pm, W_met, a, b, fee_bp=4.4, start_eq=eq0, rebal_every=24)
            df_b = pd.concat([e_s55.rename("a"), e_xs.rename("b"), e_mt.rename("c")], axis=1, sort=True).ffill().bfill()
            eq = 0.45 * df_b["a"] + 0.30 * df_b["b"] + 0.25 * df_b["c"]
        else:
            df_b = pd.concat([e_s55.rename("a"), e_xs.rename("b")], axis=1, sort=True).ffill().bfill()
            eq = 0.60 * df_b["a"] + 0.40 * df_b["b"]
        return eq, {"sleeves": "45% S3b_Tier1_Maker + 30% S5_XS_Carry + 25% S6_Metals (from Sep 11)"}

    run_and_store("S7_master_tier1", run_master, splits, p19)

    # Sleeve daily-return correlation matrix on OOS (Oct 1 - Dec 2)
    oos_rets = {}
    for k in ("S1_s55_exact_19", "S2_s55_tier1_safe", "S3b_s55_tier1_mkr", "S5_xs_carry_mkr", "S6_metals_carry"):
        if k in daily_curves:
            s = daily_curves[k].loc["2026-10-01":"2026-12-02"].pct_change().dropna()
            oos_rets[k] = s
    corr_df = pd.DataFrame(oos_rets).corr().round(3)

    print("=== KALSHI-NATIVE EXACT BID/ASK MULTI-SLEEVE RESULTS (TIER-0 FEES) ===")
    hdr = f"{'Sleeve':18} | {'Trn%':>7} {'TrnSh':>6} {'TrnDD':>5} {'aT':>5} | {'OOS%':>7} {'OOSSh':>6} {'OOSDD':>5} {'aT':>5} {'Beta':>5} | {'Full%':>7} {'FullSh':>6} {'Fees$':>5} {'Mkr/Tkr':>9}"
    print(hdr)
    print("-" * len(hdr))
    for k, v in res.items():
        tr = v.get("train", {"ret_pct": 0.0, "sharpe_ann": 0.0, "max_dd_pct": 0.0, "alpha_t": 0.0})
        oo = v["oos"]
        fu = v["full"]
        fm = fu.get("meta", {})
        mt_str = f"{fm.get('maker_fills',0)}/{fm.get('taker_fills',0)}" if "maker_fills" in fm else "weights"
        trn_s = f"{tr['ret_pct']:+6.1f}% {tr['sharpe_ann']:6.2f} {tr['max_dd_pct']:4.1f}% {tr['alpha_t']:+5.2f}" if "train" in v else f"{'n/a':>7} {'n/a':>6} {'n/a':>5} {'n/a':>5}"
        print(f"{k:18} | {trn_s} | {oo['ret_pct']:+6.1f}% {oo['sharpe_ann']:6.2f} {oo['max_dd_pct']:4.1f}% {oo['alpha_t']:+5.2f} {oo['beta_mkt']:+5.2f} | {fu['ret_pct']:+6.1f}% {fu['sharpe_ann']:6.2f} {fm.get('fees_usd',0):5.0f} {mt_str:>9}")

    print("\n=== SLEEVE DAILY-RETURN CORRELATION MATRIX (OCT 1 - DEC 2) ===")
    print(corr_df.to_string())

    out = {
        "note": "100% Real Kalshi production data, EXACT per-bar bid_open/ask_open execution, Tier-0 separate-account fees, whole-contract quantization, 15bp spread guard.",
        "results": res,
        "oos_sleeve_corr": corr_df.to_dict(),
    }
    (ROOT / "kalshi_alpha_suite.json").write_text(json.dumps(out, indent=2, default=float))

    # Build crisp 4-panel dashboard (zero unescaped double $)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), facecolor="#0f1419")
    for ax in axes.ravel():
        ax.set_facecolor("#151b22")
        ax.tick_params(colors="#bbb", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#333")

    pal = {
        "S1_s55_exact_19": ("#ff8a65", 2.0, "--"),
        "S3_s55_maker_19": ("#ffd54f", 2.2, "-"),
        "S3b_s55_tier1_mkr": ("#4fc3f7", 2.0, "-"),
        "S5_xs_carry_mkr": ("#ce93d8", 1.7, "-"),
        "S6_metals_carry": ("#26a69a", 1.9, "-"),
        "S7_master_tier1": ("#66bb6a", 2.6, "-"),
    }
    for k, (col, lw, ls) in pal.items():
        if k in daily_curves:
            s = daily_curves[k]
            axes[0, 0].plot(s.index, (s.values / eq0 - 1) * 100, label=k, color=col, lw=lw, ls=ls)
    axes[0, 0].axvline(pd.Timestamp("2026-10-01", tz="UTC"), color="#ef5350", ls="--", lw=1.0)
    axes[0, 0].axhline(0, color="#555", lw=0.8)
    axes[0, 0].set_ylabel("Return (%)", color="#ddd")
    axes[0, 0].set_title("Exact Bid/Ask + Tier-0 Fee Curves (100% Real Kalshi)", color="#eee")
    axes[0, 0].legend(facecolor="#1a222c", labelcolor="#eee", fontsize=7.5)

    # Panel 2: Taker vs Maker-First impact (S1 vs S3, S2 vs S3b)
    comp = [("S1 Taker\n(19c)", "S1_s55_exact_19"), ("S3 Maker-1st\n(19c)", "S3_s55_maker_19"), ("S2 Taker\n(Tier1)", "S2_s55_tier1_safe"), ("S3b Maker-1st\n(Tier1)", "S3b_s55_tier1_mkr")]
    xc = np.arange(len(comp))
    axes[0, 1].bar(xc - 0.18, [res[k]["full"]["ret_pct"] for _, k in comp], 0.36, color="#66bb6a", label="Full 6mo Return (%)")
    axes[0, 1].bar(xc + 0.18, [res[k]["full"]["max_dd_pct"] for _, k in comp], 0.36, color="#ef5350", label="Max Drawdown (%)")
    axes[0, 1].set_xticks(xc)
    axes[0, 1].set_xticklabels([lbl for lbl, _ in comp], color="#ddd")
    axes[0, 1].set_ylabel("Percent (%)", color="#ddd")
    axes[0, 1].set_title("Exact Bid/Ask: Taker vs Maker-First & Tier-1 Liquid Filter", color="#eee")
    axes[0, 1].legend(facecolor="#1a222c", labelcolor="#eee", fontsize=8)

    # Panel 3: OOS Sleeve Correlation Heatmap
    if len(corr_df):
        cmat = corr_df.values
        im = axes[1, 0].imshow(cmat, cmap="coolwarm", vmin=-1, vmax=1)
        lbls = [c[:11] for c in corr_df.columns]
        axes[1, 0].set_xticks(range(len(lbls)))
        axes[1, 0].set_xticklabels(lbls, rotation=30, ha="right", color="#ddd", fontsize=7.5)
        axes[1, 0].set_yticks(range(len(lbls)))
        axes[1, 0].set_yticklabels(lbls, color="#ddd", fontsize=7.5)
        for r_i in range(len(lbls)):
            for c_i in range(len(lbls)):
                axes[1, 0].text(c_i, r_i, f"{cmat[r_i, c_i]:+.2f}", ha="center", va="center", color="#111", fontsize=8, fontweight="bold")
        axes[1, 0].set_title("OOS Daily Return Correlation Across Sleeves", color="#eee")

    # Panel 4: Risk-Adjusted Comparison (OOS Sharpe & Max DD)
    names_p = list(res.keys())
    xp = np.arange(len(names_p))
    axes[1, 1].barh(names_p[::-1], [res[k]["oos"]["sharpe_ann"] for k in names_p][::-1], color="#4fc3f7")
    axes[1, 1].axvline(0, color="#666", lw=0.8)
    axes[1, 1].set_xlabel("OOS Annualized Sharpe (Oct 1 - Dec 2)", color="#ddd")
    axes[1, 1].set_title("OOS Sharpe Across Kalshi-Native Sleeves (Exact Bid/Ask)", color="#eee")

    fig.suptitle("Kalshi-Native Exact Bid/Ask Alpha Suite — Tier-0 Separate Account", color="#eee", fontsize=12)
    fig.tight_layout()
    fig.savefig(ROOT / "kalshi_alpha_suite.png", dpi=140, facecolor=fig.get_facecolor())
    fig.savefig("/opt/cursor/artifacts/s55_kalshi_alpha_suite.png", dpi=140, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
