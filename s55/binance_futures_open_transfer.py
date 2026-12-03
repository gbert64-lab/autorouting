#!/usr/bin/env python3
"""Binance transfer of the round-66 futures-open fill skip.

The hour was locked on the Kalshi books before this file was run. The
maker book cleared the fit window and September and missed the later
window. This script cannot nominate the hour and cannot move it to 17
or 19. It stops on 2026-06-07, the day before the Kalshi fit window.

The public file is hourly. A plain fade holds the opposite of the prior
24-hour return through the next hour. The skip flattens that position
during America/New_York hour 18 and holds it in every other hour. This
is not the genome. The genome needs open interest and a bid/ask.

Silver is not a Binance USD-M perp. Cost is 5 bp per side. Raw candles
stay out of git. The cache is read and not rewritten.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SYMBOLS = [
    "SUIUSDT", "XRPUSDT", "LINKUSDT", "NEARUSDT", "ZECUSDT",
    "ETHUSDT", "BCHUSDT", "SOLUSDT", "AAVEUSDT",
]
END = pd.Timestamp("2026-06-08", tz="UTC")
TAKER_BP = 5.0
CACHE = Path("/tmp/binance_usdm_hourly.parquet")
OUT = Path("/workspace/s55/c2_s55_iterate66_binance.json")


def book_metrics(hourly: pd.Series) -> dict:
    eq = (1.0 + hourly.fillna(0.0)).cumprod()
    r = hourly.dropna()
    dd = float(np.max(1.0 - eq.values / np.maximum.accumulate(eq.values)))
    sh = float(np.mean(r.values) / (np.std(r.values, ddof=1) + 1e-12) * np.sqrt(24.0 * 365.0))
    ret = float(eq.iloc[-1] - 1.0) * 100.0
    return {"ret": round(ret, 2), "sh": round(sh, 2), "dd": round(dd * 100.0, 2), "hours": int(r.shape[0])}


def welch(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    if se <= 0:
        return float("nan")
    return float((a.mean() - b.mean()) / se)


def main():
    raw = pd.read_parquet(CACHE)
    raw["dt"] = pd.to_datetime(raw["open_ms"], unit="ms", utc=True)
    raw = raw[raw["dt"] < END]
    px = raw.pivot_table(index="dt", columns="symbol", values="close", aggfunc="last").sort_index()
    px = px.resample("1h").last()
    ret = px.pct_change()
    prior = px.pct_change(24)
    ny = px.index.tz_convert("America/New_York")
    fut = pd.Series(np.asarray(ny.hour) == 18, index=px.index)
    pos = -np.sign(prior.shift(1))
    pos = pos.mask(ret.isna())
    flat = pos.mask(fut, 0.0)
    cost = TAKER_BP / 1e4

    def path(held: pd.DataFrame) -> pd.Series:
        turnover = held.fillna(0.0).diff().abs()
        turnover.iloc[0] = held.iloc[0].abs()
        pnl = held * ret - turnover * cost
        ok = pnl.notna().sum(axis=1) >= 4
        return pnl.mean(axis=1, skipna=True).where(ok)

    base_net, flat_net = path(pos), path(flat)
    both = base_net.notna() & flat_net.notna()
    base_net, flat_net = base_net[both], flat_net[both]
    hour_ret = ret.where(fut).to_numpy().ravel()
    other_ret = ret.where(~fut).to_numpy().ravel()
    hour_ret = hour_ret[np.isfinite(hour_ret)]
    other_ret = other_ret[np.isfinite(other_ret)]
    out = {
        "rule": "skip_futures_open",
        "hour_new_york": 18,
        "can_nominate": False,
        "reason": "The maker book missed October-December, and the other two books missed September. This file cannot reopen that gate or move the hour.",
        "venue": "binance_usdm_public_hourly_klines_via_data.binance.vision",
        "fee_taker_bp_per_side": TAKER_BP,
        "window_end": "2026-06-07",
        "symbols_returned": sorted(px.columns.tolist()),
        "symbols_missing": [s for s in SYMBOLS if s not in px.columns],
        "silver": "no Binance USD-M perp; left out",
        "not_the_genome": "Public multi-year klines have no open interest and no bid/ask. The genome was not replayed.",
        "premise": {
            "futures_open_hours": int(hour_ret.size),
            "other_hours": int(other_ret.size),
            "futures_open_mean_bp": round(float(hour_ret.mean()) * 1e4, 2),
            "other_mean_bp": round(float(other_ret.mean()) * 1e4, 2),
            "welch_t": round(welch(hour_ret, other_ret), 2),
            "note": "Hours and names are dependent. The t statistic is a scale, not a license to retune.",
        },
        "fade": {
            "base_net": book_metrics(base_net),
            "flat_during_hour_18_net": book_metrics(flat_net),
            "holiday_note": "Flattening one hour of a rising sample is a short holiday. It cannot nominate and it cannot move the hour.",
        },
    }
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
