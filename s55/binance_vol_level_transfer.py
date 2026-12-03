#!/usr/bin/env python3
"""Binance transfer of the round-62 high-volatility fade skip.

The rule was locked on the Kalshi books before this file was run. This script
cannot nominate it and cannot change the multiple. It stops on 2026-06-07,
the day before the Kalshi fit window.

The public file is hourly. A name is high-volatility when its trailing
72-hour realized volatility is more than twice its own median 72-hour
volatility over the prior 168 hours. The median is shifted one hour and
needs the full week. The plain fade shorts the prior UTC day's rise and
buys the prior day's fall, and it skips a name on the day after that name
was high-volatility. This is not the genome. The genome needs open interest
and a bid/ask, and the public kline does not carry either.

Silver is not a Binance USD-M perp. Cost is 5 bp per side. A quiet-name
skip, below half the same median, is a control and not a candidate. Raw
candles stay out of git.
"""
from __future__ import annotations

import io
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

SYMBOLS = [
    "SUIUSDT",
    "XRPUSDT",
    "LINKUSDT",
    "NEARUSDT",
    "ZECUSDT",
    "ETHUSDT",
    "BCHUSDT",
    "SOLUSDT",
    "AAVEUSDT",
]
END = pd.Timestamp("2026-06-08", tz="UTC")  # exclusive: last decision hour is 2026-06-07
TAKER_BP = 5.0
CACHE = Path("/tmp/binance_usdm_hourly.parquet")
OUT = Path("/workspace/s55/c2_s55_iterate62_binance.json")


def _months():
    return pd.period_range("2021-01", "2026-06", freq="M")


def _one(sym: str, per: pd.Period) -> list[tuple]:
    url = (
        "https://data.binance.vision/data/futures/um/monthly/klines/"
        f"{sym}/1h/{sym}-1h-{per.year:04d}-{per.month:02d}.zip"
    )
    sess = requests.Session()
    sess.headers["User-Agent"] = "s55-research-read-only"
    payload = None
    for attempt in range(5):
        try:
            r = sess.get(url, timeout=30)
        except requests.RequestException:
            time.sleep(1.0 * (attempt + 1))
            continue
        if r.status_code == 404:
            return []
        if r.status_code in (429, 418, 500, 503):
            time.sleep(2.0 * (attempt + 1))
            continue
        r.raise_for_status()
        payload = r.content
        break
    if payload is None:
        raise SystemExit(f"binance vision failed for {sym} {per}")
    zf = zipfile.ZipFile(io.BytesIO(payload))
    text = zf.read(zf.namelist()[0]).decode()
    rows = []
    for line in text.splitlines():
        if not line or line.startswith("open_time"):
            continue
        parts = line.split(",")
        rows.append((sym, int(parts[0]), float(parts[4])))
    return rows


def fetch() -> pd.DataFrame:
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    jobs = [(sym, per) for sym in SYMBOLS for per in _months()]
    rows = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {pool.submit(_one, sym, per): (sym, per) for sym, per in jobs}
        done = 0
        for fut in as_completed(futs):
            rows.extend(fut.result())
            done += 1
            if done % 100 == 0:
                print("fetched", done, "of", len(jobs), flush=True)
    df = pd.DataFrame(rows, columns=["symbol", "open_ms", "close"])
    df.to_parquet(CACHE, index=False)
    return df


def book_metrics(daily: pd.Series) -> dict:
    eq = (1.0 + daily.fillna(0.0)).cumprod()
    r = daily.dropna()
    dd = float(np.max(1.0 - eq.values / np.maximum.accumulate(eq.values)))
    sh = float(np.mean(r.values) / (np.std(r.values, ddof=1) + 1e-12) * np.sqrt(365.0))
    ret = float(eq.iloc[-1] - 1.0) * 100.0
    return {"ret": round(ret, 2), "sh": round(sh, 2), "dd": round(dd * 100.0, 2), "days": int(r.shape[0])}


def welch(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    if se <= 0:
        return float("nan")
    return float((a.mean() - b.mean()) / se)


def main():
    raw = fetch()
    raw["dt"] = pd.to_datetime(raw["open_ms"], unit="ms", utc=True)
    raw = raw[raw["dt"] < END]
    px = raw.pivot_table(index="dt", columns="symbol", values="close", aggfunc="last").sort_index()
    px = px.resample("1h").last()
    ret_h = px.pct_change()
    vol72 = ret_h.rolling(72, min_periods=24).std()
    med = vol72.rolling(168, min_periods=168).median().shift(1)
    high = (vol72 > 2.0 * med) & med.notna() & (med > 0)
    quiet = (vol72 < 0.5 * med) & med.notna() & (med > 0)

    daily = px.resample("1D").last()
    ret = daily.pct_change()
    high_d = high.resample("1D").last().reindex(ret.index).fillna(False)
    quiet_d = quiet.resample("1D").last().reindex(ret.index).fillna(False)
    # Known at the close of day t-1, and applied to the position that earns day t.
    high_known = high_d.shift(1).fillna(False).astype(bool)
    quiet_known = quiet_d.shift(1).fillna(False).astype(bool)
    prior = ret.shift(1)
    pos_base = -np.sign(prior)
    pos_high = pos_base.mask(high_known, 0.0)
    pos_quiet = pos_base.mask(quiet_known, 0.0)
    cost = TAKER_BP / 1e4

    def path(pos: pd.DataFrame) -> pd.Series:
        held = pos.where(ret.notna())
        turnover = held.fillna(0.0).diff().abs()
        turnover.iloc[0] = held.iloc[0].abs()
        pnl = held * ret - turnover * cost
        ok = pnl.notna().sum(axis=1) >= 4
        return pnl.mean(axis=1, skipna=True).where(ok)

    def gross(pos: pd.DataFrame) -> pd.Series:
        pnl = pos.where(ret.notna()) * ret
        ok = pnl.notna().sum(axis=1) >= 4
        return pnl.mean(axis=1, skipna=True).where(ok)

    base_net, high_net, quiet_net = path(pos_base), path(pos_high), path(pos_quiet)
    both = base_net.notna() & high_net.notna() & quiet_net.notna()
    base_net, high_net, quiet_net = base_net[both], high_net[both], quiet_net[both]
    base_g, high_g = gross(pos_base).reindex(base_net.index), gross(pos_high).reindex(base_net.index)

    nxt = ret.shift(-1)
    hi_next = nxt.where(high_d).to_numpy().ravel()
    ot_next = nxt.where(~high_d & med.resample("1D").last().reindex(ret.index).notna()).to_numpy().ravel()
    hi_next = hi_next[np.isfinite(hi_next)]
    ot_next = ot_next[np.isfinite(ot_next)]
    faded = pos_base.where(ret.notna())
    high_fade = (faded != 0) & high_known
    out = {
        "rule": "vol_level",
        "multiple": 2.0,
        "can_nominate": False,
        "reason": "Neighbors of 2x miss the Kalshi gate, and live S55 and the C2 taker blend miss October-December. This file cannot reopen that gate or move the multiple.",
        "venue": "binance_usdm_public_hourly_klines_via_data.binance.vision",
        "fee_taker_bp_per_side": TAKER_BP,
        "window_start": str(base_net.index.min().date()),
        "window_end": "2026-06-07",
        "symbols_returned": sorted(px.columns.tolist()),
        "symbols_missing": [s for s in SYMBOLS if s not in px.columns],
        "silver": "no Binance USD-M perp; left out",
        "not_the_genome": "Public multi-year klines have no open interest and no bid/ask. The genome was not replayed.",
        "premise": {
            "high_vol_coin_days": int(hi_next.size),
            "other_coin_days": int(ot_next.size),
            "high_vol_next_day_mean_bp": round(float(hi_next.mean()) * 1e4, 2),
            "other_next_day_mean_bp": round(float(ot_next.mean()) * 1e4, 2),
            "welch_t": round(welch(hi_next, ot_next), 2),
            "note": "Days and names are dependent. The t statistic is a scale, not a license to retune.",
        },
        "fade": {
            "name_days_faded": int((faded != 0).to_numpy().sum()),
            "high_vol_name_days_skipped": int(high_fade.to_numpy().sum()),
            "base_gross": book_metrics(base_g.dropna()),
            "high_vol_gross": book_metrics(high_g.dropna()),
            "base_net": book_metrics(base_net),
            "high_vol_net": book_metrics(high_net),
            "quiet_half_net": book_metrics(quiet_net),
            "quiet_note": "Skip when 72-hour vol is below half the same median. Not a candidate.",
        },
    }
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
