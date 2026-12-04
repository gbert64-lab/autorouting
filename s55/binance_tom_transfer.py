#!/usr/bin/env python3
"""Binance transfer of the round-34 turn-of-month short veto.

The rule was locked on the Kalshi books before this file was run. This script
cannot nominate it and cannot change the window. It asks two questions on
public Binance USD-M hourly prices, and it stops on 2026-06-07, the day before
the Kalshi fit window.

1. Premise. Are equal-weight daily returns higher on the turn of the month
   (UTC day 1, 2, 3, or the last calendar day) than on other days?
2. Same veto, plain fade. Fade the prior UTC day's return. A short is skipped
   on a turn-of-month day. A long is kept. This is not the genome. The genome
   needs open interest and a bid/ask, and the public multi-year Binance kline
   does not carry either.

Silver is not a Binance USD-M perp, so KXSILVERPERP has no pair here. ZEC is
requested and kept only if Binance returns it. Cost is 5 bp per side, the
published USD-M non-VIP taker schedule, charged on the change in position.
Gross is reported beside net. Raw candles stay out of git.
"""
from __future__ import annotations

import io
import json
import time
import zipfile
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
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-06-08", tz="UTC")  # exclusive: last decision day is 2026-06-07
TAKER_BP = 5.0
CACHE = Path("/tmp/binance_usdm_1h.parquet")
OUT = Path("/workspace/s55/c2_s55_iterate34_binance.json")


def _turn(day: pd.Timestamp) -> bool:
    if int(day.day) <= 3:
        return True
    return int((day + pd.Timedelta(days=1)).day) == 1


def fetch() -> pd.DataFrame:
    """Public data dump. The fapi host answers 451 from this machine, so the candles come from data.binance.vision."""
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    sess = requests.Session()
    sess.headers["User-Agent"] = "s55-research-read-only"
    rows = []
    months = pd.period_range("2021-01", "2026-06", freq="M")
    for sym in SYMBOLS:
        got = 0
        for per in months:
            url = (
                "https://data.binance.vision/data/futures/um/monthly/klines/"
                f"{sym}/1d/{sym}-1d-{per.year:04d}-{per.month:02d}.zip"
            )
            payload = None
            for attempt in range(5):
                try:
                    r = sess.get(url, timeout=30)
                except requests.RequestException:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                if r.status_code == 404:
                    payload = b""
                    break
                if r.status_code in (429, 418, 500, 503):
                    time.sleep(2.0 * (attempt + 1))
                    continue
                r.raise_for_status()
                payload = r.content
                break
            if payload is None:
                raise SystemExit(f"binance vision failed for {sym} {per}")
            if not payload:
                time.sleep(0.05)
                continue
            zf = zipfile.ZipFile(io.BytesIO(payload))
            text = zf.read(zf.namelist()[0]).decode()
            for line in text.splitlines():
                if not line or line.startswith("open_time"):
                    continue
                parts = line.split(",")
                rows.append((sym, int(parts[0]), float(parts[4])))
                got += 1
            time.sleep(0.05)
        print(sym, got, flush=True)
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


def main():
    raw = fetch()
    raw["dt"] = pd.to_datetime(raw["open_ms"], unit="ms", utc=True)
    raw = raw[raw["dt"] < END]
    px = raw.pivot_table(index="dt", columns="symbol", values="close", aggfunc="last").sort_index()
    daily = px.resample("1D").last()
    ret = daily.pct_change()
    days = ret.index
    tom = np.array([_turn(d) for d in days])

    # Premise: equal-weight daily return, days with at least four listed names.
    n_names = ret.notna().sum(axis=1).to_numpy()
    ew = ret.mean(axis=1, skipna=True)
    use = n_names >= 4
    ew_v = ew.to_numpy()
    tom_m = tom & use & np.isfinite(ew_v)
    oth_m = (~tom) & use & np.isfinite(ew_v)
    tom_r = ew_v[tom_m]
    oth_r = ew_v[oth_m]
    # Welch t on daily means. Days inside a month are dependent; this is a scale, not a license to retune.
    vt, vo = tom_r.var(ddof=1), oth_r.var(ddof=1)
    se = np.sqrt(vt / len(tom_r) + vo / len(oth_r))
    tstat = float((tom_r.mean() - oth_r.mean()) / se) if se > 0 else float("nan")

    prior = ret.shift(1)
    pos_base = -np.sign(prior)
    pos_tom = pos_base.copy()
    pos_tom[tom] = pos_tom[tom].clip(lower=0)  # drop shorts on the turn; keep longs and flats
    cost = TAKER_BP / 1e4

    def path(pos: pd.DataFrame) -> pd.Series:
        held = pos.where(ret.notna())
        turnover = held.fillna(0.0).diff().abs()
        turnover.iloc[0] = held.iloc[0].abs()
        pnl = held * ret - turnover * cost
        ok = pnl.notna().sum(axis=1) >= 4
        return pnl.mean(axis=1, skipna=True).where(ok)

    gross = lambda pos: (pos.where(ret.notna()) * ret).mean(axis=1, skipna=True).where(ret.notna().sum(axis=1) >= 4)
    base_net = path(pos_base)
    tom_net = path(pos_tom)
    base_g = gross(pos_base)
    tom_g = gross(pos_tom)
    both = base_net.notna() & tom_net.notna()
    base_net, tom_net = base_net[both], tom_net[both]
    base_g, tom_g = base_g.reindex(base_net.index), tom_g.reindex(base_net.index)

    # One control, not a search: the same four-day width on days 13–16.
    # It was run after the turn-of-month number, to see whether any short holiday helps.
    mid = np.array([int(d.day) in (13, 14, 15, 16) for d in days])
    pos_mid = pos_base.copy()
    pos_mid[mid] = pos_mid[mid].clip(lower=0)
    mid_net = path(pos_mid)
    mid_net = mid_net.reindex(base_net.index)

    short_days = (pos_base < 0) & ret.notna()
    tom_short = short_days & tom[:, None]
    out = {
        "rule": "skip_tom_short",
        "can_nominate": False,
        "reason": "Kalshi October-December already missed. This file cannot reopen that gate or move the window.",
        "venue": "binance_usdm_public_daily_klines_via_data.binance.vision",
        "fee_taker_bp_per_side": TAKER_BP,
        "window_start": str(base_net.index.min().date()),
        "window_end": "2026-06-07",
        "symbols_returned": sorted(px.columns.tolist()),
        "symbols_missing": [s for s in SYMBOLS if s not in px.columns],
        "silver": "no Binance USD-M perp; left out",
        "not_the_genome": "Public multi-year klines have no open interest and no bid/ask. The genome was not replayed.",
        "premise": {
            "tom_days": int(tom_m.sum()),
            "other_days": int(oth_m.sum()),
            "tom_mean_daily_bp": round(float(tom_r.mean()) * 1e4, 2),
            "other_mean_daily_bp": round(float(oth_r.mean()) * 1e4, 2),
            "welch_t": round(tstat, 2),
        },
        "fade": {
            "short_name_days": int(short_days.to_numpy().sum()),
            "tom_short_name_days": int(tom_short.to_numpy().sum()),
            "base_gross": book_metrics(base_g.dropna()),
            "tom_gross": book_metrics(tom_g.dropna()),
            "base_net": book_metrics(base_net),
            "tom_net": book_metrics(tom_net),
            "midmonth_short_holiday_net": book_metrics(mid_net.dropna()),
            "midmonth_note": "Days 13-16, same width, not the published window. Not a candidate.",
        },
    }
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
