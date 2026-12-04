#!/usr/bin/env python3
"""Second sample for the three untouched mechanisms. Cannot nominate.

Public Binance USD-M hourly closes, nine crypto names, through 2026-06-07.
Silver is not a USD-M perp. Cost is 5 bp per side. There is no open interest
and no bid/ask, so the genome is not replayed. A Kalshi miss is not repaired
by anything in this file.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path("/tmp/binance_usdm_hourly.parquet")
END = pd.Timestamp("2026-06-08", tz="UTC")
COST = 5.0 / 1e4
SYMBOLS = [
    "SUIUSDT", "XRPUSDT", "LINKUSDT", "NEARUSDT", "ZECUSDT",
    "ETHUSDT", "BCHUSDT", "SOLUSDT", "AAVEUSDT",
]


def metrics(daily: pd.Series) -> dict:
    eq = (1.0 + daily.fillna(0.0)).cumprod()
    r = daily.dropna()
    dd = float(np.max(1.0 - eq.values / np.maximum.accumulate(eq.values)))
    sh = float(np.mean(r.values) / (np.std(r.values, ddof=1) + 1e-12) * np.sqrt(365.0))
    return {
        "ret": round(float(eq.iloc[-1] - 1.0) * 100.0, 2),
        "sh": round(sh, 2),
        "dd": round(dd * 100.0, 2),
        "days": int(r.shape[0]),
    }


def book(pnl: pd.DataFrame) -> pd.Series:
    ok = pnl.notna().sum(axis=1) >= 4
    return pnl.mean(axis=1, skipna=True).where(ok)


def main():
    raw = pd.read_parquet(CACHE)
    raw["dt"] = pd.to_datetime(raw["open_ms"], unit="ms", utc=True)
    raw = raw[raw["dt"] < END]
    px = raw.pivot_table(index="dt", columns="symbol", values="close", aggfunc="last").sort_index()
    px = px.resample("1h").last()
    daily = px.resample("1D").last()
    ret_d = daily.pct_change()
    prior = ret_d.shift(1)
    # Plain one-day fade. Known at the prior close, earns today's daily return.
    pos = -np.sign(prior)
    pos = pos.where(prior.notna())

    # Gross scale: when three or more names are short, keep every short and
    # scale them so the short side is two units. Longs stay at one unit.
    n_short = (pos < 0).sum(axis=1)
    scale = pd.Series(np.where(n_short >= 3, 2.0 / n_short.replace(0, np.nan), 1.0), index=pos.index)
    pos_scale = pos.mul(np.where(pos.to_numpy() < 0, scale.to_numpy()[:, None], 1.0), axis=0)

    # Slot hedge: the four largest |prior-day| names. If that set has three
    # or more shorts, the fourth slot is a long in the highest prior-day name
    # outside those shorts, instead of a fourth short.
    pos_slot = pd.DataFrame(0.0, index=pos.index, columns=pos.columns)
    for ts, row in prior.iterrows():
        finite = row.dropna()
        if len(finite) < 4:
            continue
        chosen = []
        for name in finite.abs().sort_values(ascending=False).index:
            side = float(-np.sign(finite.loc[name]))
            if side == 0.0:
                continue
            n_short = sum(1 for _, s in chosen if s < 0)
            if side < 0 and n_short >= 3:
                rest = finite.drop([n for n, _ in chosen])
                if len(rest):
                    pos_slot.loc[ts, rest.idxmax()] = 1.0
                break
            chosen.append((name, side))
            pos_slot.loc[ts, name] = side
            if len(chosen) >= 4:
                break

    # Close-only trail on the plain fade. The position is the prior day's
    # sign. Walk the day's hourly closes from the prior daily close. After a
    # favorable move of 8%, flatten the rest of the day once the close has
    # given that 8% back. Highs and lows are not in the file.
    day_open = daily.shift(1).reindex(px.index, method="ffill")

    def apply_trail(arm: float, keep_half: bool) -> pd.DataFrame:
        out_pos = pos.reindex(px.index, method="ffill")
        for sym in px.columns:
            close = px[sym].to_numpy()
            base = day_open[sym].to_numpy()
            side = out_pos[sym].to_numpy().copy()
            dates = px.index.date
            peak = 0.0
            armed = False
            flat = False
            prev_day = None
            for i in range(len(close)):
                day = dates[i]
                if day != prev_day:
                    peak = 0.0
                    armed = False
                    flat = False
                    prev_day = day
                if flat or not np.isfinite(side[i]) or side[i] == 0 or not np.isfinite(base[i]) or base[i] <= 0 or not np.isfinite(close[i]):
                    if flat:
                        side[i] = 0.0
                    continue
                fav = side[i] * (close[i] / base[i] - 1.0)
                if fav > peak:
                    peak = fav
                if peak >= arm:
                    armed = True
                give = 0.5 * peak if keep_half else peak - arm
                if armed and fav <= give:
                    flat = True
                    side[i] = 0.0
            out_pos[sym] = side
        return out_pos

    trail_pos = apply_trail(0.08, False)
    half_pos = apply_trail(0.10, True)

    def path(position: pd.DataFrame, rets: pd.DataFrame) -> pd.Series:
        held = position.where(rets.notna())
        turn = held.fillna(0.0).diff().abs()
        turn.iloc[0] = held.iloc[0].abs()
        pnl = held * rets - turn * COST
        return book(pnl)

    ret_h = px.pct_change()
    # Hourly positions earn the next hour, so shift the position forward one hour.
    base_h = pos.reindex(px.index, method="ffill").shift(1)
    trail_h = trail_pos.shift(1)
    half_h = half_pos.shift(1)
    scale_d = pos_scale.shift(1)
    slot_d = pos_slot.shift(1)
    plain_d = pos.shift(1)

    def daily_from_hourly(position: pd.DataFrame) -> pd.Series:
        hourly = path(position, ret_h)
        growth = (1.0 + hourly.fillna(0.0)).groupby(hourly.index.date).prod() - 1.0
        growth.index = pd.to_datetime(growth.index, utc=True)
        return growth

    paths = {
        "plain_daily_fade": path(plain_d, ret_d),
        "gross_scale_to_two_shorts": path(scale_d, ret_d),
        "fourth_slot_long": path(slot_d, ret_d),
        "plain_hourly_from_daily_sign": daily_from_hourly(base_h),
        "close_only_8pct_trail": daily_from_hourly(trail_h),
        "close_only_half_of_peak": daily_from_hourly(half_h),
    }
    # Align the two hourly books on the same hours, and the three daily books on the same days.
    out_metrics = {name: metrics(s.dropna()) for name, s in paths.items()}
    out = {
        "can_nominate": False,
        "repairs_kalshi_miss": False,
        "venue": "binance_usdm_public_hourly_closes",
        "fee_bp_per_side": 5,
        "window_end": "2026-06-07",
        "symbols": [c for c in SYMBOLS if c in px.columns],
        "silver": "no Binance USD-M perp",
        "not_the_genome": "No open interest and no bid/ask, so the live book was not replayed.",
        "books": out_metrics,
    }
    Path("/workspace/s55/c2_s55_untouched_binance.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out_metrics, indent=2))


if __name__ == "__main__":
    main()
