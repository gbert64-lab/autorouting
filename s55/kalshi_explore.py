"""Polite, read-only public Kalshi Perps (/margin) market explorer.

Zero API keys. Single-threaded with 0.5s pacing between requests.
Inspects:
1. Full active perpetual market census by asset class (volume, OI, spreads, contract size, leverage)
2. Properly sorted L2 orderbook depth cliffs (±10 / ±50 / ±150 bp)
3. 30-day real historical funding rates
4. 30-day real 1h candlestick wick counts
Saves structured JSON to s55/kalshi_explore.json.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
BASE = "https://external-api.kalshi.com/trade-api/v2"
HEADERS = {"User-Agent": "kalshi-research-explorer/0.1 (polite read-only)"}

FOCUS_BOOKS = [
    "KXBTCPERP",
    "KXETHPERP",
    "KXSILVERPERP",
    "KXGOLDPERP",
    "KXNVDAPERP",
    "KXUSTECH100PERP",
    "KXNEARPERP",
]
FOCUS_FUNDING = [
    "KXBTCPERP",
    "KXETHPERP",
    "KXSILVERPERP",
    "KXGOLDPERP",
    "KXUSTECH100PERP",
    "KXNVDAPERP",
]
FOCUS_WICKS = [
    "KXSILVERPERP",
    "KXGOLDPERP",
    "KXETHPERP",
    "KXBTCPERP",
    "KXSOLPERP",
    "KXNVDAPERP",
    "KXANTPERP",
    "KXNEARPERP",
]


def polite_get(sess: requests.Session, path: str, params: dict | None = None, delay: float = 0.5):
    time.sleep(delay)
    r = sess.get(f"{BASE}{path}", params=params, headers=HEADERS, timeout=20)
    return r.status_code, r.json() if r.status_code == 200 else r.text[:300]


def explore(out_path: Path = ROOT / "kalshi_explore.json") -> dict:
    sess = requests.Session()
    sc, j = polite_get(sess, "/margin/markets", delay=0.2)
    if sc != 200:
        raise RuntimeError(f"/margin/markets failed: {sc} {j}")
    mkts = j["markets"]

    active_rows = []
    for m in mkts:
        if m.get("status") != "active":
            continue
        bid = float(m.get("bid") or 0)
        ask = float(m.get("ask") or 0)
        mid = (bid + ask) / 2.0 if bid > 0 and ask > 0 else float(m.get("price") or 0)
        sp_bp = ((ask - bid) / mid * 1e4) if mid > 0 and bid > 0 and ask > 0 else np.nan
        ref = float((m.get("reference_price") or {}).get("price") or 0)
        prem_bp = ((mid / ref - 1.0) * 1e4) if mid > 0 and ref > 0 else np.nan
        v24 = float(m.get("volume_24h_notional_value_dollars") or 0)
        oi_usd = float(m.get("open_interest_notional_value_dollars") or 0)
        tl = float(m.get("taker_long_volume_24h") or 0)
        ts = float(m.get("taker_short_volume_24h") or 0)
        imb = (tl - ts) / (tl + ts) if (tl + ts) > 0 else 0.0
        active_rows.append(
            {
                "ticker": m["ticker"],
                "asset_class": m.get("asset_class", "?"),
                "mid": round(mid, 6),
                "spread_bp": round(sp_bp, 2) if np.isfinite(sp_bp) else None,
                "prem_vs_ref_bp": round(prem_bp, 2) if np.isfinite(prem_bp) else None,
                "vol_24h_usd": round(v24, 2),
                "oi_usd": round(oi_usd, 2),
                "taker_imbalance": round(imb, 3),
                "leverage_est": m.get("leverage_estimate"),
                "fractional": bool(m.get("fractional_trading_enabled")),
                "contract_size": m.get("contract_size"),
                "minimum_quantity": m.get("minimum_quantity"),
                "tick_size": m.get("tick_size"),
            }
        )
    active_rows.sort(key=lambda r: r["vol_24h_usd"], reverse=True)
    df = pd.DataFrame(active_rows)
    by_ac = {}
    for ac, g in df.groupby("asset_class"):
        by_ac[ac] = {
            "count": int(len(g)),
            "vol_24h_usd": round(float(g["vol_24h_usd"].sum()), 2),
            "oi_usd": round(float(g["oi_usd"].sum()), 2),
            "median_spread_bp": round(float(g["spread_bp"].dropna().median()), 2),
        }

    # L2 orderbook depth snapshots (sorted properly: bids DESC, asks ASC)
    books = {}
    for tk in FOCUS_BOOKS:
        sc, ob = polite_get(sess, f"/margin/markets/{tk}/orderbook", {"depth": 0})
        if sc != 200:
            books[tk] = {"error": sc}
            continue
        bids = sorted([(float(p), float(q)) for p, q in ob["orderbook"]["bids"]], key=lambda x: -x[0])
        asks = sorted([(float(p), float(q)) for p, q in ob["orderbook"]["asks"]], key=lambda x: x[0])
        if not bids or not asks:
            books[tk] = {"empty": True}
            continue
        bb, ba = bids[0][0], asks[0][0]
        mid = (bb + ba) / 2.0
        d_in = lambda lvls, bp: round(sum(p * q for p, q in lvls if abs(p / mid - 1.0) * 1e4 <= bp), 2)
        books[tk] = {
            "spread_bp": round((ba - bb) / mid * 1e4, 2),
            "bbo_bid_usd": round(bb * bids[0][1], 2),
            "bbo_ask_usd": round(ba * asks[0][1], 2),
            "depth_10bp_bid_usd": d_in(bids, 10),
            "depth_10bp_ask_usd": d_in(asks, 10),
            "depth_50bp_bid_usd": d_in(bids, 50),
            "depth_50bp_ask_usd": d_in(asks, 50),
            "depth_150bp_bid_usd": d_in(bids, 150),
            "depth_150bp_ask_usd": d_in(asks, 150),
            "bid_levels": len(bids),
            "ask_levels": len(asks),
        }

    # 30-day real funding rates
    now_s = int(time.time())
    start_30d = now_s - 30 * 86400
    funding = {}
    for tk in FOCUS_FUNDING:
        sc, fj = polite_get(sess, "/margin/funding_rates/historical", {"ticker": tk, "start_ts": start_30d, "end_ts": now_s, "limit": 200})
        if sc != 200:
            funding[tk] = {"error": sc}
            continue
        frs = fj.get("funding_rates", [])
        if not frs:
            funding[tk] = {"n": 0}
            continue
        fdf = pd.DataFrame(frs)
        fdf["t"] = pd.to_datetime(fdf["funding_time"], utc=True)
        fdf = fdf.sort_values("t")
        vals = fdf["funding_rate"].astype(float).values
        dt_h = float(fdf["t"].diff().dropna().dt.total_seconds().median() / 3600.0) if len(fdf) > 1 else 8.0
        per_day = 24.0 / dt_h if dt_h > 0 else 3.0
        funding[tk] = {
            "n": int(len(fdf)),
            "cadence_h": round(dt_h, 1),
            "mean_bp_per_period": round(float(np.mean(vals) * 1e4), 2),
            "ann_mean_pct": round(float(np.mean(vals) * per_day * 365.0 * 100.0), 2),
            "ann_med_pct": round(float(np.median(vals) * per_day * 365.0 * 100.0), 2),
            "min_bp": round(float(vals.min() * 1e4), 2),
            "max_bp": round(float(vals.max() * 1e4), 2),
        }

    # 30-day real 1h candlestick wick counts
    wicks = {}
    for tk in FOCUS_WICKS:
        sc, cj = polite_get(sess, f"/margin/markets/{tk}/candlesticks", {"start_ts": start_30d, "end_ts": now_s, "period_interval": 60})
        if sc != 200:
            wicks[tk] = {"error": sc}
            continue
        mw_list = []
        for c in cj.get("candlesticks", []):
            pr = c.get("price") or {}
            o, h, l, cl = pr.get("open"), pr.get("high"), pr.get("low"), pr.get("close")
            if None in (o, h, l, cl):
                continue
            o, h, l, cl = float(o), float(h), float(l), float(cl)
            if cl <= 0:
                continue
            mw_list.append(max((h - max(o, cl)) / cl * 1e4, (min(o, cl) - l) / cl * 1e4))
        arr = np.array(mw_list) if mw_list else np.array([0.0])
        wicks[tk] = {
            "bars_1h": int(len(mw_list)),
            "ge_75bp": int((arr >= 75).sum()),
            "ge_150bp": int((arr >= 150).sum()),
            "ge_300bp": int((arr >= 300).sum()),
            "max_wick_bp": round(float(arr.max()), 1),
        }

    out = {
        "captured_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "endpoint": BASE,
        "total_markets": len(mkts),
        "active_markets": len(active_rows),
        "total_vol_24h_usd": round(float(df["vol_24h_usd"].sum()), 2),
        "total_oi_usd": round(float(df["oi_usd"].sum()), 2),
        "by_asset_class": by_ac,
        "top25_markets": active_rows[:25],
        "orderbooks": books,
        "funding_30d": funding,
        "wicks_30d_1h": wicks,
    }
    out_path.write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps({"active_markets": out["active_markets"], "total_vol_24h_usd": out["total_vol_24h_usd"], "by_asset_class": by_ac}, indent=2))
    return out


if __name__ == "__main__":
    explore()
