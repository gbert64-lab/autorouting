"""Politely fetch real Kalshi production Perps (/margin) 1h candlesticks + funding history.

Zero API keys. Single-threaded with 0.45s pacing between requests.
Saves to /workspace/perps/kalshi_real/ without modifying legacy /workspace/perps/parquet/.
Includes real Kalshi bid/ask OHLC, trade price OHLC, volume, and REAL open interest (F12).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

OUT = Path("/workspace/perps/kalshi_real")
BASE = "https://external-api.kalshi.com/trade-api/v2"
HEADERS = {"User-Agent": "kalshi-research-explorer/0.1 (polite read-only)"}

CRYPTO_19 = [
    "KXAAVEPERP",
    "KXADAPERP",
    "KXBCHPERP",
    "KXBNBPERP",
    "KXBTCPERP",
    "KXDOGEPERP",
    "KXETHPERP",
    "KXHYPEPERP",
    "KXKSHIBPERP",
    "KXLINKPERP",
    "KXLTCPERP",
    "KXNEARPERP",
    "KXSOLPERP",
    "KXSUIPERP",
    "KXUNIPERP",
    "KXVVVPERP",
    "KXWLDPERP",
    "KXXRPPERP",
    "KXZECPERP",
]
EXTRA_MULTI = [
    "KXSILVERPERP",
    "KXGOLDPERP",
    "KXUSTECH100PERP",
    "KXUS500PERP",
    "KXNVDAPERP",
]
ALL_TICKERS = CRYPTO_19 + EXTRA_MULTI


def polite_get(sess: requests.Session, path: str, params: dict, delay: float = 0.45):
    for attempt in range(5):
        time.sleep(delay + 0.4 * attempt)
        try:
            r = sess.get(f"{BASE}{path}", params=params, headers=HEADERS, timeout=25)
            if r.status_code == 200:
                return 200, r.json()
            if r.status_code == 429:
                time.sleep(2.0 + 1.5 * attempt)
                continue
            return r.status_code, r.text[:250]
        except Exception as e:
            if attempt == 4:
                return 0, str(e)
    return 0, "max_retries"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sess = requests.Session()
    now_s = int(time.time())
    start_s = int(pd.Timestamp("2026-06-01T00:00:00Z").timestamp())

    # First grab market metadata in 1 polite call
    sc, mj = polite_get(sess, "/margin/markets", {}, delay=0.2)
    meta_by_tk = {}
    if sc == 200:
        for m in mj.get("markets", []):
            meta_by_tk[m["ticker"]] = m

    c_rows = []
    f_rows = []
    summary = {}

    for tk in ALL_TICKERS:
        sc_c, cj = polite_get(
            sess,
            f"/margin/markets/{tk}/candlesticks",
            {"start_ts": start_s, "end_ts": now_s, "period_interval": 60},
        )
        cs = cj.get("candlesticks", []) if sc_c == 200 else []
        n_c = 0
        for c in cs:
            bid = c.get("bid") or {}
            ask = c.get("ask") or {}
            pr = c.get("price") or {}
            b_cl = bid.get("close")
            a_cl = ask.get("close")
            p_cl = pr.get("close")
            if b_cl is None or a_cl is None:
                continue
            b_cl, a_cl = float(b_cl), float(a_cl)
            if b_cl <= 0 or a_cl < b_cl:
                continue
            mid = (b_cl + a_cl) / 2.0
            p_o = float(pr["open"]) if pr.get("open") is not None else mid
            p_h = float(pr["high"]) if pr.get("high") is not None else a_cl
            p_l = float(pr["low"]) if pr.get("low") is not None else b_cl
            p_c = float(p_cl) if p_cl is not None else mid
            c_rows.append(
                {
                    "ticker": tk,
                    "ts": int(c["end_period_ts"]) - 3600,  # bar open ts
                    "end_ts": int(c["end_period_ts"]),
                    "open": p_o,
                    "high": p_h,
                    "low": p_l,
                    "close": p_c,
                    "bid_open": float(bid["open"]) if bid.get("open") is not None else b_cl,
                    "bid_close": b_cl,
                    "ask_open": float(ask["open"]) if ask.get("open") is not None else a_cl,
                    "ask_close": a_cl,
                    "volume": float(c.get("volume") or 0.0),
                    "volume_usd": float(c.get("volume_notional_value_dollars") or 0.0),
                    "oi": float(c.get("open_interest") or 0.0),
                    "oi_usd": float(c.get("open_interest_notional_value_dollars") or 0.0),
                }
            )
            n_c += 1

        sc_f, fj = polite_get(
            sess,
            "/margin/funding_rates/historical",
            {"ticker": tk, "start_ts": start_s, "end_ts": now_s, "limit": 1000},
        )
        frs = fj.get("funding_rates", []) if sc_f == 200 else []
        n_f = 0
        for x in frs:
            fts = int(pd.Timestamp(x["funding_time"]).timestamp())
            f_rows.append(
                {
                    "ticker": tk,
                    "funding_time": pd.to_datetime(x["funding_time"], utc=True),
                    "fts": fts,
                    "funding_rate": float(x["funding_rate"]),
                    "mark_price": float(x["mark_price"]) if x.get("mark_price") is not None else np.nan,
                }
            )
            n_f += 1

        mk = meta_by_tk.get(tk, {})
        summary[tk] = {
            "candles_1h": n_c,
            "funding_rows": n_f,
            "asset_class": mk.get("asset_class"),
            "contract_size": mk.get("contract_size"),
            "fractional": mk.get("fractional_trading_enabled"),
            "leverage_est": mk.get("leverage_estimate"),
        }
        print(f"OK {tk:16} 1h={n_c:4} fund={n_f:3} ac={mk.get('asset_class')}", flush=True)

    c_df = pd.DataFrame(c_rows).drop_duplicates(["ticker", "end_ts"]).sort_values(["ticker", "end_ts"]).reset_index(drop=True)
    f_df = pd.DataFrame(f_rows).drop_duplicates(["ticker", "fts"]).sort_values(["ticker", "fts"]).reset_index(drop=True)
    c_df.to_parquet(OUT / "candles_1h.parquet", index=False)
    f_df.to_parquet(OUT / "funding.parquet", index=False)
    meta = {
        "source": "kalshi_production_public_margin_api",
        "captured_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "n_tickers": len(ALL_TICKERS),
        "n_candles": int(len(c_df)),
        "n_funding": int(len(f_df)),
        "tickers": summary,
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"DONE: {len(c_df)} real Kalshi 1h candles, {len(f_df)} funding rows saved to {OUT}", flush=True)


if __name__ == "__main__":
    main()
