"""Build PROXY perps parquet from OKX SWAP public data (not Kalshi).

Maps overlapping symbols into KX{COIN}PERP tickers expected by engine.py.
Bid/ask are synthetic ±0.5 bp around mid. Research only.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

OUT = Path("/workspace/perps/parquet")
BASE = "https://www.okx.com"

# Everline coin -> OKX SWAP instId
MAP = {
    "AAVE": "AAVE-USDT-SWAP",
    "ADA": "ADA-USDT-SWAP",
    "BCH": "BCH-USDT-SWAP",
    "BNB": "BNB-USDT-SWAP",
    "BTC": "BTC-USDT-SWAP",
    "DOGE": "DOGE-USDT-SWAP",
    "ETH": "ETH-USDT-SWAP",
    "LINK": "LINK-USDT-SWAP",
    "LTC": "LTC-USDT-SWAP",
    "NEAR": "NEAR-USDT-SWAP",
    "SOL": "SOL-USDT-SWAP",
    "SUI": "SUI-USDT-SWAP",
    "UNI": "UNI-USDT-SWAP",
    "WLD": "WLD-USDT-SWAP",
    "XRP": "XRP-USDT-SWAP",
    # optional / may 51001
    "HYPE": "HYPE-USDT-SWAP",
    "ZEC": "ZEC-USDT-SWAP",
}

START_MS = int(pd.Timestamp("2026-06-01", tz="UTC").timestamp() * 1000)
END_MS = int(pd.Timestamp("2026-12-01", tz="UTC").timestamp() * 1000)
BAR = "15m"  # still << 58m engine grain; much fewer pages than 5m
LIMIT = 100  # OKX max for history-candles


def _get(path, params, tries=8):
    for i in range(tries):
        r = requests.get(BASE + path, params=params, timeout=60)
        if r.status_code == 200:
            j = r.json()
            if j.get("code") == "0":
                return j.get("data") or []
            # instrument missing
            if j.get("code") in ("51001", "51000"):
                return None
            time.sleep(0.5 + 0.2 * i)
            continue
        time.sleep(1.0 + 0.5 * i)
    return []


def klines(inst: str) -> pd.DataFrame | None:
    """OKX returns newest-first pages; walk backward by after/before."""
    rows = []
    # paginate older using 'after' = older than this ts
    after = None
    guard = 0
    while guard < 5000:
        guard += 1
        params = {"instId": inst, "bar": BAR, "limit": str(LIMIT)}
        if after is not None:
            params["after"] = str(after)
        batch = _get("/api/v5/market/history-candles", params)
        if batch is None:
            return None
        if not batch:
            break
        for k in batch:
            ts = int(k[0])
            if ts < START_MS:
                continue
            if ts >= END_MS:
                continue
            rows.append(
                {
                    "ts": ts // 1000,
                    "open": float(k[1]),
                    "high": float(k[2]),
                    "low": float(k[3]),
                    "close": float(k[4]),
                    "volume": float(k[5]),
                }
            )
        oldest = int(batch[-1][0])
        if oldest <= START_MS:
            break
        after = oldest
        time.sleep(0.05)
        if guard % 50 == 0:
            print(f"    …{inst} candles so far {len(rows)} oldest_ms={oldest}", flush=True)
    if not rows:
        return None
    df = pd.DataFrame(rows).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    return df


def funding(inst: str) -> pd.DataFrame | None:
    rows = []
    after = None
    guard = 0
    while guard < 2000:
        guard += 1
        params = {"instId": inst, "limit": "100"}
        if after is not None:
            params["after"] = str(after)
        batch = _get("/api/v5/public/funding-rate-history", params)
        if batch is None:
            return None
        if not batch:
            break
        stop = False
        for x in batch:
            ts = int(x["fundingTime"])
            if ts < START_MS:
                stop = True
                continue
            if ts >= END_MS:
                continue
            rows.append(
                {
                    "funding_time": pd.to_datetime(ts, unit="ms", utc=True),
                    "funding_rate": float(x["fundingRate"]),
                    "mark_price": np.nan,
                }
            )
        oldest = int(batch[-1]["fundingTime"])
        if stop or oldest <= START_MS:
            break
        after = oldest
        time.sleep(0.12)
    if not rows:
        return None
    return pd.DataFrame(rows).drop_duplicates("funding_time").sort_values("funding_time")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    candles, funds = [], []
    meta = {"source": "okx_swap_proxy", "bar": BAR, "coins": {}}
    for coin, inst in MAP.items():
        print("fetch", coin, inst, flush=True)
        kl = klines(inst)
        if kl is None or kl.empty:
            print("  skip klines", coin, flush=True)
            continue
        fr = funding(inst)
        if fr is None or fr.empty:
            print("  skip funding", coin, flush=True)
            continue
        mid = kl["close"].values
        spread = np.maximum(mid * 0.00005, 1e-8)
        df = kl.copy()
        df["ticker"] = f"KX{coin}PERP"
        df["bid_close"] = mid - spread
        df["ask_close"] = mid + spread
        df["oi"] = df["volume"].rolling(48, min_periods=1).sum()
        candles.append(df[["ticker", "ts", "bid_close", "ask_close", "high", "low", "volume", "oi"]])
        fr = fr.copy()
        fr["ticker"] = f"KX{coin}PERP"
        # mark ≈ close at funding time
        fr["mark_price"] = np.interp(
            fr["funding_time"].astype("int64") // 10**9,
            df["ts"].values,
            mid,
        )
        funds.append(fr[["ticker", "funding_time", "funding_rate", "mark_price"]])
        meta["coins"][coin] = {"inst": inst, "bars": int(len(df)), "fund": int(len(fr))}
        time.sleep(0.2)

    if not candles:
        raise SystemExit("no data fetched")
    c = pd.concat(candles, ignore_index=True)
    f = pd.concat(funds, ignore_index=True)
    c.to_parquet(OUT / "candles_c1.parquet", index=False)
    f.to_parquet(OUT / "funding.parquet", index=False)
    meta["n_candles"] = int(len(c))
    meta["n_funding"] = int(len(f))
    meta["tickers"] = sorted(c.ticker.unique().tolist())
    (OUT / "proxy_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
