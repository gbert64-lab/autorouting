"""Append OKX SWAP candles/funding from SEALED_START forward into existing parquet."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

OUT = Path("/workspace/perps/parquet")
BASE = "https://www.okx.com"
SEALED_START = pd.Timestamp("2026-12-01", tz="UTC")
START_MS = int(SEALED_START.timestamp() * 1000)
END_MS = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
BAR = "15m"
LIMIT = 100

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
    "HYPE": "HYPE-USDT-SWAP",
    "ZEC": "ZEC-USDT-SWAP",
}


def _get(path, params, tries=8):
    for i in range(tries):
        r = requests.get(BASE + path, params=params, timeout=60)
        if r.status_code == 200:
            j = r.json()
            if j.get("code") == "0":
                return j.get("data") or []
            if j.get("code") in ("51001", "51000"):
                return None
            time.sleep(0.4 * (i + 1))
            continue
        time.sleep(0.8 * (i + 1))
    return []


def klines(inst: str) -> pd.DataFrame | None:
    rows, after, guard = [], None, 0
    while guard < 200:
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
            if START_MS <= ts < END_MS:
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
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).drop_duplicates("ts").sort_values("ts")


def funding(inst: str) -> pd.DataFrame | None:
    rows, after, guard = [], None, 0
    while guard < 100:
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
        time.sleep(0.05)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).drop_duplicates("funding_time").sort_values("funding_time")


def main():
    old_c = pd.read_parquet(OUT / "candles_c1.parquet")
    old_f = pd.read_parquet(OUT / "funding.parquet")
    new_c, new_f = [], []
    for coin, inst in MAP.items():
        print("extend", coin, flush=True)
        kl = klines(inst)
        fr = funding(inst)
        if kl is None or kl.empty:
            print("  no new candles", flush=True)
            continue
        mid = kl["close"].values
        spread = np.maximum(mid * 0.00005, 1e-8)
        df = kl.copy()
        df["ticker"] = f"KX{coin}PERP"
        df["bid_close"] = mid - spread
        df["ask_close"] = mid + spread
        df["oi"] = df["volume"].rolling(48, min_periods=1).sum()
        new_c.append(df[["ticker", "ts", "bid_close", "ask_close", "high", "low", "volume", "oi"]])
        if fr is not None and not fr.empty:
            fr = fr.copy()
            fr["ticker"] = f"KX{coin}PERP"
            fr["mark_price"] = np.interp(fr["funding_time"].astype("int64") // 10**9, df["ts"].values, mid)
            new_f.append(fr[["ticker", "funding_time", "funding_rate", "mark_price"]])
        time.sleep(0.1)

    if not new_c:
        raise SystemExit("no sealed-slice data fetched")
    c = pd.concat([old_c] + new_c, ignore_index=True).drop_duplicates(["ticker", "ts"]).sort_values(["ticker", "ts"])
    f = pd.concat([old_f] + new_f, ignore_index=True)
    f = f.drop_duplicates(["ticker", "funding_time"]).sort_values(["ticker", "funding_time"])
    c.to_parquet(OUT / "candles_c1.parquet", index=False)
    f.to_parquet(OUT / "funding.parquet", index=False)
    meta = {
        "sealed_start": SEALED_START.isoformat(),
        "end": pd.Timestamp.now(tz="UTC").isoformat(),
        "n_candles": int(len(c)),
        "n_funding": int(len(f)),
        "new_candle_rows": int(sum(len(x) for x in new_c)),
        "ts_max": str(pd.to_datetime(c.ts.max(), unit="s", utc=True)),
    }
    (OUT / "proxy_extend_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
