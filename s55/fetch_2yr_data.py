"""Build a clean 2-year multi-regime perp dataset (2025-01-01 -> now).

Combines:
- OKX USDT-SWAP 1H candles (OHLCV, real multi-year history)
- Hyperliquid hourly fundingRate + perp premium (real multi-year history, no 90-day cap)

Writes to /workspace/perps/parquet_2yr/ so legacy /workspace/perps/parquet/ stays intact.
Research only (public CEX/DEX proxy != Kalshi).
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

OUT = Path("/workspace/perps/parquet_2yr")
OKX = "https://www.okx.com"
HL = "https://api.hyperliquid.xyz/info"

# 15 coins with continuous OKX 1H + Hyperliquid funding back to 2025-01-01
COINS = [
    "AAVE",
    "ADA",
    "BCH",
    "BNB",
    "BTC",
    "DOGE",
    "ETH",
    "LINK",
    "LTC",
    "NEAR",
    "SOL",
    "SUI",
    "UNI",
    "WLD",
    "XRP",
]

START_TS = pd.Timestamp("2025-01-01T00:00:00Z")
END_TS = pd.Timestamp("2026-12-02T20:00:00Z")
START_MS = int(START_TS.timestamp() * 1000)
END_MS = int(END_TS.timestamp() * 1000)


def _okx_get(sess: requests.Session, path: str, params: dict, tries: int = 8):
    for i in range(tries):
        try:
            r = sess.get(OKX + path, params=params, timeout=30)
            if r.status_code == 200:
                j = r.json()
                if j.get("code") == "0":
                    return j.get("data") or []
                if j.get("code") in ("51001", "51000"):
                    return None
        except Exception:
            pass
        time.sleep(0.35 + 0.25 * i)
    return []


def fetch_okx_1h(coin: str) -> pd.DataFrame:
    sess = requests.Session()
    inst = f"{coin}-USDT-SWAP"
    rows = []
    after = END_MS + 3600 * 1000
    guard = 0
    while guard < 120:
        guard += 1
        batch = _okx_get(
            sess,
            "/api/v5/market/history-candles",
            {"instId": inst, "bar": "1H", "limit": "300", "after": str(after)},
        )
        if not batch:
            break
        for k in batch:
            ts = int(k[0])
            if ts < START_MS or ts > END_MS:
                continue
            rows.append(
                {
                    "ts": ts // 1000,
                    "open": float(k[1]),
                    "high": float(k[2]),
                    "low": float(k[3]),
                    "close": float(k[4]),
                    "volume": float(k[7]) if len(k) > 7 else float(k[5]),  # volCcyQuote (USD volume)
                }
            )
        oldest = int(batch[-1][0])
        if oldest <= START_MS or oldest >= after:
            break
        after = oldest
        time.sleep(0.06)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    return df


def fetch_hl_funding(coin: str) -> pd.DataFrame:
    sess = requests.Session()
    rows = []
    cur = START_MS
    guard = 0
    while cur < END_MS and guard < 120:
        guard += 1
        data = None
        for i in range(10):
            try:
                r = sess.post(
                    HL,
                    json={"type": "fundingHistory", "coin": coin, "startTime": cur, "endTime": END_MS},
                    timeout=30,
                )
                if r.status_code == 200:
                    data = r.json()
                    break
                if r.status_code == 429:
                    time.sleep(1.5 + 1.0 * i)
                    continue
            except Exception:
                pass
            time.sleep(0.5 + 0.5 * i)
        if not data:
            break
        for x in data:
            ts = int(x["time"])
            if ts < START_MS or ts > END_MS:
                continue
            rows.append(
                {
                    "fts": ts // 1000,
                    "funding_rate": float(x["fundingRate"]),
                    "premium": float(x.get("premium", 0.0)),
                }
            )
        newest = int(data[-1]["time"])
        if newest <= cur:
            break
        if len(data) < 400 and newest + 4 * 3600 * 1000 >= END_MS:
            break
        cur = newest + 1
        time.sleep(0.18)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).drop_duplicates("fts").sort_values("fts").reset_index(drop=True)
    return df


def fetch_one(coin: str):
    t0 = time.time()
    kl = fetch_okx_1h(coin)
    fr = fetch_hl_funding(coin)
    if kl.empty or fr.empty:
        return coin, None, None, f"empty kl={len(kl)} fr={len(fr)}"
    # Align synthetic tight spread only for legacy engine compatibility; real fees/slippage applied in sim_v2
    mid = kl["close"].values
    spread = np.maximum(mid * 0.00005, 1e-8)
    kl = kl.copy()
    kl["ticker"] = f"KX{coin}PERP"
    kl["bid_close"] = mid - spread
    kl["ask_close"] = mid + spread
    # Keep real premium mapped onto hourly bars for richer features; oi placeholder noted explicitly
    fr_ts = fr["fts"].values
    kl_ts = kl["ts"].values
    idx = np.clip(np.searchsorted(fr_ts, kl_ts, side="right") - 1, 0, len(fr) - 1)
    kl["hl_premium"] = np.where(kl_ts >= fr_ts[0], fr["premium"].values[idx], np.nan)
    kl["oi"] = kl["volume"].rolling(48, min_periods=1).sum()  # proxy placeholder (explicitly flagged)

    fr = fr.copy()
    fr["ticker"] = f"KX{coin}PERP"
    fr["funding_time"] = pd.to_datetime(fr["fts"], unit="s", utc=True)
    fr["mark_price"] = np.interp(fr["fts"].values, kl_ts, mid)
    elapsed = time.time() - t0
    info = {
        "bars": int(len(kl)),
        "funding_rows": int(len(fr)),
        "start": pd.Timestamp(int(kl["ts"].iloc[0]), unit="s", tz="UTC").isoformat(),
        "end": pd.Timestamp(int(kl["ts"].iloc[-1]), unit="s", tz="UTC").isoformat(),
        "fund_start": fr["funding_time"].iloc[0].isoformat(),
        "fund_end": fr["funding_time"].iloc[-1].isoformat(),
        "elapsed_s": round(elapsed, 1),
    }
    return coin, kl, fr, info


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    candles, funds, meta_coins = [], [], {}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = {ex.submit(fetch_one, c): c for c in COINS}
        for fut in as_completed(futs):
            coin, kl, fr, info = fut.result()
            if kl is None:
                print(f"SKIP {coin}: {info}", flush=True)
                continue
            candles.append(
                kl[
                    [
                        "ticker",
                        "ts",
                        "open",
                        "high",
                        "low",
                        "close",
                        "bid_close",
                        "ask_close",
                        "volume",
                        "oi",
                        "hl_premium",
                    ]
                ]
            )
            funds.append(fr[["ticker", "funding_time", "fts", "funding_rate", "premium", "mark_price"]])
            meta_coins[coin] = info
            print(
                f"OK {coin:4} bars={info['bars']} fund={info['funding_rows']} ({info['start'][:10]}..{info['end'][:10]}) {info['elapsed_s']}s",
                flush=True,
            )

    c_df = pd.concat(candles, ignore_index=True).sort_values(["ticker", "ts"]).reset_index(drop=True)
    f_df = pd.concat(funds, ignore_index=True).sort_values(["ticker", "fts"]).reset_index(drop=True)
    c_df.to_parquet(OUT / "candles_1h.parquet", index=False)
    f_df.to_parquet(OUT / "funding_1h.parquet", index=False)
    meta = {
        "source": "okx_1h_candles + hyperliquid_1h_funding_premium",
        "note": "Public perp proxy != Kalshi. OI is volume proxy placeholder; funding & premium are real Hyperliquid hourly history.",
        "start": START_TS.isoformat(),
        "end": END_TS.isoformat(),
        "n_coins": len(meta_coins),
        "n_candles": int(len(c_df)),
        "n_funding": int(len(f_df)),
        "elapsed_s": round(time.time() - t0, 1),
        "coins": meta_coins,
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"DONE {len(meta_coins)} coins, {len(c_df)} candles, {len(f_df)} funding in {meta['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
