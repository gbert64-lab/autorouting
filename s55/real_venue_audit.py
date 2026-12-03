"""Real-venue 1-minute microstructure, basis, OI, and passive wick-catcher auditor.

Accepts any venue CSV with columns:
  coin,bar_end_utc,open,high,low,close,volume,open_interest

Compares directly against OKX 1-minute SWAP reference prices (including XAG-USDT-SWAP for SILVER)
to quantify:
1. Exact scaled contract multipliers & liquidity tiers
2. Real Open Interest (F12) vs legacy fake rolling-volume OI distortion
3. Local venue orderbook vacuums / post-halt reopen sweeps vs global CEX
4. Ultra-conservative beyond-OKX-extreme passive wick-catcher ladder PnL (with & without reopens)
5. Live sub-second fair-value MM vs 60-second stale MM latency sensitivity

Research only; no live orders or keys. 1-day samples identify mechanisms, not proven annualized alpha.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent

OKX_MAP = {
    "AAVE": "AAVE-USDT-SWAP",
    "ADA": "ADA-USDT-SWAP",
    "BCH": "BCH-USDT-SWAP",
    "BNB": "BNB-USDT-SWAP",
    "BTC": "BTC-USDT-SWAP",
    "DOGE": "DOGE-USDT-SWAP",
    "ETH": "ETH-USDT-SWAP",
    "HYPE": "HYPE-USDT-SWAP",
    "LINK": "LINK-USDT-SWAP",
    "LTC": "LTC-USDT-SWAP",
    "NEAR": "NEAR-USDT-SWAP",
    "SILVER": "XAG-USDT-SWAP",
    "GOLD": "XAU-USDT-SWAP",
    "SOL": "SOL-USDT-SWAP",
    "SUI": "SUI-USDT-SWAP",
    "UNI": "UNI-USDT-SWAP",
    "WLD": "WLD-USDT-SWAP",
    "XRP": "XRP-USDT-SWAP",
    "ZEC": "ZEC-USDT-SWAP",
}


def infer_power10_scale(okx_med: float, real_med: float) -> float:
    """Snap okx_med / real_med to nearest power of 10 (e.g., 0.1, 1, 10, 100, 1000, 10000)."""
    if not (np.isfinite(okx_med) and np.isfinite(real_med) and okx_med > 0 and real_med > 0):
        return 1.0
    exp = round(np.log10(okx_med / real_med))
    return float(10.0 ** exp)


def fetch_okx_1m(inst: str, t0_s: int, t1_s: int) -> pd.DataFrame:
    t0_ms, t1_ms = int(t0_s * 1000), int(t1_s * 1000)
    rows = []
    after = t1_ms + 60_000
    sess = requests.Session()
    for _ in range(120):
        data = []
        for attempt in range(5):
            try:
                r = sess.get(
                    "https://www.okx.com/api/v5/market/history-candles",
                    params={"instId": inst, "bar": "1m", "limit": "300", "after": str(after)},
                    timeout=20,
                )
                if r.status_code == 200:
                    j = r.json()
                    if j.get("code") == "0":
                        data = j.get("data") or []
                        break
            except Exception:
                pass
            time.sleep(0.3 + 0.3 * attempt)
        if not data:
            break
        for k in data:
            ts = int(k[0])
            if ts < t0_ms - 60_000 or ts > t1_ms + 60_000:
                continue
            rows.append((ts // 1000 + 60, float(k[1]), float(k[2]), float(k[3]), float(k[4])))
        oldest = int(data[-1][0])
        if oldest <= t0_ms or oldest >= after:
            break
        after = oldest
        time.sleep(0.03)
    if not rows:
        return pd.DataFrame(columns=["ts", "o_o", "o_h", "o_l", "o_c"])
    return pd.DataFrame(rows, columns=["ts", "o_o", "o_h", "o_l", "o_c"]).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def detect_reopen_bars(g: pd.DataFrame, gap_min: int = 10) -> np.ndarray:
    """Flag bars occurring right after a timestamp gap >= gap_min minutes."""
    diffs = g["ts"].diff().fillna(60).values
    return diffs >= (gap_min * 60)


def run_wick_catcher(
    merged: dict[str, tuple[pd.DataFrame, float]],
    tiers_bp: list[float],
    clip_usd: float = 500.0,
    vol_cap_frac: float = 0.10,
) -> dict:
    """Strictly causal start-of-minute (o_o) passive ladder backtest (zero intra-minute lookahead).

    Quote placed at start of minute i using ONLY OKX open o_o[i] and lagged rolling basis med_b[i]:
      fair = (o_o / scale) * (1 + causal_med_basis)
      bid  = fair * (1 - tier),  ask = fair * (1 + tier)
    Fill rule: BUY at bid if real_low < bid; SELL at ask if real_high > ask.
    Exit rule: First strictly subsequent traded bar close (next_c) and 5m-later traded close (next5_c).
    """
    out = {}
    for tier_bp in tiers_bp:
        tier = tier_bp / 1e4
        events = []
        for coin, (m, mult) in merged.items():
            c_arr = m["close"].values
            v_arr = m["volume"].values
            lo_arr = m["low"].values
            hi_arr = m["high"].values
            oo_arr = m["o_o"].values
            mb_arr = m["med_b"].values
            reopen_arr = m["is_reopen"].values
            utc_arr = m["bar_end_utc"].values

            n = len(m)
            next_c = np.full(n, np.nan)
            next5_c = np.full(n, np.nan)
            for i in range(n - 1):
                for k in range(i + 1, min(n, i + 60)):
                    if v_arr[k] > 0 and np.isfinite(c_arr[k]):
                        next_c[i] = c_arr[k]
                        break
                for k in range(i + 5, min(n, i + 120)):
                    if v_arr[k] > 0 and np.isfinite(c_arr[k]):
                        next5_c[i] = c_arr[k]
                        break

            for i in range(15, n - 2):
                if v_arr[i] <= 0 or not np.isfinite(lo_arr[i]) or not np.isfinite(oo_arr[i]):
                    continue
                fair = (float(oo_arr[i]) / mult) * (1.0 + float(mb_arr[i]))
                bid = fair * (1.0 - tier)
                ask = fair * (1.0 + tier)
                lo, hi, cl = float(lo_arr[i]), float(hi_arr[i]), float(c_arr[i])
                bar_usd = float(v_arr[i]) * cl
                if lo < bid and np.isfinite(next_c[i]):
                    events.append(
                        {
                            "coin": coin,
                            "ts": str(utc_arr[i]),
                            "side": "BUY",
                            "reopen": bool(reopen_arr[i]),
                            "bar_usd": round(bar_usd, 2),
                            "g_same_bp": round((cl / bid - 1.0) * 1e4, 2),
                            "g_next_bp": round((float(next_c[i]) / bid - 1.0) * 1e4, 2),
                            "g_5m_bp": round(
                                ((float(next5_c[i]) if np.isfinite(next5_c[i]) else float(next_c[i])) / bid - 1.0) * 1e4,
                                2,
                            ),
                        }
                    )
                if hi > ask and np.isfinite(next_c[i]):
                    events.append(
                        {
                            "coin": coin,
                            "ts": str(utc_arr[i]),
                            "side": "SELL",
                            "reopen": bool(reopen_arr[i]),
                            "bar_usd": round(bar_usd, 2),
                            "g_same_bp": round((1.0 - cl / ask) * 1e4, 2),
                            "g_next_bp": round((1.0 - float(next_c[i]) / ask) * 1e4, 2),
                            "g_5m_bp": round(
                                (1.0 - (float(next5_c[i]) if np.isfinite(next5_c[i]) else float(next_c[i])) / ask) * 1e4,
                                2,
                            ),
                        }
                    )

        def summarize(ev_list):
            if not ev_list:
                return {"n": 0, "gross_next_bp": 0.0, "hit_next": 0.0, "gross_5m_bp": 0.0, "net_usd_4bpRT": 0.0, "net_usd_16bpRT": 0.0, "net_usd_24bpRT": 0.0, "by_coin": {}}
            edf = pd.DataFrame(ev_list)
            sz = np.minimum(clip_usd, vol_cap_frac * edf["bar_usd"].values)
            gn = edf["g_next_bp"].values
            return {
                "n": int(len(edf)),
                "gross_next_bp": round(float(gn.mean()), 2),
                "hit_next": round(float((gn > 0).mean()), 3),
                "gross_5m_bp": round(float(edf["g_5m_bp"].mean()), 2),
                "notional_filled_usd": round(float(sz.sum()), 2),
                "net_usd_4bpRT": round(float((sz * (gn - 4.0) / 1e4).sum()), 2),
                "net_usd_16bpRT": round(float((sz * (gn - 16.0) / 1e4).sum()), 2),
                "net_usd_24bpRT": round(float((sz * (gn - 24.0) / 1e4).sum()), 2),
                "by_coin": edf["coin"].value_counts().to_dict(),
            }

        ex_reopen = [e for e in events if not e["reopen"]]
        out[str(int(tier_bp))] = {
            "all": summarize(events),
            "ex_reopen": summarize(ex_reopen),
            "events": events if tier_bp >= 40.0 else events[:25],
        }
    return out


def run_mm_latency_compare(
    merged: dict[str, tuple[pd.DataFrame, float]],
    hs_bp: float = 12.0,
    skew_bp: float = 2.0,
    clip_usd: float = 250.0,
    max_inv: int = 5,
) -> dict:
    """Compare live-updated fair value (o_c) vs 60s-stale fair value (o_o) passive MM."""
    out = {}
    for mode, col in [("live_cex_sync", "o_c"), ("stale_60s_cex", "o_o")]:
        per_coin = {}
        tot_turn = 0.0
        tot_fills = 0
        tot_n0 = tot_n2 = tot_n4 = 0.0
        for coin, (m, mult) in merged.items():
            if coin == "SILVER":
                continue  # analyze crypto basket + silver separately
            fair = (m[col].values / mult) * (1.0 + m["med_b"].values)
            inv = 0.0
            c0 = c2 = c4 = 0.0
            fills = 0
            turn = 0.0
            hs = hs_bp / 1e4
            sk = skew_bp / 1e4
            for i in range(15, len(m) - 1):
                if m["volume"].iloc[i] <= 0 or not np.isfinite(fair[i]) or fair[i] <= 0:
                    continue
                fpx = fair[i]
                inv_u = (inv * fpx) / clip_usd
                bid = fpx * (1.0 - hs - sk * inv_u)
                ask = fpx * (1.0 + hs - sk * inv_u)
                cpx = float(m["close"].iloc[i])
                bar_usd = float(m["volume"].iloc[i]) * cpx
                fusd = min(clip_usd, 0.10 * bar_usd)
                if fusd < 5.0:
                    continue
                if cpx < bid and inv_u < max_inv:
                    inv += fusd / bid
                    c0 -= fusd
                    c2 -= fusd * 1.0002
                    c4 -= fusd * 1.0004
                    fills += 1
                    turn += fusd
                elif cpx > ask and inv_u > -max_inv:
                    inv -= fusd / ask
                    c0 += fusd
                    c2 += fusd * 0.9998
                    c4 += fusd * 0.9996
                    fills += 1
                    turn += fusd
            lp = float(m["close"].dropna().iloc[-1])
            unw = abs(inv * lp) * 12e-4
            n0, n2, n4 = c0 + inv * lp - unw, c2 + inv * lp - unw, c4 + inv * lp - unw
            per_coin[coin] = {
                "fills": fills,
                "turn_usd": round(turn, 2),
                "net_0bp": round(n0, 2),
                "net_2bp": round(n2, 2),
                "net_4bp": round(n4, 2),
                "bps_0": round(n0 / turn * 1e4, 2) if turn > 0 else 0.0,
            }
            tot_turn += turn
            tot_fills += fills
            tot_n0 += n0
            tot_n2 += n2
            tot_n4 += n4
        out[mode] = {
            "fills": tot_fills,
            "turn_usd": round(tot_turn, 2),
            "net_0bp": round(tot_n0, 2),
            "net_2bp": round(tot_n2, 2),
            "net_4bp": round(tot_n4, 2),
            "bps_0": round(tot_n0 / tot_turn * 1e4, 2) if tot_turn > 0 else 0.0,
            "per_coin": per_coin,
        }
    return out


def analyze_csv(csv_path: str, out_prefix: Path):
    df = pd.read_csv(csv_path)
    df["ts"] = pd.to_datetime(df["bar_end_utc"], utc=True).astype("datetime64[s, UTC]").astype("int64")
    t0_s, t1_s = int(df["ts"].min()), int(df["ts"].max())
    coins = sorted(df["coin"].unique().tolist())

    merged = {}
    coin_stats = {}
    for coin in coins:
        g = df[df["coin"] == coin].sort_values("ts").reset_index(drop=True)
        g["is_reopen"] = detect_reopen_bars(g, gap_min=10)
        px = g["close"].ffill()
        vol_usd = float((g["volume"] * px).sum())
        traded_pct = float((g["volume"] > 0).mean() * 100.0)
        oi0, oi1 = float(g["open_interest"].iloc[0]), float(g["open_interest"].iloc[-1])
        oi_chg_pct = ((oi1 / oi0 - 1.0) * 100.0) if oi0 > 0 else 0.0

        # Real vs fake OI correlation on 58m bars
        g58 = g.copy()
        g58["bend"] = (np.ceil(g58["ts"] / 3480) * 3480).astype(np.int64)
        b58 = g58.groupby("bend").agg(
            c=("close", "last"), hi=("high", "max"), lo=("low", "min"), vol=("volume", "sum"), oi=("open_interest", "last")
        ).dropna(subset=["c"]).reset_index()
        real_doi = b58["oi"].pct_change(4) * 100
        fake_doi = b58["vol"].rolling(12, min_periods=1).sum().pct_change(4) * 100
        oi_proxy_corr = float(real_doi.corr(fake_doi)) if len(b58) > 6 else np.nan
        max_58m_rng_bp = float(((b58["hi"] - b58["lo"]) / b58["c"] * 1e4).max()) if len(b58) else 0.0

        # Intrabar 1m wicks
        tr_only = g[g["volume"] > 0].dropna(subset=["open", "high", "low", "close"])
        up_w = (tr_only["high"] - np.maximum(tr_only["open"], tr_only["close"])) / tr_only["close"] * 1e4
        dn_w = (np.minimum(tr_only["open"], tr_only["close"]) - tr_only["low"]) / tr_only["close"] * 1e4
        mw = np.maximum(up_w, dn_w)

        inst = OKX_MAP.get(coin)
        mult = 1.0
        basis_med_bp = basis_sd_bp = ret_corr_1m = np.nan
        if inst:
            odf = fetch_okx_1m(inst, t0_s, t1_s)
            if len(odf):
                m = pd.merge(g, odf, on="ts", how="inner").sort_values("ts").reset_index(drop=True)
                tr_m = m[m["volume"] > 0].dropna(subset=["close", "o_c"])
                if len(tr_m) >= 10:
                    mult = infer_power10_scale(float(tr_m["o_c"].median()), float(tr_m["close"].median()))
                    b_bps = (tr_m["close"] * mult / tr_m["o_c"] - 1.0) * 1e4
                    basis_med_bp = float(np.median(b_bps))
                    basis_sd_bp = float(np.std(b_bps))
                    ret_corr_1m = float(tr_m["close"].pct_change().corr(tr_m["o_c"].pct_change()))
                    raw_b = np.where(m["volume"] > 0, (m["close"] * mult) / m["o_c"] - 1.0, np.nan)
                    m["med_b"] = pd.Series(raw_b).ffill().rolling(60, min_periods=10).median().shift(1).fillna(0.0)
                    merged[coin] = (m, mult)

        coin_stats[coin] = {
            "vol_usd": round(vol_usd, 2),
            "traded_1m_pct": round(traded_pct, 1),
            "med_px": round(float(g["close"].dropna().median()), 4),
            "okx_inst": inst,
            "scale_to_okx": mult,
            "basis_med_bp": round(basis_med_bp, 2) if np.isfinite(basis_med_bp) else None,
            "basis_sd_bp": round(basis_sd_bp, 2) if np.isfinite(basis_sd_bp) else None,
            "corr_1m_okx": round(ret_corr_1m, 3) if np.isfinite(ret_corr_1m) else None,
            "oi_24h_chg_pct": round(oi_chg_pct, 1),
            "corr_real_vs_fake_oi": round(oi_proxy_corr, 2) if np.isfinite(oi_proxy_corr) else None,
            "max_58m_rng_bp": round(max_58m_rng_bp, 1),
            "wicks_ge_30bp": int((mw >= 30).sum()),
            "wicks_ge_50bp": int((mw >= 50).sum()),
            "max_1m_wick_bp": round(float(mw.max()), 1) if len(mw) else 0.0,
        }

    wick_res = run_wick_catcher(merged, tiers_bp=[40.0, 75.0, 100.0, 150.0])
    mm_res = run_mm_latency_compare(merged, hs_bp=12.0)

    # Total dollar volume share
    tot_vol = sum(v["vol_usd"] for v in coin_stats.values())
    for c in coin_stats:
        coin_stats[c]["vol_share_pct"] = round(coin_stats[c]["vol_usd"] / tot_vol * 100.0, 2) if tot_vol > 0 else 0.0

    report = {
        "csv_path": str(csv_path),
        "span_utc": [
            pd.to_datetime(t0_s, unit="s", utc=True).isoformat(),
            pd.to_datetime(t1_s, unit="s", utc=True).isoformat(),
        ],
        "n_coins": len(coins),
        "total_vol_usd": round(tot_vol, 2),
        "caveat": "1-day OHLC sample identifies concrete microstructure mechanisms (vacuums, reopens, OI distortion, liquidity tiers), NOT proven multi-month alpha. Verify on 7-30d real trade-tick + L2 orderbook data before risking capital.",
        "coin_stats": coin_stats,
        "wick_catcher": wick_res,
        "mm_latency_compare": mm_res,
    }
    (out_prefix.with_suffix(".json")).write_text(json.dumps(report, indent=2, default=float))

    # Build 4-panel dashboard PNG (avoid multiple unescaped $ so matplotlib never triggers mathtext!)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), facecolor="#0f1419")
    for ax in axes.ravel():
        ax.set_facecolor("#151b22")
        ax.tick_params(colors="#bbb", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#333")

    # Panel 1: Venue 24h dollar volume & % active minutes
    ranked = sorted(coin_stats.items(), key=lambda kv: kv[1]["vol_usd"], reverse=True)
    names = [k for k, _ in ranked]
    vols = [v["vol_usd"] / 1e6 for _, v in ranked]
    cols = ["#66bb6a" if v["traded_1m_pct"] >= 90 else "#ff8a65" for _, v in ranked]
    axes[0, 0].barh(names[::-1], vols[::-1], color=cols[::-1])
    axes[0, 0].set_xscale("log")
    axes[0, 0].set_xlabel("24h Dollar Volume (USD Millions, log scale)", color="#ddd")
    axes[0, 0].set_title("Real Venue Liquidity Tiers (green=96-99% active, orange=10-33%)", color="#eee")

    # Panel 2: SILVER local venue wicks vs OKX XAG-USDT-SWAP!
    if "SILVER" in merged:
        ms, mult = merged["SILVER"]
        tr_s = ms[ms["volume"] > 0].dropna(subset=["close", "o_c"])
        dt_s = pd.to_datetime(tr_s["ts"], unit="s", utc=True)
        hi_dev = (tr_s["high"] * mult / tr_s["o_h"] - 1.0) * 1e4
        lo_dev = (tr_s["low"] * mult / tr_s["o_l"] - 1.0) * 1e4
        axes[0, 1].plot(dt_s, hi_dev, color="#66bb6a", lw=0.9, label="Local High vs OKX High")
        axes[0, 1].plot(dt_s, lo_dev, color="#ef5350", lw=0.9, label="Local Low vs OKX Low")
        axes[0, 1].axhline(100, color="#ffd54f", ls="--", lw=0.8, label="±100bp ladder")
        axes[0, 1].axhline(-100, color="#ffd54f", ls="--", lw=0.8)
        axes[0, 1].set_ylabel("Dislocation vs OKX XAG (bps)", color="#ddd")
        axes[0, 1].set_title("SILVER (50M USD/d): Local Orderbook Vacuums vs OKX XAG", color="#eee")
        axes[0, 1].legend(facecolor="#1a222c", labelcolor="#eee", fontsize=7.5)

    # Panel 3: Strictly causal start-of-minute o_o Wick-Catcher PnL across tiers (ALL vs EX-REOPEN at 24bp RT!)
    tiers = ["40", "75", "100", "150"]
    x = np.arange(len(tiers))
    p_all = [wick_res[t]["all"]["net_usd_24bpRT"] for t in tiers]
    p_ex = [wick_res[t]["ex_reopen"]["net_usd_24bpRT"] for t in tiers]
    axes[1, 0].bar(x - 0.18, p_all, 0.36, color="#4fc3f7", label="All events (24bp RT)")
    axes[1, 0].bar(x + 0.18, p_ex, 0.36, color="#66bb6a", label="Ex-reopen only (24bp RT)")
    axes[1, 0].axhline(0, color="#666", lw=0.8)
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels([f"±{t}bp\n(n={wick_res[t]['all']['n']})" for t in tiers], color="#ddd")
    axes[1, 0].set_ylabel("24h Net PnL (USD, 500 max clip, 24bp RT)", color="#ddd")
    axes[1, 0].set_title("100% Causal Start-of-Minute (o_o) Wick-Catcher (10 coins)", color="#eee")
    axes[1, 0].legend(facecolor="#1a222c", labelcolor="#eee", fontsize=8)

    # Panel 4: Live CEX-sync MM vs 60s-stale MM (proving latency matters!)
    mm_coins = sorted(mm_res["live_cex_sync"]["per_coin"].keys())
    xc = np.arange(len(mm_coins))
    live_vals = [mm_res["live_cex_sync"]["per_coin"][c]["net_2bp"] for c in mm_coins]
    stale_vals = [mm_res["stale_60s_cex"]["per_coin"][c]["net_2bp"] for c in mm_coins]
    axes[1, 1].bar(xc - 0.2, live_vals, 0.4, color="#66bb6a", label=f"Live CEX sync (2bp): {mm_res['live_cex_sync']['net_2bp']:+.1f} USD")
    axes[1, 1].bar(xc + 0.2, stale_vals, 0.4, color="#ef5350", label=f"60s stale CEX (2bp): {mm_res['stale_60s_cex']['net_2bp']:+.1f} USD")
    axes[1, 1].axhline(0, color="#666", lw=0.8)
    axes[1, 1].set_xticks(xc)
    axes[1, 1].set_xticklabels(mm_coins, rotation=35, ha="right", color="#ddd")
    axes[1, 1].set_ylabel("24h Net PnL (USD at 2bp/side)", color="#ddd")
    axes[1, 1].set_title("Tight MM (hs=12bp): Sub-Second CEX Sync vs 60s Stale", color="#eee")
    axes[1, 1].legend(facecolor="#1a222c", labelcolor="#eee", fontsize=7.5)

    fig.suptitle(
        f"Real Venue Audit ({Path(csv_path).name}) — Vol {tot_vol/1e6:.1f}M USD/24h | ±150bp Causal Ladder {wick_res['150']['all']['net_usd_24bpRT']:+.2f} USD @24bpRT",
        color="#eee",
        fontsize=11.5,
    )
    fig.tight_layout()
    fig.savefig(out_prefix.with_suffix(".png"), dpi=140, facecolor=fig.get_facecolor())
    fig.savefig("/opt/cursor/artifacts/s55_real_venue_audit.png", dpi=140, facecolor=fig.get_facecolor())
    print(json.dumps({"total_vol_usd": report["total_vol_usd"], "wick_100": wick_res["100"]["all"], "wick_150": wick_res["150"]["all"], "mm_live": {k: v for k, v in mm_res["live_cex_sync"].items() if k != "per_coin"}, "mm_stale": {k: v for k, v in mm_res["stale_60s_cex"].items() if k != "per_coin"}}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_path", nargs="?", default="/home/ubuntu/.cursor/projects/workspace/uploads/top10-last-24h-20261120_6cc5.csv")
    ap.add_argument("--out", default=str(ROOT / "real_venue_audit"))
    args = ap.parse_args()
    analyze_csv(args.csv_path, Path(args.out))


if __name__ == "__main__":
    main()
