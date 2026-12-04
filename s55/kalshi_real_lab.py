"""100% Real Kalshi Production Perps Research Lab (Tier-0 Fees, Real OI, Real Bid/Ask, Real Funding).

Experiment 1: Re-audit S55 (genome.json) and multi-asset strategies on 6 months of REAL Kalshi
  production 1h candlesticks + funding (2026-06-08..2026-12-02), at real Tier-0 Kalshi fees
  (4.0 bp taker / 2.0 bp maker crypto; 0.6x = 2.4 bp / 1.2 bp metals & indices).
Experiment 2: 83-day (2026-09-11..2026-12-02) real Kalshi vs OKX 1h local vacuum / wick audit
  across KXSILVERPERP, KXGOLDPERP, KXETHPERP, KXBTCPERP, KXSOLPERP, KXNEARPERP, plus polite
  /margin/trades on-book verification of top multi-date sweeps.

Read-only research. No API keys or live orders.
"""
from __future__ import annotations

import json
import math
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

sys.path.insert(0, ".")
import engine as E
import s55_v2_lab as V2L
import sim
import sim_v2
import stats

ROOT = Path(__file__).resolve().parent
DATA = Path("/workspace/perps/kalshi_real")
KALSHI_BASE = "https://external-api.kalshi.com/trade-api/v2"
KALSHI_H = {"User-Agent": "kalshi-research-explorer/0.1 (polite read-only)"}

CRYPTO_19 = [
    "KXAAVEPERP", "KXADAPERP", "KXBCHPERP", "KXBNBPERP", "KXBTCPERP",
    "KXDOGEPERP", "KXETHPERP", "KXHYPEPERP", "KXKSHIBPERP", "KXLINKPERP",
    "KXLTCPERP", "KXNEARPERP", "KXSOLPERP", "KXSUIPERP", "KXUNIPERP",
    "KXVVVPERP", "KXWLDPERP", "KXXRPPERP", "KXZECPERP",
]
TIER1_CRYPTO = ["KXBTCPERP", "KXETHPERP", "KXSOLPERP", "KXXRPPERP", "KXHYPEPERP", "KXZECPERP"]
METALS_INDICES = ["KXSILVERPERP", "KXGOLDPERP", "KXUSTECH100PERP", "KXUS500PERP"]


def load_real_kalshi_panel(tickers_subset: list[str] | None = None):
    """Build sim_v2-compatible panel from 100% REAL Kalshi 1h candles + REAL funding + REAL OI."""
    c = pd.read_parquet(DATA / "candles_1h.parquet")
    f = pd.read_parquet(DATA / "funding.parquet")
    if tickers_subset is not None:
        c = c[c["ticker"].isin(tickers_subset)].copy()
        f = f[f["ticker"].isin(tickers_subset)].copy()

    tickers = sorted(c["ticker"].unique().tolist())
    all_ts = np.sort(c["ts"].unique())
    n_t, n_c = len(all_ts), len(tickers)
    ts_to_i = {int(t): i for i, t in enumerate(all_ts)}

    O = np.full((n_t, n_c), np.nan)
    H = np.full((n_t, n_c), np.nan)
    L = np.full((n_t, n_c), np.nan)
    C = np.full((n_t, n_c), np.nan)
    V = np.full((n_t, n_c), np.nan)
    OI = np.full((n_t, n_c), np.nan)
    SP_BP = np.full((n_t, n_c), np.nan)
    FR1H = np.zeros((n_t, n_c), dtype=float)
    VALID = np.zeros((n_t, n_c), dtype=bool)
    per_ticker = {}

    for j, t in enumerate(tickers):
        df = c[c["ticker"] == t].sort_values("ts").reset_index(drop=True)
        idx = np.array([ts_to_i[int(v)] for v in df["ts"].values], dtype=int)
        # Sanitize rare empty-book/halt quotes (bid-ask spread > 200bp) so mid never jumps 46x on 0-volume bars!
        raw_mid_c = (df["bid_close"].values + df["ask_close"].values) / 2.0
        raw_mid_o = (df["bid_open"].values + df["ask_open"].values) / 2.0
        sp_c = (df["ask_close"].values - df["bid_close"].values) / np.maximum(raw_mid_c, 1e-9) * 1e4
        sp_o = (df["ask_open"].values - df["bid_open"].values) / np.maximum(raw_mid_o, 1e-9) * 1e4
        good_bar = (sp_c <= 200.0) & (sp_o <= 200.0)
        # Forward-fill clean mark prices across glitch/halt quotes, but mark VALID=False so no trades execute there!
        clean_c = pd.Series(np.where(good_bar, raw_mid_c, np.nan)).ffill().bfill().values
        clean_o = pd.Series(np.where(good_bar, raw_mid_o, np.nan)).ffill().bfill().values
        O[idx, j] = clean_o
        H[idx, j] = np.where(good_bar, df["high"].values, clean_c)
        L[idx, j] = np.where(good_bar, df["low"].values, clean_c)
        C[idx, j] = clean_c
        V[idx, j] = df["volume_usd"].values
        OI[idx, j] = df["oi"].values
        SP_BP[idx, j] = np.where(good_bar, sp_c, np.nan)
        VALID[idx, j] = good_bar

        ft = f[f["ticker"] == t].sort_values("fts").reset_index(drop=True)
        if len(ft):
            for fts_val, rate in zip(ft["fts"].values, ft["funding_rate"].values):
                # Snap funding payment to nearest hourly bar
                bts = int((fts_val // 3600) * 3600)
                ii = ts_to_i.get(bts)
                if ii is None:
                    ii = ts_to_i.get(bts - 3600)
                if ii is not None:
                    FR1H[ii, j] += float(rate)

        # Build EXACT engine.py features with REAL Kalshi bid/ask/hi/lo/vol/REAL OI/REAL funding (sanitized)!
        x_leg = pd.DataFrame(
            {
                "bend": df["end_ts"].values.astype(np.int64),
                "bid": np.where(good_bar, df["bid_close"].values, clean_c),
                "ask": np.where(good_bar, df["ask_close"].values, clean_c),
                "hi": np.where(good_bar, df["high"].values, clean_c),
                "lo": np.where(good_bar, df["low"].values, clean_c),
                "vol": df["volume"].values,
                "oi": df["oi"].values,  # REAL Kalshi Open Interest!
            }
        )
        fr_leg = ft[["fts", "funding_rate", "mark_price"]].copy() if len(ft) else pd.DataFrame(columns=["fts", "funding_rate", "mark_price"])
        FX, mid = E.features(x_leg, fr_leg)
        per_ticker[t] = {"idx": idx, "FX": FX, "df": df, "fr": fr_leg, "x_leg": x_leg}

    dt_index = pd.to_datetime(all_ts, unit="s", utc=True)
    c_df = pd.DataFrame(C, index=dt_index, columns=tickers)
    r_df = c_df.pct_change()
    ret1h = np.where(np.isfinite(r_df.values), r_df.values, 0.0)
    vol24 = r_df.rolling(24, min_periods=12).std().values
    vol72 = r_df.rolling(72, min_periods=24).std().values
    vol168 = r_df.rolling(168, min_periods=48).std().values
    tr_pct = np.where(np.isfinite(C) & (C > 0), (H - L) / C, np.nan)
    atr24 = pd.DataFrame(tr_pct, index=dt_index).rolling(24, min_periods=12).mean().values

    fr_df = pd.DataFrame(FR1H, index=dt_index, columns=tickers)
    fr24 = fr_df.rolling(24, min_periods=1).sum().values
    fr168 = fr_df.rolling(168, min_periods=1).sum().values
    fr_m = fr_df.rolling(720, min_periods=72).mean()
    fr_s = fr_df.rolling(720, min_periods=72).std()
    fr_z = ((fr_df - fr_m) / fr_s.replace(0, np.nan)).values

    ret24 = c_df.pct_change(24).values
    ret168 = c_df.pct_change(168).values
    ret720 = c_df.pct_change(720).values
    ema168 = c_df.ewm(span=168, adjust=False).mean().values
    ema720 = c_df.ewm(span=720, adjust=False).mean().values

    with np.errstate(all="ignore"):
        ew_ret1h = np.nanmean(r_df.values, axis=1)
    ew_ret1h = np.where(np.isfinite(ew_ret1h), ew_ret1h, 0.0)

    return {
        "tickers": tickers, "ts": all_ts, "dt": dt_index,
        "O": O, "H": H, "L": L, "C": C, "V": V, "OI": OI, "SP_BP": SP_BP,
        "FR1H": FR1H, "VALID": VALID, "per_ticker": per_ticker,
        "vol24": vol24, "vol72": vol72, "vol168": vol168, "atr24": atr24,
        "fr24": fr24, "fr168": fr168, "fr_z": fr_z,
        "ret1h": ret1h, "ret24": ret24, "ret168": ret168, "ret720": ret720,
        "ema168": ema168, "ema720": ema720, "ew_ret1h": ew_ret1h,
    }


def run_legacy_s55_on_real_kalshi(G: dict):
    """Run legacy sim.py on 100% REAL Kalshi 19-coin data (real bid/ask, real OI, real funding) at 12bp vs 4bp!"""
    c = pd.read_parquet(DATA / "candles_1h.parquet")
    f = pd.read_parquet(DATA / "funding.parquet")
    M_real = {}
    for t in CRYPTO_19:
        df = c[c["ticker"] == t].sort_values("end_ts").reset_index(drop=True)
        if df.empty:
            continue
        x = pd.DataFrame(
            {
                "bend": df["end_ts"].values.astype(np.int64),
                "bid": df["bid_close"].values,
                "ask": df["ask_close"].values,
                "hi": df["high"].values,
                "lo": df["low"].values,
                "vol": df["volume"].values,
                "oi": df["oi"].values,
            }
        )
        fr = f[f["ticker"] == t].sort_values("fts")[["fts", "funding_rate", "mark_price"]].reset_index(drop=True)
        FX, mid = E.features(x, fr)
        M_real[t] = dict(
            x=x, FX=FX, mid=mid,
            days=np.array([E.et_day(v) for v in x.bend]),
            fdays=set(E.et_day(v) for v in fr.fts),
            fr=fr,
        )
    old_M = sim.M
    sim.M = M_real
    out = {}
    try:
        # Check S55 clause firing rate with REAL Kalshi OI!
        tot_b = 0; l_n = s_n = x_n = 0
        for t, m in M_real.items():
            L, Sh, X, sz = E.signals(G, m["FX"])
            ok = np.array([d in m["fdays"] for d in m["days"]])
            tot_b += int(ok.sum()); l_n += int((L & ok).sum()); s_n += int((Sh & ok).sum()); x_n += int((X & ok).sum())
        out["signal_rates_real_oi"] = {
            "bars": tot_b,
            "entry_long_pct": round(l_n / tot_b * 100, 2),
            "entry_short_pct": round(s_n / tot_b * 100, 2),
            "exit_rule_pct": round(x_n / tot_b * 100, 2),
        }
        for fee_bp in (12, 4, 2):
            out[f"fee_{fee_bp}bp"] = {}
            for wname, (a, b) in [
                ("train", ("2026-06-08", "2026-09-30")),
                ("heldout", ("2026-10-01", "2026-11-19")),
                ("outside", ("2026-11-20", "2026-12-02")),
                ("full", ("2026-06-08", "2026-12-02")),
            ]:
                tr, eq, _ = sim.run(G, a, b, fee_bp, book=True, start_eq=500.0)
                o, daily = sim.summarize(tr, eq, 500.0, a, b, f"s55_{wname}_{fee_bp}bp")
                dp = daily.diff(); dp.iloc[0] = daily.iloc[0] - 500.0
                rep = stats.report_from_daily(dp.values.astype(float), 1000)
                out[f"fee_{fee_bp}bp"][wname] = {
                    "net": o["net"], "trades": o["trades"], "t_daily": o["t_daily"],
                    "max_dd": o["max_dd"], "hit": o["hit"],
                    "dsr_1000": round(float(rep.get("dsr_dsr", 0.0)), 4) if np.isfinite(rep.get("dsr_dsr", np.nan)) else None,
                    "long_net": o.get("long_net"), "short_net": o.get("short_net"),
                    "fees": o.get("fees"), "funding": o.get("funding"),
                }
    finally:
        sim.M = old_M
    return out


def fetch_okx_1h_span(inst: str, t0_s: int, t1_s: int) -> pd.DataFrame:
    sess = requests.Session()
    t0_ms, t1_ms = t0_s * 1000, t1_s * 1000
    rows = []
    after = t1_ms + 3600 * 1000
    for _ in range(25):
        r = sess.get(
            "https://www.okx.com/api/v5/market/history-candles",
            params={"instId": inst, "bar": "1H", "limit": "300", "after": str(after)},
            timeout=20,
        ).json()
        d = r.get("data") or []
        if not d:
            break
        for k in d:
            ts = int(k[0])
            if ts < t0_ms - 3600_000 or ts > t1_ms + 3600_000:
                continue
            rows.append((ts // 1000 + 3600, float(k[1]), float(k[2]), float(k[3]), float(k[4])))
        oldest = int(d[-1][0])
        if oldest <= t0_ms or oldest >= after:
            break
        after = oldest
        time.sleep(0.04)
    return pd.DataFrame(rows, columns=["end_ts", "o_o", "o_h", "o_l", "o_c"]).drop_duplicates("end_ts").sort_values("end_ts").reset_index(drop=True)


def run_83day_kalshi_vs_okx_wick_audit():
    """83-day (2026-09-11..2026-12-02) real Kalshi 1h vs OKX 1h local vacuum / wick verification."""
    c = pd.read_parquet(DATA / "candles_1h.parquet")
    pairs = [
        ("KXSILVERPERP", "XAG-USDT-SWAP", 10.0, 2.4, 1.2),
        ("KXGOLDPERP", "XAU-USDT-SWAP", 1000.0, 2.4, 1.2),
        ("KXETHPERP", "ETH-USDT-SWAP", 1000.0, 4.0, 2.0),
        ("KXBTCPERP", "BTC-USDT-SWAP", 10000.0, 4.0, 2.0),
        ("KXSOLPERP", "SOL-USDT-SWAP", 10.0, 4.0, 2.0),
        ("KXNEARPERP", "NEAR-USDT-SWAP", 1.0, 4.0, 2.0),
    ]
    start_s = int(pd.Timestamp("2026-09-11T00:00:00Z").timestamp())
    end_s = int(pd.Timestamp("2026-12-03T00:00:00Z").timestamp())

    results = {}
    top_silver_events = []
    for tk, okx_inst, mult, taker_bp, maker_bp in pairs:
        kdf = c[(c["ticker"] == tk) & (c["end_ts"] >= start_s) & (c["end_ts"] <= end_s)].sort_values("end_ts").reset_index(drop=True)
        odf = fetch_okx_1h_span(okx_inst, start_s, end_s)
        m = pd.merge(kdf, odf, on="end_ts", how="inner").sort_values("end_ts").reset_index(drop=True)
        if len(m) < 50:
            results[tk] = {"bars": len(m)}
            continue
        # Verify exact scale dynamically
        mid_k = (m["bid_close"] + m["ask_close"]) / 2.0
        scale = float(10.0 ** round(np.log10(float(m["o_c"].median()) / float(mid_k.median()))))
        # Local excursion STRICTLY beyond OKX 1h high/low (for diagnostic count of PURE LOCAL vacuums!)
        lo_ex_bp = (m["low"] * scale / m["o_l"] - 1.0) * 1e4  # negative = local flushed below OKX 1h low
        hi_ex_bp = (m["high"] * scale / m["o_h"] - 1.0) * 1e4  # positive = local spiked above OKX 1h high

        # Also check strictly causal 1h open quote (o_o) at wide tiers ±150bp / ±200bp (note: 1h open is 60x staler than 1m open!)
        raw_b = (mid_k * scale / m["o_c"] - 1.0)
        med_b = raw_b.rolling(48, min_periods=12).median().shift(1).fillna(0.0).values
        # Measure pure local vacuums (>100bp / >150bp beyond OKX's own 1h extreme) + recovery at next 1h close!
        vac = {}
        rt_bp = maker_bp + taker_bp  # maker passive fill + taker exit (Tier 0 real Kalshi fee!)
        for tier_bp in (75, 100, 150, 200):
            evs = []
            for i in range(48, len(m) - 2):
                # Downside local vacuum: local low < OKX 1h low * (1 + med_b - tier)
                bid_q = (float(m["o_l"].iloc[i]) / scale) * (1.0 + med_b[i]) * (1.0 - tier_bp / 1e4)
                ask_q = (float(m["o_h"].iloc[i]) / scale) * (1.0 + med_b[i]) * (1.0 + tier_bp / 1e4)
                nxt_mid = float((m["bid_close"].iloc[i + 1] + m["ask_close"].iloc[i + 1]) / 2.0)
                v_usd = float(m["volume_usd"].iloc[i])
                if float(m["low"].iloc[i]) < bid_q and v_usd > 1000:
                    g = (nxt_mid / bid_q - 1.0) * 1e4
                    evs.append((int(m["end_ts"].iloc[i]), "BUY", round(float(lo_ex_bp.iloc[i]), 1), round(g, 1), round(v_usd)))
                if float(m["high"].iloc[i]) > ask_q and v_usd > 1000:
                    g = (1.0 - nxt_mid / ask_q) * 1e4
                    evs.append((int(m["end_ts"].iloc[i]), "SELL", round(float(hi_ex_bp.iloc[i]), 1), round(g, 1), round(v_usd)))
            if evs:
                g_arr = np.array([e[3] for e in evs])
                # $500 clip capped at 10% of hour volume
                sz = np.array([min(500.0, 0.10 * e[4]) for e in evs])
                net_usd = float((sz * (g_arr - rt_bp) / 1e4).sum())
                vac[str(tier_bp)] = {
                    "n_events_83d": len(evs),
                    "gross_next1h_bp": round(float(g_arr.mean()), 1),
                    "hit_pct": round(float((g_arr > 0).mean() * 100), 1),
                    "tier0_rt_bp": rt_bp,
                    "est_net_usd_83d_500clip": round(net_usd, 2),
                }
                if tk == "KXSILVERPERP" and tier_bp == 150:
                    top_silver_events = evs
            else:
                vac[str(tier_bp)] = {"n_events_83d": 0, "gross_next1h_bp": 0.0, "hit_pct": 0.0, "tier0_rt_bp": rt_bp, "est_net_usd_83d_500clip": 0.0}

        results[tk] = {
            "bars_1h": int(len(m)),
            "days": round(len(m) / 24.0, 1),
            "scale": scale,
            "pure_local_excursions_ge_100bp": int(((lo_ex_bp <= -100) | (hi_ex_bp >= 100)).sum()),
            "pure_local_excursions_ge_150bp": int(((lo_ex_bp <= -150) | (hi_ex_bp >= 150)).sum()),
            "pure_local_excursions_ge_250bp": int(((lo_ex_bp <= -250) | (hi_ex_bp >= 250)).sum()),
            "vacuums": vac,
        }

    # Politely spot-check up to 5 distinct-date KXSILVERPERP >=150bp events directly on /margin/trades!
    sess = requests.Session()
    verified_trades = []
    seen_days = set()
    for ets, side, ex_bp, g_bp, v_usd in sorted(top_silver_events, key=lambda x: -abs(x[2])):
        day = pd.to_datetime(ets, unit="s", utc=True).strftime("%Y-%m-%d")
        if day in seen_days:
            continue
        seen_days.add(day)
        time.sleep(0.5)
        r = sess.get(
            f"{KALSHI_BASE}/margin/trades",
            params={"ticker": "KXSILVERPERP", "min_ts": ets - 3600, "max_ts": ets, "limit": 500},
            headers=KALSHI_H,
            timeout=20,
        )
        if r.status_code == 200:
            ts_list = r.json().get("trades", [])
            if ts_list:
                tdf = pd.DataFrame(ts_list)
                tdf["p"] = tdf["price"].astype(float)
                tdf["usd"] = tdf["p"] * tdf["count"].astype(float)
                med = float(tdf["p"].median())
                ext = tdf[(tdf["p"] / med - 1.0).abs() >= 0.012]
                verified_trades.append(
                    {
                        "hour_end_utc": pd.to_datetime(ets, unit="s", utc=True).isoformat(),
                        "side": side,
                        "excursion_vs_okx_bp": ex_bp,
                        "trades_in_hour": len(tdf),
                        "ext_ge_120bp_prints": int(len(ext)),
                        "ext_on_book_usd": round(float(ext[ext["is_block_trade"] == False]["usd"].sum()), 2),
                        "ext_block_prints": int(ext["is_block_trade"].sum()),
                    }
                )
        if len(verified_trades) >= 5:
            break

    return {"by_market": results, "silver_multi_date_trade_verify": verified_trades}


def main():
    os.chdir(ROOT)
    G = json.loads((ROOT / "genome.json").read_text())

    print("=== EXP 1A: LEGACY S55 ON 100% REAL KALSHI 19-COIN DATA (REAL OI + REAL BID/ASK + REAL FUNDING) ===", flush=True)
    leg = run_legacy_s55_on_real_kalshi(G)
    print("S55 signal rates with REAL Kalshi OI:", leg["signal_rates_real_oi"])
    for fk in ("fee_12bp", "fee_4bp", "fee_2bp"):
        print(f"  {fk}:", {w: (v["net"], v["trades"], v["t_daily"], v["dsr_1000"]) for w, v in leg[fk].items()})

    print("\n=== EXP 1B: SIM_V2 MULTI-ASSET STRATEGIES ON 100% REAL KALSHI DATA (TIER-0 FEES) ===", flush=True)
    panel19 = load_real_kalshi_panel(CRYPTO_19)
    panel_all = load_real_kalshi_panel(CRYPTO_19 + METALS_INDICES)
    L19, S19, X19, _ = sim_v2.extract_s55_signals(panel19, G)

    # Precompute weights
    W_xs_raw = V2L.build_xs_carry_mom_weights(panel19, k=4)
    # 7d EMA weight smoothing (zero phase luck)
    alpha7 = 1.0 - 0.5 ** (1.0 / (7 * 24.0))
    W_xs_ema7 = np.zeros_like(W_xs_raw)
    for i in range(1, W_xs_raw.shape[0]):
        W_xs_ema7[i] = (1.0 - alpha7) * W_xs_ema7[i - 1] + alpha7 * W_xs_raw[i]
        g = np.sum(np.abs(W_xs_ema7[i]))
        if g > 1.0:
            W_xs_ema7[i] /= g

    W_cta19 = V2L.build_cta_trend_carry_weights(panel19)
    W_cta_all = V2L.build_cta_trend_carry_weights(panel_all)

    eq0 = 10_000.0
    splits = [("train", "2026-06-08", "2026-09-30"), ("oos", "2026-10-01", "2026-12-02"), ("full", "2026-06-08", "2026-12-02")]

    # Build Tier-1 liquid crypto mask on panel19
    t1_mask = np.array([t in TIER1_CRYPTO for t in panel19["tickers"]])[None, :]

    strat_results = {}
    curves = {}

    def record(name, fn_window):
        strat_results[name] = {}
        for sname, a, b in splits:
            eq, meta = fn_window(a, b)
            p_ref = panel_all if "multi" in name or "blend" in name else panel19
            ev = sim_v2.evaluate_equity(eq, p_ref, eq0, n_trials_study=6, n_trials_cum=1000, label=f"{name}_{sname}")
            strat_results[name][sname] = {**ev, "meta": meta}
            if sname == "full":
                curves[name] = eq.resample("1D").last()

    # K0: Frozen S55 on 19 real Kalshi cryptos (8bp/side = 4bp Tier-0 taker + 4bp real half-spread!)
    sc19 = np.where(np.isfinite(panel19["fr24"]), np.abs(panel19["fr24"]), 0.0)
    record("K0_s55_real_8bp", lambda a, b: sim_v2.run_slots(
        panel19, L19, S19, X19, sc19, a, b,
        sim_v2.SlotConfig(start_eq=eq0, fee_bp=8.0, max_positions=6, max_gross_lev=1.0, cool=24, maxhold=168),
    )[1:])
    record("K1_s55_tier1_6bp", lambda a, b: sim_v2.run_slots(
        panel19, L19 & t1_mask, S19 & t1_mask, X19, sc19, a, b,
        sim_v2.SlotConfig(start_eq=eq0, fee_bp=6.0, max_positions=6, max_gross_lev=1.0, cool=24, maxhold=168),
    )[1:])
    record("K2_xs_ema7_2bp_mkr", lambda a, b: sim_v2.run_weights(
        panel19, W_xs_ema7, a, b, fee_bp=2.0, start_eq=eq0, rebal_every=24
    ))
    record("K2b_xs_ema7_8bp_tkr", lambda a, b: sim_v2.run_weights(
        panel19, W_xs_ema7, a, b, fee_bp=8.0, start_eq=eq0, rebal_every=24
    ))
    record("K3_cta_crypto_8bp", lambda a, b: sim_v2.run_weights(
        panel19, W_cta19, a, b, fee_bp=8.0, start_eq=eq0, rebal_every=24, dd_throttle=0.15
    ))
    record("K4_cta_multi_6bp", lambda a, b: sim_v2.run_weights(
        panel_all, W_cta_all, a, b, fee_bp=6.0, start_eq=eq0, rebal_every=24, dd_throttle=0.15
    ))

    def run_blend(a, b):
        # Exact aligned equal-capital 50/50 NAV blend of K0_s55_real_8bp + K2_xs_ema7_2bp_mkr (zero rebalance-artifact bug!)
        _, e1, m1 = sim_v2.run_slots(
            panel19, L19, S19, X19, sc19, a, b,
            sim_v2.SlotConfig(start_eq=eq0, fee_bp=8.0, max_positions=6, max_gross_lev=1.0, cool=24, maxhold=168),
        )
        e2, m2 = sim_v2.run_weights(panel19, W_xs_ema7, a, b, fee_bp=2.0, start_eq=eq0, rebal_every=24)
        df_b = pd.concat([e1.rename("e1"), e2.rename("e2")], axis=1, sort=True).ffill().bfill()
        eq = 0.5 * df_b["e1"] + 0.5 * df_b["e2"]
        return eq, {"avg_gross_lev": (m1["avg_gross_lev"] + m2["avg_gross_lev"]) / 2, "avg_net_lev": (m1["avg_net_lev"] + m2["avg_net_lev"]) / 2}

    record("K5_blend_s55_xs", run_blend)

    # Benchmarks on real Kalshi data
    n_t, n_c = len(panel19["ts"]), len(panel19["tickers"])
    record("BM_kalshi_ew_long", lambda a, b: sim_v2.run_weights(panel19, np.full((n_t, n_c), 1.0 / n_c), a, b, fee_bp=8.0, start_eq=eq0, rebal_every=24))
    record("BM_kalshi_ew_short", lambda a, b: sim_v2.run_weights(panel19, np.full((n_t, n_c), -1.0 / n_c), a, b, fee_bp=8.0, start_eq=eq0, rebal_every=24))
    W_btc = np.zeros((n_t, n_c)); W_btc[:, panel19["tickers"].index("KXBTCPERP")] = 1.0
    record("BM_kalshi_btc", lambda a, b: sim_v2.run_weights(panel19, W_btc, a, b, fee_bp=4.5, start_eq=eq0, rebal_every=24))

    hdr = f"{'ID':20} | {'Trn%':>7} {'TrnSh':>6} {'TrnDD':>6} {'aT':>5} | {'OOS%':>7} {'OOSSh':>6} {'OOSDD':>6} {'aT':>5} {'Beta':>5} {'DSR6':>5} | {'Full%':>7} {'FullSh':>6}"
    print(hdr)
    print("-" * len(hdr))
    for k, v in strat_results.items():
        tr, oo, fu = v["train"], v["oos"], v["full"]
        print(f"{k:20} | {tr['ret_pct']:+6.1f}% {tr['sharpe_ann']:6.2f} {tr['max_dd_pct']:5.1f}% {tr['alpha_t']:+5.2f} | "
              f"{oo['ret_pct']:+6.1f}% {oo['sharpe_ann']:6.2f} {oo['max_dd_pct']:5.1f}% {oo['alpha_t']:+5.2f} {oo['beta_mkt']:+5.2f} {oo['dsr_study']:5.2f} | "
              f"{fu['ret_pct']:+6.1f}% {fu['sharpe_ann']:6.2f}")

    print("\n=== EXP 2: 83-DAY REAL KALSHI vs OKX LOCAL VACUUM / WICK AUDIT ===", flush=True)
    w83 = run_83day_kalshi_vs_okx_wick_audit()
    for tk, info in w83["by_market"].items():
        if "vacuums" not in info:
            continue
        v100 = info["vacuums"]["100"]
        v150 = info["vacuums"]["150"]
        print(f"  {tk:14} days={info['days']:4.0f} pure_local>=100bp:{info['pure_local_excursions_ge_100bp']:3} >=150bp:{info['pure_local_excursions_ge_150bp']:2} >=250bp:{info['pure_local_excursions_ge_250bp']:2} | "
              f"±100bp: n={v100['n_events_83d']:2} g={v100['gross_next1h_bp']:+5.1f}bp hit={v100['hit_pct']:4.0f}% net=${v100['est_net_usd_83d_500clip']:+6.1f} | "
              f"±150bp: n={v150['n_events_83d']:2} g={v150['gross_next1h_bp']:+5.1f}bp hit={v150['hit_pct']:4.0f}% net=${v150['est_net_usd_83d_500clip']:+6.1f}")
    print("\nMulti-date KXSILVERPERP /margin/trades on-book verification:")
    for vt in w83["silver_multi_date_trade_verify"]:
        print(" ", vt)

    out = {
        "note": "100% REAL Kalshi production /margin data (no OKX proxy for strategy returns). Tier-0 separate-account fees modeled.",
        "legacy_s55_real_kalshi": leg,
        "sim_v2_real_kalshi": strat_results,
        "wick_audit_83d": w83,
    }
    (ROOT / "kalshi_real_results.json").write_text(json.dumps(out, indent=2, default=float))

    # Build clean 4-panel dashboard (avoid multiple unescaped $!)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), facecolor="#0f1419")
    for ax in axes.ravel():
        ax.set_facecolor("#151b22")
        ax.tick_params(colors="#bbb", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#333")

    pal = {
        "K0_s55_real_8bp": ("#ff8a65", 2.4, "-"),
        "K1_s55_tier1_6bp": ("#ffb74d", 1.8, "--"),
        "K2_xs_ema7_2bp_mkr": ("#ce93d8", 1.8, "-"),
        "K4_cta_multi_6bp": ("#4fc3f7", 1.8, "-"),
        "K5_blend_s55_xs": ("#66bb6a", 2.4, "-"),
        "BM_kalshi_btc": ("#90a4ae", 1.2, "-."),
    }
    for k, (col, lw, ls) in pal.items():
        if k in curves:
            s = curves[k]
            axes[0, 0].plot(s.index, (s.values / eq0 - 1) * 100, label=k, color=col, lw=lw, ls=ls)
    axes[0, 0].axvline(pd.Timestamp("2026-10-01", tz="UTC"), color="#ef5350", ls="--", lw=1.0, label="Oct 1 split")
    axes[0, 0].axhline(0, color="#555", lw=0.8)
    axes[0, 0].set_ylabel("Return (%)", color="#ddd")
    axes[0, 0].set_title("100% Real Kalshi 6-Month Curves (Tier-0 Fees, Real OI/Funding)", color="#eee")
    axes[0, 0].legend(facecolor="#1a222c", labelcolor="#eee", fontsize=7.5, loc="best")

    # Panel 2: Legacy S55 $500 book on REAL Kalshi data at 12bp vs 4bp vs 2bp
    wlabels = ["train", "heldout", "outside", "full"]
    x = np.arange(len(wlabels))
    for off, fk, col, lbl in [(-0.25, "fee_12bp", "#ef5350", "Old 12bp"), (0.0, "fee_4bp", "#ffd54f", "Tier-0 4bp tkr"), (0.25, "fee_2bp", "#66bb6a", "Tier-0 2bp mkr")]:
        vals = [leg[fk][w]["net"] for w in wlabels]
        axes[0, 1].bar(x + off, vals, 0.24, color=col, label=lbl)
    axes[0, 1].axhline(0, color="#666", lw=0.8)
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(wlabels, color="#ddd")
    axes[0, 1].set_ylabel("Legacy S55 500-USD Book Net (USD)", color="#ddd")
    axes[0, 1].set_title("Frozen S55 on REAL Kalshi Data: Old 12bp vs Real Tier-0 Fees", color="#eee")
    axes[0, 1].legend(facecolor="#1a222c", labelcolor="#eee", fontsize=8)

    # Panel 3: Train vs OOS Sharpe scatter (Real Kalshi)
    for k, v in strat_results.items():
        is_bm = k.startswith("BM_")
        col = "#78909c" if is_bm else ("#ff8a65" if k.startswith("K0") else "#66bb6a")
        axes[1, 0].scatter(v["train"]["sharpe_ann"], v["oos"]["sharpe_ann"], c=col, s=55)
        axes[1, 0].annotate(k[:13], (v["train"]["sharpe_ann"], v["oos"]["sharpe_ann"]), xytext=(5, 4), textcoords="offset points", color="#ddd", fontsize=7.5)
    axes[1, 0].axhline(0, color="#555", lw=0.8)
    axes[1, 0].axvline(0, color="#555", lw=0.8)
    axes[1, 0].set_xlabel("Jun-Sep Sharpe (Real Kalshi)", color="#ddd")
    axes[1, 0].set_ylabel("Oct-Dec Sharpe (Real Kalshi)", color="#ddd")
    axes[1, 0].set_title("Regime Consistency on Real Kalshi Data (top-right = both positive)", color="#eee")

    # Panel 4: 83-Day Real Kalshi vs OKX Pure Local Vacuums (>=100bp / >=150bp)
    wtks = [t for t in w83["by_market"] if "vacuums" in w83["by_market"][t]]
    xw = np.arange(len(wtks))
    c100 = [w83["by_market"][t]["pure_local_excursions_ge_100bp"] for t in wtks]
    c150 = [w83["by_market"][t]["pure_local_excursions_ge_150bp"] for t in wtks]
    axes[1, 1].bar(xw - 0.18, c100, 0.36, color="#4fc3f7", label=">=100bp beyond OKX 1h")
    axes[1, 1].bar(xw + 0.18, c150, 0.36, color="#ffd54f", label=">=150bp beyond OKX 1h")
    axes[1, 1].set_xticks(xw)
    axes[1, 1].set_xticklabels([t.replace("KX", "").replace("PERP", "") for t in wtks], color="#ddd")
    axes[1, 1].set_ylabel("Hours over 83 Days (Sep 11 - Dec 2)", color="#ddd")
    axes[1, 1].set_title("83-Day Pure Local Kalshi Orderbook Vacuums vs OKX 1h", color="#eee")
    axes[1, 1].legend(facecolor="#1a222c", labelcolor="#eee", fontsize=8)

    fig.suptitle("100% Real Kalshi Production Lab — Tier-0 Fees, Real OI, Real Funding & 83-Day Vacuum Audit", color="#eee", fontsize=12)
    fig.tight_layout()
    fig.savefig(ROOT / "kalshi_real_lab.png", dpi=140, facecolor=fig.get_facecolor())
    fig.savefig("/opt/cursor/artifacts/s55_kalshi_real_lab.png", dpi=140, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
