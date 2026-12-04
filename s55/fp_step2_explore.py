#!/usr/bin/env python3
"""Step 2: First-Principles Raw OHLCV Empirical Exploration (STRICTLY TRAIN 60% ONLY).

Zero textbook indicators, zero validation/holdout access.
All forward targets are strictly executable open-to-open log returns:
    y_{t,h} = ln(open_{t+1+h} / open_{t+1})
requiring exact hourly continuity across the signal-to-execution boundary.
All t-statistics use time-series Newey-West HAC standard errors on the cross-sectional
mean at each timestamp t (preventing cross-asset correlation from inflating significance).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path("/workspace/perps/kalshi_real/candles_1h.parquet")
UNIV = [
    "KXBTCPERP", "KXETHPERP", "KXSOLPERP", "KXXRPPERP", "KXHYPEPERP",
    "KXLINKPERP", "KXSUIPERP", "KXLTCPERP", "KXKSHIBPERP", "KXBCHPERP", "KXDOGEPERP",
]


def load_splits():
    df = pd.read_parquet(DATA_PATH)[["ticker", "ts", "open", "high", "low", "close", "volume"]].copy()
    df = df[df["ticker"].isin(UNIV)].copy()
    t0 = df.groupby("ticker")["ts"].min().max()
    t1 = df.groupby("ticker")["ts"].max().min()
    df = df[(df["ts"] >= t0) & (df["ts"] <= t1)].sort_values(["ticker", "ts"]).reset_index(drop=True)
    uniq_ts = np.sort(df["ts"].unique())
    n_ts = len(uniq_ts)
    ts_val = int(uniq_ts[int(round(0.60 * n_ts))])
    ts_tst = int(uniq_ts[int(round(0.80 * n_ts))])
    return df, ts_val, ts_tst, uniq_ts


def nw_tstat(x: np.ndarray, lags: int = 12) -> tuple[float, float]:
    """Newey-West HAC mean and t-statistic for a 1D time series."""
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 20:
        return np.nan, np.nan
    mu = float(np.mean(x))
    xc = x - mu
    gamma0 = float(np.dot(xc, xc) / n)
    var = gamma0
    L = min(lags, n // 4)
    for k in range(1, L + 1):
        w = 1.0 - k / (L + 1.0)
        gk = float(np.dot(xc[k:], xc[:-k]) / n)
        var += 2.0 * w * gk
    se = math.sqrt(max(var, 1e-18) / n)
    return mu, mu / se


def pacf_yule_walker(x: np.ndarray, max_lag: int = 24) -> np.ndarray:
    x = x[np.isfinite(x)]
    xc = x - np.mean(x)
    n = len(xc)
    acf = np.array([np.dot(xc[:n - k], xc[k:]) / np.dot(xc, xc) for k in range(max_lag + 1)])
    pacf = np.zeros(max_lag + 1)
    pacf[0] = 1.0
    for k in range(1, max_lag + 1):
        R = np.array([[acf[abs(i - j)] for j in range(k)] for i in range(k)])
        r = acf[1:k + 1]
        try:
            phi = np.linalg.solve(R, r)
            pacf[k] = phi[-1]
        except np.linalg.LinAlgError:
            pacf[k] = np.nan
    return acf, pacf


def discrete_mi(x: np.ndarray, y: np.ndarray, bx: int = 5, by: int = 5) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 100:
        return np.nan
    qx = np.unique(np.quantile(x, np.linspace(0, 1, bx + 1)))
    qy = np.unique(np.quantile(y, np.linspace(0, 1, by + 1)))
    if len(qx) < 3 or len(qy) < 3:
        return 0.0
    ix = np.clip(np.digitize(x, qx[1:-1]), 0, len(qx) - 2)
    iy = np.clip(np.digitize(y, qy[1:-1]), 0, len(qy) - 2)
    nx, ny = len(qx) - 1, len(qy) - 1
    joint = np.zeros((nx, ny), dtype=float)
    np.add.at(joint, (ix, iy), 1.0)
    N = joint.sum()
    pxy = joint / N
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    nz = pxy > 0
    mi = float(np.sum(pxy[nz] * np.log(pxy[nz] / (px * py)[nz])))
    # Miller-Madow finite-sample bias correction
    k_nz = int(nz.sum())
    mm_bias = max(0.0, (k_nz - nx - ny + 1) / (2.0 * N))
    return max(0.0, mi - mm_bias)


def build_raw_features_train(df_tr: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for tk, g in df_tr.groupby("ticker", sort=True):
        g = g.sort_values("ts").reset_index(drop=True)
        ts = g["ts"].values
        o, h, l, c, v = g["open"].values, g["high"].values, g["low"].values, g["close"].values, g["volume"].values
        n = len(g)
        dt_prev = np.r_[np.nan, np.diff(ts)]
        cont1 = (dt_prev == 3600)

        # Raw 1-step returns & decomposition (strictly causal at bar t)
        r1 = np.full(n, np.nan)
        u1 = np.full(n, np.nan)
        b1 = np.log(c / o)
        r1[1:] = np.where(cont1[1:], np.log(c[1:] / c[:-1]), np.nan)
        u1[1:] = np.where(cont1[1:], np.log(o[1:] / c[:-1]), np.nan)

        # Multi-step raw log-price differences (pure difference operator ln(c_t / c_{t-k}))
        rk = {}
        for k in (2, 3, 6, 12, 24, 48, 72):
            arr = np.full(n, np.nan)
            if n > k:
                # Require exact timestamp difference k*3600 (allow up to 2 missing hours tolerance for long k)
                dtk = ts[k:] - ts[:-k]
                ok = (dtk >= k * 3600) & (dtk <= (k + 2) * 3600)
                arr[k:] = np.where(ok, np.log(c[k:] / c[:-k]), np.nan)
            rk[k] = arr

        # Pure intra-candle geometry
        rng = h - l
        rho = np.log(h / l)  # raw log-range
        pos_rng = rng > 0
        delta = np.where(pos_rng, (c - o) / np.where(pos_rng, rng, 1.0), 0.0)
        phi = np.where(pos_rng, (c - l) / np.where(pos_rng, rng, 1.0), 0.5)
        tau_up = np.where(pos_rng, (h - np.maximum(o, c)) / np.where(pos_rng, rng, 1.0), 0.0)
        tau_dn = np.where(pos_rng, (np.minimum(o, c) - l) / np.where(pos_rng, rng, 1.0), 0.0)
        asym = tau_dn - tau_up

        # Pure volume coordinates
        nu = np.log1p(v)
        dnu = np.full(n, np.nan)
        dnu[1:] = np.where(cont1[1:], nu[1:] - nu[:-1], np.nan)
        dnu6 = np.full(n, np.nan)
        if n > 6:
            dnu6[6:] = nu[6:] - nu[:-6]
        # Signed activity impulse
        psi = np.sign(b1) * dnu
        # Range-to-body ratio (log-range * signed delta = signed dispersion)
        srho = np.sign(b1) * rho
        # Acceleration (2nd difference of log-price: r_t - r_{t-1})
        acc = np.full(n, np.nan)
        acc[2:] = np.where(cont1[2:] & cont1[1:-1], r1[2:] - r1[1:-1], np.nan)

        # Executable forward open-to-open log returns: y_{t,h} = ln(open_{t+1+h} / open_{t+1})
        # Strictly requires open_{t+1} to be the next contiguous hour (ts[t+1] - ts[t] == 3600)
        dt_next = np.r_[np.diff(ts), np.nan]
        exec_ok = (dt_next == 3600)
        ys = {}
        for hh in (1, 2, 3, 6, 12, 24, 48):
            y = np.full(n, np.nan)
            if n > hh + 1:
                dt_h = ts[1 + hh:] - ts[1:-hh]
                ok = exec_ok[:-(hh + 1)] & (dt_h >= hh * 3600) & (dt_h <= (hh + 2) * 3600)
                y[:-(hh + 1)] = np.where(ok, np.log(o[1 + hh:] / o[1:-hh]), np.nan)
            ys[hh] = y

        out = pd.DataFrame({
            "ticker": tk, "ts": ts,
            "hour_utc": (ts // 3600) % 24,
            "dow_utc": ((ts // 86400) + 4) % 7,
            "r1": r1, "u1": u1, "b1": b1, "acc": acc,
            "r2": rk[2], "r3": rk[3], "r6": rk[6], "r12": rk[12], "r24": rk[24], "r48": rk[48], "r72": rk[72],
            "rho": rho, "srho": srho, "delta": delta, "phi": phi, "tau_up": tau_up, "tau_dn": tau_dn, "asym": asym,
            "nu": nu, "dnu": dnu, "dnu6": dnu6, "psi": psi,
            "y1": ys[1], "y2": ys[2], "y3": ys[3], "y6": ys[6], "y12": ys[12], "y24": ys[24], "y48": ys[48],
        })
        # Train-only empirical CDF quantile ranks for scale-dependent coordinates (rho, nu)
        out["rho_pct"] = out["rho"].rank(pct=True)
        out["nu_pct"] = out["nu"].rank(pct=True)
        parts.append(out)

    panel = pd.concat(parts, ignore_index=True)

    # Pure contemporaneous cross-sectional residuals (at identical timestamp t, zero future info)
    for col in ("r1", "b1", "r3", "r6", "r12", "r24", "r48", "r72", "rho", "delta", "asym", "dnu"):
        cs_mean = panel.groupby("ts")[col].transform("mean")
        panel[f"xs_{col}"] = panel[col] - cs_mean
    # Contemporaneous cross-sectional return dispersion
    panel["xs_disp"] = panel.groupby("ts")["r1"].transform("std")
    panel["mkt_r1"] = panel.groupby("ts")["r1"].transform("mean")
    panel["mkt_r6"] = panel.groupby("ts")["r6"].transform("mean")
    panel["mkt_r24"] = panel.groupby("ts")["r24"].transform("mean")
    panel["mkt_rho"] = panel.groupby("ts")["rho"].transform("mean")
    # Also cross-sectional residual forward returns (for diagnosing pure cross-sectional vs market alpha)
    for hh in (1, 3, 6, 12, 24, 48):
        panel[f"xs_y{hh}"] = panel[f"y{hh}"] - panel.groupby("ts")[f"y{hh}"].transform("mean")
    return panel


def main():
    df, ts_val, ts_tst, uniq_ts = load_splits()
    df_tr = df[df["ts"] < ts_val].copy()
    assert int(df_tr["ts"].max()) < ts_val < ts_tst, "LEAKAGE GUARD FAILED!"
    panel = build_raw_features_train(df_tr)

    print("=" * 88)
    print(f"STEP 2: RAW OHLCV EMPIRICAL DISCOVERY — TRAIN 60% ONLY")
    print(f"Window: {pd.Timestamp(int(df_tr.ts.min()), unit='s', tz='UTC')} -> {pd.Timestamp(int(df_tr.ts.max()), unit='s', tz='UTC')}")
    print(f"Rows: {len(panel):,} across {panel['ticker'].nunique()} series | {panel['ts'].nunique()} unique hours")
    print("=" * 88)

    # 1. Marginal Return Distribution
    r = panel["r1"].dropna().values
    y1 = panel["y1"].dropna().values
    u = panel["u1"].dropna().values
    b = panel["b1"].dropna().values
    skew = float(pd.Series(r).skew())
    kurt = float(pd.Series(r).kurt())  # excess kurtosis
    q99 = float(np.quantile(np.abs(r), 0.99))
    pos_tail = float(np.mean(r > q99))
    neg_tail = float(np.mean(r < -q99))
    print("\n--- 2.1 MARGINAL DISTRIBUTION OF RAW 1H LOG-RETURNS (TRAIN) ---")
    print(f"  r1 (close->close): mean={np.mean(r)*1e4:+.3f} bp, med={np.median(r)*1e4:+.3f} bp, std={np.std(r)*1e4:.2f} bp, skew={skew:+.3f}, ex_kurt={kurt:.2f}")
    print(f"  Tail |r|>q99 ({q99*1e4:.1f} bp): P(r>+q99)={pos_tail*100:.3f}% vs P(r<-q99)={neg_tail*100:.3f}% (ratio={pos_tail/max(neg_tail,1e-9):.2f})")
    print(f"  b1 (open->close) : mean={np.mean(b)*1e4:+.3f} bp, std={np.std(b)*1e4:.2f} bp")
    print(f"  u1 (gap c->next o): mean={np.mean(u)*1e4:+.3f} bp, std={np.std(u)*1e4:.2f} bp, frac(|u1|>1bp)={np.mean(np.abs(u)>1e-4)*100:.1f}%")
    print(f"  y1 (exec o+1->o+2): mean={np.mean(y1)*1e4:+.3f} bp, std={np.std(y1)*1e4:.2f} bp")
    # Per-series equal-weight market mean
    mkt = panel.groupby("ts")["r1"].mean().dropna()
    mu_m, t_m = nw_tstat(mkt.values, lags=24)
    print(f"  Equal-weight 11-series market drift (Train): {mu_m*1e4:+.3f} bp/hr (NW t={t_m:+.2f}), ann_vol={mkt.std()*math.sqrt(8760)*100:.1f}%")

    # 2. Serial Dependence (ACF / PACF)
    print("\n--- 2.2 SERIAL DEPENDENCE: ACF & PACF (MARKET MEAN, POOLED RAW, AND XS RESIDUALS) ---")
    for name, s_fn in [
        ("Market r1", lambda p: p.groupby("ts")["r1"].mean().dropna().values),
        ("Market |r1|", lambda p: p.groupby("ts")["r1"].apply(lambda z: z.abs().mean()).dropna().values),
        ("Market rho (ln H/L)", lambda p: p.groupby("ts")["rho"].mean().dropna().values),
        ("Market dnu (d ln V)", lambda p: p.groupby("ts")["dnu"].mean().dropna().values),
    ]:
        arr = s_fn(panel)
        acf, pacf = pacf_yule_walker(arr, 24)
        se = 1.0 / math.sqrt(len(arr))
        lags_show = [1, 2, 3, 4, 6, 8, 12, 24]
        s_acf = " ".join(f"L{k}:{acf[k]:+.3f}" for k in lags_show)
        s_pacf = " ".join(f"L{k}:{pacf[k]:+.3f}" for k in lags_show)
        print(f"  {name:20s} (SE={se:.3f}) ACF : {s_acf}")
        print(f"  {'':20s} {'':11s} PACF: {s_pacf}")

    # Average within-series ACF of raw r1 and xs_r1
    for col in ("r1", "xs_r1", "rho", "dnu"):
        acfs = []
        for tk, g in panel.groupby("ticker"):
            arr = g[col].dropna().values
            a, _ = pacf_yule_walker(arr, 24)
            acfs.append(a)
        m_acf = np.nanmean(acfs, axis=0)
        lags_show = [1, 2, 3, 4, 6, 8, 12, 24]
        print(f"  Avg-per-series {col:6s} ACF : " + " ".join(f"L{k}:{m_acf[k]:+.3f}" for k in lags_show))

    # 3. Predictive Scan: Every Raw Feature vs Executable Forward Returns y_{t,h} (NW Time-Clustered t-stats!)
    print("\n--- 2.3 LINEAR & RANK PREDICTABILITY VS EXECUTABLE y_{t,h} = ln(o_{t+1+h}/o_{t+1}) ---")
    print("  (Fama-MacBeth / Time-Clustered Newey-West t-stat on per-timestamp cross-sectional cov or market series)")
    feats = [
        "r1", "u1", "b1", "acc", "r2", "r3", "r6", "r12", "r24", "r48", "r72",
        "rho", "srho", "delta", "phi", "tau_up", "tau_dn", "asym",
        "nu_pct", "dnu", "dnu6", "psi",
        "xs_r1", "xs_b1", "xs_r3", "xs_r6", "xs_r12", "xs_r24", "xs_r48", "xs_r72",
        "xs_rho", "xs_delta", "xs_asym", "xs_dnu",
        "mkt_r1", "mkt_r6", "mkt_r24", "mkt_rho", "xs_disp",
    ]
    print(f"  {'Feature':11s} | {'y1 NW-t (bp)':>15s} | {'y3 NW-t (bp)':>15s} | {'y6 NW-t (bp)':>15s} | {'y12 NW-t (bp)':>15s} | {'y24 NW-t (bp)':>15s} | {'y48 NW-t (bp)':>15s}")
    scan_rows = []
    for f in feats:
        is_mkt = f.startswith("mkt_") or f == "xs_disp"
        cells = []
        row_info = {"feature": f}
        for hh in (1, 3, 6, 12, 24, 48):
            ycol = f"y{hh}"
            sub = panel[["ts", f, ycol]].dropna()
            if is_mkt:
                # Pure time-series test: standardize f on Train, compute f_z * y_mkt per timestamp
                g = sub.groupby("ts")[[f, ycol]].mean()
                fz = (g[f] - g[f].mean()) / (g[f].std() + 1e-12)
                prod = (fz * g[ycol]).values
                mu, tt = nw_tstat(prod, lags=max(6, hh))
            else:
                # For xs_* features, compute per-timestamp cross-sectional L/S factor return;
                # for raw per-asset features, compute per-timestamp average of (z_raw * y)
                if f.startswith("xs_"):
                    def cs_ret(gr):
                        x = gr[f].values
                        y = gr[ycol].values
                        s = np.std(x)
                        if len(x) < 5 or s < 1e-12:
                            return np.nan
                        w = (x - np.mean(x)) / (np.sum(np.abs(x - np.mean(x))) + 1e-12) * 2.0  # 1x gross (1 long, 1 short -> 2 sum|w|? No: sum|w|=1 -> 1.0x gross!)
                        w = (x - np.mean(x)) / (np.sum(np.abs(x - np.mean(x))) + 1e-12)
                        return float(np.dot(w, y))
                    ser = sub.groupby("ts").apply(cs_ret, include_groups=False).dropna().values
                    mu, tt = nw_tstat(ser, lags=max(6, hh))
                else:
                    # Global standardized sign/value * forward return averaged at each timestamp
                    s_std = sub[f].std() + 1e-12
                    s_mu = sub[f].mean()
                    sub = sub.assign(val=((sub[f] - s_mu) / s_std) * sub[ycol])
                    ser = sub.groupby("ts")["val"].mean().dropna().values
                    mu, tt = nw_tstat(ser, lags=max(6, hh))
            cells.append(f"{tt:+5.2f} ({mu*1e4:+5.1f})")
            row_info[f"t_y{hh}"] = round(float(tt), 3)
            row_info[f"bp_y{hh}"] = round(float(mu * 1e4), 3)
        scan_rows.append(row_info)
        # Print only strong signals or all features cleanly
        print(f"  {f:11s} | " + " | ".join(f"{c:>15s}" for c in cells))

    # 4. Non-Linear Mutual Information (with Miller-Madow bias correction + 200-block-perm p-value)
    print("\n--- 2.4 MUTUAL INFORMATION I(X_t ; y_{t,h}) (BITS, BIAS-CORRECTED, BLOCK-PERM NULL) ---")
    rng = np.random.default_rng(7)
    mi_feats = ["r1", "u1", "b1", "r6", "r24", "rho", "delta", "asym", "dnu", "xs_r1", "xs_r6", "xs_r24", "xs_r48", "xs_delta", "mkt_rho", "xs_disp"]
    # Build timestamp-indexed arrays for block permutation across time (preserves cross-sectional correlation!)
    uniq_tr = np.sort(panel["ts"].unique())
    n_tr = len(uniq_tr)
    blk = 24
    print(f"  {'Feature':11s} | {'MI(y1) [p]':>16s} | {'MI(y6) [p]':>16s} | {'MI(y24) [p]':>16s}")
    for f in mi_feats:
        cells = []
        for hh in (1, 6, 24):
            ycol = f"xs_y{hh}" if f.startswith("xs_") and f != "xs_disp" else f"y{hh}"
            sub = panel[["ts", f, ycol]].dropna()
            obs = discrete_mi(sub[f].values, sub[ycol].values, 5, 5)
            # Block permutation of timestamp map for ycol
            # Pivot to (T, N) to permute time blocks cleanly
            px = sub.pivot(index="ts", columns="ticker", values=f) if "ticker" in sub.columns else None
            # Faster: attach ticker
            sub2 = panel[["ts", "ticker", f, ycol]].dropna()
            px = sub2.pivot(index="ts", columns="ticker", values=f).values
            py = sub2.pivot(index="ts", columns="ticker", values=ycol).values
            T = px.shape[0]
            nb = (T + blk - 1) // blk
            null_mis = []
            for _ in range(100):
                order = rng.permutation(nb)
                idx = np.concatenate([np.arange(o * blk, min((o + 1) * blk, T)) for o in order])[:T]
                null_mis.append(discrete_mi(px.ravel(), py[idx].ravel(), 5, 5))
            pval = float((np.sum(np.array(null_mis) >= obs) + 1) / (len(null_mis) + 1))
            cells.append(f"{obs*1e4:5.2f}e-4 [p={pval:.2f}]")
        print(f"  {f:11s} | " + " | ".join(f"{c:>16s}" for c in cells))

    # 5. Clock-Hour (mod 24) & Day-of-Week (mod 7) Stationarity Check
    print("\n--- 2.5 PERIODICITY CHECK: MEAN EXECUTABLE y1 BY UTC HOUR (MOD 24) ---")
    hr_tab = []
    for h_u in range(24):
        ser = panel[panel["hour_utc"] == h_u].groupby("ts")["y1"].mean().dropna().values
        mu, tt = nw_tstat(ser, lags=4)
        hr_tab.append((h_u, mu * 1e4, tt, len(ser)))
    # ANOVA F-stat across 24 hours on market y1
    mkt_h = panel.groupby(["ts", "hour_utc"])["y1"].mean().reset_index().dropna()
    g_means = mkt_h.groupby("hour_utc")["y1"].mean()
    g_cnts = mkt_h.groupby("hour_utc")["y1"].count()
    grand = mkt_h["y1"].mean()
    ssb = float(np.sum(g_cnts * (g_means - grand) ** 2))
    ssw = float(np.sum((mkt_h["y1"] - mkt_h["hour_utc"].map(g_means)) ** 2))
    f_stat = (ssb / 23.0) / (ssw / (len(mkt_h) - 24.0))
    print(f"  24-hour ANOVA F-stat = {f_stat:.3f} (df=23,{len(mkt_h)-24}; critical F_0.05 ≈ 1.53)")
    top_hrs = sorted(hr_tab, key=lambda x: -abs(x[2]))[:6]
    print("  Top 6 hours by |NW-t|: " + ", ".join(f"H{h:02d}:{mu:+.1f}bp(t={t:+.2f})" for h, mu, t, _ in top_hrs))

    # 6. Empirical Quintile Conditional Expectations for Top Candidate Raw Coordinates
    print("\n--- 2.6 EMPIRICAL QUINTILE CONDITIONAL EXPECTATIONS E[y_{t,h} | Q_m] (TRAIN) ---")
    for f, ycol in [("xs_r1", "y1"), ("xs_r3", "y3"), ("xs_r6", "y6"), ("xs_r24", "y24"), ("xs_r48", "y24"), ("xs_r72", "y24"), ("r1", "y1"), ("r24", "y24"), ("delta", "y6"), ("rho", "y24"), ("xs_delta", "y6"), ("asym", "y6")]:
        sub = panel[["ts", f, ycol]].dropna().copy()
        if f.startswith("xs_"):
            # Cross-sectional quintile at each timestamp t
            sub["q"] = sub.groupby("ts")[f].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False) if len(s) >= 5 else np.nan)
        else:
            edges = np.quantile(sub[f].values, [0, 0.2, 0.4, 0.6, 0.8, 1.0])
            sub["q"] = np.clip(np.digitize(sub[f].values, edges[1:-1]), 0, 4)
        sub = sub.dropna(subset=["q"])
        q_means = []
        for q in range(5):
            ser = sub[sub["q"] == q].groupby("ts")[ycol].mean().dropna().values
            mu, _ = nw_tstat(ser, lags=12)
            q_means.append(mu * 1e4)
        # Q5 - Q1 spread with NW t-stat
        piv = sub.groupby(["ts", "q"])[ycol].mean().unstack()
        spread = (piv[4] - piv[0]).dropna().values if (4 in piv.columns and 0 in piv.columns) else np.array([])
        sp_mu, sp_t = nw_tstat(spread, lags=24)
        print(f"  {f:10s} -> {ycol:3s} | Q1..Q5 (bp): " + " ".join(f"{v:+5.1f}" for v in q_means) + f" | Q5-Q1={sp_mu*1e4:+6.1f}bp (NW t={sp_t:+.2f})")

    # 7. Markov State Transition Matrix on Pure Discretized Bar Geometry
    print("\n--- 2.7 MARKOV STATE TRANSITIONS: 4-STATE BAR STATE (SIGN(b1) x HIGH/LOW RANGE rho) ---")
    rho_med = panel.groupby("ticker")["rho"].transform("median")
    panel["st4"] = np.where(panel["b1"] >= 0, 2, 0) + np.where(panel["rho"] >= rho_med, 1, 0)
    # 0: neg+low_rho, 1: neg+high_rho, 2: pos+low_rho, 3: pos+high_rho
    labels4 = {0: "Neg/LowRng", 1: "Neg/HiRng ", 2: "Pos/LowRng", 3: "Pos/HiRng "}
    panel["st4_next"] = panel.groupby("ticker")["st4"].shift(-1)
    tm = pd.crosstab(panel["st4"], panel["st4_next"], normalize="index")
    print("  Transition Matrix P(S_{t+1} | S_t):")
    for s in range(4):
        probs = " ".join(f"{tm.loc[s, j]:.3f}" for j in range(4))
        ser1 = panel[panel["st4"] == s].groupby("ts")["y1"].mean().dropna().values
        ser6 = panel[panel["st4"] == s].groupby("ts")["y6"].mean().dropna().values
        ser24 = panel[panel["st4"] == s].groupby("ts")["y24"].mean().dropna().values
        m1, t1 = nw_tstat(ser1, 6)
        m6, t6 = nw_tstat(ser6, 12)
        m24, t24 = nw_tstat(ser24, 24)
        print(f"    {s} ({labels4[s]}): [{probs}] | E[y1]={m1*1e4:+5.1f}({t1:+.2f}) E[y6]={m6*1e4:+5.1f}({t6:+.2f}) E[y24]={m24*1e4:+5.1f}({t24:+.2f})")

    # 8. Regime Interaction Check: Does XS/TS Predictability Depend on Local Range (rho) or Volume State (nu/dnu) or Dispersion?
    print("\n--- 2.8 REGIME INTERACTION CHECK (LOW vs HIGH DISPERSION / RANGE / VOLUME) ---")
    disp_med = float(panel.groupby("ts")["xs_disp"].first().median())
    mrho_med = float(panel.groupby("ts")["mkt_rho"].first().median())
    for feat, hh in [("xs_r1", 1), ("xs_r6", 6), ("xs_r24", 24), ("xs_r48", 24), ("xs_r72", 24), ("xs_delta", 6)]:
        ycol = f"y{hh}"
        sub = panel[["ts", feat, ycol, "xs_disp", "mkt_rho"]].dropna()
        def cs_ret(gr):
            x, y = gr[feat].values, gr[ycol].values
            if len(x) < 5 or np.std(x) < 1e-12:
                return np.nan
            w = (x - np.mean(x)) / (np.sum(np.abs(x - np.mean(x))) + 1e-12)
            return float(np.dot(w, y))
        ser = sub.groupby("ts").apply(cs_ret, include_groups=False).dropna()
        disp_ts = panel.groupby("ts")["xs_disp"].first().reindex(ser.index)
        rho_ts = panel.groupby("ts")["mkt_rho"].first().reindex(ser.index)
        lo_d, tl_d = nw_tstat(ser[disp_ts <= disp_med].values, max(6, hh))
        hi_d, th_d = nw_tstat(ser[disp_ts > disp_med].values, max(6, hh))
        lo_r, tl_r = nw_tstat(ser[rho_ts <= mrho_med].values, max(6, hh))
        hi_r, th_r = nw_tstat(ser[rho_ts > mrho_med].values, max(6, hh))
        print(f"  {feat:10s}->y{hh:<2d} | LowDisp:{lo_d*1e4:+5.1f}({tl_d:+.2f}) HiDisp:{hi_d*1e4:+5.1f}({th_d:+.2f}) | LowMktRho:{lo_r*1e4:+5.1f}({tl_r:+.2f}) HiMktRho:{hi_r*1e4:+5.1f}({th_r:+.2f})")

    out_json = Path("/workspace/s55/fp_step2_results.json")
    out_json.write_text(json.dumps({"ts_val": ts_val, "ts_tst": ts_tst, "scan": scan_rows}, indent=2))
    print(f"\nSaved Step 2 summary to {out_json}")


if __name__ == "__main__":
    main()
