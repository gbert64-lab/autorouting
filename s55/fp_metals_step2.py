#!/usr/bin/env python3
"""Step 2 (Kalshi Real Precious Metals): First-Principles Raw OHLCV Exploration (STRICTLY TRAIN 60% ONLY).

Series: KXGOLDPERP, KXSILVERPERP (pure (o, h, l, c, v) tuples only).
Zero textbook indicators, zero validation/holdout access.
"""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pandas as pd

from fp_step2_explore import nw_tstat, pacf_yule_walker, discrete_mi
from fp_step2b_deep import binary_mi

DATA_PATH = Path("/workspace/perps/kalshi_real/candles_1h.parquet")
METALS = ["KXGOLDPERP", "KXSILVERPERP"]


def load_metals_splits():
    df = pd.read_parquet(DATA_PATH)[["ticker", "ts", "open", "high", "low", "close", "volume"]].copy()
    df = df[df["ticker"].isin(METALS)].copy()
    t0 = df.groupby("ticker")["ts"].min().max()
    t1 = df.groupby("ticker")["ts"].max().min()
    df = df[(df["ts"] >= t0) & (df["ts"] <= t1)].sort_values(["ticker", "ts"]).reset_index(drop=True)
    uts = np.sort(df["ts"].unique())
    n = len(uts)
    ts_val = int(uts[int(round(0.60 * n))])
    ts_tst = int(uts[int(round(0.80 * n))])
    return df, ts_val, ts_tst, uts


def build_metals_train_panel(df_tr: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for tk, g in df_tr.groupby("ticker", sort=True):
        g = g.sort_values("ts").reset_index(drop=True)
        ts = g["ts"].values
        o, h, l, c, v = g["open"].values, g["high"].values, g["low"].values, g["close"].values, g["volume"].values
        n = len(g)
        cont1 = np.r_[False, np.diff(ts) == 3600]
        r1 = np.full(n, np.nan)
        u1 = np.full(n, np.nan)
        b1 = np.log(c / o)
        r1[1:] = np.where(cont1[1:], np.log(c[1:] / c[:-1]), np.nan)
        u1[1:] = np.where(cont1[1:], np.log(o[1:] / c[:-1]), np.nan)

        rk = {}
        for k in (2, 3, 6, 12, 24, 48):
            arr = np.full(n, np.nan)
            if n > k:
                dtk = ts[k:] - ts[:-k]
                ok = (dtk >= k * 3600) & (dtk <= (k + 2) * 3600)
                arr[k:] = np.where(ok, np.log(c[k:] / c[:-k]), np.nan)
            rk[k] = arr

        rng = h - l
        rho = np.log(h / l)
        pos = rng > 0
        delta = np.where(pos, (c - o) / np.where(pos, rng, 1.0), 0.0)
        phi = np.where(pos, (c - l) / np.where(pos, rng, 1.0), 0.5)
        tau_up = np.where(pos, (h - np.maximum(o, c)) / np.where(pos, rng, 1.0), 0.0)
        tau_dn = np.where(pos, (np.minimum(o, c) - l) / np.where(pos, rng, 1.0), 0.0)
        asym = tau_dn - tau_up
        nu = np.log1p(v)
        dnu = np.full(n, np.nan)
        dnu[1:] = np.where(cont1[1:], nu[1:] - nu[:-1], np.nan)
        psi = np.sign(b1) * dnu
        srho = np.sign(b1) * rho
        acc = np.full(n, np.nan)
        acc[2:] = np.where(cont1[2:] & cont1[1:-1], r1[2:] - r1[1:-1], np.nan)

        exec_ok = np.r_[np.diff(ts) == 3600, False]
        ys = {}
        for hh in (1, 3, 6, 12, 24):
            y = np.full(n, np.nan)
            if n > hh + 1:
                dt_h = ts[1 + hh:] - ts[1:-hh]
                ok = exec_ok[:-(hh + 1)] & (dt_h >= hh * 3600) & (dt_h <= (hh + 2) * 3600)
                y[:-(hh + 1)] = np.where(ok, np.log(o[1 + hh:] / o[1:-hh]), np.nan)
            ys[hh] = y

        parts.append(pd.DataFrame({
            "ticker": tk, "ts": ts, "hour_utc": (ts // 3600) % 24,
            "r1": r1, "u1": u1, "b1": b1, "acc": acc,
            "r2": rk[2], "r3": rk[3], "r6": rk[6], "r12": rk[12], "r24": rk[24], "r48": rk[48],
            "rho": rho, "srho": srho, "delta": delta, "phi": phi, "tau_up": tau_up, "tau_dn": tau_dn, "asym": asym,
            "nu": nu, "dnu": dnu, "psi": psi,
            "y1": ys[1], "y3": ys[3], "y6": ys[6], "y12": ys[12], "y24": ys[24],
        }))

    p = pd.concat(parts, ignore_index=True)
    # Pair spread coordinates (Gold - Silver relative return & dispersion)
    for col in ("r1", "r6", "r12", "r24", "phi", "rho"):
        p[f"rel_{col}"] = p[col] - p.groupby("ts")[col].transform("mean")
    for hh in (1, 3, 6, 12, 24):
        p[f"dy{hh}"] = p[f"y{hh}"] - p[f"y{hh}"].mean()
    return p


def main():
    df, ts_val, ts_tst, _ = load_metals_splits()
    df_tr = df[df["ts"] < ts_val].copy()
    assert int(df_tr["ts"].max()) < ts_val < ts_tst
    p = build_metals_train_panel(df_tr)

    print("=" * 94)
    print("STEP 2: KALSHI METALS (GOLD + SILVER) RAW OHLCV DISCOVERY — TRAIN 60% ONLY")
    print(f"Window: {pd.Timestamp(int(df_tr.ts.min()), unit='s', tz='UTC')} -> {pd.Timestamp(int(df_tr.ts.max()), unit='s', tz='UTC')} ({len(p)} rows)")
    print("=" * 94)

    # 1. Marginal distributions per series
    print("\n--- 2.1 MARGINAL DISTRIBUTIONS (TRAIN) ---")
    for tk, g in p.groupby("ticker"):
        r = g["r1"].dropna().values
        u = g["u1"].dropna().values
        y1 = g["y1"].dropna().values
        q99 = float(np.quantile(np.abs(r), 0.99))
        print(f"  {tk:13s}: r1 mean={np.mean(r)*1e4:+.2f}bp, std={np.std(r)*1e4:.1f}bp, skew={pd.Series(r).skew():+.2f}, ex_kurt={pd.Series(r).kurt():.1f} | u1 std={np.std(u)*1e4:.1f}bp | P(>+q99)/P(<-q99)={np.mean(r>q99)/max(np.mean(r<-q99),1e-9):.2f}")
    mkt = p.groupby("ts")["r1"].mean().dropna()
    mu_m, t_m = nw_tstat(mkt.values, 24)
    print(f"  EW Metals drift (Train): {mu_m*1e4:+.3f} bp/hr (NW t={t_m:+.2f}), ann_vol={mkt.std()*math.sqrt(8760)*100:.1f}%")

    # Boundary bounce check
    p["u_next"] = p.groupby("ticker")["u1"].shift(-1)
    su = p[["r1", "u_next", "y1"]].dropna()
    print(f"  Boundary bounce: Corr(r_t, u_{{t+1}}) = {np.corrcoef(su['r1'], su['u_next'])[0,1]:+.4f} vs executable Corr(r_t, y_{{t,1}}) = {np.corrcoef(su['r1'], su['y1'])[0,1]:+.4f}")

    # 2. Serial dependence (ACF / PACF)
    print("\n--- 2.2 SERIAL DEPENDENCE: ACF / PACF (TRAIN) ---")
    for name, s_fn in [
        ("Metals mean r1", lambda x: x.groupby("ts")["r1"].mean().dropna().values),
        ("Metals mean |r1|", lambda x: x.groupby("ts")["r1"].apply(lambda z: z.abs().mean()).dropna().values),
        ("Metals mean rho", lambda x: x.groupby("ts")["rho"].mean().dropna().values),
        ("Metals mean dnu", lambda x: x.groupby("ts")["dnu"].mean().dropna().values),
        ("Gold-Silver rel_r1", lambda x: x[x["ticker"] == "KXGOLDPERP"]["rel_r1"].dropna().values),
    ]:
        arr = s_fn(p)
        acf, pacf = pacf_yule_walker(arr, 24)
        se = 1.0 / math.sqrt(len(arr))
        ls = [1, 2, 3, 4, 6, 8, 12, 24]
        print(f"  {name:18s} (SE={se:.3f}) ACF : " + " ".join(f"L{k}:{acf[k]:+.3f}" for k in ls))
        print(f"  {'':18s} {'':11s} PACF: " + " ".join(f"L{k}:{pacf[k]:+.3f}" for k in ls))

    # 3. Predictability Scan vs Executable Open-to-Open Returns y_{t,h} (NW Time-Clustered t-stats!)
    print("\n--- 2.3 LINEAR PREDICTABILITY VS EXECUTABLE y_{t,h} = ln(o_{t+1+h}/o_{t+1}) (NW t-stat, bp) ---")
    feats = [
        "r1", "u1", "b1", "acc", "r2", "r3", "r6", "r12", "r24", "r48",
        "rho", "srho", "delta", "phi", "tau_up", "tau_dn", "asym", "dnu", "psi",
        "rel_r1", "rel_r6", "rel_r12", "rel_r24", "rel_phi", "rel_rho",
    ]
    print(f"  {'Feature':10s} | {'y1 NW-t(bp)':>13s} | {'y3 NW-t(bp)':>13s} | {'y6 NW-t(bp)':>13s} | {'y12 NW-t(bp)':>13s} | {'y24 NW-t(bp)':>13s} | {'DirMI1 / MagMI1':>16s}")
    for f in feats:
        cells = []
        is_rel = f.startswith("rel_")
        for hh in (1, 3, 6, 12, 24):
            ycol = f"y{hh}"
            sub = p[["ts", "ticker", f, ycol]].dropna()
            if is_rel:
                # Long positive rel, short negative rel (pure Gold-Silver spread!)
                sub = sub.assign(val=np.sign(sub[f]) * sub[ycol])
                ser = sub.groupby("ts")["val"].mean().dropna().values
            else:
                z = (sub[f] - sub[f].mean()) / (sub[f].std() + 1e-12)
                sub = sub.assign(val=z * sub[ycol])
                ser = sub.groupby("ts")["val"].mean().dropna().values
            mu, tt = nw_tstat(ser, lags=max(6, hh))
            cells.append(f"{tt:+5.2f}({mu*1e4:+5.1f})")
        s1 = p[[f, "y1"]].dropna()
        dmi = binary_mi(s1[f].values, (s1["y1"].values > 0).astype(int), 5) * 1e4
        mmi = discrete_mi(s1[f].values, np.abs(s1["y1"].values), 5, 5) * 1e4
        print(f"  {f:10s} | " + " | ".join(f"{c:>13s}" for c in cells) + f" | {dmi:6.1f} / {mmi:6.1f}")

    # 4. Clock-hour periodicity check (ANOVA mod 24)
    mkt_h = p.groupby(["ts", "hour_utc"])["y1"].mean().reset_index().dropna()
    gm = mkt_h.groupby("hour_utc")["y1"].mean()
    gc = mkt_h.groupby("hour_utc")["y1"].count()
    grand = mkt_h["y1"].mean()
    f_stat = (float(np.sum(gc * (gm - grand) ** 2)) / 23.0) / (float(np.sum((mkt_h["y1"] - mkt_h["hour_utc"].map(gm)) ** 2)) / (len(mkt_h) - 24.0))
    print(f"\n--- 2.4 CLOCK-HOUR PERIODICITY (MOD 24): ANOVA F = {f_stat:.3f} (crit F_0.05 ≈ 1.53) ---")

    # 5. Markov 4-State Transition Matrix & Two-Sided Extremes (Gold vs Silver agreement check!)
    print("\n--- 2.5 MARKOV 4-STATE (SIGN(b1) x HIGH/LOW RANGE rho) ---")
    rmed = p.groupby("ticker")["rho"].transform("median")
    p["st4"] = np.where(p["b1"] >= 0, 2, 0) + np.where(p["rho"] >= rmed, 1, 0)
    p["st4_next"] = p.groupby("ticker")["st4"].shift(-1)
    tm = pd.crosstab(p["st4"], p["st4_next"], normalize="index")
    lbls = {0: "Neg/LoRng", 1: "Neg/HiRng", 2: "Pos/LoRng", 3: "Pos/HiRng"}
    for s in range(4):
        pr = " ".join(f"{tm.loc[s, j]:.3f}" for j in range(4))
        m1, t1 = nw_tstat(p[p["st4"] == s].groupby("ts")["y1"].mean().dropna().values, 6)
        m6, t6 = nw_tstat(p[p["st4"] == s].groupby("ts")["y6"].mean().dropna().values, 12)
        m24, t24 = nw_tstat(p[p["st4"] == s].groupby("ts")["y24"].mean().dropna().values, 24)
        print(f"  {s} ({lbls[s]}): [{pr}] | E[y1]={m1*1e4:+5.1f}({t1:+.2f}) E[y6]={m6*1e4:+5.1f}({t6:+.2f}) E[y24]={m24*1e4:+5.1f}({t24:+.2f})")

    # 6. Check Two-Sided Extremes & Gold-vs-Silver Agreement for Top Features (Train ONLY!)
    print("\n--- 2.6 TWO-SIDED TAILS (P15 / P85) & GOLD vs SILVER SIGN AGREEMENT (TRAIN) ---")
    for f, hh in [("r1", 1), ("b1", 1), ("phi", 1), ("phi", 3), ("phi", 6), ("delta", 1), ("r6", 6), ("r12", 12), ("r24", 24), ("rel_r1", 1), ("rel_r6", 6), ("rel_r12", 12), ("rel_r24", 24), ("psi", 1), ("tau_up", 6)]:
        ycol, dycol = f"y{hh}", f"dy{hh}"
        sub = p[["ts", "ticker", f, ycol, dycol]].dropna()
        lo, hi = np.quantile(sub[f], [0.15, 0.85])
        s_lo = sub[sub[f] <= lo].groupby("ts")[ycol].mean()
        s_hi = sub[sub[f] >= hi].groupby("ts")[ycol].mean()
        d_lo = sub[sub[f] <= lo].groupby("ts")[dycol].mean()
        d_hi = sub[sub[f] >= hi].groupby("ts")[dycol].mean()
        ml, _ = nw_tstat(s_lo.values, max(6, hh))
        mh, _ = nw_tstat(s_hi.values, max(6, hh))
        dl, tl = nw_tstat(d_lo.values, max(6, hh))
        dh, th = nw_tstat(d_hi.values, max(6, hh))
        comb = pd.concat([s_hi.rename("h"), (-s_lo).rename("l")], axis=1).mean(axis=1).dropna().values
        cm, ct = nw_tstat(comb, max(6, hh))
        # Per-series corr
        cs = []
        for tk in METALS:
            gt = sub[sub["ticker"] == tk]
            cs.append(float(np.corrcoef(gt[f], gt[ycol])[0, 1]))
        if abs(ct) >= 1.5 or abs(tl) >= 1.8 or abs(th) >= 1.8:
            print(f"  {f+'->y'+str(hh):12s} | Lo15:{ml*1e4:+6.1f}(dA{dl*1e4:+5.1f},t={tl:+.2f}) | Hi15:{mh*1e4:+6.1f}(dA{dh*1e4:+5.1f},t={th:+.2f}) | Symm H-L:{cm*1e4:+6.1f}bp(t={ct:+.2f}) | Gold/Silv corr: {cs[0]:+.3f}/{cs[1]:+.3f}")


if __name__ == "__main__":
    main()
