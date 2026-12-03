#!/usr/bin/env python3
"""Step 2b: Deep Train-Only Diagnostic Decomposition (STRICTLY TRAIN 60% ONLY).

Tests:
1. Mutual Information decomposition: Directional MI I(X; 1[y>0]) vs Magnitude MI I(X; |y|).
2. Roll-bounce check on boundary jump u1 = ln(o_t / c_{t-1}).
3. Two-sided & drift-adjusted extreme tail expectations E[y_{t,h} | X_t in tail] vs 14bp RT hurdle.
4. Conditional distribution of y_{t,h} across (r_k, rho, dnu, phi, xs_r_k) interaction cells.
5. Per-series consistency check (does a signal appear across >=8/11 series or just 1 outlier?).
"""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pandas as pd

from fp_step2_explore import load_splits, build_raw_features_train, nw_tstat, discrete_mi


def binary_mi(x: np.ndarray, y_bin: np.ndarray, bx: int = 5) -> float:
    ok = np.isfinite(x) & np.isfinite(y_bin)
    x, y = x[ok], y_bin[ok].astype(int)
    if len(x) < 100:
        return np.nan
    qx = np.unique(np.quantile(x, np.linspace(0, 1, bx + 1)))
    if len(qx) < 3:
        return 0.0
    ix = np.clip(np.digitize(x, qx[1:-1]), 0, len(qx) - 2)
    nx = len(qx) - 1
    joint = np.zeros((nx, 2), dtype=float)
    np.add.at(joint, (ix, y), 1.0)
    N = joint.sum()
    pxy = joint / N
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    nz = pxy > 0
    mi = float(np.sum(pxy[nz] * np.log(pxy[nz] / (px * py)[nz])))
    k_nz = int(nz.sum())
    mm_bias = max(0.0, (k_nz - nx - 2 + 1) / (2.0 * N))
    return max(0.0, mi - mm_bias)


def main():
    df, ts_val, ts_tst, _ = load_splits()
    df_tr = df[df["ts"] < ts_val].copy()
    assert int(df_tr["ts"].max()) < ts_val < ts_tst
    p = build_raw_features_train(df_tr)

    # Demeaned forward returns (remove Train unconditional drift so we see pure timing/selection edge!)
    for hh in (1, 3, 6, 12, 24, 48):
        p[f"dy{hh}"] = p[f"y{hh}"] - p[f"y{hh}"].mean()

    print("=" * 88)
    print("STEP 2B: DEEP DIAGNOSTICS (STRICTLY TRAIN 60% ONLY)")
    print("=" * 88)

    # 1. Decompose MI into Directional vs Magnitude
    print("\n--- 2B.1 MUTUAL INFORMATION DECOMPOSITION: DIRECTION I(X; 1[y>0]) vs SCALE I(X; |y|) ---")
    print(f"  {'Feature':10s} | {'Dir MI y1':>10s} {'Mag MI y1':>10s} | {'Dir MI y6':>10s} {'Mag MI y6':>10s} | {'Dir MI y24':>10s} {'Mag MI y24':>10s}")
    for f in ("r1", "r6", "r12", "r24", "rho", "phi", "tau_up", "dnu", "xs_r1", "xs_r12", "xs_r24", "mkt_rho", "xs_disp"):
        vals = []
        for hh in (1, 6, 24):
            ycol = f"xs_y{hh}" if f.startswith("xs_") and f != "xs_disp" else f"y{hh}"
            sub = p[[f, ycol]].dropna()
            x, y = sub[f].values, sub[ycol].values
            mi_d = binary_mi(x, (y > 0).astype(int), 5) * 1e4
            mi_m = discrete_mi(x, np.abs(y), 5, 5) * 1e4
            vals.extend([mi_d, mi_m])
        print(f"  {f:10s} | {vals[0]:9.2f}  {vals[1]:9.2f}  | {vals[2]:9.2f}  {vals[3]:9.2f}  | {vals[4]:9.2f}  {vals[5]:9.2f}  (x1e-4 nats)")

    # 2. Boundary print bounce diagnostic
    print("\n--- 2B.2 BOUNDARY GAP u1 = ln(o_t / c_{t-1}) MICRO-DIAGNOSTIC ---")
    sub_u = p[["ticker", "ts", "u1", "b1", "r1", "y1"]].dropna()
    c_ub = float(np.corrcoef(sub_u["u1"], sub_u["b1"])[0, 1])
    sub_u["b1_prev"] = p.groupby("ticker")["b1"].shift(1).reindex(sub_u.index)
    sub_u2 = sub_u.dropna()
    c_u_bprev = float(np.corrcoef(sub_u2["u1"], sub_u2["b1_prev"])[0, 1])
    c_r1_y1 = float(np.corrcoef(sub_u["r1"], sub_u["y1"])[0, 1])
    # Next-bar u_{t+1} vs r1_t
    p["u_next"] = p.groupby("ticker")["u1"].shift(-1)
    su3 = p[["r1", "u_next", "y1"]].dropna()
    c_r1_unext = float(np.corrcoef(su3["r1"], su3["u_next"])[0, 1])
    print(f"  Corr(u_t, b_t)      = {c_ub:+.4f}  (same bar open-gap vs body)")
    print(f"  Corr(u_t, b_{{t-1}})  = {c_u_bprev:+.4f}  (previous bar body vs next open gap)")
    print(f"  Corr(r_t, u_{{t+1}})  = {c_r1_unext:+.4f}  (non-tradable bounce occurring BEFORE o_{{t+1}}!)")
    print(f"  Corr(r_t, y_{{t,1}})  = {c_r1_y1:+.4f}  (strictly executable AFTER o_{{t+1}})")

    # 3. Two-sided extreme tail scan (strictly drift-adjusted AND raw, vs 14 bp RT hurdle!)
    print("\n--- 2B.3 TWO-SIDED EXTREME TAIL EXPECTATIONS (TOP/BOTTOM 10% AND 5%, DRIFT-ADJUSTED & RAW) ---")
    print("  Checking whether BOTH sides contribute (symmetric edge) or only Train bull drift!")
    cand_pairs = [
        ("r1", 1), ("r1", 3), ("r1", 6), ("b1", 1), ("b1", 6), ("acc", 1), ("psi", 1), ("psi", 3),
        ("phi", 6), ("phi", 12), ("tau_up", 6), ("r3", 3), ("r6", 6),
        ("r12", 12), ("r12", 24), ("r24", 12), ("r24", 24), ("r48", 24), ("r72", 24),
        ("xs_r1", 1), ("xs_r1", 3), ("xs_r12", 12), ("xs_r24", 12), ("xs_delta", 1), ("xs_dnu", 1),
        ("mkt_r1", 1), ("mkt_r12" if "mkt_r12" in p.columns else "mkt_r6", 12), ("mkt_r24", 12), ("mkt_r24", 24),
        ("rho", 1), ("rho", 12), ("rho", 24), ("xs_disp", 12), ("xs_disp", 24),
    ]
    # Add mkt_r12 & mkt_phi
    p["mkt_r12"] = p.groupby("ts")["r12"].transform("mean")
    p["mkt_phi"] = p.groupby("ts")["phi"].transform("mean")
    cand_pairs.extend([("mkt_r12", 12), ("mkt_r12", 24), ("mkt_phi", 6)])

    print(f"  {'Feat->H':12s} | {'Lo10% raw(dAdj) [t]':>23s} | {'Hi10% raw(dAdj) [t]':>23s} | {'Lo5% raw(dAdj)':>16s} | {'Hi5% raw(dAdj)':>16s} | {'Symm L-S 10% (bp, t)':>22s}")
    for f, hh in cand_pairs:
        ycol, dycol = f"y{hh}", f"dy{hh}"
        sub = p[["ts", f, ycol, dycol]].dropna()
        lo10, hi10 = np.quantile(sub[f], [0.10, 0.90])
        lo5, hi5 = np.quantile(sub[f], [0.05, 0.95])

        def stats(mask):
            s_raw = sub[mask].groupby("ts")[ycol].mean().dropna().values
            s_dy = sub[mask].groupby("ts")[dycol].mean().dropna().values
            mr, _ = nw_tstat(s_raw, max(6, hh))
            md, td = nw_tstat(s_dy, max(6, hh))
            return mr * 1e4, md * 1e4, td

        lr10, ld10, lt10 = stats(sub[f] <= lo10)
        hr10, hd10, ht10 = stats(sub[f] >= hi10)
        lr5, ld5, _ = stats(sub[f] <= lo5)
        hr5, hd5, _ = stats(sub[f] >= hi5)

        # Symm L/S return per active hour (short Hi10, long Lo10 or vice versa -> report Hi10 - Lo10!)
        s_hi = sub[sub[f] >= hi10].groupby("ts")[ycol].mean()
        s_lo = sub[sub[f] <= lo10].groupby("ts")[ycol].mean()
        # Combine across all hours where either tail fires (signal = +1 in Hi10, -1 in Lo10)
        sig_ser = pd.concat([s_hi.rename("hi"), (-s_lo).rename("lo")], axis=1)
        comb = sig_ser.mean(axis=1).dropna().values
        cm, ct = nw_tstat(comb, max(6, hh))
        if abs(ct) >= 1.5 or abs(lt10) >= 1.8 or abs(ht10) >= 1.8 or abs(hr10 - lr10) >= 35.0:
            print(f"  {f+'->y'+str(hh):12s} | {lr10:+6.1f}({ld10:+6.1f})[{lt10:+5.2f}] | {hr10:+6.1f}({hd10:+6.1f})[{ht10:+5.2f}] | {lr5:+7.1f}({ld5:+6.1f}) | {hr5:+7.1f}({hd5:+6.1f}) | {cm*1e4:+6.1f}bp (t={ct:+.2f})")

    # 4. Per-series consistency check for the strongest candidates
    print("\n--- 2B.4 PER-SERIES CONSISTENCY ON TRAIN (HOW MANY OF 11 SERIES AGREE IN SIGN?) ---")
    for name, f, hh, sign_dir in [
        ("Short-horizon rev (r1->y1)", "r1", 1, -1),
        ("Close-loc rev (phi->y6)", "phi", 6, -1),
        ("Upper-tail pos (tau_up->y6)", "tau_up", 6, +1),
        ("12h continuation (r12->y12)", "r12", 12, +1),
        ("24h continuation (r24->y12)", "r24", 12, +1),
        ("12h XS cont (xs_r12->y12)", "xs_r12", 12, +1),
        ("1h XS rev (xs_r1->y1)", "xs_r1", 1, -1),
        ("1h XS body rev (xs_delta->y1)", "xs_delta", 1, -1),
        ("Signed vol rev (psi->y1)", "psi", 1, -1),
    ]:
        ycol = f"xs_y{hh}" if f.startswith("xs_") else f"y{hh}"
        corrs = []
        for tk, g in p.groupby("ticker"):
            sub = g[[f, ycol]].dropna()
            c = float(np.corrcoef(sub[f], sub[ycol])[0, 1]) * sign_dir
            corrs.append((tk, c))
        n_pos = sum(1 for _, c in corrs if c > 0)
        med_c = float(np.median([c for _, c in corrs]))
        mn_c = float(np.mean([c for _, c in corrs]))
        print(f"  {name:30s}: {n_pos:2d}/11 agree | mean_signed_corr={mn_c:+.4f}, med={med_c:+.4f}")

    # 5. Conditional Volatility / Sharpe Ratio by Range State (rho) & 2-Factor Interactions!
    print("\n--- 2B.5 CONDITIONAL RETURN, VOLATILITY & SHARPE BY RAW LOG-RANGE rho QUINTILE ---")
    for hh in (1, 6, 24):
        ycol = f"y{hh}"
        sub = p[["ts", "rho", "mkt_rho", ycol]].dropna().copy()
        edges = np.quantile(sub["mkt_rho"].values, [0, 0.2, 0.4, 0.6, 0.8, 1.0])
        sub["rq"] = np.clip(np.digitize(sub["mkt_rho"].values, edges[1:-1]), 0, 4)
        print(f"  Horizon y{hh} conditioned on Market Log-Range (mkt_rho) quintile:")
        for q in range(5):
            ser = sub[sub["rq"] == q].groupby("ts")[ycol].mean().dropna().values
            mu, tt = nw_tstat(ser, max(6, hh))
            sd = float(np.std(ser))
            sh = (mu / sd) * math.sqrt(8760 / hh) if sd > 0 else 0.0
            print(f"    Q{q+1} (n={len(ser):4d}): mean={mu*1e4:+6.1f}bp (t={tt:+.2f}), std={sd*1e4:5.1f}bp, ann_Sharpe={sh:+.2f}")

    # 6. Check multi-bar return persistence after large negative vs large positive shocks (asymmetry!)
    print("\n--- 2B.6 CONDITIONAL FORWARD PATH AFTER LARGE RAW SHOCKS (|r_k| > 90th pct, DRIFT-ADJUSTED) ---")
    for k in (1, 3, 6, 12, 24):
        col = f"r{k}"
        sub = p[["ts", col, "dy1", "dy3", "dy6", "dy12", "dy24", "y1", "y6", "y12", "y24"]].dropna()
        lo, hi = np.quantile(sub[col], [0.10, 0.90])
        out_lo, out_hi = [], []
        for hh in (1, 6, 12, 24):
            s_lo = sub[sub[col] <= lo].groupby("ts")[f"dy{hh}"].mean().dropna().values
            s_hi = sub[sub[col] >= hi].groupby("ts")[f"dy{hh}"].mean().dropna().values
            ml, tl = nw_tstat(s_lo, max(6, hh))
            mh, th = nw_tstat(s_hi, max(6, hh))
            out_lo.append(f"y{hh}:{ml*1e4:+5.1f}({tl:+.2f})")
            out_hi.append(f"y{hh}:{mh*1e4:+5.1f}({th:+.2f})")
        print(f"  {col:3s} <= P10 ({lo*1e4:+6.0f}bp) -> dAdj: " + "  ".join(out_lo))
        print(f"  {col:3s} >= P90 ({hi*1e4:+6.0f}bp) -> dAdj: " + "  ".join(out_hi))

    # 7. Check 2D interaction: (r12 sign) x (mkt_rho low/high) and (phi extremes) x (r1 sign)
    print("\n--- 2B.7 2D INTERACTIONS ON TRAIN (DRIFT-ADJUSTED & RAW) ---")
    # Interaction A: r12 direction x market range state
    sub = p[["ts", "r12", "mkt_rho", "y12", "dy12", "y24", "dy24"]].dropna()
    mrho_med = float(sub["mkt_rho"].median())
    for rng_lbl, rmask in [("LowRho", sub["mkt_rho"] <= mrho_med), ("HiRho ", sub["mkt_rho"] > mrho_med)]:
        for s_lbl, smask in [("r12<0", sub["r12"] < 0), ("r12>0", sub["r12"] > 0)]:
            s12 = sub[rmask & smask].groupby("ts")["y12"].mean().dropna().values
            d12 = sub[rmask & smask].groupby("ts")["dy12"].mean().dropna().values
            m, t = nw_tstat(s12, 12)
            md, td = nw_tstat(d12, 12)
            print(f"  {rng_lbl} & {s_lbl} -> y12: raw={m*1e4:+6.1f}bp(t={t:+.2f}), dAdj={md*1e4:+6.1f}bp(t={td:+.2f}) [n={len(s12)}]")

    # Interaction B: phi extreme x b1 extreme -> y6
    sub2 = p[["ts", "phi", "r1", "rho", "y6", "dy6"]].dropna()
    rho_q70 = float(sub2["rho"].quantile(0.70))
    for lbl, m in [
        ("phi<0.2 & hi_rho", (sub2["phi"] < 0.2) & (sub2["rho"] >= rho_q70)),
        ("phi>0.8 & hi_rho", (sub2["phi"] > 0.8) & (sub2["rho"] >= rho_q70)),
        ("phi<0.2 & lo_rho", (sub2["phi"] < 0.2) & (sub2["rho"] < rho_q70)),
        ("phi>0.8 & lo_rho", (sub2["phi"] > 0.8) & (sub2["rho"] < rho_q70)),
    ]:
        s6 = sub2[m].groupby("ts")["y6"].mean().dropna().values
        d6 = sub2[m].groupby("ts")["dy6"].mean().dropna().values
        mr, tr = nw_tstat(s6, 6)
        md, td = nw_tstat(d6, 6)
        print(f"  {lbl:18s} -> y6 : raw={mr*1e4:+6.1f}bp(t={tr:+.2f}), dAdj={md*1e4:+6.1f}bp(t={td:+.2f}) [n={len(s6)}]")


if __name__ == "__main__":
    main()
