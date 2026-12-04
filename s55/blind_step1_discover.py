#!/usr/bin/env python3
"""Domain-Blind Step 1-2 Discovery Suite (STRICTLY DISCOVERY 60%: t < 10093 ONLY).

Treats the dataset strictly as 15 anonymous discrete-time sequences of 5-tuples:
    (a_t, b_t, c_t, d_t, e_t) = (start, max, min, end, activity)
with zero domain labels, zero domain heuristics, and strict enforcement that
Validation [10093, 13457) and Final Test [13457, 16821) are never read here.
"""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pandas as pd


def fit_ridge(X: np.ndarray, y: np.ndarray, lam: float = 5e4) -> tuple[float, np.ndarray]:
    """Closed-form L2 Ridge regression: min ||y - b - X w||^2 + lam ||w||^2."""
    ym = float(np.mean(y))
    yc = y - ym
    d = X.shape[1]
    A = X.T @ X + lam * np.eye(d)
    w = np.linalg.solve(A, X.T @ yc)
    return ym, w


def fit_lasso_cd(X: np.ndarray, y: np.ndarray, alpha: float = 5e-5, n_iter: int = 80) -> tuple[float, np.ndarray]:
    """Pure-NumPy coordinate descent L1 Lasso: min (1/2n)||y - b - X w||^2 + alpha ||w||_1."""
    n, d = X.shape
    ym = float(np.mean(y))
    yc = y - ym
    w = np.zeros(d, dtype=float)
    r = yc.copy()
    col_norm2 = np.sum(X ** 2, axis=0) / n + 1e-12
    for _ in range(n_iter):
        for j in range(d):
            xj = X[:, j]
            rho = float(np.dot(xj, r)) / n + w[j] * col_norm2[j]
            wj_new = np.sign(rho) * max(0.0, abs(rho) - alpha) / col_norm2[j]
            if wj_new != w[j]:
                r -= (wj_new - w[j]) * xj
                w[j] = wj_new
    return ym, w


def fit_boosted_stumps(X: np.ndarray, y: np.ndarray, n_rounds: int = 40, lr: float = 0.08, reg: float = 200.0):
    """Lightweight L2-regularized gradient-boosted decision stumps (pure NumPy, nonlinear)."""
    n, d = X.shape
    base = float(np.mean(y))
    resid = y - base
    # Precompute 9 interior quantile split thresholds per feature
    qs = np.linspace(0.1, 0.9, 9)
    thresh_grid = np.quantile(X, qs, axis=0)  # (9, d)
    stumps = []
    for _ in range(n_rounds):
        best_gain, best_stump = 0.0, None
        G_tot = float(np.sum(resid))
        for j in range(d):
            xj = X[:, j]
            for thr in thresh_grid[:, j]:
                m = xj <= thr
                nL = int(m.sum())
                nR = n - nL
                if nL < 200 or nR < 200:
                    continue
                gL = float(np.sum(resid[m]))
                gR = G_tot - gL
                gain = (gL * gL) / (nL + reg) + (gR * gR) / (nR + reg) - (G_tot * G_tot) / (n + reg)
                if gain > best_gain:
                    best_gain = gain
                    best_stump = (j, float(thr), gL / (nL + reg), gR / (nR + reg))
        if best_stump is None:
            break
        j, thr, vL, vR = best_stump
        pred_step = np.where(X[:, j] <= thr, vL, vR)
        resid -= lr * pred_step
        stumps.append((j, thr, lr * vL, lr * vR))
    return base, stumps


def predict_boosted_stumps(model, X: np.ndarray) -> np.ndarray:
    base, stumps = model
    out = np.full(len(X), base, dtype=float)
    for j, thr, vL, vR in stumps:
        out += np.where(X[:, j] <= thr, vL, vR)
    return out

DATA_PATH = Path("/workspace/perps/parquet_2yr/candles_1h.parquet")
COST_TX = 0.0005  # 5 bp per unit |pi_t - pi_{t-1}|


def load_blind_tensor():
    """Load anonymous tensor X of shape (T, M, 5) = (a, b, c, d, e) + split indices."""
    df = pd.read_parquet(DATA_PATH)[["ticker", "ts", "open", "high", "low", "close", "volume"]]
    ts_grid = np.sort(df["ts"].unique())
    seq_ids = sorted(df["ticker"].unique())
    T, M = len(ts_grid), len(seq_ids)
    X = np.empty((T, M, 5), dtype=float)
    for ch, col in enumerate(("open", "high", "low", "close", "volume")):
        X[:, :, ch] = df.pivot(index="ts", columns="ticker", values=col).reindex(index=ts_grid, columns=seq_ids).values
    i_val = int(round(0.60 * T))
    i_tst = int(round(0.80 * T))
    return X, i_val, i_tst


def nw_tstat(x: np.ndarray, lags: int = 12) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 30:
        return np.nan, np.nan
    mu = float(np.mean(x))
    xc = x - mu
    var = float(np.dot(xc, xc) / n)
    L = min(lags, n // 4)
    for k in range(1, L + 1):
        w = 1.0 - k / (L + 1.0)
        var += 2.0 * w * float(np.dot(xc[k:], xc[:-k]) / n)
    se = math.sqrt(max(var, 1e-18) / n)
    return mu, mu / se


def variance_ratio_test(r: np.ndarray, q: int) -> tuple[float, float]:
    """Lo-MacKinlay (1988) heteroskedasticity-robust Variance Ratio test Z*(q)."""
    r = r[np.isfinite(r)]
    n = len(r)
    mu = float(np.mean(r))
    rc = r - mu
    s2_1 = float(np.sum(rc ** 2) / (n - 1))
    # Overlapping q-period sums
    rq = np.convolve(r, np.ones(q), mode="valid") - q * mu
    m = q * (n - q + 1) * (1.0 - q / n)
    s2_q = float(np.sum(rq ** 2) / m)
    vr = s2_q / max(s2_1, 1e-18)
    # Heteroskedasticity-robust asymptotic variance
    denom = float(np.sum(rc ** 2)) ** 2
    theta = 0.0
    for j in range(1, q):
        delta_j = n * float(np.sum((rc[j:] ** 2) * (rc[:-j] ** 2))) / max(denom, 1e-30)
        theta += ((2.0 * (q - j) / q) ** 2) * delta_j
    z_star = (vr - 1.0) / math.sqrt(max(theta, 1e-18))
    return vr, z_star


def cond_mi_sign(x: np.ndarray, y_sign: np.ndarray, y_prev_sign: np.ndarray, bx: int = 5) -> float:
    """Transfer entropy proxy: I(Y_next_sign ; X_t | Y_prev_sign) in nats (Miller-Madow corrected)."""
    ok = np.isfinite(x) & np.isfinite(y_sign) & np.isfinite(y_prev_sign)
    x, ys, yp = x[ok], y_sign[ok].astype(int), y_prev_sign[ok].astype(int)
    if len(x) < 200:
        return np.nan
    qx = np.unique(np.quantile(x, np.linspace(0, 1, bx + 1)))
    if len(qx) < 3:
        return 0.0
    ix = np.clip(np.digitize(x, qx[1:-1]), 0, len(qx) - 2)
    nx = len(qx) - 1
    te = 0.0
    N = len(x)
    for z in (0, 1):
        m = (yp == z)
        nz = int(m.sum())
        if nz < 50:
            continue
        joint = np.zeros((nx, 2), dtype=float)
        np.add.at(joint, (ix[m], ys[m]), 1.0)
        pxy = joint / nz
        px = pxy.sum(axis=1, keepdims=True)
        py = pxy.sum(axis=0, keepdims=True)
        pos = pxy > 0
        mi = float(np.sum(pxy[pos] * np.log(pxy[pos] / (px * py)[pos])))
        mm = max(0.0, (int(pos.sum()) - nx - 2 + 1) / (2.0 * nz))
        te += (nz / N) * max(0.0, mi - mm)
    return te


def kalman_local_linear_trend(log_d: np.ndarray, q_level: float = 1e-4, q_slope: float = 1e-6, r_obs: float = 1e-4, phi: float = 0.92):
    """Exact causal 2-state Kalman filter (level l_t, velocity v_t) on 1D log-sequence.

    State: z_t = [l_t, v_t]^T,  z_t = [[1, 1], [0, phi]] z_{t-1} + w_t,  y_t = [1, 0] z_t + eps_t.
    Returns strictly filtered (t|t) velocity v_hat and standardized 1-step innovation nu_t.
    """
    T = len(log_d)
    F = np.array([[1.0, 1.0], [0.0, phi]])
    Q = np.array([[q_level, 0.0], [0.0, q_slope]])
    H = np.array([1.0, 0.0])
    z = np.array([log_d[0], 0.0])
    P = np.eye(2) * 1e-2

    v_hat = np.zeros(T)
    innov = np.zeros(T)
    for t in range(1, T):
        # Predict
        z_p = F @ z
        P_p = F @ P @ F.T + Q
        # Update
        y_err = log_d[t] - z_p[0]
        S = P_p[0, 0] + r_obs
        K = P_p[:, 0] / S
        z = z_p + K * y_err
        P = P_p - np.outer(K, P_p[0, :])
        v_hat[t] = z[1]
        innov[t] = y_err / math.sqrt(S)
    return v_hat, innov


def fit_causal_2state_hmm(obs: np.ndarray, n_iter: int = 25):
    """Lightweight diagonal-covariance 2-state Gaussian HMM (Baum-Welch on Discovery, forward-only filter!).

    obs: (T, D) standardized observation matrix.
    Returns (pi0, A, mu, var) and strictly CAUSAL forward posterior P(Z_t=1 | obs_{<=t}).
    """
    T, D = obs.shape
    # Initialize by splitting along norm of obs (low vs high amplitude regime)
    norm2 = np.sum(obs ** 2, axis=1)
    med = np.median(norm2)
    g = np.zeros((T, 2))
    g[:, 0] = (norm2 <= med).astype(float)
    g[:, 1] = 1.0 - g[:, 0]
    g = np.clip(g, 0.05, 0.95)
    g /= g.sum(axis=1, keepdims=True)
    A = np.array([[0.95, 0.05], [0.05, 0.95]])
    pi0 = np.array([0.5, 0.5])

    def log_gauss(X, mu, var):
        # (T, 2)
        out = np.zeros((len(X), 2))
        for k in range(2):
            v = np.maximum(var[k], 1e-4)
            out[:, k] = -0.5 * np.sum(np.log(2.0 * math.pi * v) + ((X - mu[k]) ** 2) / v, axis=1)
        return out

    mu = np.zeros((2, D))
    var = np.ones((2, D))
    for _ in range(n_iter):
        # M-step
        for k in range(2):
            wk = g[:, k:k + 1]
            sw = float(wk.sum()) + 1e-9
            mu[k] = np.sum(wk * obs, axis=0) / sw
            var[k] = np.sum(wk * ((obs - mu[k]) ** 2), axis=0) / sw + 1e-4
        # E-step (Forward-Backward strictly on Discovery!)
        ll = log_gauss(obs, mu, var)
        ll -= ll.max(axis=1, keepdims=True)
        B = np.exp(ll)
        alpha = np.zeros((T, 2))
        scale = np.zeros(T)
        alpha[0] = pi0 * B[0]
        scale[0] = alpha[0].sum() + 1e-30
        alpha[0] /= scale[0]
        for t in range(1, T):
            alpha[t] = (alpha[t - 1] @ A) * B[t]
            scale[t] = alpha[t].sum() + 1e-30
            alpha[t] /= scale[t]
        beta = np.ones((T, 2))
        for t in range(T - 2, -1, -1):
            beta[t] = A @ (B[t + 1] * beta[t + 1])
            beta[t] /= (scale[t + 1] + 1e-30)
        g = alpha * beta
        g /= (g.sum(axis=1, keepdims=True) + 1e-30)
        # Transition update
        xi_sum = np.zeros((2, 2))
        for t in range(T - 1):
            xi = np.outer(alpha[t], B[t + 1] * beta[t + 1]) * A
            xi_sum += xi / (xi.sum() + 1e-30)
        A = (xi_sum + 1.0) / (xi_sum.sum(axis=1, keepdims=True) + 2.0)
        pi0 = g[0]

    # Order state 1 = higher variance state consistently
    if np.sum(var[0]) > np.sum(var[1]):
        mu = mu[::-1]; var = var[::-1]; A = A[::-1, ::-1]; pi0 = pi0[::-1]
        alpha = alpha[:, ::-1]
    return {"pi0": pi0, "A": A, "mu": mu, "var": var}, alpha[:, 1]


def build_feature_dict(X_slice: np.ndarray) -> tuple[dict[str, np.ndarray], dict[int, np.ndarray]]:
    """Build strictly causal pure-math features and executable targets on (T, M, 5)."""
    a, b, c, d, e = [X_slice[:, :, i] for i in range(5)]
    T, M = a.shape
    log_d = np.log(d)
    log_a = np.log(a)

    # Pure single-step and intra-interval coordinates
    x1 = np.vstack([np.full((1, M), np.nan), np.diff(log_d, axis=0)])
    m1 = np.log(d / a)
    j1 = np.vstack([np.full((1, M), np.nan), np.log(a[1:] / d[:-1])])
    s1 = np.log(b / c)
    rng = b - c
    p1 = np.where(rng > 0, (d - c) / np.where(rng > 0, rng, 1.0), 0.5)
    q1 = np.where(rng > 0, (a - c) / np.where(rng > 0, rng, 1.0), 0.5)
    delta1 = np.where(rng > 0, (d - a) / np.where(rng > 0, rng, 1.0), 0.0)
    v1 = np.log1p(e)
    dv1 = np.vstack([np.full((1, M), np.nan), np.diff(v1, axis=0)])

    feats = {
        "x1": x1, "m1": m1, "j1": j1, "s1": s1, "p1": p1, "q1": q1, "delta1": delta1,
        "dv1": dv1, "signed_dv": np.sign(m1) * dv1, "signed_s": np.sign(m1) * s1,
    }
    # Multi-step discrete differences nabla_k ln(d_t)
    for k in (2, 4, 8, 12, 24, 48, 96, 168, 336):
        arr = np.full((T, M), np.nan)
        arr[k:] = log_d[k:] - log_d[:-k]
        feats[f"diff_{k}"] = arr

    # 2nd difference (acceleration) & lag-1 of x1, p1
    feats["x1_lag1"] = np.vstack([np.full((1, M), np.nan), x1[:-1]])
    feats["acc1"] = x1 - feats["x1_lag1"]
    feats["p1_lag1"] = np.vstack([np.full((1, M), np.nan), p1[:-1]])

    # Exact causal Kalman local-linear-trend velocity & standardized innovation per sequence
    kv = np.zeros((T, M))
    ki = np.zeros((T, M))
    for j in range(M):
        kv[:, j], ki[:, j] = kalman_local_linear_trend(log_d[:, j])
    feats["kalman_vel"] = kv
    feats["kalman_inn"] = ki

    # Contemporaneous cross-sequence aggregates & residuals (strictly at step t)
    for name in ("x1", "m1", "p1", "s1", "dv1", "diff_4", "diff_12", "diff_24", "diff_72" if "diff_72" in feats else "diff_48", "diff_168", "kalman_vel"):
        arr = feats[name]
        cm = np.nanmean(arr, axis=1, keepdims=True)
        feats[f"cs_mean_{name}"] = np.broadcast_to(cm, (T, M)).copy()
        feats[f"cs_res_{name}"] = arr - cm
    feats["cs_disp_x1"] = np.broadcast_to(np.nanstd(x1, axis=1, keepdims=True), (T, M)).copy()

    # Executable forward log-increments y_{t,h} = ln(a_{t+1+h} / a_{t+1})
    targets = {}
    for hh in (1, 4, 12, 24, 72, 168):
        y = np.full((T, M), np.nan)
        y[:-(hh + 1)] = log_a[1 + hh:] - log_a[1:-hh]
        targets[hh] = y
    return feats, targets


def eval_hysteresis_policy(score: np.ndarray, a_mat: np.ndarray, tau_in: float, tau_out: float, cost_tx: float = COST_TX) -> dict:
    """Evaluate discrete policy pi_t in {-1, 0, +1} with hysteresis band [tau_out, tau_in] on slice."""
    T, M = score.shape
    pi = np.zeros((T, M), dtype=float)
    for j in range(M):
        cur = 0.0
        for t in range(T):
            s = score[t, j]
            if not np.isfinite(s):
                pi[t, j] = cur
                continue
            if cur == 0.0:
                if s >= tau_in:
                    cur = 1.0
                elif s <= -tau_in:
                    cur = -1.0
            elif cur > 0.0:
                if s <= -tau_in:
                    cur = -1.0
                elif s < tau_out:
                    cur = 0.0
            else:
                if s >= tau_in:
                    cur = 1.0
                elif s > -tau_out:
                    cur = 0.0
            pi[t, j] = cur
    # Execute at a_{t+1}, earn (a_{t+2}/a_{t+1} - 1)
    g = (a_mat[2:] / a_mat[1:-1]) - 1.0  # shape (T-2, M)
    pi_exec = pi[:-2]
    prev_pi = np.vstack([np.zeros((1, M)), pi_exec[:-1]])
    dw = np.abs(pi_exec - prev_pi)
    step_r = np.mean(pi_exec * g - cost_tx * dw, axis=1)
    # Close at end
    step_r[-1] -= float(np.mean(np.abs(pi_exec[-1])) * cost_tx)
    log_w = float(np.sum(np.log(np.maximum(1.0 + step_r, 1e-9))))
    sd = float(np.std(step_r, ddof=1))
    sh = (float(np.mean(step_r)) / sd * math.sqrt(8760.0)) if sd > 1e-12 else 0.0
    to_step = float(np.mean(np.mean(dw, axis=1)))
    return {"log_w": log_w, "net_ret": math.exp(log_w) - 1.0, "sharpe": sh, "to_per_step": to_step, "occ": float(np.mean(np.abs(pi_exec)))}


def main():
    X, i_val, i_tst = load_blind_tensor()
    X_disc = X[:i_val]  # STRICTLY DISCOVERY 60% ONLY!
    assert X_disc.shape[0] == i_val < i_tst < X.shape[0]
    T, M, _ = X_disc.shape

    print("=" * 96)
    print(f"BLIND SEQUENCE DISCOVERY (STRICTLY FIRST 60%: T={T:,} intervals x M={M} sequences = {T*M:,} rows)")
    print(f"Transaction cost = {COST_TX:.4f} * |pi_t - pi_{{t-1}}| | Execution at a_{{t+1}}")
    print("=" * 96)

    feats, targets = build_feature_dict(X_disc)
    y1 = targets[1]
    a_disc = X_disc[:, :, 0]

    # 1. Martingale Difference Tests: Variance Ratios & Spectral Check
    print("\n--- PILLAR 1: MARTINGALE DIFFERENCE TESTS (LO-MACKINLAY VARIANCE RATIO & SPECTRUM) ---")
    mkt_y1 = np.nanmean(y1, axis=1)
    mkt_y1_v = mkt_y1[np.isfinite(mkt_y1)]
    mu_m, t_m = nw_tstat(mkt_y1_v, lags=24)
    print(f"  Mean cross-sequence executable increment y1: {mu_m*1e4:+.3f} bp/step (NW t={t_m:+.2f}), std={np.std(mkt_y1_v)*1e4:.2f} bp")
    print("  Heteroskedasticity-robust Variance Ratio VR(q) [Z*(q)] on cross-sequence mean & avg per-sequence:")
    vr_cells = []
    for q in (2, 4, 8, 12, 24, 48, 96, 168, 336):
        vr_m, z_m = variance_ratio_test(mkt_y1_v, q)
        vrs = [variance_ratio_test(y1[:, j], q)[0] for j in range(M)]
        vr_cells.append(f"q={q:3d}: mkt={vr_m:.3f}(Z*={z_m:+.2f}) avg_seq={np.mean(vrs):.3f}")
    for i in range(0, len(vr_cells), 3):
        print("    " + " | ".join(vr_cells[i:i + 3]))

    # FFT Periodogram peak-to-mean ratio test (Fisher's g-test for hidden periodicities)
    xc = mkt_y1_v - np.mean(mkt_y1_v)
    psd = np.abs(np.fft.rfft(xc))[1:] ** 2
    freqs = np.fft.rfftfreq(len(xc), d=1.0)[1:]
    top_idx = np.argsort(psd)[::-1][:5]
    fisher_g = float(psd[top_idx[0]] / np.sum(psd))
    n_f = len(psd)
    p_fisher = min(1.0, n_f * ((1.0 - fisher_g) ** (n_f - 1)))
    print(f"  Spectral test on y1 (Fisher's g): max/sum={fisher_g:.5f}, p={p_fisher:.3f} | Top periods: " +
          ", ".join(f"{1.0/freqs[k]:.1f}({psd[k]/np.mean(psd):.1f}x)" for k in top_idx))
    # Also check spectrum of log-span s1
    ms1 = np.nanmean(feats["s1"], axis=1)
    psd_s = np.abs(np.fft.rfft(ms1 - np.mean(ms1)))[1:] ** 2
    fs = np.fft.rfftfreq(len(ms1), d=1.0)[1:]
    top_s = np.argsort(psd_s)[::-1][:5]
    print("  Spectral peaks of log-span s1 (period [x mean power]): " +
          ", ".join(f"{1.0/fs[k]:.1f} [{psd_s[k]/np.mean(psd_s):.1f}x]" for k in top_s))

    # 2. Pillar 2: Transfer Entropy & Linear Newey-West Predictability Scan
    print("\n--- PILLAR 2: DIRECTIONAL TRANSFER ENTROPY & NEWEY-WEST PREDICTABILITY SCAN ---")
    y1_sign = (y1 > 0).astype(float)
    y1_prev_sign = np.vstack([np.full((1, M), np.nan), y1_sign[:-1]])
    scan_feats = [
        "x1", "m1", "j1", "s1", "p1", "q1", "delta1", "dv1", "signed_dv", "signed_s", "acc1",
        "diff_2", "diff_4", "diff_8", "diff_12", "diff_24", "diff_48", "diff_96", "diff_168", "diff_336",
        "kalman_vel", "kalman_inn",
        "cs_mean_x1", "cs_mean_p1", "cs_mean_s1", "cs_mean_diff_12", "cs_mean_diff_24", "cs_mean_diff_168", "cs_mean_kalman_vel",
        "cs_res_x1", "cs_res_p1", "cs_res_diff_4", "cs_res_diff_12", "cs_res_diff_24", "cs_res_diff_48", "cs_res_diff_168", "cs_res_kalman_vel",
        "cs_disp_x1",
    ]
    print(f"  {'Coordinate':18s} | {'TE(y1_sgn)':>10s} | {'y1 NW-t(bp)':>13s} | {'y4 NW-t(bp)':>13s} | {'y24 NW-t(bp)':>14s} | {'y72 NW-t(bp)':>14s} | {'y168 NW-t(bp)':>14s}")
    strong = []
    for f in scan_feats:
        arr = feats[f]
        te1 = cond_mi_sign(arr.ravel(), y1_sign.ravel(), y1_prev_sign.ravel(), 5) * 1e4
        mu_f = float(np.nanmean(arr))
        sd_f = float(np.nanstd(arr)) + 1e-12
        z = (arr - mu_f) / sd_f
        is_res = f.startswith("cs_res_")
        cells = []
        best_t = 0.0
        for hh in (1, 4, 24, 72, 168):
            yh = targets[hh]
            if is_res:
                # Cross-sectional dollar-neutral factor return per step
                w = arr / (np.nansum(np.abs(arr), axis=1, keepdims=True) + 1e-12)
                ser = np.nansum(w * yh, axis=1)
                valid = np.sum(np.isfinite(arr) & np.isfinite(yh), axis=1) >= 5
                ser = ser[valid]
            else:
                ser = np.nanmean(z * yh, axis=1)
            mu, tt = nw_tstat(ser, lags=max(6, hh))
            if np.isfinite(tt) and abs(tt) > abs(best_t):
                best_t = tt
            cells.append(f"{tt:+5.2f}({mu*1e4:+5.1f})")
        if abs(best_t) >= 1.8 or te1 >= 4.0:
            strong.append((f, best_t, te1))
            print(f"  {f:18s} | {te1:8.2f}e-4 | " + " | ".join(f"{c:>13s}" for c in cells))

    # 3. Pillar 3: Causal 2-State Gaussian HMM on Common-Mode (x1, s1, dv1)
    print("\n--- PILLAR 3: CAUSAL 2-STATE GAUSSIAN HMM STATE-SPACE ANALYSIS ---")
    obs_raw = np.column_stack([
        np.nan_to_num(np.nanmean(feats["x1"], axis=1), nan=0.0),
        np.nan_to_num(np.nanmean(feats["s1"], axis=1), nan=0.0),
        np.nan_to_num(np.nanmean(feats["dv1"], axis=1), nan=0.0),
    ])
    obs_std = (obs_raw - obs_raw.mean(axis=0)) / (obs_raw.std(axis=0) + 1e-12)
    hmm_params, p_hi = fit_causal_2state_hmm(obs_std, n_iter=25)
    print(f"  Transition Matrix A: [[{hmm_params['A'][0,0]:.4f}, {hmm_params['A'][0,1]:.4f}], [{hmm_params['A'][1,0]:.4f}, {hmm_params['A'][1,1]:.4f}]]")
    for st_lbl, mask in [("State 0 (Low-Amp, p<0.5)", p_hi < 0.5), ("State 1 (Hi-Amp, p>=0.5)", p_hi >= 0.5)]:
        m1, t1 = nw_tstat(mkt_y1[mask], 12)
        y24_m = np.nanmean(targets[24], axis=1)
        m24, t24 = nw_tstat(y24_m[mask], 24)
        sd1 = float(np.nanstd(mkt_y1[mask])) * 1e4
        print(f"    {st_lbl:26s} (n={int(mask.sum()):5d}): E[y1]={m1*1e4:+5.2f}bp(t={t1:+.2f}), std(y1)={sd1:5.1f}bp | E[y24]={m24*1e4:+5.1f}bp(t={t24:+.2f})")

    # 4. Pillar 4: Purged 5-Fold Chronological CV Lightweight ML STRICTLY inside Discovery 60%
    print("\n--- PILLAR 4: PURGED 5-FOLD CHRONOLOGICAL CV (RIDGE / LASSO / SHALLOW GBDT) INSIDE DISCOVERY ---")
    ml_cols = [
        "x1", "m1", "j1", "s1", "p1", "delta1", "dv1", "acc1",
        "diff_4", "diff_12", "diff_24", "diff_48", "diff_168",
        "kalman_vel", "kalman_inn",
        "cs_mean_x1", "cs_mean_p1", "cs_mean_s1", "cs_mean_diff_24", "cs_mean_diff_168",
        "cs_res_x1", "cs_res_p1", "cs_res_diff_12", "cs_res_diff_24", "cs_res_diff_168", "cs_disp_x1",
    ]
    # Stack (T, M, F)
    F_cube = np.stack([feats[c] for c in ml_cols], axis=-1)
    # Use t >= 340 so all lags finite
    t0_ml = 340
    n_ml = T - t0_ml - 170
    folds = np.linspace(t0_ml, t0_ml + n_ml, 6, dtype=int)

    for hh in (1, 12, 24, 72):
        yh = targets[hh]
        oof_ridge = np.full((T, M), np.nan)
        oof_lasso = np.full((T, M), np.nan)
        oof_gbdt = np.full((T, M), np.nan)
        for fi in range(5):
            va0, va1 = int(folds[fi]), int(folds[fi + 1])
            purge = max(24, hh + 2)
            # Train mask excludes [va0 - purge, va1 + purge]
            tr_idx = np.r_[np.arange(t0_ml, max(t0_ml, va0 - purge)), np.arange(min(t0_ml + n_ml, va1 + purge), t0_ml + n_ml)]
            va_idx = np.arange(va0, va1)
            X_tr = F_cube[tr_idx].reshape(-1, len(ml_cols))
            y_tr = yh[tr_idx].reshape(-1)
            ok = np.all(np.isfinite(X_tr), axis=1) & np.isfinite(y_tr)
            X_tr, y_tr = X_tr[ok], y_tr[ok]
            mu_x, sd_x = X_tr.mean(axis=0), X_tr.std(axis=0) + 1e-12
            X_tr_z = np.clip((X_tr - mu_x) / sd_x, -5.0, 5.0)
            y_tr_c = np.clip(y_tr, np.quantile(y_tr, 0.005), np.quantile(y_tr, 0.995))

            X_va = F_cube[va_idx].reshape(-1, len(ml_cols))
            X_va_z = np.clip((np.nan_to_num(X_va, nan=0.0) - mu_x) / sd_x, -5.0, 5.0)

            b_r, w_r = fit_ridge(X_tr_z, y_tr_c, lam=5e4)
            b_l, w_l = fit_lasso_cd(X_tr_z, y_tr_c, alpha=5e-5, n_iter=40)
            m_g = fit_boosted_stumps(X_tr_z, y_tr_c, n_rounds=30, lr=0.08, reg=500.0)

            oof_ridge[va_idx] = (b_r + X_va_z @ w_r).reshape(len(va_idx), M)
            oof_lasso[va_idx] = (b_l + X_va_z @ w_l).reshape(len(va_idx), M)
            oof_gbdt[va_idx] = predict_boosted_stumps(m_g, X_va_z).reshape(len(va_idx), M)

        sl = slice(t0_ml, t0_ml + n_ml)
        print(f"\n  Target horizon h={hh} (Purged 5-fold OOF inside Discovery):")
        for mname, pred in [("Ridge(L2)", oof_ridge), ("Lasso(L1)", oof_lasso), ("BoostStmp", oof_gbdt)]:
            p_sl, y_sl = pred[sl], yh[sl]
            ok = np.isfinite(p_sl) & np.isfinite(y_sl)
            ic = float(np.corrcoef(p_sl[ok], y_sl[ok])[0, 1]) if np.std(p_sl[ok]) > 1e-12 else 0.0
            r2 = 1.0 - float(np.mean((y_sl[ok] - p_sl[ok]) ** 2) / np.var(y_sl[ok]))
            # Cost-aware hysteresis sweep (coarse 4-point check on OOF predictions!)
            p_sd = float(np.nanstd(p_sl)) + 1e-12
            best_pol = None
            for k_in in (0.5, 1.0, 1.5, 2.0):
                res = eval_hysteresis_policy(p_sl / p_sd, a_disc[sl], tau_in=k_in, tau_out=0.0, cost_tx=COST_TX)
                res_0 = eval_hysteresis_policy(p_sl / p_sd, a_disc[sl], tau_in=k_in, tau_out=0.0, cost_tx=0.0)
                if best_pol is None or res["sharpe"] > best_pol[0]["sharpe"]:
                    best_pol = (res, res_0, k_in)
            r_net, r_gr, ki = best_pol
            print(f"    {mname:10s} | OOF IC={ic:+.4f}, R2={r2:+.5f} | Best Hysteresis(tau={ki:.1f}sd): NetRet={r_net['net_ret']*100:+6.2f}% (Sh={r_net['sharpe']:+5.2f}, GrossSh={r_gr['sharpe']:+5.2f}, TO={r_net['to_per_step']*24:.2f}/24st, Occ={r_net['occ']*100:.0f}%)")

        # Print top Ridge coefficients from final full-Discovery fit for interpretability
        if hh in (1, 12, 24):
            X_all = F_cube[t0_ml:t0_ml + n_ml].reshape(-1, len(ml_cols))
            y_all = yh[t0_ml:t0_ml + n_ml].reshape(-1)
            ok = np.all(np.isfinite(X_all), axis=1) & np.isfinite(y_all)
            Xz = np.clip((X_all[ok] - X_all[ok].mean(axis=0)) / (X_all[ok].std(axis=0) + 1e-12), -5, 5)
            yc = np.clip(y_all[ok], np.quantile(y_all[ok], 0.005), np.quantile(y_all[ok], 0.995))
            _, w_all = fit_ridge(Xz, yc, lam=5e4)
            coef = w_all * 1e4
            top_c = np.argsort(np.abs(coef))[::-1][:6]
            print("    Top Ridge weights (bp/sd): " + ", ".join(f"{ml_cols[k]}:{coef[k]:+.2f}" for k in top_c))


if __name__ == "__main__":
    main()
