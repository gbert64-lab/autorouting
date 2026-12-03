#!/usr/bin/env python3
"""Complete Reproducible Domain-Blind Sequence Pipeline (Discovery 60% / Val 20% / Final Test 20%).

Treats the input strictly as M=15 anonymous discrete-time multivariate sequences of 5-tuples:
    (a_t, b_t, c_t, d_t, e_t) = (start, max, min, end, activity)
with causal policy pi_t in {-1, 0, +1} executed at a_{t+1} under transaction cost 0.0005 * |pi_t - pi_{t-1}|.

Frozen Final Policy (selected strictly from Discovery + Validation):
    Let z_{i,t} = -ln(d_{i,t} / d_{i,t-k}) / sigma_k, where k = 96 and sigma_k is the
    empirical standard deviation of ln(d_t / d_{t-k}) computed strictly on Discovery [0, i_val).
    Hysteresis state machine (tau_in = 1.25, tau_out = 0.00):
      - If z_{i,t} >= +1.25  -> pi_{i,t} = +1
      - If z_{i,t} <= -1.25  -> pi_{i,t} = -1
      - If pi_{i,t-1} == +1 and z_{i,t} < 0.0  -> pi_{i,t} = 0
      - If pi_{i,t-1} == -1 and z_{i,t} > 0.0  -> pi_{i,t} = 0
      - Otherwise            -> pi_{i,t} = pi_{i,t-1}
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd

DATA_PATH = Path("/workspace/perps/parquet_2yr/candles_1h.parquet")
COST_TX = 0.0005  # 5 bp per unit |pi_t - pi_{t-1}|
K_FROZEN = 96
TAU_IN_FROZEN = 1.25
TAU_OUT_FROZEN = 0.00


def load_blind_tensor():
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


def run_policy(X: np.ndarray, sigma_k: float, k: int = K_FROZEN, tau_in: float = TAU_IN_FROZEN, tau_out: float = TAU_OUT_FROZEN) -> np.ndarray:
    d = X[:, :, 3]
    T, M = d.shape
    log_d = np.log(d)
    z = np.full((T, M), np.nan)
    z[k:] = -(log_d[k:] - log_d[:-k]) / sigma_k

    pi = np.zeros((T, M), dtype=float)
    for j in range(M):
        cur = 0.0
        for t in range(T):
            s = z[t, j]
            if not np.isfinite(s):
                pi[t, j] = 0.0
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
    return pi


def eval_slice(a_mat: np.ndarray, pi_full: np.ndarray, i0: int, i1: int, cost_tx: float = COST_TX) -> dict:
    pi = pi_full[i0:i1 - 2].copy()
    g = (a_mat[i0 + 2:i1] / a_mat[i0 + 1:i1 - 1]) - 1.0
    T_s, M = pi.shape
    prev = np.vstack([np.zeros((1, M)), pi[:-1]])
    dw = np.abs(pi - prev)
    end_dw = np.abs(pi[-1])

    step_r = np.mean(pi * g - cost_tx * dw, axis=1)
    step_r[-1] -= float(np.mean(end_dw) * cost_tx)
    log_step = np.log(np.maximum(1.0 + step_r, 1e-12))
    log_w = float(np.sum(log_step))
    eq = np.exp(np.r_[0.0, np.cumsum(log_step)])
    max_dd = float(np.max(1.0 - eq / np.maximum.accumulate(eq)))
    sd = float(np.std(step_r, ddof=1))
    sharpe = (float(np.mean(step_r)) / sd * math.sqrt(8760.0)) if sd > 1e-12 else 0.0

    entries = int(((pi != 0.0) & ((prev == 0.0) | (np.sign(pi) != np.sign(prev)))).sum())
    tot_to = float(np.sum(dw) + np.sum(end_dw)) / M
    to_per_24 = float(np.mean(np.mean(dw, axis=1)) * 24.0)

    seq_r = pi * g - cost_tx * dw
    seq_r[-1] -= end_dw * cost_tx
    seq_lw = np.sum(np.log(np.maximum(1.0 + seq_r, 1e-12)), axis=0)
    n_seq_pos = int(np.sum(seq_lw > 0.0))

    return {
        "n_steps": T_s,
        "log_w": log_w,
        "net_ret": math.exp(log_w) - 1.0,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "turnover_total": tot_to,
        "to_per_24": to_per_24,
        "n_trades": entries,
        "occ": float(np.mean(np.abs(pi))),
        "long_occ": float(np.mean(pi > 0.0)),
        "short_occ": float(np.mean(pi < 0.0)),
        "n_seq_pos": n_seq_pos,
        "pi_slice": pi, "g_slice": g,
    }


def null_tests(res: dict, block: int = 24, n_sims: int = 1000, seed: int = 42, cost_tx: float = COST_TX) -> dict:
    rng = np.random.default_rng(seed)
    pi, g = res["pi_slice"], res["g_slice"]
    T_s, M = pi.shape
    nb = (T_s + block - 1) // block
    sh_sf, lw_sf, sh_cs, lw_cs = [], [], [], []
    for _ in range(n_sims):
        flips = rng.choice([-1.0, 1.0], size=nb)
        pi_f = pi * np.repeat(flips, block)[:T_s, None]
        prev_f = np.vstack([np.zeros((1, M)), pi_f[:-1]])
        r_f = np.mean(pi_f * g - cost_tx * np.abs(pi_f - prev_f), axis=1)
        r_f[-1] -= float(np.mean(np.abs(pi_f[-1])) * cost_tx)
        lw_sf.append(float(np.sum(np.log(np.maximum(1.0 + r_f, 1e-12)))))
        sd_f = float(np.std(r_f, ddof=1))
        sh_sf.append((float(np.mean(r_f)) / sd_f * math.sqrt(8760.0)) if sd_f > 1e-12 else 0.0)

        shift = int(rng.integers(168, T_s - 168))
        pi_s = np.roll(pi, shift, axis=0)
        prev_s = np.vstack([np.zeros((1, M)), pi_s[:-1]])
        r_s = np.mean(pi_s * g - cost_tx * np.abs(pi_s - prev_s), axis=1)
        r_s[-1] -= float(np.mean(np.abs(pi_s[-1])) * cost_tx)
        lw_cs.append(float(np.sum(np.log(np.maximum(1.0 + r_s, 1e-12)))))
        sd_s = float(np.std(r_s, ddof=1))
        sh_cs.append((float(np.mean(r_s)) / sd_s * math.sqrt(8760.0)) if sd_s > 1e-12 else 0.0)

    sh_sf, lw_sf = np.array(sh_sf), np.array(lw_sf)
    sh_cs, lw_cs = np.array(sh_cs), np.array(lw_cs)
    return {
        "sf_sh_mean": float(np.mean(sh_sf)), "sf_sh_p95": float(np.quantile(sh_sf, 0.95)),
        "sf_p_sh": float((np.sum(sh_sf >= res["sharpe"]) + 1) / (n_sims + 1)),
        "sf_p_lw": float((np.sum(lw_sf >= res["log_w"]) + 1) / (n_sims + 1)),
        "cs_sh_mean": float(np.mean(sh_cs)), "cs_sh_p95": float(np.quantile(sh_cs, 0.95)),
        "cs_p_sh": float((np.sum(sh_cs >= res["sharpe"]) + 1) / (n_sims + 1)),
        "cs_p_lw": float((np.sum(lw_cs >= res["log_w"]) + 1) / (n_sims + 1)),
    }


def main():
    X, i_val, i_tst = load_blind_tensor()
    T, M, _ = X.shape
    a_mat = X[:, :, 0]
    log_d_disc = np.log(X[:i_val, :, 3])
    sigma_96 = float(np.std(log_d_disc[K_FROZEN:] - log_d_disc[:-K_FROZEN]))

    pi_const = np.ones((T, M), dtype=float)
    pi_frozen = run_policy(X, sigma_96, K_FROZEN, TAU_IN_FROZEN, TAU_OUT_FROZEN)

    print("=" * 124)
    print("FINAL EVALUATION — DOMAIN-BLIND MULTIVARIATE SEQUENCE POLICY (FROZEN C2 RUN ONCE ON UNTOUCHED TEST 20%)")
    print(f"Sequence tensor: T={T:,} intervals x M={M} anonymous sequences | Cost={COST_TX:.4f} * |pi_t - pi_{{t-1}}| | Exec at a_{{t+1}}")
    print(f"Frozen C2 params: k={K_FROZEN}, tau_in={TAU_IN_FROZEN:.2f}, tau_out={TAU_OUT_FROZEN:.2f}, sigma_96(Discovery)={sigma_96:.6f}")
    print("=" * 124)

    hdr = f"{'Split':15s} | {'Policy':18s} | {'NetRet':>8s} | {'LogW':>7s} | {'Sharpe':>6s} | {'MaxDD':>6s} | {'TotTO':>6s} | {'TO/24':>5s} | {'Trades':>6s} | {'Occ%':>5s} | {'L/S%':>9s} | {'Seq+':>5s}"
    print(hdr)
    print("-" * len(hdr))

    splits = [
        ("Discovery (60%)", K_FROZEN, i_val),
        ("Validation(20%)", i_val, i_tst),
        ("Final Test(20%)", i_tst, T),
        ("All OOS  (40%)", i_val, T),
    ]
    out_json = {"sigma_96": sigma_96, "splits": {}, "nulls": {}}
    for s_lbl, i0, i1 in splits:
        for p_lbl, pi_m in [("Const pi = +1", pi_const), ("Frozen C2 (-d96)", pi_frozen)]:
            m = eval_slice(a_mat, pi_m, i0, i1, COST_TX)
            m_save = {k: v for k, v in m.items() if k not in ("pi_slice", "g_slice")}
            out_json["splits"][f"{s_lbl.strip()}|{p_lbl}"] = m_save
            print(
                f"{s_lbl:15s} | {p_lbl:18s} | {m['net_ret']*100:+7.2f}% | {m['log_w']:+7.3f} | {m['sharpe']:+6.2f} | "
                f"{m['max_dd']*100:5.2f}% | {m['turnover_total']:6.1f} | {m['to_per_24']:5.2f} | {m['n_trades']:6d} | "
                f"{m['occ']*100:4.1f}% | {m['long_occ']*100:3.0f}/{m['short_occ']*100:3.0f}% | {m['n_seq_pos']:2d}/15"
            )

    print("\n--- GROSS (0 bp) vs NET (5 bp) ON FROZEN C2 ACROSS ALL SPLITS ---")
    for s_lbl, i0, i1 in splits:
        m0 = eval_slice(a_mat, pi_frozen, i0, i1, cost_tx=0.0)
        m5 = eval_slice(a_mat, pi_frozen, i0, i1, cost_tx=COST_TX)
        print(f"  {s_lbl:15s} | Gross(0bp): Ret={m0['net_ret']*100:+6.2f}%, LogW={m0['log_w']:+6.3f}, Sh={m0['sharpe']:+5.2f} | Net(5bp): Ret={m5['net_ret']*100:+6.2f}%, LogW={m5['log_w']:+6.3f}, Sh={m5['sharpe']:+5.2f}")

    print("\n--- 1,000-DRAW BLOCK SIGN-FLIP (b=24) & CIRCULAR SHIFT NULLS ON FROZEN C2 ---")
    for s_lbl, i0, i1 in splits[1:]:
        m = eval_slice(a_mat, pi_frozen, i0, i1, COST_TX)
        nt = null_tests(m, block=24, n_sims=1000, seed=42, cost_tx=COST_TX)
        out_json["nulls"][s_lbl.strip()] = nt
        print(
            f"  {s_lbl:15s} | Obs Sh={m['sharpe']:+5.2f} (LogW={m['log_w']:+6.3f}) | "
            f"SignFlip: mean={nt['sf_sh_mean']:+5.2f}, p95={nt['sf_sh_p95']:+5.2f}, p_Sh={nt['sf_p_sh']:.3f}, p_LW={nt['sf_p_lw']:.3f} | "
            f"CircShift: mean={nt['cs_sh_mean']:+5.2f}, p95={nt['cs_sh_p95']:+5.2f}, p_Sh={nt['cs_p_sh']:.3f}"
        )

    print("\n--- +/-20% PARAMETER PERTURBATION CHECK (k in {77, 96, 115} x tau_in in {1.00, 1.25, 1.50}) ---")
    for s_lbl, i0, i1 in [("Validation(20%)", i_val, i_tst), ("Final Test(20%)", i_tst, T)]:
        shs, rts = [], []
        for kk in (77, 96, 115):
            sk = float(np.std(log_d_disc[kk:] - log_d_disc[:-kk]))
            for ti in (1.00, 1.25, 1.50):
                mm = eval_slice(a_mat, run_policy(X, sk, kk, ti, 0.0), i0, i1, COST_TX)
                shs.append(mm["sharpe"]); rts.append(mm["net_ret"])
        print(f"  {s_lbl:15s} (9 grids) | Sh min={min(shs):+5.2f}, med={np.median(shs):+5.2f}, max={max(shs):+5.2f} | %pos={(np.mean(np.array(rts)>0))*100:5.1f}% | Ret med={np.median(rts)*100:+6.2f}%")

    Path("/workspace/s55/blind_sequence_results.json").write_text(json.dumps(out_json, indent=2))
    print("\nSaved results to /workspace/s55/blind_sequence_results.json")


if __name__ == "__main__":
    main()
