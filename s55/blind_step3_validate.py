#!/usr/bin/env python3
"""Domain-Blind Validation Suite (STRICTLY DISCOVERY 60% + VALIDATION 20% — TEST 20% QUARANTINED).

Evaluates 3 pre-registered parsimonious hysteresis policies pi_t in {-1, 0, +1}
executed at a_{t+1} with transaction cost 0.0005 * |pi_t - pi_{t-1}| against:
  1. Constant pi_t = +1 baseline.
  2. 500-draw block sign-flipped null (block=24, preserving cross-sequence correlation & vol clustering).
  3. +/-20% parameter perturbation grids.
  4. 4 chronological Validation sub-periods + per-sequence consistency (out of 15 sequences).
"""
from __future__ import annotations

import math
import numpy as np
from blind_step1_discover import load_blind_tensor, COST_TX


def run_negdiff_hysteresis(X: np.ndarray, sigma_k: float, k: int, tau_in: float, tau_out: float) -> np.ndarray:
    """Strictly causal policy pi_t in {-1, 0, +1} on (T, M, 5) using only ending value d_t."""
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


def eval_policy_slice(a_mat: np.ndarray, pi_full: np.ndarray, i0: int, i1: int, cost_tx: float = COST_TX) -> dict:
    """Exact log-wealth evaluation on slice [i0, i1), starting flat at i0 and closing at i1-1."""
    # Decisions at t in [i0, i1 - 3] execute at a_{t+1} and earn (a_{t+2}/a_{t+1} - 1)
    pi = pi_full[i0:i1 - 2].copy()
    g = (a_mat[i0 + 2:i1] / a_mat[i0 + 1:i1 - 1]) - 1.0
    T_s, M = pi.shape
    prev = np.vstack([np.zeros((1, M)), pi[:-1]])
    dw = np.abs(pi - prev)

    # Portfolio equal-weight step return across all M sequences
    step_r = np.mean(pi * g - cost_tx * dw, axis=1)
    end_dw = np.abs(pi[-1])
    step_r[-1] -= float(np.mean(end_dw) * cost_tx)

    log_w = float(np.sum(np.log(np.maximum(1.0 + step_r, 1e-12))))
    eq = np.exp(np.r_[0.0, np.cumsum(np.log(np.maximum(1.0 + step_r, 1e-12)))])
    max_dd = float(np.max(1.0 - eq / np.maximum.accumulate(eq)))
    sd = float(np.std(step_r, ddof=1))
    sharpe = (float(np.mean(step_r)) / sd * math.sqrt(8760.0)) if sd > 1e-12 else 0.0

    # Trade count (number of non-zero entry events across all M sequences) & turnover
    entries = ((pi != 0.0) & ((prev == 0.0) | (np.sign(pi) != np.sign(prev)))).sum()
    tot_to = float(np.sum(dw) + np.sum(end_dw)) / M  # total round-trip turnover per sequence over slice
    to_per_day = float(np.mean(np.mean(dw, axis=1)) * 24.0)

    # Per-sequence net log-wealth (how many of M=15 sequences are individually positive?)
    seq_r = pi * g - cost_tx * dw
    seq_r[-1] -= end_dw * cost_tx
    seq_lw = np.sum(np.log(np.maximum(1.0 + seq_r, 1e-12)), axis=0)
    n_seq_pos = int(np.sum(seq_lw > 0.0))

    return {
        "log_w": log_w, "net_ret": math.exp(log_w) - 1.0, "sharpe": sharpe, "max_dd": max_dd,
        "turnover_total": tot_to, "to_per_24": to_per_day, "n_trades": int(entries),
        "occ": float(np.mean(np.abs(pi))), "n_seq_pos": n_seq_pos,
        "step_r": step_r, "pi_slice": pi, "g_slice": g, "dw_slice": dw, "end_dw": end_dw,
    }


def block_signflip_null(res: dict, block: int = 24, n_sims: int = 500, seed: int = 42, cost_tx: float = COST_TX) -> dict:
    """Block sign-flip null on the policy's position blocks (preserves occupancy, turnover, cross-seq corr, vol clustering)."""
    rng = np.random.default_rng(seed)
    pi = res["pi_slice"]
    g = res["g_slice"]
    T_s, M = pi.shape
    nb = (T_s + block - 1) // block
    sh_null, lw_null = [], []
    # Also run circular time-shift null (shifts policy relative to returns by random offset >= 168!)
    sh_shift, lw_shift = [], []
    for _ in range(n_sims):
        # 1. Block sign-flip of policy vector pi (flips entire cross-sequence vector per block)
        flips = rng.choice([-1.0, 1.0], size=nb)
        f_vec = np.repeat(flips, block)[:T_s, None]
        pi_f = pi * f_vec
        prev_f = np.vstack([np.zeros((1, M)), pi_f[:-1]])
        dw_f = np.abs(pi_f - prev_f)
        r_f = np.mean(pi_f * g - cost_tx * dw_f, axis=1)
        r_f[-1] -= float(np.mean(np.abs(pi_f[-1])) * cost_tx)
        lw_null.append(float(np.sum(np.log(np.maximum(1.0 + r_f, 1e-12)))))
        sd_f = float(np.std(r_f, ddof=1))
        sh_null.append((float(np.mean(r_f)) / sd_f * math.sqrt(8760.0)) if sd_f > 1e-12 else 0.0)

        # 2. Circular time-shift null (preserves EXACT turnover, EXACT autocorrelation of pi, EXACT return structure!)
        shift = int(rng.integers(168, T_s - 168))
        pi_s = np.roll(pi, shift, axis=0)
        prev_s = np.vstack([np.zeros((1, M)), pi_s[:-1]])
        dw_s = np.abs(pi_s - prev_s)
        r_s = np.mean(pi_s * g - cost_tx * dw_s, axis=1)
        r_s[-1] -= float(np.mean(np.abs(pi_s[-1])) * cost_tx)
        lw_shift.append(float(np.sum(np.log(np.maximum(1.0 + r_s, 1e-12)))))
        sd_s = float(np.std(r_s, ddof=1))
        sh_shift.append((float(np.mean(r_s)) / sd_s * math.sqrt(8760.0)) if sd_s > 1e-12 else 0.0)

    sh_null, lw_null = np.array(sh_null), np.array(lw_null)
    sh_shift, lw_shift = np.array(sh_shift), np.array(lw_shift)
    return {
        "sf_sh_mean": float(np.mean(sh_null)), "sf_sh_p95": float(np.quantile(sh_null, 0.95)),
        "sf_p_sh": float((np.sum(sh_null >= res["sharpe"]) + 1) / (n_sims + 1)),
        "sf_p_lw": float((np.sum(lw_null >= res["log_w"]) + 1) / (n_sims + 1)),
        "cs_sh_mean": float(np.mean(sh_shift)), "cs_sh_p95": float(np.quantile(sh_shift, 0.95)),
        "cs_p_sh": float((np.sum(sh_shift >= res["sharpe"]) + 1) / (n_sims + 1)),
        "cs_p_lw": float((np.sum(lw_shift >= res["log_w"]) + 1) / (n_sims + 1)),
    }


def fmt(name: str, m: dict) -> str:
    return (
        f"  {name:26s} | Ret {m['net_ret']*100:+6.2f}% (LogW {m['log_w']:+6.3f}) | Sh {m['sharpe']:+5.2f} | "
        f"DD {m['max_dd']*100:5.2f}% | TO/24 {m['to_per_24']:4.2f} | Tr {m['n_trades']:4d} | Occ {m['occ']*100:4.1f}% | {m['n_seq_pos']:2d}/15 seq+"
    )


def main():
    X, i_val, i_tst = load_blind_tensor()
    # HARD QUARANTINE: physically drop final 20% test set!
    X_dv = X[:i_tst].copy()
    assert X_dv.shape[0] == i_tst < X.shape[0]
    a_dv = X_dv[:, :, 0]
    d_disc = X_dv[:i_val, :, 3]
    log_d_disc = np.log(d_disc)

    # Frozen Discovery standard deviations for each lag k
    def disc_sd(k: int) -> float:
        return float(np.std(log_d_disc[k:] - log_d_disc[:-k]))

    print("=" * 118)
    print(f"BLIND VALIDATION (DISCOVERY [0,{i_val}) vs VALIDATION [{i_val},{i_tst}) — FINAL TEST QUARANTINED)")
    print(f"Cost = {COST_TX:.4f} * |pi_t - pi_{{t-1}}| | Execution at a_{{t+1}}")
    print("=" * 118)

    pi_const = np.ones((i_tst, X_dv.shape[1]), dtype=float)
    cands = [
        ("C1: -diff_96 (1.50/0.25)", 96, 1.50, 0.25),
        ("C2: -diff_96 (1.25/0.00)", 96, 1.25, 0.00),
        ("C3: -diff_24 (1.25/0.00)", 24, 1.25, 0.00),
    ]

    print("\n--- DISCOVERY (60%, t in [340, 10093)) ---")
    print(fmt("Const pi = +1 baseline", eval_policy_slice(a_dv, pi_const, 340, i_val)))
    pis = {}
    for name, k, tin, tout in cands:
        pis[name] = run_negdiff_hysteresis(X_dv, disc_sd(k), k, tin, tout)
        print(fmt(name, eval_policy_slice(a_dv, pis[name], 340, i_val)))

    print("\n--- VALIDATION (20%, t in [10093, 13457)) ---")
    bh_v = eval_policy_slice(a_dv, pi_const, i_val, i_tst)
    print(fmt("Const pi = +1 baseline", bh_v))
    val_res = {}
    for name, k, tin, tout in cands:
        val_res[name] = eval_policy_slice(a_dv, pis[name], i_val, i_tst)
        print(fmt(name, val_res[name]))

    print("\n--- VALIDATION GROSS (0 bp) vs NET (5 bp) CHECK ---")
    for name, k, tin, tout in cands:
        m0 = eval_policy_slice(a_dv, pis[name], i_val, i_tst, cost_tx=0.0)
        m5 = val_res[name]
        print(f"  {name:26s} | Gross(0bp): Ret={m0['net_ret']*100:+6.2f}%, Sh={m0['sharpe']:+5.2f} | Net(5bp): Ret={m5['net_ret']*100:+6.2f}%, Sh={m5['sharpe']:+5.2f}")

    print("\n--- NULL HYPOTHESIS TESTS ON VALIDATION (500 BLOCK SIGN-FLIP & 500 CIRCULAR SHIFT SIMS) ---")
    for name, k, tin, tout in cands:
        nb = block_signflip_null(val_res[name], block=24, n_sims=500, seed=42)
        print(
            f"  {name:26s} | Obs Sh={val_res[name]['sharpe']:+5.2f} | "
            f"SignFlip mean={nb['sf_sh_mean']:+5.2f} p95={nb['sf_sh_p95']:+5.2f} (p_Sh={nb['sf_p_sh']:.3f}, p_LW={nb['sf_p_lw']:.3f}) | "
            f"CircShift mean={nb['cs_sh_mean']:+5.2f} p95={nb['cs_sh_p95']:+5.2f} (p_Sh={nb['cs_p_sh']:.3f})"
        )

    print("\n--- +/-20% PARAMETER PERTURBATION TEST ON VALIDATION ---")
    for name, k0, tin0, tout0 in cands:
        ks = sorted({max(2, int(round(k0 * m))) for m in (0.8, 1.0, 1.2)})
        tins = [round(tin0 * m, 3) for m in (0.8, 1.0, 1.2)]
        touts = [0.0] if tout0 == 0.0 else [round(tout0 * m, 3) for m in (0.8, 1.0, 1.2)]
        shs, rts = [], []
        for kk in ks:
            sk = disc_sd(kk)
            for ti in tins:
                for to in touts:
                    m = eval_policy_slice(a_dv, run_negdiff_hysteresis(X_dv, sk, kk, ti, to), i_val, i_tst)
                    shs.append(m["sharpe"]); rts.append(m["net_ret"])
        print(f"  {name:26s} ({len(shs):2d} grids) | Sh min={min(shs):+5.2f}, med={np.median(shs):+5.2f}, max={max(shs):+5.2f} | %pos={(np.mean(np.array(rts)>0))*100:5.1f}% | Ret med={np.median(rts)*100:+6.2f}%")

    print("\n--- VALIDATION CHRONOLOGICAL STABILITY (4 EQUAL QUARTERS OF VALIDATION) ---")
    cuts = np.linspace(i_val, i_tst, 5, dtype=int)
    for name, pi_m in [("Const pi = +1 baseline", pi_const)] + [(n, pis[n]) for n, _, _, _ in cands]:
        cells, npos = [], 0
        for q in range(4):
            mq = eval_policy_slice(a_dv, pi_m, int(cuts[q]), int(cuts[q + 1]))
            if mq["net_ret"] > 0:
                npos += 1
            cells.append(f"Q{q+1}:{mq['net_ret']*100:+5.1f}%(Sh{mq['sharpe']:+4.1f})")
        print(f"  {name:26s} | " + " | ".join(cells) + f" | {npos}/4 pos")


if __name__ == "__main__":
    main()
