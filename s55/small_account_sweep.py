#!/usr/bin/env python3
"""Small-Account Sweep ($150, $200, $250, $300, $350, $400, $450, $500) on 100% Real Kalshi Data.

Enforces REAL Kalshi whole-contract quantization (min_qty = 1.0 integer contracts on Crypto,
Metals & Indices; zero fractional contracts!), exact per-bar ask_open / bid_open fills,
real hourly funding settlements, and verified Kalshi FCM Tier-0 fees (12/2bp Crypto, 0.72/0.12bp Metals).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_live_s55 as CL
import kalshi_alpha_suite as KAS
import s55_champion_lab as CH
import s55_v2_lab as V2L
import sim_v2

SIZES = [150, 200, 250, 300, 350, 400, 450, 500]
FROZEN_C2_W = [
    (10 / 30, 0.08, False, True),
    (9 / 30,  0.12, True,  True),
    (6 / 30,  0.08, True,  True),
    (2 / 30,  0.12, False, False),
    (2 / 30,  0.15, True,  True),
    (1 / 30,  0.08, False, False),
]


def extract_subbook_weight_matrix(panel: dict, L_sig, S_sig, X_sig, score_sig, a: str, b: str, cfg: CH.ChampConfig, vol_lag: int = 0) -> pd.DataFrame:
    """Run one virtual sub-book on $100k reference equity to record exact causal target dollar weights W(t, j) at bar close."""
    dt = panel["dt"]
    tickers = panel["tickers"]
    n_t, n_c = len(dt), len(tickers)
    C, H, L = panel["C"], panel["H"], panel["L"]
    BO, AO, BC, AC = panel["BO"], panel["AO"], panel["BC"], panel["AC"]
    FR1H, VALID = panel["FR1H"], panel["VALID"]

    i0 = int(dt.searchsorted(pd.Timestamp(a, tz="UTC")))
    i1 = int(dt.searchsorted(pd.Timestamp(b, tz="UTC"), side="right")) - 1

    ret1 = np.zeros_like(C)
    ret1[1:] = np.where((C[:-1] > 0) & np.isfinite(C[:-1]) & np.isfinite(C[1:]), C[1:] / np.where(C[:-1] > 0, C[:-1], 1.0) - 1.0, np.nan)
    r_df = pd.DataFrame(ret1, index=dt)
    ann_vol = (r_df.rolling(72, min_periods=24).std() * np.sqrt(24.0 * 365.0)).values

    tkr_fees = np.array([KAS.fee_tier0(t)[0] / 1e4 for t in tickers])
    mkr_fees = np.array([KAS.fee_tier0(t)[1] / 1e4 for t in tickers])
    ref_eq = 100_000.0
    cash = ref_eq
    pos = np.zeros(n_c, dtype=int)
    qty = np.zeros(n_c, dtype=float)
    entry_px = np.zeros(n_c, dtype=float)
    entry_i = np.zeros(n_c, dtype=int)
    peak_ret = np.zeros(n_c, dtype=float)
    last_mk = np.zeros(n_c, dtype=float)
    cool_until = np.zeros(n_c, dtype=int)
    trade_fee = np.zeros(n_c, dtype=float)
    trade_fund = np.zeros(n_c, dtype=float)
    coin_hist: list[list[tuple[int, float]]] = [[] for _ in range(n_c)]
    pend_open: list[tuple[int, int, float, int]] = []
    pend_close: dict[int, str] = {}

    W_mat = np.zeros((i1 - i0 + 1, n_c), dtype=float)

    def mark_eq(i: int) -> float:
        eq = cash
        for j in range(n_c):
            if pos[j] != 0:
                if VALID[i, j]:
                    mk = float(BC[i, j]) if pos[j] > 0 else float(AC[i, j])
                    last_mk[j] = mk
                else:
                    mk = last_mk[j] if last_mk[j] > 0 else entry_px[j]
                eq += pos[j] * qty[j] * (mk - entry_px[j])
        return eq

    def close_pos(j: int, i: int, px: float, frate: float):
        nonlocal cash
        gross = pos[j] * qty[j] * (px - entry_px[j])
        fe = qty[j] * px * frate
        cash += gross - fe
        notional = qty[j] * entry_px[j]
        net = gross - trade_fee[j] - fe + trade_fund[j]
        coin_hist[j].append((i, net / notional if notional > 0 else 0.0))
        pos[j] = 0; qty[j] = 0.0; entry_px[j] = 0.0; peak_ret[j] = 0.0
        trade_fee[j] = 0.0; trade_fund[j] = 0.0
        cool_until[j] = i + cfg.cool

    for i in range(i0, i1 + 1):
        for j in list(pend_close.keys()):
            if pos[j] != 0 and VALID[i, j]:
                px = float(BO[i, j]) if pos[j] > 0 else float(AO[i, j])
                close_pos(j, i, px, tkr_fees[j])
                del pend_close[j]

        if pend_open:
            cur_eq = mark_eq(i)
            cur_gross = sum(qty[j] * (float(C[i, j]) if VALID[i, j] else last_mk[j]) for j in range(n_c) if pos[j] != 0)
            budget = max(0.0, cur_eq * cfg.max_gross_lev - cur_gross)
            slots_free = max(0, cfg.max_positions - int(np.sum(pos != 0)))
            cands = [(j, sd, sc) for (j, sd, sc, _) in pend_open if pos[j] == 0 and i >= cool_until[j] and VALID[i, j]]
            cands.sort(key=lambda x: -x[2])
            chosen = cands[:slots_free]
            if chosen and budget > 10.0:
                slot_base = (cur_eq * cfg.max_gross_lev) / cfg.max_positions
                tgts = []
                for j, sd, sc in chosen:
                    t_usd = slot_base
                    vi = i - vol_lag
                    if cfg.vol_scale and vi >= 0 and np.isfinite(ann_vol[vi, j]) and ann_vol[vi, j] > 0.05:
                        t_usd *= float(np.clip(0.65 / max(ann_vol[vi, j], 0.15), 0.55, 1.35))
                    if cfg.soft_bandit:
                        past = [r for (ci, r) in coin_hist[j] if (i - 1080) <= ci < i]
                        if len(past) >= 2:
                            t_usd *= 0.75 if sum(past) < 0 else 1.25
                    tgts.append(max(0.0, t_usd))
                tot_req = sum(tgts)
                sc_f = min(1.0, budget / tot_req) if tot_req > 0 else 0.0
                for (j, sd, sc), tgt in zip(chosen, tgts):
                    notional = tgt * sc_f
                    if notional < 10.0:
                        continue
                    sp_bp = (float(AO[i, j]) - float(BO[i, j])) / max(float(C[i, j]), 1e-9) * 1e4
                    if sp_bp > cfg.max_entry_spread_bp:
                        continue
                    px = float(AO[i, j]) if sd > 0 else float(BO[i, j])
                    frate = mkr_fees[j] if cfg.maker_first else tkr_fees[j]
                    q = notional / px
                    fe = q * px * frate
                    cash -= fe
                    pos[j] = sd; qty[j] = q; entry_px[j] = px; entry_i[j] = i; peak_ret[j] = 0.0
                    last_mk[j] = px; trade_fee[j] = fe; trade_fund[j] = 0.0
        pend_open = []

        for j in range(n_c):
            if pos[j] == 0:
                continue
            if VALID[i, j] and np.isfinite(C[i, j]) and FR1H[i, j] != 0.0:
                pay = -pos[j] * qty[j] * float(C[i, j]) * FR1H[i, j]
                trade_fund[j] += pay; cash += pay
            if VALID[i, j]:
                stop_fl = -cfg.hard_stop_pct
                if cfg.profit_lock:
                    if peak_ret[j] >= cfg.trail_trigger:
                        stop_fl = max(stop_fl, peak_ret[j] - cfg.trail_giveback)
                    elif peak_ret[j] >= cfg.be_trigger:
                        stop_fl = max(stop_fl, cfg.be_lock)
                hit = False
                if pos[j] > 0 and np.isfinite(L[i, j]) and float(L[i, j]) <= entry_px[j] * (1.0 + stop_fl):
                    hit = True; spx = min(float(BO[i, j]), entry_px[j] * (1.0 + stop_fl))
                elif pos[j] < 0 and np.isfinite(H[i, j]) and float(H[i, j]) >= entry_px[j] * (1.0 - stop_fl):
                    hit = True; spx = max(float(AO[i, j]), entry_px[j] * (1.0 - stop_fl))
                if hit:
                    close_pos(j, i, float(spx), tkr_fees[j])
                    continue
                mk_c = float(BC[i, j]) if pos[j] > 0 else float(AC[i, j])
                last_mk[j] = mk_c
                cr = pos[j] * (mk_c / entry_px[j] - 1.0)
                if cr > peak_ret[j]:
                    peak_ret[j] = cr

        # Record exact signed weight at bar i close (before next bar opens)
        eq_now = max(mark_eq(i), 1.0)
        for j in range(n_c):
            if pos[j] != 0:
                mk = last_mk[j] if last_mk[j] > 0 else entry_px[j]
                W_mat[i - i0, j] = (pos[j] * qty[j] * mk) / eq_now

        if i < i1:
            for j in range(n_c):
                if pos[j] != 0:
                    if i - entry_i[j] >= cfg.maxhold or X_sig[i, j]:
                        pend_close[j] = "exit"
                elif i >= cool_until[j] and VALID[i, j]:
                    if bool(L_sig[i, j]) != bool(S_sig[i, j]):
                        sc = float(score_sig[i, j]) if np.isfinite(score_sig[i, j]) else 0.0
                        pend_open.append((j, 1 if L_sig[i, j] else -1, sc, 0))

    return pd.DataFrame(W_mat, index=dt[i0:i1 + 1], columns=tickers)


def simulate_unified_integer_account(
    panel: dict,
    W_df: pd.DataFrame,
    start_eq: float,
    maker_first: bool = False,
    rebal_every: int = 1,
    min_delta_contracts: int = 1,
) -> tuple[pd.Series, dict]:
    """Execute ANY target weight matrix W_df on ONE real Kalshi account with STRICT whole-contract integers!

    - Zero fractional contracts (q in Z, |q| >= 1 or 0).
    - Enforces gross <= 1.0x equity strictly on integer contracts.
    - Uses exact per-bar ask_open / bid_open (taker) or touch-limit fill check (maker_first) + FCM Tier-0 fees.
    - Accrues exact real Kalshi hourly funding on actual integer contracts held.
    """
    dt = panel["dt"]
    tickers = panel["tickers"]
    n_c = len(tickers)
    C, H, L = panel["C"], panel["H"], panel["L"]
    BO, AO, BC, AC = panel["BO"], panel["AO"], panel["BC"], panel["AC"]
    FR1H, VALID = panel["FR1H"], panel["VALID"]

    W_aligned = W_df.reindex(index=dt, columns=tickers).fillna(0.0).values
    i0 = int(dt.searchsorted(W_df.index[0]))
    i1 = int(dt.searchsorted(W_df.index[-1]))

    tkr_fees = np.array([KAS.fee_tier0(t)[0] / 1e4 for t in tickers])
    mkr_fees = np.array([KAS.fee_tier0(t)[1] / 1e4 for t in tickers])

    cash = float(start_eq)
    qty = np.zeros(n_c, dtype=int)      # signed integer whole contracts!
    avg_px = np.zeros(n_c, dtype=float)
    last_mk = np.zeros(n_c, dtype=float)

    eq_vals, eq_ts = [], []
    n_fills = 0
    total_fees = 0.0
    total_fund = 0.0
    zero_rounded = 0

    def mark_eq(i: int) -> float:
        eq = cash
        for j in range(n_c):
            if qty[j] != 0:
                if VALID[i, j]:
                    mk = float(BC[i, j]) if qty[j] > 0 else float(AC[i, j])
                    last_mk[j] = mk
                else:
                    mk = last_mk[j] if last_mk[j] > 0 else avg_px[j]
                eq += qty[j] * (mk - avg_px[j])
        return eq

    for i in range(i0, i1 + 1):
        # 1. Execute target weight from previous bar close (i-1) at bar i open (strictly causal!)
        if i > i0 and ((i - i0) % rebal_every == 0):
            w_tgt = W_aligned[i - 1]
            cur_eq = max(mark_eq(i), 0.0)
            if cur_eq <= 1.0:
                break
            # Compute target integer contracts for every valid ticker
            q_tgt = qty.copy()
            for j in range(n_c):
                if not VALID[i, j]:
                    continue
                px_ref = float(AO[i, j]) if w_tgt[j] > 0 else (float(BO[i, j]) if w_tgt[j] < 0 else float(C[i, j]))
                if px_ref <= 0 or not np.isfinite(px_ref):
                    continue
                tgt_usd = w_tgt[j] * cur_eq
                q_raw = int(round(tgt_usd / px_ref))
                if abs(w_tgt[j]) > 0.02 and q_raw == 0:
                    zero_rounded += 1
                q_tgt[j] = q_raw

            # Enforce strict 1.0x gross notional cap on integer contracts
            gross_int = sum(abs(q_tgt[j]) * (float(C[i, j]) if VALID[i, j] else max(last_mk[j], avg_px[j])) for j in range(n_c))
            while gross_int > cur_eq * 1.0001:
                # Trim 1 contract from the largest dollar position
                j_max = max(range(n_c), key=lambda k: abs(q_tgt[k]) * (float(C[i, k]) if VALID[i, k] else max(last_mk[k], avg_px[k])))
                if q_tgt[j_max] == 0:
                    break
                q_tgt[j_max] -= int(np.sign(q_tgt[j_max]))
                gross_int = sum(abs(q_tgt[j]) * (float(C[i, j]) if VALID[i, j] else max(last_mk[j], avg_px[j])) for j in range(n_c))

            # Execute integer contract deltas
            for j in range(n_c):
                dq = int(q_tgt[j] - qty[j])
                if abs(dq) < min_delta_contracts or not VALID[i, j]:
                    continue
                # Determine fill price & fee (maker_first uses passive touch if touched, else fallback taker!)
                if maker_first:
                    if dq > 0:
                        lim = float(BO[i, j])
                        if np.isfinite(L[i, j]) and float(L[i, j]) <= lim:
                            px, frate = lim, mkr_fees[j]
                        else:
                            px, frate = float(AO[i, j]), tkr_fees[j]
                    else:
                        lim = float(AO[i, j])
                        if np.isfinite(H[i, j]) and float(H[i, j]) >= lim:
                            px, frate = lim, mkr_fees[j]
                        else:
                            px, frate = float(BO[i, j]), tkr_fees[j]
                else:
                    px = float(AO[i, j]) if dq > 0 else float(BO[i, j])
                    frate = tkr_fees[j]

                # Realize PnL on closing / flipping portion
                old_q = int(qty[j])
                new_q = old_q + dq
                if old_q != 0 and (np.sign(dq) != np.sign(old_q)):
                    closed_q = min(abs(old_q), abs(dq))
                    cash += np.sign(old_q) * closed_q * (px - avg_px[j])
                # Update avg_px
                if new_q == 0:
                    avg_px[j] = 0.0
                elif old_q == 0 or (np.sign(new_q) != np.sign(old_q)):
                    avg_px[j] = px
                elif np.sign(dq) == np.sign(old_q):
                    avg_px[j] = (abs(old_q) * avg_px[j] + abs(dq) * px) / abs(new_q)

                fe = abs(dq) * px * frate
                cash -= fe
                total_fees += fe
                qty[j] = new_q
                last_mk[j] = px
                n_fills += 1

        # 2. Funding accrual on integer contracts held
        for j in range(n_c):
            if qty[j] != 0 and VALID[i, j] and np.isfinite(C[i, j]) and FR1H[i, j] != 0.0:
                pay = -qty[j] * float(C[i, j]) * FR1H[i, j]
                cash += pay
                total_fund += pay

        # 3. Liquidate at end
        if i == i1:
            for j in range(n_c):
                if qty[j] != 0:
                    px = (float(BC[i, j]) if qty[j] > 0 else float(AC[i, j])) if VALID[i, j] else (last_mk[j] if last_mk[j] > 0 else avg_px[j])
                    cash += qty[j] * (px - avg_px[j])
                    fe = abs(qty[j]) * px * tkr_fees[j]
                    cash -= fe; total_fees += fe
                    qty[j] = 0; avg_px[j] = 0.0

        eq_ts.append(dt[i])
        eq_vals.append(mark_eq(i))

    eq = pd.Series(eq_vals, index=pd.DatetimeIndex(eq_ts))
    return eq, {"fills": n_fills, "fees_usd": round(total_fees, 2), "fund_usd": round(total_fund, 2), "zero_rounded": zero_rounded}


def eval_curve(eq: pd.Series, start_eq: float, common: pd.DatetimeIndex) -> dict:
    sd = eq.resample("1D").last().reindex(common).ffill().bfill()
    r = sd.pct_change().dropna().values
    dd = float(np.max(1.0 - sd.values / np.maximum.accumulate(sd.values)))
    sh = float(np.mean(r) / (np.std(r, ddof=1) + 1e-12) * math.sqrt(365))
    end_usd = float(sd.iloc[-1])
    ret_pct = (end_usd / start_eq - 1.0) * 100.0
    sd_o = sd.loc["2026-10-01":]
    oos_pct = (float(sd_o.iloc[-1] / sd_o.iloc[0]) - 1.0) * 100.0
    return {
        "start_usd": start_eq,
        "end_usd": round(end_usd, 2),
        "profit_usd": round(end_usd - start_eq, 2),
        "ret_pct": round(ret_pct, 1),
        "oos_pct": round(oos_pct, 1),
        "max_dd": round(dd * 100.0, 1),
        "sharpe": round(sh, 2),
    }


def main():
    orig_fee = KAS.fee_tier0
    # Verified Kalshi FCM Tier-0 fees (12/2bp Crypto & Equities; 0.72/0.12bp Metals & Indices)
    KAS.fee_tier0 = lambda tk: (0.72, 0.12, False) if tk in (KAS.METALS_4 + KAS.INDICES_2) else (12.0, 2.0, tk in KAS.EQUITIES_8)

    G = json.loads(Path("/workspace/s55/genome.json").read_text())
    a, b = "2026-06-08", "2026-12-02"
    common = pd.date_range(a, b, freq="1D", tz="UTC")

    p10 = KAS.load_bidask_panel(CL.LIVE_TOP10)
    L10, S10, X10, _ = sim_v2.extract_s55_signals(p10, G)
    sc10 = np.where(np.isfinite(p10["fr24"]), np.abs(p10["fr24"]), 0.0)

    p14 = KAS.load_bidask_panel(CH.CORE_14)
    L14, S14, X14, _ = sim_v2.extract_s55_signals(p14, G)
    sc14 = np.where(np.isfinite(p14["fr24"]), np.abs(p14["fr24"]), 0.0)

    # Full 23-market panel for S7 Unified Single-Account (19 Crypto + 4 Metals)
    s7_tickers = sorted(set(KAS.CRYPTO_19 + KAS.METALS_4))
    p_s7 = KAS.load_bidask_panel(s7_tickers)
    p19 = KAS.load_bidask_panel(KAS.CRYPTO_19)
    pm4 = KAS.load_bidask_panel(KAS.METALS_4)

    # Precompute C2 combined target weight matrix (Taker & Maker) once!
    W_c2_tkr = None
    W_c2_mkr = None
    for w, stp, pl, vs in FROZEN_C2_W:
        wt = extract_subbook_weight_matrix(p10, L10, S10, X10, sc10, a, b, CH.ChampConfig(max_positions=4, hard_stop_pct=stp, profit_lock=pl, vol_scale=vs, maker_first=False, soft_bandit=True))
        wm = extract_subbook_weight_matrix(p10, L10, S10, X10, sc10, a, b, CH.ChampConfig(max_positions=4, hard_stop_pct=stp, profit_lock=pl, vol_scale=vs, maker_first=True, soft_bandit=True))
        W_c2_tkr = w * wt if W_c2_tkr is None else W_c2_tkr + w * wt
        W_c2_mkr = w * wm if W_c2_mkr is None else W_c2_mkr + w * wm

    # Precompute S7 combined weight matrix (45% C2_Taker + 30% XS Carry + 25% Metals from Sep 12; 60/40 prior)
    W_xs_raw = V2L.build_xs_carry_mom_weights(p19, k=4)
    a7 = 1.0 - 0.5 ** (1.0 / (7 * 24.0))
    W_xs7 = np.zeros_like(W_xs_raw)
    for i in range(1, len(W_xs_raw)):
        W_xs7[i] = (1.0 - a7) * W_xs7[i - 1] + a7 * W_xs_raw[i]
        g = np.sum(np.abs(W_xs7[i]))
        if g > 1.0:
            W_xs7[i] /= g
    df_xs = pd.DataFrame(W_xs7, index=p19["dt"], columns=p19["tickers"]).reindex(index=W_c2_tkr.index, columns=s7_tickers).fillna(0.0)
    df_met = pd.DataFrame(KAS.build_metals_trend_carry_weights(pm4), index=pm4["dt"], columns=pm4["tickers"]).reindex(index=W_c2_tkr.index, columns=s7_tickers).fillna(0.0)
    df_c2_s7 = W_c2_tkr.reindex(index=W_c2_tkr.index, columns=s7_tickers).fillna(0.0)
    has_m = (W_c2_tkr.index >= pd.Timestamp("2026-09-12", tz="UTC")).astype(float)[:, None]
    W_s7 = pd.DataFrame(
        has_m * (0.45 * df_c2_s7.values + 0.30 * df_xs.values + 0.25 * df_met.values) +
        (1.0 - has_m) * (0.60 * df_c2_s7.values + 0.40 * df_xs.values),
        index=W_c2_tkr.index, columns=s7_tickers,
    )

    strats = [
        "C2_Unified_Taker",
        "C2_Unified_Maker",
        "C2_NaiveSplit6_Taker",
        "S7_3Sleeve_Unified",
        "C4_Core14_Maker",
        "C1_Structural_Maker",
        "LIVE_S55_Current",
        "S55_NoStop_Raw",
    ]
    results = {s: {} for s in strats}
    curves_150 = {}
    curves_500 = {}

    for E in SIZES:
        # 1. C2 Unified Single-Account (Taker & Maker)
        eq_c2t, m_c2t = simulate_unified_integer_account(p10, W_c2_tkr, E, maker_first=False, rebal_every=1)
        results["C2_Unified_Taker"][E] = {**eval_curve(eq_c2t, E, common), **m_c2t}

        eq_c2m, m_c2m = simulate_unified_integer_account(p10, W_c2_mkr, E, maker_first=True, rebal_every=1)
        results["C2_Unified_Maker"][E] = {**eval_curve(eq_c2m, E, common), **m_c2m}

        # 1c. C2 Naive Split into 6 separate sub-accounts (shows why netting matters at $150!)
        eq_split = None
        for w, stp, pl, vs in FROZEN_C2_W:
            _, eq_b, _ = CH.run_champ_slots(p10, L10, S10, X10, sc10, a, b, CH.ChampConfig(start_eq=E * w, max_positions=4, hard_stop_pct=stp, profit_lock=pl, vol_scale=vs, maker_first=False, soft_bandit=True))
            sd = eq_b.resample("1D").last().reindex(common).ffill().bfill()
            eq_split = sd if eq_split is None else eq_split + sd
        results["C2_NaiveSplit6_Taker"][E] = eval_curve(eq_split, E, common)

        # 2. S7 Unified Single-Account (daily rebalance on whole contracts!)
        eq_s7, m_s7 = simulate_unified_integer_account(p_s7, W_s7, E, maker_first=True, rebal_every=6)
        results["S7_3Sleeve_Unified"][E] = {**eval_curve(eq_s7, E, common), **m_s7}

        # 3. C4 Core-14 Multi-Asset (5 slots, whole contracts)
        _, eq_c4, _ = CH.run_champ_slots(p14, L14, S14, X14, sc14, a, b, CH.ChampConfig(start_eq=E, max_positions=5, hard_stop_pct=0.12, profit_lock=True, vol_scale=True, maker_first=True, soft_bandit=True))
        results["C4_Core14_Maker"][E] = eval_curve(eq_c4, E, common)

        # 4. C1 Structural Maker (4 slots, whole contracts)
        _, eq_c1, _ = CH.run_champ_slots(p10, L10, S10, X10, sc10, a, b, CH.ChampConfig(start_eq=E, max_positions=4, hard_stop_pct=0.12, profit_lock=True, vol_scale=True, maker_first=True, soft_bandit=False))
        results["C1_Structural_Maker"][E] = eval_curve(eq_c1, E, common)

        # 5. LIVE S55 Current (4 slots, 15% stop, Taker, whole contracts)
        _, eq_lv, _ = CH.run_champ_slots(p10, L10, S10, X10, sc10, a, b, CH.ChampConfig(start_eq=E, max_positions=4, hard_stop_pct=0.15, profit_lock=False, vol_scale=False, maker_first=False, soft_bandit=False))
        results["LIVE_S55_Current"][E] = eval_curve(eq_lv, E, common)

        # 6. S55 No Stop (4 slots, Taker, whole contracts)
        _, eq_ns, _ = CH.run_champ_slots(p10, L10, S10, X10, sc10, a, b, CH.ChampConfig(start_eq=E, max_positions=4, hard_stop_pct=9.99, profit_lock=False, vol_scale=False, maker_first=False, soft_bandit=False))
        results["S55_NoStop_Raw"][E] = eval_curve(eq_ns, E, common)

        if E == 150:
            for k, eq_s in [("C2_Unified_Taker", eq_c2t), ("C2_Unified_Maker", eq_c2m), ("C2_NaiveSplit6_Taker", eq_split), ("S7_3Sleeve_Unified", eq_s7), ("C4_Core14_Maker", eq_c4), ("C1_Structural_Maker", eq_c1), ("LIVE_S55_Current", eq_lv)]:
                curves_150[k] = [round(float(v), 2) for v in eq_s.resample("1D").last().reindex(common).ffill().bfill().values]
        if E == 500:
            for k, eq_s in [("C2_Unified_Taker", eq_c2t), ("C2_Unified_Maker", eq_c2m), ("C2_NaiveSplit6_Taker", eq_split), ("S7_3Sleeve_Unified", eq_s7), ("C4_Core14_Maker", eq_c4), ("C1_Structural_Maker", eq_c1), ("LIVE_S55_Current", eq_lv)]:
                curves_500[k] = [round(float(v), 2) for v in eq_s.resample("1D").last().reindex(common).ffill().bfill().values]

    KAS.fee_tier0 = orig_fee

    print("=" * 124)
    print("REAL KALSHI SMALL-ACCOUNT SWEEP ($150 to $500 · STRICT INTEGER CONTRACTS · FCM TIER-0 FEES · Jun 8 - Dec 2, 2026)")
    print("=" * 124)
    print("ENDING BALANCE ($USD) & NET RETURN (%):")
    hdr = f"{'Strategy':22s} | " + " | ".join(f"${E:3d} End (%)" for E in SIZES)
    print(hdr)
    print("-" * len(hdr))
    for s in strats:
        cells = [f"${results[s][E]['end_usd']:6.0f}({results[s][E]['ret_pct']:+4.0f}%)" for E in SIZES]
        print(f"{s:22s} | " + " | ".join(cells))

    print("\nMAX DRAWDOWN (%) ACROSS ACCOUNT SIZES:")
    print(f"{'Strategy':22s} | " + " | ".join(f"   ${E:3d} DD   " for E in SIZES))
    for s in strats:
        cells = [f"    {results[s][E]['max_dd']:5.1f}%   " for E in SIZES]
        print(f"{s:22s} | " + " | ".join(cells))

    print("\nSHARPE RATIO ACROSS ACCOUNT SIZES:")
    print(f"{'Strategy':22s} | " + " | ".join(f"   ${E:3d} Sh   " for E in SIZES))
    for s in strats:
        cells = [f"    {results[s][E]['sharpe']:+5.2f}    " for E in SIZES]
        print(f"{s:22s} | " + " | ".join(cells))

    payload = {
        "sizes": SIZES,
        "dates": [d.strftime("%m-%d") for d in common],
        "results": {s: {str(E): results[s][E] for E in SIZES} for s in strats},
        "curves_150": curves_150,
        "curves_500": curves_500,
    }
    Path("/workspace/s55/small_account_sweep.json").write_text(json.dumps(payload, indent=2))
    print("\nSaved /workspace/s55/small_account_sweep.json")


if __name__ == "__main__":
    main()
