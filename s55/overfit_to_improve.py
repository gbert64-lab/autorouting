"""Empirical Lab: Can Deliberate Overfitting Improve a Non-Overfit Base Trader?

Tests 4 principled "overfit-to-improve" paradigms on LIVE_S55_Top10_4slot using 100% real Kalshi
production data (exact ask_open/bid_open, Tier-0 fees, strict causal Train Jun8-Sep30 -> OOS Oct1-Dec2):

  Exp 1: Train-Only Oracle / Overfit Ceiling Diagnostic (where does LIVE_S55 actually leak edge?)
  Exp 2: Single Overfit Winner vs. Bagged Ensemble of 30 Bootstrapped Overfit Configs (Breiman Bagging)
  Exp 3: Purged Walk-Forward Meta-Labeling (raw overfit filter vs. shrunk bagged meta-sizer)
  Exp 4: Rolling Local Overfit / Online Shrinkage Bandit (aggressive chase vs. shrunk tilt)

Research only; zero live orders. Generates s55/overfit_to_improve.json & s55/overfit_to_improve.png.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_live_s55 as CL
import kalshi_alpha_suite as KAS
import sim_v2

ROOT = Path(__file__).resolve().parent


def score_cfg(panel, L, S, X, sc, wa, wb, max_pos=4, cool=24, maxhold=168, stop=0.15, trail=None, vol_scale=False, maker=False):
    tr, eq, meta = KAS.run_slots_bidask(
        panel, L, S, X, sc, wa, wb,
        KAS.BidAskConfig(
            start_eq=10_000.0, max_positions=max_pos, max_gross_lev=1.0,
            cool=cool, maxhold=maxhold, max_entry_spread_bp=15.0,
            hard_stop_pct=stop, trail_atr_mult=trail, vol_scale=vol_scale, maker_first=maker,
        ),
    )
    ev = sim_v2.evaluate_equity(eq, panel, 10_000.0, n_trials_study=8, n_trials_cum=1000)
    return tr, eq, ev, meta


def exp1_oracle_and_naive_transfer(panel, L, S, X, sc):
    """Deliberately overfit individual levers on Train ONLY to see (a) where edge leaks, (b) what transfers OOS."""
    tr_base_trn, _, ev_base_trn, _ = score_cfg(panel, L, S, X, sc, "2026-06-08", "2026-09-30")
    tr_base_oos, eq_base_oos, ev_base_oos, _ = score_cfg(panel, L, S, X, sc, "2026-10-01", "2026-12-02")

    # 1a. Hindsight oracle ceilings on Train trades (diagnostic only — impossible to trade!)
    # How much PnL was left on the table by bad trades (entry oracle) vs peak-exit (exit oracle)?
    win_only_trn = float(tr_base_trn[tr_base_trn["net"] > 0]["net"].sum())
    lose_only_trn = float(tr_base_trn[tr_base_trn["net"] < 0]["net"].sum())
    # Intrabar max favorable excursion (MFE) on Train trades
    H, Lo = panel["H"], panel["L"]
    tks = panel["tickers"]
    mfe_sum = 0.0
    for _, row in tr_base_trn.iterrows():
        j = tks.index(row["mkt"])
        i0, i1 = int(row["open_i"]), int(row["close_i"])
        if row["side"] == "long":
            best = float(np.nanmax(H[i0:i1 + 1, j]))
            mfe = (best / row["entry"] - 1.0) * row["notional"]
        else:
            best = float(np.nanmin(Lo[i0:i1 + 1, j]))
            mfe = (1.0 - best / row["entry"]) * row["notional"]
        mfe_sum += max(mfe, row["net"])

    # 1b. Overfit coin selection on Train ONLY (drop all Train-negative coins!) -> test on OOS
    by_coin_trn = tr_base_trn.groupby("mkt")["net"].sum()
    good_coins_trn = set(by_coin_trn[by_coin_trn > 0].index)
    bad_coins_trn = sorted(set(tks) - good_coins_trn)
    mask_good = np.array([t in good_coins_trn for t in tks])[None, :]
    _, _, ev_coin_trn, _ = score_cfg(panel, L & mask_good, S & mask_good, X, sc, "2026-06-08", "2026-09-30")
    _, eq_coin_oos, ev_coin_oos, _ = score_cfg(panel, L & mask_good, S & mask_good, X, sc, "2026-10-01", "2026-12-02")

    # 1c. Overfit stop/maxhold/trail on Train ONLY -> test on OOS
    grid = []
    for stop in (0.06, 0.10, 0.15, 0.25, None):
        for mh in (72, 120, 168, 240):
            for trail in (None, 3.0, 5.0):
                for vs in (False, True):
                    _, _, ev_t, _ = score_cfg(panel, L, S, X, sc, "2026-06-08", "2026-09-30", maxhold=mh, stop=stop, trail=trail, vol_scale=vs)
                    grid.append({"stop": stop, "maxhold": mh, "trail": trail, "vol_scale": vs, "trn_sh": ev_t["sharpe_ann"], "trn_ret": ev_t["ret_pct"], "trn_dd": ev_t["max_dd_pct"]})
    grid.sort(key=lambda g: g["trn_sh"], reverse=True)
    best_overfit = grid[0]
    _, eq_ov_oos, ev_ov_oos, _ = score_cfg(
        panel, L, S, X, sc, "2026-10-01", "2026-12-02",
        maxhold=best_overfit["maxhold"], stop=best_overfit["stop"], trail=best_overfit["trail"], vol_scale=best_overfit["vol_scale"],
    )

    return {
        "base_trn": {"ret": ev_base_trn["ret_pct"], "sh": ev_base_trn["sharpe_ann"], "dd": ev_base_trn["max_dd_pct"]},
        "base_oos": {"ret": ev_base_oos["ret_pct"], "sh": ev_base_oos["sharpe_ann"], "dd": ev_base_oos["max_dd_pct"]},
        "oracle_train_diagnostics": {
            "actual_train_net_usd": round(float(tr_base_trn["net"].sum()), 1),
            "perfect_entry_filter_usd": round(win_only_trn, 1),
            "avoided_losers_usd": round(-lose_only_trn, 1),
            "perfect_mfe_exit_usd": round(mfe_sum, 1),
        },
        "overfit_coin_drop": {
            "dropped_on_train": bad_coins_trn,
            "trn": {"ret": ev_coin_trn["ret_pct"], "sh": ev_coin_trn["sharpe_ann"], "dd": ev_coin_trn["max_dd_pct"]},
            "oos": {"ret": ev_coin_oos["ret_pct"], "sh": ev_coin_oos["sharpe_ann"], "dd": ev_coin_oos["max_dd_pct"]},
        },
        "single_overfit_winner": {
            "params": best_overfit,
            "oos": {"ret": ev_ov_oos["ret_pct"], "sh": ev_ov_oos["sharpe_ann"], "dd": ev_ov_oos["max_dd_pct"]},
        },
        "grid_all": grid,
        "curves_oos": {"base": eq_base_oos, "coin_drop": eq_coin_oos, "single_overfit": eq_ov_oos},
    }


def exp2_bagged_overfit_ensemble(panel, L, S, X, sc, grid_candidates):
    """Breiman Bagging: intentionally overfit 30 models on 30 block-bootstrapped Train windows, then average OOS!"""
    # Precompute daily returns on Train AND OOS for top-40 diverse parameter configs so bootstrapping is instant!
    # Use a diverse discrete pool of 36 configs (stop x maxhold x trail x vol_scale)
    pool = []
    for stop in (0.08, 0.12, 0.15, 0.25):
        for mh in (72, 120, 168):
            for trail in (None, 4.0):
                for vs in (False, True):
                    _, eq_t, ev_t, _ = score_cfg(panel, L, S, X, sc, "2026-06-08", "2026-09-30", maxhold=mh, stop=stop, trail=trail, vol_scale=vs)
                    _, eq_o, ev_o, _ = score_cfg(panel, L, S, X, sc, "2026-10-01", "2026-12-02", maxhold=mh, stop=stop, trail=trail, vol_scale=vs)
                    rt = eq_t.resample("1D").last().pct_change().dropna().values
                    ro = eq_o.resample("1D").last().pct_change().dropna()
                    pool.append({"cfg": (stop, mh, trail, vs), "rt": rt, "ro": ro, "eq_o": eq_o.resample("1D").last(), "trn_sh": ev_t["sharpe_ann"], "oos_sh": ev_o["sharpe_ann"]})

    # Draw 30 block-bootstraps (10-day blocks) of Train days; pick the #1 overfit winner on EACH bootstrap!
    rng = np.random.default_rng(42)
    n_days = len(pool[0]["rt"])
    block = 10
    n_blocks = (n_days + block - 1) // block
    chosen_idx = []
    for _ in range(30):
        starts = rng.integers(0, max(1, n_days - block), size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n_days]
        best_j = -1
        best_sh = -1e9
        for j, item in enumerate(pool):
            r = item["rt"][idx]
            sd = float(np.std(r, ddof=1))
            sh = (float(np.mean(r)) / sd * math.sqrt(365.0)) if sd > 1e-12 else -99.0
            if sh > best_sh:
                best_sh = sh
                best_j = j
        chosen_idx.append(best_j)

    # Ensemble OOS daily return = equal-weight average across the 30 bootstrapped overfit winners!
    oos_mat = pd.concat([pool[j]["ro"].rename(f"b{k}") for k, j in enumerate(chosen_idx)], axis=1)
    bag_ret = oos_mat.mean(axis=1)
    bag_eq = pd.Series(10_000.0 * np.cumprod(1.0 + bag_ret.values), index=bag_ret.index)
    # Prepend day 0
    bag_eq_full = pd.concat([pd.Series([10_000.0], index=[pool[0]["eq_o"].index[0]]), bag_eq])
    bag_eq_full = bag_eq_full[~bag_eq_full.index.duplicated(keep="last")]
    ev_bag = sim_v2.evaluate_equity(bag_eq_full, panel, 10_000.0, n_trials_study=8, n_trials_cum=1000)

    # Single overfit winner on unbootstrapped full Train
    best_single = max(pool, key=lambda x: x["trn_sh"])
    ev_single = sim_v2.evaluate_equity(best_single["eq_o"], panel, 10_000.0, n_trials_study=8, n_trials_cum=1000)
    unique_picked = len(set(chosen_idx))
    return {
        "n_pool": len(pool),
        "n_bootstraps": 30,
        "unique_models_in_bag": unique_picked,
        "single_overfit_cfg": best_single["cfg"],
        "single_overfit_oos": {"ret": ev_single["ret_pct"], "sh": ev_single["sharpe_ann"], "dd": ev_single["max_dd_pct"]},
        "bagged_30_overfit_oos": {"ret": ev_bag["ret_pct"], "sh": ev_bag["sharpe_ann"], "dd": ev_bag["max_dd_pct"], "beta": ev_bag["beta_mkt"], "alpha_t": ev_bag["alpha_t"]},
        "curve_oos": bag_eq_full,
    }


def exp3_purged_meta_labeling(panel, L, S, X, sc):
    """Strictly causal purged walk-forward meta-labeling on LIVE_S55 trades (raw 0/1 filter vs shrunk bagged sizer)."""
    # First generate full baseline trade ledger on Jun8-Dec2 to extract strictly causal pre-trade features
    tr_all, eq_base_full, _, _ = score_cfg(panel, L, S, X, sc, "2026-06-08", "2026-12-02")
    tks = panel["tickers"]
    dt = panel["dt"]

    # Extract 6 strictly causal pre-entry state features at bar open_i - 1 (known BEFORE entry!)
    feats = []
    for _, row in tr_all.iterrows():
        j = tks.index(row["mkt"])
        i = max(1, int(row["open_i"]) - 1)
        side_num = 1.0 if row["side"] == "long" else -1.0
        f_vec = [
            side_num,
            float(panel["SP_O"][i, j]) if np.isfinite(panel["SP_O"][i, j]) else 8.0,
            float(panel["vol72"][i, j] * 1e4) if np.isfinite(panel["vol72"][i, j]) else 50.0,
            float(panel["ret24"][i, j] * 100.0) if np.isfinite(panel["ret24"][i, j]) else 0.0,
            float(panel["ret168"][i, j] * 100.0) if np.isfinite(panel["ret168"][i, j]) else 0.0,
            float(panel["fr24"][i, j] * 1e4) if np.isfinite(panel["fr24"][i, j]) else 0.0,
        ]
        feats.append(f_vec)
    X_tr = np.array(feats, dtype=float)
    y_tr = (tr_all["net"].values > 0).astype(float)
    open_i = tr_all["open_i"].values
    close_i = tr_all["close_i"].values
    ret_tr = (tr_all["net"] / tr_all["notional"]).values  # per-trade return on notional

    # Evaluate strictly on OOS trades (open_dt >= 2026-10-01) using ONLY trades CLOSED at least 24h earlier!
    oos_cut = int(np.where(dt >= pd.Timestamp("2026-10-01", tz="UTC"))[0][0])

    def fit_ridge_prob(X_train, y_train, lam=1.0):
        mu = X_train.mean(axis=0)
        sd = np.where(X_train.std(axis=0) > 1e-8, X_train.std(axis=0), 1.0)
        Z = (X_train - mu) / sd
        Z1 = np.column_stack([np.ones(len(Z)), Z])
        reg = np.eye(Z1.shape[1]) * lam
        reg[0, 0] = 0.0
        w = np.linalg.solve(Z1.T @ Z1 + reg, Z1.T @ y_train)
        return mu, sd, w

    def pred_prob(mu, sd, w, x_row):
        z = (x_row - mu) / sd
        return float(np.clip(w[0] + np.dot(w[1:], z), 0.05, 0.95))

    rng = np.random.default_rng(7)
    base_pnls, raw_ov_pnls, shrunk_bag_pnls = [], [], []
    probs_raw, probs_bag = [], []

    for k in range(len(tr_all)):
        if open_i[k] < oos_cut:
            continue
        # STRICT PURGE: only trades completely CLOSED at least 24 bars BEFORE trade k opens!
        avail = np.where(close_i <= open_i[k] - 24)[0]
        r_k = ret_tr[k]
        base_pnls.append(r_k)
        if len(avail) < 20:
            raw_ov_pnls.append(r_k)
            shrunk_bag_pnls.append(r_k)
            continue

        # A. Raw unregularized overfit classifier (lam=0.01, hard 0/1 drop if p < 0.55)
        mu, sd, w_ov = fit_ridge_prob(X_tr[avail], y_tr[avail], lam=0.01)
        p_ov = pred_prob(mu, sd, w_ov, X_tr[k])
        probs_raw.append(p_ov)
        raw_ov_pnls.append(r_k if p_ov >= 0.55 else 0.0)

        # B. Bagged & heavily regularized meta-sizer (30 bootstraps, lam=25.0, size clipped [0.5, 1.25] shrunk toward 1.0!)
        ps = []
        for _ in range(30):
            bi = rng.choice(avail, size=len(avail), replace=True)
            mub, sdb, wb = fit_ridge_prob(X_tr[bi], y_tr[bi], lam=25.0)
            ps.append(pred_prob(mub, sdb, wb, X_tr[k]))
        p_bag = float(np.mean(ps))
        probs_bag.append(p_bag)
        # Shrink 50% toward 1.0 base size; map p_bag in [0.3, 0.8] -> mult in [0.5, 1.25]
        raw_mult = np.clip(0.5 + (p_bag - 0.35) * 1.5, 0.5, 1.25)
        mult = 0.5 * 1.0 + 0.5 * raw_mult
        shrunk_bag_pnls.append(r_k * mult)

    def summarize_trade_stream(arr):
        a = np.array(arr, dtype=float)
        # Approximate 4-slot compounded return (each trade = 25% of equity)
        eq = np.cumprod(1.0 + 0.25 * a)
        ret = (eq[-1] - 1.0) * 100.0
        dd = float((1.0 - eq / np.maximum.accumulate(eq)).max() * 100.0)
        sh_tr = float(np.mean(a) / np.std(a, ddof=1) * math.sqrt(len(a))) if np.std(a, ddof=1) > 0 else 0.0
        return {"n_trades": int(len(a)), "n_active": int(np.sum(a != 0)), "mean_trade_pct": round(float(np.mean(a) * 100), 2), "approx_ret_pct": round(ret, 1), "trade_dd_pct": round(dd, 1), "trade_t": round(sh_tr, 2)}

    return {
        "base_oos_trades": summarize_trade_stream(base_pnls),
        "raw_overfit_filter_oos": summarize_trade_stream(raw_ov_pnls),
        "shrunk_bagged_meta_sizer_oos": summarize_trade_stream(shrunk_bag_pnls),
    }


def exp4_online_bandit_coin_tilt(panel, L, S, X, sc):
    """Controlled rolling local overfit: tilt coin size by strictly past 30-day closed PnL (aggressive vs shrunk)."""
    tr_all, _, _, _ = score_cfg(panel, L, S, X, sc, "2026-06-08", "2026-12-02")
    dt = panel["dt"]
    oos_cut = int(np.where(dt >= pd.Timestamp("2026-10-01", tz="UTC"))[0][0])
    open_i = tr_all["open_i"].values
    close_i = tr_all["close_i"].values
    mkts = tr_all["mkt"].values
    rets = (tr_all["net"] / tr_all["notional"]).values

    base_r, aggr_r, shrunk_r = [], [], []
    for k in range(len(tr_all)):
        if open_i[k] < oos_cut:
            continue
        # Look ONLY at trades of THIS coin closed in the last 45 days (1080h) strictly before trade k opened!
        past = np.where((mkts == mkts[k]) & (close_i <= open_i[k] - 1) & (close_i >= open_i[k] - 1080))[0]
        r_k = rets[k]
        base_r.append(r_k)
        if len(past) < 2:
            aggr_r.append(r_k)
            shrunk_r.append(r_k)
            continue
        past_sum = float(np.sum(rets[past]))
        # Aggressive local chase (lambda=1.0): skip if trailing negative, 1.5x if positive!
        aggr_mult = 0.0 if past_sum < 0 else 1.5
        # Shrunk bandit (lambda=0.25): gentle 0.75x..1.25x tilt!
        shrunk_mult = 0.75 if past_sum < 0 else 1.25
        aggr_r.append(r_k * aggr_mult)
        shrunk_r.append(r_k * shrunk_mult)

    def summ(arr):
        a = np.array(arr, dtype=float)
        eq = np.cumprod(1.0 + 0.25 * a)
        return {
            "approx_ret_pct": round(float((eq[-1] - 1.0) * 100), 1),
            "trade_dd_pct": round(float((1.0 - eq / np.maximum.accumulate(eq)).max() * 100), 1),
            "trade_t": round(float(np.mean(a) / np.std(a, ddof=1) * math.sqrt(len(a))) if np.std(a, ddof=1) > 0 else 0.0, 2),
        }

    return {
        "base_equal_slot": summ(base_r),
        "aggressive_chase_lam1": summ(aggr_r),
        "shrunk_bandit_lam025": summ(shrunk_r),
    }


def main():
    os.chdir(ROOT)
    G = json.loads((ROOT / "genome.json").read_text())
    panel = KAS.load_bidask_panel(CL.LIVE_TOP10)
    L, S, X, _ = sim_v2.extract_s55_signals(panel, G)
    sc = np.where(np.isfinite(panel["fr24"]), np.abs(panel["fr24"]), 0.0)

    print("Running Exp 1: Train-Only Oracle & Naive Overfit Transfer...", flush=True)
    e1 = exp1_oracle_and_naive_transfer(panel, L, S, X, sc)
    print("Running Exp 2: Bagged Ensemble of 30 Bootstrapped Overfit Models...", flush=True)
    e2 = exp2_bagged_overfit_ensemble(panel, L, S, X, sc, e1["grid_all"])
    print("Running Exp 3: Purged Walk-Forward Meta-Labeling...", flush=True)
    e3 = exp3_purged_meta_labeling(panel, L, S, X, sc)
    print("Running Exp 4: Rolling Local Overfit (Online Shrinkage Bandit)...", flush=True)
    e4 = exp4_online_bandit_coin_tilt(panel, L, S, X, sc)

    summary = {
        "exp1_oracle_and_transfer": {k: v for k, v in e1.items() if k not in ("grid_all", "curves_oos")},
        "exp2_bagged_overfit": {k: v for k, v in e2.items() if k != "curve_oos"},
        "exp3_purged_meta_labeling": e3,
        "exp4_online_bandit": e4,
    }
    print(json.dumps(summary, indent=2))
    (ROOT / "overfit_to_improve.json").write_text(json.dumps(summary, indent=2, default=float))

    # Build 4-panel chart
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5), facecolor="#0f1419")
    for ax in axes.ravel():
        ax.set_facecolor("#151b22")
        ax.tick_params(colors="#ccc", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#333")
        ax.grid(color="#242e3a", lw=0.6, alpha=0.7)

    # Panel 1: OOS Curves — Base Live S55 vs Single Overfit vs Coin-Drop Overfit vs Bagged-30 Overfit!
    curves = {
        "Frozen Live S55 (Base)": (e1["curves_oos"]["base"].resample("1D").last(), "#ff8a65", 2.4, "-"),
        "Single Train-Overfit Winner": (e1["curves_oos"]["single_overfit"].resample("1D").last(), "#ef5350", 1.8, "--"),
        "Overfit Coin-Drop (Drop Train Losers)": (e1["curves_oos"]["coin_drop"].resample("1D").last(), "#ce93d8", 1.8, ":"),
        "Bagged Ensemble (30 Overfit Models)": (e2["curve_oos"], "#66bb6a", 2.6, "-"),
    }
    for lbl, (s, col, lw, ls) in curves.items():
        r_end = (s.iloc[-1] / s.iloc[0] - 1.0) * 100.0
        axes[0, 0].plot(s.index, (s / s.iloc[0] - 1.0) * 100.0, color=col, lw=lw, ls=ls, label=f"{lbl} ({r_end:+.1f}%)")
    axes[0, 0].axhline(0, color="#555", lw=0.8)
    axes[0, 0].set_ylabel("OOS Return from Oct 1 (%)", color="#ddd")
    axes[0, 0].set_title("Exp 1 & 2: Single Overfit vs Bagged-30 Overfit (OOS)", color="#eee", fontweight="bold")
    axes[0, 0].legend(facecolor="#1a222c", labelcolor="#eee", fontsize=7.6, loc="upper left")

    # Panel 2: Train Oracle Ceiling Diagnostic (where does LIVE_S55 leak money?)
    od = e1["oracle_train_diagnostics"]
    olbls = ["Actual Train\nNet", "Perfect Entry\nFilter (No Losers)", "Perfect MFE\nExit Timing"]
    ovals = [od["actual_train_net_usd"], od["perfect_entry_filter_usd"], od["perfect_mfe_exit_usd"]]
    axes[0, 1].bar(olbls, ovals, color=["#4fc3f7", "#ffd54f", "#66bb6a"])
    for i, v in enumerate(ovals):
        axes[0, 1].text(i, v + 150, f"{v:,.0f} USD", ha="center", color="#eee", fontsize=8.5, fontweight="bold")
    axes[0, 1].set_ylabel("Train PnL Ceiling (USD on 10k)", color="#ddd")
    axes[0, 1].set_title("Exp 1: Overfit Oracle Ceiling (Where Edge Leaks on Train)", color="#eee", fontweight="bold")

    # Panel 3: Exp 3 Purged Meta-Labeling (Base vs Raw Overfit Filter vs Shrunk Bagged Sizer)
    m3 = [("Base\nLive S55", e3["base_oos_trades"]), ("Raw Overfit\n0/1 Filter", e3["raw_overfit_filter_oos"]), ("Shrunk Bagged\nMeta-Sizer", e3["shrunk_bagged_meta_sizer_oos"])]
    x3 = np.arange(len(m3))
    axes[1, 0].bar(x3 - 0.18, [v["approx_ret_pct"] for _, v in m3], 0.36, color="#66bb6a", label="OOS Return (%)")
    axes[1, 0].bar(x3 + 0.18, [v["trade_t"] * 10 for _, v in m3], 0.36, color="#4fc3f7", label="Trade t-stat (x10)")
    for i, (_, v) in enumerate(m3):
        axes[1, 0].text(i - 0.18, v["approx_ret_pct"] + 1.5, f"{v['approx_ret_pct']:+.0f}%", ha="center", color="#a5d6a7", fontsize=8)
        axes[1, 0].text(i + 0.18, v["trade_t"] * 10 + 1.5, f"t={v['trade_t']:.2f}", ha="center", color="#81d4fa", fontsize=8)
    axes[1, 0].set_xticks(x3)
    axes[1, 0].set_xticklabels([k for k, _ in m3], color="#ddd")
    axes[1, 0].set_title("Exp 3: Purged Walk-Forward Meta-Labeling (OOS)", color="#eee", fontweight="bold")
    axes[1, 0].legend(facecolor="#1a222c", labelcolor="#eee", fontsize=8)

    # Panel 4: Exp 4 Online Shrinkage Bandit (Base vs Aggressive Chase vs Shrunk Tilt)
    m4 = [("Base\nEqual Slot", e4["base_equal_slot"]), ("Aggressive Chase\n(lam=1.0)", e4["aggressive_chase_lam1"]), ("Shrunk Bandit\n(lam=0.25)", e4["shrunk_bandit_lam025"])]
    x4 = np.arange(len(m4))
    axes[1, 1].bar(x4 - 0.18, [v["approx_ret_pct"] for _, v in m4], 0.36, color="#ffd54f", label="OOS Return (%)")
    axes[1, 1].bar(x4 + 0.18, [v["trade_t"] * 10 for _, v in m4], 0.36, color="#ce93d8", label="Trade t-stat (x10)")
    for i, (_, v) in enumerate(m4):
        axes[1, 1].text(i - 0.18, v["approx_ret_pct"] + 1.5, f"{v['approx_ret_pct']:+.0f}%", ha="center", color="#ffe082", fontsize=8)
        axes[1, 1].text(i + 0.18, v["trade_t"] * 10 + 1.5, f"t={v['trade_t']:.2f}", ha="center", color="#e1bee7", fontsize=8)
    axes[1, 1].set_xticks(x4)
    axes[1, 1].set_xticklabels([k for k, _ in m4], color="#ddd")
    axes[1, 1].set_title("Exp 4: Rolling Local Overfit Bandit (OOS)", color="#eee", fontweight="bold")
    axes[1, 1].legend(facecolor="#1a222c", labelcolor="#eee", fontsize=8)

    fig.suptitle("Using Controlled Overfitting to Improve a Non-Overfit Base Trader (100% Real Kalshi Data)", color="#eee", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ROOT / "overfit_to_improve.png", dpi=145, facecolor=fig.get_facecolor())
    fig.savefig("/opt/cursor/artifacts/s55_overfit_to_improve.png", dpi=145, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
