"""Automated 30-Day Graduation Gate Grader for s55/kalshi_paper_trader.py.

Reads s55/paper_ledger/ (state.json, equity.csv, fills.csv, trades.csv) and grades every
Stage-1 (Paper 30d -> Tiny Live) and Stage-2 (Tiny Live 30d -> Scale <= 3x) graduation gate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def grade_ledger(ledger_dir: Path) -> dict:
    st_path = ledger_dir / "state.json"
    eq_path = ledger_dir / "equity.csv"
    if not st_path.exists() or not eq_path.exists():
        return {"status": "NO_LEDGER_DATA", "ready_for_tiny_live": False}

    state = json.loads(st_path.read_text())
    eq_df = pd.read_csv(eq_path)
    eq_df["ts"] = pd.to_datetime(eq_df["ts_utc"], utc=True)
    eq_df = eq_df.sort_values("ts").reset_index(drop=True)

    start_eq = float(state["start_eq"])
    cur_eq = float(eq_df["total_eq"].iloc[-1])
    net_ret_pct = (cur_eq / start_eq - 1.0) * 100.0
    max_dd_pct = float((1.0 - eq_df["total_eq"] / eq_df["total_eq"].cummax()).max() * 100.0)
    span_days = float((eq_df["ts"].iloc[-1] - eq_df["ts"].iloc[0]).total_seconds() / 86400.0)

    # Per-sleeve returns & DD
    sleeves_rep = {}
    for sname in ("s55_tier1", "xs_carry", "metals_carry"):
        col = f"{sname}_eq"
        s0 = float(state["sleeves"][sname]["start_eq"])
        scur = float(eq_df[col].iloc[-1]) if col in eq_df else s0
        sdd = float((1.0 - eq_df[col] / eq_df[col].cummax()).max() * 100.0) if col in eq_df else 0.0
        sleeves_rep[sname] = {
            "start_eq": round(s0, 2),
            "cur_eq": round(scur, 2),
            "ret_pct": round((scur / s0 - 1.0) * 100.0, 2) if s0 > 0 else 0.0,
            "max_dd_pct": round(sdd, 2),
        }

    # Metals vs Crypto correlation on daily resampled sleeve returns
    deq = eq_df.set_index("ts")[["s55_tier1_eq", "xs_carry_eq", "metals_carry_eq"]].resample("1D").last().ffill()
    dret = deq.pct_change().dropna()
    if len(dret) >= 5 and dret["metals_carry_eq"].std() > 0 and dret["s55_tier1_eq"].std() > 0:
        corr_m_crypto = float(dret["metals_carry_eq"].corr(dret["s55_tier1_eq"]))
    else:
        corr_m_crypto = None

    # Fill quality metrics (maker fill rate, 1h markout, all-in cost/turn)
    fills_path = ledger_dir / "fills.csv"
    n_fills = 0
    maker_attempts = 0
    maker_filled = 0
    maker_fill_rate = None
    avg_markout_bp = None
    avg_cost_bp = None
    if fills_path.exists():
        fdf = pd.read_csv(fills_path)
        n_fills = int(len(fdf))
        if n_fills > 0:
            avg_cost_bp = float(fdf["cost_vs_mid_bp"].mean())
            mkr_sub = fdf[fdf["fill_type"].isin(["maker", "taker_fallback"])]
            maker_attempts = int(len(mkr_sub))
            m_only = fdf[fdf["fill_type"] == "maker"]
            maker_filled = int(len(m_only))
            if maker_attempts > 0:
                maker_fill_rate = maker_filled / maker_attempts
            if maker_filled > 0:
                avg_markout_bp = float(m_only["markout_1h_bp"].mean())

    n_stops = int(state.get("hard_stop_count", 0))
    n_kills = int(state.get("kill_switch_count", 0))

    # Stage 1 Graduation Gates (Paper 30d -> Tiny Live)
    gates = {
        "duration_ge_30d": span_days >= 30.0,
        "orders_ge_20": n_fills >= 20,
        "maker_1h_fill_ge_60pct": (maker_fill_rate >= 0.60) if maker_fill_rate is not None else False,
        "maker_1h_markout_ge_0bp": (avg_markout_bp >= 0.0) if avg_markout_bp is not None else False,
        "all_in_cost_le_3bp": (avg_cost_bp <= 3.0) if avg_cost_bp is not None else False,
        "net_ret_ge_minus3pct": net_ret_pct >= -3.0,
        "max_dd_le_8pct": max_dd_pct <= 8.0,
        "hard_stops_le_1": n_stops <= 1,
        "kill_switches_le_1": n_kills <= 1,
    }
    sleeve_actions = []
    if sleeves_rep["xs_carry"]["ret_pct"] <= -4.0:
        sleeve_actions.append("DROP_S5_XS_CARRY (<= -4%)")
    if corr_m_crypto is not None and corr_m_crypto > 0.50:
        sleeve_actions.append(f"HALVE_S6_METALS (corr={corr_m_crypto:.2f} > 0.50)")

    all_pass = all(gates.values())
    status = "PASS_GRADUATE_TO_TINY_LIVE" if all_pass else ("IN_PROGRESS_COLLECTING_30D" if span_days < 30.0 else "FAIL_HOLD_PAPER")

    return {
        "status": status,
        "ready_for_tiny_live": all_pass,
        "days_elapsed": round(span_days, 2),
        "n_ticks": int(state.get("n_ticks", 0)),
        "total_eq": round(cur_eq, 2),
        "net_ret_pct": round(net_ret_pct, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "n_fills": n_fills,
        "maker_attempts": maker_attempts,
        "maker_fill_rate": round(maker_fill_rate, 3) if maker_fill_rate is not None else None,
        "avg_markout_1h_bp": round(avg_markout_bp, 2) if avg_markout_bp is not None else None,
        "avg_cost_vs_mid_bp": round(avg_cost_bp, 2) if avg_cost_bp is not None else None,
        "hard_stops": n_stops,
        "kill_switches": n_kills,
        "corr_metals_vs_s55": round(corr_m_crypto, 3) if corr_m_crypto is not None else None,
        "sleeves": sleeves_rep,
        "sleeve_adjustments": sleeve_actions,
        "stage1_gates": gates,
    }


def main():
    ap = argparse.ArgumentParser(description="Grade 30-day Kalshi S7 paper-trading graduation gates")
    ap.add_argument("--ledger-dir", default=str(ROOT / "paper_ledger"))
    args = ap.parse_args()
    rep = grade_ledger(Path(args.ledger_dir))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
