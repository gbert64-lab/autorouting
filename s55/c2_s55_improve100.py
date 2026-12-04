#!/usr/bin/env python3
"""One hundred pre-registered rounds after the counted search had stopped.

Each round is one change. It improves the frozen maker blend only when the
fit return is at least the frozen return, the fit drawdown is within 1 point,
September return is at least 1 point higher, September Sharpe is at least the
frozen Sharpe, and September drawdown is within 1 point. The later window
cannot choose a rule. A shared switch would have to clear every book.
Defaults stay off either way. The list below is the whole menu.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import compare_live_s55 as CL
import kalshi_alpha_suite as KAS
import s55_champion_lab as CH
import sim_v2
import c2_s55_iterate as R1

ROOT = Path(__file__).resolve().parent

# Forty account settings, then sixty causal skips (batch100 codes 1..60).
ROUNDS: list[tuple[str, dict]] = [
    ("cool_12", {"cool": 12}),
    ("cool_36", {"cool": 36}),
    ("cool_48", {"cool": 48}),
    ("maxhold_72", {"maxhold": 72}),
    ("maxhold_120", {"maxhold": 120}),
    ("maxhold_144", {"maxhold": 144}),
    ("slots_3", {"max_positions": 3}),
    ("slots_5", {"max_positions": 5}),
    ("gross_075", {"max_gross_lev": 0.75}),
    ("gross_125", {"max_gross_lev": 1.25}),
    ("spread_8bp", {"max_entry_spread_bp": 8}),
    ("spread_25bp", {"max_entry_spread_bp": 25}),
    ("day_halt_5", {"day_dd_halt": 0.05}),
    ("day_halt_8", {"day_dd_halt": 0.08}),
    ("loser_48", {"loser_exit_bars": 48}),
    ("loser_96", {"loser_exit_bars": 96}),
    ("extend_12", {"extend_winner_bars": 12}),
    ("extend_48", {"extend_winner_bars": 48}),
    ("vol_500k", {"min_vol24h_usd": 500_000}),
    ("vol_2m", {"min_vol24h_usd": 2_000_000}),
    ("fund_2bp", {"adverse_funding_bp": 2}),
    ("fund_5bp", {"adverse_funding_bp": 5}),
    ("oi_build_2", {"oi_build_min": 0.02}),
    ("oi_build_10", {"oi_build_min": 0.10}),
    ("oi_drop_2", {"oi_drop_min": 0.02}),
    ("oi_drop_10", {"oi_drop_min": 0.10}),
    ("shock_15", {"spread_shock": 1.5}),
    ("shock_3", {"spread_shock": 3}),
    ("jump_1", {"max_bar_jump": 0.01}),
    ("jump_4", {"max_bar_jump": 0.04}),
    ("vspike_15", {"vol_spike": 1.5}),
    ("vspike_3", {"vol_spike": 3}),
    ("streak_2", {"streak_bars": 2}),
    ("streak_4", {"streak_bars": 4}),
    ("signs_12", {"sign_count": 12}),
    ("signs_18", {"sign_count": 18}),
    ("vol_level_25", {"vol_level": 2.5}),
    ("vol_level_4", {"vol_level": 4.0}),
    ("thin_25", {"thin_oi": 0.25}),
    ("thin_75", {"thin_oi": 0.75}),
]
ROUNDS += [(f"batch_{k:02d}", {"batch100": k}) for k in range(1, 61)]
assert len(ROUNDS) == 100


def gate(m: dict, base: dict) -> bool:
    fit_ok = m["fit"]["ret"] >= base["fit"]["ret"] and m["fit"]["dd"] <= base["fit"]["dd"] + 1.0
    sep_ok = (
        m["val"]["ret"] >= base["val"]["ret"] + 1.0
        and m["val"]["sh"] >= base["val"]["sh"]
        and m["val"]["dd"] <= base["val"]["dd"] + 1.0
    )
    return fit_ok and sep_ok


def main():
    KAS.fee_tier0 = lambda tk: (
        (0.72, 0.12, False) if tk in (KAS.METALS_4 + KAS.INDICES_2) else (12.0, 2.0, tk in KAS.EQUITIES_8)
    )
    panel = KAS.load_bidask_panel(CL.LIVE_TOP10)
    genome = json.loads((ROOT / "genome.json").read_text())
    L, S, X, _ = sim_v2.extract_s55_signals(panel, genome)
    score = np.where(np.isfinite(panel["fr24"]), np.abs(panel["fr24"]), 0.0)

    def one(maker, stop, pl, vs, bandit, extra):
        cfg = CH.ChampConfig(
            start_eq=10_000.0, max_positions=extra.get("max_positions", 4),
            max_gross_lev=extra.get("max_gross_lev", 1.0),
            cool=extra.get("cool", 24), maxhold=extra.get("maxhold", 168),
            max_entry_spread_bp=extra.get("max_entry_spread_bp", 15.0),
            hard_stop_pct=stop, profit_lock=pl, vol_scale=vs,
            maker_first=maker, soft_bandit=bandit,
            **{k: v for k, v in extra.items() if k not in {
                "max_positions", "max_gross_lev", "cool", "maxhold", "max_entry_spread_bp",
            }},
        )
        _, eq, _ = CH.run_champ_slots(panel, L, S, X, score, "2026-06-08", "2026-12-02", cfg)
        return eq

    def blend(maker, extra):
        parts = []
        for w, stop, pl, vs in R1.FROZEN_C2:
            parts.append((w, one(maker, stop, pl, vs, True, extra)))
        return R1.blend(parts)

    def books(extra):
        out = {}
        eq = one(False, 0.15, False, False, False, extra)
        out["S55"] = {"fit": R1.metrics(eq, *R1.FIT), "val": R1.metrics(eq, *R1.VAL), "oos": R1.metrics(eq, *R1.OOS)}
        for label, maker in (("C2_taker", False), ("C2_maker", True)):
            eq = blend(maker, extra)
            out[label] = {"fit": R1.metrics(eq, *R1.FIT), "val": R1.metrics(eq, *R1.VAL), "oos": R1.metrics(eq, *R1.OOS)}
        return out

    base = books({})
    assert base["S55"]["fit"]["ret"] == 25.41, base["S55"]["fit"]
    assert base["C2_maker"]["fit"]["ret"] == 42.51, base["C2_maker"]["fit"]
    print("base ok", flush=True)

    rows = []
    log = []
    n_improve = 0
    for i, (name, extra) in enumerate(ROUNDS, start=1):
        got = books(extra)
        maker_ok = gate(got["C2_maker"], base["C2_maker"])
        shared = maker_ok and gate(got["S55"], base["S55"]) and gate(got["C2_taker"], base["C2_taker"])
        if maker_ok:
            n_improve += 1
        rows.append({"n": i, "rule": name, "maker_improves": maker_ok, "shared": shared, "books": got})
        log.append({
            "n": 2 + i,
            "rule": name,
            "improved": maker_ok,
            "result": (
                f"{name} clears the maker blend."
                if maker_ok else
                f"{name} fit {got['C2_maker']['fit']['ret']:.2f} val {got['C2_maker']['val']['ret']:.2f}. No improvement."
            ),
        })
        print(f"{i:3d} {name:16} maker fit {got['C2_maker']['fit']['ret']:7.2f} val {got['C2_maker']['val']['ret']:7.2f} {'KEEP' if maker_ok else ''}", flush=True)

    counter = json.loads((ROOT / "IMPROVE_COUNTER.json").read_text())
    counter["count"] = 2 + len(ROUNDS)
    counter["stopped"] = n_improve == 0
    counter["stop_rule"] = "One hundred further pre-registered rounds. None is adopted unless the maker blend clears June–August and September. The later window cannot choose."
    counter["log"].extend(log)
    (ROOT / "IMPROVE_COUNTER.json").write_text(json.dumps(counter, indent=2))
    (ROOT / "c2_s55_improve100.json").write_text(json.dumps({
        "rounds": 100,
        "maker_improvements": n_improve,
        "base": base,
        "rows": rows,
    }, indent=2))
    print("maker_improvements", n_improve, "count", counter["count"])


if __name__ == "__main__":
    main()
