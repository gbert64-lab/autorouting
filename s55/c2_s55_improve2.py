#!/usr/bin/env python3
"""Round 2 of the counted search. Locked before the run.

A maker entry that does not trade through is cancelled. It is not retried
as a taker. maker_only defaults off. Stops and scheduled closes are unchanged.

The round improves the frozen maker blend only when the fit return is at
least the frozen return, the fit drawdown is within 1 point, September
return is at least 1 point higher, September Sharpe is at least the frozen
Sharpe, and September drawdown is within 1 point. The later window is
scored only after that and cannot choose a different rule.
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


def clears(m: dict, base: dict, window: str, extra: float) -> bool:
    return (
        m[window]["ret"] >= base[window]["ret"] + extra
        and m[window]["sh"] >= base[window]["sh"]
        and m[window]["dd"] <= base[window]["dd"] + 1.0
    )


def main():
    KAS.fee_tier0 = lambda tk: (
        (0.72, 0.12, False) if tk in (KAS.METALS_4 + KAS.INDICES_2) else (12.0, 2.0, tk in KAS.EQUITIES_8)
    )
    panel = KAS.load_bidask_panel(CL.LIVE_TOP10)
    genome = json.loads((ROOT / "genome.json").read_text())
    L, S, X, _ = sim_v2.extract_s55_signals(panel, genome)
    score = np.where(np.isfinite(panel["fr24"]), np.abs(panel["fr24"]), 0.0)

    def one(maker, stop, pl, vs, bandit, maker_only):
        cfg = CH.ChampConfig(
            start_eq=10_000.0, max_positions=4, hard_stop_pct=stop,
            profit_lock=pl, vol_scale=vs, maker_first=maker, soft_bandit=bandit,
            maker_only=maker_only,
        )
        _, eq, meta = CH.run_champ_slots(panel, L, S, X, score, "2026-06-08", "2026-12-02", cfg)
        return eq, int(meta["trades"])

    def blend(maker, maker_only):
        parts = []
        trades = 0
        for w, stop, pl, vs in R1.FROZEN_C2:
            eq, n = one(maker, stop, pl, vs, True, maker_only)
            parts.append((w, eq))
            trades += n
        return R1.blend(parts), trades

    books = {}
    activity = {}
    for label, maker, bandit, stop, pl, vs in (
        ("S55", False, False, 0.15, False, False),
        ("C2_taker", False, True, None, None, None),
        ("C2_maker", True, True, None, None, None),
    ):
        books[label] = {}
        activity[label] = {}
        for name, flag in (("base", False), ("maker_only", True)):
            if label == "S55":
                eq, n = one(maker, stop, pl, vs, bandit, flag)
            else:
                eq, n = blend(maker, flag)
            books[label][name] = {
                "fit": R1.metrics(eq, *R1.FIT),
                "val": R1.metrics(eq, *R1.VAL),
                "oos": R1.metrics(eq, *R1.OOS),
            }
            activity[label][name] = n
            print(label, name, books[label][name]["fit"]["ret"], books[label][name]["val"]["ret"], flush=True)

    verdict = {}
    for label, alts in books.items():
        base, m = alts["base"], alts["maker_only"]
        fit_ok = m["fit"]["ret"] >= base["fit"]["ret"] and m["fit"]["dd"] <= base["fit"]["dd"] + 1.0
        sep_ok = fit_ok and clears(m, base, "val", 1.0)
        oos_ok = sep_ok and clears(m, base, "oos", 1.0)
        verdict[label] = {
            "fit_ok": fit_ok,
            "september_clears": sep_ok,
            "meaningful_oos_change": oos_ok,
        }
    improved = bool(verdict["C2_maker"]["september_clears"] and verdict["C2_maker"]["meaningful_oos_change"])
    counter = json.loads((ROOT / "IMPROVE_COUNTER.json").read_text())
    counter["count"] = int(counter["count"]) + 1
    counter["stopped"] = not improved
    counter["log"].append({
        "n": counter["count"],
        "rule": "maker_only",
        "improved": improved,
        "result": (
            "Unfilled maker entries are cancelled. The frozen maker blend clears."
            if improved else
            "Unfilled maker entries are cancelled. The frozen maker blend does not clear. The search stops."
        ),
    })
    out = {
        "round": 2,
        "rule": "maker_only",
        "default_off": CH.ChampConfig().maker_only is False,
        "improved": improved,
        "results": books,
        "verdict": verdict,
        "activity": activity,
    }
    (ROOT / "c2_s55_improve2.json").write_text(json.dumps(out, indent=2))
    (ROOT / "IMPROVE_COUNTER.json").write_text(json.dumps(counter, indent=2))
    print(json.dumps(verdict, indent=2))
    print("improved", improved)


if __name__ == "__main__":
    main()
