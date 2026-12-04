#!/usr/bin/env python3
"""Counted search. Stop at the first round that is not an improvement.

Round 1, locked before the run: scheduled closes post maker and fill only
when the bar trades through. An unfilled close stays pending. Stops stay
takers. maker_exit defaults off, so the frozen books are unchanged.

An improvement on a book requires the fit return to be at least the frozen
return, the fit drawdown within 1 point, September return at least 1 point
higher, September Sharpe at least the frozen Sharpe, and September drawdown
within 1 point. October–December is scored only after that, and cannot
choose a different rule. One book clearing does not publish a shared switch.
The round is an improvement only when the frozen maker blend clears.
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
COUNTER = ROOT / "IMPROVE_COUNTER.json"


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

    def one(maker, stop, pl, vs, bandit, maker_exit):
        cfg = CH.ChampConfig(
            start_eq=10_000.0, max_positions=4, hard_stop_pct=stop,
            profit_lock=pl, vol_scale=vs, maker_first=maker, soft_bandit=bandit,
            maker_exit=maker_exit,
        )
        _, eq, meta = CH.run_champ_slots(panel, L, S, X, score, "2026-06-08", "2026-12-02", cfg)
        return eq, int(meta["trades"])

    def blend(maker, maker_exit):
        parts = []
        trades = 0
        for w, stop, pl, vs in R1.FROZEN_C2:
            eq, n = one(maker, stop, pl, vs, True, maker_exit)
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
        for name, flag in (("base", False), ("maker_exit", True)):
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
        base, m = alts["base"], alts["maker_exit"]
        fit_ok = m["fit"]["ret"] >= base["fit"]["ret"] and m["fit"]["dd"] <= base["fit"]["dd"] + 1.0
        sep_ok = fit_ok and clears(m, base, "val", 1.0)
        oos_ok = sep_ok and clears(m, base, "oos", 1.0)
        verdict[label] = {
            "fit_ok": fit_ok,
            "september_clears": sep_ok,
            "meaningful_oos_change": oos_ok,
        }
    improved = bool(verdict["C2_maker"]["september_clears"] and verdict["C2_maker"]["meaningful_oos_change"])
    counter = {
        "count": 1,
        "stopped": not improved,
        "stop_rule": "Stop at the first round that does not clear the frozen maker blend on the fit window, September, and the later window.",
        "log": [{
            "n": 1,
            "rule": "maker_exit",
            "improved": improved,
            "result": (
                "Scheduled closes post maker. The frozen maker blend clears."
                if improved else
                "Scheduled closes post maker. The frozen maker blend does not clear. The search stops."
            ),
        }],
    }
    out = {
        "round": 1,
        "rule": "maker_exit",
        "default_off": CH.ChampConfig().maker_exit is False,
        "improved": improved,
        "results": books,
        "verdict": verdict,
        "activity": activity,
    }
    (ROOT / "c2_s55_improve.json").write_text(json.dumps(out, indent=2))
    COUNTER.write_text(json.dumps(counter, indent=2))
    print(json.dumps(verdict, indent=2))
    print("improved", improved)


if __name__ == "__main__":
    main()
