#!/usr/bin/env python3
"""Round 10. If a position is still down at half the planned hold, exit it.

The frozen hold is 168 hours. Half of that is 72. Kaminski and Lo (Journal of
Investment Management, 2014) find that stop rules help momentum and hurt
mean-reverting books. This book's fit-window profits came from fading the
prior day, so a clock that cuts a loser early is the case their paper says
should fail. It is run anyway, at the one clock the existing hold implies.
Winners are left on the normal genome exit, stop, and 168-hour cap.

The mark is the same close mark the engine already stores. The exit fills at
the next open. Default is unset. Same FIT / VAL / OOS gates.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c2_s55_iterate as R1
import compare_live_s55 as CL
import kalshi_alpha_suite as KAS
import s55_champion_lab as CH
import sim_v2

CLOCK = 72


def _passes(base: dict, m: dict, window: str, extra_ret: float) -> bool:
    return (
        m[window]["ret"] >= base[window]["ret"] + extra_ret
        and m[window]["sh"] >= base[window]["sh"]
        and m[window]["dd"] <= base[window]["dd"] + 1.0
    )


def main():
    KAS.fee_tier0 = lambda tk: (
        (0.72, 0.12, False) if tk in (KAS.METALS_4 + KAS.INDICES_2) else (12.0, 2.0, tk in KAS.EQUITIES_8)
    )
    panel = KAS.load_bidask_panel(CL.LIVE_TOP10)
    genome = json.loads(Path("/workspace/s55/genome.json").read_text())
    L, S, X, _ = sim_v2.extract_s55_signals(panel, genome)
    score = np.where(np.isfinite(panel["fr24"]), np.abs(panel["fr24"]), 0.0)

    def one(maker, stop, pl, vs, bandit, clock):
        cfg = CH.ChampConfig(
            start_eq=10_000.0, max_positions=4, hard_stop_pct=stop,
            profit_lock=pl, vol_scale=vs, maker_first=maker, soft_bandit=bandit,
            loser_exit_bars=clock,
        )
        tr, eq, _ = CH.run_champ_slots(panel, L, S, X, score, "2026-06-08", "2026-12-02", cfg)
        n_time = int((tr["reason"] == "loser_time").sum()) if len(tr) else 0
        return tr, eq, n_time

    rows = {}
    fired = {}
    for name, clock in (("base", None), ("loser_72", CLOCK)):
        _, s55, n55 = one(False, 0.15, False, False, False, clock)
        taker, maker = [], []
        nt = nm = 0
        for w, stop, pl, vs in R1.FROZEN_C2:
            _, eq_t, n_t = one(False, stop, pl, vs, True, clock)
            _, eq_m, n_m = one(True, stop, pl, vs, True, clock)
            taker.append((w, eq_t))
            maker.append((w, eq_m))
            nt += n_t
            nm += n_m
        fired[name] = {"S55": n55, "C2_taker": nt, "C2_maker": nm}
        for book, eq in (("S55", s55), ("C2_taker", R1.blend(taker)), ("C2_maker", R1.blend(maker))):
            rows.setdefault(book, {})[name] = {
                "fit": R1.metrics(eq, *R1.FIT),
                "val": R1.metrics(eq, *R1.VAL),
                "oos": R1.metrics(eq, *R1.OOS),
            }
        print("finished", name, fired[name], flush=True)

    verdict = {}
    for book, alts in rows.items():
        base, m = alts["base"], alts["loser_72"]
        nominated = m["fit"]["ret"] >= base["fit"]["ret"] and _passes(base, m, "val", 1.0)
        verdict[book] = {
            "nominee_from_fit_and_val": "loser_72" if nominated else None,
            "meaningful_oos_change": nominated and _passes(base, m, "oos", 1.0),
        }
    out = {"clock_bars": CLOCK, "loser_time_exits": fired, "results": rows, "verdict": verdict}
    Path("/workspace/s55/c2_s55_iterate10.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(verdict, indent=2))
    for book, alts in rows.items():
        print(f"\n== {book}")
        for name, m in alts.items():
            print(
                f"  {name:16} FIT {m['fit']['ret']:7.2f}% sh {m['fit']['sh']:5.2f} dd {m['fit']['dd']:5.2f}"
                f"  VAL {m['val']['ret']:7.2f}% sh {m['val']['sh']:5.2f} dd {m['val']['dd']:5.2f}"
                f"  OOS {m['oos']['ret']:7.2f}% sh {m['oos']['sh']:5.2f} dd {m['oos']['dd']:5.2f}"
            )


if __name__ == "__main__":
    main()
