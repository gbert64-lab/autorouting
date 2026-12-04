#!/usr/bin/env python3
"""Round 6. The 8% UTC-day halt that the paper trader has and the backtest does not.

Cooldown research stops here. On the fit window, 27 winning S55 closes were
followed by a same-side signal at a median of 70 hours, and 13 of 27 had none
within 168 hours. Only 3 of 27 had another signal inside 6 hours, and 4 inside
24 hours. A shorter win cooldown does not have a stream of signals to catch.
The round-5 out-of-sample gap is path dependence from a handful of slot changes.

Odean (Journal of Finance, 1998) finds investors sell winners and that those
sold winners keep outperforming. That would motivate re-entry while the thesis
is still on. At the winning exit bar the same-side signal is on in 2 of 27
fit-window trades, so a signal-gated re-entry barely fires. It is not a candidate.

What is a candidate is the halt already written in c2_paper_trader.py: if equity
is at or below 92% of the equity at the previous UTC day's last mark, queue no
new opens until the next UTC day. Exits and stops still run. One number, 8%,
taken from that file rather than searched. Same FIT / VAL / OOS gates.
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


def main():
    KAS.fee_tier0 = lambda tk: (
        (0.72, 0.12, False) if tk in (KAS.METALS_4 + KAS.INDICES_2) else (12.0, 2.0, tk in KAS.EQUITIES_8)
    )
    panel = KAS.load_bidask_panel(CL.LIVE_TOP10)
    genome = json.loads(Path("/workspace/s55/genome.json").read_text())
    L, S, X, _ = sim_v2.extract_s55_signals(panel, genome)
    score = np.where(np.isfinite(panel["fr24"]), np.abs(panel["fr24"]), 0.0)

    def one(maker, stop, pl, vs, bandit, halt):
        cfg = CH.ChampConfig(
            start_eq=10_000.0, max_positions=4, hard_stop_pct=stop,
            profit_lock=pl, vol_scale=vs, maker_first=maker, soft_bandit=bandit,
            day_dd_halt=halt,
        )
        _, eq, _ = CH.run_champ_slots(panel, L, S, X, score, "2026-06-08", "2026-12-02", cfg)
        return eq

    rows = {}
    for name, halt in (("base", None), ("day_halt_8", 0.08)):
        s55 = one(False, 0.15, False, False, False, halt)
        taker, maker = [], []
        for w, stop, pl, vs in R1.FROZEN_C2:
            taker.append((w, one(False, stop, pl, vs, True, halt)))
            maker.append((w, one(True, stop, pl, vs, True, halt)))
        for book, eq in (("S55", s55), ("C2_taker", R1.blend(taker)), ("C2_maker", R1.blend(maker))):
            rows.setdefault(book, {})[name] = {
                "fit": R1.metrics(eq, *R1.FIT),
                "val": R1.metrics(eq, *R1.VAL),
                "oos": R1.metrics(eq, *R1.OOS),
            }
        print("finished", name, flush=True)

    verdict = {}
    for book, variants in rows.items():
        base, m = variants["base"], variants["day_halt_8"]
        nominated = (
            m["fit"]["ret"] >= base["fit"]["ret"]
            and m["val"]["ret"] >= base["val"]["ret"] + 1.0
            and m["val"]["sh"] >= base["val"]["sh"]
            and m["val"]["dd"] <= base["val"]["dd"] + 1.0
        )
        meaningful = False
        if nominated:
            meaningful = (
                m["oos"]["ret"] >= base["oos"]["ret"] + 1.0
                and m["oos"]["sh"] >= base["oos"]["sh"]
                and m["oos"]["dd"] <= base["oos"]["dd"] + 1.0
            )
        verdict[book] = {
            "nominee_from_fit_and_val": "day_halt_8" if nominated else None,
            "meaningful_oos_change": meaningful,
        }

    out = {
        "cooldown_closed_because": {
            "fit_winning_closes": 27,
            "same_side_signal_still_on": 2,
            "median_hours_to_next_signal": 70.5,
            "wins_with_next_signal_inside_6h": 3,
            "wins_with_next_signal_inside_24h": 4,
            "wins_with_no_signal_inside_168h": 13,
        },
        "results": rows,
        "verdict": verdict,
    }
    Path("/workspace/s55/c2_s55_iterate6.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(verdict, indent=2))
    for book, variants in rows.items():
        print(f"\n== {book}")
        for name, m in variants.items():
            print(
                f"  {name:16} FIT {m['fit']['ret']:7.2f}% sh {m['fit']['sh']:5.2f} dd {m['fit']['dd']:5.2f}"
                f"  VAL {m['val']['ret']:7.2f}% sh {m['val']['sh']:5.2f} dd {m['val']['dd']:5.2f}"
                f"  OOS {m['oos']['ret']:7.2f}% sh {m['oos']['sh']:5.2f} dd {m['oos']['dd']:5.2f}"
            )


if __name__ == "__main__":
    main()
