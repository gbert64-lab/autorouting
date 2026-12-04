#!/usr/bin/env python3
"""Round 55. Do not fade a one-hour range break.

Brock, Lakonishok, and LeBaron (Journal of Finance, 1992) test a
trading-range breakout and find it has content in the index. A short is
skipped when this hour's close is above the prior hour's high. A long is
skipped when this hour's close is below the prior hour's low. One hour is
the bar the book already uses. There is no size buffer. This is a close
through the prior bar's extreme, not a higher high and a higher low.
Before any profit, 29% of fit-window signal bars, 217 of 757, broke that
way. One hundred ninety-three were shorts and twenty-four were longs.
About 68% of those bars also closed in the confirming third of the hour,
against a 36% base rate. About 60% were also a book hour beyond 0.5%,
against a 25% base rate. About 55% were also within 1% of the 24-hour
extreme, against a 36% base rate. Default is off. Same FIT / VAL / OOS
gates.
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

    def one(maker, stop, pl, vs, bandit, brk):
        cfg = CH.ChampConfig(
            start_eq=10_000.0, max_positions=4, hard_stop_pct=stop,
            profit_lock=pl, vol_scale=vs, maker_first=maker, soft_bandit=bandit,
            hour_break=brk,
        )
        _, eq, meta = CH.run_champ_slots(panel, L, S, X, score, "2026-06-08", "2026-12-02", cfg)
        return eq, meta["brk_skips"], meta["trades"]

    rows = {}
    fired = {}
    for name, brk in (("base", False), ("brk", True)):
        s55, sk55, n55 = one(False, 0.15, False, False, False, brk)
        taker, maker = [], []
        sk_t = sk_m = nt = nm = 0
        for w, stop, pl, vs in R1.FROZEN_C2:
            eq_t, skt, n_t = one(False, stop, pl, vs, True, brk)
            eq_m, skm, n_m = one(True, stop, pl, vs, True, brk)
            taker.append((w, eq_t))
            maker.append((w, eq_m))
            sk_t += skt
            sk_m += skm
            nt += n_t
            nm += n_m
        fired[name] = {
            "S55_skips": sk55, "S55_trades": n55,
            "C2_taker_skips": sk_t, "C2_taker_trades": nt,
            "C2_maker_skips": sk_m, "C2_maker_trades": nm,
        }
        for book, eq in (("S55", s55), ("C2_taker", R1.blend(taker)), ("C2_maker", R1.blend(maker))):
            rows.setdefault(book, {})[name] = {
                "fit": R1.metrics(eq, *R1.FIT),
                "val": R1.metrics(eq, *R1.VAL),
                "oos": R1.metrics(eq, *R1.OOS),
            }
        print("finished", name, fired[name], flush=True)

    verdict = {}
    for book, alts in rows.items():
        base, m = alts["base"], alts["brk"]
        nominated = m["fit"]["ret"] >= base["fit"]["ret"] and _passes(base, m, "val", 1.0)
        verdict[book] = {
            "nominee_from_fit_and_val": "brk" if nominated else None,
            "meaningful_oos_change": nominated and _passes(base, m, "oos", 1.0),
        }
    out = {"hour_break": True, "activity": fired, "results": rows, "verdict": verdict}
    Path("/workspace/s55/c2_s55_iterate55.json").write_text(json.dumps(out, indent=2))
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
