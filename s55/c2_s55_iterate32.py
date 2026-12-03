#!/usr/bin/env python3
"""Round 32. Do not fade an hour that closed in the same direction.

Cushing and Madhavan (Journal of Financial Markets, 2000) show that the
close is a distinct part of the session. A short is skipped when the hour
that just closed finished in the top third of its own high-low range. A long
is skipped when that hour finished in the bottom third. One third is the
outer part of the bar, not a fitted cutoff. A flat hour, high equal to low,
is not skipped. Before any profit, 37% of fit-window signal bars closed in
that confirming third. About half of those bars were also within 1% of the
24-hour extreme, and about 11% were also a 2% hourly jump. Default is unset.
Same FIT / VAL / OOS gates.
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

LOC = 1.0 / 3.0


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

    def one(maker, stop, pl, vs, bandit, loc):
        cfg = CH.ChampConfig(
            start_eq=10_000.0, max_positions=4, hard_stop_pct=stop,
            profit_lock=pl, vol_scale=vs, maker_first=maker, soft_bandit=bandit,
            close_loc=loc,
        )
        _, eq, meta = CH.run_champ_slots(panel, L, S, X, score, "2026-06-08", "2026-12-02", cfg)
        return eq, meta["clv_skips"], meta["trades"]

    rows = {}
    fired = {}
    for name, loc in (("base", None), ("close_third", LOC)):
        s55, sk55, n55 = one(False, 0.15, False, False, False, loc)
        taker, maker = [], []
        sk_t = sk_m = nt = nm = 0
        for w, stop, pl, vs in R1.FROZEN_C2:
            eq_t, skt, n_t = one(False, stop, pl, vs, True, loc)
            eq_m, skm, n_m = one(True, stop, pl, vs, True, loc)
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
        base, m = alts["base"], alts["close_third"]
        nominated = m["fit"]["ret"] >= base["fit"]["ret"] and _passes(base, m, "val", 1.0)
        verdict[book] = {
            "nominee_from_fit_and_val": "close_third" if nominated else None,
            "meaningful_oos_change": nominated and _passes(base, m, "oos", 1.0),
        }
    out = {"close_loc": LOC, "activity": fired, "results": rows, "verdict": verdict}
    Path("/workspace/s55/c2_s55_iterate32.json").write_text(json.dumps(out, indent=2))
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
