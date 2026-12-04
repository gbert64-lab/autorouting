#!/usr/bin/env python3
"""Round 36. Do not fade a clean 24-hour path.

Moskowitz, Ooi, and Pedersen (Journal of Financial Economics, 2012) find that
a path which has already run in one direction tends to keep going. The
efficiency ratio is the absolute 24-hour return divided by the sum of the
absolute hourly returns. A fade is skipped when that ratio is above 0.5, so
the net move is more than half the distance the price traveled. One half is
the same fraction as the round-trip rule, on path length rather than the
high-low range. Before any profit, 10% of fit-window signal bars were that
clean. None of those bars were also a round trip. About 23% were also a
three-hour streak, and about 19% were also back-loaded. Every one of them
moved at least 2%. Default is unset. Same FIT / VAL / OOS gates.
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

EFF = 0.5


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

    def one(maker, stop, pl, vs, bandit, eff):
        cfg = CH.ChampConfig(
            start_eq=10_000.0, max_positions=4, hard_stop_pct=stop,
            profit_lock=pl, vol_scale=vs, maker_first=maker, soft_bandit=bandit,
            path_eff=eff,
        )
        _, eq, meta = CH.run_champ_slots(panel, L, S, X, score, "2026-06-08", "2026-12-02", cfg)
        return eq, meta["eff_skips"], meta["trades"]

    rows = {}
    fired = {}
    for name, eff in (("base", None), ("path_eff", EFF)):
        s55, sk55, n55 = one(False, 0.15, False, False, False, eff)
        taker, maker = [], []
        sk_t = sk_m = nt = nm = 0
        for w, stop, pl, vs in R1.FROZEN_C2:
            eq_t, skt, n_t = one(False, stop, pl, vs, True, eff)
            eq_m, skm, n_m = one(True, stop, pl, vs, True, eff)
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
        base, m = alts["base"], alts["path_eff"]
        nominated = m["fit"]["ret"] >= base["fit"]["ret"] and _passes(base, m, "val", 1.0)
        verdict[book] = {
            "nominee_from_fit_and_val": "path_eff" if nominated else None,
            "meaningful_oos_change": nominated and _passes(base, m, "oos", 1.0),
        }
    out = {"path_eff": EFF, "activity": fired, "results": rows, "verdict": verdict}
    Path("/workspace/s55/c2_s55_iterate36.json").write_text(json.dumps(out, indent=2))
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
