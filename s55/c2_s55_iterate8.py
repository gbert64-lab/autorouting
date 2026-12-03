#!/usr/bin/env python3
"""Round 8. Short entries post a maker limit. Longs stay on the book's existing style.

Novy-Marx and Velikov (Review of Financial Studies, 2016) show that a large
share of published anomalies do not survive their trading costs, and that the
ones that do are the low-turnover implementations. On the Jun 8–Sep 30 train,
live S55 shorts made about $144 gross and paid about $285 in taker fees. The
FCM schedule charges 12 bp to take and 2 bp to make on crypto. This round
posts the short and leaves the long alone.

maker_entries="short" means a short tries the touch (strict low < bid for a
buy is not this side: a short sells the ask, and fills only if the bar trades
through it) and, if missed, takes the next bar. Longs keep maker_first as the
frozen book has it. The C2 maker book already makes both sides, so this rule
does not change it. Defaults stay empty, which is maker_first.

Same FIT / VAL / OOS gates. One variant.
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

    def one(maker, stop, pl, vs, bandit, entries):
        cfg = CH.ChampConfig(
            start_eq=10_000.0, max_positions=4, hard_stop_pct=stop,
            profit_lock=pl, vol_scale=vs, maker_first=maker, soft_bandit=bandit,
            maker_entries=entries,
        )
        _, eq, meta = CH.run_champ_slots(panel, L, S, X, score, "2026-06-08", "2026-12-02", cfg)
        return eq, meta

    rows: dict = {}
    fills: dict = {}
    for name, entries in (("base", ""), ("maker_short", "short")):
        s55, s55m = one(False, 0.15, False, False, False, entries)
        taker, maker = [], []
        taker_fills = maker_fills = 0
        for w, stop, pl, vs in R1.FROZEN_C2:
            eq_t, meta_t = one(False, stop, pl, vs, True, entries)
            eq_m, meta_m = one(True, stop, pl, vs, True, entries)
            taker.append((w, eq_t))
            maker.append((w, eq_m))
            taker_fills += meta_t["maker_fills"]
            maker_fills += meta_m["maker_fills"]
        book_eq = {"S55": s55, "C2_taker": R1.blend(taker), "C2_maker": R1.blend(maker)}
        fills[name] = {
            "S55_maker_fills": s55m["maker_fills"],
            "S55_taker_fills": s55m["taker_fills"],
            "C2_taker_maker_fills": taker_fills,
            "C2_maker_maker_fills": maker_fills,
        }
        for book, eq in book_eq.items():
            rows.setdefault(book, {})[name] = {
                "fit": R1.metrics(eq, *R1.FIT),
                "val": R1.metrics(eq, *R1.VAL),
                "oos": R1.metrics(eq, *R1.OOS),
            }
        print("finished", name, fills[name], flush=True)

    verdict = {}
    for book, alts in rows.items():
        base, m = alts["base"], alts["maker_short"]
        nominated = m["fit"]["ret"] >= base["fit"]["ret"] and _passes(base, m, "val", 1.0)
        meaningful = nominated and _passes(base, m, "oos", 1.0)
        verdict[book] = {
            "nominee_from_fit_and_val": "maker_short" if nominated else None,
            "meaningful_oos_change": meaningful,
        }

    out = {"results": rows, "fills": fills, "verdict": verdict}
    Path("/workspace/s55/c2_s55_iterate8.json").write_text(json.dumps(out, indent=2))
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
