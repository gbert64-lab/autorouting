#!/usr/bin/env python3
"""Round 9. Skip a new entry when the name traded under $1,000,000 in the last 24 hours.

Amihud and Mendelson (Journal of Financial Economics, 1986) price illiquidity
as a cost the taker pays up front. The published entry cap is a 15 bp spread.
It says nothing about how much traded. A slot on the $10k book is about $2,500.
One million dollars of trailing dollar volume is a round floor near the 10th
percentile of fit-window S55 entries, so the thin tail is the part that is
skipped. The fit-window profit of that tail was not used to pick the number.

The check uses vol24h_usd at the decision close. The fill is still the next
open. Default is unset, which is the frozen book. Same FIT / VAL / OOS gates.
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

FLOOR = 1_000_000.0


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

    def one(maker, stop, pl, vs, bandit, floor):
        cfg = CH.ChampConfig(
            start_eq=10_000.0, max_positions=4, hard_stop_pct=stop,
            profit_lock=pl, vol_scale=vs, maker_first=maker, soft_bandit=bandit,
            min_vol24h_usd=floor,
        )
        tr, eq, _ = CH.run_champ_slots(panel, L, S, X, score, "2026-06-08", "2026-12-02", cfg)
        return tr, eq

    rows = {}
    trades = {}
    for name, floor in (("base", None), ("vol_floor_1m", FLOOR)):
        s55_tr, s55 = one(False, 0.15, False, False, False, floor)
        taker, maker = [], []
        taker_n = maker_n = 0
        for w, stop, pl, vs in R1.FROZEN_C2:
            tr_t, eq_t = one(False, stop, pl, vs, True, floor)
            tr_m, eq_m = one(True, stop, pl, vs, True, floor)
            taker.append((w, eq_t))
            maker.append((w, eq_m))
            taker_n += len(tr_t)
            maker_n += len(tr_m)
        trades[name] = {"S55": len(s55_tr), "C2_taker": taker_n, "C2_maker": maker_n}
        for book, eq in (("S55", s55), ("C2_taker", R1.blend(taker)), ("C2_maker", R1.blend(maker))):
            rows.setdefault(book, {})[name] = {
                "fit": R1.metrics(eq, *R1.FIT),
                "val": R1.metrics(eq, *R1.VAL),
                "oos": R1.metrics(eq, *R1.OOS),
            }
        print("finished", name, trades[name], flush=True)

    verdict = {}
    for book, alts in rows.items():
        base, m = alts["base"], alts["vol_floor_1m"]
        nominated = m["fit"]["ret"] >= base["fit"]["ret"] and _passes(base, m, "val", 1.0)
        verdict[book] = {
            "nominee_from_fit_and_val": "vol_floor_1m" if nominated else None,
            "meaningful_oos_change": nominated and _passes(base, m, "oos", 1.0),
        }
    out = {"floor_usd": FLOOR, "trades": trades, "results": rows, "verdict": verdict}
    Path("/workspace/s55/c2_s55_iterate9.json").write_text(json.dumps(out, indent=2))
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
