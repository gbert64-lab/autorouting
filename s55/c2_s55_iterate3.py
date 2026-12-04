#!/usr/bin/env python3
"""Round 3. The rank key, which rounds 1-2 did not touch.

run_champ_slots orders candidates by score and keeps max_positions of them.
The published books set score = abs(fr24). The frozen genome also emits a size
in [0, 3] (engine.signals). Fan, Qiao, Zhang (JFM 2024) find stops and factor
premia work best under high-conviction weights. This round swaps only the rank
key. Stops, exits, bag weights, and fees stay frozen.

Same FIT / VAL / OOS gates as c2_s55_iterate.py.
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
    L, S, X, sz = sim_v2.extract_s55_signals(panel, genome)
    fr = np.where(np.isfinite(panel["fr24"]), np.abs(panel["fr24"]), 0.0)
    scores = {
        "abs_fr24": fr,
        "genome_size": np.where(np.isfinite(sz), sz, 0.0),
        "fr_times_size": fr * (1.0 + np.where(np.isfinite(sz), sz, 0.0)),
    }
    print(
        "size mean/std",
        round(float(np.nanmean(sz)), 3),
        round(float(np.nanstd(sz)), 3),
        "frac>0",
        round(float(np.mean(sz > 0)), 3),
    )

    def run_book(score, maker_s55_only=False):
        def one(maker, stop, pl, vs, bandit):
            cfg = CH.ChampConfig(
                start_eq=10_000.0, max_positions=4, hard_stop_pct=stop,
                profit_lock=pl, vol_scale=vs, maker_first=maker, soft_bandit=bandit,
            )
            _, eq, _ = CH.run_champ_slots(panel, L, S, X, score, "2026-06-08", "2026-12-02", cfg)
            return eq
        s55 = one(False, 0.15, False, False, False)
        taker, maker = [], []
        for w, stop, pl, vs in R1.FROZEN_C2:
            taker.append((w, one(False, stop, pl, vs, True)))
            maker.append((w, one(True, stop, pl, vs, True)))
        return s55, R1.blend(taker), R1.blend(maker)

    rows = {}
    for name, score in scores.items():
        s55, taker, maker = run_book(score)
        for book, eq in (("S55", s55), ("C2_taker", taker), ("C2_maker", maker)):
            rows.setdefault(book, {})[name] = {
                "fit": R1.metrics(eq, *R1.FIT),
                "val": R1.metrics(eq, *R1.VAL),
                "oos": R1.metrics(eq, *R1.OOS),
            }
        print("finished", name, flush=True)

    verdict = {}
    for book, variants in rows.items():
        base = variants["abs_fr24"]
        nominee, best = None, base["val"]["sh"]
        for name, m in variants.items():
            if name == "abs_fr24":
                continue
            fit_ok = m["fit"]["ret"] >= base["fit"]["ret"]
            val_ok = (
                m["val"]["ret"] >= base["val"]["ret"] + 1.0
                and m["val"]["sh"] >= base["val"]["sh"]
                and m["val"]["dd"] <= base["val"]["dd"] + 1.0
            )
            if fit_ok and val_ok and m["val"]["sh"] > best:
                nominee, best = name, m["val"]["sh"]
        meaningful = False
        if nominee is not None:
            m = variants[nominee]
            meaningful = (
                m["oos"]["ret"] >= base["oos"]["ret"] + 1.0
                and m["oos"]["sh"] >= base["oos"]["sh"]
                and m["oos"]["dd"] <= base["oos"]["dd"] + 1.0
            )
        verdict[book] = {"nominee_from_fit_and_val": nominee, "meaningful_oos_change": meaningful}

    Path("/workspace/s55/c2_s55_iterate3.json").write_text(json.dumps({"results": rows, "verdict": verdict}, indent=2))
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
