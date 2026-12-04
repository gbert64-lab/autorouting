#!/usr/bin/env python3
"""Twenty more ways to keep an open profit. Locked before the run.

These are not retunes of the first twenty. The numbers that appear are
taken from the frozen book: the existing stop, one day, half the hold,
half the other names. Nothing is dropped or tightened after the result.
The later window is scored only after a book clears the fit window and
September. Defaults stay off.

"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import c2_s55_iterate as R1
import compare_live_s55 as CL
import kalshi_alpha_suite as KAS
import s55_champion_lab as CH
import sim_v2

MODES = (
    "scratch",
    "one_r",
    "entry_bar",
    "own_vol",
    "day_cycle",
    "signal_flip",
    "better_slot",
    "weaker_green",
    "weekend_flat",
    "spread_worse",
    "oi_against",
    "mae_range",
    "red_after_green_day",
    "earned_stop",
    "all_green_day",
    "quiet_after",
    "mid_hold",
    "funding_against",
    "book_turn",
    "failed_push",
)


def _passes(base: dict, m: dict, window: str, extra_ret: float) -> bool:
    return (
        m[window]["ret"] >= base[window]["ret"] + extra_ret
        and m[window]["sh"] >= base[window]["sh"]
        and m[window]["dd"] <= base[window]["dd"] + 1.0
    )


def main():
    assert len(MODES) == 20
    KAS.fee_tier0 = lambda tk: (
        (0.72, 0.12, False) if tk in (KAS.METALS_4 + KAS.INDICES_2) else (12.0, 2.0, tk in KAS.EQUITIES_8)
    )
    panel = KAS.load_bidask_panel(CL.LIVE_TOP10)
    genome = json.loads(Path("/workspace/s55/genome.json").read_text())
    L, S, X, _ = sim_v2.extract_s55_signals(panel, genome)
    score = np.where(np.isfinite(panel["fr24"]), np.abs(panel["fr24"]), 0.0)

    def one(maker, stop, pl, vs, bandit, mode):
        cfg = CH.ChampConfig(
            start_eq=10_000.0, max_positions=4, hard_stop_pct=stop,
            profit_lock=pl, vol_scale=vs, maker_first=maker, soft_bandit=bandit,
            profit_keep=mode,
        )
        _trades, eq, meta = CH.run_champ_slots(panel, L, S, X, score, "2026-06-08", "2026-12-02", cfg)
        reasons = meta["reasons"]
        return eq, {
            "trades": meta["trades"],
            "keep": int(reasons.get("keep", 0)),
        }

    variants = (("base", None),) + tuple((name, name) for name in MODES)
    rows = {}
    fired = {}
    for name, mode in variants:
        s55, info55 = one(False, 0.15, False, False, False, mode)
        taker, maker = [], []
        kt = km = nt = nm = 0
        for w, stop, pl, vs in R1.FROZEN_C2:
            eq_t, it = one(False, stop, pl, vs, True, mode)
            eq_m, im = one(True, stop, pl, vs, True, mode)
            taker.append((w, eq_t))
            maker.append((w, eq_m))
            kt += it["keep"]
            km += im["keep"]
            nt += it["trades"]
            nm += im["trades"]
        fired[name] = {
            "S55_trades": info55["trades"], "S55_keep": info55["keep"],
            "C2_taker_trades": nt, "C2_taker_keep": kt,
            "C2_maker_trades": nm, "C2_maker_keep": km,
        }
        for book, eq in (("S55", s55), ("C2_taker", R1.blend(taker)), ("C2_maker", R1.blend(maker))):
            rows.setdefault(book, {})[name] = {
                "fit": R1.metrics(eq, *R1.FIT),
                "val": R1.metrics(eq, *R1.VAL),
                "oos": R1.metrics(eq, *R1.OOS),
            }
        print("finished", name, fired[name]["S55_trades"], fired[name]["S55_keep"], flush=True)

    verdict = {}
    for book, alts in rows.items():
        base = alts["base"]
        verdict[book] = {}
        for name in MODES:
            m = alts[name]
            nominated = m["fit"]["ret"] >= base["fit"]["ret"] and _passes(base, m, "val", 1.0)
            verdict[book][name] = {
                "nominee_from_fit_and_val": name if nominated else None,
                "meaningful_oos_change": bool(nominated and _passes(base, m, "oos", 1.0)),
            }
    out = {"modes": list(MODES), "activity": fired, "results": rows, "verdict": verdict}
    Path("/workspace/s55/c2_s55_keep40.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(verdict, indent=2))
    for book, alts in rows.items():
        print(f"\n== {book}")
        for name, m in alts.items():
            mark = ""
            if name != "base":
                v = verdict[book][name]
                if v["meaningful_oos_change"]:
                    mark = "  FULL"
                elif v["nominee_from_fit_and_val"]:
                    mark = "  FIT+SEP"
            print(
                f"  {name:16} FIT {m['fit']['ret']:7.2f}% sh {m['fit']['sh']:5.2f} dd {m['fit']['dd']:5.2f}"
                f"  VAL {m['val']['ret']:7.2f}% sh {m['val']['sh']:5.2f} dd {m['val']['dd']:5.2f}"
                f"  OOS {m['oos']['ret']:7.2f}% sh {m['oos']['sh']:5.2f} dd {m['oos']['dd']:5.2f}{mark}"
            )


if __name__ == "__main__":
    main()
