#!/usr/bin/env python3
"""Twenty ways to keep an open profit. Locked before the run.

Each rule is a different mechanism. The numbers inside a rule are part of
the definition, not a search. Nothing is dropped or tightened after the
result. The later window is scored only after a book clears the fit window
and September. Defaults stay off.

1  pk_lock       The engine's own lock: +10% moves the stop to +1%, +20% trails 8% under the peak.
2  day_flip      Exit a green trade when the day's return flips against it.
3  three_against Exit a green trade after three hourly closes in a row against it.
4  range_trail   Arm and trail by the prior 24-hour high-low range.
5  atr3          Arm at one prior-day average hourly range. Trail three of those ranges under the peak.
6  fee_bank      Exit the first time the gain covers 20 taker round trips.
7  green_day     After 24 hours, if the trade is still green, the stop sits at the entry.
8  stall         After 48 hours, exit a green trade that is below its gain of 24 hours ago.
9  half_at_cost  Sell half the first time the gain covers 10 taker round trips.
10 two_step      Sell a third at twice the prior 24-hour range, and half the rest at four times that range.
11 adverse_hour  Exit a green trade when this hour moves against it by more than its own prior-day median hour.
12 lock_12       Once the trade has been green, the stop ratchets to the close of 12 hours ago when that close is still a gain.
13 funding_bank  Exit a green trade when funding paid exceeds a quarter of the open profit.
14 peak_age      Exit a green trade whose peak gain is 18 hours old or older.
15 book_profit   Sell half when the open dollar profit reaches 2% of equity.
16 whipsaw       Exit the third time the open profit changes sign, if it is green again.
17 half_hard     Once the trade has been green, the hard stop is half as wide.
18 session_bank  On the first hour of a UTC day, lock the stop at the prior day's close if that close was a gain.
19 mom6          Exit a green trade when the last 6 hours moved against it.
20 four_of_six   Exit a green trade when at least four of the last six hours moved against it.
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
    "pk_lock",
    "day_flip",
    "three_against",
    "range_trail",
    "atr3",
    "fee_bank",
    "green_day",
    "stall",
    "half_at_cost",
    "two_step",
    "adverse_hour",
    "lock_12",
    "funding_bank",
    "peak_age",
    "book_profit",
    "whipsaw",
    "half_hard",
    "session_bank",
    "mom6",
    "four_of_six",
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
    Path("/workspace/s55/c2_s55_keep20.json").write_text(json.dumps(out, indent=2))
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
