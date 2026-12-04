#!/usr/bin/env python3
"""A few more ways, and combinations, of the exits and hedges left open.

Locked before the run. The 8% trail, the added long, and the 96-hour hold
were already run alone. These are other shapes of the same three ideas,
plus combinations. Nothing here is chosen after seeing the later window.

half_trail: once peak gain reaches 10%, keep half of it.
flat_stop: once peak gain reaches 6%, the stop sits at the entry price.
short_scale: three or more shorts stay open, sized down to two slot-units
    split across them. No added long.
trail_hedge, trail_hold, hedge_hold, all3: the already-run pieces together.
half_scale: half trail plus the short scale.
flat_hedge: flat stop plus the added long.
scale_hold: short scale plus the 96-hour hold.

Same FIT / September / October-December gate. Defaults stay off.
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

    def one(maker, stop, pl, vs, bandit, **kw):
        cfg = CH.ChampConfig(
            start_eq=10_000.0, max_positions=4, hard_stop_pct=stop,
            profit_lock=pl, vol_scale=vs, maker_first=maker, soft_bandit=bandit,
            **kw,
        )
        _trades, eq, meta = CH.run_champ_slots(panel, L, S, X, score, "2026-06-08", "2026-12-02", cfg)
        reasons = meta["reasons"]
        return eq, {
            "trades": meta["trades"],
            "half_trail": int(reasons.get("half_trail", 0)),
            "flat_stop": int(reasons.get("flat_stop", 0)),
            "early_trail": int(reasons.get("early_trail", 0)),
            "hedge_off": int(reasons.get("hedge_off", 0)),
            "maxhold": int(reasons.get("maxhold", 0)),
        }

    variants = (
        ("base", {}),
        ("half", {"half_trail": True}),
        ("flat", {"flat_stop": True}),
        ("scale", {"short_scale": True}),
        ("trail_hedge", {"early_trail": True, "stack_hedge": True}),
        ("trail_hold", {"early_trail": True, "maxhold": 96}),
        ("hedge_hold", {"stack_hedge": True, "maxhold": 96}),
        ("all3", {"early_trail": True, "stack_hedge": True, "maxhold": 96}),
        ("half_scale", {"half_trail": True, "short_scale": True}),
        ("flat_hedge", {"flat_stop": True, "stack_hedge": True}),
        ("scale_hold", {"short_scale": True, "maxhold": 96}),
    )
    rows = {}
    fired = {}
    for name, kw in variants:
        s55, info55 = one(False, 0.15, False, False, False, **kw)
        taker, maker = [], []
        info_t = {"trades": 0, "half_trail": 0, "flat_stop": 0, "early_trail": 0, "hedge_off": 0, "maxhold": 0}
        info_m = dict(info_t)
        for w, stop, pl, vs in R1.FROZEN_C2:
            eq_t, it = one(False, stop, pl, vs, True, **kw)
            eq_m, im = one(True, stop, pl, vs, True, **kw)
            taker.append((w, eq_t))
            maker.append((w, eq_m))
            for dest, src in ((info_t, it), (info_m, im)):
                for k in dest:
                    dest[k] += src[k]
        fired[name] = {"S55": info55, "C2_taker": info_t, "C2_maker": info_m}
        for book, eq in (("S55", s55), ("C2_taker", R1.blend(taker)), ("C2_maker", R1.blend(maker))):
            rows.setdefault(book, {})[name] = {
                "fit": R1.metrics(eq, *R1.FIT),
                "val": R1.metrics(eq, *R1.VAL),
                "oos": R1.metrics(eq, *R1.OOS),
            }
        print("finished", name, {b: fired[name][b]["trades"] for b in fired[name]}, flush=True)

    verdict = {}
    for book, alts in rows.items():
        base = alts["base"]
        verdict[book] = {}
        for name, _kw in variants:
            if name == "base":
                continue
            m = alts[name]
            nominated = m["fit"]["ret"] >= base["fit"]["ret"] and _passes(base, m, "val", 1.0)
            verdict[book][name] = {
                "nominee_from_fit_and_val": name if nominated else None,
                "meaningful_oos_change": bool(nominated and _passes(base, m, "oos", 1.0)),
            }
    out = {
        "locked": {
            "half_trail": {"arm": 0.10, "keep": 0.5},
            "flat_stop": {"arm": 0.06, "floor": 0.0},
            "short_scale": {"min_shorts": 3, "units": 2},
            "combinations": [
                "trail_hedge", "trail_hold", "hedge_hold", "all3",
                "half_scale", "flat_hedge", "scale_hold",
            ],
        },
        "activity": fired,
        "results": rows,
        "verdict": verdict,
    }
    Path("/workspace/s55/c2_s55_untouched2.json").write_text(json.dumps(out, indent=2))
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
