#!/usr/bin/env python3
"""Three mechanisms the skip loop never ran. Locked before the run.

1. early_trail. Once a position's peak close-to-close gain reaches 8%, the
   stop sits at that peak minus 8%. The arm and the giveback are both 8%.
   This is earlier than the 20% profit-lock trail, and it is not a
   volatility floor.

2. stack_hedge. When three or more shorts are open and a slot is free, buy
   the flat name with the highest positive day return. One hedge, one slot,
   closed when shorts fall below three or after 24 hours. The shorts stay on.
   This is not the same-side cap.

3. maxhold 96. Every position still open at 96 hours exits. The genome exit
   and the 15% stop stay. 96 hours was locked here. It is not the 72-hour
   loser clock and not the extra day for a winner.

Same FIT / September / October-December gate as the frozen books. A later
window is scored only after a book clears the fit window and September.
Binance is a separate file and cannot nominate.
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
        trades, eq, meta = CH.run_champ_slots(panel, L, S, X, score, "2026-06-08", "2026-12-02", cfg)
        reasons = meta["reasons"]
        return eq, {
            "trades": meta["trades"],
            "early_trail_exits": int(reasons.get("early_trail", 0)),
            "hedge_exits": int(reasons.get("hedge_off", 0)),
            "maxhold_exits": int(reasons.get("maxhold", 0)),
        }

    variants = (
        ("base", {}),
        ("trail", {"early_trail": True}),
        ("hedge", {"stack_hedge": True}),
        ("hold96", {"maxhold": 96}),
    )
    rows = {}
    fired = {}
    for name, kw in variants:
        s55, info55 = one(False, 0.15, False, False, False, **kw)
        taker, maker = [], []
        info_t = {"trades": 0, "early_trail_exits": 0, "hedge_exits": 0, "maxhold_exits": 0}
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
        print("finished", name, fired[name], flush=True)

    verdict = {}
    for book, alts in rows.items():
        base = alts["base"]
        verdict[book] = {}
        for name in ("trail", "hedge", "hold96"):
            m = alts[name]
            nominated = m["fit"]["ret"] >= base["fit"]["ret"] and _passes(base, m, "val", 1.0)
            verdict[book][name] = {
                "nominee_from_fit_and_val": name if nominated else None,
                "meaningful_oos_change": nominated and _passes(base, m, "oos", 1.0),
            }
    out = {
        "early_trail": {"arm": 0.08, "giveback": 0.08},
        "stack_hedge": {"min_shorts": 3, "max_hours": 24},
        "hold96": {"hours": 96},
        "activity": fired,
        "results": rows,
        "verdict": verdict,
    }
    Path("/workspace/s55/c2_s55_untouched.json").write_text(json.dumps(out, indent=2))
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
