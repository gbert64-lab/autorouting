#!/usr/bin/env python3
"""Round 7. Two rules, each judged against the frozen book on its own.

1. skip_trend_vs_stop. Do not open a trade when the prior 168h move already
   exceeds that config's own hard stop, against the trade. The stop is the
   loss the book has already agreed to take. Fading a larger move spends the
   stop on entry. On the fit window this removes 6 of 39 live-S55 trades and
   those 6 net about zero, so the rule is not a fit-window profit mine.
   Moreira and Muir are not the source of this one. It is the stop the book
   already uses, applied one decision earlier.

2. book_vol_scale. Moreira and Muir, Journal of Finance (2017), scale a
   portfolio by recent variance because low-vol periods have higher Sharpe.
   This book already clips a coin's size with 0.65 / annualized vol inside
   [0.55, 1.35]. The same clip, on the book's own trailing 72 hourly returns,
   is the version that adds no new number. A pre-check on the frozen S55
   equity shows that scalar sits on the 1.35 cap about three quarters of the
   time, so this is mostly a calm-period leverage increase. It is still run,
   because the drawdown gate is the test of whether that leverage is tolerable.

The 8% UTC-day halt from round 6 is not re-run. It raised the fit return and
left September unchanged, and it never fired on either C2 book.

A separate measurement, not a candidate: the published C2 weight matrix sizes
a vol-scaled slot with ann_vol at the same bar as the open. That bar's
close-to-close return is not known at the open. vol_lag=1 uses the prior bar.
vol_lag=0 is the published path and must still land on the $500 checksums.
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
import small_account_sweep as SW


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

    def one(maker, stop, pl, vs, bandit, **flags):
        cfg = CH.ChampConfig(
            start_eq=10_000.0, max_positions=4, hard_stop_pct=stop,
            profit_lock=pl, vol_scale=vs, maker_first=maker, soft_bandit=bandit,
            **flags,
        )
        _, eq, _ = CH.run_champ_slots(panel, L, S, X, score, "2026-06-08", "2026-12-02", cfg)
        return eq

    variants = (
        ("base", {}),
        ("skip_trend", {"skip_trend_vs_stop": True}),
        ("book_vol", {"book_vol_scale": True}),
    )
    rows: dict = {}
    for name, flags in variants:
        s55 = one(False, 0.15, False, False, False, **flags)
        taker, maker = [], []
        for w, stop, pl, vs in R1.FROZEN_C2:
            taker.append((w, one(False, stop, pl, vs, True, **flags)))
            maker.append((w, one(True, stop, pl, vs, True, **flags)))
        for book, eq in (("S55", s55), ("C2_taker", R1.blend(taker)), ("C2_maker", R1.blend(maker))):
            rows.setdefault(book, {})[name] = {
                "fit": R1.metrics(eq, *R1.FIT),
                "val": R1.metrics(eq, *R1.VAL),
                "oos": R1.metrics(eq, *R1.OOS),
            }
        print("finished", name, flush=True)

    verdict = {}
    for book, alts in rows.items():
        base = alts["base"]
        cleared = []
        for name in ("skip_trend", "book_vol"):
            m = alts[name]
            if m["fit"]["ret"] >= base["fit"]["ret"] and _passes(base, m, "val", 1.0):
                cleared.append(name)
        nominee = cleared[0] if len(cleared) == 1 else None
        meaningful = bool(nominee) and _passes(base, alts[nominee], "oos", 1.0)
        verdict[book] = {
            "cleared_fit_and_val": cleared,
            "nominee_from_fit_and_val": nominee,
            "meaningful_oos_change": meaningful,
        }

    # Published C2 integer account: confirm vol_lag=0, then measure vol_lag=1.
    causal = {}
    for maker, label, checksum in ((False, "C2_taker_500", 1067.81), (True, "C2_maker_500", 1163.82)):
        built = {}
        for lag in (0, 1):
            W = None
            for w, stop, pl, vs in R1.FROZEN_C2:
                cfg = CH.ChampConfig(
                    max_positions=4, hard_stop_pct=stop, profit_lock=pl, vol_scale=vs,
                    maker_first=maker, soft_bandit=True,
                )
                wt = SW.extract_subbook_weight_matrix(
                    panel, L, S, X, score, "2026-06-08", "2026-12-02", cfg, vol_lag=lag,
                )
                W = w * wt if W is None else W + w * wt
            eq, info = SW.simulate_unified_integer_account(panel, W, 500.0, maker_first=maker)
            built[lag] = {"end_usd": round(float(eq.iloc[-1]), 2), "info": info, "metrics": {
                "fit": R1.metrics(eq, *R1.FIT),
                "val": R1.metrics(eq, *R1.VAL),
                "oos": R1.metrics(eq, *R1.OOS),
            }}
            print("causal", label, "lag", lag, built[lag]["end_usd"], flush=True)
        if abs(built[0]["end_usd"] - checksum) > 0.02:
            raise SystemExit(f"published checksum moved for {label}: {built[0]['end_usd']} vs {checksum}")
        causal[label] = {
            "published_end_usd": built[0]["end_usd"],
            "causal_vol_end_usd": built[1]["end_usd"],
            "published": built[0]["metrics"],
            "causal_vol": built[1]["metrics"],
            "published_fills": built[0]["info"]["fills"],
            "causal_fills": built[1]["info"]["fills"],
        }

    out = {"results": rows, "verdict": verdict, "c2_vol_lookahead": causal}
    Path("/workspace/s55/c2_s55_iterate7.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(verdict, indent=2))
    for book, alts in rows.items():
        print(f"\n== {book}")
        for name, m in alts.items():
            print(
                f"  {name:16} FIT {m['fit']['ret']:7.2f}% sh {m['fit']['sh']:5.2f} dd {m['fit']['dd']:5.2f}"
                f"  VAL {m['val']['ret']:7.2f}% sh {m['val']['sh']:5.2f} dd {m['val']['dd']:5.2f}"
                f"  OOS {m['oos']['ret']:7.2f}% sh {m['oos']['sh']:5.2f} dd {m['oos']['dd']:5.2f}"
            )
    print(json.dumps(causal, indent=2))


if __name__ == "__main__":
    main()
