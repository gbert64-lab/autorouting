#!/usr/bin/env python3
"""Round 2. Locked from round-1 FIT/VAL, not from OOS.

Round 1 rejected every overlay. The only S55 candidate that raised FIT and VAL
return (vol stop k=2, floor 4%) missed the VAL drawdown gate (9.61% vs 5.78%).
Dai (International Review of Finance, 2021) and Fan, Qiao, Zhang (JFM 2024) both
say tight stops lose their benefit once costs are included. Round 2 therefore
raises the vol-stop floor, and separately requires the genome signal to persist
for 2 or 3 hours before entry (Ayuso: the fast component of a funding/price
spread is the part that does not survive costs; round 1 already showed that
holding longer by deleting the genome exit does not).

Same FIT / VAL / OOS gates as c2_s55_iterate.py. Round-1 json is not rewritten.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c2_s55_iterate as R1

OVERLAYS = {
    "base": {},
    "vol_floor_10": {"vol_stop_k": 2.0, "vol_stop_floor": 0.10},
    "vol_floor_12": {"vol_stop_k": 2.0, "vol_stop_floor": 0.12},
    "vol_floor_10_k3": {"vol_stop_k": 3.0, "vol_stop_floor": 0.10},
    "widen_only": {"vol_stop_k": 2.0, "vol_stop_floor": None},  # floor filled with that book's own hard stop
}


def persist(sig: np.ndarray, n: int) -> np.ndarray:
    out = sig.copy()
    for k in range(1, n):
        prev = np.zeros_like(sig)
        prev[k:] = sig[:-k]
        out &= prev
    return out


def main():
    import kalshi_alpha_suite as KAS
    import s55_champion_lab as CH
    import sim_v2
    import compare_live_s55 as CL

    KAS.fee_tier0 = lambda tk: (
        (0.72, 0.12, False) if tk in (KAS.METALS_4 + KAS.INDICES_2) else (12.0, 2.0, tk in KAS.EQUITIES_8)
    )
    panel = KAS.load_bidask_panel(CL.LIVE_TOP10)
    genome = json.loads(Path("/workspace/s55/genome.json").read_text())
    L, S, X, _ = sim_v2.extract_s55_signals(panel, genome)
    score = np.where(np.isfinite(panel["fr24"]), np.abs(panel["fr24"]), 0.0)
    signal_sets = {
        "raw": (L, S),
        "persist_2": (persist(L, 2), persist(S, 2)),
        "persist_3": (persist(L, 3), persist(S, 3)),
    }

    def one(Ls, Ss, maker, stop, pl, vs, bandit, overlay) -> pd.Series:
        ov = dict(overlay)
        if ov.get("vol_stop_floor") is None and ov.get("vol_stop_k") is not None:
            ov["vol_stop_floor"] = stop
        cfg = CH.ChampConfig(
            start_eq=10_000.0, max_positions=4, hard_stop_pct=stop,
            profit_lock=pl, vol_scale=vs, maker_first=maker, soft_bandit=bandit, **ov,
        )
        _, eq, _ = CH.run_champ_slots(panel, Ls, Ss, X, score, "2026-06-08", "2026-12-02", cfg)
        return eq

    books = {}
    jobs = [("base", "raw", {})] + [(n, "raw", ov) for n, ov in OVERLAYS.items() if n != "base"]
    jobs += [("persist_2", "persist_2", {}), ("persist_3", "persist_3", {})]
    for name, sig_name, overlay in jobs:
        Ls, Ss = signal_sets[sig_name]
        books[("S55", name)] = one(Ls, Ss, False, 0.15, False, False, False, overlay)
        taker, maker = [], []
        for w, stop, pl, vs in R1.FROZEN_C2:
            taker.append((w, one(Ls, Ss, False, stop, pl, vs, True, overlay)))
            maker.append((w, one(Ls, Ss, True, stop, pl, vs, True, overlay)))
        books[("C2_taker", name)] = R1.blend(taker)
        books[("C2_maker", name)] = R1.blend(maker)
        print(f"finished {name}", flush=True)

    rows = {}
    for (book, name), eq in books.items():
        rows.setdefault(book, {})[name] = {
            "fit": R1.metrics(eq, *R1.FIT),
            "val": R1.metrics(eq, *R1.VAL),
            "oos": R1.metrics(eq, *R1.OOS),
        }

    verdict = {}
    for book, variants in rows.items():
        base = variants["base"]
        nominee, best = None, base["val"]["sh"]
        for name, m in variants.items():
            if name == "base":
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

    out = {"parent": "c2_s55_iterate.json", "results": rows, "verdict": verdict}
    Path("/workspace/s55/c2_s55_iterate2.json").write_text(json.dumps(out, indent=2))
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
