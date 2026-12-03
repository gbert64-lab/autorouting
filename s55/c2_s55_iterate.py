#!/usr/bin/env python3
"""Pre-registered iteration on live S55 and both C2 books (taker blend and maker blend).

Literature this round (not used to pick a number after seeing results):
  Schmeling, Schrimpf, Todorov; Ackerer, Hugonnier, Jermann; arXiv:2510.14435 (2025):
      classic perp-funding carry Sharpe collapsed after 2024 and was negative in 2025.
      This run does not add a funding-carry sleeve. Train funding PnL on these books is ~0.
  Ayuso (funding-carry-analysis, 2024-2026): active trading of a funding spread dies to costs;
      the patient book survives. Tested here as ignore_genome_exit (hold to the 168h cap
      unless the stop hits) which cuts one source of round-trips.
  Leung and Zhang, Applied Mathematics & Optimization (2019): a profit target plus a trail
      beats a trail alone, and a tight trail realizes its own giveback.
      Tested here as a one-shot scale-out of half the contracts at +10% and at +20%.
  Fan, Qiao, Zhang, Journal of Futures Markets (2024): commodity-factor stops work better
      when the threshold scales with realized volatility.
      Tested here as stop = clip(k * 1-day vol, 4%, 20%) with k in {2, 3}, set at entry
      from vol72 of the prior bar.

Protocol, fixed before the run:
  FIT  2026-06-08 .. 2026-08-31   eligibility
  VAL  2026-09-01 .. 2026-09-30   confirmation
  OOS  2026-10-01 .. 2026-12-02   reported once for the nominee; cannot choose a different nominee
  Fees: FCM Tier-0 override (12.0/2.0 crypto, 0.72/0.12 metals). Same engine as run_champ_slots.
  A variant is nominated on a book only if FIT return >= baseline FIT return and
  VAL return >= baseline VAL return + 1.0 percentage point and
  VAL Sharpe >= baseline VAL Sharpe and
  VAL max drawdown <= baseline VAL max drawdown + 1.0 percentage point.
  It is a meaningful change only if that nominee also clears the same return / Sharpe / drawdown
  tests on OOS. Otherwise the frozen book stays the book.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_live_s55 as CL
import kalshi_alpha_suite as KAS
import s55_champion_lab as CH
import sim_v2

FROZEN_C2 = [
    (10 / 30, 0.08, False, True),
    (9 / 30, 0.12, True, True),
    (6 / 30, 0.08, True, True),
    (2 / 30, 0.12, False, False),
    (2 / 30, 0.15, True, True),
    (1 / 30, 0.08, False, False),
]
OVERLAYS = {
    "base": {},
    "no_genome_exit": {"ignore_genome_exit": True},
    "scale_out_10": {"scale_out_ret": 0.10},
    "scale_out_20": {"scale_out_ret": 0.20},
    "vol_stop_2": {"vol_stop_k": 2.0},
    "vol_stop_3": {"vol_stop_k": 3.0},
}
FIT = ("2026-06-08", "2026-08-31")
VAL = ("2026-09-01", "2026-09-30")
OOS = ("2026-10-01", "2026-12-02")


def metrics(eq: pd.Series, a: str, b: str) -> dict:
    sd = eq.resample("1D").last().dropna().loc[a:b]
    r = sd.pct_change().dropna()
    dd = float(np.max(1.0 - sd.values / np.maximum.accumulate(sd.values)))
    sh = float(np.mean(r.values) / (np.std(r.values, ddof=1) + 1e-12) * np.sqrt(365.0))
    ret = float(sd.iloc[-1] / sd.iloc[0] - 1.0) * 100.0
    return {"ret": round(ret, 2), "dd": round(dd * 100.0, 2), "sh": round(sh, 2), "days": int(len(sd))}


def blend(curves: list[tuple[float, pd.Series]]) -> pd.Series:
    daily = [(w, eq.resample("1D").last()) for w, eq in curves]
    idx = daily[0][1].index
    r = None
    for w, eq in daily:
        ri = eq.reindex(idx).ffill().pct_change().fillna(0.0)
        r = w * ri if r is None else r + w * ri
    return 10_000.0 * (1.0 + r).cumprod()


def main():
    KAS.fee_tier0 = lambda tk: (
        (0.72, 0.12, False) if tk in (KAS.METALS_4 + KAS.INDICES_2) else (12.0, 2.0, tk in KAS.EQUITIES_8)
    )
    panel = KAS.load_bidask_panel(CL.LIVE_TOP10)
    genome = json.loads(Path("/workspace/s55/genome.json").read_text())
    L, S, X, _ = sim_v2.extract_s55_signals(panel, genome)
    score = np.where(np.isfinite(panel["fr24"]), np.abs(panel["fr24"]), 0.0)

    def one(maker: bool, stop: float, pl: bool, vs: bool, bandit: bool, overlay: dict) -> pd.Series:
        cfg = CH.ChampConfig(
            start_eq=10_000.0,
            max_positions=4,
            hard_stop_pct=stop,
            profit_lock=pl,
            vol_scale=vs,
            maker_first=maker,
            soft_bandit=bandit,
            **overlay,
        )
        _, eq, _ = CH.run_champ_slots(panel, L, S, X, score, "2026-06-08", "2026-12-02", cfg)
        return eq

    books = {}
    for name, overlay in OVERLAYS.items():
        books[("S55", name)] = one(False, 0.15, False, False, False, overlay)
        taker = []
        maker = []
        for w, stop, pl, vs in FROZEN_C2:
            taker.append((w, one(False, stop, pl, vs, True, overlay)))
            maker.append((w, one(True, stop, pl, vs, True, overlay)))
        books[("C2_taker", name)] = blend(taker)
        books[("C2_maker", name)] = blend(maker)
        print(f"finished {name}", flush=True)

    rows = {}
    for (book, name), eq in books.items():
        rows.setdefault(book, {})[name] = {
            "fit": metrics(eq, *FIT),
            "val": metrics(eq, *VAL),
            "oos": metrics(eq, *OOS),
        }

    verdict = {}
    for book, variants in rows.items():
        base = variants["base"]
        nominee = None
        best_val_sh = base["val"]["sh"]
        for name, m in variants.items():
            if name == "base":
                continue
            fit_ok = m["fit"]["ret"] >= base["fit"]["ret"]
            val_ok = (
                m["val"]["ret"] >= base["val"]["ret"] + 1.0
                and m["val"]["sh"] >= base["val"]["sh"]
                and m["val"]["dd"] <= base["val"]["dd"] + 1.0
            )
            if fit_ok and val_ok and m["val"]["sh"] > best_val_sh:
                nominee = name
                best_val_sh = m["val"]["sh"]
        meaningful = False
        if nominee is not None:
            m = variants[nominee]
            meaningful = (
                m["oos"]["ret"] >= base["oos"]["ret"] + 1.0
                and m["oos"]["sh"] >= base["oos"]["sh"]
                and m["oos"]["dd"] <= base["oos"]["dd"] + 1.0
            )
        verdict[book] = {
            "nominee_from_fit_and_val": nominee,
            "meaningful_oos_change": meaningful,
            "frozen_book_stands": not meaningful,
        }

    out = {
        "protocol": {
            "fit": FIT,
            "val": VAL,
            "oos": OOS,
            "fees": "FCM 12.0/2.0 crypto-equity, 0.72/0.12 metals-indices",
            "promote_if": "fit ret>=base, val ret>=base+1pp, val sharpe>=base, val dd<=base+1pp; then oos same tests",
            "papers": [
                "arXiv:2510.14435 carry compression — no funding sleeve added",
                "Ayuso funding-carry-analysis — no_genome_exit",
                "Leung & Zhang 2019 — scale_out_10 and scale_out_20",
                "Fan, Qiao, Zhang 2024 JFM — vol_stop_2 and vol_stop_3",
            ],
        },
        "results": rows,
        "verdict": verdict,
    }
    Path("/workspace/s55/c2_s55_iterate.json").write_text(json.dumps(out, indent=2))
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
