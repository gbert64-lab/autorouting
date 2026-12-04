#!/usr/bin/env python3
"""Shrink a mix of the frozen books toward equal weight, and pick the rule on FIT only.

The five dynamic mixes scored earlier were causal, then compared on the full sample
including 2026-10-01 .. 2026-12-02. That comparison can crown a rule that fit the
later window. This file does not do that.

DeMiguel, Garlappi and Uppal, Review of Financial Studies (2009): on short samples,
equal weight beats mean-variance because the optimized weights fit noise.
Tu and Zhou, Journal of Financial and Quantitative Analysis (2011): the fix is to
shrink the optimized weights back toward equal weight. That is the whole menu.

Protocol, fixed in this file before the run:
  FIT  2026-06-08 .. 2026-08-31   the only window that may choose a rule
  VAL  2026-09-01 .. 2026-09-30   confirmation against equal weight
  OOS  2026-10-01 .. 2026-12-02   scored once for a nominee; cannot pick a different rule
  Weights for day t use returns through t-1. They are held for seven days.
  A rule other than equal weight is eligible only if, on FIT,
    return >= equal-weight return,
    Sharpe >= equal-weight Sharpe,
    max drawdown <= equal-weight max drawdown + 1.0 percentage point.
  The eligible rule with the highest FIT Sharpe is the pick. Ties stay at equal weight.
  It is nominated only if September return >= equal-weight September + 1.0 percentage point,
  September Sharpe >= equal weight, and September max drawdown <= equal weight + 1.0 point.
  A nominee is a meaningful change only if October-December clears the same tests.
  Otherwise equal weight stands. Neighbors are not run after a miss.
  Mixing daily curves charges no fee for changing the mix, which favors the tilts.
  Two universes. frozen3 is Live S55, C2 taker, and C2 maker, known before the search.
  fourteen adds the gate-clearing variants. That list was ranked on the full sample,
  so a pass there is still contaminated by the later window.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import compare_live_s55 as CL
import kalshi_alpha_suite as KAS
import s55_champion_lab as CH
import sim_v2
import c2_s55_iterate as R1

FIT = ("2026-06-08", "2026-08-31")
VAL = ("2026-09-01", "2026-09-30")
OOS = ("2026-10-01", "2026-12-02")
N_MENU = 8

# name, kind, lookback days, fraction pulled back to equal weight, cap as a multiple of 1/N
SCHEMES = (
    ("equal", "equal", 0, 1.0, None),
    ("sharpe30", "sharpe", 30, 0.0, None),
    ("sharpe30_s50", "sharpe", 30, 0.50, None),
    ("sharpe30_s75", "sharpe", 30, 0.75, None),
    ("sharpe60_s75", "sharpe", 60, 0.75, None),
    ("sharpe60_s90", "sharpe", 60, 0.90, None),
    ("invvol60_s75", "invvol", 60, 0.75, None),
    ("cap60_s50", "sharpe", 60, 0.50, 2.0),
)


def choose(fit_rows: dict[str, dict]) -> str:
    """Pick from FIT return, Sharpe, and drawdown only. Ignores every other field."""
    base = fit_rows["equal"]
    best = "equal"
    best_sh = base["sh"]
    for name, m in fit_rows.items():
        if name == "equal":
            continue
        if m["ret"] < base["ret"] or m["sh"] < base["sh"] or m["dd"] > base["dd"] + 1.0:
            continue
        if m["sh"] > best_sh:
            best = name
            best_sh = m["sh"]
    return best


def september_clears(val_m: dict, base_val: dict) -> bool:
    return (
        val_m["ret"] >= base_val["ret"] + 1.0
        and val_m["sh"] >= base_val["sh"]
        and val_m["dd"] <= base_val["dd"] + 1.0
    )


def oos_clears(oos_m: dict, base_oos: dict) -> bool:
    return (
        oos_m["ret"] >= base_oos["ret"] + 1.0
        and oos_m["sh"] >= base_oos["sh"]
        and oos_m["dd"] <= base_oos["dd"] + 1.0
    )


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411385e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    plow = 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
        )
    if p > 1 - plow:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
        )
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    )


def haircut_sharpe(daily: np.ndarray, n_trials: int) -> dict:
    """Harvey and Liu, Journal of Portfolio Management (2015), Bonferroni on the Sharpe."""
    x = np.asarray(daily, float)
    x = x[np.isfinite(x)]
    t_obs = len(x)
    sr_d = float(x.mean() / (x.std(ddof=1) + 1e-12))
    annual = sr_d * math.sqrt(365.0)
    tstat = sr_d * math.sqrt(t_obs)
    p = 2 * (1 - _norm_cdf(abs(tstat)))
    p_adj = min(1.0, n_trials * p)
    if p_adj >= 1:
        cut = 0.0
    else:
        z = _norm_ppf(1 - p_adj / 2)
        cut = (z / math.sqrt(t_obs)) * math.sqrt(365.0)
    return {
        "days": t_obs,
        "sharpe": round(annual, 2),
        "haircut_sharpe": round(cut, 2),
        "trials": n_trials,
        "p": round(p, 4),
        "p_adj": round(p_adj, 4),
    }


def scheme_weights(rets: pd.DataFrame, kind: str, window: int, shrink: float, cap_mult: float | None) -> pd.DataFrame:
    n = rets.shape[1]
    equal = pd.DataFrame(1.0 / n, index=rets.index, columns=rets.columns)
    if kind == "equal":
        raw_w = equal
    else:
        if kind == "sharpe":
            mu = rets.rolling(window, min_periods=window).mean()
            sd = rets.rolling(window, min_periods=window).std(ddof=1)
            score = (mu / sd).shift(1)
        elif kind == "invvol":
            sd = rets.rolling(window, min_periods=window).std(ddof=1).shift(1)
            score = 1.0 / sd.where(sd > 0)
        else:
            raise ValueError(kind)
        ready = score.notna().all(axis=1)
        clipped = score.clip(lower=0).fillna(0.0)
        total = clipped.sum(axis=1)
        w = clipped.div(total.where(total > 0), axis=0)
        if cap_mult is not None:
            w = w.clip(upper=cap_mult / n)
            w = w.div(w.sum(axis=1), axis=0)
        w = (1.0 - shrink) * w + shrink / n
        raw_w = w.where(ready & (total > 0), equal)
    values = raw_w.to_numpy(float)
    held = values.copy()
    for i in range(1, len(held)):
        if i % 7 != 0:
            held[i] = held[i - 1]
    return pd.DataFrame(held, index=rets.index, columns=rets.columns)


def compound(rets: pd.DataFrame, weights: pd.DataFrame) -> pd.Series:
    r = (weights * rets.fillna(0.0)).sum(axis=1)
    return 10_000.0 * (1.0 + r).cumprod()


def full_stats(eq: pd.Series) -> dict:
    v = eq.dropna().to_numpy(float)
    r = np.diff(v) / v[:-1]
    r = r[np.isfinite(r)]
    sh = float(np.mean(r) / (np.std(r, ddof=1) + 1e-12) * np.sqrt(365.0))
    dd = float(np.max(1.0 - v / np.maximum.accumulate(v)) * 100.0)
    return {"end": round(float(v[-1]), 2), "sharpe": round(sh, 2), "dd": round(dd, 2)}


def daily_window(eq: pd.Series, a: str, b: str) -> np.ndarray:
    sd = eq.resample("1D").last().dropna().loc[a:b]
    return sd.pct_change().dropna().to_numpy(float)


def run_universe(rets: pd.DataFrame) -> tuple[dict, dict[str, pd.Series]]:
    curves: dict[str, pd.Series] = {}
    rows: dict[str, dict] = {}
    for name, kind, window, shrink, cap in SCHEMES:
        w = scheme_weights(rets, kind, window, shrink, cap)
        eq = compound(rets, w)
        curves[name] = eq
        rows[name] = {
            "fit": R1.metrics(eq, *FIT),
            "val": R1.metrics(eq, *VAL),
            "oos": R1.metrics(eq, *OOS),
            "full": full_stats(eq),
        }
    picked = choose({name: rows[name]["fit"] for name in rows})
    base = rows["equal"]
    sep = None if picked == "equal" else september_clears(rows[picked]["val"], base["val"])
    nominated = sep is True
    meaningful = nominated and oos_clears(rows[picked]["oos"], base["oos"])
    fit_daily = daily_window(curves[picked], *FIT)
    return {
        "books": list(rets.columns),
        "selected_on_fit": picked,
        "september_clears": sep,
        "nominee": picked if nominated else None,
        "meaningful_oos_change": bool(meaningful),
        "equal_weight_stands": not meaningful,
        "fit_haircut_n8": haircut_sharpe(fit_daily, N_MENU),
        "schemes": rows,
    }, curves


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
            profit_lock=pl, vol_scale=vs, maker_first=maker, soft_bandit=bandit, **kw,
        )
        _, eq, _ = CH.run_champ_slots(panel, L, S, X, score, "2026-06-08", "2026-12-02", cfg)
        return eq.resample("1D").last().dropna()

    def blend(maker, **kw):
        parts = [(w, one(maker, stop, pl, vs, True, **kw)) for w, stop, pl, vs in R1.FROZEN_C2]
        return R1.blend(parts).resample("1D").last().dropna()

    order = [
        "Live S55", "C2 taker", "C2 maker",
        "S55 +2% bounce", "S55 6h cooldown", "S55 quiet push",
        "S55 inventory flip", "S55 book vol", "S55 oi and volume",
        "S55 week flip", "S55 six quiet",
        "Maker quiet vol", "Maker 72h stop", "Maker vol rank",
    ]
    curves = {
        "Live S55": one(False, 0.15, False, False, False),
        "C2 taker": blend(False),
        "C2 maker": blend(True),
        "S55 +2% bounce": one(False, 0.15, False, False, False, skip_short_bounce=0.02),
        "S55 6h cooldown": one(False, 0.15, False, False, False, cool_after_win=6),
        "S55 quiet push": one(False, 0.15, False, False, False, quiet_push=True),
        "S55 inventory flip": one(False, 0.15, False, False, False, oi_flip=12),
        "S55 book vol": one(False, 0.15, False, False, False, book_vol_scale=True),
        "S55 oi and volume": one(False, 0.15, False, False, False, oi_vol=True),
        "S55 week flip": one(False, 0.15, False, False, False, week_flip=True),
        "S55 six quiet": one(False, 0.15, False, False, False, quiet_6=True),
        "Maker quiet vol": blend(True, vol_level=2.0),
        "Maker 72h stop": blend(True, cool_after_stop=72),
        "Maker vol rank": blend(True, vol_rank=3),
    }
    idx = None
    for series in curves.values():
        idx = series.index if idx is None else idx.union(series.index)
    idx = idx.sort_values()
    levels = pd.DataFrame({name: curves[name].reindex(idx).ffill() for name in order})
    rets = levels.pct_change()
    books = {
        name: {"fit": R1.metrics(levels[name], *FIT), "val": R1.metrics(levels[name], *VAL),
               "oos": R1.metrics(levels[name], *OOS), "full": full_stats(levels[name])}
        for name in ("Live S55", "C2 taker", "C2 maker", "Maker quiet vol")
    }
    frozen, _frozen_curves = run_universe(rets[["Live S55", "C2 taker", "C2 maker"]])
    fourteen, fourteen_curves = run_universe(rets[order])
    week_ix = list(range(0, len(levels), 7))
    if week_ix[-1] != len(levels) - 1:
        week_ix.append(len(levels) - 1)
    weekly = []
    for i in week_ix:
        weekly.append({
            "date": pd.Timestamp(levels.index[i]).strftime("%Y-%m-%d"),
            "live_s55": round(float(levels["Live S55"].iloc[i])),
            "c2_maker": round(float(levels["C2 maker"].iloc[i])),
            "equal14": round(float(fourteen_curves["equal"].iloc[i])),
            "sharpe30": round(float(fourteen_curves["sharpe30"].iloc[i])),
        })
    out = {
        "protocol": {
            "fit": FIT,
            "val": VAL,
            "oos": OOS,
            "selection": "highest FIT Sharpe among rules that beat equal weight on FIT return and FIT Sharpe and stay within 1pp FIT drawdown",
            "promote_if": "September ret>=equal+1pp, Sharpe>=equal, dd<=equal+1pp; then the same tests on October-December",
            "weights": "causal through the prior day, held seven days, shrunk toward equal weight",
            "menu": [row[0] for row in SCHEMES],
            "papers": [
                "DeMiguel, Garlappi, Uppal RFS 2009 — equal weight beats optimized weights on short samples",
                "Tu and Zhou JFQA 2011 — shrink optimized weights toward equal weight",
                "Harvey and Liu JPM 2015 — Bonferroni haircut, N=8 menu",
            ],
            "fourteen_universe": "ranked on the full sample, so it is not an ex-ante set",
            "frozen3_universe": "Live S55, C2 taker, C2 maker",
            "mix_fee": "none; changing the mix is free, which favors the tilts",
        },
        "reference_books": books,
        "frozen3": frozen,
        "fourteen": fourteen,
        "weekly_equity": weekly,
    }
    Path("/workspace/s55/c2_s55_weight_shrink.json").write_text(json.dumps(out, indent=2))
    for label, block in (("frozen3", frozen), ("fourteen", fourteen)):
        print(f"\n== {label} selected_on_fit={block['selected_on_fit']} nominee={block['nominee']}")
        for name, m in block["schemes"].items():
            mark = " <-- fit pick" if name == block["selected_on_fit"] else ""
            print(
                f"  {name:16} FIT {m['fit']['ret']:7.2f} {m['fit']['sh']:5.2f} {m['fit']['dd']:5.2f}"
                f"  VAL {m['val']['ret']:7.2f} {m['val']['sh']:5.2f} {m['val']['dd']:5.2f}"
                f"  OOS {m['oos']['ret']:7.2f} {m['oos']['sh']:5.2f} {m['oos']['dd']:5.2f}"
                f"  end {m['full']['end']:8.0f}{mark}"
            )
    _plot(levels, fourteen_curves, fourteen["selected_on_fit"])
    print("wrote c2_s55_weight_shrink.json")


def _plot(levels, fourteen_curves, picked: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    fig, axes = plt.subplots(2, 1, figsize=(12.4, 8.6), dpi=150, gridspec_kw={"height_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor("white")
    ax = axes[0]
    ax.set_facecolor("white")
    ax.axvspan(pd.Timestamp("2026-06-08"), pd.Timestamp("2026-09-01"), color="#f3f4f6", zorder=0)
    ax.axvspan(pd.Timestamp("2026-09-01"), pd.Timestamp("2026-10-01"), color="#fef3c7", zorder=0)
    ax.axvspan(pd.Timestamp("2026-10-01"), pd.Timestamp("2026-12-02"), color="#eff6ff", zorder=0)
    show = [
        ("Live S55", levels["Live S55"], "#111827", 1.4),
        ("C2 maker", levels["C2 maker"], "#047857", 1.8),
        ("Equal weight of 14", fourteen_curves["equal"], "#9a3412", 1.7),
        ("30-day Sharpe, no shrink", fourteen_curves["sharpe30"], "#c2410c", 1.3),
    ]
    if picked != "equal":
        show.append((f"FIT pick {picked}", fourteen_curves[picked], "#7c3aed", 2.2))
    for name, y, color, width in show:
        ax.plot(y.index, y.to_numpy(), color=color, lw=width, label=f"{name}  ${float(y.iloc[-1]):,.0f}")
    ax.set_ylim(9000, 28000)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _p: f"${v / 1000:.0f}k"))
    ax.set_ylabel("Equity, starting at $10,000")
    ax.set_title("Shrinkage menu. The gray window is the only one allowed to choose.", loc="left", fontsize=12)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e5e7eb", lw=0.6)
    ax.tick_params(length=0)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.set_xlim(levels.index.min(), levels.index.max())

    ax2 = axes[1]
    ax2.set_facecolor("white")
    names = [row[0] for row in SCHEMES]
    fit_sh = [R1.metrics(fourteen_curves[name], *FIT)["sh"] for name in names]
    delta = [s - fit_sh[0] for s in fit_sh]
    colors = ["#047857" if name == picked else "#9ca3af" for name in names]
    ax2.bar(names, delta, color=colors, width=0.72)
    ax2.axhline(0.0, color="#9a3412", lw=1.0)
    ax2.set_ylabel("Fit Sharpe minus equal weight")
    ax2.set_title("June 8 – August 31. Green is the rule that window keeps. Zero is equal weight.", loc="left", fontsize=12)
    ax2.tick_params(axis="x", labelrotation=25, length=0)
    ax2.tick_params(axis="y", length=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", color="#e5e7eb", lw=0.6)
    ax2.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig("/opt/cursor/artifacts/s55_weight_shrink.png", bbox_inches="tight")


if __name__ == "__main__":
    main()
