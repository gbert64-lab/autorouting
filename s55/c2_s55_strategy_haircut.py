#!/usr/bin/env python3
"""Choose a strategy with a multiple-testing penalty on the fit window only.

Each round already had a gate: the fit window had to match the frozen book, and
September had to clear it, before October–December was scored. The list of
"best" strategies was then ranked by ending equity on the whole sample. That
ranking uses the later window. This file does not.

Harvey and Liu, Journal of Portfolio Management (2015): after N tries, the
Sharpe you keep is the Bonferroni haircut of the fit-window Sharpe, not the
largest raw Sharpe. A searched rule replaces the frozen book only if that
haircut still beats the frozen book's own fit Sharpe, the fit return is at
least the frozen return, and the fit drawdown is within 1 percentage point.
September then has to clear the usual gate. October–December is scored once
and cannot pick a different rule.

N is the number of non-baseline runs on that book. The same ideas were tried
on all three books, and the books move together, so N is a hard count rather
than an independent one. A softer count that uses the 0.86 correlation from
the earlier fourteen-book study is reported and cannot nominate.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import s55_champion_lab as CH

ROOT = Path(__file__).resolve().parent
BOOKS = ("S55", "C2_taker", "C2_maker")
# Return correlation among the fourteen full-sample passes. Report only.
RHO_REPORT = 0.86


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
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


def haircut_sharpe(annual: float, n_returns: int, n_trials: int) -> float:
    """Bonferroni Sharpe. Zero when the adjusted two-sided p-value is 1."""
    if annual <= 0 or n_returns < 3 or n_trials < 1:
        return 0.0
    sr_d = annual / math.sqrt(365.0)
    tstat = sr_d * math.sqrt(n_returns)
    p = 2.0 * (1.0 - norm_cdf(abs(tstat)))
    p_adj = min(1.0, n_trials * p)
    if p_adj >= 1.0:
        return 0.0
    z = norm_ppf(1.0 - p_adj / 2.0)
    return (z / math.sqrt(n_returns)) * math.sqrt(365.0)


def fit_returns(row: dict) -> int:
    return int(row["fit"]["days"]) - 1


def clears_fit(row: dict, base: dict, n_trials: int) -> bool:
    """Fit return, fit drawdown, and the haircut. No September and no later window."""
    hc = haircut_sharpe(row["fit"]["sh"], fit_returns(row), n_trials)
    return (
        row["fit"]["ret"] >= base["fit"]["ret"]
        and row["fit"]["dd"] <= base["fit"]["dd"] + 1.0
        and hc > base["fit"]["sh"]
    )


def choose(rows: list[dict], base: dict, n_trials: int) -> str | None:
    """Name of the fit-window winner, or None when the frozen book stays."""
    best_name = None
    best_hc = base["fit"]["sh"]
    for row in rows:
        if not clears_fit(row, base, n_trials):
            continue
        hc = haircut_sharpe(row["fit"]["sh"], fit_returns(row), n_trials)
        if hc > best_hc:
            best_name = row["name"]
            best_hc = hc
    return best_name


def september_clears(row: dict, base: dict) -> bool:
    return (
        row["val"]["ret"] >= base["val"]["ret"] + 1.0
        and row["val"]["sh"] >= base["val"]["sh"]
        and row["val"]["dd"] <= base["val"]["dd"] + 1.0
    )


def oos_clears(row: dict, base: dict) -> bool:
    return (
        row["oos"]["ret"] >= base["oos"]["ret"] + 1.0
        and row["oos"]["sh"] >= base["oos"]["sh"]
        and row["oos"]["dd"] <= base["oos"]["dd"] + 1.0
    )


def load_books(root: Path = ROOT) -> dict[str, dict]:
    trials = {book: [] for book in BOOKS}
    bases = {book: [] for book in BOOKS}
    for path in sorted(root.glob("c2_s55_*.json")):
        if "binance" in path.name or path.name in {
            "c2_s55_weight_shrink.json",
            "c2_s55_strategy_haircut.json",
        }:
            continue
        doc = json.loads(path.read_text())
        results = doc.get("results")
        if not isinstance(results, dict):
            continue
        for book in BOOKS:
            alts = results.get(book)
            if not isinstance(alts, dict):
                continue
            for name, metrics in alts.items():
                if not isinstance(metrics, dict) or "fit" not in metrics:
                    continue
                packed = {"file": path.name, "name": f"{path.stem}:{name}", "alt": name, **metrics}
                if name == "base":
                    bases[book].append(packed)
                else:
                    trials[book].append(packed)
    out = {}
    for book in BOOKS:
        base = bases[book][0]
        for other in bases[book][1:]:
            if other["fit"] != base["fit"] or other["val"] != base["val"] or other["oos"] != base["oos"]:
                raise RuntimeError(f"baseline drift in {book}")
        out[book] = {"base": base, "trials": trials[book]}
    return out


def summarize(book: str, packed: dict) -> dict:
    base = packed["base"]
    trials = packed["trials"]
    n = len(trials)
    n_eff = max(2, int(round(1 + (n - 1) * (1.0 - RHO_REPORT))))
    scored = []
    for row in trials:
        t = fit_returns(row)
        hc = haircut_sharpe(row["fit"]["sh"], t, n)
        hc_soft = haircut_sharpe(row["fit"]["sh"], t, n_eff)
        scored.append({
            "file": row["file"],
            "alt": row["alt"],
            "name": row["name"],
            "fit": row["fit"],
            "val": row["val"],
            "oos": row["oos"],
            "haircut_fit_sharpe": round(hc, 2),
            "haircut_fit_sharpe_rho86": round(hc_soft, 2),
            "fit_gate": bool(clears_fit(row, base, n)),
        })
    scored.sort(key=lambda r: (-r["fit"]["sh"], r["name"]))
    picked = choose(trials, base, n)
    sep = None
    meaningful = False
    if picked is not None:
        winner = next(row for row in trials if row["name"] == picked)
        sep = september_clears(winner, base)
        meaningful = bool(sep) and oos_clears(winner, base)
    return {
        "book": book,
        "n_trials": n,
        "n_effective_report_only": n_eff,
        "baseline_fit_sharpe": base["fit"]["sh"],
        "baseline": {"fit": base["fit"], "val": base["val"], "oos": base["oos"]},
        "selected_on_fit": picked,
        "september_clears": sep,
        "nominee": picked if sep else None,
        "meaningful_oos_change": meaningful,
        "frozen_book_stands": not meaningful,
        "highest_fit_sharpe": scored[0]["name"] if scored else None,
        "trials": scored,
    }


def main():
    books = load_books()
    summary = {book: summarize(book, books[book]) for book in BOOKS}
    cfg = CH.ChampConfig()
    stored = {}
    for book, block in summary.items():
        stored[book] = {k: v for k, v in block.items() if k != "trials"}
        stored[book]["top_fit_sharpe"] = block["trials"][:8]
    out = {
        "protocol": {
            "fit": ["2026-06-08", "2026-08-31"],
            "val": ["2026-09-01", "2026-09-30"],
            "oos": ["2026-10-01", "2026-12-02"],
            "n": "non-baseline runs on that book",
            "replace_frozen_if": "haircut fit Sharpe > frozen fit Sharpe, fit return >= frozen, fit drawdown <= frozen + 1pp; then September ret >= frozen + 1pp, Sharpe >= frozen, drawdown <= frozen + 1pp; then the same tests on October–December",
            "rho86": "reported, cannot nominate",
            "paper": "Harvey and Liu, Journal of Portfolio Management, 2015",
            "defaults_unchanged": cfg.profit_keep is None and cfg.half_trail is False,
        },
        "books": stored,
    }
    (ROOT / "c2_s55_strategy_haircut.json").write_text(json.dumps(out, indent=2))
    for book, block in summary.items():
        print(
            f"{book}: N={block['n_trials']} pick={block['selected_on_fit']} "
            f"nominee={block['nominee']} frozen_stands={block['frozen_book_stands']}"
        )
        for row in block["trials"][:6]:
            print(
                f"  {row['alt']:18} fit {row['fit']['ret']:7.2f} sh {row['fit']['sh']:5.2f} "
                f"hc {row['haircut_fit_sharpe']:5.2f} soft {row['haircut_fit_sharpe_rho86']:5.2f} "
                f"sep ret {row['val']['ret']:7.2f}"
            )
    _plot(summary)
    print("wrote c2_s55_strategy_haircut.json")


def _plot(summary: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 5.4), dpi=150, sharex=False)
    fig.patch.set_facecolor("white")
    titles = {"S55": "Live S55", "C2_taker": "C2 taker", "C2_maker": "C2 maker"}
    for ax, book in zip(axes, BOOKS):
        block = summary[book]
        rows = list(reversed(block["trials"][:6]))
        labels = [row["alt"] for row in rows]
        y = list(range(len(rows)))
        raw = [row["fit"]["sh"] for row in rows]
        cut = [row["haircut_fit_sharpe"] for row in rows]
        ax.set_facecolor("white")
        ax.barh(y, raw, color="#d1d5db", height=0.72, label="Fit Sharpe")
        ax.barh(y, cut, color="#047857", height=0.42, label="Haircut")
        ax.axvline(block["baseline_fit_sharpe"], color="#9a3412", lw=1.4, label="Frozen fit Sharpe")
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("June 8 – August 31 Sharpe")
        ax.set_title(titles[book], loc="left", fontsize=11)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(length=0)
        ax.grid(axis="x", color="#e5e7eb", lw=0.6)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle(
        "Haircut for 190 tries on the fit window. A rule has to clear the frozen book's line.",
        x=0.01, ha="left", fontsize=12,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    fig.savefig("/opt/cursor/artifacts/s55_strategy_haircut.png", bbox_inches="tight")


if __name__ == "__main__":
    main()
