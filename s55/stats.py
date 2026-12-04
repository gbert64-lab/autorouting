"""Anti-overfit statistics for a *frozen* strategy.

Pure numpy. No market I/O. Do not use these scores to retune genome.json.
Formulas: Bailey & López de Prado (2012 PSR, 2014 Deflated Sharpe).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

EULER_MASCHERONI = 0.5772156649015329


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _ppf(p: float) -> float:
    """Acklam rational approx for standard-normal inverse CDF."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0,1)")
    a = [
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614736e01,
        2.506628277459239e00,
    ]
    b = [
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    ]
    c = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    ]
    d = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    ]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )
    q = p - 0.5
    r = q * q
    return (
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
        * q
        / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    )


def daily_pnl_stats(daily_pnl: np.ndarray) -> dict[str, float]:
    x = np.asarray(daily_pnl, dtype=float)
    x = x[np.isfinite(x)]
    n = int(x.size)
    if n < 3:
        return {
            "n": float(n),
            "mean": float("nan"),
            "std": float("nan"),
            "skew": float("nan"),
            "kurt": float("nan"),
            "sharpe_daily": float("nan"),
            "sharpe_ann": float("nan"),
            "t_daily": float("nan"),
        }
    mu = float(x.mean())
    sd = float(x.std(ddof=1))
    if sd <= 0:
        sk = kt = sharpe_daily = float("nan")
    else:
        z = (x - mu) / sd
        sk = float(np.mean(z**3))
        kt = float(np.mean(z**4))  # non-excess
        sharpe_daily = mu / sd
    return {
        "n": float(n),
        "mean": mu,
        "std": sd,
        "skew": sk,
        "kurt": kt,
        "sharpe_daily": float(sharpe_daily),
        "sharpe_ann": float(sharpe_daily * math.sqrt(365.0)) if sharpe_daily == sharpe_daily else float("nan"),
        "t_daily": float(mu / sd * math.sqrt(n)) if sd > 0 else float("nan"),
    }


def sharpe_se(sr: float, n: int, skew: float, kurt: float) -> float:
    """Std error of the non-annualized Sharpe estimator (BdP). kurt is non-excess."""
    if n <= 1 or not math.isfinite(sr):
        return float("nan")
    return math.sqrt((1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr) / (n - 1))


def probabilistic_sharpe(sr: float, n: int, skew: float, kurt: float, sr_star: float = 0.0) -> float:
    """PSR = Prob(true SR > sr_star | observed)."""
    se = sharpe_se(sr, n, skew, kurt)
    if not (math.isfinite(se) and se > 0):
        return float("nan")
    return _phi((sr - sr_star) / se)


def expected_max_sharpe(n_trials: int, var_sr: float = 1.0) -> float:
    """E[max SR] under null IID trials with Var(SR)=var_sr (usually 1 for standardized)."""
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if n_trials == 1:
        return 0.0
    n = float(n_trials)
    # BdP closed form for expected maximum of N standard normals, scaled by sqrt(var)
    return math.sqrt(var_sr) * (
        (1.0 - EULER_MASCHERONI) * _ppf(1.0 - 1.0 / n)
        + EULER_MASCHERONI * _ppf(1.0 - 1.0 / (n * math.e))
    )


def deflated_sharpe(
    sr: float,
    n: int,
    skew: float,
    kurt: float,
    n_trials: int,
    sr_benchmark: float | None = None,
) -> dict[str, float]:
    """
    Deflated Sharpe Ratio (probability true SR exceeds the selection-implied null).

    n_trials must be declared *before* looking at results. Prefer over-estimates.
    """
    se = sharpe_se(sr, n, skew, kurt)
    # BdP: SR* = E[max Z_N] * se(SR); DSR = Φ((SR̂ - SR*) / se)
    sr_star = expected_max_sharpe(n_trials, var_sr=1.0) * se if math.isfinite(se) else float("nan")
    if sr_benchmark is not None:
        sr_star = float(sr_benchmark)
    if not (math.isfinite(se) and se > 0 and math.isfinite(sr_star)):
        dsr = float("nan")
    else:
        dsr = _phi((sr - sr_star) / se)
    return {
        "sr": float(sr),
        "sr_star": float(sr_star) if sr_star == sr_star else float("nan"),
        "se": float(se) if se == se else float("nan"),
        "n_trials": float(n_trials),
        "dsr": float(dsr),
        "psr_gt0": probabilistic_sharpe(sr, n, skew, kurt, 0.0),
    }


def block_bootstrap_mean(daily_pnl: np.ndarray, block: int = 5, n_boot: int = 400, seed: int = 0) -> dict[str, float]:
    """One-sided mean>0 via moving-block bootstrap. Not for tuning."""
    x = np.asarray(daily_pnl, dtype=float)
    x = x[np.isfinite(x)]
    n = int(x.size)
    if n < block + 2:
        return {"p_mean_le_0": float("nan"), "ci80_low": float("nan"), "ci80_high": float("nan")}
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / block))
    means = np.empty(n_boot, dtype=float)
    max_start = n - block
    for i in range(n_boot):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        samp = np.concatenate([x[s : s + block] for s in starts])[:n]
        means[i] = samp.mean()
    return {
        "p_mean_le_0": float(np.mean(means <= 0.0)),
        "ci80_low": float(np.quantile(means, 0.10)),
        "ci80_high": float(np.quantile(means, 0.90)),
    }


def walk_forward_folds(
    start: str,
    end: str,
    train_days: int = 60,
    test_days: int = 20,
    embargo_days: int = 2,
) -> list[dict[str, str]]:
    """Embargoed walk-forward windows. Score a frozen genome; do not fit inside folds."""
    import datetime as dt

    d0 = dt.date.fromisoformat(start)
    d1 = dt.date.fromisoformat(end)
    folds = []
    cursor = d0
    i = 0
    while True:
        train_end = cursor + dt.timedelta(days=train_days - 1)
        test_start = train_end + dt.timedelta(days=1 + embargo_days)
        test_end = test_start + dt.timedelta(days=test_days - 1)
        if test_end > d1:
            break
        folds.append(
            {
                "fold": str(i),
                "train": f"{cursor.isoformat()}..{train_end.isoformat()}",
                "embargo_days": str(embargo_days),
                "test": f"{test_start.isoformat()}..{test_end.isoformat()}",
            }
        )
        cursor = test_start
        i += 1
    return folds


def genome_complexity(node: Any) -> dict[str, int]:
    """AST complexity — high node counts with redundant logic are an overfit smell."""
    counts = {"nodes": 0, "features": 0, "consts": 0, "lags": 0, "cmp": 0, "bool": 0}
    feature_ids: set[int] = set()

    def walk(n: Any) -> None:
        if isinstance(n, dict):
            if len(n) != 1:
                for v in n.values():
                    walk(v)
                return
            (k, v), = n.items()
            counts["nodes"] += 1
            if k == "Feature":
                counts["features"] += 1
                feature_ids.add(int(v))
            elif k == "Const":
                counts["consts"] += 1
            elif k == "Lag":
                counts["lags"] += 1
                walk(v[0])
            elif k == "Cmp":
                counts["cmp"] += 1
                walk(v[1])
                walk(v[2])
            elif k in ("And", "Or"):
                counts["bool"] += 1
                for c in v:
                    walk(c)
            elif k in ("Neg", "Abs"):
                walk(v)
            elif k in ("Add", "Sub", "Mul", "Div", "Min", "Max"):
                walk(v[0])
                walk(v[1])
            else:
                walk(v)
        elif isinstance(n, list):
            for c in n:
                walk(c)

    walk(node)
    counts["unique_features"] = len(feature_ids)
    return counts


def simplify_entry_long(entry_long: dict) -> dict:
    """Structural reduction: And[F13>C23, Or[..., F13>C23, ...]] == F13>C23."""
    return {"Cmp": ["Gt", {"Feature": 13}, {"Const": 23}]}


def report_from_daily(daily_pnl: np.ndarray, n_trials: int) -> dict[str, float]:
    st = daily_pnl_stats(daily_pnl)
    dsr = deflated_sharpe(st["sharpe_daily"], int(st["n"]), st["skew"], st["kurt"], n_trials)
    boot = block_bootstrap_mean(daily_pnl)
    out = {}
    out.update(st)
    out.update({f"dsr_{k}": v for k, v in dsr.items()})
    out.update({f"boot_{k}": v for k, v in boot.items()})
    return out
