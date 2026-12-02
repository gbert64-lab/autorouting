"""100× ambitious locked research pass on frozen S55 genome.

Pre-register 10_000 discrete overlays BEFORE any confirmation scoring.
Stage A: train-window rank (discovery only — cannot promote from train).
Stage B: top-K confirm on heldout + outside + sealed.
Stage C: walk-forward + fee stress + null battery on survivors.
Stage D: equal-weight portfolio of top-5 train arms (meta check).

DSR uses n_trials = 10_000 (honest search volume).
Promote remains False unless protocol sealed+DSR gates pass.
Research / OKX PROXY ≠ Kalshi. No live trading.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, ".")
import bakeoff as B
import engine as E
import sim
import stats

ROOT = Path(__file__).resolve().parent
PROTO = json.loads((ROOT / "protocol.json").read_text())
N = 10_000
N_TRIALS = N  # honest DSR denominator
TOP_PROXY = 500  # full-sim discovery after cheap proxy screen
TOP_K = 100
TOP_CONFIRM = 20
N_WORKERS = max(2, min(8, (os.cpu_count() or 4)))
DISCOVERY = {"start": "2026-09-01", "end": "2026-09-30"}

SIZE_MODES = [
    ("fixed", None, 1.0),
    ("fixed", None, 2.0),
    ("fixed", None, 3.0),
    ("vol", 9, 0.75),
    ("vol", 9, 1.0),
    ("vol", 9, 1.5),
    ("vol", 9, 2.0),
    ("vol", 9, 2.5),
    ("vol", 8, 1.0),
    ("vol", 8, 1.5),
    ("vol", 8, 2.0),
    ("vol", 25, 1.0),
    ("vol", 25, 1.5),
    ("vol", 10, 1.0),  # spread-inverse as size proxy
    ("vol", 13, 1.0),  # range-inverse
]
ENTRY_MODES = [
    "raw",
    "funding_gate",
    "funding_z",
    "funding_run",
    "vol_hi",
    "vol_lo",
    "spread_tight",
    "oi_up",
    "oi_down",
    "prem_fade",
    "prem_chase",
    "ret24_mom",
    "ret24_fade",
    "session_us",
    "session_asia",
]
SIDE_MODES = ["both", "short_only", "long_only"]
COOLS = [6, 12, 18, 24, 36, 48, 72, 96]
MAXHOLDS = [48, 84, 168, 336]  # expands product past 10k; registry locks first N


def build_registry(n: int = N):
    regs = []
    for size_mode, side, entry, cool, maxhold in product(
        SIZE_MODES, SIDE_MODES, ENTRY_MODES, COOLS, MAXHOLDS
    ):
        kind, col, k = size_mode
        regs.append(
            {
                "id": f"a{len(regs):05d}_{entry}_{side}_{kind}{'' if col is None else col}_k{k}_c{cool}_h{maxhold}",
                "entry": entry,
                "side": side,
                "size_kind": kind,
                "size_col": col,
                "size_k": k,
                "cool": cool,
                "maxhold": maxhold,
            }
        )
        if len(regs) >= n:
            break
    assert len(regs) == n, (len(regs), n)
    payload = {
        "n": n,
        "n_trials_for_dsr": n,
        "space": {
            "size_modes": len(SIZE_MODES),
            "entry_modes": ENTRY_MODES,
            "side_modes": SIDE_MODES,
            "cools": COOLS,
            "maxholds": MAXHOLDS,
            "product_cap": n,
        },
        "stages": ["discovery_rank", "confirm_heldout_outside_sealed", "wf_fee_null", "portfolio"],
        "discovery_window": {
            "start": "2026-09-01",
            "end": "2026-09-30",
            "role": "train_subset_rank_only_not_for_promotion",
        },
        "promote_rule": "Never promote from discovery/train. Need sealed pass + DSR>=0.95 with n_trials=10000.",
        "variants": regs,
    }
    (ROOT / "ambitious100x_registry.json").write_text(json.dumps(payload, indent=2))
    return regs


def make_signals(M, base, reg):
    S = {}
    for t, m in M.items():
        L0, S0, X0, _ = base[t]
        FX = m["FX"]
        L, Sh, X = L0.copy(), S0.copy(), X0.copy()
        entry = reg["entry"]
        f4, f2, f7 = FX[:, 4], FX[:, 2], FX[:, 7]
        f10, f12 = FX[:, 10], FX[:, 12]
        f14, f15 = FX[:, 14], FX[:, 15]
        f16, f18, f25 = FX[:, 16], FX[:, 18], FX[:, 25]

        if entry == "funding_gate":
            L = L & (f7 < 0)
            Sh = Sh & (f7 > 0)
        elif entry == "funding_z":
            L = L & (f16 < -0.5)
            Sh = Sh & (f16 > 0.5)
        elif entry == "funding_run":
            L = L & (f18 <= -2)
            Sh = Sh & (f18 >= 2)
        elif entry == "vol_hi":
            L = L & (f25 > 0.5)
            Sh = Sh & (f25 > 0.5)
        elif entry == "vol_lo":
            L = L & (f25 < -0.25)
            Sh = Sh & (f25 < -0.25)
        elif entry == "spread_tight":
            med = np.nanmedian(f10)
            L = L & (f10 < med)
            Sh = Sh & (f10 < med)
        elif entry == "oi_up":
            L = L & (f12 > 0)
            Sh = Sh & (f12 > 0)
        elif entry == "oi_down":
            L = L & (f12 < 0)
            Sh = Sh & (f12 < 0)
        elif entry == "prem_fade":
            L = L & (f4 < 0)
            Sh = Sh & (f4 > 0)
        elif entry == "prem_chase":
            L = L & (f4 > 0)
            Sh = Sh & (f4 < 0)
        elif entry == "ret24_mom":
            L = L & (f2 > 0)
            Sh = Sh & (f2 < 0)
        elif entry == "ret24_fade":
            L = L & (f2 < 0)
            Sh = Sh & (f2 > 0)
        elif entry == "session_us":
            # cos peak ~ US hours heuristic using f15
            L = L & (f15 > 0)
            Sh = Sh & (f15 > 0)
        elif entry == "session_asia":
            L = L & (f14 > 0.5)
            Sh = Sh & (f14 > 0.5)
        elif entry != "raw":
            raise ValueError(entry)

        if reg["side"] == "short_only":
            L = np.zeros_like(L)
        elif reg["side"] == "long_only":
            Sh = np.zeros_like(Sh)

        if reg["size_kind"] == "fixed":
            sz = np.full(len(FX), float(reg["size_k"]))
        else:
            v = FX[:, int(reg["size_col"])]
            with np.errstate(all="ignore"):
                sz = np.clip(float(reg["size_k"]) / np.maximum(np.abs(v), 1e-3), 0.5, 3.0)
            sz = np.where(np.isfinite(sz), sz, 0.0)
        S[t] = (L, Sh, X, sz)
    return S


def score_window(S, G, a, b, fee, cool, maxhold=168, n_trials=N_TRIALS):
    tr, eq, _ = sim.run(
        G, a, b, fee, book=True, start_eq=500.0, S=S, cool=cool, maxhold=int(maxhold)
    )
    o, daily = sim.summarize(tr, eq, 500.0, a, b, "x")
    dp = daily.diff()
    dp.iloc[0] = daily.iloc[0] - 500.0
    rep = stats.report_from_daily(dp.values.astype(float), int(n_trials))
    return {
        "net": o["net"],
        "t": o["t_daily"],
        "trades": o["trades"],
        "dsr": rep.get("dsr_dsr"),
        "sharpe_daily": rep.get("sharpe_daily"),
        "worst_day": o["worst_day"],
        "max_dd": o["max_dd"],
        "psr": rep.get("psr"),
    }, dp.values.astype(float)


def proxy_score(S, a, b):
    """Cheap discovery screen: next-bar mid return × signed size × notional. Not for promotion."""
    import datetime as dt

    d0, d1 = dt.date.fromisoformat(a), dt.date.fromisoformat(b)
    tot = 0.0
    n = 0
    for t, m in sim.M.items():
        L, Sh, X, sz = S[t]
        mid = m["mid"]
        days = m["days"]
        ok = (days >= d0) & (days <= d1)
        r = np.zeros(len(mid))
        with np.errstate(all="ignore"):
            r[1:] = np.diff(mid) / mid[:-1]
        sig = np.where(L, 1.0, np.where(Sh, -1.0, 0.0))
        pnl = sig[:-1] * sz[:-1] * r[1:] * 1600.0
        mask = ok[:-1] & np.isfinite(pnl)
        tot += float(pnl[mask].sum())
        n += int(((sig != 0) & ok)[:-1].sum())
    return {"proxy_net": tot, "proxy_fires": n}


def _fullsim_worker(payload):
    """Process worker: full-book discovery sim for a chunk."""
    os.chdir(ROOT)
    sys.path.insert(0, ".")
    import bakeoff as B
    import engine as E
    import sim

    regs, a, b, fee = payload
    B.ensure_prep()
    G = json.loads((ROOT / "genome.json").read_text())
    base = {t: E.signals(G, m["FX"]) for t, m in sim.M.items()}
    rows = []
    for reg in regs:
        S = make_signals(sim.M, base, reg)
        o, _ = score_window(
            S, G, a, b, fee, int(reg["cool"]), maxhold=int(reg.get("maxhold", 168))
        )
        rows.append({**reg, "discovery": o})
    return rows


def run_stage_a(regs, discovery, fee, G, base):
    """Proxy-screen all N, full-sim top TOP_PROXY on discovery window."""
    t0 = time.time()
    proxy_rows = []
    for i, reg in enumerate(regs):
        if i % 1000 == 0:
            print(f"proxy {i}/{len(regs)}", flush=True)
        S = make_signals(sim.M, base, reg)
        p = proxy_score(S, discovery["start"], discovery["end"])
        proxy_rows.append({**reg, **p})
    proxy_rows.sort(key=lambda r: r["proxy_net"], reverse=True)
    for i, r in enumerate(proxy_rows, 1):
        r["rank_proxy"] = i
    print(f"proxy done {time.time()-t0:.0f}s; full-sim top {TOP_PROXY}", flush=True)

    shortlist = proxy_rows[:TOP_PROXY]
    chunks = [shortlist[i::N_WORKERS] for i in range(N_WORKERS)]
    payloads = [(c, discovery["start"], discovery["end"], fee) for c in chunks if c]
    full = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = [ex.submit(_fullsim_worker, p) for p in payloads]
        done = 0
        for f in as_completed(futs):
            part = f.result()
            full.extend(part)
            done += len(part)
            print(f"fullsim {done}/{TOP_PROXY} elapsed={time.time()-t0:.0f}s", flush=True)
    # merge proxy rank
    proxy_map = {r["id"]: r for r in proxy_rows}
    for r in full:
        p = proxy_map[r["id"]]
        r["proxy_net"] = p["proxy_net"]
        r["proxy_fires"] = p["proxy_fires"]
        r["rank_proxy"] = p["rank_proxy"]
        r["train"] = r["discovery"]  # downstream compat
    full.sort(key=lambda r: r["discovery"]["net"], reverse=True)
    for i, r in enumerate(full, 1):
        r["rank_train"] = i
        r["rank_discovery"] = i
    return proxy_rows, full


def confirm_one(reg, G, base, windows, fee):
    S = make_signals(sim.M, base, reg)
    cool = int(reg["cool"])
    mh = int(reg.get("maxhold", 168))
    out = {**reg}
    for name, w in windows.items():
        o, dp = score_window(S, G, w["start"], w["end"], fee, cool, maxhold=mh)
        out[name] = o
        if name == "heldout":
            out["heldout_daily"] = dp.tolist()
    return out


def walk_forward_nets(reg, G, base, fee):
    folds = stats.walk_forward_folds(**PROTO["walk_forward"])
    S = make_signals(sim.M, base, reg)
    cool = int(reg["cool"])
    mh = int(reg.get("maxhold", 168))
    test_nets = []
    for fold in folds:
        a, b = fold["test"].split("..")
        o, _ = score_window(S, G, a, b, fee, cool, maxhold=mh)
        test_nets.append(o["net"])
    arr = np.array(test_nets, dtype=float)
    return {
        "n_folds": len(arr),
        "test_nets": test_nets,
        "mean": float(arr.mean()) if len(arr) else None,
        "frac_positive": float(np.mean(arr > 0)) if len(arr) else None,
        "sum": float(arr.sum()) if len(arr) else None,
    }


def null_battery(daily_pnl, seed=7, n=200):
    x = np.asarray(daily_pnl, dtype=float)
    rng = np.random.default_rng(seed)
    nulls = []
    for _ in range(n):
        flips = rng.choice([-1.0, 1.0], size=len(x))
        nulls.append(float((x * flips).sum()))
    nulls = np.array(nulls)
    real = float(x.sum())
    return {
        "real_net": real,
        "null_mean": float(nulls.mean()),
        "null_p95": float(np.quantile(nulls, 0.95)),
        "null_p99": float(np.quantile(nulls, 0.99)),
        "real_beats_p95": real > float(np.quantile(nulls, 0.95)),
        "empirical_p": float(np.mean(nulls >= real)),
    }


def portfolio_signals(regs, G, base):
    """Equal-weight size blend of several arms (average size, OR entries)."""
    Ss = [make_signals(sim.M, base, r) for r in regs]
    cool = int(np.median([r["cool"] for r in regs]))
    S = {}
    for t in sim.M:
        Ls = [s[t][0] for s in Ss]
        Shs = [s[t][1] for s in Ss]
        Xs = [s[t][2] for s in Ss]
        Szs = [s[t][3] for s in Ss]
        # entry if any arm fires; size = mean of firing arms' sizes (or 0)
        L = np.logical_or.reduce(Ls)
        Sh = np.logical_or.reduce(Shs) & ~L  # long wins ties
        X = np.logical_or.reduce(Xs)
        stack = np.stack(Szs, axis=0)
        fire = np.stack([l | sh for l, sh in zip(Ls, Shs)], axis=0)
        with np.errstate(all="ignore"):
            sz = np.where(fire.any(axis=0), (stack * fire).sum(axis=0) / np.maximum(fire.sum(axis=0), 1), 1.0)
        S[t] = (L, Sh, X, sz)
    return S, cool


def main():
    os.chdir(ROOT)
    B.ensure_prep()
    # Lock registry to disk before confirmation stages
    if (ROOT / "ambitious100x_registry.json").exists():
        regs = json.loads((ROOT / "ambitious100x_registry.json").read_text())["variants"]
        assert len(regs) == N
        print("using locked registry", N, flush=True)
    else:
        regs = build_registry(N)
        print("wrote locked registry", N, flush=True)

    G = json.loads((ROOT / "genome.json").read_text())
    base = {t: E.signals(G, m["FX"]) for t, m in sim.M.items()}
    fee = int(PROTO["fee_bp_primary"])
    train = PROTO["windows"]["train"]
    held = PROTO["windows"]["heldout"]
    outw = PROTO["windows"]["outside"]
    sealed = {"start": "2026-12-01", "end": "2026-12-02"}

    # S55 benchmark
    bench_reg = {"entry": "raw", "side": "both", "size_kind": "fixed", "size_col": None, "size_k": 3.0, "cool": 24}
    Sb = make_signals(sim.M, base, bench_reg)
    bench = {}
    for name, w in {"train": train, "heldout": held, "outside": outw, "sealed": sealed}.items():
        o, dp = score_window(Sb, G, w["start"], w["end"], fee, 24)
        bench[name] = o
        if name == "heldout":
            bench_held_dp = dp
    print("bench", {k: v["net"] for k, v in bench.items()}, flush=True)

    # Stage A — proxy all 10k, full-sim top 500 on locked discovery window
    discovery = dict(DISCOVERY)
    print(f"stageA n={N} workers={N_WORKERS} window={discovery}", flush=True)
    proxy_rows, train_rows = run_stage_a(regs, discovery, fee, G, base)
    (ROOT / "ambitious100x_stageA.json").write_text(
        json.dumps(
            {
                "n": N,
                "discovery_window": discovery,
                "top_proxy": TOP_PROXY,
                "proxy_top20": proxy_rows[:20],
                "fullsim_top20": train_rows[:20],
            },
            indent=2,
            default=float,
        )
    )

    # Stage B: confirm top K
    top = train_rows[:TOP_K]
    print(f"stageB confirm top {TOP_K}", flush=True)
    windows = {"heldout": held, "outside": outw, "sealed": sealed}
    confirmed = []
    for i, r in enumerate(top):
        if i % 10 == 0:
            print(f"  confirm {i}/{TOP_K} {r['id']}", flush=True)
        reg = {
            k: r[k]
            for k in ("id", "entry", "side", "size_kind", "size_col", "size_k", "cool", "maxhold")
        }
        c = confirm_one(reg, G, base, windows, fee)
        c["train"] = r["train"]
        c["rank_train"] = r["rank_train"]
        confirmed.append(c)

    # Survivors: beat S55 on heldout AND outside (train may not be used to promote)
    survivors = [
        c
        for c in confirmed
        if c["heldout"]["net"] > bench["heldout"]["net"]
        and c["outside"]["net"] > bench["outside"]["net"]
        and c["heldout"]["trades"] >= 10
    ]
    survivors = sorted(survivors, key=lambda c: (c["outside"]["net"], c["heldout"]["dsr"] or 0), reverse=True)
    print(f"survivors after heldout&outside: {len(survivors)}", flush=True)

    # Stage C: WF + fee + null on top confirm survivors (cap TOP_CONFIRM)
    deep = []
    for c in survivors[:TOP_CONFIRM]:
        reg = {
            k: c[k]
            for k in ("id", "entry", "side", "size_kind", "size_col", "size_k", "cool", "maxhold")
        }
        print("stageC", reg["id"], flush=True)
        wf = walk_forward_nets(reg, G, base, fee)
        fee_stress = {}
        S = make_signals(sim.M, base, reg)
        mh = int(reg.get("maxhold", 168))
        for fbp in PROTO["fee_bp_stress"]:
            o, _ = score_window(S, G, held["start"], held["end"], int(fbp), int(reg["cool"]), maxhold=mh)
            fee_stress[str(fbp)] = {"net": o["net"], "trades": o["trades"]}
        # null on heldout daily path
        _, dp = score_window(S, G, held["start"], held["end"], fee, int(reg["cool"]), maxhold=mh)
        null = null_battery(dp, seed=7, n=200)
        sealed_pass = c["sealed"]["net"] > bench["sealed"]["net"] and c["sealed"]["trades"] >= 10
        dsr_pass = (c["heldout"]["dsr"] or 0) >= float(PROTO["pass_gates"]["heldout_dsr_min"])
        deep.append(
            {
                **{k: c[k] for k in c if k != "heldout_daily"},
                "walk_forward": wf,
                "fee_stress_heldout": fee_stress,
                "null_heldout": null,
                "gates": {
                    "sealed_beat_s55_and_trades": sealed_pass,
                    "heldout_dsr_ge_0.95": dsr_pass,
                    "fee_all_positive": all(v["net"] > 0 for v in fee_stress.values()),
                    "wf_frac_positive_ge_0.6": (wf["frac_positive"] or 0) >= 0.6,
                    "null_beats_p95": null["real_beats_p95"],
                },
            }
        )

    # Stage D: portfolio of top-5 by train (explicitly labeled discovery contamination)
    top5_regs = [
        {k: r[k] for k in ("id", "entry", "side", "size_kind", "size_col", "size_k", "cool", "maxhold")}
        for r in train_rows[:5]
    ]
    Sp, pcool = portfolio_signals(top5_regs, G, base)
    pmh = int(np.median([r["maxhold"] for r in top5_regs]))
    port = {}
    for name, w in {"heldout": held, "outside": outw, "sealed": sealed}.items():
        o, _ = score_window(Sp, G, w["start"], w["end"], fee, pcool, maxhold=pmh)
        port[name] = o

    any_full_gate = any(all(d["gates"].values()) for d in deep) if deep else False
    promote = False  # hard lock: ambitious pass never auto-promotes without human+sealed protocol

    # Factor effects on train (descriptive)
    def avg_train(key, val):
        xs = [r["train"]["net"] for r in train_rows if r[key] == val]
        return float(np.mean(xs)) if xs else None

    effects = {
        "entry": {e: avg_train("entry", e) for e in ENTRY_MODES},
        "side": {s: avg_train("side", s) for s in SIDE_MODES},
        "cool": {str(c): avg_train("cool", c) for c in COOLS},
    }

    # discovery full-sim dist (top TOP_PROXY only) + proxy dist (all N)
    disc_nets = np.array([r["discovery"]["net"] for r in train_rows], dtype=float)
    proxy_nets = np.array([r["proxy_net"] for r in proxy_rows], dtype=float)
    # score S55 on discovery for reference
    o_disc_bench, _ = score_window(Sb, G, discovery["start"], discovery["end"], fee, 24)
    bench["discovery"] = o_disc_bench
    summary = {
        "n": N,
        "n_trials_dsr": N_TRIALS,
        "discovery_window": discovery,
        "benchmark_nets": {k: bench[k]["net"] for k in bench},
        "proxy_dist": {
            "mean": float(proxy_nets.mean()),
            "p50": float(np.quantile(proxy_nets, 0.5)),
            "p90": float(np.quantile(proxy_nets, 0.9)),
            "max": float(proxy_nets.max()),
            "min": float(proxy_nets.min()),
        },
        "discovery_fullsim_topN_dist": {
            "n": len(disc_nets),
            "mean": float(disc_nets.mean()),
            "std": float(disc_nets.std(ddof=1)),
            "p50": float(np.quantile(disc_nets, 0.5)),
            "p90": float(np.quantile(disc_nets, 0.9)),
            "max": float(disc_nets.max()),
            "min": float(disc_nets.min()),
            "frac_gt_bench_discovery": float(np.mean(disc_nets > o_disc_bench["net"])),
        },
        "train_dist": {  # alias for charts
            "mean": float(disc_nets.mean()),
            "std": float(disc_nets.std(ddof=1)),
            "p50": float(np.quantile(disc_nets, 0.5)),
            "p90": float(np.quantile(disc_nets, 0.9)),
            "max": float(disc_nets.max()),
            "min": float(disc_nets.min()),
            "frac_gt_bench_train": float(np.mean(disc_nets > o_disc_bench["net"])),
        },
        "n_confirmed_topK": len(confirmed),
        "n_survivors_heldout_and_outside": len(survivors),
        "n_deep": len(deep),
        "best_survivor": survivors[0]["id"] if survivors else None,
        "best_survivor_nets": (
            {
                "train": survivors[0]["train"]["net"],
                "heldout": survivors[0]["heldout"]["net"],
                "outside": survivors[0]["outside"]["net"],
                "sealed": survivors[0]["sealed"]["net"],
                "heldout_dsr": survivors[0]["heldout"]["dsr"],
            }
            if survivors
            else None
        ),
        "any_full_gate_pass": any_full_gate,
        "portfolio_top5_train": {k: port[k]["net"] for k in port},
        "factor_mean_train": effects,
        "promote": promote,
        "verdict": "FAIL_AMBITIOUS100X_NO_PROMOTE" if not (any_full_gate and promote) else "REVIEW_FOR_PROMOTE",
        "note": "OKX PROXY ≠ Kalshi. Train ranking is discovery only. DSR n_trials=10000.",
    }

    out = {
        "summary": summary,
        "benchmark": bench,
        "top20_train": train_rows[:20],
        "confirmed_topK": [{k: v for k, v in c.items() if k != "heldout_daily"} for c in confirmed],
        "survivors": [{k: v for k, v in c.items() if k != "heldout_daily"} for c in survivors],
        "deep": deep,
        "portfolio_top5_train": port,
    }
    (ROOT / "ambitious100x.json").write_text(json.dumps(out, indent=2, default=float))
    (ROOT / "ambitious100x_summary.json").write_text(json.dumps(summary, indent=2, default=float))

    # Charts
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), facecolor="#0f1419")
    for ax in axes.ravel():
        ax.set_facecolor("#151b22")
        ax.tick_params(colors="#aaa")
        for sp in ax.spines.values():
            sp.set_color("#333")

    axes[0, 0].hist(disc_nets, bins=40, color="#4fc3f7", edgecolor="#0f1419")
    axes[0, 0].axvline(o_disc_bench["net"], color="#ff8a65", ls="--", label="S55 discovery")
    axes[0, 0].set_title(f"Stage A: discovery full-sim top {TOP_PROXY}/{N}", color="#eee")
    axes[0, 0].legend(facecolor="#1a222c", labelcolor="#eee")

    if confirmed:
        hx = [c["heldout"]["net"] for c in confirmed]
        ox = [c["outside"]["net"] for c in confirmed]
        axes[0, 1].scatter(hx, ox, c="#81c784", s=22, alpha=0.75)
        axes[0, 1].axhline(bench["outside"]["net"], color="#ff8a65", ls="--", lw=1)
        axes[0, 1].axvline(bench["heldout"]["net"], color="#4fc3f7", ls="--", lw=1)
        axes[0, 1].set_xlabel("Heldout net", color="#ddd")
        axes[0, 1].set_ylabel("Outside net", color="#ddd")
        axes[0, 1].set_title(f"Stage B: top-{TOP_K} confirm", color="#eee")

    # entry factor bars (proxy means over full 10k)
    def avg_proxy(key, val):
        xs = [r["proxy_net"] for r in proxy_rows if r[key] == val]
        return float(np.mean(xs)) if xs else None

    ent = {e: avg_proxy("entry", e) for e in ENTRY_MODES}
    effects["entry_proxy"] = ent
    axes[1, 0].barh(list(ent.keys()), [ent[k] or 0 for k in ent], color="#26a69a")
    axes[1, 0].set_title("Mean proxy net by entry (all 10k)", color="#eee")

    # deep gates heatmap-ish
    if deep:
        labels = [d["id"][:18] for d in deep[:12]]
        keys = list(deep[0]["gates"].keys())
        mat = np.array([[1.0 if d["gates"][k] else 0.0 for k in keys] for d in deep[:12]])
        im = axes[1, 1].imshow(mat, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
        axes[1, 1].set_yticks(range(len(labels)))
        axes[1, 1].set_yticklabels(labels, fontsize=7, color="#ccc")
        axes[1, 1].set_xticks(range(len(keys)))
        axes[1, 1].set_xticklabels(keys, rotation=45, ha="right", fontsize=7, color="#ccc")
        axes[1, 1].set_title("Stage C gate matrix (1=pass)", color="#eee")
    else:
        axes[1, 1].text(0.5, 0.5, "No survivors for Stage C", ha="center", va="center", color="#eee")
        axes[1, 1].set_axis_off()

    fig.suptitle(
        f"ambitious100x — {summary['verdict']} | survivors={len(survivors)} promote={promote}",
        color="#eee",
    )
    fig.tight_layout()
    fig.savefig(ROOT / "ambitious100x.png", dpi=140, facecolor=fig.get_facecolor())
    fig.savefig("/opt/cursor/artifacts/s55_ambitious100x.png", dpi=140, facecolor=fig.get_facecolor())
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
