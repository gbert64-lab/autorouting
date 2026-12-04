"""Creative mix-and-match exploration on frozen S55 genome features.

- Coin universes from TRAIN only
- Paper-inspired cross-sectional funding carry + momentum
- Classic indicators (channel RSI-like, vol-z Bollinger-like, Donchian)
- Genome hybrids / mix-and-match
Rank on train → confirm heldout/outside/sealed.
DSR n_trials = n variants. Promote stays False unless gates pass.
PROXY ≠ Kalshi. Research only.
"""
from __future__ import annotations

import json
import os
import sys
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
META = json.loads((ROOT / "explore_mix_registry.json").read_text())
PROTO = json.loads((ROOT / "protocol.json").read_text())
WINDOWS = META["windows"]
FEE = int(META["fee_bp"])
MAJORS = {"KXBTCPERP", "KXETHPERP", "KXSOLPERP", "KXBNBPERP", "KXXRPPERP", "KXDOGEPERP", "KXADAPERP", "KXLINKPERP"}


def pad_inactive(S, active):
    out = dict(S)
    for t, m in sim.M.items():
        if t in active:
            continue
        n = len(m["FX"])
        z = np.zeros(n, dtype=bool)
        out[t] = (z, z.copy(), z.copy(), np.ones(n))
    return out


def score(S, G, a, b, cool, maxhold=168, n_trials=48):
    tr, eq, _ = sim.run(G, a, b, FEE, book=True, start_eq=500.0, S=S, cool=cool, maxhold=maxhold)
    o, daily = sim.summarize(tr, eq, 500.0, a, b, "")
    dp = daily.diff()
    dp.iloc[0] = daily.iloc[0] - 500.0
    rep = stats.report_from_daily(dp.values.astype(float), int(n_trials))
    return {
        "net": o["net"],
        "trades": o["trades"],
        "t": o["t_daily"],
        "dsr": rep.get("dsr_dsr"),
        "hit": o.get("hit"),
        "max_dd": o["max_dd"],
        "long_net": o.get("long_net"),
        "short_net": o.get("short_net"),
    }


def genome_base(base):
    return {t: (L.copy(), Sh.copy(), X.copy(), np.full(len(L), 3.0)) for t, (L, Sh, X, _) in base.items()}


def apply_side(S, side):
    out = {}
    for t, (L, Sh, X, sz) in S.items():
        L2, Sh2 = L.copy(), Sh.copy()
        if side == "short_only":
            L2 = np.zeros_like(L2)
        elif side == "long_only":
            Sh2 = np.zeros_like(Sh2)
        out[t] = (L2, Sh2, X, sz)
    return out


def funding_gate(S, M):
    out = {}
    for t, (L, Sh, X, sz) in S.items():
        f7 = M[t]["FX"][:, 7]
        out[t] = (L & (f7 < 0), Sh & (f7 > 0), X, sz)
    return out


def indicator_signals(M, base, kind):
    """Build L/Sh/X/sz from indicators; X defaults to genome exit."""
    S = {}
    for t, m in M.items():
        FX = m["FX"]
        _, _, X0, _ = base[t]
        n = len(FX)
        f2, f4, f7 = FX[:, 2], FX[:, 4], FX[:, 7]
        f16, f20, f24, f25 = FX[:, 16], FX[:, 20], FX[:, 24], FX[:, 25]
        if kind == "xs_placeholder":
            # filled later cross-sectionally
            L = np.zeros(n, dtype=bool)
            Sh = np.zeros(n, dtype=bool)
        elif kind == "funding_carry":
            L = f7 < 0
            Sh = f7 > 0
        elif kind == "funding_z_fade":
            # short elevated funding z (crowded long), long depressed — paper cross-section spirit, single-name
            L = f16 < -0.5
            Sh = f16 > 0.5
        elif kind == "mom24":
            L = f2 > 0
            Sh = f2 < 0
        elif kind == "fade24":
            L = f2 < 0
            Sh = f2 > 0
        elif kind == "channel_rsi":
            # F24 in [0,1] channel position ~ stochastic/RSI analogue
            L = f24 < 0.2
            Sh = f24 > 0.8
        elif kind == "vol_z_boll":
            # fade extremes of vol-z / treat high vol-z as breakout short-bias optional: mean-revert mid
            L = f25 < -0.5
            Sh = f25 > 0.75
        elif kind == "donchian":
            # F20 = % from 48-bar prior max; breakout long if near highs, short near lows via channel
            L = f20 > -10  # near prior max (bps-ish scale) — soft breakout
            Sh = f24 < 0.15
        elif kind == "prem_fade":
            L = f4 < 0
            Sh = f4 > 0
        elif kind == "genome":
            L0, S0, X0, _ = base[t]
            L, Sh = L0.copy(), S0.copy()
        else:
            raise ValueError(kind)
        X = X0.copy()
        sz = np.full(n, 3.0)
        S[t] = (L, Sh, X, sz)
    return S


def cross_sectional_funding(M, base, side="both"):
    """Each bar: long lowest-FR tercile names, short highest-FR (paper XS carry)."""
    tickers = list(M.keys())
    # align by bend index — bars are per-ticker; use last funding feature f7 contemporaneously
    # Approximate: for each ticker independently use rank of its f7 vs cross-section at same bar index
    # Build matrix of f7 with NaN pad to max len — better: for each global bend, rank.
    # Simpler discrete: at each bar i (min length), rank f7 across coins.
    lens = {t: len(M[t]["FX"]) for t in tickers}
    # use bend timestamps for join
    from collections import defaultdict

    # map bend -> {t: f7}
    by_bend = defaultdict(dict)
    for t in tickers:
        x = M[t]["x"]
        f7 = M[t]["FX"][:, 7]
        for i, b in enumerate(x.bend):
            if np.isfinite(f7[i]):
                by_bend[int(b)][t] = float(f7[i])

    long_set = defaultdict(set)
    short_set = defaultdict(set)
    for b, d in by_bend.items():
        if len(d) < 6:
            continue
        items = sorted(d.items(), key=lambda kv: kv[1])
        k = max(1, len(items) // 3)
        for t, _ in items[:k]:
            long_set[b].add(t)
        for t, _ in items[-k:]:
            short_set[b].add(t)

    S = {}
    for t in tickers:
        n = lens[t]
        L = np.zeros(n, dtype=bool)
        Sh = np.zeros(n, dtype=bool)
        bends = M[t]["x"].bend
        for i, b in enumerate(bends):
            bi = int(b)
            if t in long_set.get(bi, ()):
                L[i] = True
            if t in short_set.get(bi, ()):
                Sh[i] = True
        # no both
        both = L & Sh
        L[both] = False
        Sh[both] = False
        _, _, X0, _ = base[t]
        if side == "short_only":
            L[:] = False
        elif side == "long_only":
            Sh[:] = False
        S[t] = (L, Sh, X0.copy(), np.full(n, 3.0))
    return S


def vol_target_size(S, M, k=1.5, col=9):
    out = {}
    for t, (L, Sh, X, _) in S.items():
        v = M[t]["FX"][:, col]
        with np.errstate(all="ignore"):
            sz = np.clip(k / np.maximum(v, 1e-3), 0.5, 3.0)
        sz = np.where(np.isfinite(sz), sz, 1.0)
        out[t] = (L, Sh, X, sz)
    return out


def or_signals(Sa, Sb):
    out = {}
    for t in Sa:
        La, Sha, Xa, sza = Sa[t]
        Lb, Shb, Xb, szb = Sb[t]
        L = La | Lb
        Sh = (Sha | Shb) & ~L
        X = Xa | Xb
        sz = np.maximum(sza, szb)
        out[t] = (L, Sh, X, sz)
    return out


def and_entry(Sa, Sb):
    out = {}
    for t in Sa:
        La, Sha, Xa, sza = Sa[t]
        Lb, Shb, Xb, szb = Sb[t]
        out[t] = (La & Lb, Sha & Shb, Xa, sza)
    return out


def train_top_coins(G, base, n=3):
    """Top-n coins by S55 train net — train only."""
    S = genome_base(base)
    a, b = WINDOWS["train"]["start"], WINDOWS["train"]["end"]
    tr, eq, _ = sim.run(G, a, b, FEE, book=True, start_eq=500.0, S=S, cool=24)
    if tr is None or len(tr) == 0:
        return list(sim.M.keys())[:n]
    by = tr.groupby("mkt").net.sum().sort_values(ascending=False)
    return list(by.head(n).index)


def train_top_liq(n=5):
    vols = {}
    a = __import__("datetime").date.fromisoformat(WINDOWS["train"]["start"])
    b = __import__("datetime").date.fromisoformat(WINDOWS["train"]["end"])
    for t, m in sim.M.items():
        days = m["days"]
        ok = (days >= a) & (days <= b)
        vols[t] = float(np.nansum(m["x"].vol[ok])) if hasattr(m["x"], "vol") else 0.0
        # x is object with vol array
        try:
            vols[t] = float(np.nansum(np.asarray(m["x"].vol)[ok]))
        except Exception:
            vols[t] = 0.0
    return [t for t, _ in sorted(vols.items(), key=lambda kv: kv[1], reverse=True)[:n]]


def build_registry(G, base):
    top3 = train_top_coins(G, base, 3)
    top5 = train_top_coins(G, base, 5)
    liq5 = train_top_liq(5)
    universes = {
        "all": set(sim.M),
        "majors": set(sim.M) & MAJORS,
        "train_top3": set(top3),
        "train_top5": set(top5),
        "liq5": set(liq5),
        "btc_eth": {"KXBTCPERP", "KXETHPERP"} & set(sim.M),
    }
    variants = []

    def add(vid, family, builder, coins="all", cool=24, maxhold=168, note=""):
        variants.append(
            {
                "id": vid,
                "family": family,
                "coins": coins,
                "cool": cool,
                "maxhold": maxhold,
                "note": note,
                "builder": builder,
            }
        )

    # benchmarks
    add("s55_all", "bench", "genome", "all", note="frozen S55")
    add("fg_all", "bench", "funding_gate", "all", note="funding_gate arm")

    # coin-limited genome / funding_gate
    for cname in ("majors", "train_top3", "train_top5", "liq5", "btc_eth"):
        add(f"s55_{cname}", "coin_limit", "genome", cname)
        add(f"fg_{cname}", "coin_limit", "funding_gate", cname)
        add(f"fg_short_{cname}", "coin_limit", "funding_gate_short", cname)

    # paper / indicator standalone
    for kind, fam in [
        ("funding_carry", "paper_carry"),
        ("funding_z_fade", "paper_carry"),
        ("xs_funding", "paper_xs_carry"),
        ("mom24", "indicator"),
        ("fade24", "indicator"),
        ("channel_rsi", "indicator"),
        ("vol_z_boll", "indicator"),
        ("donchian", "indicator"),
        ("prem_fade", "indicator"),
    ]:
        add(f"{kind}_all", fam, kind, "all")
        add(f"{kind}_majors", fam, kind, "majors")
        add(f"{kind}_top3", fam, kind, "train_top3")

    # mix-and-match hybrids
    add("genome_OR_carry", "hybrid", "genome_or_carry", "all", note="genome OR funding carry")
    add("genome_AND_rsi", "hybrid", "genome_and_rsi", "all", note="genome AND channel extreme")
    add("genome_AND_volz", "hybrid", "genome_and_volz", "all")
    add("fg_OR_xs", "hybrid", "fg_or_xs", "all", note="funding_gate OR XS carry")
    add("fg_voltarget", "hybrid", "fg_voltarget", "all", note="funding_gate + vol-target size")
    add("fg_voltarget_top3", "hybrid", "fg_voltarget", "train_top3")
    add("s55_voltarget_majors", "hybrid", "genome_voltarget", "majors")
    add("xs_short_top5", "hybrid", "xs_funding_short", "train_top5")
    add("mom_AND_fg", "hybrid", "mom_and_fg", "all")
    add("fade_AND_fg", "hybrid", "fade_and_fg", "majors")
    add("genome_maxhold48", "hybrid", "genome", "all", maxhold=48, note="tight time stop")
    add("fg_cool12_top3", "hybrid", "funding_gate", "train_top3", cool=12)

    # materialize builders as string tags — actual construction in make_S
    payload = {
        "universes": {k: sorted(v) for k, v in universes.items()},
        "train_top3": top3,
        "train_top5": top5,
        "liq5": liq5,
        "n": len(variants),
        "variants": [{k: v for k, v in r.items()} for r in variants],
    }
    (ROOT / "explore_mix_variants.json").write_text(json.dumps(payload, indent=2))
    return variants, universes


def make_S(tag, M, base):
    if tag == "genome":
        return genome_base(base)
    if tag == "funding_gate":
        return funding_gate(genome_base(base), M)
    if tag == "funding_gate_short":
        return apply_side(funding_gate(genome_base(base), M), "short_only")
    if tag == "xs_funding":
        return cross_sectional_funding(M, base, "both")
    if tag == "xs_funding_short":
        return cross_sectional_funding(M, base, "short_only")
    if tag == "genome_or_carry":
        return or_signals(genome_base(base), indicator_signals(M, base, "funding_carry"))
    if tag == "genome_and_rsi":
        return and_entry(genome_base(base), indicator_signals(M, base, "channel_rsi"))
    if tag == "genome_and_volz":
        return and_entry(genome_base(base), indicator_signals(M, base, "vol_z_boll"))
    if tag == "fg_or_xs":
        return or_signals(funding_gate(genome_base(base), M), cross_sectional_funding(M, base))
    if tag == "fg_voltarget":
        return vol_target_size(funding_gate(genome_base(base), M), M)
    if tag == "genome_voltarget":
        return vol_target_size(genome_base(base), M)
    if tag == "mom_and_fg":
        return and_entry(indicator_signals(M, base, "mom24"), funding_gate(genome_base(base), M))
    if tag == "fade_and_fg":
        return and_entry(indicator_signals(M, base, "fade24"), funding_gate(genome_base(base), M))
    # plain indicator kinds
    if tag in (
        "funding_carry",
        "funding_z_fade",
        "mom24",
        "fade24",
        "channel_rsi",
        "vol_z_boll",
        "donchian",
        "prem_fade",
        "genome",
    ):
        return indicator_signals(M, base, tag if tag != "genome" else "genome")
    raise ValueError(tag)


def main():
    os.chdir(ROOT)
    B.ensure_prep()
    G = json.loads((ROOT / "genome.json").read_text())
    base = {t: E.signals(G, m["FX"]) for t, m in sim.M.items()}

    variants, universes = build_registry(G, base)
    n_trials = len(variants)
    print(f"locked {n_trials} variants; universes={ {k:len(v) for k,v in universes.items()} }", flush=True)

    rows = []
    for i, v in enumerate(variants):
        if i % 5 == 0:
            print(f"score {i}/{n_trials} {v['id']}", flush=True)
        active = universes[v["coins"]]
        if not active:
            continue
        S = pad_inactive(make_S(v["builder"], sim.M, base), active)
        cool, mh = int(v["cool"]), int(v["maxhold"])
        row = {
            "id": v["id"],
            "family": v["family"],
            "coins": v["coins"],
            "builder": v["builder"],
            "cool": cool,
            "maxhold": mh,
            "note": v.get("note", ""),
        }
        for wname, w in WINDOWS.items():
            row[wname] = score(S, G, w["start"], w["end"], cool, mh, n_trials=n_trials)
        rows.append(row)

    # rank by train
    rows.sort(key=lambda r: r["train"]["net"], reverse=True)
    for i, r in enumerate(rows, 1):
        r["rank_train"] = i

    bench = next(r for r in rows if r["id"] == "s55_all")
    survivors = [
        r
        for r in rows
        if r["heldout"]["net"] > bench["heldout"]["net"]
        and r["outside"]["net"] > bench["outside"]["net"]
        and r["heldout"]["trades"] >= 10
    ]
    survivors.sort(key=lambda r: (r["outside"]["net"], r["heldout"]["dsr"] or 0), reverse=True)

    # pick-the-best narrative (train champion + heldout champion + outside champion)
    best_train = rows[0]
    best_held = max(rows, key=lambda r: r["heldout"]["net"])
    best_out = max(rows, key=lambda r: r["outside"]["net"])
    best_sealed = max(rows, key=lambda r: r["sealed"]["net"])

    dsr_ok = any((r["heldout"]["dsr"] or 0) >= 0.95 for r in survivors)
    sealed_ok = any(
        r["sealed"]["net"] > bench["sealed"]["net"] and r["sealed"]["trades"] >= 10 for r in survivors
    )

    summary = {
        "n_variants": len(rows),
        "n_trials_dsr": n_trials,
        "universes": {k: sorted(v) for k, v in universes.items()},
        "bench_s55": {k: bench[k] for k in ("train", "heldout", "outside", "sealed")},
        "n_survivors_dual_oos": len(survivors),
        "survivors_top": [
            {
                "id": r["id"],
                "family": r["family"],
                "coins": r["coins"],
                "train": r["train"]["net"],
                "heldout": r["heldout"]["net"],
                "outside": r["outside"]["net"],
                "sealed": r["sealed"]["net"],
                "dsr": r["heldout"]["dsr"],
            }
            for r in survivors[:10]
        ],
        "pick_best": {
            "train_champ": {"id": best_train["id"], "train": best_train["train"]["net"], "heldout": best_train["heldout"]["net"], "outside": best_train["outside"]["net"], "sealed": best_train["sealed"]["net"]},
            "heldout_champ": {"id": best_held["id"], "heldout": best_held["heldout"]["net"], "outside": best_held["outside"]["net"], "sealed": best_held["sealed"]["net"], "train": best_held["train"]["net"]},
            "outside_champ": {"id": best_out["id"], "outside": best_out["outside"]["net"], "heldout": best_out["heldout"]["net"], "sealed": best_out["sealed"]["net"], "train": best_out["train"]["net"]},
            "sealed_champ": {"id": best_sealed["id"], "sealed": best_sealed["sealed"]["net"], "heldout": best_sealed["heldout"]["net"], "outside": best_sealed["outside"]["net"]},
        },
        "family_mean_heldout": {},
        "any_dsr_ge_0.95_among_survivors": dsr_ok,
        "any_sealed_beat_s55_among_survivors": sealed_ok,
        "promote": False,
        "verdict": "EXPLORE_MIX_NO_PROMOTE",
        "note": "Creative search. Train ranking only for discovery. PROXY≠Kalshi.",
    }
    for fam in sorted(set(r["family"] for r in rows)):
        xs = [r["heldout"]["net"] for r in rows if r["family"] == fam]
        summary["family_mean_heldout"][fam] = float(np.mean(xs)) if xs else None

    if survivors and dsr_ok and sealed_ok:
        summary["verdict"] = "EXPLORE_MIX_REVIEW_CANDIDATE"
    else:
        summary["verdict"] = "EXPLORE_MIX_NO_PROMOTE"

    out = {"summary": summary, "top20_train": rows[:20], "bottom5_train": rows[-5:], "all": rows}
    (ROOT / "explore_mix.json").write_text(json.dumps(out, indent=2, default=float))
    (ROOT / "explore_mix_summary.json").write_text(json.dumps(summary, indent=2, default=float))

    # charts
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), facecolor="#0f1419")
    for ax in axes.ravel():
        ax.set_facecolor("#151b22")
        ax.tick_params(colors="#aaa")
        for sp in ax.spines.values():
            sp.set_color("#333")

    trains = [r["train"]["net"] for r in rows]
    helds = [r["heldout"]["net"] for r in rows]
    outs = [r["outside"]["net"] for r in rows]
    axes[0, 0].hist(trains, bins=20, color="#4fc3f7", edgecolor="#0f1419")
    axes[0, 0].axvline(bench["train"]["net"], color="#ff8a65", ls="--", label="S55")
    axes[0, 0].set_title(f"Train nets (n={len(rows)})", color="#eee")
    axes[0, 0].legend(facecolor="#1a222c", labelcolor="#eee")

    axes[0, 1].scatter(helds, outs, c="#81c784", s=28, alpha=0.8)
    axes[0, 1].axhline(bench["outside"]["net"], color="#ff8a65", ls="--", lw=1)
    axes[0, 1].axvline(bench["heldout"]["net"], color="#4fc3f7", ls="--", lw=1)
    axes[0, 1].set_xlabel("Heldout", color="#ddd")
    axes[0, 1].set_ylabel("Outside", color="#ddd")
    axes[0, 1].set_title("Confirm scatter (dual-OOS box = top-right)", color="#eee")

    fams = summary["family_mean_heldout"]
    axes[1, 0].barh(list(fams.keys()), [fams[k] or 0 for k in fams], color="#26a69a")
    axes[1, 0].axvline(bench["heldout"]["net"], color="#ff8a65", ls="--", lw=1)
    axes[1, 0].set_title("Mean heldout by family", color="#eee")

    # top 8 train champs bars heldout vs outside
    top = rows[:8]
    x = np.arange(len(top))
    axes[1, 1].bar(x - 0.2, [r["heldout"]["net"] for r in top], 0.4, color="#4fc3f7", label="heldout")
    axes[1, 1].bar(x + 0.2, [r["outside"]["net"] for r in top], 0.4, color="#ff8a65", label="outside")
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels([r["id"][:14] for r in top], rotation=45, ha="right", fontsize=7, color="#ccc")
    axes[1, 1].legend(facecolor="#1a222c", labelcolor="#eee")
    axes[1, 1].set_title("Train top-8: heldout vs outside", color="#eee")

    fig.suptitle(
        f"explore_mix — {summary['verdict']} | dual survivors={len(survivors)}",
        color="#eee",
    )
    fig.tight_layout()
    fig.savefig(ROOT / "explore_mix.png", dpi=140, facecolor=fig.get_facecolor())
    fig.savefig("/opt/cursor/artifacts/s55_explore_mix.png", dpi=140, facecolor=fig.get_facecolor())
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
