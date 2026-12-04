"""25 locked robustness loops — arm frozen, no param search."""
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
import iterate100 as I
import sim

ROOT = Path(__file__).resolve().parent
REG = json.loads((ROOT / "loops25_registry.json").read_text())

MAJORS = {"KXBTCPERP", "KXETHPERP", "KXSOLPERP", "KXBNBPERP", "KXXRPPERP", "KXDOGEPERP", "KXADAPERP", "KXLINKPERP"}
ARM = REG["arm"]


def keep_set(M, coins: str | None):
    if coins is None:
        return set(M)
    if coins == "majors":
        return set(M) & MAJORS
    if coins == "alts":
        return set(M) - MAJORS
    raise ValueError(coins)


def pad_inactive(S, M_full, active: set):
    """sim.run walks full sim.M; zero out non-active tickers so coin loops don't KeyError."""
    out = dict(S)
    for t, m in M_full.items():
        if t in active:
            continue
        n = len(m["FX"])
        z = np.zeros(n, dtype=bool)
        out[t] = (z, z.copy(), z.copy(), np.ones(n))
    return out


def run_one(M_full, base_full, G, loop):
    active = keep_set(M_full, loop.get("coins"))
    if not active:
        return {"id": loop["id"], "error": "no coins"}
    M = {t: M_full[t] for t in active}
    base = {t: base_full[t] for t in active}
    fee = int(loop["fee_bp"])
    a, b = loop["start"], loop["end"]
    cool = int(ARM["cool"])

    if loop["kind"] == "null_shuffle":
        # Sign-flip daily PnL of the ARM path under a fixed seed — null should not beat S55 systematically.
        # Compare: real arm net vs mean of 25 sign-flip nets; "arm wins loop" if real > S55 (same as others).
        S_arm = pad_inactive(I.make_signals(M, base, {**ARM, "size_col": None}), M_full, active)
        S_s55 = pad_inactive(
            I.make_signals(
                M,
                base,
                {"entry": "raw", "side": "both", "size_kind": "fixed", "size_col": None, "size_k": 3.0, "cool": cool},
            ),
            M_full,
            active,
        )
        arm = I.score_window(S_arm, G, a, b, fee, cool)
        s55 = I.score_window(S_s55, G, a, b, fee, cool)
        # bootstrap sign flips of arm daily path via re-sim summary only: use trades net signs
        tr, eq, _ = sim.run(G, a, b, fee, book=True, start_eq=500.0, S=S_arm, cool=cool)
        o, daily = sim.summarize(tr, eq, 500.0, a, b, "")
        dp = daily.diff()
        dp.iloc[0] = daily.iloc[0] - 500.0
        x = dp.values.astype(float)
        rng = np.random.default_rng(int(loop["seed"]))
        null_nets = []
        for _ in range(25):
            flips = rng.choice([-1.0, 1.0], size=len(x))
            null_nets.append(float((x * flips).sum()))
        return {
            "id": loop["id"],
            "kind": loop["kind"],
            "range": [a, b],
            "fee_bp": fee,
            "arm_net": arm["net"],
            "s55_net": s55["net"],
            "arm_trades": arm["trades"],
            "s55_trades": s55["trades"],
            "arm_wins": arm["net"] > s55["net"],
            "null_mean": float(np.mean(null_nets)),
            "null_p95": float(np.quantile(null_nets, 0.95)),
            "real_beats_null_p95": arm["net"] > float(np.quantile(null_nets, 0.95)),
        }

    S_arm = pad_inactive(I.make_signals(M, base, {**ARM, "size_col": None}), M_full, active)
    S_s55 = pad_inactive(
        I.make_signals(
            M,
            base,
            {"entry": "raw", "side": "both", "size_kind": "fixed", "size_col": None, "size_k": 3.0, "cool": cool},
        ),
        M_full,
        active,
    )
    # score_window hardcodes fee=12 via B — patch by calling bakeoff.score_signals
    arm_o, arm_rep, _ = B.score_signals(S_arm, G, "arm", a, b, fee, cool)
    s55_o, s55_rep, _ = B.score_signals(S_s55, G, "s55", a, b, fee, cool)
    return {
        "id": loop["id"],
        "kind": loop["kind"],
        "range": [a, b],
        "fee_bp": fee,
        "coins": loop.get("coins"),
        "arm_net": arm_o["net"],
        "s55_net": s55_o["net"],
        "arm_trades": arm_o["trades"],
        "s55_trades": s55_o["trades"],
        "arm_t": arm_o["t_daily"],
        "s55_t": s55_o["t_daily"],
        "arm_dsr": arm_rep.get("dsr_dsr"),
        "s55_dsr": s55_rep.get("dsr_dsr"),
        "arm_wins": arm_o["net"] > s55_o["net"],
    }


def main():
    os.chdir(ROOT)
    B.ensure_prep()
    G = json.loads((ROOT / "genome.json").read_text())
    base = {t: E.signals(G, m["FX"]) for t, m in sim.M.items()}

    rows = []
    for loop in REG["loops"]:
        print("loop", loop["id"], loop["kind"], flush=True)
        rows.append(run_one(sim.M, base, G, loop))

    wins = [r for r in rows if r.get("arm_wins")]
    windows = [r for r in rows if r.get("kind") == "window"]
    fees = [r for r in rows if r.get("kind") == "fee"]
    coins = [r for r in rows if r.get("kind") == "coins"]

    summary = {
        "n_loops": len(rows),
        "arm_win_count": len(wins),
        "arm_win_rate": len(wins) / len(rows),
        "window_win_rate": (sum(1 for r in windows if r.get("arm_wins")) / len(windows)) if windows else None,
        "fee_win_rate": (sum(1 for r in fees if r.get("arm_wins")) / len(fees)) if fees else None,
        "coins_win_rate": (sum(1 for r in coins if r.get("arm_wins")) / len(coins)) if coins else None,
        "null_loop": next((r for r in rows if r.get("kind") == "null_shuffle"), None),
        "promote": False,
        "note": "Robustness only. Promotion still blocked unless sealed pass + DSR gate.",
    }
    out = {"registry_arm": ARM, "summary": summary, "loops": rows}
    (ROOT / "loops25.json").write_text(json.dumps(out, indent=2, default=float))

    # chart
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), facecolor="#0f1419")
    for ax in axes:
        ax.set_facecolor("#151b22")
        ax.tick_params(colors="#aaa")
        for sp in ax.spines.values():
            sp.set_color("#333")

    ids = [r["id"] for r in rows]
    diff = [r.get("arm_net", 0) - r.get("s55_net", 0) for r in rows]
    colors = ["#66bb6a" if d > 0 else "#ef5350" for d in diff]
    axes[0].bar(ids, diff, color=colors)
    axes[0].axhline(0, color="#888", lw=1)
    axes[0].set_ylabel("Arm − S55 net $", color="#ddd")
    axes[0].set_title(f"25 locked loops — arm wins {summary['arm_win_count']}/25 (win rate {summary['arm_win_rate']:.0%})", color="#eee")
    axes[0].tick_params(axis="x", labelrotation=90, labelsize=8)

    w = [r for r in rows if r.get("kind") == "window"]
    axes[1].plot([r["id"] for r in w], [r["arm_net"] for r in w], "o-", color="#ff8a65", label="arm")
    axes[1].plot([r["id"] for r in w], [r["s55_net"] for r in w], "o-", color="#4fc3f7", label="S55")
    axes[1].axhline(0, color="#666", lw=1)
    axes[1].legend(facecolor="#1a222c", labelcolor="#eee")
    axes[1].set_ylabel("Book net $", color="#ddd")
    axes[1].set_title("Calendar window loops (L01–L13)", color="#eee")
    axes[1].tick_params(axis="x", labelrotation=90, labelsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "loops25.png", dpi=140, facecolor=fig.get_facecolor())
    fig.savefig("/opt/cursor/artifacts/s55_loops25.png", dpi=140, facecolor=fig.get_facecolor())
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
