#!/usr/bin/env python3
"""Generate clean 4-panel Master Strategy Leaderboard chart (Real Kalshi FCM Tier-0 Fees)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = json.loads(Path("/tmp/ranked_payload.json").read_text())
dates = P["dates"]
oos_i = P["oos_idx"]
C = P["curves_pct"]
M = P["metrics"]
x = np.arange(len(dates))

plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#e6edf3",
    "text.color": "#e6edf3",
    "xtick.color": "#8b949e",
    "ytick.color": "#8b949e",
    "grid.color": "#21262d",
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
    "font.size": 10,
})

fig, axes = plt.subplots(2, 2, figsize=(17, 11), dpi=160)
fig.suptitle(
    "Master Strategy Leaderboard (100% Real Kalshi Data · Verified FCM Tier-0 Fees: 12bp Crypto / 0.72bp Metals)",
    fontsize=14, fontweight="bold", y=0.975, color="#f0f6fc"
)

# --- Panel 1: Equity Curves ---
ax = axes[0, 0]
ax.axvspan(oos_i, len(dates) - 1, color="#22c55e", alpha=0.08)
ax.axvline(oos_i, color="#4ade80", lw=1.2, ls="--")
ax.axhline(0, color="#6e7681", lw=0.9)

lines = [
    ("C2_Bagged_Bandit_Maker", "#22c55e", 2.1, "--", "#1b C2 Bagged Bandit (Maker 1st: +147%)"),
    ("C2_Bagged_Bandit_Taker", "#38bdf8", 2.6, "-",  "#1  C2 Bagged Bandit (Taker Only: +139%)"),
    ("C4_Core14_Maker",        "#a78bfa", 2.0, "-",  "#3  C4 Core-14 Multi-Asset (+105%)"),
    ("LIVE_S55_Current",       "#f59e0b", 2.5, "-",  "#5  LIVE S55 Current Benchmark (+95%)"),
    ("S7_3Sleeve_Hybrid",      "#2dd4bf", 2.1, "-",  "#2  S7 3-Sleeve Hybrid (+70%, Sh 5.83)"),
    ("BuyHold_Crypto_EW11",    "#8b949e", 1.5, ":",  "    Buy & Hold Crypto EW-11 (+9%)"),
    ("RawOHLCV_S3_FCM14bp",    "#ef4444", 1.6, "-.", "    Raw OHLCV Only at FCM Fees (-38%)"),
]
for key, col, lw, ls, lbl in lines:
    ax.plot(x, C[key], color=col, lw=lw, ls=ls, label=lbl)

tidx = np.linspace(0, len(dates) - 1, 7, dtype=int)
ax.set_xticks(tidx)
ax.set_xticklabels([dates[i] for i in tidx])
ax.set_ylim(-50, 165)
ax.set_title("1. Growth of Capital (Jun 8 – Dec 2, 2026)", fontsize=11.5, fontweight="bold", pad=8)
ax.set_xlabel("Date (2026 MM-DD)")
ax.set_ylabel("Cumulative Net Return (%)")
ax.grid(True)
ax.legend(loc="upper left", fontsize=8.1, framealpha=0.9, facecolor="#0d1117", edgecolor="#30363d")
ax.text(oos_i + (len(dates) - 1 - oos_i) * 0.5, -42, "OOS Window\n(Oct 1 – Dec 2)", color="#86efac", fontsize=8.5, ha="center", fontweight="bold")

# --- Panel 2: Risk vs Reward Map (Max Drawdown vs Return) ---
ax = axes[0, 1]
pts = [
    ("C2_Bagged_Bandit_Maker", "#1b C2 (Maker: +147%)", "#22c55e", (12, 6)),
    ("C2_Bagged_Bandit_Taker", "#1 C2 (Taker: +139%)",  "#38bdf8", (12, -14)),
    ("S7_3Sleeve_Hybrid",      "#2 S7 Hybrid (+70%)",    "#2dd4bf", (12, -4)),
    ("C1_Structural_Maker",    "#4 C1 Structural",       "#818cf8", (12, 6)),
    ("C4_Core14_Maker",        "#3 C4 Core-14",          "#a78bfa", (12, -14)),
    ("LIVE_S55_Current",       "#5 LIVE S55 (+95%)",     "#f59e0b", (12, -3)),
    ("S55_NoStop_Raw",         "#6 S55 (No Stop)",       "#fb923c", (-32, -20)),
    ("XS_Funding_Carry",       "#8 XS Carry",            "#94a3b8", (10, 2)),
    ("RawOHLCV_S3_Maker2bp",   "#9 OHLCV (2bp Mkr)",     "#60a5fa", (10, -4)),
    ("BuyHold_Crypto_EW11",    "Buy & Hold",             "#6e7681", (-48, 12)),
    ("RawOHLCV_S3_FCM14bp",    "OHLCV (FCM Tkr)",        "#ef4444", (-82, 12)),
]
ax.axvspan(0, 10, ymin=0.45, ymax=1.0, color="#22c55e", alpha=0.07)
ax.text(5.0, 160, "SWEET SPOT\nHigh Return + Low DD", color="#4ade80", fontsize=8.3, ha="center", fontweight="bold")
ax.axhline(0, color="#6e7681", lw=0.9)
for key, lbl, col, (dx, dy) in pts:
    dd = M[key]["full_dd"]
    ret = M[key]["full_ret"]
    sh = max(0.5, M[key]["full_sh"])
    sz = 75 + sh * 32
    ax.scatter(dd, ret, s=sz, color=col, edgecolors="#f0f6fc", linewidth=1.1, zorder=4)
    ax.annotate(lbl, (dd, ret), xytext=(dx, dy), textcoords="offset points", fontsize=8.2, color=col, fontweight="bold")

ax.set_xlim(0, 46)
ax.set_ylim(-50, 178)
ax.set_title("2. Risk vs. Reward Map (Top-Left = Best · Bubble Size = Sharpe)", fontsize=11.5, fontweight="bold", pad=8)
ax.set_xlabel("Worst Peak-to-Trough Max Drawdown (%)  [Lower is Safer]")
ax.set_ylabel("Full 6-Month Net Return (%)  [Higher is Better]")
ax.grid(True)

# --- Panel 3: Ranked Horizontal Bars (Full 6m vs OOS Return) ---
ax = axes[1, 0]
order = [
    ("C2_Bagged_Bandit_Maker", "#1b C2 Bagged (Maker)"),
    ("C2_Bagged_Bandit_Taker", "#1  C2 Bagged (Taker)"),
    ("S7_3Sleeve_Hybrid",      "#2  S7 3-Sleeve Hybrid"),
    ("C4_Core14_Maker",        "#3  C4 Core-14 Multi"),
    ("C1_Structural_Maker",    "#4  C1 Structural S55"),
    ("LIVE_S55_Current",       "#5  LIVE S55 (Current)"),
    ("S55_NoStop_Raw",         "#6  S55 (No Stop)"),
    ("XS_Funding_Carry",       "#8  XS Funding Carry"),
    ("RawOHLCV_S3_Maker2bp",   "#9  OHLCV S3 (2bp Mkr)"),
    ("BuyHold_Crypto_EW11",    "    Buy & Hold EW-11"),
    ("RawOHLCV_S3_FCM14bp",    "    OHLCV S3 (14bp FCM)"),
]
y = np.arange(len(order))
bh_w = 0.38
full_v = [M[k]["full_ret"] for k, _ in order]
oos_v = [M[k]["oos_ret"] for k, _ in order]
ax.barh(y - bh_w / 2, full_v, height=bh_w, color="#38bdf8", alpha=0.9, label="Full 6-Month Net Return (%)")
ax.barh(y + bh_w / 2, oos_v,  height=bh_w, color="#22c55e", alpha=0.85, label="OOS (Oct 1 – Dec 2) Return (%)")
ax.axvline(0, color="#6e7681", lw=1.0)
ax.set_yticks(y)
ax.set_yticklabels([lbl for _, lbl in order], fontsize=8.8)
ax.invert_yaxis()
for i, (fv, ov) in enumerate(zip(full_v, oos_v)):
    ax.text(fv + (2.5 if fv >= 0 else -2.5), i - bh_w / 2, f"{fv:+.0f}%", va="center", ha="left" if fv >= 0 else "right", fontsize=7.8, color="#bae6fd")
    ax.text(ov + (2.5 if ov >= 0 else -2.5), i + bh_w / 2, f"{ov:+.0f}%", va="center", ha="left" if ov >= 0 else "right", fontsize=7.8, color="#bbf7d0")
ax.set_xlim(-55, 170)
ax.set_title("3. Head-to-Head Net Returns: Full 6 Months vs. Out-of-Sample", fontsize=11.5, fontweight="bold", pad=8)
ax.set_xlabel("Net Return (%) under Verified Kalshi FCM Tier-0 Fees")
ax.grid(True, axis="x")
ax.legend(loc="lower right", fontsize=8.3, framealpha=0.9, facecolor="#0d1117", edgecolor="#30363d")

# --- Panel 4: Underwater Drawdown Curves ---
ax = axes[1, 1]
dd_lines = [
    ("S7_3Sleeve_Hybrid",      "#2dd4bf", 2.2, "-",  "#2 S7 Hybrid (Max DD -4.3%)"),
    ("C2_Bagged_Bandit_Taker", "#38bdf8", 2.3, "-",  "#1 C2 Bagged Taker (Max DD -7.6%)"),
    ("LIVE_S55_Current",       "#f59e0b", 2.2, "-",  "#5 LIVE S55 Current (Max DD -12.4%)"),
    ("S55_NoStop_Raw",         "#fb923c", 1.7, "--", "#6 S55 No Stop (Max DD -22.5%)"),
    ("BuyHold_Crypto_EW11",    "#8b949e", 1.5, ":",  "   Buy & Hold Crypto (Max DD -37.2%)"),
]
for key, col, lw, ls, lbl in dd_lines:
    eq = 1.0 + np.array(C[key]) / 100.0
    uw = (eq / np.maximum.accumulate(eq) - 1.0) * 100.0
    ax.plot(x, uw, color=col, lw=lw, ls=ls, label=lbl)
    if key == "C2_Bagged_Bandit_Taker":
        ax.fill_between(x, uw, 0, color=col, alpha=0.10)
ax.set_xticks(tidx)
ax.set_xticklabels([dates[i] for i in tidx])
ax.set_ylim(-42, 2)
ax.set_title("4. Pain Check: Underwater Drawdown Over Time (Closer to 0% = Smoother)", fontsize=11.5, fontweight="bold", pad=8)
ax.set_xlabel("Date (2026 MM-DD)")
ax.set_ylabel("Drawdown From Peak (%)")
ax.grid(True)
ax.legend(loc="lower left", fontsize=8.4, framealpha=0.9, facecolor="#0d1117", edgecolor="#30363d")

plt.tight_layout(rect=[0, 0.01, 1, 0.94])
for p in ("/workspace/s55/strategy_leaderboard.png", "/opt/cursor/artifacts/strategy_leaderboard.png"):
    fig.savefig(p, dpi=160)
print("Saved strategy_leaderboard.png cleanly.")