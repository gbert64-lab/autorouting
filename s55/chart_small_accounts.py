#!/usr/bin/env python3
"""Generate clean 4-panel chart for the $150-$500 Small-Account Whole-Contract Sweep."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = json.loads(Path("/workspace/s55/small_account_sweep.json").read_text())
sizes = P["sizes"]
dates = P["dates"]
R = P["results"]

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

fig, axes = plt.subplots(2, 2, figsize=(17, 10.8), dpi=160)
fig.suptitle(
    "Small-Account Sweep: USD 150 to USD 500 (100% Real Kalshi Data · Strict Integer Whole Contracts · Verified FCM Tier-0 Fees)",
    fontsize=13.5, fontweight="bold", y=0.975, color="#f0f6fc"
)

STYLES = [
    ("C2_Unified_Maker",     "#22c55e", 2.4, "-",  "o", "#1b C2 Unified (Maker 1st)"),
    ("C2_Unified_Taker",     "#38bdf8", 2.5, "-",  "s", "#1  C2 Unified (Taker Only)"),
    ("C1_Structural_Maker",  "#818cf8", 2.0, "--", "^", "#4  C1 Structural (Maker)"),
    ("C4_Core14_Maker",      "#a78bfa", 2.0, "-",  "D", "#3  C4 Core-14 Multi-Asset"),
    ("LIVE_S55_Current",     "#f59e0b", 2.4, "-",  "o", "#5  LIVE S55 (Current)"),
    ("S7_3Sleeve_Unified",   "#2dd4bf", 2.1, "-",  "v", "#2  S7 3-Sleeve Hybrid"),
    ("C2_NaiveSplit6_Taker", "#ef4444", 1.7, ":",  "x", "    C2 Naive 6-Way Split"),
]

# --- Panel 1: Ending Balance ($USD) vs Starting Balance ---
ax = axes[0, 0]
ax.plot(sizes, sizes, color="#6e7681", lw=1.3, ls=":", label="Starting Deposit (Breakeven)")
for key, col, lw, ls, mk, lbl in STYLES:
    if key == "C2_NaiveSplit6_Taker":
        continue
    ys = [R[key][str(E)]["end_usd"] for E in sizes]
    ax.plot(sizes, ys, color=col, lw=lw, ls=ls, marker=mk, ms=5.5, label=lbl)
ax.set_xticks(sizes)
ax.set_xticklabels([f"${E}" for E in sizes])
ax.set_title("1. Ending Balance ($USD) After 6 Months by Starting Account Size", fontsize=11.5, fontweight="bold", pad=8)
ax.set_xlabel("Starting Account Deposit (USD)")
ax.set_ylabel("Ending Account Value (USD)")
ax.grid(True)
ax.legend(loc="upper left", fontsize=8.3, framealpha=0.9, facecolor="#0d1117", edgecolor="#30363d")

# --- Panel 2: % Return Stability Across $150 -> $500 (Whole-Contract Rounding Test) ---
ax = axes[0, 1]
for key, col, lw, ls, mk, lbl in STYLES:
    ys = [R[key][str(E)]["ret_pct"] for E in sizes]
    ax.plot(sizes, ys, color=col, lw=lw, ls=ls, marker=mk, ms=5.5, label=lbl)
ax.set_xticks(sizes)
ax.set_xticklabels([f"USD {E}" for E in sizes])
ax.set_ylim(42, 148)
ax.set_title("2. Whole-Contract Scaling Check: % Return Across USD 150 to USD 500", fontsize=11.5, fontweight="bold", pad=8)
ax.set_xlabel("Starting Account Deposit (USD)")
ax.set_ylabel("6-Month Net Return (%)")
ax.grid(True)
ax.legend(loc="lower right", fontsize=7.9, framealpha=0.92, facecolor="#0d1117", edgecolor="#30363d", ncol=2)
ax.annotate("Naive 6-way split loses -21%\nat USD 150 (sub-books round to 0)", xy=(150, 97), xytext=(178, 77),
            arrowprops=dict(arrowstyle="->", color="#ef4444", lw=1.2), fontsize=8.2, color="#fca5a5", fontweight="bold")
ax.annotate("S7 hits full stride\nat USD 250+", xy=(250, 67), xytext=(170, 48),
            arrowprops=dict(arrowstyle="->", color="#2dd4bf", lw=1.2), fontsize=8.2, color="#99f6e4", fontweight="bold")

# --- Panel 3: $150 Account Dollar Growth Curve ---
ax = axes[1, 0]
x = np.arange(len(dates))
tidx = np.linspace(0, len(dates) - 1, 7, dtype=int)
ax.axhline(150, color="#6e7681", lw=1.0, ls=":")
for key, col, lw, ls, _, lbl in STYLES:
    if key == "C2_NaiveSplit6_Taker":
        continue
    vals = P["curves_150"][key]
    ax.plot(x, vals, color=col, lw=lw, ls=ls, label=f"{lbl}: ${vals[-1]:.0f}")
ax.set_xticks(tidx)
ax.set_xticklabels([dates[i] for i in tidx])
ax.set_title("3. Dollar Equity Growth Starting with $150 (Jun 8 – Dec 2, 2026)", fontsize=11.5, fontweight="bold", pad=8)
ax.set_xlabel("Date (2026 MM-DD)")
ax.set_ylabel("Account Value (USD)")
ax.grid(True)
ax.legend(loc="upper left", fontsize=8.2, framealpha=0.9, facecolor="#0d1117", edgecolor="#30363d")

# --- Panel 4: $500 Account Dollar Growth Curve ---
ax = axes[1, 1]
ax.axhline(500, color="#6e7681", lw=1.0, ls=":")
for key, col, lw, ls, _, lbl in STYLES:
    if key == "C2_NaiveSplit6_Taker":
        continue
    vals = P["curves_500"][key]
    ax.plot(x, vals, color=col, lw=lw, ls=ls, label=f"{lbl}: ${vals[-1]:.0f}")
ax.set_xticks(tidx)
ax.set_xticklabels([dates[i] for i in tidx])
ax.set_title("4. Dollar Equity Growth Starting with $500 (Jun 8 – Dec 2, 2026)", fontsize=11.5, fontweight="bold", pad=8)
ax.set_xlabel("Date (2026 MM-DD)")
ax.set_ylabel("Account Value (USD)")
ax.grid(True)
ax.legend(loc="upper left", fontsize=8.2, framealpha=0.9, facecolor="#0d1117", edgecolor="#30363d")

plt.tight_layout(rect=[0, 0.01, 1, 0.94])
for p in ("/workspace/s55/small_account_sweep.png", "/opt/cursor/artifacts/small_account_sweep.png"):
    fig.savefig(p, dpi=160)
print("Saved small_account_sweep.png cleanly.")