#!/usr/bin/env python3
"""Generate clean 4-panel visual summary of both raw-OHLCV / domain-blind experiments."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

payload = json.loads(Path("/tmp/chart_payload.json").read_text())

plt.rcParams.update({
    "figure.facecolor": "#0f1419",
    "axes.facecolor": "#151c24",
    "axes.edgecolor": "#2d3a48",
    "axes.labelcolor": "#dce4ee",
    "text.color": "#dce4ee",
    "xtick.color": "#9fb0c4",
    "ytick.color": "#9fb0c4",
    "grid.color": "#263240",
    "grid.linestyle": "--",
    "grid.alpha": 0.55,
    "font.size": 10,
})

fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.5), dpi=160)
fig.suptitle(
    "First-Principles Raw OHLCV & Domain-Blind Sequence Studies — Why Raw Prices Alone Behave Like a Martingale Net of Costs",
    fontsize=14, fontweight="bold", y=0.975, color="#f0f6fc"
)

# --- Panel 1: Study B (23-Month Domain-Blind 15-Sequence Study) ---
ax = axes[0, 0]
df_b = pd.DataFrame(payload["study_b"])
iv_b, it_b = payload["study_b_val_step"], payload["study_b_test_step"]
ax.axvspan(iv_b, it_b, color="#3b82f6", alpha=0.10)
ax.axvspan(it_b, df_b["step"].max(), color="#ef4444", alpha=0.10)
ax.axvline(iv_b, color="#60a5fa", lw=1.2, ls="--")
ax.axvline(it_b, color="#f87171", lw=1.2, ls="--")
ax.axhline(0, color="#64748b", lw=0.9)
ax.plot(df_b["step"], df_b["bh"], color="#94a3b8", lw=1.6, ls=":", label="Constant pi=+1 (-62.5% full)")
ax.plot(df_b["step"], df_b["c2_gross"], color="#38bdf8", lw=1.7, alpha=0.85, label="Frozen C2 (-d96) Gross 0bp")
ax.plot(df_b["step"], df_b["c2_net"], color="#f59e0b", lw=2.3, label="Frozen C2 (-d96) Net 5bp")
ax.set_ylim(-75, 78)
ax.set_title("1. Domain-Blind 23-Month Sequence (15 Series x 16,821 Steps)", fontsize=11.5, fontweight="bold", pad=8)
ax.set_xlabel("Discrete Interval t (hours)")
ax.set_ylabel("Cumulative Return (%)")
ax.grid(True)
ax.legend(loc="lower left", fontsize=8.5, framealpha=0.85, facecolor="#0f1419", edgecolor="#2d3a48")
ax.text(iv_b * 0.48, 63, "Discovery (60%)\nC2 +34.7% (Sh +0.79)", color="#fde68a", fontsize=9, ha="center", fontweight="bold")
ax.text((iv_b + it_b) / 2, 63, "Val (20%)\n+3.9% (p=0.29)", color="#93c5fd", fontsize=9, ha="center", fontweight="bold")
ax.text((it_b + df_b["step"].max()) / 2, 63, "Final Test (20%)\n-15.1% (Sh -1.10)", color="#fca5a5", fontsize=9, ha="center", fontweight="bold")

# --- Panel 2: Study A (6-Month Kalshi Raw OHLCV — Fee Sensitivity of S3_GeoPhi) ---
ax = axes[0, 1]
df_a = pd.DataFrame(payload["study_a"])
x_a = np.arange(len(df_a))
i_va = int(np.searchsorted(df_a["date"].values, payload["study_a_val_date"]))
i_ha = int(np.searchsorted(df_a["date"].values, payload["study_a_hold_date"]))
ax.axvspan(i_va, i_ha, color="#3b82f6", alpha=0.10)
ax.axvspan(i_ha, len(df_a) - 1, color="#22c55e", alpha=0.10)
ax.axvline(i_va, color="#60a5fa", lw=1.2, ls="--")
ax.axvline(i_ha, color="#4ade80", lw=1.2, ls="--")
ax.axhline(0, color="#64748b", lw=0.9)
ax.plot(x_a, df_a["bh"], color="#94a3b8", lw=1.5, ls=":", label="Buy & Hold EW-11")
ax.plot(x_a, df_a["s3_0"], color="#22c55e", lw=2.2, label="S3 GeoPhi Gross (0 bp): +29% / +1.6% / +17.6%")
ax.plot(x_a, df_a["s3_2"], color="#38bdf8", lw=1.9, label="S3 Maker (2 bp/side): +19% / -1.1% / +14.3%")
ax.plot(x_a, df_a["s3_7"], color="#f59e0b", lw=2.2, label="S3 Primary (7 bp/side): -1.5% / -7.6% / +6.6%")
ax.plot(x_a, df_a["s3_14"], color="#ef4444", lw=1.7, ls="--", label="S3 Kalshi FCM (14 bp/side): -25% / -16% / -3.5%")
tick_idx = np.linspace(0, len(df_a) - 1, 6, dtype=int)
ax.set_xticks(tick_idx)
ax.set_xticklabels([df_a["date"].iloc[i][5:] for i in tick_idx])
ax.set_ylim(-48, 72)
ax.set_title("2. Kalshi 6-Month Raw OHLCV — S3 Close-Location Fee Cliff", fontsize=11.5, fontweight="bold", pad=8)
ax.set_xlabel("Date (2026 MM-DD)")
ax.set_ylabel("Cumulative Return (%)")
ax.grid(True)
ax.legend(loc="upper left", fontsize=8.0, framealpha=0.85, facecolor="#0f1419", edgecolor="#2d3a48")
ax.text(i_va * 0.5, -43, "Train (60%)", color="#cbd5e1", fontsize=8.5, ha="center", fontweight="bold")
ax.text((i_va + i_ha) / 2, -43, "Val (20%)", color="#93c5fd", fontsize=8.5, ha="center", fontweight="bold")
ax.text((i_ha + len(df_a) - 1) / 2, -43, "Hold (20%)", color="#86efac", fontsize=8.5, ha="center", fontweight="bold")

# --- Panel 3: 1,000-Draw Block Sign-Flip Null Distribution (Pooled OOS 40% of Study B) ---
ax = axes[1, 0]
nb = payload["null_bins"]
mids = [b["mid"] for b in nb]
cnts = [b["count"] for b in nb]
obs_sh = payload["obs_oos_sh"]
ax.bar(mids, cnts, width=0.22, color="#475569", edgecolor="#94a3b8", alpha=0.85, label="1,000 Random Sign-Flip Nulls (block=24)")
ax.axvline(1.42, color="#22c55e", lw=2.0, ls="--", label="95% Significance Cutoff (Sharpe +1.42)")
ax.axvline(obs_sh, color="#ef4444", lw=2.8, label=f"Observed C2 Pooled OOS (Sharpe {obs_sh:+.2f}, p=0.55)")
ax.axvline(0.52, color="#f59e0b", lw=1.8, ls=":", label="Validation Only (Sharpe +0.52, p=0.29)")
ax.set_ylim(0, 150)
ax.set_title("3. Null Test: Frozen C2 Sits Dead-Center Inside Random Noise", fontsize=11.5, fontweight="bold", pad=8)
ax.set_xlabel("Annualized Sharpe Ratio (Pooled 40% OOS = 6,728 Steps)")
ax.set_ylabel("Simulation Count (out of 1,000)")
ax.grid(True, axis="y")
ax.legend(loc="upper right", fontsize=8.3, framealpha=0.88, facecolor="#0f1419", edgecolor="#2d3a48")

# --- Panel 4: The Core Insight — Directional Signal vs Volatility Signal (MI Decomposition) ---
ax = axes[1, 1]
feats = ["Log-Range\n(rho)", "Market Range\n(mkt_rho)", "1h Return\n(r1)", "12h Diff\n(r12)", "24h Diff\n(r24)", "Close Loc\n(phi)"]
dir_mi = [0.00, 7.23, 18.50, 8.37, 3.51, 14.52]
mag_mi = [535.59, 351.27, 187.65, 169.24, 151.65, 3.94]
y_pos = np.arange(len(feats))
h_bar = 0.36
ax.barh(y_pos + h_bar / 2, mag_mi, height=h_bar, color="#3b82f6", alpha=0.85, label="Magnitude / Volatility MI: I(X ; |y1|)  [Huge, Non-Directional]")
ax.barh(y_pos - h_bar / 2, dir_mi, height=h_bar, color="#f59e0b", alpha=0.95, label="Directional / Sign MI: I(X ; 1[y1>0])  [Tiny, Sub-Friction]")
ax.set_yticks(y_pos)
ax.set_yticklabels(feats, fontsize=9.5)
ax.invert_yaxis()
for i, (dm, mm) in enumerate(zip(dir_mi, mag_mi)):
    ax.text(mm + 8, i + h_bar / 2, f"{mm:.1f}", va="center", fontsize=8.5, color="#93c5fd")
    ax.text(dm + 8, i - h_bar / 2, f"{dm:.1f}", va="center", fontsize=8.5, color="#fde68a")
ax.set_xlim(0, 620)
ax.set_title("4. Why Raw OHLCV Fools Naive Scans: Volatility vs Direction (x1e-4 nats)", fontsize=11.5, fontweight="bold", pad=8)
ax.set_xlabel("Bias-Corrected Mutual Information (x10^-4 nats, Train 60%)")
ax.grid(True, axis="x")
ax.legend(loc="lower right", fontsize=8.5, framealpha=0.85, facecolor="#0f1419", edgecolor="#2d3a48")

plt.tight_layout(rect=[0, 0.01, 1, 0.94])
for p in ("/workspace/s55/blind_ohlcv_summary.png", "/opt/cursor/artifacts/blind_ohlcv_summary.png"):
    fig.savefig(p, dpi=160)
print("Saved PNG cleanly.")