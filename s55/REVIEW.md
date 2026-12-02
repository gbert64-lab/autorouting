# S55 review — anti-overfit verdict

Date: 2026-12-02 (America/Phoenix). Research only. Genome left **frozen**.

## Verdict

**Do not trade this. Do not claim edge.** Prior note (deflated Sharpe ≈ 0.025) already said so; this pack now *enforces* that conclusion with a pre-registered protocol.

Holdout book PnL and raw t-stats are easy to over-read. The search that produced `xpr-13626` is a multiple-testing machine. After declaring a conservative `n_trials=1000`, a held-out t≈1.2 is nowhere near a Deflated Sharpe gate of 0.95.

## Overfit smells in the artifact

1. **Baroque `entry_long` that collapses to one compare.**  
   `And[F13>C23, Or[..., F13>C23, ...]] ≡ F13>C23`. Extra AST mass without extra logic is classic genetic-search debris, not structure.
2. **Path chaos.** Grain 56–60 and NaN min/max mode swing book equity by hundreds of dollars. Fragile rules overfit microstructure of one bar fold.
3. **Fee paradox.** Lower fees can *hurt* full-sample equity in the rebuild — a red flag for path dependence / sizing quirks, not a robust edge.
4. **Side flip across windows.** Train edge is long; held-out edge is short. That is regime fitting, not a stable mechanism.
5. **Baseline context.** Blind short was strong Oct–Nov on this coin set. Beating a directional tide on a short window is weak evidence.

## What we changed (without fitting)

| Change | Why |
| --- | --- |
| `protocol.json` | Pre-register windows, fees, grains, N trials, and pass gates *before* iterating |
| `stats.py` | PSR, Deflated Sharpe, block bootstrap, embargoed walk-forward plan, AST complexity |
| `genome_min.json` | Algebraic simplification of `entry_long` only — not tuned |
| `robust.py` | Runs gates when `prep.pkl` exists; writes `robust.json`; FAIL ⇒ no edge claim |
| `test_stats.py` | Unit tests with no market data |
| Lazy `sim.load_prep` | Import stats/tools without requiring pickle at import time |
| Docs | README/REPORT state FAIL-by-default; forbid retuning to metrics |

## Explicitly not done

- No edits to `genome.json` parameters to raise PnL / t / DSR  
- No window or fee cherry-pick  
- No “fix” of Muse dollar mismatch by bending the engine  

## How to score on a box with data

```bash
python run.py          # builds prep.pkl from parquet
python -m unittest test_stats.py
python robust.py       # must print verdict FAIL_NO_EDGE_CLAIM unless gates truly pass
```

Only a **PASS** on the pre-registered gates, on fresh data after this protocol was locked, would reopen the discussion — and even then, prefer a new genome with a simpler hypothesis, not more AST.
