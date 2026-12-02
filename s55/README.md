# S55 (Everline genome xpr-13626)

Research-only rebuild of perps genome **xpr-13626**. Nothing here trades, places orders, or holds keys.

## Verdict

**Not a proven edge.** Treat holdout PnL as anecdotal. Use the pre-registered protocol; if `robust.py` says `FAIL_NO_EDGE_CLAIM`, do not “fix” the genome to clear the gates.

See `REVIEW.md` and `protocol.json`.

## Files

| File | Role |
| --- | --- |
| `genome.json` | Frozen genome under test (**do not retune**) |
| `genome_min.json` | Algebraic simplification of `entry_long` only |
| `protocol.json` | Pre-registered windows, N trials, pass gates |
| `stats.py` / `test_stats.py` | Deflated Sharpe, PSR, bootstrap, complexity |
| `robust.py` | Gate runner → `robust.json` (needs `prep.pkl`) |
| `engine.py` `sim.py` `run.py` `repro.py` `tests.py` `sens.py` `extra.py` `charts.py` | Simulator / reproduction |
| `baseline.py` / `baseline.json` | Blind long/short baseline (not the genome) |
| `vs_baseline.png` | Genome vs blind-short chart from the Nov 30 rebuild |
| `NOTES.md` `REPORT.md` `REVIEW.md` | Build notes, scores, anti-overfit review |

`prep.pkl` and most chart/CSV artifacts are not shipped; rebuild with `python run.py` when parquet candles/funding are available.

## Anti-overfit rules

1. Freeze the genome. Do not edit it to improve held-out metrics.  
2. Declare `n_trials` and windows in `protocol.json` before iterating.  
3. Prefer Deflated Sharpe + fee/grain stress + walk-forward over raw t-stats.  
4. Full-sample (train+holdout) performance is **not** evidence.  
5. Matching Muse’s dollar PnL is engine forensics, not alpha validation.

## Quick checks (no market data)

```bash
python -m unittest test_stats.py
```

## Full robust suite / bake-off (needs market parquet)

```bash
python fetch_proxy_data.py   # OKX public proxy → /workspace/perps/parquet
python run.py                # or bakeoff.py builds prep itself
python robust.py
python bakeoff.py            # challengers vs frozen S55 → bakeoff.json / bakeoff.png
```

See `BAKEOFF.md`. Proxy ≠ Kalshi tape.
