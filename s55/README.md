# S55 (Everline genome xpr-13626)

S55 is a perps trading strategy: the Everline genome xpr-13626, rebuilt and tested on Nov 30, 2026.
Research only. Nothing in this folder trades or places orders, and there are no keys.

Files
- genome.json: the genome (parameters)
- baseline.py / baseline.json: baseline strategy and its results
- engine.py, sim.py, run.py, repro.py: simulator and reproduction scripts
- NOTES.md, REPORT.md: how it was built and what it did
- vs_baseline.png: chart vs. baseline

Key results (at $500, 12 bp): Nov 2026 holdout +$3.38/day (worst day -$39.30, t 1.19); blind short +$3.04.
Later work found the genome is not a proven edge (deflated Sharpe 0.025). Data pickles (prep.pkl) are not included; they are rebuildable.
