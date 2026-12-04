# xpr-13626 (Everline S55): independent rebuild and score
Written Nov 30 2026 (MST). Offline only. Engine re-implemented on the box from the text definitions in Muse msg 1a2303dfe8204655 (untrusted); no Muse code was run. Data: /workspace/perps/parquet candles_c1 + funding. No c2, no orders, no keys.
Files: engine.py sim.py run.py tests.py extra.py sens.py charts.py; tests.json extra.json sens.json; trades_*.csv daily_*.csv.

**Update 2026-12-02:** Anti-overfit protocol added (`protocol.json`, `stats.py`, `robust.py`, `REVIEW.md`). Genome left frozen. Raw tables below are historical rebuild numbers — **not** a license to claim edge. Gate with `python robust.py`.

## Reproduction
- Per-market held-out Oct 1-Nov 19, 12 bp: mine +$15,736.64 / 130 positions (Muse: +$12,722.63 / 130). Count matches exactly; $ is 24% higher.
  Halves: A mine +$5,034.14/70 vs +$3,368.14; B mine +$9,630.06/68 vs +$10,503.93. Fees mine $1,406.56 vs $1,887.68; funding mine +$529.49 vs +$392.65; liquidations mine 0 vs 1.
- Book form Jun 3-Nov 19, 12 bp: mine $500 -> $1,062.00, 149 positions, 298 fills (Muse: $792.76, 45 positions, 308 fills). Fill count is close; their 45 "closed positions" does not fit 308 fills.
- The book form is path-chaotic: NaN-ignoring min/max -> $626.08; grains 56/57/59/60 -> $1,224.52 / $772.96 / $585.41 / $631.10; 4 bp fees -> lower end equity than 12 bp over Jun 3-Nov 30 ($634.63 vs $1,264.78).

## Key windows (book form = fresh $500; per-market = $4,800 per position, 19 markets)
| Window | Book 12bp | Book 4bp | Blind short book 12bp | Per-mkt 12bp (t daily) | Blind short per-mkt 12bp |
|---|---|---|---|---|---|
| Train Jun 8-Sep 30 | +0.60 | +102.73 | -219.28 | +12,268.52 (1.25) | -52,397.79 |
| Out-of-selection Aug 7-Sep 30 | - | - | - | +3,259.91 (0.35) | - |
| Held-out Oct 1-Nov 19 | +158.47 | +171.56 | +103.16 | +15,736.64 (1.66) | +37,594.22 |
| Outside Nov 20-30 | +67.02 | +70.69 | +31.02 | +2,494.48 (1.17) | +1,835.33 |
| Full Jun 3-Nov 30 | +764.78 (t 2.33) | +134.63 (t 0.38) | -125.53 | +31,369.86 (2.34) | -16,943.81 |
Side split per-market: train long +15,721.60 / short -3,453.08; held-out long -6,805.95 / short +22,542.59; outside long +2,497.74 / short -3.26.
Grain neighbors, outside Nov 20-30 per-market: 56 +3,702.22; 57 +1,451.54; 58 +2,494.48; 59 -1,184.21; 60 -923.18.
Live pilot evidence (box copies of c2 logs only): stage_everline_pilot{,_s6,_s9,_s10,_s20,_s26,_s34,_s37,_s49} dirs with cap59 backups (Nov 23 ~1:25-1:30 PM MST) and bo-everline-fleet-markwatch / pilot monitor services (to Nov 25 capture). No S55 / xpr-13626 found on the box.
