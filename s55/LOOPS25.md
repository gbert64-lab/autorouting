# 25 locked robustness loops

Frozen arm: `funding_gate × both × cool=24 × size 3` vs frozen S55 (raw × both × cool=24 × size 3).

No new entry/cool/size search. Registry: `loops25_registry.json`. Runner: `loops25.py`. Results: `loops25.json`, `loops25.png`.

## Result

| Metric | Value |
|--------|-------|
| Arm win rate | **13 / 25 (52%)** |
| Calendar windows L01–L13 | 4 / 13 (31%) |
| Fee stress L14–L20 | 5 / 7 (71%) |
| Coin splits L21–L24 | 3 / 4 (75%) |
| Null L25 real > null p95 | **false** (arm +101.4 vs null p95 +163.4) |
| Promote | **false** |

## Notes

- L01–L05: zero trades both sides (proxy coverage / no signals in those early slices) → counted as non-wins (ties).
- Fee and coin wins concentrate on the same late windows already known to favor the arm outside; not independent sealed evidence.
- Sealed follow-up remains FAIL; DSR gate unmet. These loops do not unlock promotion.

## Outside review (Grok 4.7)

**Do not promote.** Fee/coin positives sit on overlapping late windows; calendar is 4/13 with a large L06 loss; null p95 not cleared. Mind-change only with a pre-registered sealed win, enough trades, DSR ≥ 0.95, and real above null p95.

## Verdict

`FAIL_LOOPS25_NO_PROMOTE` — coin-toss overall win rate, weak on independent calendar slices, null not cleared.
