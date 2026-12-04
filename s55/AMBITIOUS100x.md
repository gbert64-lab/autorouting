# ambitious100x — 10,000 locked overlays

Frozen genome. OKX proxy ≠ Kalshi. Research only.

## Protocol (locked before scoring)

1. **Registry:** 10,000 discrete overlays (`entry × side × size × cool × maxhold`) in `ambitious100x_registry.json`
2. **Stage A:** cheap proxy screen all 10k on discovery `2026-09-01`→`09-30`, then full-book sim **top 500**
3. **Stage B:** confirm top 100 on heldout + outside + sealed
4. **Survivor rule:** beat S55 on **both** heldout and outside, ≥10 heldout trades
5. **Stage C:** walk-forward + fee stress + null battery (only if survivors)
6. **Stage D:** equal-weight portfolio of top-5 discovery arms (labeled contaminated)
7. **DSR** uses `n_trials = 10_000`
8. **Promote:** never from discovery; requires sealed + DSR gates (still false here)

## Result

| Gate | Outcome |
|------|---------|
| Discovery top500 beat S55 on discovery | 78% (max +742) |
| Top100 beat heldout alone | **0** |
| Top100 beat outside alone | 28 |
| Top100 beat sealed alone | 4 |
| Beat **both** heldout & outside | **0 survivors** |
| Stage C deep gates | n/a (no survivors) |
| Portfolio top5 discovery | heldout **−108**, outside +42, sealed 0 |
| Promote | **false** |

Verdict: **`FAIL_AMBITIOUS100X_NO_PROMOTE`**

## Read

Discovery looked great because it overfit a one-month slice (mostly `long_only`). Dual OOS wiped the board: nothing cleared heldout *and* outside. Best heldout among confirmed (~+188) still lost to S55 heldout (+326) and had outside ~+9 with DSR ≪ 0.95.

## Outside review (Grok 4.7)

Do not promote. Null grid, not a too-tight gate. Long_only discovery print is the overfit smell. DSR correctly harder at n=10k.
