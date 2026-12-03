# C2 and live S55: three locked rounds, no promotion

Frozen books stand. Nothing in these rounds cleared a pre-registered confirmation window and then the Oct 1–Dec 2 out-of-sample window.

Fees are the FCM Tier-0 override: 12.0 / 2.0 bp crypto and equities, 0.72 / 0.12 bp metals and indices. Engine is `run_champ_slots`. C2 is the frozen six-config blend (weights 10, 9, 6, 2, 2, 1 over 30), taker and maker separately. Live S55 is the 15% stop, taker, no profit-lock, no vol-scale, no bandit book. Genome `xpr-13626` was not edited.

Gates, fixed before each round:

- FIT: 2026-06-08 through 2026-08-31. Return must be at least the frozen book's.
- VAL: 2026-09-01 through 2026-09-30. Return at least 1 percentage point better, Sharpe at least as high, drawdown at most 1 percentage point worse.
- OOS: 2026-10-01 through 2026-12-02. Same tests, and only for the single nominee. A better OOS path cannot replace a variant that missed FIT or VAL.

## What the train trades already showed

On Jun 8–Sep 30, live S55 made +$2,891. Longs made +$3,025. Shorts made −$134 after $285 of taker fees on +$144 of gross. Nine stops lost $3,982, and eight of those nine were still down 24 to 168 hours later, so the stop was the right exit. Turning the stop off dropped the book to +$475 with a 22% drawdown. Funding cash was about $5. Maker entries saved about $150 of fees and about $70 of equity.

That rules out a funding-carry add-on. Schmeling, Schrimpf and Todorov, and the 2025 write-up in arXiv:2510.14435, find the classic perp carry Sharpe collapsed after 2024 and was negative in 2025. On this Kalshi sample the funding cash is already ~0, which matches that paper. There is nothing left to harvest.

## Round 1 — exits and stops

Papers: Ayuso (patient vs active funding spreads), Leung and Zhang 2019 (profit target plus trail; tight trails realize their own giveback), Fan, Qiao and Zhang, Journal of Futures Markets 2024 (vol-scaled stops help commodity factors; tight stops do not survive costs).

| Book | Frozen FIT / VAL / OOS return | Best looking variant | Why it died |
|---|---|---|---|
| S55 | +25.4% / +2.3% / +51.8% | Vol stop k=2, 4% floor. FIT +28.2%, VAL +15.9%, OOS +74.7% | September drawdown 9.61% vs 5.78% |
| C2 taker | +39.3% / +10.4% / +56.3% | None within 1pp of VAL | Vol stop k=2 raised FIT and lost September and OOS |
| C2 maker | +42.5% / +7.9% / +59.5% | None | Same pattern |

Deleting the genome exit (the "trade less" reading of Ayuso) cut FIT and September on all three books. A 10% scale-out raised some OOS numbers and lost September. Those OOS numbers are not a result.

## Round 2 — raise the stop floor, and slow the entry

The 4% floor was the suspect for the September drawdown. Floors of 10% and 12%, a widen-only stop, and a rule that the genome signal must persist 2 or 3 hours were locked next.

S55 with a 10% floor, k=2: FIT +29.1% (better), September +8.3% with Sharpe 2.50 (better) and drawdown 7.03% vs 5.78%. The gate allows +1 percentage point of drawdown, up to 6.78%. It missed by 0.25 percentage point. OOS would have been +83.5% vs +51.8% with a smaller drawdown. The gate was not relaxed after seeing that. A 12% floor missed the drawdown gate by more. Widen-only did nothing to S55, so the entire vol-stop effect is a tighter stop than 15%, which is the part September would not confirm.

Persistence of 2 or 3 hours cut FIT to single digits or negative and lost 8–17% in September. The fast genome signal is the edge. Slowing it down is not the Ayuso patient book; it deletes the entries that pay for the hold.

C2 taker and C2 maker lost September return on every floor and on both persistence filters.

## Round 3 — rank key

The engine keeps four names, ordered by `abs(fr24)`. The genome also emits a size in [0, 3] (mean 2.54). Fan, Qiao and Zhang say high-conviction weights are where stops help. Ranking by genome size, and by `abs(fr24) * (1 + size)`, was the test.

`abs(fr24) * (1 + size)` reproduced the frozen equity to the cent on all three books. With four slots, the rank key is rarely the binding constraint. Ranking by size alone made S55's FIT worse (+20.2% vs +25.4%), so it was ineligible even though September and OOS looked better. C2's FIT was a hair worse and September was worse.

## Stopping point

No nominee left FIT and September together, so there was no OOS promotion. The frozen live S55 book and both C2 blends are the books. The chart `c2_s55_iterate.png` shows the rejected 10% vol-stop against the frozen paths. The grey band is the September window that blocked it.

Numbers are in `c2_s55_iterate.json`, `c2_s55_iterate2.json`, and `c2_s55_iterate3.json`. Overlay switches on `ChampConfig` default to off, and a full-sample S55 train run still ends at $12,891.28.
