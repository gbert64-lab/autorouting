# explore_mix — coins + papers + indicators + hybrids

Creative pack (56 locked variants). Coin universes from **train only**. Rank train → confirm heldout/outside/sealed. `n_trials=56`.

## Ideas tried

| Family | Sources |
|--------|---------|
| coin_limit | S55 / funding_gate on majors, train-top3/5, liq5, BTC+ETH |
| paper_carry / xs_carry | Funding-rate cross-section (long low FR / short high FR); single-name carry & funding-z fade |
| indicator | mom/fade24, channel≈RSI (F24), vol-z≈Bollinger (F25), Donchian-ish (F20), premium fade |
| hybrid | genome∨carry, genome∧RSI/volz, fg∨XS, vol-target size, maxhold48 time-stop |

## Result

**`EXPLORE_MIX_NO_PROMOTE`**

| Pick | ID | Heldout | Outside | Sealed | Note |
|------|-----|---------|---------|--------|------|
| Dual-OOS survivor (1) | **fg_majors** | **+342** | **+80** | +11.6 | DSR **0.75**≪0.95; sealed trades **4**; outside trades 6 |
| Train champ | genome_OR_carry | +83 | −1 | −4 | Overfit train (+430) |
| Heldout champ | genome_maxhold48 | **+506** | +34 | +0.2 | Fails outside vs S55 (+75) |
| Outside champ | fg_all | +313 | **+101** | +0.2 | Classic arm; sealed flat |
| Sealed champ | genome_AND_volz | +344 | +11 | **+22** | 1 sealed trade; fails outside |

Family mean heldout: bench 319 > hybrid 205 > coin_limit 134 ≫ indicators ~5 > **XS carry −80**.

Train-selected top coins were **HYPE/UNI/XRP** (not heldout’s NEAR/BCH) — coin cherry-picks from OOS would have been leaky and wrong.

## Outside review (Grok 4.7)

**EXPLORE_MIX_NO_PROMOTE holds.** `fg_majors` is a thin lead (DSR 0.75, 6 outside / 4 sealed trades) and a train loser (−43) so train-ranking would not have picked it. Indicators ~flat; XS carry mean −80. Next: freeze pack or one pre-registered arm with cumulative-trial DSR and ≥10 sealed trades.

## Verdict

Majors-only funding_gate is the only dual-OOS beater of S55, with a nicer sealed print, but **DSR and trade-count gates still fail**. Paper XS carry and most classic indicators did not help on this proxy. No promote. PROXY ≠ Kalshi.
