# diagnose — null baselines + attribution

After overlay search failed. No new param search. `diagnose_registry.json` locked first.

## Question

Do frozen **S55** or **funding_gate_arm** beat locked nulls (blind long/short, funding-carry, shuffled entries, random fire) on heldout / outside / sealed?

## Verdict

**`DIAGNOSE_NO_PROMOTE`**

S55/arm **do** beat all locked nulls on heldout and clear sign-flip p95 (empirical p ≈ 0.02–0.03), but:

- Heldout DSR still **0.12 / 0.08** ≪ 0.95 (`n_trials=1000`)
- Heldout PnL is almost pure **short** (S55 short +330 vs long −4)
- **Blind short** alone makes +216 on heldout → much of the print is directional tape, not timing
- Sealed: **shuffle_s55 (+5.78) beats S55/arm (+0.22)** on extended Dec 1–2 proxy
- Top-5 trades = **53%** of S55 |PnL|; NEAR+BCH dominate

## Ranks (net $)

| Arm | Heldout | Outside | Sealed |
|-----|---------|---------|--------|
| s55 | **+326** | +75 | +0.22 |
| funding_gate_arm | +313 | **+101** | +0.22 |
| blind_short | +216 | −23 | −15 |
| shuffle_s55 | +117 | −36 | **+5.8** |
| funding_carry | +83 | −1 | −4 |
| random_fire | −106 | −78 | −11 |
| blind_long | −169 | −4 | −15 |

## Read

Useful: genome is not random garbage on heldout/outside vs these nulls.  
Not enough: DSR gate fails; sealed loses to shuffle; concentration + short-beta smell. Still no promote. PROXY ≠ Kalshi.

## Outside review (Grok 4.7)

**Not promote.** Heldout win sits in a short-friendly tape (blind_short +216). Biggest red flag: sealed shuffle beats both books; NEAR+BCH + top-5 concentration. Next honest step: longer pre-registered sealed window and residual vs blind_short / two-name short with DSR ≥ 0.95.
