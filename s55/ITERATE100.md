# iterate100 + multi-model outside review

## What we did
- Locked a **100-variant discrete registry** before scoring (`iterate100_registry.json`).
- Factors: entry `{raw, funding_gate}` × side `{both, short_only}` × size modes × cool `{12,24,36,48}`.
- Scored all on OKX **proxy** (≠ Kalshi): outside primary, held-out confirmation.
- Asked multiple models for outside critique (available: Grok 4.7, Grok 4.6, Grok 4.5, Composer 2.5 / fast). GPT / Muse / Gemini / Sonnet **not in weekly usage**.

## Quantitative result
| Metric | Value |
| --- | ---: |
| S55 outside / heldout / DSR | +77.36 / +325.95 / 0.121 |
| Frac outside > S55 | 0.24 |
| Strict survivors | 6 |
| Best outside net | +112.85 (funding_gate × both) |
| Best survivor DSR | 0.185 (still ≪ 0.95) |
| Outside trades at top clump | 16 |

Factor mean outside: funding_gate **72** vs raw **48**; both **90** vs short_only **28**; size mostly flat.

## Multi-model consensus
| Model | Promote funding_gate? | Core take |
| --- | --- | --- |
| Grok 4.7 | **No** | One 16-trade clump; copies ≠ confirmation; lock cool=24 not c12; need post-Nov-30 sealed slice |
| Grok 4.6 | **No** | Same; size not the story; refuse c12 promotion |
| Grok 4.5 | (see reviews file) | — |
| Composer 2.5 | **No** (mechanism-only) | Require min outside N / bootstrap; don’t promote 16-trade bump |
| Composer-fast | (see reviews file) | — |

**Shared refuses:** promoting cool=12 off the +112.85 lattice; treating heldout ~400 with weak outside as success; claiming DSR 0.18 as edge.

## Decision (this branch)
- **Do not promote** funding_gate or vol_target to “better S55.”
- Keep funding_gate as the **only hypothesis** worth a *locked* follow-up on **fresh dates / Kalshi tape**, cool fixed at **24**, no size grid.
- Edge gate remains DSR ≥ 0.95 (or equivalent) on sealed data.

## Artifacts
`iterate100.py`, `iterate100.json`, `iterate100_summary.json`, `iterate100.png`, `iterate100_reviews.json`
