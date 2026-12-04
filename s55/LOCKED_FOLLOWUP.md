# Locked follow-up (post multi-model consensus)

## Lock (frozen before scoring)
- **Arm:** `funding_gate × both × cool=24 × fixed size 3`
- **Benchmark:** frozen S55 (`raw × both × cool=24 × size 3`)
- **Sealed window:** `2026-12-01` → data end (`2026-12-02` on this run)
- **Pass:** sealed_net > S55 **and** sealed_trades ≥ 10 **and** sealed_dsr ≥ S55 **and** grain_sign_agreement ≥ 0.8

## Result: `FAIL_LOCKED_FOLLOWUP_NO_PROMOTE`

| Window | Arm net | S55 net | Arm trades | Notes |
| --- | ---: | ---: | ---: | --- |
| Held-out (ref) | 313.03 | **325.95** | 51 | Arm worse; DSR 0.077 vs 0.121 |
| Outside (ref) | **101.38** | 74.82 | 16 | Arm better $; DSR still tiny |
| **Sealed** | 3.56 | 3.56 | **9** | Tie; **<10 trades**; DSR n/a |

Grain stress on sealed (56–60): agreement **1.0** (all positive); arm ≈ S55 or slightly higher.

### Why fail
1. Sealed net **not greater** than S55 (tie at +3.56).  
2. Sealed trades **9 < 10**.  
3. Sealed DSR undefined / not ≥ S55.  

Low power (~2 calendar days) — fail ≠ permanent death of the hypothesis, but **no promote**.

## Next lock (still no heldout retune)
Keep this **exact** arm. Only extend sealed calendar time on the same proxy (or Kalshi tape) until trades ≥ 10, then rescore the same four gates. No cool/size/entry search.
