# Bake-off: beat frozen S55?

**Data:** OKX USDT-SWAP proxy → `KX*PERP` (not Kalshi Everline tape). Synthetic ±0.5 bp spread. Research only.

**Rule (locked in `challengers.json`):** beat S55 on held-out book net **and** DSR ≥ S55 **and** fee20 net > 0.

## Result

| System | Held-out net | Outside net | Held-out DSR | fee20 net | Beats S55? |
| --- | ---: | ---: | ---: | ---: | --- |
| s55_frozen | 325.95 | 77.36 | 0.121 | 337.56 | benchmark |
| s55_min | 325.95 | 77.36 | 0.121 | 337.56 | no (tied) |
| **s55_vol_target** | **331.19** | 77.36 | **0.141** | 335.51 | **yes (narrow)** |
| s55_funding_gate | 313.03 | **112.85** | 0.077 | 297.53 | no |
| blind_short | 181.26 | 9.97 | 0.021 | 132.84 | no |
| range_fade | 86.89 | 9.64 | 0.013 | 60.31 | no |
| premium_fade | 22.14 | -23.25 | ~0 | -30.07 | no |
| funding_fade | 16.32 | 31.92 | ~0 | -0.52 | no |
| mom_cont | -17.34 | -31.32 | ~0 | -78.29 | no |

## Honest read

1. **Simple alternative systems did not beat S55** on held-out $. Momentum/funding/premium fades lost.
2. **`s55_vol_target`** (same entries/exits, vol-scaled size) wins the formal rule by **~$5** on proxy held-out. That is noise-scale, not a new mechanism. Outside window is **identical** to S55.
3. **`s55_funding_gate`** is more interesting on the **outside** window (+112 vs +77) but loses held-out, so it fails the locked win rule.
4. **Nobody has an edge** under Deflated Sharpe (S55 DSR ≈ 0.12 ≪ 0.95 gate). Beating S55’s backtest path ≠ proven forward EV.

## Round 3 (outside-primary, no new thresholds)

Win rule: outside > S55 **and** WF median ≥ S55 **and** held-out ≥ 90% of S55 **and** DSR ≥ S55 **and** fee20 > 0.

| System | Outside | Held-out | DSR | WF worst | Beats R3? |
| --- | ---: | ---: | ---: | ---: | --- |
| s55_frozen | 77.36 | 325.95 | 0.121 | (see json) | benchmark |
| s55_vol_target | 77.36 | 331.19 | 0.141 | -112.65 | no (outside tie) |
| s55_vol_f8 | 77.36 | 331.19 | ~same | ~same | no |
| s55_funding_gate | **112.85** | 313.03 | 0.077 | — | no (DSR fail) |
| s55_vol_funding | **112.85** | 312.99 | < S55 | — | no (DSR fail) |
| short-only variants | 22.93 | 251.74 | — | — | no |

**Verdict: `NO_ROUND3_WINNER`.** Funding gate looks better outside but fails Deflated Sharpe vs S55 — we do **not** promote it. Vol-target remains a tiny held-out bump without outside improvement.

## Reproduce

```bash
python fetch_proxy_data.py   # OKX public → /workspace/perps/parquet
python bakeoff.py            # round 1/2
python bakeoff_round3.py     # outside-primary overlays
```
