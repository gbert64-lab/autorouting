# s55_vol_target — details

## Idea
Keep frozen S55 entry/exit exactly. Only change position size using realized vol feature F9
(engine: 72-bar return vol, feature index 9).

## Size rule (locked, not grid-searched)
```
sz = clip(1.5 / max(F9, 1e-3), 0.5, 3.0)
```
NaN/inf → 0 (no trade size).

## Code
`challengers.py` → `_rule_s55_vol_target`: base signals from `genome.json`; replace size only.

## Shared sim
fee 12 bp (stress 20), maxhold 168, cool 24, notional 1600, book start $500.
Data: OKX USDT-SWAP **proxy** → `KX*PERP` (not Kalshi).

## Proxy results vs `s55_frozen`
| Window / metric | s55_vol_target | s55_frozen |
| --- | ---: | ---: |
| Held-out net | **+331.19** | +325.95 |
| Outside net | +77.36 | +77.36 (tie) |
| Held-out DSR | 0.141 | 0.121 |
| fee20 held-out net | +335.51 | +337.56 |
| Held-out t | 2.10 | 2.01 |
| Trades | 64 | 63 |
| WF nets | 0.0, **-112.65**, 74.63 | (same frac 0.33) |

## Honest status
Narrow formal win on proxy held-out (~+$5). Not a new signal. DSR ≪ 0.95 → **no proven edge**.
Worst walk-forward fold (−112.65) is a caution.
