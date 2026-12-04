# Real Venue Forensic Audit & Actionable Playbook

Input analyzed: `top10-last-24h-20261120_6cc5.csv` (`2026-11-19T02:53Z` → `2026-11-20T04:59Z`, 10 markets, 14,400 1-minute rows, `$306.5M` 24h volume).
Tooling: `s55/real_venue_audit.py` + `s55/test_real_venue_audit.py` (reusable on any future multi-day CSV drop).

---

## 1. What Your Real Data Changed Immediately (vs. Our OKX Proxy Assumptions)

1. **Exact scaled mini-contracts (`$1`–`$10` per contract):**
   - `ETH` = `0.001 ETH` (`$1.78`), `SILVER` = `0.1 oz XAG` (`$4.46`), `SOL` = `0.1 SOL` (`$7.37`), `SUI` = `10 SUI` (`$7.16`), `BCH/AAVE/ZEC` = `0.01 coin`, `LINK/NEAR/XRP` = `1 coin`.
   - Integer `q = int(round(tgt / mid))` in legacy `sim.py` was **NOT** why BTC/ETH broke — our unscaled OKX spot prices were. Rescaling legacy `sim.py` unlocked BTC/ETH (`78 → 121` trades), though `sim.py`'s `$4,800`-on-`$500` alphabetical first-coin monopoly still remains a real bug.
2. **Two extreme liquidity tiers (+ `SILVER` is #2):**
   - **Tier 1 (97.7% of volume, 96%–99% of 1m bars trade):** `ETH` (`$214.1M`, 70%), `SILVER` (`$49.8M`, 16%, `0.00` correlation to ETH), `SOL` (`$28.6M`, 9%), `XRP` (`$6.3M`, 2%).
   - **Tier 2 (2.5% of volume, only 10%–33% of 1m bars trade):** `ZEC` (`$3.6M`), `NEAR` (`$2.2M`), `LINK` (`$0.63M`), `BCH` (`$0.60M`), `SUI` (`$0.53M`), `AAVE` (`$0.22M`).
3. **Our proxy OI (`F12`) had the WRONG SIGN:**
   - Real 58m OI changes correlated **`-0.30` (ETH), `-0.24` (SOL), `-0.19` (NEAR)** with our old rolling-volume proxy OI. S55's `exit_rule` uses `F12` four times — so every proxy test distorted S55's real exit logic.
4. **Pure local orderbook vacuum wicks (where global OKX barely moved):**
   - **`SILVER` during normal hours vs. OKX `XAG-USDT-SWAP`:**
     - `17:05Z`: local `-306 bp` low while OKX range was `13.5 bp` (`$146k` bar vol)
     - `21:32Z`: local `+452 bp` high while OKX range was `16.2 bp` (`$125k` bar vol)
     - `21:33Z`: local `-248 bp` low (`$50k` bar vol)
     - `01:42Z`: local `-137 bp` low (`$164k` bar vol)
     - `22:35Z–22:47Z` (CME daily maintenance break): `SILVER` sat `-40 bp` below OKX for 12 straight minutes before snapping back `+35 bp`.
   - **Post-halt reopen (`10:01Z` after `08:01Z–10:01Z` gap):** while OKX moved `10–15 bp`, local prints hit `ETH +643 bp`, `NEAR -2,064 bp`, `SOL +301 / -135 bp`, snapping back inside the same minute.

---

## 2. Strictly Causal Backtest Results on This 24h Tape (Zero Intra-Minute Lookahead)

### A. Start-of-Minute (`o_o`) CEX-Anchored Passive Wick-Catcher Ladder
Quotes placed at minute start using ONLY OKX `open` (`o_o`) + lagged rolling basis (`$500` max clip, capped at 10% of bar volume, exit at next strictly subsequent traded bar close):

| Tier | Scope | Fills | Gross Next-Bar | Hit | Net @ 16 bp RT | Net @ 24 bp RT | Coins |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `±40 bp` | All | 126 | +0.6 bp | 49% | -$75.36 | -$113.61 | Picked off by normal 1m moves |
| `±75 bp` | All | 23 | +34.2 bp | 74% | +$13.67 | +$5.93 | SILVER, ZEC, NEAR, SOL, ETH, XRP |
| `±100 bp` | All | 11 | **+60.3 bp** | **82%** | **+$18.66** | **+$14.82** | SILVER, NEAR, SOL, ZEC, ETH |
| `±100 bp` | Ex-reopen | 7 | +38.2 bp | 71% | +$7.75 | +$4.95 | SILVER, ZEC, NEAR |
| `±150 bp` | All | 6 | **+141.4 bp** | **100%** | **+$31.46** | **+$29.44** | SILVER, ETH, NEAR, SOL |
| `±150 bp` | Ex-reopen | 3 | +134.5 bp | 100% | +$17.78 | +$16.58 | SILVER |

### B. Tight Fair-Value Market Making (`hs = 12 bp`, 9 crypto coins)
- **Sub-second live CEX sync (`o_c`):** `395` fills, **`+$27.75` @ 0 bp**, **`+$16.87` @ 2 bp maker**, `+$6.00` @ 4 bp (7/9 coins profitable).
- **60-second stale CEX (`o_o`):** `1,277` fills, **`-$254` @ 0 bp**, **`-$301` @ 2 bp** (destroyed by pickoffs).
- **Takeaway:** Tight MM requires sub-second CEX cancel/replace + maker fee `≤ 2 bp`; wide vacuum-catching (`±100–150 bp`) works even at slower latency because normal 1m CEX moves rarely cross `100 bp`.

---

## 3. Honest Execution Traps (Outside Audit — Grok 4.7)

Do **not** fund live capital from a 1-day OHLC CSV alone:
1. **Print ≠ L2 queue fill:** A 1-minute `low` can be a single lot, a liquidation/auction print, or a busted trade. OHLC cannot prove `$500` of queue-clear fillability.
2. **Reopen & CME-break rules:** Post-halt `10:01Z` and CME `22:00–23:00Z` mechanics differ from continuous trading (resting orders may be wiped on halts!).
3. **1-day sample (`n = 6–11`):** Enough to discover a physical venue mechanism; NOT enough to estimate Sharpe or tail risk.

---

## 4. Concrete Action Plan (Ranked by Real Edge on THIS Venue)

1. **Test Play 1 first — Wide CEX-Anchored Passive Vacuum Ladder (`±100 / ±150 bp` on `SILVER, ETH, SOL, XRP, NEAR, ZEC`):**
   - Pull **7–30 days of real venue trade ticks + L2 orderbook snapshots** (price, size, side, bust/auction flags) aligned against OKX/Hyperliquid BBO timestamped *strictly before* each print.
   - Verify whether those `SILVER` (`-306 / +452 / -248 / -137 bp`) and reopen sweeps are real fillable continuous-book sweeps (not busted/index ticks) and whether resting maker orders survive or re-post cleanly after halts.
2. **If maker fees ≤ 2 bp AND sub-second cancel/replace is feasible — Test Play 2 (Tight CEX-Anchored MM on `NEAR, LINK, SOL, XRP, ETH`):**
   - Never run tight MM without sub-second CEX sync (`-$301/day` pickoff loss if 60s stale).
3. **If staying with S55 / 58-minute Everline AST (Play 3):**
   - Stop testing on OKX fake-OI proxies immediately. Re-run S55 on **30–180 days of real venue OHLCV + real OI (`F12`) + real funding + `SILVER`**, restrict taker swings to **Tier-1 liquid markets (`ETH, SILVER, SOL, XRP` = 97.7% of volume)**, and fix `sim.py`'s `$4,800`-on-`$500` single-coin monopoly.
   - Run `python3 s55/real_venue_audit.py <new_multiday_csv>` on every new real data export.
