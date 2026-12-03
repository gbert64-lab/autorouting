# 100% Real Kalshi Production Perps Results (Tier-0 Separate Account)

Data: `73,615` real Kalshi 1h candles (`2026-06-03` → `2026-12-03`) + `8,786` real funding settlements fetched politely (read-only, zero keys) via `s55/fetch_kalshi_real.py` into `/workspace/perps/kalshi_real/`.
Runner: `s55/kalshi_real_lab.py` → `s55/kalshi_real_results.json`, `s55/kalshi_real_lab.png`.

---

## 1. Separate-Account Implications

Because your other trader is on a **separate Kalshi account**:
- Margin, positions, liquidations, and cancels are **already isolated** (no subaccount collision).
- **No shared 30-day volume tier:** this perps account starts at **Tier 0** (`4.0 bp` taker / `2.0 bp` maker on Crypto; `0.6×` on Metals/Indices per Oct 29, 2026 CFTC filing `rules10152633992.pdf` — confirm live via `/margin/account/fee_tiers`).
- **Wash-trade hygiene:** avoid crossing orders between two commonly controlled accounts on the same ticker.

---

## 2. Why Real Kalshi Data Flipped Our OKX/Hyperliquid S55 Verdict

Testing frozen `genome.json` on **100% real Kalshi data** exposed why our OKX/Hyperliquid proxy broke S55:
1. **Zero-base-rate funding:** OKX and Hyperliquid enforce a `+0.01%/8h` base interest floor, causing S55's `entry_short` to fire on **`45.9%`** of bars (`Beta = -0.84`). Kalshi has **no base interest floor** (`funding_deadband = 2e-5`, median `0.0000`), so `entry_short` drops to **`15.0%`** — firing selectively on genuinely crowded longs.
2. **Real Kalshi Open Interest (`F12`):** Real OI had `-0.30` correlation to our fake OKX rolling-volume proxy; on real Kalshi data, `exit_rule` closed 59 trades for `+$6,203`.
3. **Real 6-slot fair allocation (`sim_v2`) vs. legacy `sim.py`:** Replacing `sim.py`'s `$4,800`-on-`$500` single-coin alphabetical monopoly with fair 6-slot budgeting (zero edits to `genome.json`) lifted performance cleanly across both regimes.

---

## 3. Sanitized Real-Kalshi Results (Empty-Book `>200 bp` Glitches Masked; Real Half-Spread + Tier-0 Fees)

| Strategy | Effective Cost/Side | Train (`Jun 8–Sep 30`) | Trn Sh | Trn DD | Trn α-t | OOS (`Oct 1–Dec 2`, 63d) | OOS Sh | OOS DD | OOS Beta | Full 6mo | Full Sh |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `K0_s55_real_8bp` (frozen S55, 19 coins, 6 slots) | `8 bp` (`4bp` tkr + `4bp` ½-sp) | **+42.9%** | 3.52 | 10.8% | +2.78 | **+47.3%** | 5.30 | 6.2% | -0.54 | **+103.5%** | 3.93 |
| `K1_s55_tier1_6bp` (frozen S55, top-6 liquid only) | `6 bp` | +8.2% | 0.98 | 21.6% | +2.08 | **+30.9%** | 4.95 | 5.8% | -0.43 | +44.0% | 2.55 |
| `K2_xs_ema7_2bp_mkr` (dollar-neutral carry+mom) | `2 bp` maker | +13.1% | 3.22 | 4.1% | +1.28 | -1.6% | -0.84 | 5.5% | +0.08 | +11.1% | 1.86 |
| `K4_cta_multi_6bp` (Crypto+Metals+Indices CTA) | `6 bp` | -0.5% | -0.12 | 5.3% | -1.46 | +6.0% | 0.96 | 10.7% | -0.39 | +5.4% | 0.52 |
| `K5_blend_s55_xs` (50% `K0` + 50% `K2` NAV) | blended | **+28.0%** | **4.33** | **6.2%** | **+2.95** | **+22.8%** | **5.22** | **3.7%** | **-0.28** | +57.3% | **4.33** |
| `BM_kalshi_ew_long` | `8 bp` | +56.3% | 3.47 | 8.6% | +0.79 | -36.8% | -4.26 | 41.4% | +0.99 | -2.1% | 0.17 |
| `BM_kalshi_ew_short` | `8 bp` | -39.7% | -3.41 | 43.3% | -0.58 | +47.8% | 4.12 | 8.0% | -1.01 | -8.7% | -0.12 |
| `BM_kalshi_btc` | `4.5 bp` | +29.3% | 2.33 | 11.9% | -0.55 | -32.2% | -5.88 | 33.4% | +0.54 | -10.9% | -0.43 |

- **`K0` trade-level hygiene (before sanitizing glitches, at `8 bp/side`):** 167 trades, `69.5%` hit, `+$4,766` longs (49) & `+$4,607` shorts (118), 16/19 coins positive, clean `0.4–17.3 bp` spreads on all top trades, positive in 6/7 months (`Sep -0.7%` during a `+34.7%` alt rally), and `+85.7%` even at harsh `16 bp/side` stress.
- **83-day Real Kalshi vs. OKX local vacuums (`Sep 11 – Dec 2`):** `KXSILVERPERP` had `10` hours `≥150 bp` beyond OKX 1h (`100%` reversion at next 1h close), with multi-date `/margin/trades` confirming real `is_block_trade = False` fills on Nov 19 (`$25k–$37k`), Nov 27 (`$4,970`), and Sep 17 (`$18.66`) — real, but sparser/smaller over 3 months than the 1-day Nov 19 burst implied.

---

## 4. Skeptical Outside Audit (Grok 4.7) — Why This Is a Pilot, Not Full Scale Yet

- **Verdict:** Funding-floor bug is real, so S55 is rehabilitated for a **pre-registered micro/paper pilot**, **NOT** proven live scale edge yet.
- **Three sharp remaining risks:**
  1. `DSR(N=1000)` on a 63-day OOS window is still `~0.11` (63 days has wide Sharpe SE); `Jun–Sep` was Everline's original train window.
  2. Extra return in `K0` (`+103.5%`) over liquid-only `K1` (`+44.0%`) comes heavily from thinner alts (`SUI, NEAR, LINK, UNI, AAVE`) where real crossing slippage can exceed `8 bp`, and unprotected 7-day shorts caused big tails (`VVV -$2,029`, `ZEC -$1,065`).
  3. Changed from legacy 1-coin `58m` book to 6-slot `60m` candles, and OOS still had `-0.54` beta during a `-37%` crash.

## 5. Exact First Step on Your Separate Perps Account

Run a **30-day pre-registered forward paper (or minimum-size) pilot** of **frozen S55 (`genome.json`) with fair 6-slot sizing**:
- Restrict to **Tier-1 liquid markets (`KXBTCPERP, KXETHPERP, KXSOLPERP, KXXRPPERP, KXHYPEPERP, KXZECPERP`)** first (avoiding `VVV`/`WLD` thin-book squeeze risk),
- Add a **hard catastrophe stop-loss** on 7-day shorts,
- Log every fill's actual half-spread, funding, and realized short rate (~15%).
- Scale only if live realized all-in cost stays `≤ 8 bp/side` and forward performance holds across fresh post-`Dec 2` tape.
