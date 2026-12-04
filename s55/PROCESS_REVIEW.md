# S55 & Process Audit — Why Prior Loops Stalled and How to Actually Improve

Date: 2026-12-02 (America/Denver). Research only — no live trading or keys.

## Executive Verdict

**Retire the frozen S55 AST as an alpha engine.** After fixing two major silent bugs in our own backtest harness and extending the dataset from 92 days to **2 full years (15 coins, 16,821 hourly bars, 100% funding coverage)**, S55 is exposed as a **near-constant structural short (`Beta = -0.84`)** that made money only during bear markets and gave back **-50% in Q3 2026 alone** (`54.8%` max drawdown on the 4-month sealed window).

None of our pre-registered upgrades (`V1`–`V7`) cleared all promotion gates simultaneously (`NO_FULL_GATE_PASSER_YET`), **but the audit uncovered the exact bottlenecks preventing real, repeatable profit** — and delivered the tools to iterate cleanly going forward.

---

## Part 1: Five Root-Cause Flaws We Uncovered

### 1. Broken Legacy Simulator (`sim.py`) — Invalidated Prior Sizing & Multi-Coin Tests
- **BTC never traded in book form:** `q = int(round(tgt / mid))` at `$500` equity gave `round(500 / 65889) = 0`. ETH had only 1 trade (at `$1,662` notional = `3.3×` equity when `round(962/1922)=1`).
- **Alphabetical all-in monopoly:** S55's `size` expression saturates at `3.0` → `tgt = 1600 * 3 = $4,800` on a `$500` book. Whichever coin came first in `E.TK` grabbed 100% of equity, leaving `$2`–`$16` scraps for other coins.
- **Silent no-op on sizing sweeps:** Because `min(1600 * k, 500) == 500` for every `k ∈ [0.5, 3.0]`, vol-targeting and `size_k` sweeps in `iterate100` and `ambitious100x` were clamped to identical 100% all-in bets.
- **Fake "path chaos" and "fee paradox":** Changing bar grain or fee by a few bps flipped which single coin won the race for 100% of the `$500` book.

### 2. Silent 90-Day Funding Cutoff (`fetch_proxy_data.py`)
- OKX `/api/v5/public/funding-rate-history` caps at 3 pages (~90 days, starting `2026-09-02`).
- `sim.py`'s `d in m['fdays']` silently dropped Jun–Aug. Our "4-month train window" was actually **29 bullish days** (`+8.1%` BTC), heldout was a **50-day `-26.3%` crash**, and sealed was **2 days**.
- Ranking overlays on a 29-day rally and confirming on a 50-day crash guaranteed 0 dual-OOS survivors (`ambitious100x`).
- `oi` was fabricated as 48-bar rolling volume and `spread` as constant `±0.5 bp`.

### 3. What S55 (`genome.json`) Actually Does
Clause-level audit across all active bars:
- `entry_long`: fires **0.84%** of bars (only `F13 > 500` = >5% single-bar range flash spike).
- `entry_short`: fires **45.86%** of bars (essentially: positive funding + 24h return not already crashing).
- `exit_rule`: fires **0.79%** of bars → positions drift ~5–7 days until `maxhold=168`.
- `size`: saturates at `3.0` (zero dynamic info).

### 4. Brutal Turnover Fee Drag
- At `12 bp/side` (`24 bp` round-trip), daily rebalancing or tight ATR stop-and-reenter burned **32%–48% of starting capital** in taker fees over 19 months (`$3,158`–`$4,819` on `$10,000`).
- Every active upgrade (`V2`–`V5`) had positive or near-positive **pre-fee** performance that was wiped out by turnover at 12 bp.

### 5. Search Process Anti-Patterns
- Brute-forcing 10,000 discrete overlays on top of a broken AST destroyed DSR (`n_trials = 10,000`) while testing variations the simulator clamped to identical paths.
- Treating directional short PnL in a `-62%` altcoin bear market as "alpha" hid massive bull-rally blowup risk (`-50%` in 2026-Q3).

---

## Part 2: New Tools Built in This Pass

| Tool | Purpose |
| --- | --- |
| `fetch_2yr_data.py` | Pulls **2 full years** (`2025-01-01` → `2026-12-02`) of OKX 1H OHLCV + real Hyperliquid hourly funding & premium across 15 coins (16,821 bars & 16,820 funding rows each, 100% coverage) into `/workspace/perps/parquet_2yr/` without disturbing legacy `/workspace/perps/parquet/`. |
| `sim_v2.py` + `test_sim_v2.py` | Fractional-quantity portfolio simulator (BTC/ETH trade cleanly), fair simultaneous slot allocation (no alphabetical monopoly), vol-scaled ATR stop/trail/TP exits, exact target-weight rebalance mode, beta-adjusted OLS alpha decomposition, and dual DSR (`N_study` and `N_cum=1000`). 12/12 unit tests pass. |
| `s55_v2_registry.json` + `s55_v2_lab.py` | Pre-registered low-N (`N = 8`) architectural study across **19-month multi-regime Dev (`2025-01..2026-07`)** + **4-month Sealed OOS (`2026-08..2026-12`, spans both +64% EW rally and -38% crash)**. |

---

## Part 3: 2-Year Multi-Regime Results (`12 bp/side`, `$10k` start)

| Variant | Dev 19mo | Dev Sh | Dev DD | Dev α-t | Beta | Sealed 4mo | Sea Sh | Sea DD | Sea DSR(8) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `V0_s55_raw_v2` | +43.9% | 0.68 | 58.9% | +0.70 | -0.84 | **-20.5%** | -0.73 | **54.8%** | 0.03 |
| `V1_s55_vol_slots` | -2.3% | 0.10 | 41.5% | -0.62 | -0.36 | -24.1% | -1.78 | 41.9% | 0.00 |
| `V2_s55_risk_exit` | -28.5% | -0.75 | 39.0% | -2.51 | -0.29 | +1.2% | 0.27 | 17.6% | 0.10 |
| `V3_s55_regime_gate` | -33.9% | -0.98 | 41.6% | -1.32 | -0.05 | +4.1% | 0.58 | 13.2% | 0.13 |
| `V4_s55_funding_sym` | -31.6% | -1.36 | 38.0% | -1.78 | -0.03 | -7.5% | -1.24 | 13.2% | 0.02 |
| `V5_xs_carry_mom` (24h reb) | -7.5% | -0.17 | 24.3% | -0.35 | -0.07 | -2.4% | -0.41 | 10.3% | 0.05 |
| `V6_cta_trend_carry` | -9.9% | -0.12 | 30.5% | -0.60 | -0.23 | **+39.4%** | **2.54** | **12.1%** | 0.56 |
| `V7_s55_v2_ensemble` | -16.4% | -0.61 | 26.7% | -1.18 | -0.11 | +13.2% | 1.77 | **9.9%** | 0.35 |
| `BM_ew_long` | -62.4% | -0.55 | 69.1% | -3.37 | +0.99 | +1.4% | 0.37 | 43.1% | 0.11 |
| `BM_ew_short` | +22.3% | 0.53 | 60.3% | +2.43 | -1.00 | -14.7% | -0.43 | 45.8% | 0.04 |
| `BM_btc_bh` | -41.9% | -0.56 | 55.0% | -0.44 | +0.55 | -7.6% | -0.37 | 33.0% | 0.05 |

### Turnover Discovery (Post-Diagnostic — Sealed Already Viewed)
Slowing `V5_xs_carry_mom` turnover via 7-day EMA weight smoothing (`V5_ema7d`, zero start-day phase luck, 7/7 weekly phases positive on Dev) cut fees 6.3× (`$3,537` → `$561`):
- **Dev (19mo, 12bp):** `+23.1%`, Sharpe `+1.12`, Max DD `12.2%`, `Beta = -0.07`, funding `+$440`
- **Post-diag Aug–Dec 2026 (4mo, already seen — NOT pristine sealed):** `-10.5%` (hurt in Q3's `+64%` alt squeeze)
- **Full 2-year (12bp):** `+10.6%`, Sharpe `+0.50`, Max DD `12.2%`, `Beta = -0.07` (consistent with the ~0.4–0.5 OOS Sharpe in Binance/Hyperliquid crypto-carry studies — real, modest, not a magic money printer)

---

## Part 4: Outside Review (Grok 4.7)

- **Blunt diagnosis:** S55 is a saturated structural short (`beta -0.84`). Its 2-year P&L is just the `-62%` basket followed by a `-50%` giveback in the Q3 rally.
- **Process verdict:** Fixing fractional sizing + 24-month data exposed the forged history; calling `NO_FULL_GATE_PASSER_YET` was right. The 2026-08..12 window is now burned.
- **Next move:** Retire S55. Focus on low-turnover, real-venue-matched execution (maker/limit or low-frequency rebalance) and forward paper-trading on the actual target venue.

---

## Part 5: Concrete Roadmap to Actually Make More Money

1. **Stop patching `genome.json`.** Treat S55 as a retired benchmark, not a base to bolt filters onto.
2. **Match ONE real venue's exact mechanics first** (maker/taker fee tier, minimum order size/notional, funding cadence, margin/liquidation rules, actual tradeable symbols). At 12bp/side taker, high-turnover alpha is mathematically dead; at 2–4bp maker or weekly/EMA rebalance, thin carry/momentum edges survive.
3. **Optimize execution & turnover before signals.** Adding a deadband / EMA weight smoother added `+30.6%` to `V5`'s 19-month Dev return purely by cutting fees from `$3,537` to `$561` — zero extra parameters tuned to price.
4. **Separate directional beta from alpha.** Score every future candidate on **beta-adjusted `alpha_t`**, **multi-regime quarterly consistency**, and **worst-quarter drawdown** — never on a single bear-market window.
5. **Run a live-data forward paper book (`2026-12-03` onward)** because all historical windows through `2026-12-02` have now been inspected.
