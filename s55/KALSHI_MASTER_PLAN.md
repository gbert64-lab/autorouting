# Kalshi Perpetuals Master Plan — Exact Bid/Ask Suite & Paper-to-Live Playbook

Separate-account baseline (verified against Oct 29–30, 2026 CFTC filings `rules10152633992.pdf` & `rules10182634487.pdf`; confirm your exact live rate via authenticated `GET /margin/fee_tiers`):
- **FCM / Kalshi Prime Tier 0 (`<$100K` 30d vol — conservative default `--fee-mode fcm`):** `12.0 bp` taker / `2.0 bp` maker Crypto & Equities; `0.72 bp` taker / `0.12 bp` maker Metals & Indices.
- **Self-Clearing Member (SCM) Tier 0 (`--fee-mode scm`):** `4.0 bp` taker / `2.0 bp` maker Crypto & Equities; `0.24 bp` taker / `0.12 bp` maker Metals & Indices.
Zero live orders or API keys here.

---

## 1. Exact Bid/Ask Multi-Sleeve Results on 100% Real Kalshi Data (`Jun 8 – Dec 2, 2026`)

Every trade crosses exact real `ask_open`/`bid_open` (or waits passively at touch in maker-first mode), enforces whole-contract lots on Crypto/Metals/Indices (`0.01` on Equities), `15 bp` max entry spread guard, `15%` catastrophe stop-loss, and fixed weekend mark-to-market (`sim_v2.py` + `kalshi_alpha_suite.py`, 19/19 unit tests passing):

| Sleeve | Description | Train (`Jun 8–Sep 30`) | Trn DD | OOS (`Oct 1–Dec 2`, 63d) | OOS Sh | OOS DD | OOS Beta | Full | Full Sh | Fees |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `S1_s55_exact_19` | Frozen S55, 19 cryptos, 6 slots, `15%` stop | +15.5% | 16.4% | **+58.2%** | 6.22 | 5.8% | -0.63 | **+75.3%** | 3.30 | `$293` |
| `S3_s55_maker_19` | `S1` w/ 1h passive maker-first (`94%` maker fills) | +14.7% | 13.6% | +53.3% | 5.36 | 5.9% | -0.74 | +72.2% | 3.20 | `$220` |
| `S2_s55_tier1_safe` | Frozen S55, **top-6 liquid only**, `15%` stop | -2.8% | 26.0% | +34.5% | 5.15 | 5.8% | -0.49 | +30.3% | 1.78 | `$167` |
| `S3b_s55_tier1_mkr` | `S2` w/ 1h passive maker-first (`93%` maker fills) | -4.0% | 26.1% | +35.6% | 5.27 | 5.8% | -0.49 | +29.4% | 1.74 | `$125` |
| `S4_kalshi_clean` | Hand-written replacement AST *(REJECTED)* | +7.0% | 16.0% | -12.6% | -2.01 | 23.1% | +0.19 | -2.2% | 0.09 | `$471` |
| `S5_xs_carry_mkr` | Dollar-neutral `EMA7d` carry+mom (`2 bp` mkr) | **+13.1%** | **4.1%** | -1.6% | -0.84 | 5.5% | **+0.08** | +11.1% | 1.86 | `$28` |
| `S6_metals_carry` | `GOLD/SILVER/PLAT/PALL` trend + funding (`+8–11%/yr`) | *(launched Sep 11)* | — | **+14.2%** | 3.13 | 6.0% | -0.71 | +15.1% | 2.79 | `$61` |
| **`S7_master_tier1`** | **45% `S3b` + 30% `S5` + 25% `S6` NAV blend** | **+2.9%** | 13.4% | **+19.1%** | **5.41** | **2.6%** | **-0.25** | **+22.1%** | **2.22** | — |

### Why the 3 Sleeves Belong Together (OOS Daily Correlation)
- `S3b` (S55 Tier-1) vs. `S5` (Dollar-Neutral Carry): **`-0.25`** (hedges S55 in bull rallies)
- `S5` (Crypto Carry) vs. `S6` (Metals Carry): **`-0.10`** (true cross-asset diversification)
- `S1` (S55) vs. `S6` (Metals Carry): **`+0.23`**
- **Important negative result:** Our hand-written simplification (`S4_kalshi_clean`) lost `-12.6%` OOS — keep frozen `genome.json` untouched on Sleeve 1 rather than rewriting it.

---

## 2. Live Paper Trading & Risk Engine (`s55/kalshi_paper_trader.py`)

Already live-smoke-tested against Kalshi production (read-only, zero keys, 19/19 tests passing):
- Computes live frozen S55 features on real Kalshi 1h candles + real OI + real funding.
- Simulates fills by **walking real live L2 orderbook depth (exact VWAP slippage)** instead of mid.
- Enforces: `15 bp` max spread guard, `1.0×` max gross leverage, `15%` hard per-trade stop-loss, `8%` daily drawdown kill-switch, and `--exclude-tickers` so this account never crosses or overlaps your other Kalshi account.
- Runs **Live Vacuum Watch** scanning L2 `10–150 bp` air pockets vs. live OKX reference mid (`KXSILVERPERP` flagged live with only `$38.4k` ask depth across `140 bp`!).

### How to Run Forward Paper Trading Starting Today
```bash
# Single hourly tick (cron / systemd):
python3 s55/kalshi_paper_trader.py --once --equity 1000 --exclude-tickers ""

# Continuous hourly loop (or via turnkey script):
./s55/run_paper_s7.sh 1000 "" prod

# Grade 30-day graduation gates anytime:
python3 s55/kalshi_paper_report.py --ledger-dir s55/paper_ledger
```
State & logs persist to `s55/paper_ledger/` (`state.json`, `trades.csv`, `fills.csv`, `equity.csv`, `ticks.jsonl`).
- **Maker-first on all 3 sleeves:** Every entry/rebalance posts a simulated passive limit at live `best_bid`/`best_ask` and verifies fill on the next tick against real `/margin/trades` (`is_block_trade == False` and strictly crossed volume `≥ 3×` order notional), logging exact 1h post-fill markout and falling back to live L2 VWAP taker only if unfilled after 1h.
- **Kalshi Price Banding & Demo API verified (`2026-12-02`):**
  - Official docs (`docs.kalshi.com/margin/price-banding`) confirm fair-value bands **never reject resting bids below fair value or resting asks above fair value**, resting orders are **not** canceled when bands move (except US equity overnight `±20%` settlement band), and exchange liquidations bypass the book band to cross thin books (directly explaining `KXSILVERPERP` on-book sweeps).
  - Kalshi Demo (`external-api.demo.kalshi.co/trade-api/v2/margin/markets`) is live (`171` active demo perps) and appends `"1"` to tickers (`KXBTCPERP1`, `KXSILVERPERP1`); pass `--env demo` to switch automatically.

---

## 3. Hard Graduation Gates (Grok 4.7 Audit — Zero Moving Goalposts)

All historical dates through `2026-12-02` have now been seen. Do **not** optimize further on past data. Freeze the architecture and grade strictly on forward tape:

### Stage 1: 30-Day Forward Paper → Tiny Live (`$500–$1,000`)
Must clear **every** check (≥ `20` filled orders):
- Maker-first fill rate within 1h **≥ `60%`** AND net 1h markout **≥ `0 bp`**
- Realized all-in cost per turn **≤ `3 bp`** (excluding base spread)
- 30-day paper net **≥ `-3%`**, Max DD **≤ `8%`**
- At most **1** `15%` catastrophe stop and at most **1** daily kill-switch trigger
- Sleeve health: drop `S5` if `≤ -4%`; halve `S6` if realized `corr(S6, crypto) > 0.50`

### Stage 2: 30-Day Tiny Live → Scale (up to `3×`)
- Use Kalshi WebSockets (`wss://external-api-margin-ws.kalshi.com/trade-api/ws/v2/margin` + `wss://margin-user-ws.kalshi.com/trade-api/ws/v2/margin`) and verify per-market price bands on Demo (`external-api.demo.kalshi.co`) first.
- Require 30-day live net **≥ `0%`**, Max DD **≤ `6%`**, same fill/cost gates, and total fees **≤ `1.5×`** backtest model.
- Retire the book if a 2nd `15%` stop hits or any single sleeve draws down `> 10%`.

### Optional Separate Track (Higher-Frequency / Separate Research Gate)
- **Passive `KXSILVERPERP` / Metals Vacuum Ladder (`±100–150 bp`):** Live `Vacuum_Watch` logs real air-pocket depth right now; before coding live WS quoting, verify 7–30 days of Kalshi price-band widths and L2 queue depth on Demo so passive quotes survive without halt/reopen cancellation surprises.
- **Delta-Neutral Metals Funding Harvest:** Short Kalshi `KXGOLDPERP`/`KXSILVERPERP` (`+8.5%–10.6%/yr` 83-day realized funding) hedged against external `GLD`/`SLV` or futures — clean yield spread if external hedge/margin funding is below Kalshi's `~9–11%/yr`.
