# Kalshi Public Perps (`/margin`) Exploration Report

Captured politely (read-only, zero API keys, 0.5s request pacing) from `https://external-api.kalshi.com/trade-api/v2/margin/`.
Tool: `s55/kalshi_explore.py` → `s55/kalshi_explore.json`.

---

## 1. Live Exchange Snapshot (`143` listed / `134` active perpetuals, `$1.61B` 24h volume)

| Asset Class | Active Markets | 24h Notional Volume | Open Interest | Median Spread |
| --- | ---: | ---: | ---: | ---: |
| Crypto | 19 | `$777.0M` | `$31.9M` | `7.2 bp` |
| Equities (incl. NVDA, MU, TSLA, `KXANTPERP`, `KXSPCXPERP`) | 103 | `$597.8M` | `$22.2M` | `9.9 bp` |
| Indices (`KXUSTECH100PERP`, `KXUS500PERP`, `KXUS2000PERP`) | 3 | `$124.0M` | `$13.0M` | `1.2 bp` |
| Metals (`KXGOLDPERP`, `KXSILVERPERP`, `KXPLATINUMPERP`, `KXPALLADIUMPERP`, `KXCOPPERPERP`, `KXALUMINUMPERP`) | 6 | `$108.5M` | `$16.7M` | `3.9 bp` |
| Energy (`KXWTIFUTURE`, `KXBRENTFUTURE`, `KXHHGASFUTURE`) | 3 | `$3.9M` | `$2.0M` | `5.2 bp` |

- **Fractional quantities:** `True` (`min_qty = 0.01`) on Equities; `False` (whole contracts, `$0.14`–`$13.01` each) on Crypto, Metals, and Indices.
- **Public historical data:** `/margin/markets/{ticker}/candlesticks` goes back to `2026-06-04` (`1m`, `60m`, `1440m`) with **bid OHLC, ask OHLC, trade price OHLC, volume, and real OI**. `/margin/trades` exposes every tick with `taker_side` and `is_block_trade`. `/margin/funding_rates/historical` exposes real funding history.

---

## 2. Smoking-Gun Verification of the Nov 19 `KXSILVERPERP` Wicks

Direct `/margin/trades` lookup proved those extreme `SILVER` wicks were **100% real on-book sweeps (`is_block_trade = False`, `BLOCK = 0`)**, not off-book RFQs or busted prints:
- `17:04:07Z` (`-306 bp`): `$25,343` walked `4.3609 → 4.3600 → 4.2974 → 4.2973` (`$20,520` at the bottom level).
- `21:31:00Z` (`+452 bp`): `$36,991` swept `4.3682 → 4.3728 → 4.4072 ($32.9k) → 4.5300`.
- `21:32:29Z` (`-286 bp`): `$12,685` walked `4.2763 → 4.2641 → 4.2500 → 4.2300 → 4.2100 → 4.2000`.

### Live L2 Orderbook Explanation
- `KXBTCPERP` / `KXETHPERP`: **`$9.5M`–`$9.9M`** resting inside `±50 bp` (`0.5–0.6 bp` spread).
- **`KXSILVERPERP`**: **`$106k B / $206k A`** inside `±10 bp`, then only **`$20k B / $58k A`** across the entire next `140 bp` (`±10` to `±150 bp`), sitting under **`$5.5M` of leveraged (`6.8x`) OI** — creating an air pocket whenever a `$150k+` position sweeps the book.
- **30-day 1h wick counts (`Nov 2 – Dec 2`):** `KXSILVERPERP` had `54` hours `≥75 bp` / `8` `≥150 bp`; `KXNVDAPERP` `27` `≥150 bp` / `9` `≥300 bp` (max `1,525 bp`); `KXANTPERP` `29` `≥150 bp` in 6 days; `KXETHPERP` `12` `≥150 bp`.

---

## 3. Real Kalshi Perps Fee Schedule & 30-Day Funding

Per Kalshi's Oct 29–30, 2026 CFTC filings (`rules10152633992.pdf` & `rules10182634487.pdf` — confirm your exact live tier via authenticated `GET /margin/fee_tiers`, as `/margin/account/fee_tiers` is `404`):
- **SCM (Self-Clearing Member) Tier 0 (`$0`):** `4.0 bp` taker / `2.0 bp` maker Crypto & Equities (`0.24 bp` / `0.12 bp` Metals & Indices).
- **FCM / Kalshi Prime Tier 0 (`$0`):** `12.0 bp` taker / `2.0 bp` maker Crypto & Equities (`0.72 bp` / `0.12 bp` Metals & Indices; drops to `10/1.5` at `$100K`, `6/1.2` at `$1M`, `2/0` at `$10M`).
- **Energy:** `0.2×` base rates (`0.8 bp` / `0.4 bp` SCM).
- **Combined volume tiering:** 30-day trailing volume combines Perpetuals + Prediction Contracts on the *same* account (separate accounts do not pool volume).

### 30-Day Live Funding (`Nov 3 – Dec 2`)
- `KXGOLDPERP` (24h): **`+15.4%/yr`** mean & median (`0.0` to `+9.8 bp/day`)
- `KXSILVERPERP` (24h): **`+11.6%/yr`** mean (`+10.1%/yr` median, never negative in 30d)
- `KXBTCPERP` (8h): `+7.2%/yr` mean (`-1.2` to `+3.6 bp/8h`)
- `KXETHPERP` (8h): `-1.9%/yr` mean
- `KXUSTECH100PERP` (24h): `+2.5%/yr` mean (currently `-50.7 bp` discount to reference price in snapshot)

---

## 4. Running a Perpetuals Bot Safely Alongside Your Other Kalshi Trader

1. **Use an isolated margin subaccount (`/margin/subaccounts`)** rather than sharing the primary margin balance — prevents position netting, shared liquidation risk, and order-cancel collisions with your existing trader.
2. **Keep event-contract & margin balances cleanly separated:** Kalshi separates event-contract vs. margin balances (transferred via `/portfolio/intra_exchange_instance_transfer`). Note that transfers return `403 permission_denied` around funding/settlement runs and cash corporate actions — always retry with backoff, never assume instant top-ups during a squeeze.
3. **Leverage combined volume tiering:** Both traders contribute to the same 30-day Perps + Prediction volume tier, pushing your perps maker fee toward `0–1.5 bp`.
4. **Use WebSockets for live quoting/monitoring, REST only for discovery:** REST `/margin/markets` is short-cached; production WS is `wss://external-api-margin-ws.kalshi.com/trade-api/ws/v2/margin` (`orderbook_delta`, `ticker`, `trade`) and low-latency private fills/orders are on `wss://margin-user-ws.kalshi.com/trade-api/ws/v2/margin`.
5. **Respect market price bands:** Kalshi enforces per-market price banding (`docs.kalshi.com/margin/price-banding`), which caps how far from mid a resting order can be placed. Always verify band limits on demo (`external-api.demo.kalshi.co`) before placing deep `±100–150 bp` resting ladders.
