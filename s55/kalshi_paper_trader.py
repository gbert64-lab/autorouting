"""Full 3-Sleeve S7_master_tier1 Read-Only Kalshi Perpetuals Paper Trader & Risk Engine.

Zero API keys. Zero live orders. Polite rate-limited public reads only.

Runs the frozen S7_master_tier1 portfolio on live Kalshi production (or Demo via --env demo):
  - Sleeve 1 (`s55_tier1`, 45%): Frozen genome.json on Tier-1 liquid Kalshi cryptos, fair 6-slot
    budgeting, Maker-First 1h passive limit orders verified against real `/margin/trades`
    (`is_block_trade == False` & traded volume >= 3x notional), 1h post-fill markout logging,
    L2 VWAP taker fallback, 15bp spread guard, 15% catastrophe stop-loss, 168h maxhold.
  - Sleeve 2 (`xs_carry`, 30%): Dollar-neutral cross-sectional 7d funding carry + 7d risk-adj
    momentum (`EMA 7d` smoothed weights across liquid Kalshi cryptos), rebalanced every 24h.
  - Sleeve 3 (`metals_carry`, 25%): Kalshi Metals (`GOLD, SILVER, PLATINUM, PALLADIUM`) 7d/30d
    trend + persistent positive funding carry (`0.6x` Tier-0 Metals fees), rebalanced every 24h.
  - Real Funding Accrual: pulls real `/margin/funding_rates/historical` settlements between ticks
    and credits/debits every open position across all 3 sleeves.
  - Portfolio Risk Controls: 8% daily drawdown kill-switch, 15bp spread guard, whole-contract
    quantization, and `--exclude-tickers` for separate-account wash-trade hygiene.
  - Live `Vacuum_Watch`: monitors L2 10-150bp air pockets vs live OKX mid (observational only).

Usage:
  python3 s55/kalshi_paper_trader.py --once --equity 1000 --exclude-tickers ""
  python3 s55/kalshi_paper_trader.py --loop --interval 3600 --equity 1000
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as E

ROOT = Path(__file__).resolve().parent
BASE_URLS = {
    "prod": "https://external-api.kalshi.com/trade-api/v2",
    "demo": "https://external-api.demo.kalshi.co/trade-api/v2",
}
HEADERS = {"User-Agent": "kalshi-s7-paper-trader/0.2 (polite read-only)"}

TIER1_CRYPTO = ["KXBTCPERP", "KXETHPERP", "KXSOLPERP", "KXXRPPERP", "KXHYPEPERP", "KXZECPERP"]
XS_CRYPTO = [
    "KXBTCPERP", "KXETHPERP", "KXSOLPERP", "KXXRPPERP", "KXHYPEPERP", "KXZECPERP",
    "KXNEARPERP", "KXADAPERP", "KXDOGEPERP", "KXLINKPERP", "KXLTCPERP", "KXUNIPERP",
]
METALS_4 = ["KXGOLDPERP", "KXSILVERPERP", "KXPLATINUMPERP", "KXPALLADIUMPERP"]
SLEEVE_WEIGHTS = {"s55_tier1": 0.45, "xs_carry": 0.30, "metals_carry": 0.25}
VACUUM_WATCH = [
    ("KXSILVERPERP", "XAG-USDT-SWAP", 10.0),
    ("KXGOLDPERP", "XAU-USDT-SWAP", 1000.0),
    ("KXETHPERP", "ETH-USDT-SWAP", 1000.0),
    ("KXSOLPERP", "SOL-USDT-SWAP", 10.0),
    ("KXNEARPERP", "NEAR-USDT-SWAP", 1.0),
]


def env_ticker(tk: str, env: str) -> str:
    """Demo environment appends '1' to perp tickers (e.g., KXBTCPERP -> KXBTCPERP1)."""
    return f"{tk}1" if (env == "demo" and not tk.endswith("1")) else tk


def fee_tier0_bp(ticker: str, fee_mode: str = "fcm") -> tuple[float, float]:
    """Return (taker_bp, maker_bp) for Kalshi Tier-0 separate account.

    Verified against Oct 29-30, 2026 CFTC filings (rules10152633992.pdf & rules10182634487.pdf):
      - fcm (default conservative / Kalshi Prime): 12.0 bp taker / 2.0 bp maker Crypto & Eq;
        0.72 bp taker / 0.12 bp maker Metals & Indices (0.06x table rates).
      - scm (Self-Clearing Member): 4.0 bp taker / 2.0 bp maker Crypto & Eq;
        0.24 bp taker / 0.12 bp maker Metals & Indices.
    Always verify your live account schedule via authenticated GET /margin/fee_tiers.
    """
    base_tk = ticker[:-1] if ticker.endswith("1") else ticker
    is_met_idx = base_tk in METALS_4 or base_tk in ("KXUSTECH100PERP", "KXUS500PERP", "KXUS2000PERP")
    if fee_mode == "scm":
        return (0.24, 0.12) if is_met_idx else (4.0, 2.0)
    return (0.72, 0.12) if is_met_idx else (12.0, 2.0)


def walk_l2_fill(levels: list[tuple[float, float]], target_usd: float) -> tuple[float, float, float]:
    """Walk sorted L2 book levels [(price, qty), ...] to compute exact VWAP fill price."""
    if not levels or target_usd <= 0:
        return 0.0, 0.0, 0.0
    rem_usd = float(target_usd)
    tot_q = 0.0
    tot_usd = 0.0
    for px, q in levels:
        if px <= 0 or q <= 0:
            continue
        lvl_usd = px * q
        take_usd = min(rem_usd, lvl_usd)
        tot_q += take_usd / px
        tot_usd += take_usd
        rem_usd -= take_usd
        if rem_usd <= 1e-6:
            break
    return (tot_usd / tot_q, tot_q, tot_usd) if tot_q > 0 else (0.0, 0.0, 0.0)


def compute_book_depth(bids: list[tuple[float, float]], asks: list[tuple[float, float]]) -> dict:
    if not bids or not asks:
        return {"valid": False}
    bb, ba = bids[0][0], asks[0][0]
    if bb <= 0 or ba < bb:
        return {"valid": False}
    mid = (bb + ba) / 2.0
    sp_bp = (ba - bb) / mid * 1e4
    d_in = lambda lvls, bp: round(sum(p * q for p, q in lvls if abs(p / mid - 1.0) * 1e4 <= bp), 2)
    return {
        "valid": True,
        "best_bid": bb,
        "best_ask": ba,
        "mid": mid,
        "spread_bp": round(sp_bp, 2),
        "depth_10bp_bid_usd": d_in(bids, 10),
        "depth_10bp_ask_usd": d_in(asks, 10),
        "depth_50bp_bid_usd": d_in(bids, 50),
        "depth_50bp_ask_usd": d_in(asks, 50),
        "depth_150bp_bid_usd": d_in(bids, 150),
        "depth_150bp_ask_usd": d_in(asks, 150),
        "air_pocket_10_to_150_bid_usd": round(d_in(bids, 150) - d_in(bids, 10), 2),
        "air_pocket_10_to_150_ask_usd": round(d_in(asks, 150) - d_in(asks, 10), 2),
    }


def check_maker_fill_from_trades(
    trades: list[dict],
    side: int,
    limit_px: float,
    order_usd: float,
    queue_mult: float = 3.0,
) -> tuple[bool, float]:
    """Conservative on-book maker fill verification from real `/margin/trades`.

    Requires non-block trades (`is_block_trade == False`) strictly crossing our limit price
    (trade_px < limit_px for BUY; trade_px > limit_px for SELL) with cumulative dollar volume
    at least `queue_mult * order_usd` (default 3x to account for queue priority).
    Returns (filled_bool, strictly_crossed_usd).
    """
    crossed_usd = 0.0
    for tr in trades:
        if tr.get("is_block_trade"):
            continue
        try:
            px = float(tr["price"])
            cnt = float(tr["count"])
        except (KeyError, ValueError, TypeError):
            continue
        if side > 0 and px < limit_px:
            crossed_usd += px * cnt
        elif side < 0 and px > limit_px:
            crossed_usd += px * cnt
    return crossed_usd >= (queue_mult * order_usd), round(crossed_usd, 2)


def calc_funding_accrual(
    pos_side: int,
    qty: float,
    funding_rows: list[dict],
    since_ts: int,
    until_ts: int,
    fallback_px: float,
) -> tuple[float, int]:
    """Sum exact Kalshi funding payments for settlements in `(since_ts, until_ts]`."""
    tot = 0.0
    n = 0
    for r in funding_rows:
        fts = int(pd.Timestamp(r["funding_time"]).timestamp())
        if since_ts < fts <= until_ts:
            rate = float(r["funding_rate"])
            mk = float(r["mark_price"]) if r.get("mark_price") is not None else fallback_px
            tot += -pos_side * qty * mk * rate
            n += 1
    return tot, n


def polite_get(sess: requests.Session, base_url: str, path: str, params: dict | None = None, delay: float = 0.30):
    for attempt in range(4):
        time.sleep(delay + 0.3 * attempt)
        try:
            r = sess.get(f"{base_url}{path}", params=params, headers=HEADERS, timeout=20)
            if r.status_code == 200:
                return 200, r.json()
            if r.status_code == 429:
                time.sleep(2.0 + attempt)
                continue
            return r.status_code, r.text[:200]
        except Exception as e:
            if attempt == 3:
                return 0, str(e)
    return 0, "fail"


def fetch_okx_last(sess: requests.Session, inst: str) -> float | None:
    try:
        r = sess.get("https://www.okx.com/api/v5/market/ticker", params={"instId": inst}, timeout=10)
        if r.status_code == 200:
            d = r.json().get("data") or []
            if d:
                return float(d[0]["last"])
    except Exception:
        pass
    return None


def fetch_market_history(sess: requests.Session, base_url: str, ticker: str, lookback_days: int = 35):
    """Fetch recent sanitized 1h candles + funding settlements for one ticker."""
    now_s = int(time.time())
    start_s = now_s - lookback_days * 86400
    sc_c, cj = polite_get(sess, base_url, f"/margin/markets/{ticker}/candlesticks", {"start_ts": start_s, "end_ts": now_s, "period_interval": 60})
    sc_f, fj = polite_get(sess, base_url, "/margin/funding_rates/historical", {"ticker": ticker, "start_ts": start_s, "end_ts": now_s, "limit": 400})
    if sc_c != 200:
        return None, []
    rows = []
    for c in cj.get("candlesticks", []):
        bid, ask, pr = c.get("bid") or {}, c.get("ask") or {}, c.get("price") or {}
        if bid.get("close") is None or ask.get("close") is None:
            continue
        b_cl, a_cl = float(bid["close"]), float(ask["close"])
        if b_cl <= 0 or a_cl < b_cl:
            continue
        mid = (b_cl + a_cl) / 2.0
        if (a_cl - b_cl) / mid * 1e4 > 200.0:
            continue
        rows.append(
            {
                "bend": int(c["end_period_ts"]),
                "bid": b_cl,
                "ask": a_cl,
                "mid": mid,
                "hi": float(pr["high"]) if pr.get("high") is not None else a_cl,
                "lo": float(pr["low"]) if pr.get("low") is not None else b_cl,
                "vol": float(c.get("volume") or 0.0),
                "oi": float(c.get("open_interest") or 0.0),
            }
        )
    x = pd.DataFrame(rows).drop_duplicates("bend").sort_values("bend").reset_index(drop=True) if rows else None
    fr_raw = fj.get("funding_rates", []) if sc_f == 200 else []
    return x, fr_raw


def compute_s55_latest(G: dict, x: pd.DataFrame | None, fr_raw: list[dict]) -> dict:
    if x is None or len(x) < 120:
        return {"ok": False}
    f_rows = [
        {
            "fts": int(pd.Timestamp(z["funding_time"]).timestamp()),
            "funding_rate": float(z["funding_rate"]),
            "mark_price": float(z["mark_price"]) if z.get("mark_price") is not None else np.nan,
        }
        for z in fr_raw
    ]
    fr = pd.DataFrame(f_rows).drop_duplicates("fts").sort_values("fts").reset_index(drop=True) if f_rows else pd.DataFrame(columns=["fts", "funding_rate", "mark_price"])
    FX, mid = E.features(x, fr)
    L, Sh, X, _ = E.signals(G, FX)
    i = len(x) - 1
    return {
        "ok": True,
        "bars": len(x),
        "last_bar_utc": pd.to_datetime(int(x["bend"].iloc[i]), unit="s", utc=True).isoformat(),
        "mid": round(float(mid[i]), 6),
        "entry_long": bool(L[i]),
        "entry_short": bool(Sh[i]),
        "exit_rule": bool(X[i]),
        "f7": round(float(FX[i, 7]), 3) if np.isfinite(FX[i, 7]) else 0.0,
        "f12": round(float(FX[i, 12]), 2) if np.isfinite(FX[i, 12]) else 0.0,
        "f13": round(float(FX[i, 13]), 1) if np.isfinite(FX[i, 13]) else 0.0,
    }


def compute_xs_carry_targets(hist_map: dict, prev_ema: dict, k: int = 3) -> tuple[dict[str, float], dict[str, float]]:
    """Compute EMA-7d smoothed dollar-neutral cross-sectional funding-carry + 7d risk-adj momentum targets."""
    raw_fr, raw_mom, vols = {}, {}, {}
    for tk, (x, fr_raw) in hist_map.items():
        if x is None or len(x) < 180:
            continue
        m = x["mid"].values
        r1 = np.diff(m) / np.maximum(m[:-1], 1e-9)
        v72 = float(np.std(r1[-72:])) if len(r1) >= 72 else np.nan
        v168 = float(np.std(r1[-168:])) if len(r1) >= 168 else np.nan
        ret168 = float(m[-1] / m[-169] - 1.0)
        # 7d funding sum
        now_s = int(x["bend"].iloc[-1])
        fr7 = sum(float(z["funding_rate"]) for z in fr_raw if int(pd.Timestamp(z["funding_time"]).timestamp()) >= now_s - 7 * 86400)
        if np.isfinite(v72) and v72 > 1e-6 and np.isfinite(v168) and v168 > 1e-6:
            raw_fr[tk] = -fr7  # low funding -> long; high funding -> short
            raw_mom[tk] = ret168 / v168
            vols[tk] = v72

    tks = sorted(raw_fr.keys())
    if len(tks) < 2 * k:
        return {}, prev_ema

    def zscore(d):
        vals = np.array([d[t] for t in tks], dtype=float)
        sd = float(np.std(vals))
        return {t: float(np.clip((d[t] - float(np.mean(vals))) / sd, -3.0, 3.0)) if sd > 1e-12 else 0.0 for t in tks}

    zf, zm = zscore(raw_fr), zscore(raw_mom)
    scores = {t: 0.5 * zf[t] + 0.5 * zm[t] for t in tks}
    ranked = sorted(tks, key=lambda t: scores[t])
    shorts, longs = ranked[:k], ranked[-k:]
    inv_l = {t: 1.0 / max(vols[t], 1e-4) for t in longs}
    inv_s = {t: 1.0 / max(vols[t], 1e-4) for t in shorts}
    sl, ss = sum(inv_l.values()), sum(inv_s.values())
    w_raw = {t: 0.0 for t in tks}
    for t in longs:
        w_raw[t] = 0.50 * inv_l[t] / sl
    for t in shorts:
        w_raw[t] = -0.50 * inv_s[t] / ss

    # 7-day EMA weight smoothing (assuming daily 24h update: alpha = 1 - 0.5^(1/7))
    alpha = 1.0 - 0.5 ** (1.0 / 7.0)
    w_ema = {}
    for t in tks:
        prev = float(prev_ema.get(t, w_raw[t]))
        w_ema[t] = (1.0 - alpha) * prev + alpha * w_raw[t]
    gross = sum(abs(v) for v in w_ema.values())
    if gross > 1.0:
        w_ema = {t: v / gross for t, v in w_ema.items()}
    return w_ema, w_ema


def compute_metals_targets(hist_map: dict) -> dict[str, float]:
    """Compute S6 Metals trend + persistent positive funding carry target weights (max 0.80x gross)."""
    raw, vols = {}, {}
    for tk, (x, fr_raw) in hist_map.items():
        if x is None or len(x) < 200:
            continue
        s = pd.Series(x["mid"].values)
        ema168 = float(s.ewm(span=168, adjust=False).mean().iloc[-1])
        ema720 = float(s.ewm(span=720, adjust=False).mean().iloc[-1])
        v72 = float(s.pct_change().tail(72).std())
        now_s = int(x["bend"].iloc[-1])
        fr7 = sum(float(z["funding_rate"]) for z in fr_raw if int(pd.Timestamp(z["funding_time"]).timestamp()) >= now_s - 7 * 86400)
        if not (np.isfinite(v72) and v72 > 1e-6):
            continue
        f_pos = fr7 > 0.0001
        up = ema168 > ema720 * 1.005
        dn = ema168 < ema720 * 0.995
        if dn and f_pos:
            raw[tk] = -1.0
        elif not up and f_pos:
            raw[tk] = -0.5
        elif up and not f_pos:
            raw[tk] = +0.75
        elif up:
            raw[tk] = +0.25
        else:
            raw[tk] = 0.0
        vols[tk] = v72

    if not raw:
        return {}
    w_u = {t: raw[t] / max(vols[t], 1e-4) for t in raw}
    gross = sum(abs(v) for v in w_u.values())
    if gross <= 0:
        return {t: 0.0 for t in raw}
    cap = min(0.80, sum(abs(v) for v in raw.values()) / len(raw))
    return {t: v / gross * cap for t, v in w_u.items()}


def load_or_init_state(ledger_dir: Path, start_eq: float) -> dict:
    p = ledger_dir / "state.json"
    if p.exists():
        st = json.loads(p.read_text())
        if "sleeves" in st:
            return st
    return {
        "schema_version": 2,
        "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "start_eq": float(start_eq),
        "day_start_eq": float(start_eq),
        "day_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d"),
        "halted_dd": False,
        "kill_switch_count": 0,
        "hard_stop_count": 0,
        "last_tick_ts": 0,
        "last_rebal_24h_ts": 0,
        "n_ticks": 0,
        "xs_ema_weights": {},
        "pending_maker_orders": [],  # [{sleeve, ticker, side, qty, limit_px, placed_mid, order_usd, placed_ts, reason}]
        "sleeves": {
            sname: {
                "start_eq": round(start_eq * w, 4),
                "cash": round(start_eq * w, 4),
                "positions": {},  # ticker -> {side, qty, entry_px, open_ts, fees_paid, funding_accrued, last_mark}
                "cooldowns": {},
            }
            for sname, w in SLEEVE_WEIGHTS.items()
        },
    }


def append_csv(path: Path, header: list[str], row: list):
    need_hdr = not path.exists()
    with path.open("a", newline="") as fp:
        w = csv.writer(fp)
        if need_hdr:
            w.writerow(header)
        w.writerow(row)


def _apply_position_delta(
    sl: dict,
    tk: str,
    signed_delta_q: float,
    fill_px: float,
    fee_usd: float,
    now_s: int,
    mid_now: float,
    fill_type: str,
    trades_csv: Path,
    trades_hdr: list[str],
    now_dt,
    spread_bp: float,
):
    """Apply a signed contract delta to a sleeve position cleanly (handles open, add, reduce, flip, close)."""
    cur = sl["positions"].get(tk)
    cur_sq = (cur["side"] * cur["qty"]) if cur else 0.0
    new_sq = cur_sq + signed_delta_q
    if cur:
        gross = cur["side"] * cur["qty"] * (fill_px - cur["entry_px"])
        sl["cash"] += gross - fee_usd
        net = gross - cur["fees_paid"] - fee_usd + cur["funding_accrued"]
        append_csv(
            trades_csv,
            trades_hdr,
            [
                now_dt.isoformat(), fill_type, tk, cur["side"], cur["qty"], cur["entry_px"],
                round(fill_px, 6), round(gross, 4), round(cur["fees_paid"] + fee_usd, 4),
                round(cur["funding_accrued"], 4), round(net, 4), "rebal_or_fill", spread_bp,
            ],
        )
    else:
        sl["cash"] -= fee_usd

    if abs(new_sq) >= 1.0:
        sl["positions"][tk] = {
            "side": 1 if new_sq > 0 else -1,
            "qty": round(abs(new_sq), 4),
            "entry_px": round(fill_px, 6),
            "open_ts": now_s,
            "fees_paid": round(fee_usd, 6),
            "funding_accrued": 0.0,
            "last_mark": mid_now,
            "fill_type": fill_type,
        }
    elif tk in sl["positions"]:
        del sl["positions"][tk]


def run_tick(
    ledger_dir: Path,
    start_eq: float = 1000.0,
    env: str = "prod",
    fee_mode: str = "fcm",
    exclude: set[str] | None = None,
    max_spread_bp: float = 15.0,
    hard_stop_pct: float = 0.15,
    maxhold_hours: int = 168,
    cool_hours: int = 24,
    daily_dd_halt_pct: float = 0.08,
) -> dict:
    """Execute one polite, read-only live S7_master_tier1 paper tick."""
    ledger_dir.mkdir(parents=True, exist_ok=True)
    state = load_or_init_state(ledger_dir, start_eq)
    G = json.loads((ROOT / "genome.json").read_text())
    base_url = BASE_URLS[env]
    sess = requests.Session()
    now_dt = pd.Timestamp.now(tz="UTC")
    now_s = int(now_dt.timestamp())
    prev_ts = int(state.get("last_tick_ts") or 0)
    excl = exclude or set()

    # Map canonical tickers to environment tickers
    t1_list = [env_ticker(t, env) for t in TIER1_CRYPTO if t not in excl]
    xs_list = [env_ticker(t, env) for t in XS_CRYPTO if t not in excl]
    mt_list = [env_ticker(t, env) for t in METALS_4 if t not in excl]
    all_needed = sorted(set(t1_list + xs_list + mt_list))

    # Fetch live L2 books + history politely (reusing each ticker once!)
    books = {}
    hist = {}
    for tk in all_needed:
        sc_ob, ob = polite_get(sess, base_url, f"/margin/markets/{tk}/orderbook", {"depth": 0})
        if sc_ob == 200:
            bids = sorted([(float(p), float(q)) for p, q in ob["orderbook"]["bids"]], key=lambda x: -x[0])
            asks = sorted([(float(p), float(q)) for p, q in ob["orderbook"]["asks"]], key=lambda x: x[0])
            books[tk] = {"bids": bids, "asks": asks, "stats": compute_book_depth(bids, asks)}
        else:
            books[tk] = {"bids": [], "asks": [], "stats": {"valid": False}}

        # Need full 35d history only on 24h rebalance or for Tier-1 S55 / open positions
        need_24h = (now_s - int(state.get("last_rebal_24h_ts") or 0)) >= 23 * 3600
        is_open_anywhere = any(tk in sl["positions"] for sl in state["sleeves"].values())
        if tk in t1_list or need_24h or is_open_anywhere:
            lb = 35 if tk in mt_list else 12
            hist[tk] = fetch_market_history(sess, base_url, tk, lookback_days=lb)

    # 1. Accrue REAL Kalshi funding settlements since prev_ts on ALL open positions!
    actions = []
    if prev_ts > 0:
        for sname, sl in state["sleeves"].items():
            for tk, pos in sl["positions"].items():
                _, fr_raw = hist.get(tk, (None, []))
                bs = books.get(tk, {}).get("stats", {})
                mk = bs.get("mid", pos["entry_px"]) if bs.get("valid") else pos.get("last_mark", pos["entry_px"])
                pay, nf = calc_funding_accrual(pos["side"], pos["qty"], fr_raw, prev_ts, now_s, mk)
                if nf > 0 and pay != 0.0:
                    sl["cash"] += pay
                    pos["funding_accrued"] = round(pos.get("funding_accrued", 0.0) + pay, 6)
                    actions.append({"sleeve": sname, "action": "FUNDING", "ticker": tk, "usd": round(pay, 4), "n_settle": nf})

    # Helper to mark any sleeve's equity (using last_mark across weekend/closed books — never $0!)
    def sleeve_eq(sname: str) -> float:
        sl = state["sleeves"][sname]
        eq = float(sl["cash"])
        for tk, pos in sl["positions"].items():
            bs = books.get(tk, {}).get("stats", {})
            if bs.get("valid"):
                mk = bs["best_bid"] if pos["side"] > 0 else bs["best_ask"]
                pos["last_mark"] = mk
            else:
                mk = float(pos.get("last_mark", pos["entry_px"]))
            eq += pos["side"] * pos["qty"] * (mk - pos["entry_px"])
        return eq

    trades_csv = ledger_dir / "trades.csv"
    trades_hdr = ["ts_utc", "sleeve", "ticker", "side", "qty", "entry_px", "exit_px", "gross", "fees", "funding", "net", "reason", "spread_bp"]

    # 2. Settle any PENDING 1h MAKER LIMIT ORDERS against real `/margin/trades` (`is_block_trade == False`)!
    fills_csv = ledger_dir / "fills.csv"
    fills_hdr = ["ts_utc", "sleeve", "ticker", "side", "qty", "fill_type", "fill_px", "placed_mid", "mid_now", "markout_1h_bp", "cost_vs_mid_bp", "fee_bp", "crossed_vol_usd"]
    remaining_pending = []
    for po in state.get("pending_maker_orders", []):
        tk = po["ticker"]
        sname = po["sleeve"]
        sl = state["sleeves"][sname]
        age_s = now_s - int(po["placed_ts"])
        if age_s < 300:
            # Too soon (<5m) — keep resting
            remaining_pending.append(po)
            continue
        bs = books.get(tk, {}).get("stats", {})
        sc_t, tj = polite_get(sess, base_url, "/margin/trades", {"ticker": tk, "min_ts": int(po["placed_ts"]), "max_ts": now_s, "limit": 1000})
        tr_list = tj.get("trades", []) if sc_t == 200 else []
        filled_mkr, crossed_usd = check_maker_fill_from_trades(tr_list, po["side"], po["limit_px"], po["order_usd"], queue_mult=3.0)
        tkr_bp, mkr_bp = fee_tier0_bp(tk, fee_mode)
        mid_now = bs.get("mid", po["placed_mid"]) if bs.get("valid") else po["placed_mid"]

        if filled_mkr:
            px = float(po["limit_px"])
            q = float(po["qty"])
            fe = q * px * (mkr_bp / 1e4)
            markout_bp = po["side"] * (mid_now / px - 1.0) * 1e4
            cost_bp = po["side"] * (px / po["placed_mid"] - 1.0) * 1e4 + mkr_bp
            _apply_position_delta(sl, tk, po["side"] * q, px, fe, now_s, mid_now, "maker", trades_csv, trades_hdr, now_dt, bs.get("spread_bp", 0.0))
            append_csv(fills_csv, fills_hdr, [now_dt.isoformat(), sname, tk, po["side"], q, "maker", round(px, 6), po["placed_mid"], round(mid_now, 6), round(markout_bp, 2), round(cost_bp, 2), mkr_bp, crossed_usd])
            actions.append({"sleeve": sname, "action": "MAKER_FILL", "ticker": tk, "side": po["side"], "px": round(px, 6), "markout_bp": round(markout_bp, 2), "cost_bp": round(cost_bp, 2)})
        elif bs.get("valid") and bs["spread_bp"] <= max_spread_bp:
            # Fallback to L2 VWAP taker cross after 1h
            lvls = books[tk]["asks"] if po["side"] > 0 else books[tk]["bids"]
            vwap, _, _ = walk_l2_fill(lvls, po["order_usd"])
            if vwap > 0:
                q = float(int(round(po["order_usd"] / vwap)))
                if q >= 1.0:
                    fe = q * vwap * (tkr_bp / 1e4)
                    cost_bp = po["side"] * (vwap / mid_now - 1.0) * 1e4 + tkr_bp
                    _apply_position_delta(sl, tk, po["side"] * q, vwap, fe, now_s, mid_now, "taker_fallback", trades_csv, trades_hdr, now_dt, bs["spread_bp"])
                    append_csv(fills_csv, fills_hdr, [now_dt.isoformat(), sname, tk, po["side"], q, "taker_fallback", round(vwap, 6), po["placed_mid"], round(mid_now, 6), 0.0, round(cost_bp, 2), tkr_bp, crossed_usd])
                    actions.append({"sleeve": sname, "action": "TAKER_FALLBACK", "ticker": tk, "side": po["side"], "px": round(vwap, 6), "cost_bp": round(cost_bp, 2)})
    state["pending_maker_orders"] = remaining_pending

    # Check daily DD kill-switch across total portfolio
    today_str = now_dt.strftime("%Y-%m-%d")
    tot_eq_before = sum(sleeve_eq(s) for s in SLEEVE_WEIGHTS)
    if state.get("day_utc") != today_str:
        state["day_utc"] = today_str
        state["halted_dd"] = False
        state["day_start_eq"] = tot_eq_before
    if state.get("n_ticks", 0) == 0 or state.get("day_start_eq", 0) <= 0:
        state["day_start_eq"] = tot_eq_before
    daily_dd = max(0.0, 1.0 - tot_eq_before / state["day_start_eq"])
    if daily_dd >= daily_dd_halt_pct and not state["halted_dd"]:
        state["halted_dd"] = True
        state["kill_switch_count"] = int(state.get("kill_switch_count", 0)) + 1
        actions.append({"sleeve": "PORTFOLIO", "action": "KILL_SWITCH", "daily_dd_pct": round(daily_dd * 100, 2)})

    # 3. SLEEVE 1 (`s55_tier1`): Frozen S55 on Tier-1 Cryptos (Maker-First entry + 15% Hard Stop)
    s55_signals = {}
    sl1 = state["sleeves"]["s55_tier1"]
    for tk in t1_list:
        x, fr_raw = hist.get(tk, (None, []))
        s55_signals[tk] = compute_s55_latest(G, x, fr_raw)

    # Check S55 exits & catastrophe stops
    for tk in list(sl1["positions"].keys()):
        pos = sl1["positions"][tk]
        bs = books.get(tk, {}).get("stats", {})
        sig = s55_signals.get(tk, {})
        if not bs.get("valid"):
            continue
        mk_px = bs["best_bid"] if pos["side"] > 0 else bs["best_ask"]
        age_h = (now_s - int(pos["open_ts"])) / 3600.0
        unrl = pos["side"] * (mk_px / pos["entry_px"] - 1.0)
        reason = "hard_stop" if unrl <= -hard_stop_pct else ("maxhold" if age_h >= maxhold_hours else ("s55_exit" if sig.get("ok") and sig.get("exit_rule") else None))
        if reason:
            lvls = books[tk]["bids"] if pos["side"] > 0 else books[tk]["asks"]
            vwap, _, _ = walk_l2_fill(lvls, pos["qty"] * mk_px)
            fill_px = vwap if vwap > 0 else mk_px
            tkr_bp, _ = fee_tier0_bp(tk, fee_mode)
            fe = pos["qty"] * fill_px * (tkr_bp / 1e4)
            gross = pos["side"] * pos["qty"] * (fill_px - pos["entry_px"])
            sl1["cash"] += gross - fe
            net = gross - pos["fees_paid"] - fe + pos["funding_accrued"]
            append_csv(trades_csv, trades_hdr, [now_dt.isoformat(), "s55_tier1", tk, pos["side"], pos["qty"], pos["entry_px"], round(fill_px, 6), round(gross, 4), round(pos["fees_paid"] + fe, 4), round(pos["funding_accrued"], 4), round(net, 4), reason, bs["spread_bp"]])
            if reason == "hard_stop":
                state["hard_stop_count"] = int(state.get("hard_stop_count", 0)) + 1
            actions.append({"sleeve": "s55_tier1", "action": "CLOSE", "ticker": tk, "reason": reason, "net_usd": round(net, 2)})
            del sl1["positions"][tk]
            sl1["cooldowns"][tk] = now_s + cool_hours * 3600

    # Queue new S55 Maker-First limit entries
    if not state["halted_dd"]:
        pend_tks = {po["ticker"] for po in state["pending_maker_orders"] if po["sleeve"] == "s55_tier1"}
        slots_avail = max(0, 6 - len(sl1["positions"]) - len(pend_tks))
        cands = []
        for tk in t1_list:
            if tk in sl1["positions"] or tk in pend_tks:
                continue
            if now_s < int(sl1["cooldowns"].get(tk, 0)):
                continue
            sig, bs = s55_signals.get(tk, {}), books.get(tk, {}).get("stats", {})
            if not (sig.get("ok") and bs.get("valid")):
                continue
            if bs["spread_bp"] > max_spread_bp:
                continue
            if sig["entry_long"] != sig["entry_short"]:
                cands.append((abs(sig["f7"]), tk, 1 if sig["entry_long"] else -1))
        cands.sort(key=lambda x: -x[0])
        eq1 = sleeve_eq("s55_tier1")
        slot_usd = eq1 / 6.0
        for _, tk, sd in cands[:slots_avail]:
            bs = books[tk]["stats"]
            lim_px = bs["best_bid"] if sd > 0 else bs["best_ask"]
            q = float(int(round(slot_usd / lim_px)))
            if q < 1.0:
                continue
            state["pending_maker_orders"].append(
                {
                    "sleeve": "s55_tier1", "ticker": tk, "side": sd, "qty": q,
                    "limit_px": round(lim_px, 6), "placed_mid": round(bs["mid"], 6),
                    "order_usd": round(q * lim_px, 2), "placed_ts": now_s, "reason": "s55_entry",
                }
            )
            actions.append({"sleeve": "s55_tier1", "action": "POST_MAKER", "ticker": tk, "side": sd, "qty": q, "limit_px": round(lim_px, 6)})

    # 4. SLEEVES 2 & 3 (`xs_carry` + `metals_carry`): Daily 24h Weight Rebalance!
    need_24h = (now_s - int(state.get("last_rebal_24h_ts") or 0)) >= 23 * 3600
    xs_targets, mt_targets = {}, {}
    if need_24h and not state["halted_dd"]:
        xs_hist = {tk: hist[tk] for tk in xs_list if tk in hist}
        xs_targets, new_ema = compute_xs_carry_targets(xs_hist, state.get("xs_ema_weights", {}), k=3)
        state["xs_ema_weights"] = new_ema

        mt_hist = {tk: hist[tk] for tk in mt_list if tk in hist}
        mt_targets = compute_metals_targets(mt_hist)

        for sname, targets in [("xs_carry", xs_targets), ("metals_carry", mt_targets)]:
            sl = state["sleeves"][sname]
            eq_s = sleeve_eq(sname)
            pend_s = {po["ticker"] for po in state["pending_maker_orders"] if po["sleeve"] == sname}
            for tk, w_tgt in targets.items():
                if tk in pend_s:
                    continue
                bs = books.get(tk, {}).get("stats", {})
                if not bs.get("valid") or bs["spread_bp"] > max_spread_bp:
                    continue
                cur_pos = sl["positions"].get(tk)
                cur_signed_q = (cur_pos["side"] * cur_pos["qty"]) if cur_pos else 0.0
                tgt_usd = w_tgt * eq_s
                tgt_signed_q = float(int(round(tgt_usd / bs["mid"])))
                delta_q = tgt_signed_q - cur_signed_q
                if abs(delta_q * bs["mid"]) < max(15.0, 0.02 * eq_s):
                    continue
                # Post Maker-First passive limit at touch (verified on next tick via /margin/trades, fallback L2 VWAP!)
                sd = 1 if delta_q > 0 else -1
                lim_px = bs["best_bid"] if sd > 0 else bs["best_ask"]
                q_abs = abs(delta_q)
                state["pending_maker_orders"].append(
                    {
                        "sleeve": sname, "ticker": tk, "side": sd, "qty": q_abs,
                        "limit_px": round(lim_px, 6), "placed_mid": round(bs["mid"], 6),
                        "order_usd": round(q_abs * lim_px, 2), "placed_ts": now_s, "reason": "rebal_24h",
                    }
                )
                actions.append({"sleeve": sname, "action": "POST_MAKER_REBAL", "ticker": tk, "side": sd, "qty": q_abs, "limit_px": round(lim_px, 6)})
        state["last_rebal_24h_ts"] = now_s

    # 5. Live Vacuum Watch (observational only)
    vacuum_alerts = []
    for base_tk, okx_inst, scale in VACUUM_WATCH:
        tk = env_ticker(base_tk, env)
        bs = books.get(tk, {}).get("stats")
        if not bs or not bs.get("valid"):
            sc_ob, ob = polite_get(sess, base_url, f"/margin/markets/{tk}/orderbook", {"depth": 0})
            if sc_ob != 200:
                continue
            bids = sorted([(float(p), float(q)) for p, q in ob["orderbook"]["bids"]], key=lambda x: -x[0])
            asks = sorted([(float(p), float(q)) for p, q in ob["orderbook"]["asks"]], key=lambda x: x[0])
            bs = compute_book_depth(bids, asks)
        if not bs.get("valid"):
            continue
        okx_px = fetch_okx_last(sess, okx_inst)
        basis_bp = round((bs["mid"] * scale / okx_px - 1.0) * 1e4, 2) if (okx_px and okx_px > 0) else None
        vacuum_alerts.append(
            {
                "ticker": tk,
                "spread_bp": bs["spread_bp"],
                "basis_vs_okx_bp": basis_bp,
                "air_10_150_bid_usd": bs["air_pocket_10_to_150_bid_usd"],
                "air_10_150_ask_usd": bs["air_pocket_10_to_150_ask_usd"],
                "thin_vacuum_flag": min(bs["air_pocket_10_to_150_bid_usd"], bs["air_pocket_10_to_150_ask_usd"]) < 75_000,
            }
        )

    eq_by_sleeve = {s: round(sleeve_eq(s), 4) for s in SLEEVE_WEIGHTS}
    tot_eq_after = round(sum(eq_by_sleeve.values()), 4)
    state["n_ticks"] = int(state.get("n_ticks", 0)) + 1
    state["last_tick_ts"] = now_s
    state["last_tick_utc"] = now_dt.isoformat()
    state["last_equity"] = tot_eq_after
    (ledger_dir / "state.json").write_text(json.dumps(state, indent=2))

    append_csv(
        ledger_dir / "equity.csv",
        ["ts_utc", "total_eq", "s55_tier1_eq", "xs_carry_eq", "metals_carry_eq", "n_open_total", "n_pending_maker", "halted_dd"],
        [
            now_dt.isoformat(),
            tot_eq_after,
            eq_by_sleeve["s55_tier1"],
            eq_by_sleeve["xs_carry"],
            eq_by_sleeve["metals_carry"],
            sum(len(sl["positions"]) for sl in state["sleeves"].values()),
            len(state["pending_maker_orders"]),
            state["halted_dd"],
        ],
    )

    rec = {
        "ts_utc": now_dt.isoformat(),
        "env": env,
        "total_eq": tot_eq_after,
        "sleeve_eq": eq_by_sleeve,
        "n_open": {s: len(state["sleeves"][s]["positions"]) for s in SLEEVE_WEIGHTS},
        "n_pending_maker": len(state["pending_maker_orders"]),
        "halted_dd": state["halted_dd"],
        "actions": actions,
        "s55_signals": {k: {x: v.get(x) for x in ("entry_long", "entry_short", "exit_rule", "f7", "f12", "f13")} for k, v in s55_signals.items()},
        "xs_targets": {k: round(v, 3) for k, v in xs_targets.items() if abs(v) > 0.001},
        "metals_targets": {k: round(v, 3) for k, v in mt_targets.items() if abs(v) > 0.001},
        "vacuum_watch": vacuum_alerts,
    }
    with (ledger_dir / "ticks.jsonl").open("a") as fp:
        fp.write(json.dumps(rec) + "\n")
    return rec


def main():
    ap = argparse.ArgumentParser(description="Full 3-sleeve S7 read-only Kalshi paper trader")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--interval", type=int, default=3600)
    ap.add_argument("--equity", type=float, default=1000.0)
    ap.add_argument("--env", choices=["prod", "demo"], default="prod")
    ap.add_argument("--fee-mode", choices=["fcm", "scm"], default="fcm", help="fcm=12/2bp (conservative default), scm=4/2bp")
    ap.add_argument("--ledger-dir", default=str(ROOT / "paper_ledger"))
    ap.add_argument("--exclude-tickers", default="", help="Comma-separated canonical tickers reserved for another account")
    args = ap.parse_args()

    excl = {t.strip().upper() for t in args.exclude_tickers.split(",") if t.strip()}
    ledger = Path(args.ledger_dir)
    if args.loop:
        while True:
            rec = run_tick(ledger, start_eq=args.equity, env=args.env, fee_mode=args.fee_mode, exclude=excl)
            print(json.dumps({"ts": rec["ts_utc"], "total_eq": rec["total_eq"], "sleeve_eq": rec["sleeve_eq"], "actions": rec["actions"]}, indent=2), flush=True)
            time.sleep(args.interval)
    else:
        rec = run_tick(ledger, start_eq=args.equity, env=args.env, fee_mode=args.fee_mode, exclude=excl)
        print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
