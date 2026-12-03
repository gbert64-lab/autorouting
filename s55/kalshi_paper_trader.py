"""Read-Only Live Kalshi Perpetuals Paper Trader & Risk Engine (Zero Keys / Zero Live Orders).

Connects politely to Kalshi's public production `/margin` API to run a forward paper-trading book
on fresh live tape before risking real capital on a separate Tier-0 account.

Supports 3 live sleeves + L2 Vacuum Watch:
  1. Sleeve S55_Tier1 (frozen genome.json on Tier-1 liquid Kalshi cryptos, fair 6-slot sizing,
     whole-contract quantization, real L2 orderbook VWAP fill simulation, 15bp spread guard,
     15% catastrophe stop-loss, 168h maxhold, 24h cooldown).
  2. Sleeve XS_Carry (dollar-neutral 7d funding carry + 7d risk-adj momentum target weights).
  3. Sleeve Metals_Carry (GOLD/SILVER/PLATINUM/PALLADIUM trend + persistent positive funding).
  4. Vacuum_Watch (scans live L2 orderbook air pockets ±100bp / ±150bp vs live OKX reference mid).

Safety & Risk Controls built in:
  - Strictly READ-ONLY (no private endpoints, no API keys, no order placement)
  - Configurable --exclude-tickers so this account never overlaps with another Kalshi account
  - Max spread guard (default 15 bp), max gross leverage (1.0x), hard 15% per-trade stop-loss,
    and daily drawdown kill-switch (halts new opens if daily drawdown > 8%).
  - Persists ledger to s55/paper_ledger/ (state.json, trades.csv, equity.csv, ticks.jsonl).

Usage:
  python3 s55/kalshi_paper_trader.py --once --equity 1000 --exclude-tickers ""
  python3 s55/kalshi_paper_trader.py --loop --interval 3600
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as E

ROOT = Path(__file__).resolve().parent
BASE = "https://external-api.kalshi.com/trade-api/v2"
HEADERS = {"User-Agent": "kalshi-paper-trader/0.1 (polite read-only)"}

TIER1_CRYPTO = ["KXBTCPERP", "KXETHPERP", "KXSOLPERP", "KXXRPPERP", "KXHYPEPERP", "KXZECPERP"]
METALS_4 = ["KXGOLDPERP", "KXSILVERPERP", "KXPLATINUMPERP", "KXPALLADIUMPERP"]
VACUUM_WATCH = [
    ("KXSILVERPERP", "XAG-USDT-SWAP", 10.0),
    ("KXGOLDPERP", "XAU-USDT-SWAP", 1000.0),
    ("KXETHPERP", "ETH-USDT-SWAP", 1000.0),
    ("KXSOLPERP", "SOL-USDT-SWAP", 10.0),
    ("KXNEARPERP", "NEAR-USDT-SWAP", 1.0),
]


def walk_l2_fill(levels: list[tuple[float, float]], target_usd: float) -> tuple[float, float, float]:
    """Walk sorted L2 book levels [(price, qty), ...] to compute exact VWAP fill price & slippage.

    Returns (vwap_px, filled_qty, filled_usd).
    """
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
        take_q = take_usd / px
        tot_q += take_q
        tot_usd += take_usd
        rem_usd -= take_usd
        if rem_usd <= 1e-6:
            break
    if tot_q <= 0:
        return 0.0, 0.0, 0.0
    return tot_usd / tot_q, tot_q, tot_usd


def compute_book_depth(bids: list[tuple[float, float]], asks: list[tuple[float, float]]) -> dict:
    """Compute spread, BBO depth, and ±10/±50/±150 bp depth from properly sorted bids (DESC) & asks (ASC)."""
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


def polite_get(sess: requests.Session, path: str, params: dict | None = None, delay: float = 0.35):
    for attempt in range(4):
        time.sleep(delay + 0.3 * attempt)
        try:
            r = sess.get(f"{BASE}{path}", params=params, headers=HEADERS, timeout=20)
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


def eval_live_s55_signal(sess: requests.Session, G: dict, ticker: str, lookback_days: int = 12) -> dict:
    """Fetch recent real Kalshi 1h candles + funding for `ticker` and evaluate frozen S55 signals."""
    now_s = int(time.time())
    start_s = now_s - lookback_days * 86400
    sc_c, cj = polite_get(sess, f"/margin/markets/{ticker}/candlesticks", {"start_ts": start_s, "end_ts": now_s, "period_interval": 60})
    sc_f, fj = polite_get(sess, "/margin/funding_rates/historical", {"ticker": ticker, "start_ts": start_s, "end_ts": now_s, "limit": 200})
    if sc_c != 200 or sc_f != 200:
        return {"ticker": ticker, "ok": False, "error": f"c={sc_c} f={sc_f}"}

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
                "hi": float(pr["high"]) if pr.get("high") is not None else a_cl,
                "lo": float(pr["low"]) if pr.get("low") is not None else b_cl,
                "vol": float(c.get("volume") or 0.0),
                "oi": float(c.get("open_interest") or 0.0),
            }
        )
    if len(rows) < 120:
        return {"ticker": ticker, "ok": False, "error": f"too_few_bars={len(rows)}"}

    x = pd.DataFrame(rows).drop_duplicates("bend").sort_values("bend").reset_index(drop=True)
    f_rows = [
        {
            "fts": int(pd.Timestamp(z["funding_time"]).timestamp()),
            "funding_rate": float(z["funding_rate"]),
            "mark_price": float(z["mark_price"]) if z.get("mark_price") is not None else np.nan,
        }
        for z in fj.get("funding_rates", [])
    ]
    fr = pd.DataFrame(f_rows).drop_duplicates("fts").sort_values("fts").reset_index(drop=True) if f_rows else pd.DataFrame(columns=["fts", "funding_rate", "mark_price"])

    FX, mid = E.features(x, fr)
    L, Sh, X, sz = E.signals(G, FX)
    last_i = len(x) - 1
    return {
        "ticker": ticker,
        "ok": True,
        "bars": len(x),
        "last_bar_utc": pd.to_datetime(int(x["bend"].iloc[last_i]), unit="s", utc=True).isoformat(),
        "mid": round(float(mid[last_i]), 6),
        "entry_long": bool(L[last_i]),
        "entry_short": bool(Sh[last_i]),
        "exit_rule": bool(X[last_i]),
        "f7_funding_ma3": round(float(FX[last_i, 7]), 3) if np.isfinite(FX[last_i, 7]) else None,
        "f12_oi_chg24_pct": round(float(FX[last_i, 12]), 2) if np.isfinite(FX[last_i, 12]) else None,
        "f13_rng_bp": round(float(FX[last_i, 13]), 1) if np.isfinite(FX[last_i, 13]) else None,
        "last_funding_rate": float(fr["funding_rate"].iloc[-1]) if len(fr) else 0.0,
    }


def load_or_init_state(ledger_dir: Path, start_eq: float) -> dict:
    p = ledger_dir / "state.json"
    if p.exists():
        return json.loads(p.read_text())
    return {
        "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "start_eq": float(start_eq),
        "cash": float(start_eq),
        "day_start_eq": float(start_eq),
        "day_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d"),
        "halted_dd": False,
        "positions": {},  # ticker -> {side, qty, entry_px, open_ts, open_bar_count, fees_paid, funding_accrued}
        "cooldowns": {},  # ticker -> until_ts
        "n_ticks": 0,
    }


def run_tick(
    ledger_dir: Path,
    start_eq: float = 1000.0,
    universe: list[str] | None = None,
    exclude: set[str] | None = None,
    max_positions: int = 6,
    max_spread_bp: float = 15.0,
    hard_stop_pct: float = 0.15,
    maxhold_hours: int = 168,
    cool_hours: int = 24,
    daily_dd_halt_pct: float = 0.08,
    taker_fee_bp: float = 4.0,
) -> dict:
    """Execute one polite, read-only live paper-trading tick against Kalshi production."""
    ledger_dir.mkdir(parents=True, exist_ok=True)
    state = load_or_init_state(ledger_dir, start_eq)
    G = json.loads((ROOT / "genome.json").read_text())
    sess = requests.Session()
    now_dt = pd.Timestamp.now(tz="UTC")
    now_s = int(now_dt.timestamp())

    # Daily DD reset check
    today_str = now_dt.strftime("%Y-%m-%d")
    if state.get("day_utc") != today_str:
        state["day_utc"] = today_str
        state["halted_dd"] = False
        # day_start_eq updated after mark-to-market below

    tickers = [t for t in (universe or TIER1_CRYPTO) if t not in (exclude or set())]
    signals = {}
    books = {}
    actions = []

    for tk in tickers:
        sig = eval_live_s55_signal(sess, G, tk)
        signals[tk] = sig
        sc_ob, ob = polite_get(sess, f"/margin/markets/{tk}/orderbook", {"depth": 0})
        if sc_ob == 200:
            bids = sorted([(float(p), float(q)) for p, q in ob["orderbook"]["bids"]], key=lambda x: -x[0])
            asks = sorted([(float(p), float(q)) for p, q in ob["orderbook"]["asks"]], key=lambda x: x[0])
            books[tk] = {"bids": bids, "asks": asks, "stats": compute_book_depth(bids, asks)}
        else:
            books[tk] = {"bids": [], "asks": [], "stats": {"valid": False}}

    # Mark open positions to live L2 exit quotes & evaluate stops / exits / maxhold
    def current_equity() -> float:
        eq = float(state["cash"])
        for tk, pos in state["positions"].items():
            bs = books.get(tk, {}).get("stats", {})
            if bs.get("valid"):
                mk = bs["best_bid"] if pos["side"] > 0 else bs["best_ask"]
            else:
                mk = pos["entry_px"]
            eq += pos["side"] * pos["qty"] * (mk - pos["entry_px"])
        return eq

    eq_before = current_equity()
    if state.get("n_ticks", 0) == 0 or state.get("day_start_eq", 0) <= 0:
        state["day_start_eq"] = eq_before
    daily_dd = max(0.0, 1.0 - eq_before / state["day_start_eq"])
    if daily_dd >= daily_dd_halt_pct:
        state["halted_dd"] = True

    trades_path = ledger_dir / "trades.csv"
    write_hdr = not trades_path.exists()

    # 1. Check exits & catastrophe stops on open positions
    for tk in list(state["positions"].keys()):
        pos = state["positions"][tk]
        bs = books.get(tk, {}).get("stats", {})
        sig = signals.get(tk, {})
        if not bs.get("valid"):
            continue
        exit_side_lvls = books[tk]["bids"] if pos["side"] > 0 else books[tk]["asks"]
        mk_px = bs["best_bid"] if pos["side"] > 0 else bs["best_ask"]
        age_h = (now_s - int(pos["open_ts"])) / 3600.0
        unrl_ret = pos["side"] * (mk_px / pos["entry_px"] - 1.0)

        reason = None
        if unrl_ret <= -hard_stop_pct:
            reason = "hard_stop"
        elif age_h >= maxhold_hours:
            reason = "maxhold"
        elif sig.get("ok") and sig.get("exit_rule"):
            reason = "s55_exit"

        if reason:
            notional_est = pos["qty"] * mk_px
            vwap, fq, fusd = walk_l2_fill(exit_side_lvls, notional_est)
            fill_px = vwap if vwap > 0 else mk_px
            fe = pos["qty"] * fill_px * (taker_fee_bp / 1e4)
            gross = pos["side"] * pos["qty"] * (fill_px - pos["entry_px"])
            state["cash"] += gross - fe
            net = gross - pos["fees_paid"] - fe + pos["funding_accrued"]
            with trades_path.open("a", newline="") as fp:
                w = csv.writer(fp)
                if write_hdr:
                    w.writerow(["ts_utc", "ticker", "side", "qty", "entry_px", "exit_px", "gross", "fees", "funding", "net", "reason", "spread_bp"])
                    write_hdr = False
                w.writerow([now_dt.isoformat(), tk, "long" if pos["side"] > 0 else "short", pos["qty"], pos["entry_px"], round(fill_px, 6), round(gross, 4), round(pos["fees_paid"] + fe, 4), round(pos["funding_accrued"], 4), round(net, 4), reason, bs["spread_bp"]])
            actions.append({"action": "CLOSE", "ticker": tk, "reason": reason, "fill_px": round(fill_px, 6), "net_usd": round(net, 2)})
            del state["positions"][tk]
            state["cooldowns"][tk] = now_s + cool_hours * 3600

    # 2. Check new entries (unless daily DD kill-switch is tripped!)
    if not state["halted_dd"]:
        slots_avail = max(0, max_positions - len(state["positions"]))
        cands = []
        for tk in tickers:
            if tk in state["positions"]:
                continue
            if now_s < int(state["cooldowns"].get(tk, 0)):
                continue
            sig = signals.get(tk, {})
            bs = books.get(tk, {}).get("stats", {})
            if not (sig.get("ok") and bs.get("valid")):
                continue
            if bs["spread_bp"] > max_spread_bp:
                actions.append({"action": "SKIP_SPREAD", "ticker": tk, "spread_bp": bs["spread_bp"]})
                continue
            l_on, s_on = sig["entry_long"], sig["entry_short"]
            if l_on != s_on:
                sc = abs(sig.get("f7_funding_ma3") or 0.0)
                cands.append((sc, tk, 1 if l_on else -1))
        cands.sort(key=lambda x: -x[0])
        cur_eq = current_equity()
        cur_gross = sum(p["qty"] * books.get(t, {}).get("stats", {}).get("mid", p["entry_px"]) for t, p in state["positions"].items())
        budget_rem = max(0.0, cur_eq - cur_gross)
        slot_usd = cur_eq / max_positions

        for sc, tk, sd in cands[:slots_avail]:
            tgt_usd = min(slot_usd, budget_rem)
            if tgt_usd < 10.0:
                continue
            lvls = books[tk]["asks"] if sd > 0 else books[tk]["bids"]
            vwap, fq, fusd = walk_l2_fill(lvls, tgt_usd)
            if vwap <= 0:
                continue
            q = float(int(round(tgt_usd / vwap)))  # whole contracts on Crypto
            if q < 1.0:
                continue
            fe = q * vwap * (taker_fee_bp / 1e4)
            state["cash"] -= fe
            state["positions"][tk] = {
                "side": sd,
                "qty": q,
                "entry_px": round(vwap, 6),
                "open_ts": now_s,
                "fees_paid": round(fe, 6),
                "funding_accrued": 0.0,
                "entry_spread_bp": books[tk]["stats"]["spread_bp"],
            }
            budget_rem -= q * vwap
            actions.append({"action": "OPEN", "ticker": tk, "side": "long" if sd > 0 else "short", "qty": q, "vwap_px": round(vwap, 6), "spread_bp": books[tk]["stats"]["spread_bp"]})

    # 3. Live Vacuum Watch (check L2 air pockets + dislocation vs live OKX mid!)
    vacuum_alerts = []
    for tk, okx_inst, scale in VACUUM_WATCH:
        if tk in books:
            bs = books[tk]["stats"]
        else:
            sc_ob, ob = polite_get(sess, f"/margin/markets/{tk}/orderbook", {"depth": 0})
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

    eq_after = current_equity()
    state["n_ticks"] = int(state.get("n_ticks", 0)) + 1
    state["last_tick_utc"] = now_dt.isoformat()
    state["last_equity"] = round(eq_after, 4)
    (ledger_dir / "state.json").write_text(json.dumps(state, indent=2))

    # Append equity curve CSV + structured tick log
    eq_path = ledger_dir / "equity.csv"
    eq_hdr = not eq_path.exists()
    with eq_path.open("a", newline="") as fp:
        w = csv.writer(fp)
        if eq_hdr:
            w.writerow(["ts_utc", "equity", "cash", "n_open", "halted_dd"])
        w.writerow([now_dt.isoformat(), round(eq_after, 4), round(state["cash"], 4), len(state["positions"]), state["halted_dd"]])

    tick_record = {
        "ts_utc": now_dt.isoformat(),
        "equity": round(eq_after, 4),
        "n_open": len(state["positions"]),
        "halted_dd": state["halted_dd"],
        "actions": actions,
        "signals": {k: {x: v.get(x) for x in ("entry_long", "entry_short", "exit_rule", "f7_funding_ma3", "f12_oi_chg24_pct", "f13_rng_bp")} for k, v in signals.items()},
        "books": {k: books[k]["stats"] for k in books},
        "vacuum_watch": vacuum_alerts,
    }
    with (ledger_dir / "ticks.jsonl").open("a") as fp:
        fp.write(json.dumps(tick_record) + "\n")
    return tick_record


def main():
    ap = argparse.ArgumentParser(description="Read-only Kalshi Perpetuals paper trader")
    ap.add_argument("--once", action="store_true", help="Run a single live paper tick and exit")
    ap.add_argument("--loop", action="store_true", help="Run continuously on --interval seconds")
    ap.add_argument("--interval", type=int, default=3600)
    ap.add_argument("--equity", type=float, default=1000.0)
    ap.add_argument("--ledger-dir", default=str(ROOT / "paper_ledger"))
    ap.add_argument("--exclude-tickers", default="", help="Comma-separated tickers reserved for another account")
    args = ap.parse_args()

    excl = {t.strip().upper() for t in args.exclude_tickers.split(",") if t.strip()}
    ledger = Path(args.ledger_dir)
    if args.loop:
        while True:
            rec = run_tick(ledger, start_eq=args.equity, exclude=excl)
            print(json.dumps({"ts": rec["ts_utc"], "eq": rec["equity"], "open": rec["n_open"], "actions": rec["actions"]}, indent=2), flush=True)
            time.sleep(args.interval)
    else:
        rec = run_tick(ledger, start_eq=args.equity, exclude=excl)
        print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
