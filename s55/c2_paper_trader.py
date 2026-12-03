#!/usr/bin/env python3
"""Standalone Read-Only Kalshi Perpetuals Paper Runner: Frozen C2_Bagged_Bandit vs Shadow Live S55.

ZERO repo dependencies — drop this single file on any Python 3.10+ box with:
  pip install numpy pandas requests

Strictly READ-ONLY (zero API keys, zero live orders). Politely polls Kalshi's public `/margin` API
and tracks TWO side-by-side forward paper books on identical live L2 orderbooks & real funding:
  1. `C2_Bagged_Bandit`: 6 frozen Train-bootstrapped risk sub-books (weights 10/9/6/2/2/1 of 30)
     with inverse-vol parity, breakeven/ratchet profit-lock stop, and causal 0.75x-1.25x 45d bandit.
  2. `Shadow_Live_S55`: exact mirror of Live S55 (Top-10, 4 slots, 15% hard stop, equal free-equity).

Usage:
  python3 c2_paper_trader.py --once --equity 1000 --fee-mode fcm
  python3 c2_paper_trader.py --loop --interval 3600 --equity 1000 --fee-mode fcm
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

ET = ZoneInfo("America/New_York")
LAG = [1, 2, 3, 6, 12, 24, 48, 72, 120, 168]
CV = [-1000, -500, -250, -100, -50, -25, -10, -5, -2, -1, -0.5, -0.25, 0, 0.25, 0.5, 1, 2, 5, 10, 25, 50, 100, 250, 500, 1000]

BASE_URLS = {
    "prod": "https://external-api.kalshi.com/trade-api/v2",
    "demo": "https://external-api.demo.kalshi.co/trade-api/v2",
}
HEADERS = {"User-Agent": "kalshi-c2-paper-trader/1.0 (polite read-only)"}

LIVE_TOP10 = [
    "KXSUIPERP", "KXXRPPERP", "KXLINKPERP", "KXNEARPERP", "KXZECPERP",
    "KXETHPERP", "KXBCHPERP", "KXSILVERPERP", "KXSOLPERP", "KXAAVEPERP",
]

# Exact frozen xpr-13626 genome JSON (byte-for-byte identical to S55_live__full_copy_65bc.txt)
GENOME_XPR_13626 = json.loads(
    '{"born_generation":8,"cooldown_idx":4,"entry_long":{"And":[{"Cmp":["Gt",{"Feature":13},{"Const":23}]},'
    '{"Or":[{"Or":[{"Or":[{"Cmp":["Gt",{"Feature":13},{"Const":23}]},{"Cmp":["Gt",{"Abs":{"Neg":{"Feature":26}}},'
    '{"Lag":[{"Feature":22},5]}]}]},{"Or":[{"Cmp":["Ge",{"Sub":[{"Feature":11},{"Feature":14}]},{"Add":[{"Abs":'
    '{"Const":10}},{"Feature":20}]}]},{"Cmp":["Le",{"Sub":[{"Sub":[{"Feature":0},{"Feature":0}]},{"Max":[{"Feature":8},'
    '{"Feature":13}]}]},{"Feature":18}]}]}]},{"Cmp":["Lt",{"Mul":[{"Neg":{"Const":7}},{"Min":[{"Feature":10},'
    '{"Const":19}]}]},{"Max":[{"Feature":9},{"Min":[{"Const":5},{"Add":[{"Feature":5},{"Const":6}]}]}]}]}]}]},'
    '"entry_short":{"And":[{"Or":[{"Cmp":["Lt",{"Add":[{"Mul":[{"Const":5},{"Feature":2}]},{"Const":0}]},'
    '{"Lag":[{"Add":[{"Feature":23},{"Feature":16}]},7]}]},{"Cmp":["Lt",{"Feature":7},{"Lag":[{"Feature":7},2]}]}]},'
    '{"Or":[{"Or":[{"And":[{"Cmp":["Gt",{"Feature":6},{"Min":[{"Lag":[{"Feature":15},5]},{"Sub":[{"Feature":15},'
    '{"Feature":1}]}]}]},{"Cmp":["Lt",{"Feature":7},{"Lag":[{"Feature":7},2]}]}]},{"Cmp":["Lt",{"Abs":{"Const":16}},'
    '{"Lag":[{"Feature":7},0]}]}]},{"Or":[{"Cmp":["Lt",{"Max":[{"Const":18},{"Const":23}]},{"Const":20}]},'
    '{"Cmp":["Lt",{"Abs":{"Const":3}},{"Lag":[{"Feature":6},7]}]}]}]}]},"exit_rule":{"And":[{"Cmp":["Ge",'
    '{"Mul":[{"Neg":{"Feature":19}},{"Sub":[{"Const":23},{"Abs":{"Feature":12}}]}]},{"Min":[{"Abs":{"Add":'
    '[{"Const":20},{"Const":10}]}},{"Min":[{"Feature":7},{"Add":[{"Feature":4},{"Feature":12}]}]}]}]},'
    '{"Or":[{"Cmp":["Le",{"Mul":[{"Neg":{"Feature":25}},{"Sub":[{"Const":24},{"Feature":9}]}]},{"Min":[{"Mul":'
    '[{"Feature":22},{"Const":12}]},{"Feature":13}]}]},{"Cmp":["Gt",{"Div":[{"Min":[{"Neg":{"Const":4}},'
    '{"Feature":10}]},{"Div":[{"Mul":[{"Feature":12},{"Feature":9}]},{"Const":13}]}]},{"Add":[{"Feature":14},'
    '{"Feature":16}]}]}]}]},"id":"xpr-13626","max_hold_idx":3,"notional_idx":4,"parents":[""],"size":{"Abs":'
    '{"Abs":{"Max":[{"Abs":{"Mul":[{"Add":[{"Neg":{"Const":0}},{"Sub":[{"Const":5},{"Const":20}]}]},{"Neg":'
    '{"Lag":[{"Const":0},4]}}]}},{"Abs":{"Add":[{"Add":[{"Feature":9},{"Const":2}]},{"Div":[{"Feature":13},'
    '{"Const":14}]}]}}]}}}}'
)

# Frozen C2 Bagged Risk Profiles (locked Dec 2, 2026 from 30 Train block-bootstraps, identical under FCM & SCM)
C2_SUBBOOKS = [
    {"id": "c2_b1", "weight": 10 / 30, "stop": 0.08, "profit_lock": False, "vol_scale": True, "soft_bandit": True},
    {"id": "c2_b2", "weight": 9 / 30, "stop": 0.12, "profit_lock": True, "vol_scale": True, "soft_bandit": True},
    {"id": "c2_b3", "weight": 6 / 30, "stop": 0.08, "profit_lock": True, "vol_scale": True, "soft_bandit": True},
    {"id": "c2_b4", "weight": 2 / 30, "stop": 0.12, "profit_lock": False, "vol_scale": False, "soft_bandit": True},
    {"id": "c2_b5", "weight": 2 / 30, "stop": 0.15, "profit_lock": True, "vol_scale": True, "soft_bandit": True},
    {"id": "c2_b6", "weight": 1 / 30, "stop": 0.08, "profit_lock": False, "vol_scale": False, "soft_bandit": True},
]
SHADOW_LIVE_CFG = {"id": "shadow_live_s55", "weight": 1.0, "stop": 0.15, "profit_lock": False, "vol_scale": False, "soft_bandit": False}


# --- Embedded Exact Everline Feature & AST Evaluator ---
def _zrel(s: pd.Series, w: int, minp: int = 12) -> pd.Series:
    m = s.rolling(w, min_periods=minp).mean()
    sd = s.rolling(w, min_periods=minp).std(ddof=0)
    z = (s - m) / sd
    z[sd == 0] = np.nan
    return z


def compute_features(x: pd.DataFrame, fr: pd.DataFrame):
    x = x.reset_index(drop=True)
    n = len(x)
    mid = (x.bid + x.ask) / 2.0
    lm = np.log(mid)
    F = {}
    lr = lambda k: (lm - lm.shift(k)) * 1e4
    r1 = lr(1)
    F[0], F[1], F[2], F[3] = r1, lr(6), lr(24), lr(72)
    ema = mid.ewm(alpha=2.0 / 49.0, adjust=False).mean()
    prem = (mid - ema) / ema * 1e4
    prem[np.arange(n) < 11] = np.nan
    F[4] = prem
    F[5] = prem - prem.shift(24)

    def rv(k):
        s = r1.rolling(k - 1, min_periods=k - 1).std(ddof=0)
        s[np.arange(n) <= k] = np.nan
        return s

    F[8], F[9] = rv(24), rv(72)
    F[10] = (x.ask - x.bid) / mid * 1e4
    vm = x.vol.rolling(48, min_periods=12).mean()
    v11 = x.vol / vm - 1.0
    v11[vm <= 0] = np.nan
    F[11] = v11
    oi = x.oi
    o24 = oi.shift(24)
    oc = (oi / o24 - 1.0) * 100.0
    oc[(o24 <= 0) | o24.isna()] = np.nan
    F[12] = oc
    F[13] = (x.hi - x.lo) / mid * 1e4
    hrs = np.array([pd.Timestamp(int(t), unit="s", tz="UTC").tz_convert(ET).hour for t in x.bend])
    F[14] = pd.Series(np.sin(2.0 * np.pi * hrs / 24.0))
    F[15] = pd.Series(np.cos(2.0 * np.pi * hrs / 24.0))

    fr = fr.sort_values("fts") if len(fr) else fr
    ft = fr.fts.values if len(fr) else np.array([], dtype=np.int64)
    rr = fr.funding_rate.values * 1e6 if len(fr) else np.array([], dtype=float)
    idx = np.searchsorted(ft, x.bend.values, side="left") - 1
    rs = pd.Series(rr)
    ma3 = rs.rolling(3, min_periods=1).mean().values if len(rr) else np.array([])
    mean30 = rs.rolling(30, min_periods=1).mean().values if len(rr) else np.array([])
    z30 = _zrel(rs, 30).values if len(rr) else np.array([])
    run = np.zeros(len(rr))
    for i in range(len(rr)):
        sgn = np.sign(rr[i])
        run[i] = 0.0 if sgn == 0 else sgn * (abs(run[i - 1]) + 1 if i > 0 and np.sign(rr[i - 1]) == sgn else 1)

    def pick(arr):
        out = np.full(n, np.nan)
        ok = (idx >= 0) & (idx < len(arr))
        if ok.any():
            out[ok] = arr[idx[ok]]
        return pd.Series(out)

    F[6], F[7], F[16], F[17], F[18] = pick(rr), pick(ma3), pick(z30), pick(mean30), pick(run)
    b19 = []
    for t in x.bend:
        e = pd.Timestamp(int(t), unit="s", tz="UTC").tz_convert(ET)
        d0 = e.date()
        cands = [pd.Timestamp(dt.datetime(dd.year, dd.month, dd.day, h), tz=ET) for dd in (d0, d0 + dt.timedelta(days=1)) for h in (0, 8, 16)]
        nb = min(c for c in cands if c > e)
        b19.append(math.ceil((nb - e).total_seconds() / 3600.0))
    F[19] = pd.Series(b19, dtype=float)
    pm = mid.shift(1).rolling(48, min_periods=48).max()
    F[20] = (mid - pm) / pm * 1e4
    F[21], F[22], F[23] = _zrel(x.vol, 48), _zrel(r1, 48), _zrel(x.vol, 24)
    mn = mid.rolling(24, min_periods=24).min()
    mx = mid.rolling(24, min_periods=24).max()
    cp = (mid - mn) / (mx - mn)
    cp[mx == mn] = np.nan
    F[24] = cp
    f8 = F[8]
    v = f8.dropna()
    F[25] = _zrel(v, 96).reindex(f8.index)
    F[26] = lr(4)
    return np.column_stack([F[i].values.astype(float) for i in range(27)]), mid.values


def _ev(node, FX: np.ndarray, n: int) -> np.ndarray:
    (k, v), = node.items()
    if k == "Feature":
        return FX[:, v]
    if k == "Const":
        return np.full(n, float(CV[v]))
    if k == "Neg":
        return -_ev(v, FX, n)
    if k == "Abs":
        return np.abs(_ev(v, FX, n))
    if k in ("Add", "Sub", "Mul", "Div", "Min", "Max"):
        a, b = _ev(v[0], FX, n), _ev(v[1], FX, n)
        with np.errstate(all="ignore"):
            return {"Add": a + b, "Sub": a - b, "Mul": a * b, "Div": a / b, "Min": np.minimum(a, b), "Max": np.maximum(a, b)}[k]
    if k == "Lag":
        a = _ev(v[0], FX, n)
        L = LAG[v[1]]
        out = np.full(n, np.nan)
        out[L:] = a[:-L]
        return out
    if k == "Cmp":
        op, a_n, b_n = v
        a, b = _ev(a_n, FX, n), _ev(b_n, FX, n)
        with np.errstate(invalid="ignore"):
            r = {"Gt": a > b, "Ge": a >= b, "Lt": a < b, "Le": a <= b}[op]
        return r.astype(float)
    if k == "And":
        r = np.ones(n, dtype=bool)
        for c in v:
            r &= _ev(c, FX, n) > 0.5
        return r.astype(float)
    if k == "Or":
        r = np.zeros(n, dtype=bool)
        for c in v:
            r |= _ev(c, FX, n) > 0.5
        return r.astype(float)
    raise ValueError(k)


def eval_genome(G: dict, FX: np.ndarray):
    n = len(FX)
    return _ev(G["entry_long"], FX, n) > 0.5, _ev(G["entry_short"], FX, n) > 0.5, _ev(G["exit_rule"], FX, n) > 0.5


# --- Kalshi Public API + Execution Helpers ---
def env_ticker(tk: str, env: str) -> str:
    return f"{tk}1" if (env == "demo" and not tk.endswith("1")) else tk


def taker_fee_bp(ticker: str, fee_mode: str) -> float:
    base_tk = ticker[:-1] if ticker.endswith("1") else ticker
    if base_tk in ("KXSILVERPERP", "KXGOLDPERP", "KXPLATINUMPERP", "KXPALLADIUMPERP", "KXUSTECH100PERP", "KXUS500PERP"):
        return 0.24 if fee_mode == "scm" else 0.72
    return 4.0 if fee_mode == "scm" else 12.0


def walk_l2_fill(levels: list[tuple[float, float]], target_usd: float) -> float:
    if not levels or target_usd <= 0:
        return 0.0
    rem, tot_q, tot_usd = float(target_usd), 0.0, 0.0
    for px, q in levels:
        if px <= 0 or q <= 0:
            continue
        take = min(rem, px * q)
        tot_q += take / px
        tot_usd += take
        rem -= take
        if rem <= 1e-6:
            break
    return (tot_usd / tot_q) if tot_q > 0 else 0.0


def polite_get(sess: requests.Session, base_url: str, path: str, params: dict | None = None, delay: float = 0.30):
    for a in range(4):
        time.sleep(delay + 0.3 * a)
        try:
            r = sess.get(f"{base_url}{path}", params=params, headers=HEADERS, timeout=20)
            if r.status_code == 200:
                return 200, r.json()
            if r.status_code == 429:
                time.sleep(2.0 + a)
                continue
            return r.status_code, r.text[:200]
        except Exception as e:
            if a == 3:
                return 0, str(e)
    return 0, "fail"


def append_csv(path: Path, header: list[str], row: list):
    need = not path.exists()
    with path.open("a", newline="") as fp:
        w = csv.writer(fp)
        if need:
            w.writerow(header)
        w.writerow(row)


def init_state(ledger_dir: Path, start_eq: float) -> dict:
    p = ledger_dir / "state.json"
    if p.exists():
        return json.loads(p.read_text())
    now_iso = pd.Timestamp.now(tz="UTC").isoformat()
    return {
        "created_utc": now_iso,
        "start_eq": float(start_eq),
        "last_tick_ts": 0,
        "day_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d"),
        "c2_day_start_eq": float(start_eq),
        "c2_halted_dd": False,
        "n_ticks": 0,
        "books": {
            cfg["id"]: {
                "cfg": cfg,
                "start_eq": round(start_eq * cfg["weight"], 4),
                "cash": round(start_eq * cfg["weight"], 4),
                "positions": {},
                "cooldowns": {},
                "closed_hist": {},  # ticker -> [(close_ts, ret_on_notional)]
            }
            for cfg in (C2_SUBBOOKS + [SHADOW_LIVE_CFG])
        },
    }


def step_subbook(
    bk: dict,
    tickers: list[str],
    signals: dict,
    books: dict,
    fr_map: dict,
    prev_ts: int,
    now_s: int,
    now_iso: str,
    fee_mode: str,
    halted: bool,
    trades_csv: Path,
) -> tuple[float, list[dict]]:
    cfg = bk["cfg"]
    acts = []
    # 1. Accrue real funding settlements since prev_ts
    if prev_ts > 0:
        for tk, pos in bk["positions"].items():
            bs = books.get(tk, {})
            mk = bs.get("mid", pos["entry_px"]) if bs.get("valid") else pos.get("last_mark", pos["entry_px"])
            for r in fr_map.get(tk, []):
                fts = int(pd.Timestamp(r["funding_time"]).timestamp())
                if prev_ts < fts <= now_s:
                    pay = -pos["side"] * pos["qty"] * (float(r["mark_price"]) if r.get("mark_price") is not None else mk) * float(r["funding_rate"])
                    bk["cash"] += pay
                    pos["funding_accrued"] = round(pos.get("funding_accrued", 0.0) + pay, 6)

    def mark_eq() -> float:
        eq = float(bk["cash"])
        for tk, pos in bk["positions"].items():
            bs = books.get(tk, {})
            if bs.get("valid"):
                mk = bs["best_bid"] if pos["side"] > 0 else bs["best_ask"]
                pos["last_mark"] = mk
            else:
                mk = float(pos.get("last_mark", pos["entry_px"]))
            eq += pos["side"] * pos["qty"] * (mk - pos["entry_px"])
        return eq

    # 2. Check stops (with profit-lock ratchet!), maxhold, and S55 exit_rule
    trades_hdr = ["ts_utc", "book_id", "ticker", "side", "qty", "entry_px", "exit_px", "gross", "fees", "funding", "net", "reason", "spread_bp"]
    for tk in list(bk["positions"].keys()):
        pos = bk["positions"][tk]
        bs = books.get(tk, {})
        sig = signals.get(tk, {})
        if not bs.get("valid"):
            continue
        mk = bs["best_bid"] if pos["side"] > 0 else bs["best_ask"]
        cur_ret = pos["side"] * (mk / pos["entry_px"] - 1.0)
        peak_ret = float(pos.get("peak_ret", 0.0))

        # Active stop floor (strictly from peak_ret seen BEFORE current check!)
        stop_floor = -float(cfg["stop"])
        stop_reason = "stop"
        if cfg["profit_lock"]:
            if peak_ret >= 0.20:
                stop_floor = max(stop_floor, peak_ret - 0.08)
                stop_reason = "profit_trail"
            elif peak_ret >= 0.10:
                stop_floor = max(stop_floor, 0.01)
                stop_reason = "profit_be"

        age_h = (now_s - int(pos["open_ts"])) / 3600.0
        reason = None
        if cur_ret <= stop_floor:
            reason = stop_reason
        elif age_h >= 168.0:
            reason = "maxhold"
        elif sig.get("ok") and sig.get("exit_rule"):
            reason = "s55_exit"

        if reason:
            lvls = bs["bids"] if pos["side"] > 0 else bs["asks"]
            vwap = walk_l2_fill(lvls, pos["qty"] * mk)
            fill_px = vwap if vwap > 0 else mk
            fe = pos["qty"] * fill_px * (taker_fee_bp(tk, fee_mode) / 1e4)
            gross = pos["side"] * pos["qty"] * (fill_px - pos["entry_px"])
            bk["cash"] += gross - fe
            net = gross - pos["fees_paid"] - fe + pos["funding_accrued"]
            notional = pos["qty"] * pos["entry_px"]
            bk.setdefault("closed_hist", {}).setdefault(tk, []).append([now_s, round(net / notional, 6) if notional > 0 else 0.0])
            append_csv(trades_csv, trades_hdr, [now_iso, cfg["id"], tk, pos["side"], pos["qty"], pos["entry_px"], round(fill_px, 6), round(gross, 4), round(pos["fees_paid"] + fe, 4), round(pos["funding_accrued"], 4), round(net, 4), reason, bs["spread_bp"]])
            acts.append({"book": cfg["id"], "action": "CLOSE", "ticker": tk, "reason": reason, "net_usd": round(net, 2)})
            del bk["positions"][tk]
            bk["cooldowns"][tk] = now_s + 24 * 3600
        else:
            if cur_ret > peak_ret:
                pos["peak_ret"] = round(cur_ret, 6)

    # 3. Check new entries (max 4 slots, 15bp spread guard, 1.0x gross cap)
    if not halted:
        slots_avail = max(0, 4 - len(bk["positions"]))
        cands = []
        for tk in tickers:
            if tk in bk["positions"] or now_s < int(bk["cooldowns"].get(tk, 0)):
                continue
            sig, bs = signals.get(tk, {}), books.get(tk, {})
            if not (sig.get("ok") and bs.get("valid")):
                continue
            if bs["spread_bp"] > 15.0:
                continue
            if sig["entry_long"] != sig["entry_short"]:
                cands.append((abs(sig.get("f7") or 0.0), tk, 1 if sig["entry_long"] else -1))
        cands.sort(key=lambda x: -x[0])
        chosen = cands[:slots_avail]
        if chosen:
            cur_eq = mark_eq()
            cur_gross = sum(p["qty"] * books.get(t, {}).get("mid", p["entry_px"]) for t, p in bk["positions"].items())
            budget_rem = max(0.0, cur_eq - cur_gross)
            slot_base = cur_eq / 4.0

            tgts = []
            for _, tk, sd in chosen:
                t_usd = slot_base
                sig = signals[tk]
                if cfg["vol_scale"] and sig.get("ann_vol") and sig["ann_vol"] > 0:
                    t_usd *= float(np.clip(0.65 / max(sig["ann_vol"], 0.15), 0.55, 1.35))
                if cfg["soft_bandit"]:
                    past = [r for (cts, r) in bk.get("closed_hist", {}).get(tk, []) if (now_s - 45 * 86400) <= cts < now_s]
                    if len(past) >= 2:
                        t_usd *= 0.75 if sum(past) < 0 else 1.25
                tgts.append(max(0.0, t_usd))
            tot_req = sum(tgts)
            sc_f = min(1.0, budget_rem / tot_req) if tot_req > 0 else 0.0

            for (_, tk, sd), tgt in zip(chosen, tgts):
                notional = tgt * sc_f
                if notional < 10.0:
                    continue
                bs = books[tk]
                lvls = bs["asks"] if sd > 0 else bs["bids"]
                vwap = walk_l2_fill(lvls, notional)
                if vwap <= 0:
                    continue
                q = float(int(round(notional / vwap)))
                if q < 1.0:
                    continue
                fe = q * vwap * (taker_fee_bp(tk, fee_mode) / 1e4)
                bk["cash"] -= fe
                bk["positions"][tk] = {
                    "side": sd, "qty": q, "entry_px": round(vwap, 6), "open_ts": now_s,
                    "fees_paid": round(fe, 6), "funding_accrued": 0.0, "peak_ret": 0.0, "last_mark": bs["mid"],
                }
                acts.append({"book": cfg["id"], "action": "OPEN", "ticker": tk, "side": sd, "qty": q, "vwap_px": round(vwap, 6), "spread_bp": bs["spread_bp"]})

    return mark_eq(), acts


def run_tick(ledger_dir: Path, start_eq: float, env: str, fee_mode: str, exclude: set[str]) -> dict:
    ledger_dir.mkdir(parents=True, exist_ok=True)
    state = init_state(ledger_dir, start_eq)
    base_url = BASE_URLS[env]
    sess = requests.Session()
    now_dt = pd.Timestamp.now(tz="UTC")
    now_s = int(now_dt.timestamp())
    now_iso = now_dt.isoformat()
    prev_ts = int(state.get("last_tick_ts") or 0)

    tickers = [env_ticker(t, env) for t in LIVE_TOP10 if t not in exclude]
    books, signals, fr_map = {}, {}, {}

    for tk in tickers:
        sc_ob, ob = polite_get(sess, base_url, f"/margin/markets/{tk}/orderbook", {"depth": 0})
        if sc_ob == 200:
            bids = sorted([(float(p), float(q)) for p, q in ob["orderbook"]["bids"]], key=lambda x: -x[0])
            asks = sorted([(float(p), float(q)) for p, q in ob["orderbook"]["asks"]], key=lambda x: x[0])
            if bids and asks and bids[0][0] > 0 and asks[0][0] >= bids[0][0]:
                mid = (bids[0][0] + asks[0][0]) / 2.0
                books[tk] = {"valid": True, "bids": bids, "asks": asks, "best_bid": bids[0][0], "best_ask": asks[0][0], "mid": mid, "spread_bp": round((asks[0][0] - bids[0][0]) / mid * 1e4, 2)}
            else:
                books[tk] = {"valid": False}
        else:
            books[tk] = {"valid": False}

        start_s = now_s - 12 * 86400
        sc_c, cj = polite_get(sess, base_url, f"/margin/markets/{tk}/candlesticks", {"start_ts": start_s, "end_ts": now_s, "period_interval": 60})
        sc_f, fj = polite_get(sess, base_url, "/margin/funding_rates/historical", {"ticker": tk, "start_ts": start_s, "end_ts": now_s, "limit": 200})
        fr_raw = fj.get("funding_rates", []) if sc_f == 200 else []
        fr_map[tk] = fr_raw
        rows = []
        if sc_c == 200:
            for c in cj.get("candlesticks", []):
                bid, ask, pr = c.get("bid") or {}, c.get("ask") or {}, c.get("price") or {}
                if bid.get("close") is None or ask.get("close") is None:
                    continue
                b_cl, a_cl = float(bid["close"]), float(ask["close"])
                if b_cl <= 0 or a_cl < b_cl:
                    continue
                m = (b_cl + a_cl) / 2.0
                if (a_cl - b_cl) / m * 1e4 > 200.0:
                    continue
                rows.append({"bend": int(c["end_period_ts"]), "bid": b_cl, "ask": a_cl, "hi": float(pr["high"]) if pr.get("high") is not None else a_cl, "lo": float(pr["low"]) if pr.get("low") is not None else b_cl, "vol": float(c.get("volume") or 0.0), "oi": float(c.get("open_interest") or 0.0)})
        if len(rows) >= 120:
            x = pd.DataFrame(rows).drop_duplicates("bend").sort_values("bend").reset_index(drop=True)
            f_df = pd.DataFrame([{"fts": int(pd.Timestamp(z["funding_time"]).timestamp()), "funding_rate": float(z["funding_rate"]), "mark_price": float(z["mark_price"]) if z.get("mark_price") is not None else np.nan} for z in fr_raw]).drop_duplicates("fts").sort_values("fts").reset_index(drop=True) if fr_raw else pd.DataFrame(columns=["fts", "funding_rate", "mark_price"])
            FX, mid_arr = compute_features(x, f_df)
            L, Sh, X = eval_genome(GENOME_XPR_13626, FX)
            r1 = np.diff(mid_arr) / np.maximum(mid_arr[:-1], 1e-9)
            ann_v = float(np.std(r1[-72:]) * math.sqrt(24.0 * 365.0)) if len(r1) >= 72 else None
            li = len(x) - 1
            signals[tk] = {"ok": True, "entry_long": bool(L[li]), "entry_short": bool(Sh[li]), "exit_rule": bool(X[li]), "f7": round(float(FX[li, 7]), 3) if np.isfinite(FX[li, 7]) else 0.0, "ann_vol": round(ann_v, 3) if ann_v else None}
        else:
            signals[tk] = {"ok": False}

    # Daily DD kill-switch reset check
    today_s = now_dt.strftime("%Y-%m-%d")
    if state.get("day_utc") != today_s:
        state["day_utc"] = today_s
        state["c2_halted_dd"] = False
        state["c2_day_start_eq"] = float(state.get("last_c2_eq", start_eq))

    trades_csv = ledger_dir / "trades.csv"
    all_acts = []
    c2_eq = 0.0
    for cfg in C2_SUBBOOKS:
        eq_b, acts = step_subbook(state["books"][cfg["id"]], tickers, signals, books, fr_map, prev_ts, now_s, now_iso, fee_mode, state["c2_halted_dd"], trades_csv)
        c2_eq += eq_b
        all_acts.extend(acts)
    sh_eq, sh_acts = step_subbook(state["books"]["shadow_live_s55"], tickers, signals, books, fr_map, prev_ts, now_s, now_iso, fee_mode, False, trades_csv)
    all_acts.extend(sh_acts)

    if state["n_ticks"] == 0:
        state["c2_day_start_eq"] = c2_eq
    if c2_eq <= state["c2_day_start_eq"] * 0.92:
        state["c2_halted_dd"] = True

    # Aggregate net C2 target contracts across all 6 sub-books (useful to inspect combined book!)
    c2_net_pos = {}
    for cfg in C2_SUBBOOKS:
        for tk, p in state["books"][cfg["id"]]["positions"].items():
            c2_net_pos[tk] = c2_net_pos.get(tk, 0.0) + p["side"] * p["qty"]

    state["n_ticks"] += 1
    state["last_tick_ts"] = now_s
    state["last_tick_utc"] = now_iso
    state["last_c2_eq"] = round(c2_eq, 4)
    state["last_shadow_live_eq"] = round(sh_eq, 4)
    (ledger_dir / "state.json").write_text(json.dumps(state, indent=2))

    append_csv(
        ledger_dir / "equity.csv",
        ["ts_utc", "c2_eq", "shadow_live_eq", "c2_minus_live_usd", "c2_halted_dd"],
        [now_iso, round(c2_eq, 4), round(sh_eq, 4), round(c2_eq - sh_eq, 4), state["c2_halted_dd"]],
    )
    out = {
        "ts_utc": now_iso,
        "env": env,
        "fee_mode": fee_mode,
        "c2_eq": round(c2_eq, 4),
        "shadow_live_s55_eq": round(sh_eq, 4),
        "c2_edge_vs_live_usd": round(c2_eq - sh_eq, 4),
        "c2_halted_dd": state["c2_halted_dd"],
        "c2_net_positions": c2_net_pos,
        "shadow_live_positions": {tk: p["side"] * p["qty"] for tk, p in state["books"]["shadow_live_s55"]["positions"].items()},
        "actions": all_acts,
        "active_signals": {tk: s for tk, s in signals.items() if s.get("entry_long") or s.get("entry_short") or s.get("exit_rule")},
        "live_spreads_bp": {tk: books[tk]["spread_bp"] for tk in books if books[tk].get("valid")},
    }
    with (ledger_dir / "ticks.jsonl").open("a") as fp:
        fp.write(json.dumps(out) + "\n")
    return out


def main():
    ap = argparse.ArgumentParser(description="Standalone read-only C2_Bagged_Bandit vs Shadow Live S55 paper runner")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--interval", type=int, default=3600)
    ap.add_argument("--equity", type=float, default=1000.0)
    ap.add_argument("--env", choices=["prod", "demo"], default="prod")
    ap.add_argument("--fee-mode", choices=["fcm", "scm"], default="fcm")
    ap.add_argument("--ledger-dir", default="./c2_paper_ledger")
    ap.add_argument("--exclude-tickers", default="")
    args = ap.parse_args()

    excl = {t.strip().upper() for t in args.exclude_tickers.split(",") if t.strip()}
    ledger = Path(args.ledger_dir)
    if args.loop:
        while True:
            rec = run_tick(ledger, args.equity, args.env, args.fee_mode, excl)
            print(json.dumps({"ts": rec["ts_utc"], "c2_eq": rec["c2_eq"], "live_eq": rec["shadow_live_s55_eq"], "actions": rec["actions"]}, indent=2), flush=True)
            time.sleep(args.interval)
    else:
        print(json.dumps(run_tick(ledger, args.equity, args.env, args.fee_mode, excl), indent=2))


if __name__ == "__main__":
    main()
