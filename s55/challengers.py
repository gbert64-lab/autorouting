"""Signal factories for pre-registered challengers. No threshold search here."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import engine as E

ROOT = Path(__file__).resolve().parent


def _genome_signals(path: str, M: dict):
    G = json.loads((ROOT / path).read_text())
    S = {}
    for t, m in M.items():
        S[t] = E.signals(G, m["FX"])
    return S, G


def _rule_funding_fade(M, enter=80.0, exit=30.0, size=3.0):
    S = {}
    for t, m in M.items():
        FX = m["FX"]
        f7 = FX[:, 7]
        L = f7 < -enter
        Sh = f7 > enter
        X = np.abs(f7) < exit
        sz = np.full(len(FX), size, dtype=float)
        S[t] = (L, Sh, X, sz)
    return S


def _rule_range_fade(M, range_enter=500.0, range_exit=200.0, ret_gate=5.0, size=3.0):
    S = {}
    for t, m in M.items():
        FX = m["FX"]
        f13, f0 = FX[:, 13], FX[:, 0]
        wide = f13 > range_enter
        L = wide & (f0 < -ret_gate)
        Sh = wide & (f0 > ret_gate)
        X = f13 < range_exit
        sz = np.full(len(FX), size, dtype=float)
        S[t] = (L, Sh, X, sz)
    return S


def _rule_premium_fade(M, enter=25.0, exit=8.0, size=3.0):
    S = {}
    for t, m in M.items():
        FX = m["FX"]
        f4 = FX[:, 4]
        L = f4 < -enter
        Sh = f4 > enter
        X = np.abs(f4) < exit
        sz = np.full(len(FX), size, dtype=float)
        S[t] = (L, Sh, X, sz)
    return S


def _rule_mom_cont(M, ret1=8.0, ret24=20.0, size=3.0):
    S = {}
    for t, m in M.items():
        FX = m["FX"]
        f0, f2 = FX[:, 0], FX[:, 2]
        L = (f0 > ret1) & (f2 > ret24)
        Sh = (f0 < -ret1) & (f2 < -ret24)
        # exit when 1-bar momentum flips against position — approx: small |f0|
        X = np.abs(f0) < (ret1 * 0.25)
        sz = np.full(len(FX), size, dtype=float)
        S[t] = (L, Sh, X, sz)
    return S


def _rule_blind_short(M, size=3.0):
    S = {}
    for t, m in M.items():
        n = len(m["FX"])
        L = np.zeros(n, dtype=bool)
        Sh = np.ones(n, dtype=bool)
        X = np.zeros(n, dtype=bool)
        sz = np.full(n, size, dtype=float)
        S[t] = (L, Sh, X, sz)
    return S


def _rule_s55_funding_gate(M, size=3.0):
    base, _ = _genome_signals("genome.json", M)
    S = {}
    for t, m in M.items():
        L0, S0, X0, _ = base[t]
        f7 = m["FX"][:, 7]
        L = L0 & (f7 < 0)
        Sh = S0 & (f7 > 0)
        sz = np.full(len(m["FX"]), size, dtype=float)
        S[t] = (L, Sh, X0, sz)
    return S


def _vol_size(FX, col=9, k=1.5, lo=0.5, hi=3.0):
    v = FX[:, col]
    with np.errstate(all="ignore"):
        sz = np.clip(k / np.maximum(v, 1e-3), lo, hi)
    return np.where(np.isfinite(sz), sz, 0.0)


def _rule_s55_vol_target(M):
    base, _ = _genome_signals("genome.json", M)
    S = {}
    for t, m in M.items():
        L0, S0, X0, _ = base[t]
        S[t] = (L0, S0, X0, _vol_size(m["FX"], 9))
    return S


def _rule_s55_vol_f8(M):
    base, _ = _genome_signals("genome.json", M)
    S = {}
    for t, m in M.items():
        L0, S0, X0, _ = base[t]
        S[t] = (L0, S0, X0, _vol_size(m["FX"], 8))
    return S


def _rule_s55_vol_funding(M):
    gated = _rule_s55_funding_gate(M, size=3.0)
    S = {}
    for t, m in M.items():
        L, Sh, X, _ = gated[t]
        S[t] = (L, Sh, X, _vol_size(m["FX"], 9))
    return S


def _rule_s55_short_only(M, size=3.0):
    base, _ = _genome_signals("genome.json", M)
    S = {}
    for t, m in M.items():
        _, S0, X0, _ = base[t]
        L = np.zeros(len(m["FX"]), dtype=bool)
        sz = np.full(len(m["FX"]), size, dtype=float)
        S[t] = (L, S0, X0, sz)
    return S


def _rule_s55_vol_short_only(M):
    base, _ = _genome_signals("genome.json", M)
    S = {}
    for t, m in M.items():
        _, S0, X0, _ = base[t]
        L = np.zeros(len(m["FX"]), dtype=bool)
        S[t] = (L, S0, X0, _vol_size(m["FX"], 9))
    return S


def build_all(M: dict, spec_path: str | Path | None = None):
    spec = json.loads((ROOT / (spec_path or "challengers.json")).read_text())
    out = {}
    genomes = {}
    for c in spec["challengers"]:
        cid = c["id"]
        if c["kind"] == "genome":
            S, G = _genome_signals(c["path"], M)
            out[cid] = S
            genomes[cid] = G
        else:
            p = c.get("params") or {}
            if cid == "funding_fade":
                out[cid] = _rule_funding_fade(M, **p)
            elif cid == "range_fade":
                out[cid] = _rule_range_fade(M, **p)
            elif cid == "premium_fade":
                out[cid] = _rule_premium_fade(M, **p)
            elif cid == "mom_cont":
                out[cid] = _rule_mom_cont(M, **p)
            elif cid == "blind_short":
                out[cid] = _rule_blind_short(M, **p)
            elif cid == "s55_funding_gate":
                out[cid] = _rule_s55_funding_gate(M, **p)
            elif cid == "s55_vol_target":
                out[cid] = _rule_s55_vol_target(M)
            elif cid == "s55_vol_f8":
                out[cid] = _rule_s55_vol_f8(M)
            elif cid == "s55_vol_funding":
                out[cid] = _rule_s55_vol_funding(M)
            elif cid == "s55_short_only":
                out[cid] = _rule_s55_short_only(M, **p)
            elif cid == "s55_vol_short_only":
                out[cid] = _rule_s55_vol_short_only(M)
            else:
                raise ValueError(cid)
            genomes[cid] = {"id": cid, "rule": True, "params": p}
    return spec, out, genomes
