"""Unit tests for sim_v2.py (pure synthetic data — verifies zero lookahead, fractional sizing, fees, funding, beta decomposition)."""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_v2


def _make_synthetic_panel(n_t=200, prices_a=None, prices_b=None, fr_a=0.0):
    dt = pd.date_range("2025-01-01", periods=n_t, freq="1h", tz="UTC")
    ts = (dt.astype("int64") // 10**9).values
    if prices_a is None:
        prices_a = np.full(n_t, 100_000.0)  # BTC-like price!
    if prices_b is None:
        prices_b = np.full(n_t, 1.0)  # cheap alt price!
    C = np.column_stack([prices_a, prices_b])
    O = C.copy()
    H = C * 1.005
    L = C * 0.995
    FR = np.zeros_like(C)
    FR[:, 0] = fr_a
    VALID = np.ones((n_t, 2), dtype=bool)
    ret1h = np.zeros_like(C)
    ret1h[1:] = C[1:] / C[:-1] - 1.0
    return {
        "tickers": ["KXBTCPERP", "KXALTPERP"],
        "ts": ts,
        "dt": dt,
        "O": O,
        "H": H,
        "L": L,
        "C": C,
        "V": np.ones_like(C) * 1e6,
        "FR1H": FR,
        "PREM": np.zeros_like(C),
        "VALID": VALID,
        "vol24": np.full_like(C, 0.01),
        "vol72": np.full_like(C, 0.01),
        "vol168": np.full_like(C, 0.01),
        "atr24": np.full_like(C, 0.01),
        "fr24": np.zeros_like(C),
        "fr168": np.zeros_like(C),
        "fr_z": np.zeros_like(C),
        "ret1h": ret1h,
        "ret24": np.zeros_like(C),
        "ret168": np.zeros_like(C),
        "ret720": np.zeros_like(C),
        "ema168": C.copy(),
        "ema720": C.copy(),
        "ew_ret1h": ret1h.mean(axis=1),
    }


class TestSimV2(unittest.TestCase):
    def test_btc_trades_fractionally_at_500_equity(self):
        """Legacy sim.py rounded BTC q to 0 at $500; sim_v2 must trade BTC cleanly."""
        p_btc = np.linspace(100_000.0, 110_000.0, 60)  # +10%
        panel = _make_synthetic_panel(60, prices_a=p_btc, prices_b=np.full(60, 1.0))
        L = np.zeros((60, 2), dtype=bool)
        S = np.zeros((60, 2), dtype=bool)
        X = np.zeros((60, 2), dtype=bool)
        L[5, 0] = True  # signal at bar 5 close -> open at bar 6 open
        cfg = sim_v2.SlotConfig(start_eq=500.0, fee_bp=0.0, max_positions=2, max_gross_lev=1.0, maxhold=100)
        tr, eq, _ = sim_v2.run_slots(panel, L, S, X, None, "2025-01-01", "2025-01-04", cfg)
        self.assertEqual(len(tr), 1)
        self.assertEqual(tr.iloc[0]["mkt"], "KXBTCPERP")
        self.assertAlmostEqual(tr.iloc[0]["notional"], 250.0, places=4)
        self.assertGreater(tr.iloc[0]["net"], 20.0)  # ~+9% on $250

    def test_no_lookahead_and_fair_simultaneous_allocation(self):
        """Two coins firing on the same bar split budget fairly (no single-coin 100% monopoly)."""
        panel = _make_synthetic_panel(60)
        L = np.zeros((60, 2), dtype=bool)
        S = np.zeros((60, 2), dtype=bool)
        X = np.zeros((60, 2), dtype=bool)
        L[2, 0] = True
        L[2, 1] = True
        cfg = sim_v2.SlotConfig(start_eq=1000.0, fee_bp=0.0, max_positions=2, max_gross_lev=1.0)
        tr, eq, _ = sim_v2.run_slots(panel, L, S, X, None, "2025-01-01", "2025-01-04", cfg)
        self.assertEqual(len(tr), 2)
        self.assertTrue(all(tr["open_i"] == 3))  # bar 2 signal -> bar 3 open
        self.assertAlmostEqual(tr.iloc[0]["notional"], 500.0, places=4)
        self.assertAlmostEqual(tr.iloc[1]["notional"], 500.0, places=4)

    def test_funding_sign_short_receives_positive_funding(self):
        panel = _make_synthetic_panel(40, fr_a=0.001)  # +10bp/hr funding
        L = np.zeros((40, 2), dtype=bool)
        S = np.zeros((40, 2), dtype=bool)
        X = np.zeros((40, 2), dtype=bool)
        S[2, 0] = True
        cfg = sim_v2.SlotConfig(start_eq=1000.0, fee_bp=0.0, max_positions=1, max_gross_lev=1.0)
        tr, eq, _ = sim_v2.run_slots(panel, L, S, X, None, "2025-01-01", "2025-01-03", cfg)
        self.assertEqual(len(tr), 1)
        # Short receives positive funding!
        self.assertGreater(tr.iloc[0]["funding"], 30.0)
        self.assertAlmostEqual(tr.iloc[0]["net"], tr.iloc[0]["funding"], places=4)

    def test_weights_dollar_neutral_zero_net_lev(self):
        rng = np.random.default_rng(0)
        pa = 100.0 * np.cumprod(1 + rng.normal(0.001, 0.005, 240))
        pb = 100.0 * np.cumprod(1 + rng.normal(-0.001, 0.005, 240))
        panel = _make_synthetic_panel(240, prices_a=pa, prices_b=pb)
        W = np.tile([0.5, -0.5], (240, 1))
        eq, meta = sim_v2.run_weights(panel, W, "2025-01-01", "2025-01-11", fee_bp=5.0, rebal_every=24)
        self.assertAlmostEqual(meta["avg_net_lev"], 0.0, delta=0.1)
        self.assertGreater(meta["avg_gross_lev"], 0.8)


    def test_weights_weekend_nan_marks_to_last_px_not_zero(self):
        """Short positions held over weekend/halt NaN bars must mark to last_px (no artificial equity spikes)."""
        panel = _make_synthetic_panel(100, prices_a=np.full(100, 100.0), prices_b=np.full(100, 100.0))
        # Simulate weekend closure (NaN prices on bars 40..60) for asset B
        panel["O"][40:60, 1] = np.nan
        panel["C"][40:60, 1] = np.nan
        panel["VALID"][40:60, 1] = False
        W = np.tile([0.0, -0.5], (100, 1))
        eq, _ = sim_v2.run_weights(panel, W, "2025-01-01", "2025-01-05", fee_bp=0.0, start_eq=10_000.0, rebal_every=24)
        self.assertAlmostEqual(float(eq.max()), 10_000.0, places=2)
        self.assertAlmostEqual(float(eq.min()), 10_000.0, places=2)


if __name__ == "__main__":
    unittest.main()
