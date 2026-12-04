"""Unit tests for real_venue_audit.py (pure synthetic data — no network calls)."""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real_venue_audit as R


class TestRealVenueAudit(unittest.TestCase):
    def test_infer_power10_scale(self):
        self.assertEqual(R.infer_power10_scale(1782.0, 1.7755), 1000.0)
        self.assertEqual(R.infer_power10_scale(44.68, 4.4612), 10.0)
        self.assertEqual(R.infer_power10_scale(0.7196, 7.1553), 0.1)
        self.assertEqual(R.infer_power10_scale(9.087, 9.010), 1.0)

    def test_detect_reopen_bars(self):
        ts = np.array([0, 60, 120, 120 + 3600, 120 + 3660], dtype=np.int64)
        g = pd.DataFrame({"ts": ts})
        flags = R.detect_reopen_bars(g, gap_min=10)
        self.assertEqual(flags.tolist(), [False, False, False, True, False])

    def test_wick_catcher_strictly_causal_open_quote(self):
        n = 40
        ts = np.arange(n, dtype=np.int64) * 60
        m = pd.DataFrame(
            {
                "ts": ts,
                "bar_end_utc": [f"t{i}" for i in range(n)],
                "open": np.full(n, 10.0),
                "high": np.full(n, 10.0),
                "low": np.full(n, 10.0),
                "close": np.full(n, 10.0),
                "volume": np.full(n, 1000.0),
                "o_o": np.full(n, 100.0),
                "o_h": np.full(n, 100.0),
                "o_l": np.full(n, 100.0),
                "o_c": np.full(n, 100.0),
                "med_b": np.zeros(n),
                "is_reopen": np.zeros(n, dtype=bool),
            }
        )
        # Bar 20: real low drops -150bp while OKX open stays 100 -> fills at -75bp bid and reverts at bar 21!
        m.loc[20, "low"] = 9.85
        # Bar 25: global move down together (real OHLC = 9.85, OKX open = 98.50) -> neither bid nor ask fills!
        m.loc[25, ["open", "high", "low", "close"]] = 9.85
        m.loc[25, "o_o"] = 98.50

        res = R.run_wick_catcher({"TEST": (m, 10.0)}, tiers_bp=[75.0], clip_usd=500.0)
        self.assertEqual(res["75"]["all"]["n"], 1)
        self.assertEqual(res["75"]["events"][0]["ts"], "t20")
        self.assertGreater(res["75"]["all"]["gross_next_bp"], 70.0)
        self.assertGreater(res["75"]["all"]["net_usd_24bpRT"], 0.0)


if __name__ == "__main__":
    unittest.main()
