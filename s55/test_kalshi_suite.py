"""Unit tests for kalshi_paper_trader.py & kalshi_alpha_suite.py (pure synthetic, zero network)."""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kalshi_alpha_suite as KAS
import kalshi_paper_trader as KPT


class TestKalshiPaperAndSuite(unittest.TestCase):
    def test_walk_l2_fill_vwap_exact(self):
        # Level 1: 100 qty @ $1.00 ($100); Level 2: 200 qty @ $1.10 ($220)
        asks = [(1.00, 100.0), (1.10, 200.0)]
        vwap, fq, fusd = KPT.walk_l2_fill(asks, 210.0)
        self.assertAlmostEqual(fusd, 210.0, places=6)
        self.assertAlmostEqual(fq, 100.0 + 100.0, places=6)  # 100 @ 1.00 + 100 @ 1.10
        self.assertAlmostEqual(vwap, 1.05, places=6)

    def test_compute_book_depth_air_pocket(self):
        bids = [(10.00, 100.0), (9.95, 50.0), (9.80, 10.0)]  # DESC
        asks = [(10.01, 100.0), (10.05, 50.0), (10.20, 10.0)]  # ASC
        st = KPT.compute_book_depth(bids, asks)
        self.assertTrue(st["valid"])
        self.assertAlmostEqual(st["spread_bp"], (0.01 / 10.005) * 1e4, places=1)
        # 10.00 is within 10bp ($1000); 9.95 is ~55bp away; 9.80 is ~205bp away
        self.assertAlmostEqual(st["depth_10bp_bid_usd"], 1000.0, places=2)
        self.assertAlmostEqual(st["depth_150bp_bid_usd"], 1000.0 + 497.5, places=2)
        self.assertAlmostEqual(st["air_pocket_10_to_150_bid_usd"], 497.5, places=2)

    def test_tier0_fee_schedule(self):
        self.assertEqual(KAS.fee_tier0("KXBTCPERP"), (4.0, 2.0, False))
        self.assertEqual(KAS.fee_tier0("KXSILVERPERP"), (2.4, 1.2, False))
        self.assertEqual(KAS.fee_tier0("KXUSTECH100PERP"), (2.4, 1.2, False))
        self.assertEqual(KAS.fee_tier0("KXNVDAPERP"), (4.0, 2.0, True))


if __name__ == "__main__":
    unittest.main()
