"""Unit tests for kalshi_paper_trader.py & kalshi_alpha_suite.py (pure synthetic, zero network)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kalshi_alpha_suite as KAS
import kalshi_paper_report as KPR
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
        self.assertEqual(KPT.env_ticker("KXBTCPERP", "demo"), "KXBTCPERP1")
        self.assertEqual(KPT.env_ticker("KXBTCPERP", "prod"), "KXBTCPERP")
        self.assertEqual(KPT.fee_tier0_bp("KXSILVERPERP1", "fcm"), (0.72, 0.12))
        self.assertEqual(KPT.fee_tier0_bp("KXBTCPERP", "fcm"), (12.0, 2.0))
        self.assertEqual(KPT.fee_tier0_bp("KXSILVERPERP1", "scm"), (0.24, 0.12))
        self.assertEqual(KPT.fee_tier0_bp("KXBTCPERP", "scm"), (4.0, 2.0))

    def test_check_maker_fill_ignores_block_trades_and_enforces_queue_mult(self):
        # Order: BUY $100 at limit $10.00 (needs >= $300 non-block traded strictly below $10.00)
        trades = [
            {"price": "9.95", "count": "100", "is_block_trade": True},   # $995 BLOCK -> MUST IGNORE!
            {"price": "10.00", "count": "50", "is_block_trade": False},  # At touch, not strictly through -> IGNORE!
            {"price": "9.99", "count": "20", "is_block_trade": False},   # $199.80 strictly through (< $300)
        ]
        filled, vol = KPT.check_maker_fill_from_trades(trades, side=1, limit_px=10.00, order_usd=100.0, queue_mult=3.0)
        self.assertFalse(filled)
        self.assertAlmostEqual(vol, 199.80, places=2)
        # Add another $150 strictly through -> total $349.80 >= $300 -> FILLED!
        trades.append({"price": "9.98", "count": "15.03", "is_block_trade": False})
        filled2, vol2 = KPT.check_maker_fill_from_trades(trades, side=1, limit_px=10.00, order_usd=100.0, queue_mult=3.0)
        self.assertTrue(filled2)
        self.assertGreaterEqual(vol2, 300.0)

    def test_calc_funding_accrual_window_and_sign(self):
        # Short 100 contracts @ $5.00 ($500 notional); +10bp funding settlement inside window -> short RECEIVES +$0.50!
        rows = [
            {"funding_time": "2026-12-01T13:00:00Z", "funding_rate": 0.001, "mark_price": "5.00"},  # before since_ts -> ignore
            {"funding_time": "2026-12-01T21:00:00Z", "funding_rate": 0.001, "mark_price": "5.00"},  # inside window -> +$0.50
        ]
        since_ts = int(KPT.pd.Timestamp("2026-12-01T15:00:00Z").timestamp())
        until_ts = int(KPT.pd.Timestamp("2026-12-01T22:00:00Z").timestamp())
        pay, n = KPT.calc_funding_accrual(pos_side=-1, qty=100.0, funding_rows=rows, since_ts=since_ts, until_ts=until_ts, fallback_px=5.0)
        self.assertEqual(n, 1)
        self.assertAlmostEqual(pay, 0.50, places=6)

    def test_paper_report_graduation_pass_and_fail(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            st = KPT.load_or_init_state(d, 1000.0)
            st["n_ticks"] = 720
            (d / "state.json").write_text(json.dumps(st))
            # 31-day flat-to-+5% equity curve
            rows = []
            for day in range(32):
                ts = (KPT.pd.Timestamp("2026-12-01", tz="UTC") + KPT.pd.Timedelta(days=day)).isoformat()
                rows.append([ts, 1000.0 + day * 1.5, 450.0 + day * 0.7, 300.0 + day * 0.4, 250.0 + day * 0.4, 3, 0, False])
            KPT.pd.DataFrame(rows, columns=["ts_utc", "total_eq", "s55_tier1_eq", "xs_carry_eq", "metals_carry_eq", "n_open_total", "n_pending_maker", "halted_dd"]).to_csv(d / "equity.csv", index=False)
            # 25 fills: 20 maker (80% fill rate, +2bp markout, +1.5bp cost), 5 fallback
            frows = []
            for k in range(25):
                ft = "maker" if k < 20 else "taker_fallback"
                frows.append(["2026-12-10T00:00:00Z", "s55_tier1", "KXETHPERP", 1, 10, ft, 1.65, 1.65, 1.66, 2.0 if ft == "maker" else 0.0, 1.5, 2.0, 1000.0])
            KPT.pd.DataFrame(frows, columns=["ts_utc", "sleeve", "ticker", "side", "qty", "fill_type", "fill_px", "placed_mid", "mid_now", "markout_1h_bp", "cost_vs_mid_bp", "fee_bp", "crossed_vol_usd"]).to_csv(d / "fills.csv", index=False)
            rep = KPR.grade_ledger(d)
            self.assertTrue(rep["ready_for_tiny_live"])
            self.assertEqual(rep["status"], "PASS_GRADUATE_TO_TINY_LIVE")
            # Now trip 2nd hard stop -> MUST fail!
            st["hard_stop_count"] = 2
            (d / "state.json").write_text(json.dumps(st))
            rep2 = KPR.grade_ledger(d)
            self.assertFalse(rep2["ready_for_tiny_live"])
            self.assertEqual(rep2["status"], "FAIL_HOLD_PAPER")


if __name__ == "__main__":
    unittest.main()
