"""Unit tests for anti-overfit stats (no market data required)."""
import json
import math
import unittest

import numpy as np

import stats


class TestStats(unittest.TestCase):
    def test_phi_ppf_roundtrip(self):
        for p in (0.01, 0.1, 0.5, 0.9, 0.99):
            x = stats._ppf(p)
            self.assertAlmostEqual(stats._phi(x), p, places=5)

    def test_zero_mean_low_psr(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0.0, 1.0, size=120)
        st = stats.daily_pnl_stats(x)
        psr = stats.probabilistic_sharpe(st["sharpe_daily"], int(st["n"]), st["skew"], st["kurt"], 0.0)
        self.assertTrue(0.05 < psr < 0.95)

    def test_strong_edge_high_psr_but_dsr_penalizes_trials(self):
        rng = np.random.default_rng(1)
        x = rng.normal(0.05, 1.0, size=200)
        st = stats.daily_pnl_stats(x)
        dsr_few = stats.deflated_sharpe(st["sharpe_daily"], int(st["n"]), st["skew"], st["kurt"], n_trials=1)
        dsr_many = stats.deflated_sharpe(st["sharpe_daily"], int(st["n"]), st["skew"], st["kurt"], n_trials=1000)
        self.assertGreater(dsr_few["dsr"], dsr_many["dsr"])

    def test_expected_max_sharpe_increases_with_trials(self):
        self.assertLess(stats.expected_max_sharpe(2), stats.expected_max_sharpe(100))

    def test_walk_forward_embargo(self):
        folds = stats.walk_forward_folds("2026-06-08", "2026-11-30", 45, 15, 2)
        self.assertGreaterEqual(len(folds), 3)
        # test starts after train_end + embargo
        import datetime as dt

        for f in folds:
            tr0, tr1 = f["train"].split("..")
            te0, te1 = f["test"].split("..")
            gap = (dt.date.fromisoformat(te0) - dt.date.fromisoformat(tr1)).days
            self.assertEqual(gap, 3)  # 1 day after train_end + 2 embargo

    def test_genome_complexity_and_simplify(self):
        with open("genome.json") as fh:
            G = json.load(fh)
        c = stats.genome_complexity(G["entry_long"])
        self.assertGreater(c["nodes"], 5)
        simple = stats.simplify_entry_long(G["entry_long"])
        self.assertEqual(simple["Cmp"][0], "Gt")
        # Cmp + Feature + Const
        self.assertEqual(stats.genome_complexity(simple)["nodes"], 3)
        self.assertLess(stats.genome_complexity(simple)["nodes"], c["nodes"])

    def test_protocol_gates_exist(self):
        with open("protocol.json") as fh:
            p = json.load(fh)
        self.assertGreaterEqual(p["n_trials_declared"], 100)
        self.assertIn("heldout_dsr_min", p["pass_gates"])
        self.assertTrue(p["pass_gates"]["forbid_train_based_selection"])

    def test_known_dsr_near_prior_note(self):
        """Sanity: a t≈1.19 over ~50 days with N=1000 trials should not clear 0.95 DSR."""
        # Construct daily series with mean/std implying t≈1.19, n=50
        n = 50
        t = 1.19
        sd = 1.0
        mu = t * sd / math.sqrt(n)
        x = np.full(n, mu)
        # zero variance breaks SE; add tiny noise orthogonal-ish
        rng = np.random.default_rng(2)
        x = rng.normal(mu, sd, size=n)
        st = stats.daily_pnl_stats(x)
        dsr = stats.deflated_sharpe(st["sharpe_daily"], int(st["n"]), st["skew"], st["kurt"], 1000)
        self.assertLess(dsr["dsr"], 0.95)


if __name__ == "__main__":
    unittest.main()
