"""Statistiques par grappes de dates, coûts et décisions simulées."""
import unittest

import helpers040 as H  # noqa: F401
import numpy as np

from mmlab import evidence as ev


def _panel(n_dates=250, per_date=12, edge=0.0, date_effect=1.5, score_date_effect=1.5, seed=0):
    """Étiquettes ET scores portent chacun une composante commune par date (un jour de krach touche tous les actifs) ; `edge` ajoute une vraie information."""
    rng = np.random.default_rng(seed)
    did = np.repeat(np.arange(n_dates), per_date)
    common = np.repeat(rng.normal(0, 1, n_dates), per_date)
    idio = rng.normal(0, 1, len(did))
    y = ((date_effect * common + idio) > 0).astype(float)
    score = score_date_effect * np.repeat(rng.normal(0, 1, n_dates), per_date) + rng.normal(0, 1, len(did)) + edge * (date_effect * common + idio)
    return did, y, score


class TestClusterAuc(unittest.TestCase):
    def test_clustering_widens_the_interval_when_dates_are_correlated(self):
        did, y, s = _panel(seed=1)
        clustered = ev.cluster_auc(s, y, did, n_boot=300, mean_block=5, seed=0)
        # bootstrap NAÏF par lignes, comme si les 12 actifs d'un jour étaient indépendants
        rng = np.random.default_rng(0)
        naive = []
        for _ in range(300):
            i = rng.integers(0, len(y), len(y))
            naive.append(ev.roc_auc(s[i], y[i]))
        naive_w = np.quantile(naive, 0.975) - np.quantile(naive, 0.025)
        clustered_w = clustered["ci_high"] - clustered["ci_low"]
        self.assertGreater(clustered_w, 1.4 * naive_w)

    def test_no_edge_is_rarely_declared_significant(self):
        hits = 0
        for seed in range(30):
            did, y, s = _panel(seed=100 + seed)
            hits += ev.cluster_auc(s, y, did, n_boot=120, mean_block=5, seed=seed)["p_value"] <= 0.05
        self.assertLessEqual(hits / 30, 0.2)

    def test_a_real_edge_is_detected(self):
        did, y, s = _panel(edge=0.8, seed=5)
        r = ev.cluster_auc(s, y, did, n_boot=300, mean_block=5)
        self.assertGreater(r["auc"], 0.6)
        self.assertLess(r["p_value"], 0.01)
        self.assertGreater(r["ci_low"], 0.5)

    def test_rank_corr_is_defined_for_a_single_market(self):
        rng = np.random.default_rng(2)
        did = np.arange(400)
        target = rng.normal(0, 1, 400)
        score = 0.5 * target + rng.normal(0, 1, 400)
        r = ev.cluster_rank_corr(score, target, did, n_boot=200)
        self.assertGreater(r["ic"], 0.2)
        self.assertLess(r["p_value"], 0.05)
        self.assertTrue(np.isfinite(r["ci_low"]))


class TestCostsAndDecisions(unittest.TestCase):
    def test_previous_position_links_respect_asset_and_consecutive_dates(self):
        code = np.array([0, 0, 0, 1, 1, 0])
        did = np.array([1, 2, 3, 1, 2, 5])  # le dernier saut de 3 → 5 casse la chaîne de l'actif 0
        prev = ev.prev_links(code, did)
        self.assertEqual(prev.tolist(), [-1, 0, 1, -1, 3, -1])

    def test_turnover_cost_is_paid_only_when_the_position_changes(self):
        code, did = np.array([0, 0, 0]), np.array([1, 2, 3])
        pos = np.array([0.5, 0.5, -0.5])
        prev = ev.prev_links(code, did)
        zero = np.zeros(3)
        net = ev.net_returns(pos, zero, np.full(3, 0.001), zero, zero, prev, horizon=1)
        np.testing.assert_allclose(net, [-0.0005, 0.0, -0.001])  # entrée, aucun changement, retournement de 1,0 de taille

    def test_holding_cost_hits_the_side_actually_held(self):
        code, did = np.array([0, 0]), np.array([1, 2])
        pos = np.array([0.5, -0.5])
        hl, hs = np.array([0.001, 0.001]), np.array([-0.002, -0.002])  # la jambe courte REÇOIT un financement
        net = ev.net_returns(pos, np.zeros(2), np.zeros(2), hl, hs, ev.prev_links(code, did), 1)
        np.testing.assert_allclose(net, [-0.0005, +0.001])

    def _prm(self, **kw):
        base = dict(thr_mult=1.0, vol_target=0.1, max_leverage=1.0, es_budget=0.02, allow_short=True, ppy=365, gain_u=1.0, loss_u=1.0, es_lo_u=-2.0, es_hi_u=2.0, q05_u=-1.6, q95_u=1.6)
        base.update(kw)
        return ev.DecisionParams(**base)

    def test_no_position_when_the_expectation_does_not_cover_the_cost(self):
        d = ev.decide(np.array([0.5001, 0.6, 0.4]), np.ones(3), np.full(3, 0.03), np.full(3, 0.001), self._prm())
        self.assertEqual(d["side"].tolist(), [0.0, 1.0, -1.0])
        self.assertEqual(d["pos"][0], 0.0)

    def test_long_only_markets_never_go_short_and_size_is_risk_capped(self):
        d = ev.decide(np.array([0.3, 0.9]), np.ones(2), np.full(2, 0.001), np.full(2, 1e-5), self._prm(allow_short=False, vol_target=5.0, max_leverage=50.0))
        self.assertEqual(d["side"][0], 0.0)
        self.assertTrue(d["capped"][1])  # taille plafonnée par le budget de déficit attendu
        self.assertLessEqual(abs(d["pos"][1]) * 2.0 * 0.001, 0.02 + 1e-12)

    def test_leverage_is_capped(self):
        d = ev.decide(np.array([0.9]), np.ones(1), np.full(1, 1e-5), np.full(1, 1e-6), self._prm(vol_target=10.0, max_leverage=1.0, es_budget=100.0))
        self.assertLessEqual(abs(d["pos"][0]), 1.0 + 1e-12)

    def test_daily_series_is_an_equal_weight_average_over_present_assets(self):
        ids, m = ev.daily_series(np.array([5, 5, 6, 6, 6]), np.array([0.02, 0.0, 0.03, 0.0, -0.03]))
        self.assertEqual(ids.tolist(), [5, 6])
        np.testing.assert_allclose(m, [0.01, 0.0])


if __name__ == "__main__":
    unittest.main()


class TestLargePanels(unittest.TestCase):
    def test_bootstrap_on_a_thinned_sample_agrees_with_the_full_one_and_stays_fast(self):
        import time

        did, y, s = _panel(n_dates=250, per_date=40, edge=0.5, seed=9)  # 10 000 lignes
        full = ev.cluster_auc(s, y, did, n_boot=200, mean_block=5, seed=1, max_boot_rows=10 ** 9)
        thin = ev.cluster_auc(s, y, did, n_boot=200, mean_block=5, seed=1, max_boot_rows=3000)
        self.assertEqual(full["auc"], thin["auc"])  # le point estimé utilise TOUTES les lignes
        self.assertEqual(thin["n"], 10000)
        self.assertAlmostEqual(full["ci_low"], thin["ci_low"], delta=0.03)
        self.assertAlmostEqual(full["ci_high"], thin["ci_high"], delta=0.03)
        rng = np.random.default_rng(0)
        n = 600_000
        did2, y2, s2 = np.repeat(np.arange(3000), 200), (rng.random(n) > 0.5).astype(float), rng.normal(size=n)
        t0 = time.time()
        big = ev.cluster_auc(s2, y2, did2, n_boot=100, mean_block=60, seed=0)
        self.assertLess(time.time() - t0, 60)
        self.assertEqual(big["n"], n)
        self.assertGreater(big["p_value"], 0.05)  # aucun avantage : non significatif
