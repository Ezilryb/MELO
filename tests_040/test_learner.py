"""Le modèle commun apprend ce qui existe, n'invente rien, et montre toujours ses courbes d'apprentissage."""
import unittest

import helpers040 as H
import numpy as np

from mmlab.calibration import roc_auc
from mmlab.labeling import LabelSpec
from mmlab.learner import LearnerConfig, fit_pooled
from mmlab.panel import load_panel, make_splits


def _fit(signal, seed, n_assets=14):
    root = H.tmpdir()
    store, _ = H.make_store(root, n_assets=n_assets, signal=signal, seed=seed)
    panel = load_panel(store, "crypto", LabelSpec())
    a, sp = panel.arrays(), make_splits(panel, 300, 3)
    model = fit_pooled(a, sp.idx_fit, sp.idx_cal, sp.purge, LearnerConfig.fast())
    return panel, a, sp, model


class TestLearner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.null = _fit(0.0, 11)
        cls.sig = _fit(0.6, 12)

    def _final_auc(self, bundle, head):
        _, a, sp, model = bundle
        pr = model.predict(a["X"][sp.idx_final])
        return roc_auc(pr["cal"][head], a["up"][sp.idx_final])

    def test_without_signal_direction_stays_at_chance(self):
        for head in ("logit", "gbm", "avg"):
            self.assertAlmostEqual(self._final_auc(self.null, head), 0.5, delta=0.035, msg=head)

    def test_with_a_planted_signal_direction_is_found(self):
        for head in ("logit", "gbm", "avg"):
            self.assertGreater(self._final_auc(self.sig, head), 0.58, head)

    def test_learning_curves_exist_even_when_there_is_nothing_to_learn(self):
        for bundle in (self.null, self.sig):
            cur = bundle[3].curves
            for k in ("dir", "vol", "lin"):
                self.assertTrue(cur[k], k)
            self.assertGreaterEqual(len(cur["dir"]["rounds"]), 5)
            self.assertEqual(len(cur["dir"]["rounds"]), len(cur["dir"]["val_loss"]))
            self.assertEqual(len(cur["vol"]["rounds"]), len(cur["vol"]["val_r2"]))
            self.assertTrue(np.isfinite(cur["dir"]["train_loss"]).all())

    def test_without_signal_validation_gets_no_better_than_the_base_rate_but_the_model_stays_small(self):
        cur = self.null[3].curves["dir"]
        self.assertFalse(cur["learned"])
        self.assertEqual(cur["best_round"], LearnerConfig.fast().min_rounds)  # modèle volontairement court : pas de surajustement caché
        # ... et il sait qu'il n'a rien appris : la perte d'entraînement baisse (mémorisation), celle de validation non
        self.assertLess(cur["train_loss"][-1], cur["base_loss"])
        self.assertLess(cur["z"], 2.0)  # le meilleur palier ne dépasse pas le bruit de validation

    def test_volatility_is_learned_in_both_worlds_and_beats_naive_persistence(self):
        for bundle in (self.null, self.sig):
            v = bundle[3].curves["vol"]
            self.assertTrue(v["learned"])
            self.assertGreater(max(v["val_r2"]), 0.05)
            self.assertGreater(max(v["val_r2"]), v["persistence_r2"])

    def test_probabilities_are_calibrated_and_bounded(self):
        panel, a, sp, model = self.sig
        pr = model.predict(a["X"][sp.idx_final])
        for k, p in pr["cal"].items():
            self.assertTrue(((p > 0) & (p < 1)).all(), k)
        y = a["up"][sp.idx_final]
        p = pr["cal"]["avg"]
        self.assertAlmostEqual(float(p.mean()), float(y.mean()), delta=0.06)  # calibration en moyenne
        self.assertTrue(np.isfinite(pr["s_hat"]).all() and (pr["s_hat"] > 0).all())

    def test_fit_is_deterministic(self):
        panel, a, sp, m1 = self.sig
        m2 = fit_pooled(a, sp.idx_fit, sp.idx_cal, sp.purge, LearnerConfig.fast())
        np.testing.assert_allclose(m1.predict(a["X"][sp.idx_final][:500])["cal"]["avg"], m2.predict(a["X"][sp.idx_final][:500])["cal"]["avg"], rtol=1e-9)

    def test_a_tiny_window_is_refused_not_silently_fitted(self):
        panel, a, sp, _ = self.sig
        with self.assertRaises(ValueError):
            fit_pooled(a, sp.idx_fit[:200], sp.idx_cal, sp.purge, LearnerConfig.fast())


if __name__ == "__main__":
    unittest.main()


class TestFeaturesMissingFromTheData(unittest.TestCase):
    """Forex fourni par Yahoo ou Stooq : pas de volume. Les variables de volume sont vides ; le modèle doit s'en passer, pas échouer."""

    @classmethod
    def setUpClass(cls):
        panel, a, sp, _ = _fit(0.0, 13, n_assets=10)
        from mmlab.feature_engineering import VOLUME_FEATURES, FEATURES

        a2 = {**a, "X": a["X"].copy()}
        for f in VOLUME_FEATURES:
            a2["X"][:, FEATURES.index(f)] = np.nan
        cls.a2, cls.sp, cls.volume_idx = a2, sp, [FEATURES.index(f) for f in VOLUME_FEATURES]
        cls.model = fit_pooled(a2, sp.idx_fit, sp.idx_cal, sp.purge, LearnerConfig.fast())

    def test_empty_features_are_dropped_and_reported(self):
        self.assertTrue(set(self.volume_idx).isdisjoint(set(self.model.cols.tolist())))
        self.assertTrue(any("variables écartées" in w for w in self.model.warnings))

    def test_predictions_are_finite_and_use_the_same_columns_as_training(self):
        pr = self.model.predict(self.a2["X"][self.sp.idx_final])
        for p in pr["cal"].values():
            self.assertTrue(np.isfinite(p).all() and ((p > 0) & (p < 1)).all())
        self.assertTrue(np.isfinite(pr["s_hat"]).all())
        self.assertGreater(max(self.model.curves["vol"]["val_r2"]), 0.0)  # la volatilité s'apprend sans volume
