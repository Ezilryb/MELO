"""Fenêtres temporelles communes à tous les actifs : disjointes, purgées, test final = les dernières dates, sans fuite d'étiquette."""
import unittest

import helpers040 as H
import numpy as np

from mmlab.labeling import LabelSpec
from mmlab.panel import load_panel, make_splits


class TestSplits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = H.tmpdir()
        cls.store, cls.symbols = H.make_store(root, n_assets=10, signal=0.0, seed=3)
        cls.label = LabelSpec()
        cls.panel = load_panel(cls.store, "crypto", cls.label)
        cls.a = cls.panel.arrays()
        cls.sp = make_splits(cls.panel, final_bars=250, n_folds=4)

    def test_panel_contains_every_asset_with_features_and_targets(self):
        self.assertEqual(sorted(self.panel.symbols), sorted(self.symbols))
        self.assertTrue(np.isfinite(self.a["fwd_ret"]).all() and np.isfinite(self.a["y_vol"]).all())
        self.assertTrue(self.panel.causality["ok"])

    def test_windows_are_disjoint_and_purged(self):
        d, sp, purge = self.a["date_id"], self.sp, self.sp.purge
        self.assertGreaterEqual(purge, self.label.purge)
        self.assertLess(d[sp.idx_fit].max() + purge, d[sp.idx_cal].min())  # l'étiquette du dernier ajustement est connue avant la calibration
        self.assertLess(d[sp.idx_cal].max() + purge, d[sp.idx_final].min())  # idem avant le test final
        self.assertEqual(len(set(sp.idx_fit) & set(sp.idx_cal)), 0)
        self.assertEqual(len(set(sp.idx_cal) & set(sp.idx_final)), 0)

    def test_final_window_is_the_last_dates_for_every_asset(self):
        d = self.a["date_id"]
        ids = np.unique(d)
        self.assertEqual(np.unique(d[self.sp.idx_final]).tolist(), ids[-self.sp.final_bars:].tolist())
        self.assertEqual(self.sp.final_bars, 250)

    def test_same_cut_dates_for_all_assets(self):
        # un marché ne peut pas être en test pendant qu'un autre est en entraînement à la même date
        d, c = self.a["date_id"], self.a["code"]
        cut = d[self.sp.idx_final].min()
        for code in np.unique(c):
            self.assertTrue((d[c == code][np.isin(np.flatnonzero(c == code), self.sp.idx_fit)] < cut).all())

    def test_folds_are_chronological_and_purged(self):
        d, purge = self.a["date_id"], self.sp.purge
        self.assertGreaterEqual(len(self.sp.folds), 3)
        last_end = -1
        for f in self.sp.folds:
            self.assertLess(d[f["fit"]].max() + purge, d[f["cal"]].min())
            self.assertLess(d[f["cal"]].max() + purge, d[f["test"]].min())
            self.assertGreater(d[f["test"]].min(), last_end)
            last_end = d[f["test"]].max()
            self.assertLess(d[f["test"]].max() + purge, d[self.sp.idx_final].min())  # aucun pli ne touche le test final
        # quantité de données croissante d'un pli à l'autre : c'est ce qui donne la courbe « apprentissage selon les données »
        sizes = [len(f["fit"]) for f in self.sp.folds]
        self.assertEqual(sizes, sorted(sizes))

    def test_final_window_is_capped_for_short_histories(self):
        sp = make_splits(self.panel, final_bars=100000, n_folds=3)
        self.assertLessEqual(sp.final_bars, int(0.3 * sp.n_dates) + 1)
        self.assertTrue(any("raccourci" in n for n in sp.notes))

    def test_too_short_history_gives_no_split_rather_than_a_dishonest_one(self):
        self.assertIsNone(make_splits(self.panel, final_bars=250, min_dates=10_000))


if __name__ == "__main__":
    unittest.main()
