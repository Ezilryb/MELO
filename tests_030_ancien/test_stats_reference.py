"""Lot 1 — Les formules statistiques sont vérifiées contre des simulations INDÉPENDANTES, pas contre elles-mêmes."""
import numpy as np
from scipy.stats import norm

from mmlab import stats


def test_expected_max_sharpe_matches_monte_carlo_and_published_value():
    # Valeur de référence de la littérature : pour N = 100 essais et V = 1, le crochet de la formule vaut ≈ 2,531.
    assert abs(stats.expected_max_sharpe(100, 1.0) - 2.531) < 0.002
    rng = np.random.default_rng(5)
    for n_trials in (10, 100, 1000):
        simulated = float(np.mean(rng.standard_normal((3000, n_trials)).max(axis=1)))
        assert abs(stats.expected_max_sharpe(n_trials, 1.0) - simulated) / simulated < 0.03, n_trials  # approximation de valeurs extrêmes


def test_probabilistic_sharpe_is_calibrated_under_fat_tails_and_skew():
    """Sous la vraie valeur du Sharpe, le PSR doit être ~uniforme sur ]0,1[ : P(PSR > 0,95) ≈ 5 %, P(PSR > 0,5) ≈ 50 %."""
    rng = np.random.default_rng(11)
    n, reps, true_sr = 600, 1500, 0.05
    hi95 = hi50 = 0
    for _ in range(reps):
        x = rng.standard_t(5, n) / np.sqrt(5 / 3)  # variance 1, queues épaisses
        x = x + 0.4 * (rng.exponential(1.0, n) - 1.0)  # asymétrie positive
        x = (x - 0.0) / x.std() + true_sr  # écart-type 1 ; moyenne ≈ true_sr (la moyenne empirique reste aléatoire)
        sr = x.mean() / x.std(ddof=1)
        s, k = stats.moments(x)
        psr = stats.prob_sharpe_ratio(sr, true_sr, n, s, k)
        hi95 += psr > 0.95
        hi50 += psr > 0.5
    assert 0.025 < hi95 / reps < 0.085, hi95 / reps
    assert 0.44 < hi50 / reps < 0.56, hi50 / reps


def test_deflated_sharpe_variants_are_documented_compared_and_conservative():
    rng = np.random.default_rng(2)
    sr_trials = rng.normal(0.0, 0.05, 50)  # 50 essais sans aucun avantage, Sharpe par barre dispersés
    ref = stats.deflated_sharpe_reference(0.12, 600, 0.0, 3.0, sr_trials)
    prag = stats.deflated_sharpe_pragmatic(0.12, 600, 0.0, 3.0, sr_trials)
    assert ref["variant"] == "publie" and prag["variant"] == "pragmatique_mad"
    assert abs(ref["sr0"] - prag["sr0"]) / ref["sr0"] < 0.25  # essais gaussiens : les deux variantes concordent
    # un essai très fort et isolé gonfle la variance échantillon mais pas la MAD : les variantes divergent, la décision retient la plus exigeante
    contaminated = np.append(sr_trials, 0.9)
    r2, p2 = stats.deflated_sharpe_reference(0.12, 600, 0, 3, contaminated), stats.deflated_sharpe_pragmatic(0.12, 600, 0, 3, contaminated)
    assert r2["sr0"] > 2.0 * p2["sr0"]
    both = stats.deflated_sharpe_both(0.12, 600, 0, 3, contaminated)
    assert both["dsr"] == min(r2["dsr"], p2["dsr"]) and both["sr0"] == max(r2["sr0"], p2["sr0"])
    # un seul essai : pas de déflation possible (SR0 = 0) ; le DSR se réduit au PSR
    one = stats.deflated_sharpe_reference(0.12, 600, 0.0, 3.0, [0.12])
    assert one["sr0"] == 0.0 and abs(one["dsr"] - stats.prob_sharpe_ratio(0.12, 0.0, 600, 0.0, 3.0)) < 1e-12


def test_effective_sample_size_and_minimum_detectable_effects():
    rng = np.random.default_rng(0)
    iid = rng.standard_normal(4000)
    assert stats.effective_sample_size(iid) > 3600
    ar = np.zeros(6000)
    e = rng.standard_normal(6000)
    for t in range(1, 6000):
        ar[t] = 0.5 * ar[t - 1] + e[t]
    assert 0.20 < stats.effective_sample_size(ar) / 6000 < 0.50  # théorique (1−ρ)/(1+ρ) = 1/3
    assert abs(stats.minimum_detectable_sharpe(500, 252) - 1.77) < 0.05  # (z_α + z_β)/√n × √252 ≈ 1,77
    assert stats.minimum_detectable_sharpe(2000, 252) < stats.minimum_detectable_sharpe(500, 252) / 1.9
    assert stats.minimum_detectable_auc(2000) < stats.minimum_detectable_auc(500)
    assert 0.52 < stats.minimum_detectable_auc(1000) < 0.56


def test_exact_binomial_intervals_and_world_counts():
    lo, hi = stats.clopper_pearson(0, 300)
    assert lo == 0.0 and abs(hi - 0.0122) < 0.0005
    assert stats.worlds_needed_for_rate_bound(0.01) == 299
    lo, hi = stats.clopper_pearson(5, 100)
    assert lo < 0.05 < hi and abs(lo - 0.0164) < 0.002 and abs(hi - 0.1128) < 0.002
    wl, wh = stats.wilson_interval(5, 100)
    assert wl < 0.05 < wh
    assert stats.worlds_needed_for_halfwidth(0.5, 0.05) in range(380, 390)


def test_pbo_flags_selection_that_does_not_generalise():
    vals = [stats.probability_of_backtest_overfitting(np.random.default_rng(100 + s).standard_normal((800, 12)) * 0.01, 10)["pbo"] for s in range(25)]
    assert 0.40 < float(np.mean(vals)) < 0.75  # bruit pur : PBO ≈ 0,5 ou un peu plus (découpages complémentaires)
    R = np.random.default_rng(3).standard_normal((1000, 20)) * 0.01
    R[:, 0] += 0.004  # un essai réellement bon : sa supériorité se retrouve hors échantillon
    assert stats.probability_of_backtest_overfitting(R, 10)["pbo"] < 0.1
    assert np.isnan(stats.probability_of_backtest_overfitting(R[:, :1], 10)["pbo"])


def test_expected_shortfall_is_the_mean_of_the_worst_tail():
    x = np.arange(1, 101, dtype=float) * -1.0  # -1 ... -100
    assert abs(stats.expected_shortfall(x, 0.05) - np.mean([-96, -97, -98, -99, -100])) < 1e-12
