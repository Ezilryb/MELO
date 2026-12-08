# Reproduire depuis zéro

Testé avec Python 3.12.3 et les versions de `requirements-lock.txt` (numpy 2.5.4, pandas 3.0.6, scikit-learn 1.9.1, scipy 1.18.1). Les versions minimales de `requirements.txt` ne sont **pas** testées.

    python -m venv .venv && . .venv/bin/activate
    pip install -r requirements-lock.txt

## 1. Tests (102 tests, ≈ 60 s)

    python tests/run_tests.py                       # tout ; ou : python tests/run_tests.py test_leakage test_stats_reference
Journaux livrés : `logs/baseline_0.2.0_tests.log` (33 tests, avant toute modification), `logs/regression_after_030_changes.log` (les 33 anciens, après), `logs/tests_0.3.0_full.log` (les 102).

## 2. Contrôle par mutation (37 défauts volontaires, ≈ 4 min par tranche)

    python tests/mutation_check.py 1-19 ; python tests/mutation_check.py 20-37
Chaque mutation copie le projet, y injecte UN défaut (fuite du futur, purge supprimée, test final réouvrable, DSR moins exigeant, coûts sans effet, levier, normalisation globale, etc.) et vérifie qu'au moins un test échoue. Attendu : 37 détectées sur 37 (`logs/mutation_0.3.0_part1.log`, `…_part2.log`).

## 3. Exemple complet sur données SYNTHÉTIQUES (≈ 25 s)

    python examples/exemple_030.py --out exemple_sortie_030 --mc-dir mc_results
Importation → audit → étude (monde avec signal : `PROMOTE` ; sans signal : `INSUFFICIENT_EVIDENCE`) → cycle → prédictions → suivi → rapport de simulation.

## 4. Simulations de Monte-Carlo (≈ 40 min sur un cœur, reprise automatique)

    python -m mmlab mc --worlds "$(cat mc_results/plan.txt)" --out sortie_mc
    python -m mmlab mc-report --dir sortie_mc
Les mondes sont déterministes par graine (1000, 1001, …) ; une exécution interrompue reprend où elle s'est arrêtée. Des écarts marginaux sont possibles avec d'autres versions de bibliothèques numériques.

**Provenance des enregistrements livrés (`mc_results/`)** : produits par le code d'empreinte `f392c38e21b0`. Entre ce code et le code livré, les fichiers qui décident sont **identiques octet pour octet** (`protocol.py`, `validation.py`, `calibration.py`, `return_models.py`, `ensemble.py`, `cost_models.py`, `metrics.py`, `bundle.py`, `labeling.py`, `stats.py`, `importance.py`, `feature_engineering.py`, `backtest.py`, `train.py`, `models.py`, `markets.py`, `data.py`, `predict.py`). Seuls diffèrent : `monitor.py` (ajout de `reconcile(write=)` et de `health_board`, non utilisés par la simulation), `montecarlo.py` (étiquettes d'agrégation et champ d'empreinte) et `__main__.py` (commandes). La simulation a été interrompue par un redémarrage du conteneur puis reprise par tranches.

## 5. Données réelles
Voir `docs/DATA.md`. Le logiciel ne télécharge rien ; `--source` et `--license` sont obligatoires.

## 6. Régénérer la documentation synchronisée

    python docs/_build_docs.py        # docs/PROTOCOL.md (seuils) et docs/MONTE_CARLO.md (résultats)
