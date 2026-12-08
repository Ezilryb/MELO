# Protocole multi-actifs (« panel ») — version 0.1.0

Un seul modèle est appris sur **tous** les actifs d'un marché à la fois (crypto d'abord ; actions, forex, futures : même moteur, un connecteur et des
règles de coûts propres à chaque marché). Module : `mmlab/panel.py`. Aucun module existant n'est modifié.

## Pourquoi
Sur un seul actif en barres quotidiennes, le test final (500 barres) ne peut détecter qu'un Sharpe annualisé d'environ 2,3 (> 1,0 exigé) : le verdict reste
`INSUFFICIENT_EVIDENCE`. Les actifs récents (< 2 210 barres) ne peuvent pas être validés seuls. Le panel empile les observations des actifs : plus d'information
**partagée**, un modèle utilisable sur un actif récent.

## Ce qui est conservé du protocole mono-actif
Contrat de prédiction haché · découpage chronologique purgé · calibration sur fenêtre distincte · réglage imbriqué · candidats logit / arbres / boosting / moyenne ·
règle de sélection · criblage en développement (le test final ne s'ouvre que si un candidat est prometteur) · test final **verrouillé** (une consultation, journalisée) ·
coûts de base / adverses / stress · références (passif, tendance simple, liquidités) · Sharpe déflaté avec nombre d'essais journalisé · PBO · puissance ·
quatre statuts (`PROMOTE`, `KEEP_CHAMPION`, `NO_CHAMPION`, `INSUFFICIENT_EVIDENCE`).

## Ce qui change
| Point | Choix |
|---|---|
| Rangées | (date, actif). Aucune identité d'actif n'est donnée au modèle. |
| Découpage | **par date**, identique pour tous les actifs (`make_split` sur les dates où ≥ `min_assets` actifs sont exploitables). Aucun actif ne voit le futur d'un autre. |
| Dépendance | Les actifs d'une même date sont corrélés : le bootstrap par blocs utilise des blocs de `mean_block × (actifs par date)` lignes, soit ~`mean_block` **dates**. La moyenne en coupe transversale précède le calcul de n_eff. |
| Stratégie | Exposition par actif = clip((p − fréquence connue) / `edge_scale`, −1, 1), ciblage de volatilité, puis **poids égaux** entre actifs disponibles. Coûts propres à chaque actif. |
| Nouveaux critères | `cross_section_ic` (classement des actifs, chaque jour) et `breadth` (≥ 50 % des actifs contribuent positivement ; aucun actif ne porte plus de max(40 %, 2/N) du gain). |
| Verrou | Clé `panel:<marché>` **indépendante de l'univers** : ajouter ou retirer un actif ne rouvre pas le test final. |
| Univers | Actifs exclus **avec leur raison** : < 300 observations exploitables, jours manquants > 1 %, qualité bloquante, stablecoins (CLI). Les introductions tardives sont conservées. |

## Limites à connaître (honnêtes)
* La **durée** de l'historique ne change pas : le test final couvre toujours les mêmes dates. Le gain de puissance vient du nombre d'actifs **effectifs** (les cryptos sont fortement corrélées : le gain est réel mais bien inférieur au nombre d'actifs).
* Pas de modèle de distribution des rendements (couverture, pinball) ni d'empilement dans cette version (voir `not_covered`).
* Un actif absent de l'univers est **scoré** par le modèle commun (`score_panel_bundle`) mais reste « non validé sur cet actif ».
* Un résultat négatif reste une réponse valide : aucun modèle n'a besoin d'être promu.

## Utilisation
```
python -m mmlab.panel --binance-dir <dossier des *_1d_*.csv> --out <dossier de sortie> [--fast] [--final-bars 500] [--exclude SYM ...]
```
Gardez le même `ledger.sqlite` (par défaut dans le dossier de sortie) d'une exécution à l'autre : il porte la mémoire du verrou du test final.
Sorties : `panel_report.json` (complet), `validation_summary.json` et `training_report.json` (structure lue par l'interface), `panel_report.html`.
