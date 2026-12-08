# Simulations de Monte-Carlo du protocole — résultats

*Fichier généré par `docs/_build_docs.py` à partir de `mc_results/summary.json`. Enregistrements produits par le code d'empreinte `f392c38e21b0` (aucun fichier de décision n'a changé depuis : voir REPRODUCE.md), protocole `0.3.0-protocol-1`, graines consécutives à partir de 1000, aucune graine sélectionnée.*

**Ce que cela décrit** : le comportement du PROTOCOLE sur des mondes SYNTHÉTIQUES (un actif de type cryptomonnaie, barres quotidiennes 7 j/7, 5 113 barres, test final de 1000 barres, politique allégée : régression logistique + arbres extrêmement aléatoires). **Ce que cela ne décrit pas** : des marchés réels.

## 1. Fausses promotions (aucun avantage au moment du test)

| Scénario | Mondes | Promus | Taux | IC 95 % exact | Test final ouvert |
|---|---|---|---|---|---|
| Aucun signal | 1000 | 0 / 1000 | 0.0 % | [0.0 ; 0.4] % | 12 % |
| Signal qui disparaît avant le test final | 120 | 0 / 120 | 0.0 % | [0.0 ; 3.0] % | 98 % |
| Inversion de signe avant le test final | 120 | 0 / 120 | 0.0 % | [0.0 ; 3.0] % | 98 % |
| Changement de régime de volatilité (sans signal) | 200 | 0 / 200 | 0.0 % | [0.0 ; 1.8] % | 12 % |
| Queues très épaisses (sans signal) | 200 | 0 / 200 | 0.0 % | [0.0 ; 1.8] % | 19 % |
| Trous, révisions et calendrier perturbé (sans signal) | 80 | 0 / 80 | 0.0 % | [0.0 ; 4.5] % | 11 % |

**Justification des effectifs.** Avec 0 événement, la borne supérieure exacte à 95 % est 1 − 0,05^(1/n) : il faut 299 mondes pour la garantir sous 1 %. Le scénario sans signal en compte 1000 → borne 0.37 %. Les autres scénarios (80 à 200 mondes) donnent des bornes plus larges : elles bornent le taux, elles ne démontrent pas son absence.

Les deux scénarios « effet perdu avant le test » sont instructifs : le développement voit l'effet (le test final est ouvert dans ~98 % des mondes), et c'est le test final verrouillé qui l'écarte — 0 promotion sur 120 dans chaque cas.

## 2. Détection d'un avantage réel (puissance)

| Scénario | Mondes | Promus | Taux | IC 95 % exact | Test final ouvert |
|---|---|---|---|---|---|
| Signal faible | 80 | 0 / 80 | 0.0 % | [0.0 ; 4.5] % | 15 % |
| Signal moyen | 80 | 8 / 80 | 10.0 % | [4.4 ; 18.8] % | 70 % |
| Signal fort | 80 | 44 / 80 | 55.0 % | [43.5 ; 66.2] % | 99 % |

*Signal faible — critères qui bloquent le plus (test ouvert, non promu) :* `dsr` (12), `beats_passive` (12), `discrimination` (11), `net_sharpe` (11), `beats_rule` (11)

*Signal moyen — critères qui bloquent le plus (test ouvert, non promu) :* `beats_rule` (36), `beats_passive` (33), `dsr` (29), `stability` (18), `calibration` (11)

*Signal fort — critères qui bloquent le plus (test ouvert, non promu) :* `calibration` (19), `beats_rule` (17), `beats_passive` (4), `dsr` (2), `stability` (2)

**Lecture honnête.** Le protocole est CONSERVATEUR : pour un signal très fort (≈ Sharpe 4, AUC ≈ 0,7) il ne promeut qu'environ la moitié des mondes avec un test final de 1 000 barres ; pour un signal faible il ne conclut jamais, pour un signal moyen presque jamais. C'est le prix d'un taux de fausses promotions quasi nul. Les critères qui bloquent le plus les signaux forts sont `calibration` et `beats_rule` (test apparié contre la règle de tendance, peu puissant sur 1 000 barres) : ce sont des CHOIX de politique, ajustables, mais tout ajustement après avoir vu des résultats crée une nouvelle version du protocole et exige un nouveau test final jamais consulté.

## 3. Coûts réels sous-estimés

Coûts réels = ×8 les coûts modélisés (le protocole teste ×2 et ×3). Promotions dangereuses (Sharpe réel ≤ 0) : 0 / 80. Multiple de coûts supporté par les modèles promus : médiane ×16, minimum ×8. Un signal assez fort pour être promu supporte de forts surcoûts ; ce résultat ne dit rien d'un avantage marginal, que le protocole ne promeut pas.

## 4. Suivi après la promotion (500 barres)

| Scénario | Promus suivis | Alarmes CUSUM | Délai médian [Q1 ; Q3] (barres) | Dérive de relation | Rendement net dégradé |
|---|---|---|---|---|---|
| Signal fort qui persiste après la promotion | 55 | 6 / 55 | 335 [246 ; 424] | 0 / 55 | 1 / 55 |
| Signal qui disparaît après la promotion | 55 | 51 / 55 | 313 [244 ; 352] | 37 / 55 | 47 / 55 |
| Signal qui s'inverse après la promotion | 55 | 55 / 55 | 225 [207 ; 290] | 55 / 55 | 55 / 55 |

Quand l'avantage persiste, la CUSUM donne environ 11 % de fausses alarmes sur 500 barres (son niveau nominal de 5 % vaut pour un horizon de 250 barres). Quand l'avantage disparaît ou s'inverse, le délai médian de détection est de **plusieurs mois** (≈ 225 barres pour une inversion, ≈ 313 pour une disparition). Une banque de CUSUM à plusieurs échelles et une CUSUM sur les rendements nets ont été essayées sur quelques mondes (exploratoire, non conservées) : elles ne détectaient pas plus vite. Le rapport signal/bruit d'une prédiction binaire quotidienne est faible, même après une inversion complète de la relation : c'est une limite d'INFORMATION, pas un réglage à resserrer. Les tests par fenêtre (dérive de relation, rendement net) confirment à la fin de la période.

## 5. Limites

- Mondes synthétiques ; un seul actif ; politique allégée ; corrélations entre actifs non simulées.
- 12 scénarios sur 13 comptent entre 80 et 300 mondes : les intervalles sont larges.
- Détection/délai calculés sur les seuls mondes promus.
- La simulation a été interrompue par un redémarrage du conteneur et reprise par tranches : le déterminisme par graine rend le résultat identique à une exécution continue.
