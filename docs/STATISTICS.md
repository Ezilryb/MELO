# Formules statistiques : définitions, hypothèses, vérifications

## Discrimination et calibration : deux choses différentes
- **Discrimination** (AUC, PR-AUC) : le modèle classe-t-il les hausses avant les baisses ? Une transformation monotone des probabilités ne la change pas : **l'AUC ne dit rien de la valeur numérique des probabilités**.
- **Calibration** (Brier, log-loss, courbe de fiabilité, pente) : quand le modèle annonce 60 %, observe-t-on ≈ 60 % de hausses ? Un modèle peut avoir une AUC > 0,5 et des probabilités très mal calibrées.
- Le README de la 0.2.0 utilisait « AUC > 0,5 » comme condition de validation et laissait Brier et calibration non bloquants : c'est corrigé dans le protocole 0.3.0 (critères `discrimination` ET `calibration` séparés, plus un écart minimal d'AUC).
- Vérifié par `test_calibration_repairs_probabilities_without_changing_the_ranking` (AUC identique avant/après calibration, pente et ECE corrigées) et `test_a_high_auc_does_not_prove_good_probabilities`.

## Sharpe probabiliste et déflaté (Bailey & López de Prado)
Avec SR le Sharpe **non annualisé** (par barre), T le nombre d'observations, γ3 l'asymétrie, γ4 le kurtosis **brut** (3 pour une loi normale) :

    PSR(SR*) = Φ( (SR − SR*) · √(T − 1) / √(1 − γ3·SR + (γ4 − 1)/4 · SR²) )
    SR0      = √V · ( (1 − γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e)) )        γ = constante d'Euler-Mascheroni
    DSR      = PSR(SR0)

V = variance **transversale** des Sharpe des N essais ; N = nombre d'essais. Hypothèses : essais indépendants ; sans avantage réel sous H0 ; Sharpe non annualisés. Si les essais sont corrélés, N devrait être un nombre d'essais *effectifs* (inférieur au nombre brut) : prendre le nombre brut est prudent.

**Deux variantes sont calculées** (`stats.deflated_sharpe_both`) :
- `publie` : V = variance échantillon (ddof = 1) des Sharpe des essais — la méthode publiée ;
- `pragmatique_mad` : V estimée par la MAD avec un plancher 1/T (variante de la 0.2.0, robuste à un essai très fort mais qui peut sous-estimer V quand les essais sont peu dispersés).
**La décision retient la plus exigeante des deux** (DSR le plus bas). Le Sharpe déflaté et le PBO contrôlent le biais de sélection ; ce ne sont pas des certificats de rentabilité.

Vérifications indépendantes (`tests/test_stats_reference.py`) : la valeur du crochet de SR0 pour N = 100 et V = 1 est ≈ 2,531 (valeur de la littérature) ; E[max] de N gaussiennes simulé vs formule à 3 % près pour N = 10, 100, 1 000 ; **calibration du PSR par simulation** sous queues épaisses et asymétrie (P(PSR > 0,95) ≈ 5 %, P(PSR > 0,5) ≈ 50 % sous la vraie valeur) ; divergence documentée entre variantes quand un essai isolé est très fort.

## Taille d'échantillon effective
`n_eff = n / (1 + 2·Σ_{k=1..L} (1 − k/(L+1))·ρ_k)` avec L = ⌊4·(n/100)^(2/9)⌋ (poids de Bartlett, comme Newey-West), plafonnée à n (prudence). Les positions persistantes et les horizons qui se chevauchent rendent les rendements autocorrélés : n_eff < n.

## Effets minimaux détectables
- Sharpe annualisé détectable (unilatéral, H0 : SR ≤ 0) : résolution de `SR = (z_α + z_puissance)·√((1 + SR²/2)/n_eff)` par barre (Lo, 2002), puis ×√(périodes par an). 500 observations quotidiennes (252/an) : ≈ 1,77.
- AUC détectable : erreur-type de Hanley & McNeil évaluée sous H1.
Normalité approchée : ce sont des ordres de grandeur, optimistes quand les queues sont épaisses.

## Intervalles exacts et effectifs de simulation
- Intervalle de **Clopper-Pearson** pour les taux (bon choix près de 0) ; Wilson disponible.
- Sans événement, borne supérieure à 95 % = 1 − 0,05^(1/n) : 299 mondes pour garantir < 1 % (`worlds_needed_for_rate_bound`).

## PBO — probabilité de surajustement du backtest
Validation croisée symétrique combinatoire (Bailey, Borwein, López de Prado & Zhu) : le temps est coupé en blocs ; pour chaque moitié, on retient le meilleur essai puis on mesure son rang sur la moitié complémentaire ; PBO = part des découpages où ce rang est sous la médiane. Sur du **bruit pur** il vaut ≈ 0,5 à 0,6 (la somme IS + OOS est fixe : un essai très bon d'un côté est un peu moins bon de l'autre) ; il tombe vers 0 quand un essai est réellement bon.

## Autres mesures
- **ES (CVaR) 5 %** : moyenne des 5 % pires rendements ; pour une position courte, la perte est la queue HAUTE du rendement.
- **Pente de calibration** : régression logistique de y sur logit(p), intervalle bootstrap par blocs ; 1 = parfaite, < 1 = sur-confiance, ≤ 0 = aucune information.
- **Bootstrap stationnaire** (blocs de longueur moyenne `mean_block`) pour les p-valeurs et intervalles de Sharpe, d'AUC et de différences appariées.
- **Perte de quantile** (pinball) et couverture de l'intervalle 5–95 % (nominal 90 %) pour la distribution des rendements.

## Ce que ces outils ne font pas
Ils ne corrigent pas des données fausses, une exécution irréaliste ou un horizon trop court. Le nombre de mondes ou d'observations détermine la précision : tous les taux sont donnés avec leur intervalle.
