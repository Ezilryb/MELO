# Données réelles : importer, vérifier, auditer

**Le logiciel ne télécharge rien.** Vous obtenez les fichiers auprès d'un fournisseur et vous respectez ses conditions d'utilisation (le logiciel ne les vérifie pas ; il vous oblige à les consigner). Aucune donnée de marché n'est livrée : les fichiers de test sont **synthétiques** (`FIXTURE_SYNTHETIC…`).

## Flux

    python -m mmlab data-import --file SPY.csv --symbol SPY --market etf --format yahoo \
        --source "export Yahoo Finance, date, procédure" --license "conditions du fournisseur : usage personnel" --store data_store
    python -m mmlab data-verify --store data_store --symbol SPY      # fichier brut inchangé + jeu de données reconstruit à l'identique
    python -m mmlab data-audit  --store data_store --out audit      # data_audit.html / .json
    python -m mmlab study       --store data_store --symbol SPY --horizon 1 --final-bars 750 --out etude

Chaque importation : copie du fichier brut sous `<store>/raw/<symbole>/<SHA-256 court>_<nom>` (jamais modifié) ; manifeste `<store>/manifests/<symbole>.json` (source, licence, date de collecte, format, options, notes de l'analyseur, actions de nettoyage, anomalies, empreinte du jeu de données, version du logiciel) ; audit automatique. `--source` et `--license` sont obligatoires. `--synthetic` marque un fichier fabriqué : l'audit le signale.

## Formats pris en charge (`real_data/formats.py`)

| Format | Disposition attendue | À vérifier auprès du fournisseur |
|---|---|---|
| `yahoo` | `Date, Open, High, Low, Close, Adj Close, Volume [, Dividends, Stock Splits]` | `Close` est ajusté des fractionnements mais pas des dividendes ; `Adj Close` des deux, **rétroactivement**. Option `adjust` : `pipeline` (prix tels quels + dividendes, le moteur applique le rendement total ; les fractionnements ne sont PAS réappliqués), `provider` (prix × Adj Close/Close), `none`, `auto` |
| `stooq` | `Date, Open, High, Low, Close, Volume` | prix supposés non ajustés des dividendes |
| `binance_klines` | bougies sans en-tête (12 colonnes) ou avec en-tête ; ms ou µs ; option `funding_file` (somme quotidienne des taux) | horodatage = ouverture de la barre ; barre quotidienne 00:00 → 24:00 UTC |
| `fx_bidask` | `bid_*`/`ask_*` (→ milieu et `spread`) ou prix milieu ; options `tz`, `date_col`, `dayfirst` | définition de la « clôture » quotidienne (souvent 22:00 UTC) ; unité du carry |
| `futures_contracts` | `date, contract, expiry, open, high, low, close, volume` (plusieurs lignes par date) | la série continue est construite par `markets.build_continuous_futures` |
| `generic` | CSV quelconque ; `columns` associe vos noms aux noms standard ; options `date_col`, `tz`, `date_format`, `dayfirst`, `sep`, `decimal`, `unit` | tout : le fuseau est SUPPOSÉ |

Les analyseurs ne corrigent rien en silence : désordre, doublons, dates illisibles sont consignés dans les notes ; le nettoyage (`clean_bars`) et le contrôle qualité (`check_bars`) les traitent et les rapportent.

## Ce que l'audit contrôle (`data_audit.html`)
1. **Provenance** : source, licence, date de collecte, SHA-256, commande de reconstruction. Données réelles sans manifeste → `NON_UTILISABLE`.
2. **Complétude et cohérence** : anomalies bloquantes ou non, trous de calendrier, valeurs manquantes, séquences de clôtures figées, volume nul, cinq plus grands mouvements (à vérifier à la main : événement réel ou erreur ?).
3. **Disponibilité (point-in-time)** : règle supposée de clôture et de latence. Par défaut (À ADAPTER) : actions/ETF 21:00 UTC + 30 min ; FX 22:00 + 15 min ; crypto : minuit suivant + 5 min ; futures 21:00 + 60 min.
4. **Biais de survie** : si un rapport d'univers est fourni (`Universe.survivorship_report`).
5. **Coûts supposés** et ce qui n'est **pas modélisé** (impact, carnet d'ordres, refus d'ordres, fiscalité).
6. **Suffisance** : barres nécessaires au protocole, et plus petit Sharpe annualisé détectable avec un test final de la longueur prévue (au mieux). *C'est souvent le résultat le plus important : si ce Sharpe est supérieur à ce qu'un modèle peut raisonnablement produire, le verdict final sera `INSUFFICIENT_EVIDENCE`, quelle que soit la qualité du modèle.*

Verdicts : `UTILISABLE`, `UTILISABLE_AVEC_RESERVES` (cas normal : coûts à calibrer, univers non évalué, ajustements rétroactifs…), `NON_UTILISABLE` (anomalie bloquante, provenance absente, histoire trop courte pour le protocole), `SYNTHETIQUE`.

## Point-in-time, révisions, survie (API Python)
- `as_of_dataset(ds, t)` : le jeu de données tel qu'il était **connu** à l'instant `t`. **Il n'est pas appelé automatiquement** : l'appeler avant de prédire est une décision d'intégration.
- `VintageSeries` : séries révisées (macro, fondamentaux) avec leurs millésimes ; `as_of(t)` ne montre que la dernière valeur publiée avant `t`. Aucune variable de ce type n'est utilisée aujourd'hui par les modèles ; l'outil est prêt et testé.
- `Universe` : composition historique avec dates d'entrée et de sortie, rendement terminal ; `survivorship_report` signale membres sans données, sorties sans données, séries arrêtées sans sortie enregistrée. **Il n'est pas branché sur la commande `data-audit`** (API Python seulement).

## Limites à connaître
- Les variables du modèle sont construites à partir de rendements, de volatilités et de rapports de prix sur fenêtre (`feature_engineering.py`), donc peu sensibles au niveau absolu des prix ; vérifiez ce point si vous ajoutez des variables.
- Les coûts de `markets.py` sont des **hypothèses de démonstration** : à calibrer sur votre courtier ou votre plateforme.
- Un seul actif à la fois dans `study` ; le simulateur de portefeuille exige un calendrier commun.
