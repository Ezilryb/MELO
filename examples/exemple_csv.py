"""Exemple : brancher ses propres fichiers CSV sur le moteur, via la façade « service ».

Le script fabrique d'abord un fichier d'exemple (données SIMULÉES) ; remplacez-le par vos fichiers
<SYMBOLE>.csv (voir le README pour le format de chaque marché).
Usage : python examples/exemple_csv.py
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from mmlab.data import CSVConnector, SyntheticConnector, SyntheticUniverse  # noqa: E402
from mmlab.service import Entitlements, ResearchService  # noqa: E402

with tempfile.TemporaryDirectory() as folder:
    raw = SyntheticConnector(SyntheticUniverse(seed=7, start="2014-01-01")).fetch("EQ_ETF")
    raw.rename_axis("date").to_csv(Path(folder) / "MON_ETF.csv")  # <- vos propres données ici

    with ResearchService(
        CSVConnector(folder),
        entitlements=Entitlements(max_datasets=1, max_candidates=2, allowed_models=("momentum", "ridge")),
    ) as service:
        result = service.run_study({
            "study": "exemple-csv",
            "datasets": [{"market": "equity", "symbol": "MON_ETF"}],
            "candidates": ["momentum", "ridge"],
            "overrides": {"train_min": 500, "n_boot": 300},
        })

pd.set_option("display.width", 200)
table = pd.DataFrame(result["results"])[["symbole", "modèle", "sharpe_net", "ic_bas", "ic_haut", "p_ajustee", "dsr", "verdict", "criteres_echoues"]]
print(table.round(3).to_string(index=False))
print("\nQualité des données :", result["quality"][0]["issues"] or "aucun problème")
print("Essais enregistrés :", result["n_trials"], "· version du code :", result["code_version"])
print(result["disclaimer"])
