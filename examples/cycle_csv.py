"""Exemple : faire tourner le laboratoire au jour le jour sur VOS fichiers CSV.

Le script fabrique d'abord un fichier d'exemple (données SIMULÉES, avec une tendance injectée pour que la démonstration
produise un modèle) ; remplacez-le par vos propres fichiers <SYMBOLE>.csv (voir le README pour le format de chaque marché).
Il simule ensuite l'arrivée de nouvelles lignes dans le fichier, comme si vous y ajoutiez chaque soir la séance terminée.

    python examples/cycle_csv.py

Au quotidien, avec vos vraies données, il suffit de répéter ceci une fois par jour (tâche planifiée, cron...), après
avoir ajouté la séance terminée à votre CSV :

    with QuantLab("mon_laboratoire", CSVConnector("mes_csv")) as lab:
        résultat = lab.daily("equity", "MON_ETF")      # données → suivi → réentraînement si échéance → prédiction
"""
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from mmlab.data import SYNTH_SYMBOLS, CSVConnector, SyntheticConnector, SyntheticUniverse  # noqa: E402
from mmlab.evaluate import ValidationPolicy  # noqa: E402
from mmlab.lab import QuantLab  # noqa: E402
from mmlab.retrain import RetrainPolicy  # noqa: E402

MARKET, SYMBOL = "crypto", "MA_CRYPTO"

with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
    work = Path(work)
    (work / "mes_csv").mkdir()
    raw = SyntheticConnector(
        SyntheticUniverse(seed=7, start="2014-01-01", end="2020-03-31"),
        {SYMBOL: replace(SYNTH_SYMBOLS["CRYPTO_TREND_CTRL"], trend_strength=0.5, trend_halflife=20)},
    ).fetch(SYMBOL)
    csv = work / "mes_csv" / f"{SYMBOL}.csv"  # <- vos propres données ici
    history = raw[raw.index <= "2019-12-31"]
    history.rename_axis("date").to_csv(csv)

    policy = RetrainPolicy(validation=ValidationPolicy(n_boot=500))
    with QuantLab(work / "mon_laboratoire", CSVConnector(work / "mes_csv"), policy) as lab:
        lab.update_data(MARKET, SYMBOL, now=pd.Timestamp("2020-01-01", tz="UTC"))
        cycle = lab.build(MARKET, SYMBOL)  # premier cycle : entraînement de candidats, validation sur 2 ans jamais vus, décision
        print(f"Cycle initial : {cycle['decision']} — {cycle['reason']}")
        for vid, c in cycle.get("candidates", {}).items():
            print(f"   {vid.split('@')[1]:<3} {c['kind']:<6} {c['verdict']:<10} échecs : {c['failed'] or '—'}")

        for day in pd.date_range("2020-01-01", "2020-01-05", tz="UTC"):
            raw[raw.index <= day].rename_axis("date").to_csv(csv)  # le fichier s'allonge d'une séance
            out = lab.daily(MARKET, SYMBOL, now=day + pd.Timedelta(days=1))
            p = out["prediction"]
            if p["status"] == "ok":
                print(f"{day.date()}  P(hausse) = {p['p_up']:.1%}  rendement espéré = {p['expected_return']:+.2%} "
                      f"(seuil de coût {p['cost_threshold']:.2%})  position = {p['position']:+.2f}  modèle {p['model_version'].split('@')[1]}")
            else:
                print(f"{day.date()}  {p['status']} : {p.get('message', '')}")

        h = lab.monitor(MARKET, SYMBOL)
        print(f"Suivi : {h['status']} — {h['reasons'][0]}")
        print("Résultats rapprochés :", h["reconciliation"])
        print("Fichiers créés :", sorted(p.relative_to(work).as_posix() for p in (work / "mon_laboratoire").rglob("*") if p.is_file())[:8], "...")
