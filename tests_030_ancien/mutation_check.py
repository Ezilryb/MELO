"""Test de mutation : les tests détectent-ils vraiment les défauts qu'ils prétendent détecter ?

Pour chaque « mutation », une COPIE du projet reçoit un défaut volontaire (fuite du futur, promotion sans validation, etc.),
puis les tests concernés sont exécutés : ils doivent ÉCHOUER. Le projet d'origine n'est jamais modifié.

    python tests/mutation_check.py          # environ 1 minute ; code de sortie 1 si une mutation n'est pas détectée
"""
import pathlib
import shutil
import subprocess
import sys
import tempfile

SRC = pathlib.Path(__file__).resolve().parents[1]
MUTATIONS = [
    ("fuite à l'entraînement : le futur est fourni à l'entraîneur", "mmlab/train.py",
     "head = dataset.bars.iloc[: cutoff_pos + 1]  # le futur n'existe pas pour l'entraînement", "head = dataset.bars",
     ["test_training_never_sees_the_future_and_is_reproducible"]),
    ("référence glissante qui utilise un résultat pas encore connu", "mmlab/feature_engineering.py",
     "known = up.shift(label.purge)", "known = up",
     ["test_labels_baseline_and_schema_are_causal"]),
    ("décision qui regarde la barre suivante (anticipation)", "mmlab/predict.py",
     "expected = pd.Series(p * gain - (1.0 - p) * loss, index=bars.index) * vol",
     "expected = pd.Series(p * gain - (1.0 - p) * loss, index=bars.index).shift(-1) * vol",
     ["test_score_frame_is_causal_and_identical_to_serving"]),
    ("promotion sans archiver l'ancien champion", "mmlab/model_registry.py",
     "self.con.execute(\"UPDATE models SET stage='archived', retired_at=? WHERE version_id=?\", (now, old[0]))", "pass",
     ["test_model_registry_versions_single_champion_and_integrity"]),
    ("rapprochement d'une issue pas encore connue", "mmlab/monitor.py",
     "        if end > n - 1:\n            pending += 1  # l'issue n'est pas encore connue\n            continue\n", "        end = min(end, n - 1)\n",
     ["test_reconcile_waits_for_outcomes_and_never_edits_predictions"]),
    ("prédiction dupliquée à chaque appel", "mmlab/predict.py",
     "        if ts in seen:\n            return {**base, \"status\": \"already_recorded\", \"hash\": seen[ts]}\n", "",
     ["test_prediction_engine_is_readonly_idempotent_and_flags_unconfirmed"]),
    ("champion remplacé par un candidat qui n'a pas passé la validation", "mmlab/retrain.py",
     "valid = [v for v in cand if reports[v][\"verdict\"] == VALID]", "valid = list(cand)",
     ["test_champion_is_kept_when_the_effect_disappears_and_flagged_unconfirmed",
      "test_cycle_promotes_real_effect_rejects_noise_and_respects_schedule"]),
    ("artefact chargé sans vérifier son empreinte", "mmlab/model_registry.py",
     "        if sha256_file(path) != row[\"artifact_sha256\"]:\n            raise ArtifactIntegrityError(f\"{version_id} : empreinte SHA-256 différente de celle enregistrée — artefact altéré\")\n", "",
     ["test_model_registry_versions_single_champion_and_integrity"]),
    ("moteur de prédiction qui importe le code d'entraînement", "mmlab/predict.py",
     "from .registry import PaperLedger", "from .registry import PaperLedger\nfrom .train import train_model",
     ["test_prediction_environment_cannot_import_training_or_research_code"]),
    ("seuil CUSUM sans calibration (trop bas)", "mmlab/monitor.py",
     "    return float(np.quantile(smax, 1.0 - alpha))", "    return 0.5",
     ["test_cusum_controls_false_alarms_and_detects_loss_of_skill"]),
    ("champion non confirmé qui garde sa position", "mmlab/predict.py",
     "flat = (not confirmed) and self.flat_when_unconfirmed", "flat = False",
     ["test_prediction_engine_is_readonly_idempotent_and_flags_unconfirmed"]),
    ("« aucun champion » traité comme une alerte (cycles à répétition sur la même fenêtre)", "mmlab/monitor.py",
     "                \"should_retrain\": False}", "                \"should_retrain\": True}",
     ["test_no_champion_is_not_an_alert_and_alerts_are_rate_limited"]),
]


def run_one(i: int, name: str, rel: str, old: str, new: str, tests: list, module: str = "test_lifecycle") -> bool:
    dst = pathlib.Path(tempfile.mkdtemp(prefix=f"mmlab_mut{i}_"))
    try:
        shutil.copytree(SRC, dst / "p", ignore=shutil.ignore_patterns("__pycache__", "sortie*", ".git"))
        target = dst / "p" / rel
        text = target.read_text(encoding="utf-8")
        if old not in text:
            print(f"[{i:>2}] MUTATION NON APPLIQUÉE (le code a changé ?) : {name}")
            return False
        target.write_text(text.replace(old, new, 1), encoding="utf-8")
        code = (
            "import sys, warnings, importlib\n"
            f"warnings.simplefilter('ignore'); sys.path[:0] = [{str(dst / 'p')!r}, {str(dst / 'p' / 'tests')!r}]\n"
            f"m = importlib.import_module({module!r}); failed = 0\n"
            f"for t in {tests!r}:\n"
            "    try: getattr(m, t)()\n"
            "    except BaseException: failed += 1\n"
            f"print('ECHECS', failed, 'SUR', {len(tests)})\n"
        )
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
        line = next((x for x in out.stdout.splitlines() if x.startswith("ECHECS")), "ECHECS 0 SUR ? (" + out.stderr[-150:] + ")")
        caught = line.split()[1] != "0"
        print(f"[{i:>2}] {'DÉTECTÉE    ' if caught else 'NON DÉTECTÉE'} — {name}")
        return caught
    finally:
        shutil.rmtree(dst, ignore_errors=True)


if __name__ == "__main__":
    from mutations_030 import MUTATIONS_030

    ALL = MUTATIONS + MUTATIONS_030
    lo, hi = 1, len(ALL)
    if len(sys.argv) > 1:  # plage facultative : `python tests/mutation_check.py 1-15`
        a, _, b = sys.argv[1].partition("-")
        lo, hi = int(a), int(b or a)
    results = [run_one(i, *m) for i, m in enumerate(ALL, 1) if lo <= i <= hi]
    print(f"\n{sum(results)} mutation(s) détectée(s) sur {len(results)} (mutations {lo} à {min(hi, len(ALL))} sur {len(ALL)})")
    sys.exit(0 if all(results) else 1)
