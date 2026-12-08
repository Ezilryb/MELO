"""Tests du cycle de vie : données incrémentales, entraînement, registre, prédiction, suivi, réentraînement, isolation."""
import ast
import json
import shutil
import sqlite3
import tempfile
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from mmlab.backtest import probability_metrics
from mmlab.data import SYNTH_SYMBOLS, DataConnector, SyntheticConnector, SyntheticUniverse, load_dataset
from mmlab.data_pipeline import DataRevisionError, DataStore
from mmlab.evaluate import ValidationPolicy
from mmlab.feature_engineering import LabelSpec, direction_labels, make_labels, model_key, schema_hash, trailing_base_rate
from mmlab.lab import QuantLab
from mmlab.markets import get_market
from mmlab.model_registry import ArtifactIntegrityError, ModelRegistry, RegistryError
from mmlab.monitor import (MonitorPolicy, calibrate_cusum, cusum_check, degradation_test, feature_drift, prediction_frame,
                           reconcile)
from mmlab.predict import PredictionEngine, score_frame
from mmlab.registry import PaperLedger
from mmlab.retrain import RetrainPolicy, run_cycle
from mmlab.stats import bootstrap_auc
from mmlab.train import ModelSpec, train_model

from test_system import _open_sqlite_files  # noqa: E402  (même dossier de tests)

BASE = SYNTH_SYMBOLS["CRYPTO_TREND_CTRL"]
FAST_VALIDATION = ValidationPolicy(n_boot=300)
POLICY = RetrainPolicy(validation=FAST_VALIDATION)


def _spec(strength: float, end: str | None = None):
    return replace(BASE, trend_strength=strength, trend_halflife=20, trend_end=end)


def _dataset(name: str, strength: float, end: str = "2019-12-31", universe_end: str = "2019-12-31", trend_end: str | None = None):
    u = SyntheticUniverse(seed=7, start="2014-01-01", end=universe_end)
    conn = SyntheticConnector(u, {name: _spec(strength, trend_end)})
    return load_dataset(conn, get_market("crypto"), name, end=end), conn


def _champion_workspace(tmp: str):
    """Registre avec un champion (effet réel) + son jeu de données. Retourne (dossier du registre, jeu de données, clé)."""
    ds, _ = _dataset("STRONG", 0.5)
    root = Path(tmp) / "modeles"
    with ModelRegistry(root) as reg:
        out = run_cycle(reg, ds, POLICY)
    assert out["decision"] == "promoted", out["decision"]
    return root, ds, out["key"]


# ---------------------------------------------------------------------------
# Variables, étiquettes, causalité
# ---------------------------------------------------------------------------
def test_labels_baseline_and_schema_are_causal():
    ds, _ = _dataset("STRONG", 0.5)
    label = LabelSpec(horizon=3, delay_bars=1)
    up = direction_labels(ds.bars, label)
    assert up.iloc[-label.purge:].isna().all() and up.iloc[:-label.purge].notna().all()  # le futur n'existe pas encore
    vol = pd.Series(1.0, index=ds.bars.index)
    assert make_labels(ds.bars, label, vol)["up"].equals(up)

    # la référence glissante en t ne dépend d'aucun prix postérieur à t
    T = 1500
    corrupted = ds.bars.copy()
    corrupted.iloc[T + 1:, corrupted.columns.get_indexer(["open", "high", "low", "close"])] *= 7.3
    a = trailing_base_rate(up, label, 0.5)
    b = trailing_base_rate(direction_labels(corrupted, label), label, 0.5)
    assert np.allclose(a.iloc[: T + 1], b.iloc[: T + 1])

    cols = ["a", "b", "c"]
    assert schema_hash(cols, label) != schema_hash(["b", "a", "c"], label)
    assert schema_hash(cols, label) != schema_hash(cols, LabelSpec(horizon=4))
    assert model_key("crypto", "X", label) != model_key("crypto", "X", LabelSpec(horizon=1))


def test_training_never_sees_the_future_and_is_reproducible():
    ds, _ = _dataset("STRONG", 0.5)
    cutoff = 1700
    art, rep = train_model(ds, ModelSpec("logit"), cutoff_pos=cutoff)
    assert art["train"]["cutoff_pos"] == cutoff
    last_label_row = ds.bars.index.get_loc(pd.Timestamp(rep["train_last_label_row"]))
    assert last_label_row <= cutoff - LabelSpec().purge  # aucune étiquette inconnue à la coupure n'a servi

    # détruire tout ce qui suit la coupure ne change rien : l'entraîneur ne le reçoit même pas
    wrecked = ds.__class__(**{**ds.__dict__, "bars": ds.bars.copy()})
    wrecked.bars.iloc[cutoff + 1:, :] = np.nan
    art2, _ = train_model(wrecked, ModelSpec("logit"), cutoff_pos=cutoff)
    X = art["reference"]["values"][-200:].astype(float)
    assert np.allclose(art["estimator"].predict_proba(X), art2["estimator"].predict_proba(X))
    art3, _ = train_model(ds, ModelSpec("logit"), cutoff_pos=cutoff)  # reproductible
    assert np.allclose(art["estimator"].predict_proba(X), art3["estimator"].predict_proba(X))
    assert art["schema_hash"] == art3["schema_hash"] and art["base_rate"] == art3["base_rate"]


def test_score_frame_is_causal_and_identical_to_serving():
    ds, _ = _dataset("STRONG", 0.5)
    art, _ = train_model(ds, ModelSpec("gbm", tune=False), cutoff_pos=1700)
    full = score_frame(art, ds.bars, ds.market)
    for k in (1750, 1900, 2100):  # évaluer sur l'historique tronqué en k donne la même ligne que sur l'historique complet
        cut = score_frame(art, ds.bars.iloc[: k + 1], ds.market).iloc[-1]
        for col in ("p_up", "expected_return", "target"):
            assert np.isclose(cut[col], full[col].iloc[k], equal_nan=True), (k, col)


# ---------------------------------------------------------------------------
# Registre de modèles
# ---------------------------------------------------------------------------
def test_model_registry_versions_single_champion_and_integrity():
    before = _open_sqlite_files()
    ds, _ = _dataset("STRONG", 0.5)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp) / "m"
        ids = []
        with ModelRegistry(root) as reg:
            for _ in range(3):
                art, rep = train_model(ds, ModelSpec("logit", tune=False), cutoff_pos=1700)
                ids.append(reg.register(art, rep))
            assert [i.split("@")[1] for i in ids] == ["v1", "v2", "v3"]
            reg.promote(ids[0], "test")
            reg.promote(ids[1], "test")  # v1 doit être archivé dans la même transaction
            assert reg.champion(rep["key"])["version_id"] == ids[1] and reg.get(ids[0])["stage"] == "archived"
            reg.reject(ids[2], "test")
            for bad in (lambda: reg.promote(ids[2], "x"), lambda: reg.reject(ids[1], "x")):  # transitions invalides
                try:
                    bad()
                    raise AssertionError("transition invalide acceptée")
                except RegistryError:
                    pass
            try:  # l'unicité du champion est imposée par la base elle-même, pas seulement par le code
                reg.con.execute("UPDATE models SET stage='champion' WHERE version_id=?", (ids[0],))
                raise AssertionError("deux champions acceptés")
            except sqlite3.IntegrityError:
                reg.con.rollback()
            assert [e["event"] for e in reg.events(rep["key"])].count("promoted") == 2
            assert reg.verify() == [] and isinstance(reg.load(ids[1]), dict)

        with ModelRegistry(root, readonly=True) as ro:  # lecture seule : aucune écriture possible, ni par l'API ni par SQL
            assert ro.champion(rep["key"])["version_id"] == ids[1]
            try:
                ro.promote(ids[2], "x")
                raise AssertionError("écriture acceptée en lecture seule")
            except RegistryError:
                pass
            try:
                ro.con.execute("DELETE FROM models")
                raise AssertionError("suppression acceptée en lecture seule")
            except sqlite3.OperationalError:
                pass

        path = root / ro.get(ids[1])["artifact_file"] if False else None  # (ro est fermé : on relit le chemin ci-dessous)
        with ModelRegistry(root, readonly=True) as ro:
            path = root / ro.get(ids[1])["artifact_file"]
        data = bytearray(path.read_bytes())
        data[len(data) // 2] ^= 0xFF
        path.write_bytes(bytes(data))
        with ModelRegistry(root, readonly=True) as ro:
            assert any(ids[1] in p for p in ro.verify())
            try:
                ro.load(ids[1])
                raise AssertionError("artefact altéré chargé")
            except ArtifactIntegrityError:
                pass
        assert _open_sqlite_files() == before  # aucune connexion laissée ouverte


# ---------------------------------------------------------------------------
# Moteur de prédiction et rapprochement
# ---------------------------------------------------------------------------
def test_prediction_engine_is_readonly_idempotent_and_flags_unconfirmed():
    before = _open_sqlite_files()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root, ds, key = _champion_workspace(tmp)
        with ModelRegistry(root) as rw:
            try:
                PredictionEngine(rw, PaperLedger(Path(tmp) / "x.sqlite"))
                raise AssertionError("le moteur a accepté un registre en écriture")
            except ValueError:
                pass
        with ModelRegistry(root, readonly=True) as ro, PaperLedger(Path(tmp) / "p.sqlite") as ledger:
            eng = PredictionEngine(ro, ledger)
            T = ds.bars.index[-1]
            p1 = eng.predict(ds, key)
            p2 = eng.predict(ds, key)  # déjà enregistrée : jamais dupliquée ni modifiée
            assert p1["status"] == "ok" and p2["status"] == "already_recorded" and p2["hash"] == p1["hash"]
            assert len(ledger.frame("prediction", key)) == 1 and ledger.verify() == (True, None)
            assert 0.0 <= p1["p_up"] <= 1.0 and np.isclose(p1["p_up"] + p1["p_down"], 1.0) and "garantie" in p1["disclaimer"]

            # seules les données jusqu'à `asof` comptent : la barre finale du jeu complet ne modifie pas la prédiction d'hier
            asof = ds.bars.index[-30]
            full = eng.predict(ds, key, asof=asof, record=False)
            trunc = ds.__class__(**{**ds.__dict__, "bars": ds.bars[ds.bars.index <= asof]})
            cut = PredictionEngine(ro, PaperLedger(":memory:")).predict(trunc, key, record=False)
            assert np.isclose(full["p_up"], cut["p_up"]) and full["asof"] == cut["asof"]

            assert eng.predict(ds, "crypto:AUTRE:h1d1o")["status"] == "no_champion"  # pas de champion : pas de prédiction
            other, _ = _dataset("AUTRE", 0.0)
            try:
                eng.predict(other, key)
                raise AssertionError("jeu de données d'un autre actif accepté")
            except ValueError:
                pass
        with ModelRegistry(root) as rw:  # champion non confirmé : la prédiction est émise mais signalée
            rw.set_confirmation(rw.champion(key)["version_id"], False, {})
        with ModelRegistry(root, readonly=True) as ro, PaperLedger(":memory:") as ledger:
            out = PredictionEngine(ro, ledger).predict(ds, key, record=False)
            assert out["model_confirmed"] is False and "warning" in out
            # non confirmé : la probabilité est conservée, la position est forcée à plat, celle du modèle reste visible
            assert out["position"] == 0.0 and out["side"] == 0.0 and out["position_forced_flat"] is True
            assert np.isclose(out["p_up"], p1["p_up"]) and np.isclose(out["position_model"], p1["position"])
            loose = PredictionEngine(ro, PaperLedger(":memory:"), flat_when_unconfirmed=False).predict(ds, key, record=False)
            assert np.isclose(loose["position"], p1["position"]) and loose["position_forced_flat"] is False
        assert T == ds.bars.index[-1]
        assert _open_sqlite_files() == before


def _forced_champion(root, ds) -> str:
    """Champion promu SANS passer par la porte de validation : pour les tests qui ne portent pas sur la validation."""
    with ModelRegistry(root) as reg:
        art, rep = train_model(ds, ModelSpec("logit", tune=False), cutoff_pos=len(ds.bars) - 731)
        reg.promote(reg.register(art, rep), "promotion forcée (test)")
    return rep["key"]


def test_reconcile_waits_for_outcomes_and_never_edits_predictions():
    ds, conn = _dataset("STRONG", 0.5, end="2019-12-31", universe_end="2020-01-31")
    later = load_dataset(conn, get_market("crypto"), "STRONG", end="2020-01-02")  # deux barres de plus sont arrivées
    n = len(ds.bars)
    assert len(later.bars) == n + 2
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        key = _forced_champion(Path(tmp) / "m", ds)
        with ModelRegistry(Path(tmp) / "m", readonly=True) as ro, PaperLedger(Path(tmp) / "p.sqlite") as ledger:
            eng = PredictionEngine(ro, ledger)
            for pos in (n - 3, n - 2, n - 1):
                assert eng.predict(ds, key, asof=ds.bars.index[pos])["status"] == "ok"
            before = ledger.frame("prediction", key)[["hash", "p_up", "asof"]].copy()
            r1 = reconcile(ledger, ds, key)  # horizon 1 + délai 1 : seule la prédiction de n-3 a une issue connue
            assert (r1["new_outcomes"], r1["pending"]) == (1, 2)
            fr = prediction_frame(ledger, key)
            px = ds.bars["open"].to_numpy()
            assert np.isclose(fr["realized_return"].iloc[0], px[n - 1] / px[n - 2] - 1.0)
            assert fr["up"].notna().sum() == 1
            assert reconcile(ledger, ds, key)["new_outcomes"] == 0  # idempotent
            r2 = reconcile(ledger, later, key)  # les deux dernières issues sont désormais connues
            assert (r2["new_outcomes"], r2["pending"]) == (2, 0)
            fr = prediction_frame(ledger, key)
            pl = later.bars["open"].to_numpy()
            assert fr["up"].notna().all() and np.isclose(fr["realized_return"].iloc[-1], pl[n + 1] / pl[n] - 1.0)
            after = ledger.frame("prediction", key)[["hash", "p_up", "asof"]]
            assert after.equals(before)  # les prédictions d'origine ne sont jamais modifiées
            assert ledger.verify() == (True, None) and len(ledger.frame("prediction_outcome", key)) == 3


# ---------------------------------------------------------------------------
# Statistiques de suivi
# ---------------------------------------------------------------------------
def test_probability_metrics_and_auc_test():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.5).astype(float)
    informative = np.clip(0.5 + 0.25 * (2 * y - 1) + 0.1 * rng.standard_normal(2000), 0.02, 0.98)
    noise = np.clip(0.5 + 0.1 * rng.standard_normal(2000), 0.02, 0.98)
    good, bad = probability_metrics(informative, y, 0.5), probability_metrics(noise, y, 0.5)
    assert good["bss"] > 0.3 and good["auc"] > 0.9 and bad["bss"] < 0 and abs(bad["auc"] - 0.5) < 0.05
    assert sum(r["n"] for r in good["calibration"]) == 2000
    assert bootstrap_auc(informative, y, 300, 10, 0)["p_value"] < 0.01
    assert bootstrap_auc(noise, y, 300, 10, 0)["p_value"] > 0.05


def test_cusum_controls_false_alarms_and_detects_loss_of_skill():
    pol = MonitorPolicy(cusum_sims=500)
    rng = np.random.default_rng(1)
    ref = {"sample": list(rng.normal(-0.02, 0.1, 700))}  # en validation : le modèle faisait mieux que la référence (écart < 0)
    k = 0.5 * (0.5 * 0.02 / 0.1)
    h = calibrate_cusum((np.array(ref["sample"]) - (-0.02)) / 0.1, k, pol.cusum_horizon, pol.cusum_alpha, pol.cusum_sims, pol.mean_block, 0)
    assert h > 0
    # sous contrôle (mêmes conditions que la validation) : la fausse alerte sur 250 observations reste rare
    false = sum(cusum_check(rng.normal(-0.02, 0.1, 250), ref, pol)["alarm"] for _ in range(100))
    assert false <= 15, false  # niveau nominal 5 % ; marge pour l'erreur de simulation
    # le gain disparaît : l'écart de perte passe à +0,02 → l'alerte doit se déclencher
    hits = sum(cusum_check(rng.normal(0.02, 0.1, 450), ref, pol)["alarm"] for _ in range(40))
    assert hits >= 34, hits
    assert cusum_check(rng.normal(0, 0.1, 50), {"sample": [0.0] * 10}, pol)["available"] is False


def test_degradation_test_and_feature_drift():
    pol = MonitorPolicy()
    rng = np.random.default_rng(2)
    assert degradation_test(rng.normal(0.03, 0.1, 250), pol)["degraded"] is True  # perd nettement face à la référence
    assert degradation_test(rng.normal(-0.03, 0.1, 250), pol)["degraded"] is False

    def ar1(n, k, shift=0.0):
        x = np.zeros((n, k))
        for t in range(1, n):
            x[t] = 0.9 * x[t - 1] + rng.standard_normal(k) * np.sqrt(1 - 0.81)
        return x + shift

    cols = [f"f{i}" for i in range(6)]
    ref = {"columns": cols, "values": ar1(2000, 6)}
    calm = pd.DataFrame(ar1(250, 6), columns=cols)
    assert feature_drift(ref, calm, pol)["n_flagged"] == 0  # même processus : pas de dérive (dépendance temporelle prise en compte)
    moved = calm.copy()
    moved["f3"] += 2.0
    out = feature_drift(ref, moved, pol)
    assert out["flagged"] == ["f3"] and out["level"] == "partial"
    assert feature_drift(ref, calm.iloc[:10], pol)["available"] is False


# ---------------------------------------------------------------------------
# Cycle : promotion, rejet, conservation du champion
# ---------------------------------------------------------------------------
def test_cycle_promotes_real_effect_rejects_noise_and_respects_schedule():
    ds, _ = _dataset("STRONG", 0.5)
    null, _ = _dataset("NULL", 0.0)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        with ModelRegistry(Path(tmp) / "m") as reg:
            out = run_cycle(reg, ds, POLICY)
            assert out["decision"] == "promoted" and reg.champion(out["key"]) is not None
            assert run_cycle(reg, ds, POLICY)["decision"] == "not_due"  # pas de nouvelle donnée : pas de nouveau « regard » sur la même fenêtre
            ev = reg.events(out["key"])
            assert [e["event"] for e in ev if e["event"].startswith("cycle")] == ["cycle_started", "cycle_completed"]
            assert ev[0]["detail"]["config_hash"]  # le cycle est pré-enregistré avant tout résultat
            # un champion promu garde la validation qui l'a promu comme référence du suivi
            champ = reg.champion(out["key"])
            assert champ["validation_json"]["verdict"] == "VALIDÉ" and champ["validation_json"]["loss_diff"]["sample"]
        with ModelRegistry(Path(tmp) / "m2") as reg:
            out = run_cycle(reg, null, POLICY)
            assert out["decision"] == "no_champion" and reg.champion(out["key"]) is None
            assert all(r["stage"] == "rejected" for r in reg.versions(out["key"]))
        with ModelRegistry(Path(tmp) / "m2", readonly=True) as ro:
            try:
                run_cycle(ro, null, POLICY, force=True)
                raise AssertionError("cycle accepté sur un registre en lecture seule")
            except ValueError:
                pass


def test_champion_is_kept_when_the_effect_disappears_and_flagged_unconfirmed():
    """Effet fort jusqu'en juin 2020, puis plus rien : le champion de fin 2019 n'est jamais remplacé par un modèle qui
    ne passe pas la validation ; une fois l'effet disparu depuis 3 ans, il est conservé mais marqué non confirmé."""
    early, _ = _dataset("SHIFT", 0.5, end="2019-12-31", universe_end="2023-12-31", trend_end="2020-06-30")
    late, _ = _dataset("SHIFT", 0.5, end="2023-12-31", universe_end="2023-12-31", trend_end="2020-06-30")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, ModelRegistry(Path(tmp) / "m") as reg:
        first = run_cycle(reg, early, POLICY)
        if first["decision"] != "promoted":  # le tirage peut ne pas promouvoir : ce test exige un premier champion
            raise AssertionError(f"pas de champion initial ({first['decision']}) : changer de tirage pour ce test")
        champ0 = first["champion_after"]
        second = run_cycle(reg, late, POLICY)
        # trois ans et demi après la fin de l'effet : ni le champion ni les candidats ne passent la validation
        assert second["decision"] == "kept_unconfirmed", second["decision"]
        champ = reg.champion(first["key"])
        assert champ["version_id"] == champ0 and champ["confirmed"] is False  # jamais remplacé par un modèle non validé
        assert second["champion_revalidation"]["verdict"] == "NON VALIDÉ"
        assert all(v["stage"] == "rejected" for v in reg.versions(first["key"]) if v["version_id"] not in (champ0, first["champion_after"]) and v["version_no"] > 2)
        assert reg.get(champ0)["validation_json"]["verdict"] == "VALIDÉ"  # la validation de promotion reste la référence du suivi
        assert reg.get(champ0)["revalidation_json"]["verdict"] == "NON VALIDÉ"  # la re-validation est conservée à part


# ---------------------------------------------------------------------------
# Magasin de données incrémental
# ---------------------------------------------------------------------------
class _Revising(DataConnector):
    def __init__(self, inner, end):
        self.inner, self.end, self.revise = inner, end, False

    def fetch(self, symbol, start=None, end=None):
        df = self.inner.fetch(symbol, start, self.end)
        if self.revise:
            df = df.copy()
            df.loc[df.index == pd.Timestamp("2020-07-15", tz="UTC"), "close"] *= 1.05  # le fournisseur corrige une clôture déjà publiée
        return df


def test_data_store_is_incremental_detects_revisions_and_drops_incomplete_bars():
    u = SyntheticUniverse(seed=3, start="2018-01-01", end="2020-12-31")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        for market, sym in (("equity", "EQ_ETF"), ("futures", "FUT_INDEX"), ("crypto", "CRYPTO_BTC")):
            mk = get_market(market)
            conn = _Revising(SyntheticConnector(u), pd.Timestamp("2020-06-30", tz="UTC"))
            store = DataStore(Path(tmp) / market)
            r1 = store.update(conn, mk, sym, now=pd.Timestamp("2020-07-01", tz="UTC"))
            assert r1.first_load and r1.n_new == r1.n_total > 300
            raw1 = store.read_raw(mk.name, sym)
            conn.end = pd.Timestamp("2020-07-20", tz="UTC")
            r2 = store.update(conn, mk, sym, now=pd.Timestamp("2020-07-21", tz="UTC"))
            assert r2.n_new > 0 and r2.n_revised == 0 and r2.n_total == r1.n_total + r2.n_new
            raw2 = store.read_raw(mk.name, sym)
            assert raw2.iloc[: len(raw1)].equals(raw1)  # l'ajout ne touche pas à l'existant (l'index des futures a des dates répétées : on compare par position)
            fresh = DataStore(store.root).read_raw(mk.name, sym)  # relecture complète du CSV, sans cache : aller-retour fidèle
            pd.testing.assert_frame_equal(fresh.drop(columns=["expiry"], errors="ignore"), raw2.drop(columns=["expiry"], errors="ignore"), check_dtype=False)
            if market == "futures":
                assert (fresh["expiry"] == raw2["expiry"]).all() and "contract" in raw2.columns
                assert str(fresh["expiry"].dtype).startswith("datetime64")
            ds = store.dataset(mk, sym)  # normalisation + nettoyage + contrôle qualité du marché, inchangés
            assert ds.quality.ok and len(ds.bars) > 300

            # barres non terminées : écartées
            conn.end = pd.Timestamp("2020-07-24", tz="UTC")  # un vendredi : une barre existe sur tous les marchés
            r3 = store.update(conn, mk, sym, now=pd.Timestamp("2020-07-24 12:00", tz="UTC"))  # la séance du jour n'est pas terminée
            assert r3.n_incomplete_dropped >= 1 and pd.Timestamp(r3.last_date) < pd.Timestamp("2020-07-24", tz="UTC")

            # révision du passé par le fournisseur : trois politiques possibles
            conn.revise = True
            conn.end = pd.Timestamp("2020-07-28", tz="UTC")
            now = pd.Timestamp("2020-07-29", tz="UTC")
            day = pd.Timestamp("2020-07-15", tz="UTC")
            kept = store.read_raw(mk.name, sym)
            copy_root = Path(tmp) / f"{market}_copie"
            shutil.copytree(store.root, copy_root)
            try:
                store.update(conn, mk, sym, now=now, on_revision="raise")
                raise AssertionError("révision acceptée avec la politique raise")
            except DataRevisionError:
                pass
            assert store.read_raw(mk.name, sym).equals(kept)  # « raise » n'écrit rien

            r4 = store.update(conn, mk, sym, now=now, on_revision="flag")
            assert r4.n_revised >= 1 and r4.revised_dates and "2020-07-15" in r4.revised_dates
            still = store.read_raw(mk.name, sym)
            assert still["close"].iloc[: len(kept)].equals(kept["close"])  # « flag » : les données stockées restent celles d'origine

            accepted = DataStore(copy_root)
            accepted.update(conn, mk, sym, now=now, on_revision="accept")
            new_close = accepted.read_raw(mk.name, sym).loc[day, "close"]
            assert np.allclose(np.asarray(new_close, dtype=float), 1.05 * np.asarray(kept.loc[day, "close"], dtype=float))  # « accept » : le passé est remplacé
            assert len(store.vintages()) >= 4


# ---------------------------------------------------------------------------
# Isolation des environnements et laboratoire
# ---------------------------------------------------------------------------
def _imports(module_file: str) -> set:
    tree = ast.parse((Path(__file__).resolve().parents[1] / "mmlab" / module_file).read_text(encoding="utf-8"))
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            found.add((node.module or "").split(".")[0])
            found.update(a.name for a in node.names if not node.module)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module and node.module.startswith("mmlab"):
            found.add(node.module.split(".")[1] if "." in node.module else "")
    return found


def test_prediction_environment_cannot_import_training_or_research_code():
    forbidden = {"train", "retrain", "evaluate", "pipeline", "models", "paper", "service", "lab", "demo", "lifecycle_demo", "reporting"}
    assert not (_imports("predict.py") & forbidden), _imports("predict.py") & forbidden
    assert not (_imports("monitor.py") & forbidden), _imports("monitor.py") & forbidden
    # sens inverse autorisé : la validation évalue un modèle par le chemin de production (predict.score_frame)
    assert "predict" in _imports("evaluate.py")


def test_lab_runs_a_few_days_end_to_end_and_closes_every_connection():
    before = _open_sqlite_files()
    u = SyntheticUniverse(seed=7, start="2014-01-01", end="2020-03-31")
    conn = SyntheticConnector(u, {"STRONG": _spec(0.5)})

    class AsOf(DataConnector):
        def __init__(self, inner):
            self.inner, self.end = inner, None

        def fetch(self, symbol, start=None, end=None):
            return self.inner.fetch(symbol, start, self.end)

    feed = AsOf(conn)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        with QuantLab(Path(tmp) / "lab", feed, POLICY, MonitorPolicy(min_obs=5, cusum_sims=200)) as lab:
            feed.end = pd.Timestamp("2019-12-31", tz="UTC")
            lab.update_data("crypto", "STRONG", now=pd.Timestamp("2020-01-01", tz="UTC"))
            assert lab.build("crypto", "STRONG")["decision"] == "promoted"
            statuses = []
            for day in pd.date_range("2020-01-01", "2020-01-12", tz="UTC"):
                feed.end = day
                res = lab.daily("crypto", "STRONG", now=day + pd.Timedelta(days=1), monitor=(day.day % 4 == 0))
                statuses.append(res["prediction"]["status"])
            assert statuses.count("ok") == 12 and res["data"]["n_new"] >= 0
            key = lab.key("crypto", "STRONG")
            h = lab.monitor("crypto", "STRONG")
            assert h["n_predictions"] == 12 and h["reconciliation"]["pending"] == 2 and h["status"] in ("ok", "warning", "degraded", "insufficient_data")
            assert lab.ledger.verify() == (True, None) and lab.registry.verify() == []
            assert lab.engine.registry.readonly and not lab.registry.readonly  # deux poignées distinctes : prédiction en lecture seule
            assert lab.registry.champion(key)["confirmed"] is True
        with closing(sqlite3.connect(Path(tmp) / "lab" / "prediction" / "predictions.sqlite")) as con:
            assert con.execute("SELECT COUNT(*) FROM ledger WHERE kind='prediction'").fetchone()[0] == 12
    assert _open_sqlite_files() == before


def test_lifecycle_demo_tiny_runs_and_writes_report():
    from mmlab.lifecycle_demo import CONFIGS, run_lifecycle_demo

    CONFIGS["tiny"] = dict(build="2020-12-31", end="2021-02-28", shift="2021-01-15", monitor_every=21, n_boot=200, cusum_sims=100)
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            R = run_lifecycle_demo(tmp, mode="tiny", verbose=False)
            assert [a["symbol"] for a in R["assets"]] == ["CRYPTO_REGIME", "CRYPTO_NULL", "EQ_ETF"]
            for a in R["assets"]:
                assert a["integrity"]["ledger_chain_ok"] and a["integrity"]["artifacts_ok"]
                if a["n_predictions"] == 0:  # pas de champion : le système n'émet rien plutôt que de prédire quand même
                    assert set(a["prediction_status_counts"]) == {"no_champion"}
            assert R["tamper"]["artefact_altere_detecte"] is True
            assert json.loads((Path(tmp) / "cycle_resultats.json").read_text(encoding="utf-8"))["mode"] == "tiny"
            assert (Path(tmp) / "rapport_cycle.html").exists()
    finally:
        CONFIGS.pop("tiny", None)


def test_research_environment_has_its_own_storage_and_touches_no_model():
    from mmlab.pipeline import StudyConfig

    u = SyntheticUniverse(seed=5, start="2014-01-01", end="2020-12-31")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        with QuantLab(Path(tmp) / "lab", SyntheticConnector(u), POLICY) as lab:
            lab.update_data("equity", "EQ_ETF", now=pd.Timestamp("2021-01-02", tz="UTC"))
            table = lab.research([("equity", "EQ_ETF")], StudyConfig(name="t", candidates=("momentum",), n_boot=100, train_min=500))
            assert len(table) == 1 and "verdict" in table.columns
            assert (lab.research_dir / "experiences.sqlite").exists()
            assert lab.registry.keys() == [] and lab.ledger.frame().empty  # la recherche ne crée ni modèle ni prédiction
            assert {p.name for p in lab.root.iterdir()} == {"donnees", "recherche", "validation", "prediction"}


def test_no_champion_is_not_an_alert_and_alerts_are_rate_limited():
    """Sans champion, le suivi ne réclame pas de cycle (sinon chaque mois serait un nouveau regard sur la même fenêtre) ;
    avec une alerte, un cycle n'est lancé qu'après le délai minimal."""
    from mmlab.monitor import health_check
    from mmlab.retrain import cycle_due

    null, _ = _dataset("NULL", 0.0)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        with ModelRegistry(Path(tmp) / "m") as reg, PaperLedger(Path(tmp) / "p.sqlite") as ledger:
            out = run_cycle(reg, null, POLICY)
            assert out["decision"] == "no_champion"
            h = health_check(reg, ledger, null, out["key"])
            assert h["status"] == "no_champion" and h["should_retrain"] is False
            ppy = null.market.periods_per_year
            n = len(null.bars)  # le dernier cycle a eu lieu avec exactement ces barres
            assert cycle_due(reg, null, POLICY, h)[0] is False
            alert = {"should_retrain": True, "status": "warning"}
            assert cycle_due(reg, null, POLICY, alert)[0] is False  # aucune nouvelle barre : pas d'échéance même en alerte
            longer = null.__class__(**{**null.__dict__, "bars": pd.concat([null.bars, null.bars.iloc[-1:].set_axis([null.bars.index[-1] + pd.Timedelta(days=d) for d in [1]])])})
            assert cycle_due(reg, longer, POLICY, alert)[0] is False  # une barre de plus ne suffit pas
            gap = round(POLICY.min_gap_years * ppy)
            extra = pd.concat([null.bars.iloc[-1:].set_axis([null.bars.index[-1] + pd.Timedelta(days=d)]) for d in range(1, gap + 1)])
            later = null.__class__(**{**null.__dict__, "bars": pd.concat([null.bars, extra])})
            assert len(later.bars) == n + gap and cycle_due(reg, later, POLICY, alert)[0] is True  # alerte + délai minimal écoulé
            assert cycle_due(reg, later, POLICY, h)[0] is False  # sans alerte, seule l'échéance périodique (6 mois) compte
