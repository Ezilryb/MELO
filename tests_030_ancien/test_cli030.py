"""Le flux complet par la ligne de commande : importer → vérifier → auditer → étudier (fichiers SYNTHÉTIQUES)."""
import json
import pathlib
import tempfile

from test_real_data import _raw, write_binance
from mmlab.__main__ import main


def test_cli_import_verify_audit_and_study_end_to_end(capsys=None):
    d = pathlib.Path(tempfile.mkdtemp(prefix="mmlab_cli_"))
    write_binance(d / "FIXTURE_SYNTHETIC_btc.csv", _raw("CRYPTO_TREND_CTRL", "2012-01-02", "2021-12-31"))
    store, out = d / "store", d / "etude"
    rc = main(["data-import", "--file", str(d / "FIXTURE_SYNTHETIC_btc.csv"), "--symbol", "FIXTURE_BTC", "--market", "crypto", "--format", "binance_klines",
               "--source", "export de test synthétique", "--license", "aucune restriction (synthétique)", "--store", str(store)])
    assert rc == 0 and (store / "manifests" / "FIXTURE_BTC.json").exists() and (store / "audit" / "FIXTURE_BTC" / "data_audit.html").exists()
    assert main(["data-verify", "--store", str(store), "--symbol", "FIXTURE_BTC"]) == 0
    assert main(["data-audit", "--store", str(store), "--out", str(d / "audit")]) == 0 and (d / "audit" / "data_audit.json").exists()
    assert main(["study", "--store", str(store), "--symbol", "FIXTURE_BTC", "--out", str(out), "--fast"]) == 0
    for f in ("training_report.html", "validation_report.html", "validation_summary.json", "protocol_ledger.sqlite"):
        assert (out / f).exists(), f
    first = json.loads((out / "validation_summary.json").read_text(encoding="utf-8"))
    assert first["status"] in ("INSUFFICIENT_EVIDENCE", "NO_CHAMPION", "PROMOTE", "KEEP_CHAMPION")
    # le fichier brut est altéré : la vérification échoue et le code de sortie le dit
    stored = next((store / "raw" / "FIXTURE_BTC").glob("*.csv"))
    with open(stored, "a", encoding="utf-8") as fh:
        fh.write("0,0,0,0,0,0,0,0,0,0,0,0\n")
    assert main(["data-verify", "--store", str(store), "--symbol", "FIXTURE_BTC"]) == 1


def test_cli_refuses_a_file_without_documented_provenance_arguments():
    try:
        main(["data-import", "--file", "x.csv", "--symbol", "S", "--market", "crypto", "--format", "generic"])
        raise AssertionError("importation sans source ni licence acceptée")
    except SystemExit as exc:
        assert exc.code == 2  # argparse : --source et --license sont OBLIGATOIRES
