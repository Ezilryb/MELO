"""Commandes 0.3.0 : importer et auditer des données réelles, mener une étude avec le protocole, simuler le protocole.

    python -m mmlab data-import --file BTC.csv --symbol BTC --market crypto --format binance_klines --source "export Binance (date)" --license "CGU du fournisseur" --store data_store
    python -m mmlab data-verify --store data_store --symbol BTC
    python -m mmlab data-audit  --store data_store --out audit
    python -m mmlab study       --store data_store --symbol BTC --horizon 1 --out etude
    python -m mmlab mc          --worlds null=1000,strong=150 --out sortie_mc
    python -m mmlab mc-report   --dir sortie_mc

Le logiciel ne télécharge RIEN : vous fournissez les fichiers, dans le respect des conditions d'utilisation du fournisseur.
"""
from __future__ import annotations

import json
import pathlib
import sys

COMMANDS = ("data-import", "data-verify", "data-audit", "study", "mc", "mc-report")


def add_commands(sub) -> None:
    from .real_data.formats import FORMATS

    p = sub.add_parser("data-import", help="importer UN fichier fournisseur : copie sous SHA-256, manifeste, audit")
    p.add_argument("--file", required=True)
    p.add_argument("--symbol", required=True)
    p.add_argument("--market", required=True, choices=["equity", "etf", "fx", "crypto", "futures"])
    p.add_argument("--format", required=True, choices=sorted(FORMATS))
    p.add_argument("--source", required=True, help="d'où vient le fichier (fournisseur, procédure d'export)")
    p.add_argument("--license", required=True, help="conditions d'utilisation à respecter (non vérifiées par le logiciel)")
    p.add_argument("--store", default="data_store")
    p.add_argument("--collected-at", default=None, help="date de collecte (ISO, UTC) ; défaut : maintenant")
    p.add_argument("--adjustment-note", default="")
    p.add_argument("--option", action="append", default=[], help="option de l'analyseur, CLE=VALEUR (ex. tz=America/New_York, adjust=pipeline)")
    p.add_argument("--synthetic", action="store_true", help="le fichier est FABRIQUÉ (test, démonstration) : l'audit le signale, il ne prouve rien sur les marchés")
    p = sub.add_parser("data-verify", help="vérifier un manifeste : fichier brut inchangé (SHA-256) et jeu de données reconstruit à l'identique")
    p.add_argument("--store", default="data_store")
    p.add_argument("--symbol", required=True)
    p = sub.add_parser("data-audit", help="rapport d'audit (data_audit.html / .json) pour les jeux de données du dépôt")
    p.add_argument("--store", default="data_store")
    p.add_argument("--symbols", default="", help="liste séparée par des virgules ; défaut : tous les manifestes")
    p.add_argument("--out", default="audit")
    p = sub.add_parser("study", help="protocole complet sur un jeu de données importé : apprentissage, test final verrouillé, décision, rapports")
    p.add_argument("--store", default="data_store")
    p.add_argument("--symbol", required=True)
    p.add_argument("--horizon", type=int, default=1)
    p.add_argument("--out", default="etude")
    p.add_argument("--final-bars", type=int, default=500, help="longueur du test final (barres) : à fixer AVANT de voir un résultat")
    p.add_argument("--fast", action="store_true", help="politique allégée (régression logistique et arbres seulement)")
    p.add_argument("--family-size", type=int, default=1, help="nombre d'hypothèses (actifs × horizons) testées ensemble : correction des tests multiples")
    p = sub.add_parser("mc", help="simulations de Monte-Carlo du protocole (reprise automatique)")
    p.add_argument("--worlds", default=None, help="plan : scénario=nombre,… (défaut : plan complet)")
    p.add_argument("--out", default="sortie_mc")
    p = sub.add_parser("mc-report", help="rapport HTML d'un dossier de simulation")
    p.add_argument("--dir", required=True)


def _opts(items: list[str]) -> dict:
    out = {}
    for it in items:
        k, _, v = it.partition("=")
        out[k] = True if v == "true" else False if v == "false" else (int(v) if v.lstrip("-").isdigit() else v)
    return out


def _manifest_path(store, symbol) -> pathlib.Path:
    return pathlib.Path(store) / "manifests" / f"{symbol}.json"


def run(args) -> int:
    from .real_data import audit_dataset, ingest, rebuild_dataset, verify_manifest, write_data_audit

    if args.cmd == "data-import":
        res = ingest(args.file, args.symbol, args.market, args.format, args.source, args.license, args.store, args.collected_at, args.adjustment_note, _opts(args.option),
                     synthetic=args.synthetic)
        m, ds = res["manifest"], res["dataset"]
        a = audit_dataset(ds, m)
        hp, _ = write_data_audit(pathlib.Path(args.store) / "audit" / args.symbol, [a])
        print(f"{args.symbol} : {m['dataset']['n_rows']} barres ({m['dataset']['start'][:10]} → {m['dataset']['end'][:10]}) · empreinte {m['dataset']['data_hash']}")
        print(f"qualité : {ds.quality.summary()} · verdict d'audit : {a['verdict']}")
        for x in a["blocking"]:
            print(f"  BLOQUANT : {x}")
        print(f"manifeste : {res['manifest_path']} · audit : {hp}")
        return 1 if a["verdict"] == "NON_UTILISABLE" else 0
    if args.cmd == "data-verify":
        v = verify_manifest(_manifest_path(args.store, args.symbol), args.store)
        print(json.dumps(v, ensure_ascii=False, indent=1))
        return 0 if v.get("ok") else 1
    if args.cmd == "data-audit":
        store = pathlib.Path(args.store)
        symbols = [s for s in args.symbols.split(",") if s] or sorted(p.stem for p in (store / "manifests").glob("*.json"))
        audits = []
        for s in symbols:
            m = json.loads(_manifest_path(store, s).read_text(encoding="utf-8"))
            audits.append(audit_dataset(rebuild_dataset(m, store), m))
        hp, jp = write_data_audit(args.out, audits)
        for a in audits:
            print(f"{a['symbol']:<12} {a['verdict']:<26} bloquants {len(a['blocking'])} · réserves {len(a['reserves'])}")
        print(f"rapport : {hp} · données : {jp}")
        return 1 if any(a["verdict"] == "NON_UTILISABLE" for a in audits) else 0
    if args.cmd == "study":
        from .labeling import PredictionContract
        from .protocol import ProtocolPolicy, run_protocol
        from .reports import training_report, validation_report
        from .validation import TrialLedger

        m = json.loads(_manifest_path(args.store, args.symbol).read_text(encoding="utf-8"))
        ds = rebuild_dataset(m, args.store)
        out = pathlib.Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        policy = ProtocolPolicy.fast(final_test_bars=args.final_bars) if args.fast else ProtocolPolicy(final_test_bars=args.final_bars)
        ledger = TrialLedger(out / "protocol_ledger.sqlite")  # PERSISTANT : essais et consultations du test final survivent d'une exécution à l'autre
        res = run_protocol(ds, PredictionContract(ds.market.name, args.symbol, horizon=args.horizon), policy, ledger, family_size=args.family_size)
        tp, _ = training_report(res, out)
        vp, vj = validation_report(res, out)
        print(f"{args.symbol} : {res.status} — {res.report.get('explanation', '')}")
        print(f"rapports : {tp} · {vp} · {vj} · journal des essais : {out / 'protocol_ledger.sqlite'}")
        return 0
    if args.cmd == "mc":
        from .montecarlo import main as mc_main

        argv = ["--out", args.out] + (["--worlds", args.worlds] if args.worlds else [])
        return mc_main(argv)
    if args.cmd == "mc-report":
        from .montecarlo import summarize_all
        from .reports import montecarlo_report

        s = summarize_all(args.dir)
        (pathlib.Path(args.dir) / "summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
        print(f"rapport : {montecarlo_report(s, args.dir)}")
        return 0
    return 2


def is_030(argv: list[str] | None) -> bool:
    return bool(argv if argv is not None else sys.argv[1:]) and (argv if argv is not None else sys.argv[1:])[0] in COMMANDS
