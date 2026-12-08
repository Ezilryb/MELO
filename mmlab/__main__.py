"""Ligne de commande de MMLab 0.4.0 (modèle commun par classe d'actifs).

DEPOT = dossier des données importées ; ESPACE = espace de travail (registre de modèles, journal des essais, rapports). Les chemins peuvent contenir %APPDATA% :
le programme le développe lui-même, même sous PowerShell.

  python -m mmlab campaign run --profile crypto4h --top 300     # campagne REPRENABLE : télécharge, entraîne, pause/reprise (même commande)
  python -m mmlab campaign status|pause --profile crypto4h
  python -m mmlab doctor                                          # vérifie le Python, les bibliothèques, le dossier de travail
  python -m mmlab data-import --file X.csv --symbol BTCUSDT --market crypto --format binance_klines --source "ma source" --license "ma licence" --store DEPOT
  python -m mmlab data-import-dir --dir DOSSIER_CSV --market fx --format yahoo --source "ma source" --license "ma licence" --store DEPOT   # un fichier CSV par paire
  python -m mmlab universe    --top 100 --store DEPOT            # les 100 marchés USDT les plus échangés de Binance (réseau requis)
  python -m mmlab data-audit  --store DEPOT --out AUDIT
  python -m mmlab study       --store DEPOT --market crypto --out ESPACE   # entraîne UN modèle sur tous les marchés du dépôt
  python -m mmlab predict     --store DEPOT --workspace ESPACE --symbol BTCUSDT
  python -m mmlab status      --workspace ESPACE --market crypto
  python -m mmlab demo        --signal 0.0 --assets 24           # démonstration sur marchés SYNTHÉTIQUES (aucun réseau)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile

from . import __version__


REQUIRED = (("numpy", "numpy"), ("pandas", "pandas"), ("scipy", "scipy"), ("sklearn", "scikit-learn"), ("joblib", "joblib"))


def check_dependencies() -> list[dict]:
    """État de chaque bibliothèque requise : [{module, package, ok, version}]. N'importe rien d'autre que ces bibliothèques."""
    import importlib

    out = []
    for mod, pkg in REQUIRED:
        try:
            m = importlib.import_module(mod)
            out.append({"module": mod, "package": pkg, "ok": True, "version": getattr(m, "__version__", "?")})
        except ImportError:
            out.append({"module": mod, "package": pkg, "ok": False, "version": None})
    return out


def dependency_help(states: list[dict]) -> str:
    """Message d'aide en français quand il manque quelque chose : QUEL Python, QUOI installer, COMMENT."""
    missing = [s["package"] for s in states if not s["ok"]]
    exe = sys.executable
    return (f"\nIl manque dans ce Python : {', '.join(missing)}.\n"
            f"Python utilisé : {exe} (version {sys.version.split()[0]})\n\n"
            "Installez-le dans CE Python :\n"
            f'    "{exe}" -m pip install {" ".join(missing)}\n'
            "ou, depuis le dossier BC, toutes les dépendances d'un coup :\n"
            f'    "{exe}" -m pip install -r requirements.txt\n\n'
            "Si l'application MMLab utilise un AUTRE Python (voir ses Réglages, ou la commande `py -0p`), lancez plutôt ces commandes avec celui-là.\n"
            "Pour tout vérifier : python -m mmlab doctor\n")


def _formats() -> list[str] | None:
    try:
        from .real_data.formats import FORMATS

        return sorted(FORMATS)
    except ImportError:  # pandas absent : --version et doctor doivent quand même répondre
        return None


def _opts(items: list[str]) -> dict:
    out = {}
    for it in items:
        k, _, v = it.partition("=")
        out[k] = True if v == "true" else False if v == "false" else (int(v) if v.lstrip("-").isdigit() else v)
    return out


def _manifest(store, symbol) -> pathlib.Path:
    return pathlib.Path(store) / "manifests" / f"{symbol}.json"


def _available(store) -> list[str]:
    return sorted(p.stem for p in (pathlib.Path(store) / "manifests").glob("*.json"))


def _unknown_symbol_message(store, symbol) -> str:
    have = _available(store)
    shown = ", ".join(have[:15]) + (f" … ({len(have)} au total)" if len(have) > 15 else "")
    return (f"Marché « {symbol} » absent du dépôt {store}. " + (f"Marchés disponibles : {shown}." if have else "Ce dépôt ne contient aucun marché : vérifiez le chemin donné à --store."))


def build_parser() -> argparse.ArgumentParser:
    FORMATS = _formats()
    p = argparse.ArgumentParser(prog="mmlab", description="MMLab : modèle commun par classe d'actifs — apprendre, valider, ne rien affirmer sans preuve")
    p.add_argument("--version", action="version", version=f"mmlab {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="vérifier l'environnement : quel Python, quelles bibliothèques, dossier de travail accessible en écriture")
    s = sub.add_parser("data-import", help="importer UN fichier fournisseur : copie sous SHA-256, manifeste, audit")
    s.add_argument("--file", required=True)
    s.add_argument("--symbol", required=True)
    s.add_argument("--market", required=True, choices=["equity", "etf", "fx", "crypto", "futures"])
    s.add_argument("--format", required=True, choices=FORMATS)
    s.add_argument("--source", required=True)
    s.add_argument("--license", required=True)
    s.add_argument("--store", default="data_store")
    s.add_argument("--collected-at", default=None)
    s.add_argument("--adjustment-note", default="")
    s.add_argument("--option", action="append", default=[])
    s.add_argument("--synthetic", action="store_true")
    s = sub.add_parser("data-import-dir", help="importer TOUS les fichiers d'un dossier (un fichier par marché ; le symbole est le nom du fichier)")
    s.add_argument("--dir", required=True)
    s.add_argument("--pattern", default="*.csv")
    s.add_argument("--market", required=True, choices=["equity", "etf", "fx", "crypto", "futures"])
    s.add_argument("--format", required=True, choices=FORMATS)
    s.add_argument("--source", required=True)
    s.add_argument("--license", required=True)
    s.add_argument("--store", default="data_store")
    s.add_argument("--option", action="append", default=[])
    s = sub.add_parser("data-verify", help="vérifier un manifeste : fichier brut inchangé et jeu de données reconstruit à l'identique")
    s.add_argument("--store", default="data_store")
    s.add_argument("--symbol", required=True)
    s = sub.add_parser("data-audit", help="rapport d'audit des jeux de données du dépôt")
    s.add_argument("--store", default="data_store")
    s.add_argument("--symbols", default="")
    s.add_argument("--out", default="audit")
    s = sub.add_parser("universe", help="télécharger et importer les N marchés USDT les plus échangés de Binance (réseau requis)")
    s.add_argument("--store", default="data_store")
    s.add_argument("--top", type=int, default=100)
    s.add_argument("--symbols", default="", help="liste explicite séparée par des virgules (remplace le classement par volume)")
    s.add_argument("--min-bars", type=int, default=None, help="barres minimales par marché (défaut : 160 en quotidien, 300 en 4 h)")
    s.add_argument("--interval", default="1d", help="durée de barre : 1d ou 4h")
    s.add_argument("--quotes", default="USDT")
    s.add_argument("--no-dedupe", action="store_true")
    s = sub.add_parser("campaign", help="campagne d'entraînement REPRENABLE sur de nombreux marchés (pause, extinction, reprise)")
    cs = s.add_subparsers(dest="action", required=True)
    r = cs.add_parser("run", help="lancer la campagne, ou la REPRENDRE si elle existe déjà (même commande)")
    r.add_argument("--profile", required=True, help="crypto (quotidien), crypto4h (bougies de 4 heures), ou un nom libre avec --market")
    r.add_argument("--market", default=None, choices=["crypto", "crypto4h", "fx", "etf", "equity", "futures"])
    r.add_argument("--interval", default=None, help="1d ou 4h (défaut : selon le profil)")
    r.add_argument("--source", default="binance", choices=["binance", "folder"], help="binance : classement par volume ; folder : dossier de fichiers CSV")
    r.add_argument("--top", type=int, default=None, help="nombre de marchés (défaut 100) ; plus grand que lors du lancement initial : l'univers est ÉTENDU")
    r.add_argument("--quotes", default="USDT", help="monnaies de cotation, séparées par des virgules, par ordre de priorité")
    r.add_argument("--no-dedupe", action="store_true", help="garder une même crypto cotée en plusieurs monnaies (déconseillé : séries quasi identiques)")
    r.add_argument("--symbols", default="", help="liste explicite de marchés (remplace le classement)")
    r.add_argument("--folder", default="", help="source folder : dossier des fichiers CSV (un fichier par marché)")
    r.add_argument("--format", default="yahoo", help="source folder : format des fichiers (yahoo, stooq, fx_bidask, generic…)")
    r.add_argument("--pattern", default="*.csv")
    r.add_argument("--min-bars", type=int, default=None, help="barres minimales par marché (défaut : 160 en quotidien, 300 en 4 h)")
    r.add_argument("--train-every", type=int, default=100, help="séance intermédiaire tous les N marchés importés (0 : aucune)")
    r.add_argument("--final-bars", type=int, default=500, help="test final en JOURS (6 barres par jour en 4 h)")
    r.add_argument("--horizon", type=int, default=1)
    r.add_argument("--no-final", action="store_true", help="ne pas lancer la séance finale")
    r.add_argument("--fast-final", action="store_true", help="séance finale allégée")
    r.add_argument("--fresh-hours", type=float, default=None, help="un marché est « à jour » si sa dernière barre a moins de ces heures")
    r.add_argument("--refresh", action="store_true", help="remettre à jour les marchés dont les données sont trop anciennes")
    r.add_argument("--retry-failed", action="store_true", help="réessayer les marchés en échec")
    r.add_argument("--force", action="store_true", help="ignorer un verrou de campagne abandonné")
    r.add_argument("--home", default="", help="dossier des données de l'interface (défaut : %%APPDATA%%\\MMLabUI)")
    for name, hlp in (("status", "où en est la campagne"), ("pause", "demander une pause depuis un autre terminal"), ("reset", "effacer l'état de la campagne (les données et les modèles sont conservés)")):
        q = cs.add_parser(name, help=hlp)
        q.add_argument("--profile", required=True)
        q.add_argument("--home", default="")
        if name == "reset":
            q.add_argument("--yes", action="store_true", help="confirmer l'effacement")
    s = sub.add_parser("study", help="entraîner le modèle commun sur TOUS les marchés du dépôt pour la classe d'actifs, puis valider")
    s.add_argument("--store", default="data_store")
    s.add_argument("--market", default="crypto", choices=["crypto", "fx", "etf", "equity", "futures"])
    s.add_argument("--symbol", default="", help="marché mis en avant dans les rapports (défaut : le premier du dépôt)")
    s.add_argument("--horizon", type=int, default=1)
    s.add_argument("--final-bars", type=int, default=500, help="longueur du test final (dates communes) : à fixer AVANT de voir un résultat")
    s.add_argument("--fast", action="store_true", help="protocole allégé (moins de plis et de rounds)")
    s.add_argument("--out", default="espace_de_travail", help="espace de travail : registre de modèles, journal des essais, rapports")
    s = sub.add_parser("predict", help="prédiction du modèle courant pour un marché, enregistrée dans le registre chaîné")
    s.add_argument("--profile", default="", help="profil (crypto, crypto4h…) : retrouve seul le dépôt de données et l'espace de travail")
    s.add_argument("--home", default="")
    s.add_argument("--refresh", action="store_true", help="avec --profile (Binance) : télécharge d'abord les dernières bougies de CE marché")
    s.add_argument("--store", default="data_store")
    s.add_argument("--workspace", default="espace_de_travail")
    s.add_argument("--market", default="crypto")
    s.add_argument("--symbol", required=True)
    s.add_argument("--horizon", type=int, default=1)
    s = sub.add_parser("status", help="état du modèle d'une classe d'actifs : versions, modèle en place, courbe d'apprentissage entre séances")
    s.add_argument("--profile", default="", help="profil (crypto, crypto4h…) : retrouve seul l'espace de travail et le marché")
    s.add_argument("--home", default="")
    s.add_argument("--workspace", default="espace_de_travail")
    s.add_argument("--market", default="crypto")
    s.add_argument("--horizon", type=int, default=1)
    s = sub.add_parser("demo", help="démonstration complète sur marchés SYNTHÉTIQUES (aucun réseau, ne prouve rien sur les marchés réels)")
    s.add_argument("--assets", type=int, default=24)
    s.add_argument("--signal", type=float, default=0.0, help="avantage de direction planté : 0 = aucun (contrôle négatif), 0,6 = fort (contrôle positif)")
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--out", default="sortie_demo")
    s.add_argument("--full", action="store_true", help="protocole complet (par défaut : allégé)")
    return p


def expand_path(s: str) -> str:
    """Développe `%APPDATA%` (style cmd.exe), `$VAR` et `~` DANS le programme : PowerShell ne développe pas `%APPDATA%`, il le passerait tel quel."""
    import os
    import re

    def rep(m):
        v = os.environ.get(m.group(1)) or os.environ.get(m.group(1).upper())
        return v if v is not None else m.group(0)

    s = re.sub(r"%([A-Za-z_][A-Za-z0-9_]*)%", rep, s)
    return os.path.expanduser(os.path.expandvars(s))


def _expand_args(args) -> str | None:
    """Développe les variables d'environnement des options de chemin ; retourne un message d'erreur si une variable est inconnue."""
    for name in ("store", "out", "workspace", "dir", "file", "funding_file", "home", "folder"):
        v = getattr(args, name, None)
        if isinstance(v, str) and v:
            v2 = expand_path(v)
            if "%" in v2 and v2.count("%") >= 2:
                return f"Variable d'environnement inconnue dans le chemin de --{name.replace('_', '-')} : {v}"
            setattr(args, name, v2)
    return None


def _doctor() -> int:
    import platform
    import tempfile

    print(f"MMLab {__version__}")
    print(f"Python  : {sys.executable}\n          version {sys.version.split()[0]} · {platform.system()} {platform.release()}")
    states = check_dependencies()
    for s in states:
        print(f"  {'OK ' if s['ok'] else 'MANQUE'}  {s['package']:<13} {s['version'] or ''}")
    try:
        with tempfile.TemporaryDirectory(prefix="mmlab_doctor_", dir=str(pathlib.Path.cwd())):
            pass
        print(f"Dossier courant accessible en écriture : oui ({pathlib.Path.cwd()})")
    except OSError:
        print(f"Dossier courant accessible en écriture : NON ({pathlib.Path.cwd()}) — utilisez --out vers un dossier de votre profil, par exemple %USERPROFILE%\\MMLab")
    if all(s["ok"] for s in states):
        print("\nTout est prêt. Essai rapide : python -m mmlab demo --signal 0.0 --assets 24")
        return 0
    print(dependency_help(states))
    return 3


def main(argv=None) -> int:  # noqa: C901
    args = build_parser().parse_args(argv)
    if args.cmd == "doctor":
        return _doctor()
    states = check_dependencies()
    if not all(s["ok"] for s in states):
        print(dependency_help(states), file=sys.stderr)
        return 3
    problem = _expand_args(args)
    if problem:
        print(problem, file=sys.stderr)
        return 1
    if args.cmd in ("predict", "status") and getattr(args, "profile", ""):
        from .campaign import PROFILE_DEFAULTS, profile_dirs

        d = profile_dirs(args.profile, args.home or None)
        args.workspace = str(d["workspace"])
        if args.cmd == "predict":
            args.store = str(d["store"])
        from .campaign import Campaign

        st = Campaign.read_state(d["campaign"])
        if st is not None:  # le marché est celui de la campagne (crypto, crypto4h, fx…)
            args.market = st["config"]["market"]
        elif args.profile in PROFILE_DEFAULTS:
            args.market = PROFILE_DEFAULTS[args.profile][0]
    try:
        return _dispatch(args)
    except PermissionError as exc:
        print(f"\nAccès refusé : {exc}\nChoisissez un dossier de sortie dans votre profil (option --out ou --store), par exemple : --out \"%USERPROFILE%\\MMLab\\sortie\".", file=sys.stderr)
        return 1


def _dispatch(args) -> int:  # noqa: C901
    from .real_data import audit_dataset, ingest, rebuild_dataset, verify_manifest, write_data_audit

    if args.cmd == "data-import":
        res = ingest(args.file, args.symbol, args.market, args.format, args.source, args.license, args.store, args.collected_at, args.adjustment_note, _opts(args.option), synthetic=args.synthetic)
        m, ds = res["manifest"], res["dataset"]
        a = audit_dataset(ds, m)
        hp, _ = write_data_audit(pathlib.Path(args.store) / "audit" / args.symbol, [a])
        print(f"{args.symbol} : {m['dataset']['n_rows']} barres ({m['dataset']['start'][:10]} → {m['dataset']['end'][:10]}) · empreinte {m['dataset']['data_hash']}")
        print(f"qualité : {ds.quality.summary()} · verdict d'audit : {a['verdict']}")
        for x in a["blocking"]:
            print(f"  BLOQUANT : {x}")
        print(f"manifeste : {res['manifest_path']} · audit : {hp}")
        return 1 if a["verdict"] == "NON_UTILISABLE" else 0
    if args.cmd == "data-import-dir":
        files = sorted(pathlib.Path(args.dir).glob(args.pattern))
        if not files:
            print(f"Aucun fichier « {args.pattern} » dans {args.dir}.", file=sys.stderr)
            return 1
        bad = 0
        for f in files:
            sym = f.stem.upper().replace(" ", "")
            try:
                res = ingest(f, sym, args.market, args.format, args.source, args.license, args.store, None, "", _opts(args.option))
                a = audit_dataset(res["dataset"], res["manifest"])
                write_data_audit(pathlib.Path(args.store) / "audit" / sym, [a])
                print(f"{sym:<14} {res['manifest']['dataset']['n_rows']:>6} barres · {a['verdict']}")
                bad += a["verdict"] == "NON_UTILISABLE"
            except Exception as exc:  # noqa: BLE001  (un fichier défectueux n'arrête pas les autres)
                bad += 1
                print(f"{sym:<14} ÉCHEC : {type(exc).__name__} : {exc}")
        print(f"\n{len(files) - bad} marché(s) importé(s) sur {len(files)} dans {args.store}")
        return 1 if bad else 0
    if args.cmd == "data-verify":
        if not _manifest(args.store, args.symbol).exists():
            print(_unknown_symbol_message(args.store, args.symbol), file=sys.stderr)
            return 1
        v = verify_manifest(_manifest(args.store, args.symbol), args.store)
        print(json.dumps(v, ensure_ascii=False, indent=1, default=str))
        return 0 if v.get("ok", True) else 1
    if args.cmd == "data-audit":
        store = pathlib.Path(args.store)
        symbols = [s for s in args.symbols.split(",") if s] or _available(store)
        if not symbols:
            print(f"Aucun marché dans le dépôt {store} : vérifiez le chemin donné à --store.", file=sys.stderr)
            return 1
        unknown = [s for s in symbols if not _manifest(store, s).exists()]
        if unknown:
            print(_unknown_symbol_message(store, unknown[0]), file=sys.stderr)
            return 1
        audits = []
        for s in symbols:
            m = json.loads(_manifest(store, s).read_text(encoding="utf-8"))
            audits.append(audit_dataset(rebuild_dataset(m, store), m))
        hp, jp = write_data_audit(args.out, audits)
        for a in audits:
            print(f"{a['symbol']:<14} {a['verdict']:<26} bloquants {len(a['blocking'])} · réserves {len(a['reserves'])}")
        print(f"rapport : {hp} · données : {jp}")
        return 1 if any(a["verdict"] == "NON_UTILISABLE" for a in audits) else 0
    if args.cmd == "universe":
        from .universe import UniverseError, build_universe

        interval = args.interval
        min_bars = args.min_bars
        if min_bars is None:
            from .markets import get_market
            from .protocol import ProtocolPolicy, min_bars_for
            from .universe import MARKET_FOR_INTERVAL

            min_bars = min_bars_for(get_market(MARKET_FOR_INTERVAL.get(interval, "crypto")), ProtocolPolicy())
        try:
            rep = build_universe(args.store, args.top, [s for s in args.symbols.split(",") if s] or None, min_bars=min_bars, progress=print, interval=interval,
                                 quotes=tuple(q for q in args.quotes.split(",") if q), dedupe_base=not args.no_dedupe, refresh_days=(0.5 if interval == "4h" else 2.0))
        except UniverseError as exc:
            print(f"ÉCHEC : {exc}", file=sys.stderr)
            return 1
        print(f"\nimportés : {len(rep['imported'])} · déjà à jour : {len(rep['fresh'])} · trop courts : {len(rep['too_short'])} · échecs : {len(rep['failed'])}")
        for f in rep["failed"]:
            print(f"  ÉCHEC {f['symbol']} : {f['error']}")
        print(f"rapport : {pathlib.Path(args.store) / 'universe_report.json'}\nRappel : {rep['survivorship_note']}.")
        return 0
    if args.cmd == "campaign":
        return _campaign(args)
    if args.cmd == "study":
        return _study(args)
    if args.cmd == "predict":
        return _predict(args)
    if args.cmd == "status":
        return _status(args)
    if args.cmd == "demo":
        return _demo(args)
    return 2


def _campaign(args) -> int:
    from .campaign import Campaign, CampaignConfig, CampaignError, describe, profile_dirs

    home = args.home or None
    cdir = profile_dirs(args.profile, home)["campaign"]
    if args.action == "status":
        print(describe(cdir))
        return 0
    if args.action == "pause":
        running = Campaign.request_pause(cdir)
        print("Pause demandée : la campagne s'arrêtera proprement à la fin de l'étape en cours." if running else
              "Aucune campagne en cours (rien n'a été interrompu). Pour reprendre une campagne arrêtée : python -m mmlab campaign run --profile " + args.profile)
        return 0
    if args.action == "reset":
        if not args.yes:
            print("Cela efface l'ÉTAT de la campagne (liste des marchés, historique des séances). Les données téléchargées et les modèles entraînés sont conservés. Ajoutez --yes pour confirmer.", file=sys.stderr)
            return 1
        for name in ("state.json", "state.json.bak", "state.json.tmp", "PAUSE"):
            (cdir / name).unlink(missing_ok=True)
        print(f"État de la campagne « {args.profile} » effacé.")
        return 0
    kw = dict(source=args.source, top=args.top or 100, quotes=[q for q in args.quotes.split(",") if q], dedupe_base=not args.no_dedupe, symbols=[s for s in args.symbols.split(",") if s],
              folder=args.folder, folder_format=args.format, pattern=args.pattern, min_bars=args.min_bars, train_every=args.train_every, final_bars=args.final_bars, horizon=args.horizon,
              final_session="never" if args.no_final else "auto", fast_final=args.fast_final, fresh_hours=args.fresh_hours)
    if args.market:
        kw["market"] = args.market
    if args.interval:
        kw["interval"] = args.interval
    try:
        cfg = CampaignConfig.for_profile(args.profile, **kw)
        camp = Campaign.open_or_create(cfg, home)
        summary = camp.run(force=args.force, refresh=args.refresh, retry_failed=args.retry_failed, extend_top=args.top)
    except CampaignError as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 1
    c = summary
    print(f"\n{'EN PAUSE' if c['paused'] else 'TERMINÉE' if c['done'] else c['phase'].upper()} — {c['imported']} marchés importés, {c['pending']} en attente, {c['failed']} en échec, {c['too_short']} trop courts.")
    if c["last_session"]:
        s = c["last_session"]
        print(f"Dernière séance ({s['kind']}) : {s['status']} — {s['explanation']}")
        print(f"Rapports : {camp.dirs['workspace'] / 'studies' / s['focus']}")
    if c["paused"]:
        print("Pour reprendre : relancez la même commande.")
    return 0


def _study(args) -> int:
    from .cycle_v3 import open_workspace, run_cycle_v3
    from .labeling import PredictionContract
    from .panel import list_manifests
    from .protocol import ProtocolPolicy
    from .real_data import rebuild_dataset
    from .reports import training_report, validation_report

    entries = list_manifests(args.store, args.market)
    if not entries:
        print(f"Aucun marché « {args.market} » dans le dépôt {args.store}.", file=sys.stderr)
        return 1
    symbols = [e["manifest"]["symbol"] for e in entries]
    focus = args.symbol or symbols[0]
    if focus not in symbols:
        print(f"{focus} absent du dépôt. Marchés disponibles : {', '.join(symbols[:20])}{' …' if len(symbols) > 20 else ''}", file=sys.stderr)
        return 1
    ds = rebuild_dataset(_manifest(args.store, focus), args.store)
    policy = ProtocolPolicy.fast(final_test_bars=args.final_bars) if args.fast else ProtocolPolicy(final_test_bars=args.final_bars)
    ws = pathlib.Path(args.out)
    reg, led = open_workspace(ws, pace=0.0)
    try:
        out = run_cycle_v3(reg, ds, PredictionContract(ds.market.name, focus, horizon=args.horizon), policy, led, progress=lambda m: None if m.startswith("Chargement") else print(f"· {m}"))
    finally:
        reg.close()
        led.close()
    sdir = ws / "studies" / focus
    tp, _ = training_report(out["result"], sdir)
    vp, vj = validation_report(out["result"], sdir)
    print(f"\n{out['status']} — {out['explanation']}")
    for r in out["reasons"]:
        print(f"  · {r}")
    print(f"\nrapports : {tp}\n           {vp}\nespace de travail : {ws}")
    return 0


def datetime_str(ms) -> str:
    from datetime import datetime, timezone

    return datetime.fromtimestamp(int(ms) / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _predict(args) -> int:
    from .feature_engineering import model_key
    from .labeling import PredictionContract
    from .model_registry import ModelRegistry
    from .predict import PredictionEngine
    from .real_data import rebuild_dataset
    from .registry import PaperLedger

    ws = pathlib.Path(args.workspace)
    if not (ws / "registry" / "registry.sqlite").exists():
        print(f"Aucun modèle entraîné dans {ws} : aucune prédiction possible. Lancez d'abord `python -m mmlab study …` (ou entraînez dans l'application).", file=sys.stderr)
        return 1
    if getattr(args, "refresh", False):
        from . import universe as U
        from .universe import MARKET_FOR_INTERVAL, UniverseError, import_klines

        interval = next((i for i, mk in MARKET_FOR_INTERVAL.items() if mk == args.market), None)
        if interval is None:
            print(f"--refresh n'existe que pour les marchés crypto Binance (marché demandé : {args.market}).", file=sys.stderr)
            return 1
        try:
            rows = U.fetch_klines(args.symbol.upper(), interval, http_get=U._http_get)
            print(f"{args.symbol} : {len(rows)} bougies de {interval} à jour, dernière : {datetime_str(rows[-1][0])}")
            import_klines(args.store, args.symbol.upper(), rows, interval, args.market)
        except UniverseError as exc:
            print(f"Mise à jour impossible : {exc}", file=sys.stderr)
            return 1
    if not _manifest(args.store, args.symbol).exists():
        print(_unknown_symbol_message(args.store, args.symbol), file=sys.stderr)
        return 1
    ds = rebuild_dataset(_manifest(args.store, args.symbol), args.store)
    key = model_key(ds.market.name, args.symbol, PredictionContract(ds.market.name, args.symbol, horizon=args.horizon).label_spec())
    reg, led = ModelRegistry(ws / "registry", readonly=True), PaperLedger(ws / "paper.sqlite")
    try:
        pred = PredictionEngine(reg, led).predict(ds, key)
    finally:
        reg.close()
        led.close()
    print(json.dumps(pred, ensure_ascii=False, indent=1, default=str))
    return 0 if pred.get("status") in ("ok", "already_recorded") else 1


def _status(args) -> int:
    from .feature_engineering import model_key
    from .labeling import LabelSpec
    from .model_registry import ModelRegistry

    ws = pathlib.Path(args.workspace)
    key = model_key(args.market, "", LabelSpec(horizon=args.horizon))
    if not (ws / "registry" / "registry.sqlite").exists():
        print(f"Aucun modèle entraîné dans {ws} : le registre n'existe pas encore. Lancez d'abord `python -m mmlab study …` (ou entraînez dans l'application).")
        return 0
    reg = ModelRegistry(ws / "registry", readonly=True)
    try:
        champ = reg.champion(key)
        print(f"famille : {key}")
        print("modèle en place :", f"{champ['version_id']} · confirmé : {'oui' if champ['confirmed'] else 'non'}" if champ else "aucun")
        for v in reg.versions(key):
            print(f"  {v['version_id']:<28} {v.get('stage', '')}")
    finally:
        reg.close()
    hist = ws / "sessions" / f"{key}__history.json"
    if hist.exists():
        print("\nApprentissage d'une séance à l'autre :")
        for h in json.loads(hist.read_text(encoding="utf-8")):
            f = lambda x, d=3: "—" if x is None else f"{x:.{d}f}"  # noqa: E731
            print(f"  {h['ts'][:16]} · {h['n_assets']:>3} marchés · {h['n_rows']:>8} obs · volatilité R² {f(h.get('vol_r2'), 2)} · direction AUC hors pli {f(h.get('dir_oos_auc'))} · {h['status']}")
    return 0


def _demo(args) -> int:
    import os

    from .cycle_v3 import open_workspace, run_cycle_v3
    from .labeling import PredictionContract
    from .protocol import ProtocolPolicy
    from .real_data import ingest, rebuild_dataset
    from .reports import training_report, validation_report
    from .synthetic import make_universe

    import shutil

    out = pathlib.Path(args.out)
    marker = out / ".mmlab_demo"
    # Chaque démonstration est une expérience INDÉPENDANTE : on repart d'un dossier propre. Sinon le registre des essais (qui compte les essais de la
    # même famille d'une séance à l'autre, c'est son rôle) additionnerait ceux d'un autre univers fabriqué et fausserait le Sharpe déflaté.
    if (out / "espace").exists() or (out / "depot_synthetique").exists():
        if not marker.exists():
            print(f"{out} existe déjà et n'a pas été créé par la démonstration : choisissez un autre --out (rien n'a été effacé).", file=sys.stderr)
            return 1
        shutil.rmtree(out / "espace", ignore_errors=True)
        shutil.rmtree(out / "depot_synthetique", ignore_errors=True)
        print(f"(dossier de démonstration {out} réinitialisé : chaque démonstration est indépendante)\n")
    out.mkdir(parents=True, exist_ok=True)
    marker.write_text("créé par `python -m mmlab demo` : ce dossier peut être réinitialisé par la démonstration\n", encoding="utf-8")
    store = out / "depot_synthetique"
    with tempfile.TemporaryDirectory() as tmp:
        files = make_universe(pathlib.Path(tmp) / "dl", args.assets, signal=args.signal, seed=args.seed, min_bars=700, max_bars=1500)
        for sym, f in files:
            ingest(f, sym, "crypto", "binance_klines", "synthétique (mmlab.synthetic)", "aucune : données fabriquées", store, synthetic=True)
    focus = files[0][0]
    ds = rebuild_dataset(_manifest(store, focus), store)
    policy = ProtocolPolicy(final_test_bars=400) if args.full else ProtocolPolicy.fast(final_test_bars=400)
    os.environ.setdefault("MMLAB_LEDGER_PACE", "0")
    reg, led = open_workspace(out / "espace", pace=0.0)
    try:
        res = run_cycle_v3(reg, ds, PredictionContract("crypto", focus), policy, led)
    finally:
        reg.close()
        led.close()
    sdir = out / "espace" / "studies" / focus
    tp, _ = training_report(res["result"], sdir)
    vp, _ = validation_report(res["result"], sdir)
    print(f"MARCHÉS SYNTHÉTIQUES ({args.assets}), avantage planté = {args.signal} — ne prouve rien sur les marchés réels.\n")
    print(f"{res['status']} — {res['explanation']}\n\nrapports : {tp}\n           {vp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
