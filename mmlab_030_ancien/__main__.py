"""Ligne de commande : `demo`, `lifecycle` (0.2.0) ; `data-import`, `data-verify`, `data-audit`, `study`, `mc`, `mc-report` (0.3.0, voir `cli030`)."""
from __future__ import annotations

import argparse

import mmlab


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="mmlab", description="Moteur de recherche quantitatif multi-marchés (Phase 8)")
    parser.add_argument("--version", action="version", version=f"mmlab {mmlab.__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="étude complète sur données synthétiques + rapport HTML")
    d.add_argument("--out", default="sortie_demo", help="dossier de sortie")
    d.add_argument("--fast", action="store_true", help="version réduite (tests rapides)")
    d.add_argument("--seed", type=int, default=7)
    c = sub.add_parser("lifecycle", help="cycle de vie complet des modèles en temps simulé (entraînement, validation, prédiction, suivi, réentraînement)")
    c.add_argument("--out", default="sortie_cycle", help="dossier de sortie")
    c.add_argument("--fast", action="store_true", help="version réduite (environ 2 minutes au lieu d'environ 5)")
    c.add_argument("--seed", type=int, default=7)
    c.add_argument("--keep-workspace", action="store_true", help="conserver l'espace de travail (registre de modèles, prédictions) dans le dossier de sortie")
    from . import cli030

    cli030.add_commands(sub)
    args = parser.parse_args(argv)
    if args.cmd in cli030.COMMANDS:
        return cli030.run(args)
    if args.cmd == "lifecycle":
        from .lifecycle_demo import run_lifecycle_demo

        R = run_lifecycle_demo(args.out, mode="fast" if args.fast else "full", seed=args.seed, keep_workspace=args.keep_workspace)
        for a in R["assets"]:
            n_prom = sum(c["decision"] == "promoted" for c in a["cycles"])
            print(f"{a['symbol']:<14} {a['n_predictions']:>5} prédictions · {n_prom} promotion(s) · {len(a['cycles'])} cycle(s) · statut final : {a['final_health']['status']}")
        print(f"Altération détectée — artefact : {R['tamper'].get('artefact_altere_detecte')} · prédiction : {R['tamper'].get('prediction_modifiee_detectee')}")
        print(f"Rapport : {args.out}/rapport_cycle.html · données : {args.out}/cycle_resultats.json · {R['seconds']:.0f} s")
        return 0
    if args.cmd == "demo":
        from .demo import run_demo

        R = run_demo(args.out, fast=args.fast, seed=args.seed)
        h = R["headline"]
        print(f"\nContrôles négatifs : {h['neg_false_positive']}/{h['neg_total']} faux positifs · "
              f"contrôle positif : {h['pos_detected']}/{h['pos_total']} stratégies déclarées gagnantes · "
              f"{R['n_trials']} essais enregistrés · {R['elapsed_s']:.0f} s")
        print(f"Rapport : {args.out}/rapport_demo.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
