"""Connecteurs de données RÉELLES : importation traçable, disponibilité horodatée (point-in-time), audit de qualité.

Ce paquet ne télécharge rien : il transforme des fichiers que VOUS avez obtenus auprès d'un fournisseur (dont vous respectez les
conditions d'utilisation) en jeux de données documentés et reproductibles. Chaque fichier brut est conservé sous son empreinte
SHA-256 ; un manifeste JSON décrit la source, la licence, la date de collecte, le format, les règles de nettoyage appliquées et
l'empreinte du jeu de données obtenu. `verify_manifest` reconstruit le jeu de données à partir des fichiers bruts et vérifie
qu'il est identique.

Aucune donnée de marché n'est fournie avec ce logiciel : les fichiers de test sont SYNTHÉTIQUES et portent « FIXTURE_SYNTHETIC »
dans leur nom.
"""
from .audit import audit_dataset, write_data_audit  # noqa: F401
from .formats import FORMATS, parse_file  # noqa: F401
from .ingest import ingest, rebuild_dataset, verify_manifest  # noqa: F401
from .point_in_time import AvailabilityRule, Universe, VintageSeries, as_of_dataset, availability  # noqa: F401
