"""Lots 1 et 3 — décisions du protocole de bout en bout (PROMOTE / KEEP_CHAMPION / NO_CHAMPION / INSUFFICIENT_EVIDENCE)."""
import functools

from helpers030 import make_dataset
from mmlab.labeling import PredictionContract
from mmlab.protocol import STATUSES, ProtocolPolicy, run_protocol
from mmlab.validation import TrialLedger

CRITERIA = {"data_sufficient", "discrimination", "calibration", "return_distribution", "net_sharpe", "dsr", "beats_passive", "beats_rule",
            "adverse_costs", "tail_risk", "stability", "looks"}
CONTRACT = PredictionContract("crypto", "X", horizon=1)
LONG = ProtocolPolicy.fast(final_test_bars=1000)  # un test final plus long : la puissance est une question de longueur d'échantillon


@functools.lru_cache(maxsize=1)
def _promoted():
    ds = make_dataset(seed=40, strength=0.5, start="2008-01-02")
    return ds, run_protocol(ds, CONTRACT, LONG)


def test_null_worlds_are_never_promoted_and_the_final_test_stays_closed_without_a_promising_candidate():
    opened = closed = 0
    for seed in range(21, 29):
        ds = make_dataset(seed=seed, strength=0.0)
        r = run_protocol(ds, CONTRACT, ProtocolPolicy.fast())
        assert r.status in STATUSES and r.status != "PROMOTE", (seed, r.status)
        if r.report["final_opened"]:
            opened += 1
        else:
            closed += 1
            assert r.ledger.openings("X") == [] and r.bundle is None  # test final intact : il reste disponible
            assert "NO_PROMISING_CANDIDATE_IN_DEVELOPMENT" in r.report["reasons"]
    assert closed >= 4  # sans signal, la plupart des mondes ne méritent pas l'ouverture du test final
    # l'absence de signal est une sortie normale : le statut dit « preuves insuffisantes » ou « pas de champion », jamais une promotion forcée
    assert opened + closed == 8


def test_a_strong_effect_with_a_long_final_test_is_promoted_with_every_criterion_reported():
    ds, r = _promoted()
    assert r.status == "PROMOTE" and r.promoted and r.bundle is not None and r.report["final_opened"]
    crit = {c["id"]: c for c in r.report["final"]["criteria"]}
    assert set(crit) == CRITERIA and all(c["passed"] for c in crit.values())
    f = r.report["final"]
    assert f["alpha_effective"] == 0.05 and f["n_overlap_prior_looks"] == 0
    assert f["dsr"]["publie"]["variant"] == "publie" and f["dsr"]["pragmatique_mad"]["variant"] == "pragmatique_mad"  # les deux variantes sont rapportées
    assert set(f["metrics"]) == {"base", "adverse", "stress"} and f["metrics"]["stress"]["sharpe"] <= f["metrics"]["base"]["sharpe"]
    assert {"passif", "cash", "regle_simple"} <= set(f["references"])
    assert r.report["development"]["pbo"] is not None and r.report["multiplicity"]["trials_logged"] >= 4
    assert "impact de marché" in " ".join(r.report["not_covered"])


def test_the_final_test_cannot_be_consulted_twice_by_the_same_protocol():
    ds, first = _promoted()
    again = run_protocol(ds, CONTRACT, LONG, first.ledger)  # même protocole, mêmes données, même journal
    assert again.status == "INSUFFICIENT_EVIDENCE" and "LOCKED_TEST_BLOCKED" in again.report["reasons"]
    assert again.report["blocked"] == "LockedTestAlreadyOpened" and not again.report["final_opened"]
    assert again.bundle is None and not again.promoted  # un second regard sur la même fenêtre ne peut pas produire un modèle
    assert len(first.ledger.openings("X")) == 1
    replay = run_protocol(ds, CONTRACT, LONG, first.ledger, reproduction=True)  # rejeu d'audit
    assert replay.report["reproduction"] and not replay.promoted  # reproductible, mais jamais décisionnel
    assert len(first.ledger.openings("X")) == 1


def test_an_effect_that_disappears_before_the_final_test_is_not_promoted():
    probe = make_dataset(seed=40, strength=0.5, start="2008-01-02")
    t_lock_date = str(probe.bars.index[len(probe.bars) - LONG.final_test_bars].date())
    ds = make_dataset(seed=40, strength=0.5, start="2008-01-02", trend_end=t_lock_date)  # mêmes tirages, effet supprimé dès le test final
    r = run_protocol(ds, CONTRACT, LONG)
    assert r.status != "PROMOTE"
    if r.report["final_opened"]:  # prometteur en développement (l'effet y existait), démenti par le test final
        assert r.report["final"]["failed"], "un candidat sans effet dans le test final ne peut échouer à aucun critère"
        assert not r.bundle is None and r.bundle["protocol_hash"] == r.report["protocol_hash"]


def test_the_champion_is_revalidated_on_the_same_final_test_and_kept_unless_beaten():
    ds, first = _promoted()
    r = run_protocol(ds, CONTRACT, LONG, TrialLedger(), champion=first.bundle)  # nouveau journal : le test final peut être consulté
    ch = r.report["final"]["champion"]
    assert ch is not None and ch["confirmed"] is True and ch["failed"] == []
    assert r.status == "KEEP_CHAMPION" and r.champion_confirmed is True  # le candidat est le même modèle : il ne bat pas le champion
    assert ch["p_candidate_vs_champion"] > 0.05


def test_power_is_reported_and_decides_between_no_champion_and_insufficient_evidence():
    ds, r = _promoted()
    pw = r.report["final"]["power"]
    assert set(pw) >= {"mde_sharpe_annual", "max_plausible_sharpe", "adequate", "alpha", "power"}
    assert pw["adequate"] == (pw["mde_sharpe_annual"] <= pw["max_plausible_sharpe"])
    short = run_protocol(make_dataset(seed=3, strength=0.0), CONTRACT, ProtocolPolicy.fast())
    assert short.status == "INSUFFICIENT_EVIDENCE" and "LOW_POWER" in short.report["reasons"]
    assert "absence de preuve" in short.report["explanation"]
    # avec une puissance exigée très faible (tout Sharpe plausible est « détectable »), l'absence de signal devient une conclusion
    lenient = ProtocolPolicy.fast(max_plausible_sharpe=50.0)
    nulls = [run_protocol(make_dataset(seed=s, strength=0.0), CONTRACT, lenient).status for s in (3, 4)]
    assert set(nulls) <= {"NO_CHAMPION"}


def test_a_candidate_that_failed_any_criterion_is_never_promoted():
    ds, r = _promoted()
    # on durcit un seuil (nouvelle version du protocole, nouveau journal) : le même modèle échoue et n'est pas promu
    strict = ProtocolPolicy.fast(final_test_bars=1000, dsr_min=0.99999999, min_auc_edge=0.30)
    s = run_protocol(ds, CONTRACT, strict, TrialLedger())
    assert s.status != "PROMOTE" and not s.promoted
    assert s.report["protocol_hash"] != r.report["protocol_hash"]  # un seuil modifié = une autre version du protocole
    if s.report["final_opened"]:
        assert "discrimination" in s.report["final"]["failed"]
