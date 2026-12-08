"""Campagne d'entraînement REPRENABLE : on la lance, elle va chercher les marchés, entraîne, et peut être mise en pause ou interrompue à tout moment.

    python -m mmlab campaign run --profile crypto4h --top 300

Principe : tout l'avancement est dans un fichier d'ÉTAT écrit de façon atomique après CHAQUE marché. On peut fermer la fenêtre (Ctrl+C), éteindre l'ordinateur,
puis relancer EXACTEMENT la même commande : la campagne reprend là où elle s'était arrêtée, sans retélécharger ce qui est déjà fait.

Déroulement :
  1. liste des marchés cibles (classement Binance par volume, ou dossier de fichiers CSV) — figée dans l'état pour que la reprise parle du même univers ;
  2. pour chaque marché en attente : téléchargement, importation traçable, audit ; l'état est enregistré ;
  3. tous les `train_every` marchés importés : une séance INTERMÉDIAIRE (apprentissage + mesures hors pli, courbes d'apprentissage ; la fenêtre finale n'est PAS consultée) ;
  4. quand il n'y a plus rien en attente : UNE séance FINALE, protocole complet, la seule qui peut consulter la fenêtre finale verrouillée.

Limites honnêtes : une séance en cours n'est pas reprenable à mi-chemin (elle dure de quelques secondes à quelques minutes) : si elle est interrompue, elle est refaite à la reprise.
Le modèle appris reste le modèle courant du profil (même dossier que l'interface : `%APPDATA%\\MMLabUI\\models\\<profil>`).
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import signal
import socket
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Callable

from .universe import DAY_MS, INTERVAL_MS, MARKET_FOR_INTERVAL, UniverseError, _http_get, fetch_klines, import_klines, is_fresh, list_usdt_markets

STATE_VERSION = 1
LOCK_STALE_S = 90.0  # un verrou dont le signe de vie a plus de 90 s est considéré comme abandonné (arrêt brutal, coupure de courant)
HEARTBEAT_S = 15.0

PROFILE_DEFAULTS = {"crypto": ("crypto", "1d"), "crypto4h": ("crypto4h", "4h")}  # profil → (marché du modèle, durée de barre)


class CampaignError(RuntimeError):
    pass


class PauseRequested(Exception):
    """Levée aux points d'arrêt sûrs lorsqu'une pause est demandée (Ctrl+C, fichier PAUSE)."""


def ui_home() -> pathlib.Path:
    """Dossier des données de l'interface (même règle qu'elle) : les profils s'y rangent sous `models/<profil>/`."""
    env = os.environ.get("MMLAB_UI_HOME")
    if env:
        p = pathlib.Path(env)
    elif os.name == "nt":
        p = pathlib.Path(os.environ.get("APPDATA", str(pathlib.Path.home() / "AppData" / "Roaming"))) / "MMLabUI"
    else:
        p = pathlib.Path.home() / ".mmlab_ui"
    return p


def profile_dirs(profile: str, home=None) -> dict:
    root = (pathlib.Path(home) if home else ui_home()) / "models" / profile
    return {"root": root, "store": root / "store", "workspace": root / "workspace", "campaign": root / "campaign"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class CampaignConfig:
    profile: str
    market: str = "crypto"
    interval: str = "1d"
    source: str = "binance"  # "binance" (classement par volume) ou "folder" (dossier de fichiers CSV)
    top: int = 100
    quotes: list = field(default_factory=lambda: ["USDT"])
    dedupe_base: bool = True
    symbols: list = field(default_factory=list)  # liste explicite (remplace le classement)
    folder: str = ""
    folder_format: str = "yahoo"
    pattern: str = "*.csv"
    min_bars: int | None = None  # None : le minimum du modèle (160 barres en quotidien, 300 en 4 h)
    train_every: int = 100  # séance intermédiaire tous les N marchés importés (0 : aucune)
    final_bars: int = 500  # longueur du test final, en JOURS (6 barres par jour en 4 h)
    horizon: int = 1
    final_session: str = "auto"  # "auto" ou "never"
    fast_final: bool = False
    fresh_hours: float | None = None  # un marché est « à jour » si sa dernière barre a moins de cette ancienneté
    max_attempts: int = 3
    request_pause: float = 0.12

    @classmethod
    def for_profile(cls, profile: str, **kw) -> "CampaignConfig":
        market, interval = PROFILE_DEFAULTS.get(profile, (kw.get("market", "crypto"), kw.get("interval", "1d")))
        kw.setdefault("market", market)
        kw.setdefault("interval", interval)
        if kw["interval"] not in INTERVAL_MS and kw.get("source", "binance") == "binance":
            raise CampaignError(f"durée de barre « {kw['interval']} » non prise en charge (disponibles : {', '.join(INTERVAL_MS)})")
        if kw.get("source", "binance") == "binance" and MARKET_FOR_INTERVAL.get(kw["interval"]) != kw["market"]:
            raise CampaignError(f"incohérence : des bougies de {kw['interval']} vont avec le marché « {MARKET_FOR_INTERVAL.get(kw['interval'])} », pas « {kw['market']} »")
        return cls(profile=profile, **kw)


class Campaign:
    def __init__(self, cfg: CampaignConfig, home=None, http_get: Callable[[str], bytes] = _http_get, now_ms: Callable[[], int] | None = None, say: Callable[[str], None] = print):
        self.cfg = cfg
        self.dirs = profile_dirs(cfg.profile, home)
        self.http_get = http_get
        self._now_ms = now_ms or (lambda: int(time.time() * 1000))
        self.say = say
        self.state: dict | None = None
        self.created = False
        self._stop = False
        self._hb: threading.Thread | None = None
        self._hb_stop = threading.Event()
        self._old_handlers: dict = {}
        self.cdir.mkdir(parents=True, exist_ok=True)

    # -- fichiers --------------------------------------------------------------------------------------------------------
    @property
    def cdir(self) -> pathlib.Path:
        return self.dirs["campaign"]

    @property
    def state_file(self) -> pathlib.Path:
        return self.cdir / "state.json"

    @property
    def pause_file(self) -> pathlib.Path:
        return self.cdir / "PAUSE"

    @property
    def lock_file(self) -> pathlib.Path:
        return self.cdir / "campaign.lock"

    @property
    def log_file(self) -> pathlib.Path:
        return self.cdir / "campaign.log"

    def log(self, msg: str) -> None:
        line = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
        try:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass
        self.say(msg)

    # -- état ------------------------------------------------------------------------------------------------------------
    @staticmethod
    def read_state(cdir: pathlib.Path) -> dict | None:
        for name in ("state.json", "state.json.bak"):
            f = cdir / name
            if f.exists():
                try:
                    st = json.loads(f.read_text(encoding="utf-8"))
                    if st.get("version") == STATE_VERSION:
                        return st
                except (OSError, ValueError):
                    continue
        return None

    def _save(self) -> None:
        st = self.state
        st["updated_at"] = _now()
        tmp = self.cdir / "state.json.tmp"
        tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
        if self.state_file.exists():
            try:
                shutil.copyfile(self.state_file, self.cdir / "state.json.bak")  # dernière version saine, au cas où
            except OSError:
                pass
        for attempt in range(5):  # Windows : un antivirus peut tenir le fichier une fraction de seconde
            try:
                os.replace(tmp, self.state_file)
                return
            except PermissionError:
                time.sleep(0.2 * (attempt + 1))
        os.replace(tmp, self.state_file)

    # -- verrou et signaux -----------------------------------------------------------------------------------------------
    def _write_lock(self, started: str) -> None:
        self.lock_file.write_text(json.dumps({"pid": os.getpid(), "host": socket.gethostname(), "started": started, "heartbeat": time.time()}), encoding="utf-8")

    def acquire(self, force: bool = False) -> None:
        if self.lock_file.exists():
            try:
                lk = json.loads(self.lock_file.read_text(encoding="utf-8"))
                age = time.time() - float(lk.get("heartbeat", 0))
            except (OSError, ValueError):
                age, lk = LOCK_STALE_S + 1, {}
            if age < LOCK_STALE_S and not force:
                raise CampaignError(f"une campagne semble déjà en cours pour le profil « {self.cfg.profile} » (dernier signe de vie il y a {age:.0f} s, processus {lk.get('pid', '?')}). "
                                    f"Si ce n'est pas le cas (arrêt brutal), attendez {int(LOCK_STALE_S - age) + 1} s ou ajoutez --force.")
        started = _now()
        self._write_lock(started)
        self._hb_stop.clear()

        def beat():
            while not self._hb_stop.wait(HEARTBEAT_S):
                try:
                    self._write_lock(started)
                except OSError:
                    pass

        self._hb = threading.Thread(target=beat, daemon=True)
        self._hb.start()

    def release(self) -> None:
        self._hb_stop.set()
        if self._hb is not None:
            self._hb.join(timeout=2.0)
        try:
            self.lock_file.unlink()
        except OSError:
            pass

    def _install_handlers(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return

        def handler(signum, frame):  # noqa: ARG001
            if self._stop:
                raise KeyboardInterrupt  # deuxième demande : arrêt immédiat
            self._stop = True
            self.log("Pause demandée : l'étape en cours se termine proprement (Ctrl+C une seconde fois pour interrompre tout de suite).")

        for name in ("SIGINT", "SIGBREAK", "SIGTERM"):
            s = getattr(signal, name, None)
            if s is not None:
                try:
                    self._old_handlers[s] = signal.signal(s, handler)
                except (ValueError, OSError):
                    pass

    def _restore_handlers(self) -> None:
        for s, h in self._old_handlers.items():
            try:
                signal.signal(s, h)
            except (ValueError, OSError):
                pass
        self._old_handlers = {}

    def _check_pause(self) -> None:
        if self._stop or self.pause_file.exists():
            raise PauseRequested()

    @staticmethod
    def request_pause(cdir: pathlib.Path) -> bool:
        """Demande de pause depuis un autre terminal : crée le fichier PAUSE que la campagne en cours surveille."""
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "PAUSE").write_text("pause demandée\n", encoding="utf-8")
        return (cdir / "campaign.lock").exists()

    # -- cibles ----------------------------------------------------------------------------------------------------------
    def _targets(self) -> list[dict]:
        cfg = self.cfg
        if cfg.source == "folder":
            files = sorted(pathlib.Path(cfg.folder).glob(cfg.pattern))
            if not files:
                raise CampaignError(f"aucun fichier « {cfg.pattern} » dans {cfg.folder}")
            return [{"symbol": f.stem.upper().replace(" ", ""), "path": str(f)} for f in files]
        if cfg.symbols:
            return [{"symbol": s.upper()} for s in cfg.symbols]
        try:
            rows = list_usdt_markets(cfg.top, self.http_get, quotes=tuple(cfg.quotes), dedupe_base=cfg.dedupe_base)
        except UniverseError as exc:
            raise CampaignError(str(exc)) from exc
        return [{"symbol": r["symbol"], "quote_volume_24h": r.get("quote_volume_24h")} for r in rows]

    def _add_targets(self) -> int:
        have = {i["symbol"] for i in self.state["items"]}
        added = 0
        for t in self._targets():
            if t["symbol"] not in have:
                self.state["items"].append({**t, "status": "pending", "attempts": 0, "n_bars": None, "error": None, "seconds": None})
                have.add(t["symbol"])
                added += 1
        return added

    def _min_bars(self) -> int:
        if self.cfg.min_bars is not None:
            return int(self.cfg.min_bars)
        from .markets import get_market
        from .protocol import ProtocolPolicy, min_bars_for

        return min_bars_for(get_market(self.cfg.market), ProtocolPolicy())

    def _fresh_ms(self) -> float:
        hrs = self.cfg.fresh_hours if self.cfg.fresh_hours is not None else (12.0 if self.cfg.interval == "4h" else 36.0)
        return hrs * 3_600_000.0

    # -- ouverture ou création -------------------------------------------------------------------------------------------
    @classmethod
    def open_or_create(cls, cfg: CampaignConfig, home=None, **kw) -> "Campaign":
        c = cls(cfg, home, **kw)
        st = cls.read_state(c.cdir)
        if st is not None:
            c.state = st
            c.cfg = CampaignConfig(**{k: v for k, v in st["config"].items() if k in CampaignConfig.__dataclass_fields__})
            c.created = False
        else:
            c.state = {"version": STATE_VERSION, "config": asdict(cfg), "created_at": _now(), "updated_at": _now(), "phase": "collecting", "items": [],
                       "imported_since_session": 0, "sessions": [], "package_version": None}
            c.created = True
        return c

    # -- traitement d'un marché ------------------------------------------------------------------------------------------
    def _process(self, item: dict) -> None:
        cfg, store = self.cfg, self.dirs["store"]
        sym, t0 = item["symbol"], time.time()
        try:
            if cfg.source == "folder":
                from .real_data import audit_dataset, ingest, write_data_audit

                res = ingest(item["path"], sym, cfg.market, cfg.folder_format, f"fichier local {pathlib.Path(item['path']).name}", "à vérifier par l'utilisateur", store)
                audit = audit_dataset(res["dataset"], res["manifest"])
                write_data_audit(pathlib.Path(store) / "audit" / sym, [audit])
                n = int(res["manifest"]["dataset"]["n_rows"])
                if n < self._min_bars():
                    item.update(status="too_short", n_bars=n, error=None)
                else:
                    item.update(status="imported", n_bars=n, verdict=audit["verdict"], error=None)
            else:
                fresh = is_fresh(store, sym, self._now_ms(), self._fresh_ms())
                if fresh is not None:
                    item.update(status="imported", n_bars=fresh, error=None)
                else:
                    rows = fetch_klines(sym, cfg.interval, self.http_get, self._now_ms(), cfg.request_pause)
                    if len(rows) < self._min_bars():
                        item.update(status="too_short", n_bars=len(rows), error=None)
                    else:
                        res = import_klines(store, sym, rows, cfg.interval, cfg.market)
                        item.update(status="imported", n_bars=res["n_bars"], verdict=res["verdict"], error=None)
        except (PauseRequested, KeyboardInterrupt):
            raise
        except Exception as exc:  # noqa: BLE001  (un marché défectueux ne doit pas arrêter une campagne de plusieurs heures)
            item["attempts"] = int(item.get("attempts", 0)) + 1
            item["error"] = f"{type(exc).__name__} : {exc}"
            item["status"] = "failed" if item["attempts"] >= cfg.max_attempts else "pending"
        item["seconds"] = round(time.time() - t0, 2)
        item["ts"] = _now()

    # -- séances d'entraînement ------------------------------------------------------------------------------------------
    def _session(self, kind: str) -> dict:
        from .cycle_v3 import open_workspace, run_cycle_v3
        from .labeling import PredictionContract
        from .protocol import ProtocolPolicy
        from .real_data import rebuild_dataset
        from .reports import training_report, validation_report

        cfg, store, ws = self.cfg, self.dirs["store"], self.dirs["workspace"]
        imported = [i["symbol"] for i in self.state["items"] if i["status"] == "imported"]
        if not imported:
            raise CampaignError("aucun marché importé : rien à entraîner")
        focus = "BTCUSDT" if "BTCUSDT" in imported else imported[0]
        ds = rebuild_dataset(pathlib.Path(store) / "manifests" / f"{focus}.json", store)
        if kind == "intermediate":
            policy = ProtocolPolicy.intermediate(final_test_bars=cfg.final_bars)
        else:
            policy = ProtocolPolicy.fast(final_test_bars=cfg.final_bars) if cfg.fast_final else ProtocolPolicy(final_test_bars=cfg.final_bars)
        self.log(f"Séance {'intermédiaire' if kind == 'intermediate' else 'FINALE'} : {len(imported)} marchés, protocole {'allégé' if policy.fast_mode else 'complet'}")
        reg, led = open_workspace(ws)

        def prog(msg: str) -> None:
            if not msg.startswith("Chargement"):
                self.log(f"   · {msg}")
            self._check_pause()  # une pause abandonne proprement la séance (elle sera refaite à la reprise)

        t0 = time.time()
        try:
            out = run_cycle_v3(reg, ds, PredictionContract(ds.market.name, focus, horizon=cfg.horizon), policy, led, progress=prog)
        finally:
            reg.close()
            led.close()
        sdir = pathlib.Path(ws) / "studies" / focus
        training_report(out["result"], sdir)
        validation_report(out["result"], sdir)
        learned = (out["result"].get("learning") or {}).get("learned", {})
        rec = {"ts": _now(), "kind": kind, "n_assets": len(imported), "status": out["status"], "version_id": out.get("version_id"), "seconds": round(time.time() - t0, 1),
               "dir_oos_auc": learned.get("direction_oos_auc"), "vol_r2": learned.get("vol_r2_best"), "final_test_opened": bool(out["result"].get("final_test_opened")),
               "focus": focus, "explanation": out["explanation"]}
        self.state["sessions"].append(rec)
        self.state["imported_since_session"] = 0
        self._save()
        self.log(f"   → {out['status']} · volatilité R² {rec['vol_r2'] if rec['vol_r2'] is None else round(rec['vol_r2'], 3)} · direction AUC hors pli "
                 f"{rec['dir_oos_auc'] if rec['dir_oos_auc'] is None else round(rec['dir_oos_auc'], 3)} · {rec['seconds']} s")
        return rec

    # -- boucle principale -----------------------------------------------------------------------------------------------
    def counts(self) -> dict:
        c = {"pending": 0, "imported": 0, "failed": 0, "too_short": 0}
        for i in self.state["items"]:
            c[i["status"]] = c.get(i["status"], 0) + 1
        c["total"] = len(self.state["items"])
        return c

    def requeue_failed(self) -> int:
        n = 0
        for i in self.state["items"]:
            if i["status"] == "failed":
                i.update(status="pending", attempts=0, error=None)
                n += 1
        return n

    def requeue_stale(self) -> int:
        """Remet en attente les marchés importés dont la dernière barre est trop ancienne (mise à jour des données)."""
        n = 0
        for i in self.state["items"]:
            if i["status"] == "imported" and self.cfg.source == "binance" and is_fresh(self.dirs["store"], i["symbol"], self._now_ms(), self._fresh_ms()) is None:
                i["status"] = "pending"
                n += 1
        return n

    def run(self, force: bool = False, refresh: bool = False, retry_failed: bool = False, extend_top: int | None = None) -> dict:  # noqa: C901
        self.acquire(force)
        self._stop = False
        self._install_handlers()
        try:
            self.pause_file.unlink(missing_ok=True)  # une pause demandée AVANT ce lancement n'a plus d'objet
            from . import __version__

            self.state["package_version"] = __version__
            if self.created or not self.state["items"]:
                self.log(f"Nouvelle campagne « {self.cfg.profile} » : marché {self.cfg.market}, bougies de {self.cfg.interval}")
                n = self._add_targets()  # si la liste des marchés est introuvable (réseau coupé), l'erreur remonte et RIEN n'est enregistré
                self.log(f"{n} marché(s) cible(s) retenus (liste figée dans l'état : une reprise parle du même univers)")
                self.created = False
            else:
                c = self.counts()
                self.log(f"Reprise de la campagne « {self.cfg.profile} » : {c['imported']} importés, {c['pending']} en attente, {c['failed']} en échec, {c['too_short']} trop courts")
                if extend_top and self.cfg.source == "binance" and extend_top > self.cfg.top:
                    self.cfg.top = int(extend_top)
                    self.state["config"]["top"] = self.cfg.top
                    self.log(f"Univers étendu à {self.cfg.top} marchés : {self._add_targets()} nouveau(x) marché(s)")
                if retry_failed:
                    self.log(f"{self.requeue_failed()} marché(s) en échec remis en attente")
                if refresh:
                    self.log(f"{self.requeue_stale()} marché(s) à mettre à jour (données trop anciennes)")
            self._save()
            paused = False
            try:
                self._loop()
            except PauseRequested:
                paused = True
                self.pause_file.unlink(missing_ok=True)
                self.log("Pause enregistrée. Relancez la même commande pour reprendre là où la campagne s'est arrêtée.")
            self._save()
            return self.summary(paused)
        finally:
            try:
                if self.state["items"]:
                    self._save()
            finally:
                self._restore_handlers()
                self.release()

    def _loop(self) -> None:
        cfg, items = self.cfg, self.state["items"]
        total = len(items)
        done_t = [i["seconds"] for i in items if i.get("seconds")]
        while True:
            self._check_pause()
            nxt = next((i for i in items if i["status"] == "pending"), None)
            if nxt is None:
                break
            self.state["phase"] = "collecting"
            idx = items.index(nxt) + 1
            avg = (sum(done_t) / len(done_t)) if done_t else None
            left = sum(1 for i in items if i["status"] == "pending")
            eta = f" · reste ≈ {int(avg * left / 60) + 1} min" if avg else ""
            self.log(f"[{idx}/{total}] {nxt['symbol']} …{eta}")
            attempts_before = nxt.get("attempts", 0)
            self._process(nxt)
            if nxt.get("seconds"):
                done_t.append(nxt["seconds"])
            if nxt["status"] == "imported":
                self.state["imported_since_session"] += 1
                self.log(f"       {nxt['n_bars']:,} barres".replace(",", " "))
            elif nxt["status"] == "too_short":
                self.log(f"       trop court ({nxt['n_bars']} barres) : écarté")
            elif nxt["status"] in ("failed", "pending") and nxt.get("error") and nxt.get("attempts", 0) > attempts_before:
                self.log(f"       échec ({nxt['attempts']}/{cfg.max_attempts}) : {nxt['error']}")
                if nxt["status"] == "pending":
                    time.sleep(min(30.0, 2.0 ** nxt["attempts"]) * (0.0 if cfg.request_pause == 0 else 1.0))
            self._save()
            pending_left = any(i["status"] == "pending" for i in items)
            if cfg.train_every and self.state["imported_since_session"] >= cfg.train_every and pending_left:
                self._session("intermediate")
        # plus rien en attente
        self._check_pause()
        n_ok = self.counts()["imported"]
        if cfg.final_session == "never":
            self.state["phase"] = "done"
            self.log("Collecte terminée (séance finale désactivée).")
            return
        if n_ok == 0:
            self.state["phase"] = "done"
            self.log("Aucun marché importé : rien à entraîner.")
            return
        sess = self.state["sessions"]
        last_final = next((s for s in reversed(sess) if s["kind"] == "final"), None)
        if self.state["phase"] == "done" and last_final is not None and last_final["n_assets"] == n_ok and self.state["imported_since_session"] == 0:
            self.log("Campagne déjà terminée : rien de nouveau (utilisez --refresh pour mettre les données à jour, --top N pour étendre l'univers).")
            return
        self.state["phase"] = "final"
        self._save()
        self._session("final")
        self.state["phase"] = "done"
        self.log("Campagne terminée.")

    # -- compte rendu ----------------------------------------------------------------------------------------------------
    def summary(self, paused: bool = False) -> dict:
        c = self.counts()
        return {"paused": paused, "phase": self.state["phase"], "done": self.state["phase"] == "done" and not paused, **c, "sessions": self.state["sessions"],
                "last_session": self.state["sessions"][-1] if self.state["sessions"] else None, "failed_items": [i for i in self.state["items"] if i["status"] == "failed"]}


def describe(cdir: pathlib.Path) -> str:
    """Texte d'état d'une campagne (sans la lancer, sans verrou)."""
    st = Campaign.read_state(cdir)
    if st is None:
        return f"Aucune campagne dans {cdir}."
    items = st["items"]
    cnt: dict = {}
    for i in items:
        cnt[i["status"]] = cnt.get(i["status"], 0) + 1
    secs = [i["seconds"] for i in items if i.get("seconds")]
    pend = cnt.get("pending", 0)
    cfg = st["config"]
    lines = [f"Campagne « {cfg['profile']} » — marché {cfg['market']}, bougies de {cfg['interval']}, source {cfg['source']}",
             f"Phase : {st['phase']} · créée {st['created_at'][:16]} · dernière mise à jour {st['updated_at'][:16]}",
             f"Marchés : {len(items)} cibles — {cnt.get('imported', 0)} importés, {pend} en attente, {cnt.get('failed', 0)} en échec, {cnt.get('too_short', 0)} trop courts"]
    if pend and secs:
        lines.append(f"Reste à faire ≈ {int(sum(secs) / len(secs) * pend / 60) + 1} min de collecte (estimation, hors séances d'entraînement)")
    lock = cdir / "campaign.lock"
    if lock.exists():
        try:
            age = time.time() - float(json.loads(lock.read_text(encoding="utf-8")).get("heartbeat", 0))
            lines.append("En cours d'exécution" if age < LOCK_STALE_S else f"Verrou abandonné depuis {age:.0f} s (arrêt brutal ?) : la prochaine reprise le reprendra")
        except (OSError, ValueError):
            pass
    for s in st["sessions"][-8:]:
        f = lambda x, d=3: "—" if x is None else f"{x:.{d}f}"  # noqa: E731
        lines.append(f"  {s['ts'][:16]} · {s['kind']:<12} · {s['n_assets']:>4} marchés · volatilité R² {f(s.get('vol_r2'), 2)} · direction AUC hors pli {f(s.get('dir_oos_auc'))} · {s['status']}")
    for i in [i for i in items if i["status"] == "failed"][:10]:
        lines.append(f"  ÉCHEC {i['symbol']} : {i.get('error')}")
    return "\n".join(lines)
