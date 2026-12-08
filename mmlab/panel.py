"""Le panel : toutes les lignes (actif, date) d'une classe d'actifs, avec variables, cibles et coûts.

Pourquoi un découpage COMMUN dans le temps : les marchés d'une même classe bougent ensemble (un krach touche presque toutes les
cryptos le même jour). Si l'on entraînait sur Bitcoin de 2023 et testait sur Ethereum de 2023, le test verrait indirectement la
même journée. Toutes les fenêtres (entraînement, calibration, test final) sont donc coupées aux MÊMES dates pour tous les actifs, avec
une purge : une ligne n'entre dans une fenêtre que si son étiquette est connue avant la première décision de la fenêtre suivante.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .feature_engineering import causality_probe, compute_features, compute_targets, feature_names, schema_hash, valid_rows
from .labeling import LabelSpec
from .markets import MarketSpec, get_market

MIN_ASSET_BARS = 160  # WARMUP (100) + de quoi apprendre quelque chose : en dessous, l'actif ne participe pas


@dataclass
class Panel:
    market: MarketSpec
    label: LabelSpec
    frame: pd.DataFrame  # lignes triées par (date_id, symbole)
    symbols: list[str]
    skipped: list[dict] = field(default_factory=list)
    data_hashes: dict = field(default_factory=dict)
    asset_info: dict = field(default_factory=dict)
    causality: dict = field(default_factory=dict)
    feature_names: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    _arrays: dict | None = None

    @property
    def bar_hours(self) -> float:
        return float(getattr(self.market, "bar_hours", 24.0))

    @property
    def bars_per_day(self) -> float:
        return 24.0 / self.bar_hours

    @property
    def n_rows(self) -> int:
        return int(len(self.frame))

    def arrays(self) -> dict:
        """Tableaux numpy alignés sur les lignes (évite de repasser par pandas dans les boucles d'apprentissage)."""
        if self._arrays is None:
            f = self.frame
            codes = pd.Categorical(f["symbol"], categories=self.symbols).codes.astype(int)
            names = list(self.feature_names)
            self._arrays = {
                "X": f[names].to_numpy(np.float32), "up": f["up"].to_numpy(float), "y_vol": f["y_vol"].to_numpy(float), "fwd_ret": f["fwd_ret"].to_numpy(float),
                "sig": f["sig"].to_numpy(float), "date_id": f["date_id"].to_numpy(int), "code": codes, "cost": f["cost"].to_numpy(float),
                "hold_long": f["hold_long"].to_numpy(float), "hold_short": f["hold_short"].to_numpy(float), "range_ref_col": names.index("range_ref"),
                "r20_col": names.index("r20"), "feature_names": names,
            }
        return self._arrays

    def summary(self) -> dict:
        f = self.frame
        return {"market": self.market.name, "n_assets": len(self.symbols), "n_rows": self.n_rows, "n_dates": int(f["date_id"].nunique()), "bar_hours": self.bar_hours,
                "start": str(f["date"].min())[:10], "end": str(f["date"].max())[:10], "skipped": self.skipped, "notes": self.notes}


def asset_frame(bars: pd.DataFrame, market: MarketSpec, label: LabelSpec, symbol: str) -> pd.DataFrame:
    """Lignes d'un actif : variables, cibles, coûts. Seules les lignes entièrement étiquetées et exploitables sont gardées."""
    X, sig = compute_features(bars, market)
    tg = compute_targets(bars, label, sig)
    ok = valid_rows(X, sig) & tg["fwd_ret"].notna().to_numpy() & tg["y_vol"].notna().to_numpy()
    idx = bars.index
    idx_utc = idx.tz_convert("UTC") if idx.tz is not None else idx.tz_localize("UTC")
    date = idx_utc.tz_localize(None)
    if float(getattr(market, "bar_hours", 24.0)) >= 20.0:
        date = date.normalize()  # bougies quotidiennes : la date ; bougies intrajournalières : l'horodatage de la barre, JAMAIS arrondi au jour
    one = pd.Series(1.0, index=idx)
    out = X.astype(np.float32)
    out["sig"] = sig
    out["fwd_ret"], out["up"], out["y_vol"] = tg["fwd_ret"], tg["up"], tg["y_vol"]
    out["cost"] = market.trade_cost_rate(bars).to_numpy(float) + market.roll_cost_rate(bars).to_numpy(float)
    out["hold_long"] = market.holding_cost_rate(bars, one).to_numpy(float)
    out["hold_short"] = market.holding_cost_rate(bars, -one).to_numpy(float)
    out.insert(0, "symbol", symbol)
    out.insert(0, "date", np.asarray(date))
    return out.loc[ok].reset_index(drop=True)


def list_manifests(store_dir, market: str | None = None) -> list[dict]:
    """Manifestes d'importation du dépôt de données, filtrés par marché."""
    out = []
    for f in sorted(pathlib.Path(store_dir).glob("manifests/*.json")):
        try:
            m = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if market is None or m.get("market") == market:
            out.append({"path": f, "manifest": m})
    return out


def load_panel(store_dir, market: str, label: LabelSpec, only: list[str] | None = None, min_bars: int = MIN_ASSET_BARS, cache_dir=None,
               progress=None, probe_assets: int = 3, max_rows: int = 3_000_000) -> Panel:
    """Reconstruit chaque jeu de données depuis son fichier brut (empreinte vérifiée), calcule variables et cibles, assemble le panel.

    `cache_dir` : les variables d'un actif sont mises en cache sous l'empreinte de ses données et du schéma de variables.
    """
    from .real_data import rebuild_dataset  # import tardif : évite une dépendance circulaire au chargement du paquet

    store = pathlib.Path(store_dir)
    mk = get_market(market)
    cache = pathlib.Path(cache_dir) if cache_dir else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    frames, symbols, skipped, hashes, info = [], [], [], {}, {}
    entries = list_manifests(store, market)
    if only is not None:
        entries = [e for e in entries if e["manifest"]["symbol"] in set(only)]
    causal_checks = []
    for n, e in enumerate(entries):
        sym = e["manifest"]["symbol"]
        if progress:
            progress(f"Chargement {sym} ({n + 1}/{len(entries)})")
        try:
            ds = rebuild_dataset(e["path"], store)
        except Exception as exc:  # noqa: BLE001  (un fichier illisible n'arrête pas tout le panel)
            skipped.append({"symbol": sym, "reason": f"fichier illisible : {type(exc).__name__} : {exc}"})
            continue
        if not ds.quality.ok:
            skipped.append({"symbol": sym, "reason": "contrôle qualité : " + ds.quality.summary()})
            continue
        if len(ds.bars) < min_bars:
            skipped.append({"symbol": sym, "reason": f"{len(ds.bars)} barres < {min_bars} minimum pour participer au modèle commun"})
            continue
        key = hashlib.sha256(f"{ds.data_hash}|{schema_hash(feature_names(mk.bar_hours), label)}|{mk.name}".encode()).hexdigest()[:20]
        cached = cache / f"{re.sub(r'[^A-Za-z0-9._=-]', '_', sym)}_{key}.pkl" if cache else None
        fr = None
        if cached is not None and cached.exists():
            try:
                fr = pd.read_pickle(cached)
            except Exception:  # noqa: BLE001
                fr = None
        if fr is None:
            fr = asset_frame(ds.bars, ds.market, label, sym)
            if cached is not None:
                try:
                    fr.to_pickle(cached)
                except OSError:
                    pass
        if len(fr) < 60:
            skipped.append({"symbol": sym, "reason": f"{len(fr)} lignes exploitables après calcul des variables (< 60)"})
            continue
        frames.append(fr)
        symbols.append(sym)
        hashes[sym] = ds.data_hash
        info[sym] = {"n_bars": int(len(ds.bars)), "n_rows": int(len(fr)), "first": str(fr["date"].iloc[0])[:10], "last": str(fr["date"].iloc[-1])[:10]}
        if len(causal_checks) < probe_assets:
            causal_checks.append(causality_probe(ds.bars, ds.market, n_cuts=5, seed=n))
    return _finish_panel(frames, symbols, skipped, hashes, info, causal_checks, mk, label, max_rows)


def _tail_budget(sizes: list[int], max_rows: int) -> int | None:
    """Plus grand nombre K de barres récentes par marché tel que la somme des min(n_i, K) tienne dans le plafond ; None si tout tient."""
    if sum(sizes) <= max_rows:
        return None
    lo, hi = 1, max(sizes)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if sum(min(n, mid) for n in sizes) <= max_rows:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _finish_panel(frames, symbols, skipped, hashes, info, causal_checks, mk, label, max_rows: int = 3_000_000) -> Panel:
    if not frames:
        raise ValueError("aucun actif utilisable dans le dépôt de données pour ce marché" + (f" ({len(skipped)} écarté(s))" if skipped else ""))
    notes = []
    k = _tail_budget([len(f) for f in frames], max_rows)
    if k is not None:
        total = sum(len(f) for f in frames)
        frames = [f.iloc[-k:] if len(f) > k else f for f in frames]
        notes.append(f"plafond mémoire : {total:,} observations disponibles, les {k:,} barres les plus récentes de chaque marché sont conservées ({sum(len(f) for f in frames):,} observations)".replace(",", " "))
    frame = pd.concat(frames, ignore_index=True)
    cal = np.sort(frame["date"].unique())
    frame["date_id"] = np.searchsorted(cal, frame["date"].to_numpy())
    frame = frame.sort_values(["date_id", "symbol"], kind="stable").reset_index(drop=True)
    causal = {"ok": all(c["ok"] for c in causal_checks), "n_assets_checked": len(causal_checks), "bad_features": sorted({b for c in causal_checks for b in c["bad_features"]}),
              "max_abs_diff": max([c["max_abs_diff"] for c in causal_checks] or [0.0])}
    return Panel(mk, label, frame, symbols, skipped, hashes, info, causal, feature_names(getattr(mk, "bar_hours", 24.0)), notes)


def panel_from_datasets(datasets: list, label: LabelSpec, min_bars: int = MIN_ASSET_BARS, probe_assets: int = 3, max_rows: int = 3_000_000) -> Panel:
    """Panel construit directement depuis des jeux de données en mémoire (un seul actif, tests, ou dépôt de données absent)."""
    frames, symbols, skipped, hashes, info, causal_checks = [], [], [], {}, {}, []
    mk = datasets[0].market
    for n, ds in enumerate(datasets):
        if not ds.quality.ok:
            skipped.append({"symbol": ds.symbol, "reason": "contrôle qualité : " + ds.quality.summary()})
            continue
        if len(ds.bars) < min_bars:
            skipped.append({"symbol": ds.symbol, "reason": f"{len(ds.bars)} barres < {min_bars} minimum pour participer au modèle commun"})
            continue
        fr = asset_frame(ds.bars, ds.market, label, ds.symbol)
        frames.append(fr)
        symbols.append(ds.symbol)
        hashes[ds.symbol] = ds.data_hash
        info[ds.symbol] = {"n_bars": int(len(ds.bars)), "n_rows": int(len(fr)), "first": str(fr["date"].iloc[0])[:10] if len(fr) else "", "last": str(fr["date"].iloc[-1])[:10] if len(fr) else ""}
        if len(causal_checks) < probe_assets:
            causal_checks.append(causality_probe(ds.bars, ds.market, n_cuts=5, seed=n))
    return _finish_panel(frames, symbols, skipped, hashes, info, causal_checks, mk, label, max_rows)


# ---------------------------------------------------------------------------------------------------------------------
# Découpage chronologique
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class Splits:
    final_bars: int  # longueur réellement retenue (en dates)
    n_dates: int
    purge: int
    idx_fit: np.ndarray
    idx_cal: np.ndarray
    idx_final: np.ndarray
    folds: list  # [{"fold": k, "fit": rows, "cal": rows, "test": rows, "start": date, "end": date}]
    dates: dict
    notes: list = field(default_factory=list)


def _span(frame: pd.DataFrame, rows: np.ndarray) -> tuple[str, str]:
    if len(rows) == 0:
        return "", ""
    d = frame["date"].to_numpy()[rows]
    return str(pd.Timestamp(d.min()))[:10], str(pd.Timestamp(d.max()))[:10]


def make_splits(panel: Panel, final_bars: int, n_folds: int = 5, cal_frac: float = 0.15, wf_frac: float = 0.5, embargo: int = 2, max_final_share: float = 0.3,
                min_dates: int = 400, min_fold_rows: int = 1500) -> Splits | None:
    """Fenêtres communes à tous les actifs :  [ajustement][calibration][purge][TEST FINAL].

    Le test final = les `final_bars` dernières dates (plafonné à `max_final_share` de l'histoire : un panel court ne doit pas sacrifier
    l'essentiel de ses données). Les plis de validation glissante couvrent la seconde moitié de la période de développement.
    Retourne None si l'histoire commune est trop courte pour un découpage honnête.
    """
    a = panel.arrays()
    did = a["date_id"]
    ids = np.unique(did)
    n = len(ids)
    purge = panel.label.purge + embargo
    bpd = max(1.0, panel.bars_per_day)  # barres par jour : tous les seuils « en dates » sont des seuils en BARRES
    if n < int(min_dates * bpd):
        return None
    F = int(max(30 * bpd, min(final_bars, int(max_final_share * n))))
    final_start = ids[-F]
    pre_ids = ids[ids + purge < final_start]
    if len(pre_ids) < int(250 * bpd):
        return None
    cal_start = pre_ids[int(len(pre_ids) * (1.0 - cal_frac))]
    rows = np.arange(len(did))
    idx_final = rows[did >= final_start]
    idx_cal = rows[(did >= cal_start) & (did <= pre_ids[-1])]
    idx_fit = rows[did + purge < cal_start]
    notes = []
    if F < final_bars:
        notes.append(f"test final raccourci à {F} dates (plafond : {int(100 * max_final_share)} % de l'histoire commune de {n} dates)")
    # plis glissants dans la seconde moitié de la période de développement
    wf_ids = pre_ids[int(len(pre_ids) * (1.0 - wf_frac)):]
    bounds = np.array_split(wf_ids, n_folds)
    folds = []
    for k, blk in enumerate(bounds, start=1):
        if len(blk) < int(20 * bpd):
            continue
        b0, b1 = blk[0], blk[-1]
        fit_all = rows[did + purge < b0]
        if len(fit_all) < min_fold_rows:
            continue
        ids_fit = np.unique(did[fit_all])
        c0 = ids_fit[int(len(ids_fit) * (1.0 - cal_frac))]
        folds.append({"fold": k, "fit": rows[did + purge < c0], "cal": rows[(did >= c0) & (did + purge < b0)], "test": rows[(did >= b0) & (did <= b1)],
                      "start": str(pd.Timestamp(panel.frame["date"].to_numpy()[rows[did == b0][0]]))[:10], "end": str(pd.Timestamp(panel.frame["date"].to_numpy()[rows[did == b1][0]]))[:10]})
    d = {"fit": _span(panel.frame, idx_fit), "cal": _span(panel.frame, idx_cal), "final": _span(panel.frame, idx_final)}
    return Splits(F, n, purge, idx_fit, idx_cal, idx_final, folds, d, notes)
