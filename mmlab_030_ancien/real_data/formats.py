"""Analyseurs de fichiers fournisseurs → données BRUTES au schéma attendu par `markets.py`.

Chaque analyseur retourne `(raw, notes)` : `raw` est indexé par un DatetimeIndex UTC TRIÉ, avec les colonnes standard
(open, high, low, close, volume et, selon le marché, dividend, split, funding, spread, carry ; contract et expiry pour les
futures) ; `notes` liste tout ce qui a été constaté ou supposé (fuseau, lignes ignorées, doublons...). Rien n'est corrigé en
silence : les doublons et les valeurs aberrantes sont laissés tels quels pour que `clean_bars` / `check_bars` les traitent ET
les rapportent.

Conventions à VÉRIFIER auprès du fournisseur : fuseau horaire, instant auquel une barre est horodatée (début ou fin), ajustement
des prix (dividendes, fractionnements), unité du volume.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

PARSER_VERSION = "1"
STD = ("open", "high", "low", "close", "volume")


def _to_utc_index(values: pd.Series, tz: str, dayfirst: bool = False, fmt: str | None = None, unit: str | None = None) -> pd.DatetimeIndex:
    if unit:
        idx = pd.to_datetime(values, unit=unit, utc=True)
    else:
        idx = pd.to_datetime(values, format=fmt, dayfirst=dayfirst, errors="coerce")
        idx = idx.dt.tz_localize(tz, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC") if idx.dt.tz is None else idx.dt.tz_convert("UTC")
    return pd.DatetimeIndex(idx).as_unit("ns")  # résolution uniforme : deux index de résolutions différentes ne s'alignent pas toujours


def _finish(df: pd.DataFrame, idx: pd.DatetimeIndex, notes: list[str], keep: tuple = ()) -> tuple[pd.DataFrame, list[str]]:
    out = df.copy()
    out.index = idx
    bad = int(out.index.isna().sum())
    if bad:
        notes.append(f"{bad} ligne(s) à date illisible ou ambiguë (changement d'heure) ignorée(s)")
        out = out[~out.index.isna()]
    for c in STD + tuple(keep):
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    if not out.index.is_monotonic_increasing:
        notes.append("fichier non trié par date : trié (l'ordre d'origine n'est pas conservé)")
        out = out.sort_index()
    dup = int(out.index.duplicated().sum())
    if dup:
        notes.append(f"{dup} horodatage(s) en double conservé(s) : `clean_bars` les traite et les rapporte")
    out.index.name = None
    return out, notes


def _read(path, **kw) -> pd.DataFrame:
    return pd.read_csv(path, **kw)


def parse_generic(path, date_col: str = "date", tz: str = "UTC", date_format: str | None = None, dayfirst: bool = False, columns: dict | None = None,
                  sep: str = ",", decimal: str = ".", unit: str | None = None, **_) -> tuple[pd.DataFrame, list[str]]:
    """CSV quelconque : `columns` associe un nom du fichier à un nom standard ({"Close": "close", ...}). Sans fuseau, `tz` est SUPPOSÉ."""
    df = _read(path, sep=sep, decimal=decimal)
    df.columns = [c.strip().lower() for c in df.columns]
    mapping = {k.strip().lower(): v for k, v in (columns or {}).items()}
    df = df.rename(columns=mapping)
    notes = [f"format générique ; colonne de dates « {date_col} »", f"fuseau SUPPOSÉ : {tz} (à vérifier auprès du fournisseur)"]
    if date_col.lower() not in df.columns:
        raise ValueError(f"colonne de dates « {date_col} » absente ; colonnes : {list(df.columns)}")
    idx = _to_utc_index(df[date_col.lower()], tz, dayfirst, date_format, unit)
    df = df.drop(columns=[date_col.lower()])
    missing = [c for c in ("open", "high", "low", "close") if c not in df.columns]
    if missing:
        raise ValueError(f"colonnes de prix manquantes après association : {missing}")
    return _finish(df, idx, notes, ("dividend", "split", "funding", "spread", "carry"))


def parse_yahoo(path, tz: str = "UTC", adjust: str = "auto", **_) -> tuple[pd.DataFrame, list[str]]:
    """Export de type Yahoo Finance : Date, Open, High, Low, Close, Adj Close, Volume [, Dividends, Stock Splits].

    Dans ce format, « Close » est déjà ajusté des fractionnements mais PAS des dividendes ; « Adj Close » l'est des deux, avec
    les informations connues AUJOURD'HUI (ajustement rétroactif). `adjust` :
      * pipeline : prix tels quels + colonne `dividend` (le moteur applique l'ajustement de rendement total) — les fractionnements sont
                   déjà dans les prix et ne sont PAS réappliqués (sinon double ajustement) ;
      * provider : prix multipliés par Adj Close / Close, aucune colonne `dividend` ;
      * auto     : pipeline si une colonne de dividendes existe, sinon provider si « Adj Close » existe, sinon aucun ajustement.
    """
    df = _read(path)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    notes = ["format Yahoo : dates = date de séance (convention de fuseau de la place, représentée à 00:00 UTC)"]
    idx = _to_utc_index(df["date"], tz)
    df = df.drop(columns=["date"])
    has_div = "dividends" in df.columns and (pd.to_numeric(df["dividends"], errors="coerce").fillna(0) > 0).any()
    mode = adjust if adjust != "auto" else ("pipeline" if has_div else ("provider" if "adj_close" in df.columns else "none"))
    if mode == "pipeline":
        df["dividend"] = pd.to_numeric(df.get("dividends", 0.0), errors="coerce").fillna(0.0)
        notes.append("ajustement : moteur (dividendes → rendement total) ; fractionnements déjà dans les prix du fournisseur, non réappliqués")
    elif mode == "provider":
        f = pd.to_numeric(df["adj_close"], errors="coerce") / pd.to_numeric(df["close"], errors="coerce")
        for c in ("open", "high", "low", "close"):
            df[c] = pd.to_numeric(df[c], errors="coerce") * f
        notes.append("ajustement : fourni par le fournisseur (Adj Close / Close), RÉTROACTIF : les niveaux de prix passés sont ceux d'aujourd'hui ; "
                     "les rendements restent corrects")
    else:
        notes.append("aucun ajustement des dividendes : les rendements ignorent les dividendes")
    df = df.drop(columns=[c for c in ("adj_close", "dividends", "stock_splits") if c in df.columns])
    return _finish(df, idx, notes, ("dividend",))


def parse_stooq(path, **kw) -> tuple[pd.DataFrame, list[str]]:
    """Export de type Stooq (Date, Open, High, Low, Close, Volume), prix généralement non ajustés des dividendes."""
    cols = {"data": "date", "otwarcie": "open", "najwyzszy": "high", "najnizszy": "low", "zamkniecie": "close", "wolumen": "volume"}
    raw, notes = parse_generic(path, date_col=kw.get("date_col", "date"), tz=kw.get("tz", "UTC"), columns=cols, date_format=kw.get("date_format"))
    notes.insert(0, "format Stooq : prix supposés NON ajustés des dividendes ; à vérifier")
    return raw, notes


def parse_binance_klines(path, funding_file=None, **_) -> tuple[pd.DataFrame, list[str]]:
    """Bougies (klines) Binance : open_time, open, high, low, close, volume, close_time, ... avec ou sans en-tête ; ms ou µs.

    `funding_file` (facultatif) : CSV du financement des contrats perpétuels (calcTime/fundingTime en ms, fundingRate) ; le
    financement quotidien est la SOMME des taux de la journée.
    """
    first = pathlib.Path(path).read_text(encoding="utf-8").splitlines()[0]
    header = not first.split(",")[0].strip().isdigit()
    names = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "trades", "taker_base", "taker_quote", "ignore"]
    df = _read(path, header=0 if header else None)
    if header:
        df.columns = [str(c).strip().lower() for c in df.columns]
        df = df.rename(columns={"open time": "open_time", "opentime": "open_time"})
    else:
        df.columns = names[: df.shape[1]]
    t = pd.to_numeric(df["open_time"], errors="coerce")
    unit = "us" if t.dropna().iloc[0] > 1e15 else "ms"
    idx = _to_utc_index(t, "UTC", unit=unit)
    notes = [f"format Binance klines ; horodatage = ouverture de la barre, unité détectée : {unit} ; barre quotidienne = 00:00 → 24:00 UTC"]
    df = df[["open", "high", "low", "close", "volume"]]
    if funding_file:
        f = _read(funding_file)
        f.columns = [c.strip().lower() for c in f.columns]
        tcol = next(c for c in f.columns if c in ("calctime", "fundingtime", "funding_time", "time"))
        rcol = next(c for c in f.columns if "rate" in c)
        fi = _to_utc_index(pd.to_numeric(f[tcol]), "UTC", unit="ms" if pd.to_numeric(f[tcol]).iloc[0] < 1e15 else "us")
        daily = pd.Series(pd.to_numeric(f[rcol]).to_numpy(), index=fi.floor("D").as_unit("ns")).groupby(level=0).sum()
        df = df.copy()
        df["funding"] = daily.reindex(idx.floor("D").as_unit("ns")).to_numpy()
        notes.append("financement : somme quotidienne des taux de financement fournis")
    return _finish(df, idx, notes, ("funding",))


def parse_fx_bidask(path, tz: str = "UTC", date_col: str = "time", dayfirst: bool = False, **_) -> tuple[pd.DataFrame, list[str]]:
    """FX : soit mid (open/high/low/close), soit bid_*/ask_* → mid et `spread` (ask − bid de la clôture, en unités de prix)."""
    df = _read(path)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    dc = date_col if date_col in df.columns else next(c for c in df.columns if "time" in c or "date" in c)
    idx = _to_utc_index(df[dc], tz, dayfirst)
    notes = [f"format FX ; fuseau : {tz} ; barres quotidiennes : définition de la « clôture » propre au fournisseur (souvent 22:00 UTC)"]
    out = pd.DataFrame(index=df.index)
    if "bid_close" in df.columns and "ask_close" in df.columns:
        for c in ("open", "high", "low", "close"):
            out[c] = (pd.to_numeric(df[f"bid_{c}"], errors="coerce") + pd.to_numeric(df[f"ask_{c}"], errors="coerce")) / 2.0
        out["spread"] = pd.to_numeric(df["ask_close"], errors="coerce") - pd.to_numeric(df["bid_close"], errors="coerce")
        notes.append("prix = milieu bid/ask ; spread = ask − bid de la clôture")
    else:
        for c in ("open", "high", "low", "close"):
            out[c] = df[c]
        if "spread" in df.columns:
            out["spread"] = df["spread"]
    out["volume"] = df["volume"] if "volume" in df.columns else np.nan
    if "carry" in df.columns:
        out["carry"] = df["carry"]
        notes.append("carry fourni (convention d'unité à vérifier : fraction par barre, positif = revenu pour une position longue)")
    return _finish(out, idx, notes, ("spread", "carry"))


def parse_futures_contracts(path, tz: str = "UTC", **_) -> tuple[pd.DataFrame, list[str]]:
    """Contrats successifs : date, contract, expiry, open, high, low, close, volume (plusieurs lignes par date)."""
    df = _read(path)
    df.columns = [c.strip().lower() for c in df.columns]
    need = {"date", "contract", "expiry", "open", "high", "low", "close", "volume"}
    if need - set(df.columns):
        raise ValueError(f"colonnes manquantes pour des contrats à terme : {sorted(need - set(df.columns))}")
    idx = _to_utc_index(df["date"], tz)
    notes = ["format contrats successifs ; la série continue est construite par `markets.build_continuous_futures` (ratio, roulement avant l'échéance)"]
    df["expiry"] = pd.to_datetime(df["expiry"], utc=True)
    return _finish(df.drop(columns=["date"]), idx, notes, ())


FORMATS = {"generic": parse_generic, "yahoo": parse_yahoo, "stooq": parse_stooq, "binance_klines": parse_binance_klines,
           "fx_bidask": parse_fx_bidask, "futures_contracts": parse_futures_contracts}


def parse_file(path, fmt: str, **options) -> tuple[pd.DataFrame, list[str]]:
    if fmt not in FORMATS:
        raise ValueError(f"format inconnu « {fmt} » ; disponibles : {sorted(FORMATS)}")
    raw, notes = FORMATS[fmt](path, **options)
    return raw, [f"analyseur « {fmt} » v{PARSER_VERSION}"] + notes
