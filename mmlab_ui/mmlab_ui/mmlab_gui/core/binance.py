"""Téléchargement des bougies quotidiennes Binance (API publique de données de marché, sans clé).

Le fichier écrit est au format « klines » Binance (sans en-tête, 12 colonnes, millisecondes), exactement celui que l'analyseur
`binance_klines` du modèle attend. La bougie du jour, non terminée, est TOUJOURS écartée : le modèle ne doit jamais voir une barre
dont la clôture n'est pas connue.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

BASES = ("https://api.binance.com", "https://data-api.binance.vision")
DAY_MS = 86_400_000
LIMIT = 1000
USER_AGENT = "MMLabUI/0.1 (+personal research tool)"
SOURCE_TEXT = "API publique Binance /api/v3/klines (bougies 1d), téléchargées par MMLab Interface"
LICENSE_TEXT = "Conditions d'utilisation de Binance pour les données de marché : usage personnel, à respecter par l'utilisateur (non vérifié par le logiciel)"


class BinanceError(RuntimeError):
    pass


class UnknownSymbol(BinanceError):
    pass


def _http_get(url: str, timeout: float = 20.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (URL construite ici, schéma https fixe)
        return r.read()


def fetch_klines(symbol: str, start_ms: int = 0, interval: str = "1d", limit: int = LIMIT, http_get: Callable[[str], bytes] = _http_get,
                 retries: int = 3, bases: tuple[str, ...] = BASES) -> list[list]:
    """Une page de bougies. Essaie chaque serveur ; réessaie avec attente sur 429 / 5xx ; signale un symbole inconnu."""
    q = urllib.parse.urlencode({"symbol": symbol, "interval": interval, "startTime": int(start_ms), "limit": int(limit)})
    last_err: Exception | None = None
    for base in bases:
        for attempt in range(retries):
            try:
                data = json.loads(http_get(f"{base}/api/v3/klines?{q}").decode("utf-8"))
                if isinstance(data, dict) and "code" in data:  # erreur applicative renvoyée en JSON
                    raise BinanceError(f"Binance : {data.get('msg', data)}")
                return data
            except urllib.error.HTTPError as e:
                body = ""
                try:
                    body = e.read().decode("utf-8", "replace")
                except Exception:  # noqa: BLE001
                    pass
                if e.code == 400 and "Invalid symbol" in body:
                    raise UnknownSymbol(f"Binance ne connaît pas le symbole « {symbol} ».") from e
                if e.code in (418, 429):
                    wait = float(e.headers.get("Retry-After", 2 * (attempt + 1)) or 2)
                    time.sleep(min(wait, 30))
                    last_err = e
                    continue
                if e.code == 451:  # serveur indisponible dans la région : on tente l'autre
                    last_err = e
                    break
                if 500 <= e.code < 600:
                    time.sleep(1.5 * (attempt + 1))
                    last_err = e
                    continue
                raise BinanceError(f"Binance a répondu HTTP {e.code} : {body[:200]}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                last_err = e
                time.sleep(1.0 * (attempt + 1))
    raise BinanceError(f"Impossible de joindre Binance ({last_err}). Vérifie la connexion Internet ou un éventuel blocage réseau.")


def check_symbol(symbol: str, fetch: Callable[..., list[list]] = fetch_klines) -> bool:
    """Vrai si Binance connaît ce symbole (une seule bougie demandée)."""
    try:
        fetch(symbol, 0, "1d", 1)
        return True
    except UnknownSymbol:
        return False


@dataclass
class Download:
    path: Path
    symbol: str
    n_rows: int
    first: str
    last: str
    dropped_incomplete: int
    reused: bool = False


def _iso(ms: int) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(ms / 1000))


def download_daily(symbol: str, dest_dir: Path, progress: Callable[[str], None] | None = None, now_ms: int | None = None,
                   fetch: Callable[..., list[list]] = fetch_klines, cancelled: Callable[[], bool] | None = None) -> Download:
    """Télécharge tout l'historique quotidien disponible et l'écrit dans `dest_dir/<SYMBOL>_1d_<AAAAMMJJ>.csv`."""
    now_ms = int(time.time() * 1000) if now_ms is None else now_ms
    rows: dict[int, list] = {}
    start, pages = 0, 0
    while True:
        if cancelled and cancelled():
            raise BinanceError("Téléchargement annulé.")
        page = fetch(symbol, start, "1d", LIMIT)
        pages += 1
        if not page:
            break
        for r in page:
            rows[int(r[0])] = r
        if progress:
            progress(f"{len(rows)} bougies reçues (jusqu'au {_iso(int(page[-1][0]))})")
        nxt = int(page[-1][0]) + DAY_MS
        if len(page) < LIMIT or nxt > now_ms or pages > 400:
            break
        start = nxt
    if not rows:
        raise BinanceError(f"Aucune donnée reçue pour {symbol}.")
    ordered = [rows[k] for k in sorted(rows)]
    complete = [r for r in ordered if int(r[6]) < now_ms]  # closeTime passé = bougie terminée
    dropped = len(ordered) - len(complete)
    if len(complete) < 2:
        raise BinanceError(f"Historique trop court pour {symbol} ({len(complete)} bougie(s) terminée(s)).")
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / f"{symbol}_1d_{_iso(int(complete[-1][0])).replace('-', '')}.csv"
    text = "".join(",".join(str(x) for x in r) + "\n" for r in complete)
    reused = path.exists() and path.read_text(encoding="utf-8") == text
    if not reused:
        tmp = path.with_suffix(".part")
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        tmp.replace(path)
    return Download(path, symbol, len(complete), _iso(int(complete[0][0])), _iso(int(complete[-1][0])), dropped, reused)
