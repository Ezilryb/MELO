"""Constitution d'un univers crypto : les N marchés au comptant en USDT les plus échangés de Binance, importés dans le dépôt de données.

Pourquoi : le modèle commun apprend d'autant mieux (et se valide d'autant plus sérieusement) qu'il voit beaucoup de marchés. Saisir
cent noms à la main dans l'interface serait fastidieux ; cette commande le fait en une fois, avec la MÊME procédure d'importation traçable
(copie du fichier brut sous son empreinte SHA-256, manifeste, audit) :

    python -m mmlab universe --top 100 --store <dépôt de données>

API publique de données de marché de Binance, sans clé. La bougie du jour, non terminée, est TOUJOURS écartée.

BIAIS DU SURVIVANT — à lire : « les plus échangés AUJOURD'HUI » ne contient que des marchés qui ont survécu et réussi. Les marchés disparus
ou délistés n'y sont pas, et ceux qui sont devenus liquides l'ont souvent fait après une forte hausse. Les résultats d'un modèle entraîné et
validé sur un tel univers sont plausiblement trop beaux. Le rapport de validation le rappelle.
"""
from __future__ import annotations

import json
import pathlib
import re
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Callable

BASES = ("https://api.binance.com", "https://data-api.binance.vision")
DAY_MS = 86_400_000
INTERVAL_MS = {"1d": 86_400_000, "4h": 14_400_000}  # durées de barre prises en charge (le modèle crypto quotidien et le modèle crypto en 4 heures)
MARKET_FOR_INTERVAL = {"1d": "crypto", "4h": "crypto4h"}
LIMIT = 1000
USER_AGENT = "MMLab/0.4 (+personal research tool)"
RETRY_SCALE = 1.0  # multiplicateur des attentes entre tentatives (les tests le mettent à 0)
SOURCE_TEXT = "API publique Binance /api/v3/klines (bougies 1d), téléchargées par `python -m mmlab universe`"
LICENSE_TEXT = "Conditions d'utilisation de Binance pour les données de marché : usage personnel, à respecter par l'utilisateur (non vérifié par le logiciel)"

# Monnaies stables, monnaies fiduciaires et jetons enveloppés : ils ne portent pas l'information d'un marché crypto (prix ≈ constant ou doublon d'un autre marché).
EXCLUDED_BASES = frozenset({
    "USDC", "FDUSD", "TUSD", "BUSD", "DAI", "USDP", "USDD", "PYUSD", "USD1", "USDE", "XUSD", "RLUSD", "FRAX", "USDS", "AEUR", "EURI", "EUR", "GBP", "TRY", "BRL", "ARS",
    "UAH", "PLN", "RON", "CZK", "MXN", "COP", "JPY", "WBTC", "WBETH", "BETH", "STETH", "BFUSD"})


class UniverseError(RuntimeError):
    pass


def _http_get(url: str, timeout: float = 30.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (schéma https fixe)
        return r.read()


def _get_json(path: str, params: dict | None, http_get: Callable[[str], bytes], bases=BASES, retries: int = 3):
    q = ("?" + urllib.parse.urlencode(params)) if params else ""
    last: Exception | None = None
    for base in bases:
        for attempt in range(retries):
            try:
                data = json.loads(http_get(f"{base}{path}{q}").decode("utf-8"))
                if isinstance(data, dict) and "code" in data and "msg" in data:
                    raise UniverseError(f"Binance : {data['msg']}")
                return data
            except urllib.error.HTTPError as e:
                if e.code in (418, 429):
                    time.sleep(min(float(e.headers.get("Retry-After", 2 * (attempt + 1)) or 2), 30) * RETRY_SCALE)
                    last = e
                    continue
                if e.code == 451:  # indisponible dans cette région : on essaie l'autre serveur
                    last = e
                    break
                if 500 <= e.code < 600:
                    time.sleep(1.5 * (attempt + 1) * RETRY_SCALE)
                    last = e
                    continue
                raise UniverseError(f"Binance a répondu HTTP {e.code}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                last = e
                time.sleep(1.0 * (attempt + 1) * RETRY_SCALE)
    raise UniverseError(f"Impossible de joindre Binance ({last}). Vérifiez la connexion Internet ou un éventuel blocage réseau.")


def list_usdt_markets(top: int = 100, http_get: Callable[[str], bytes] = _http_get, exclude: frozenset = EXCLUDED_BASES, min_quote_volume: float = 0.0,
                      quotes: tuple = ("USDT",), dedupe_base: bool = True) -> list[dict]:
    """Les `top` marchés au comptant les plus échangés sur 24 h (en monnaie de cotation).

    `quotes` : monnaies de cotation acceptées, par ordre de priorité. `dedupe_base` : une même crypto cotée en plusieurs monnaies (BTCUSDT, BTCUSDC…)
    ne compte QU'UNE fois (la première monnaie de la liste) : ce sont des séries presque identiques, les garder toutes gonflerait artificiellement
    le nombre de marchés indépendants. Les paires cotées en BTC ou en ETH sont des prix RELATIFS : à n'utiliser qu'en connaissance de cause.
    """
    quotes = tuple(q.upper() for q in quotes)
    tickers = _get_json("/api/v3/ticker/24hr", None, http_get)
    rows = []
    for t_ in tickers:
        sym = str(t_.get("symbol", "")) if isinstance(t_, dict) else ""
        for q in sorted(quotes, key=len, reverse=True):
            if sym.endswith(q) and len(sym) > len(q):
                rows.append((t_, sym[: -len(q)], q))
                break
    bases = {b for _, b, _ in rows}
    out = []
    for t_, base, q in rows:
        if base in exclude or not base:
            continue
        if re.fullmatch(r"[A-Z0-9]+(UP|DOWN|BULL|BEAR)", base) and any(base.endswith(s) and base[: -len(s)] in bases for s in ("UP", "DOWN", "BULL", "BEAR")):
            continue  # jeton à effet de levier (BTCUP, ETHDOWN…) ; « JUP » reste car « J » n'est pas un marché
        qv = float(t_.get("quoteVolume") or 0.0)
        if qv <= 0 or qv < min_quote_volume:
            continue
        out.append({"symbol": t_["symbol"], "base": base, "quote": q, "quote_volume_24h": qv})
    if dedupe_base:
        best: dict[str, dict] = {}
        for r in out:
            cur = best.get(r["base"])
            if cur is None or quotes.index(r["quote"]) < quotes.index(cur["quote"]):
                best[r["base"]] = r
        out = list(best.values())
    # classement : monnaie prioritaire d'abord n'a pas de sens entre monnaies de valeurs différentes ; on classe par volume DANS chaque monnaie, puis monnaies par priorité
    out.sort(key=lambda r: (quotes.index(r["quote"]), -r["quote_volume_24h"]))
    return out[:top]


def fetch_klines(symbol: str, interval: str = "1d", http_get: Callable[[str], bytes] = _http_get, now_ms: int | None = None, pause: float = 0.12,
                 progress: Callable[[str], None] | None = None) -> list[list]:
    """Tout l'historique d'un symbole pour la durée de barre demandée, SANS la bougie en cours (non terminée)."""
    if interval not in INTERVAL_MS:
        raise UniverseError(f"durée de barre « {interval} » non prise en charge (disponibles : {', '.join(INTERVAL_MS)})")
    step = INTERVAL_MS[interval]
    now_ms = int(time.time() * 1000) if now_ms is None else now_ms
    rows: dict[int, list] = {}
    start, pages = 0, 0
    while True:
        page = _get_json("/api/v3/klines", {"symbol": symbol, "interval": interval, "startTime": int(start), "limit": LIMIT}, http_get)
        pages += 1
        if not page:
            break
        for r in page:
            rows[int(r[0])] = r
        nxt = int(page[-1][0]) + step
        if len(page) < LIMIT or nxt > now_ms or pages > 2000:
            break
        start = nxt
        time.sleep(pause)
    ordered = [rows[k] for k in sorted(rows)]
    return [r for r in ordered if int(r[6]) < now_ms]


def fetch_daily(symbol: str, http_get: Callable[[str], bytes] = _http_get, now_ms: int | None = None, pause: float = 0.12, progress: Callable[[str], None] | None = None) -> list[list]:
    """Tout l'historique quotidien d'un symbole, sans la bougie du jour (non terminée)."""
    return fetch_klines(symbol, "1d", http_get, now_ms, pause, progress)


def import_klines(store, symbol: str, rows: list[list], interval: str = "1d", market: str | None = None) -> dict:
    """Écrit les bougies dans un fichier temporaire puis les importe par la procédure habituelle (empreinte SHA-256, manifeste, audit)."""
    from .real_data import audit_dataset, ingest, write_data_audit

    store = pathlib.Path(store)
    market = market or MARKET_FOR_INTERVAL[interval]
    with tempfile.TemporaryDirectory(prefix="mmlab_dl_") as tmp:
        last = datetime.fromtimestamp(int(rows[-1][0]) / 1000, timezone.utc).strftime("%Y%m%d%H%M")
        path = pathlib.Path(tmp) / f"{symbol}_{interval}_{last}.csv"
        path.write_text("".join(",".join(str(x) for x in r) + "\n" for r in rows), encoding="utf-8", newline="\n")
        res = ingest(path, symbol, market, "binance_klines", SOURCE_TEXT.replace("1d", interval), LICENSE_TEXT, store)
        audit = audit_dataset(res["dataset"], res["manifest"])
        write_data_audit(store / "audit" / symbol, [audit])
    return {"symbol": symbol, "n_bars": len(rows), "verdict": audit["verdict"]}


def is_fresh(store, symbol: str, now_ms: int, fresh_ms: float) -> int | None:
    """Nombre de barres du marché déjà importé si sa dernière barre est assez récente, sinon None."""
    mf = pathlib.Path(store) / "manifests" / f"{symbol}.json"
    if not mf.exists():
        return None
    try:
        m = json.loads(mf.read_text(encoding="utf-8"))
        end = datetime.fromisoformat(m["dataset"]["end"]).timestamp() * 1000
        return int(m["dataset"]["n_rows"]) if now_ms - end <= fresh_ms else None
    except (OSError, ValueError, KeyError):
        return None


def build_universe(store, top: int = 100, symbols: list[str] | None = None, http_get: Callable[[str], bytes] = _http_get, now_ms: int | None = None, min_bars: int = 160,
                   refresh_days: float = 2.0, progress: Callable[[str], None] | None = None, pause: float = 0.12, interval: str = "1d", market: str | None = None,
                   quotes: tuple = ("USDT",), dedupe_base: bool = True) -> dict:
    """Télécharge et importe les marchés dans `store` (même procédure que l'interface). Reprend là où elle s'est arrêtée : un marché déjà à jour est sauté."""
    store = pathlib.Path(store)
    now_ms = int(time.time() * 1000) if now_ms is None else now_ms
    say = progress or (lambda m: None)
    if symbols:
        listing = [{"symbol": s.upper(), "base": s.upper().removesuffix("USDT"), "quote_volume_24h": None} for s in symbols]
    else:
        say(f"Liste des {top} marchés les plus échangés…")
        listing = list_usdt_markets(top, http_get, quotes=quotes, dedupe_base=dedupe_base)
    fresh_ms = refresh_days * DAY_MS
    report = {"requested": len(listing), "imported": [], "fresh": [], "too_short": [], "failed": [], "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "interval": interval, "source": SOURCE_TEXT.replace("1d", interval),
              "survivorship_note": "univers = marchés les plus échangés AUJOURD'HUI : biais du survivant probable, résultats plausiblement embellis"}
    for i, m in enumerate(listing, start=1):
        sym = m["symbol"]
        if is_fresh(store, sym, now_ms, fresh_ms) is not None:
            report["fresh"].append(sym)
            say(f"[{i}/{len(listing)}] {sym} : déjà à jour")
            continue
        say(f"[{i}/{len(listing)}] {sym} : téléchargement")
        try:
            rows = fetch_klines(sym, interval, http_get, now_ms, pause)
        except UniverseError as exc:
            report["failed"].append({"symbol": sym, "error": str(exc)})
            continue
        if len(rows) < min_bars:
            report["too_short"].append({"symbol": sym, "n_bars": len(rows)})
            continue
        try:
            report["imported"].append(import_klines(store, sym, rows, interval, market))
        except Exception as exc:  # noqa: BLE001  (un marché défectueux n'arrête pas les autres)
            report["failed"].append({"symbol": sym, "error": f"{type(exc).__name__} : {exc}"})
    report["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    store.mkdir(parents=True, exist_ok=True)
    (store / "universe_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return report
