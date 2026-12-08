"""Reconnaissance du marché saisi : « Bitcoin », « prédis ETH demain », « BTC/USDT » → symbole Binance (BTCUSDT)."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

NAMES = {
    "bitcoin": "BTC", "btc": "BTC", "ethereum": "ETH", "ether": "ETH", "eth": "ETH", "solana": "SOL", "sol": "SOL",
    "ripple": "XRP", "xrp": "XRP", "cardano": "ADA", "ada": "ADA", "dogecoin": "DOGE", "doge": "DOGE",
    "litecoin": "LTC", "ltc": "LTC", "polkadot": "DOT", "dot": "DOT", "chainlink": "LINK", "link": "LINK",
    "avalanche": "AVAX", "avax": "AVAX", "tron": "TRX", "trx": "TRX", "bnb": "BNB", "stellar": "XLM", "xlm": "XLM",
    "cosmos": "ATOM", "atom": "ATOM", "uniswap": "UNI", "uni": "UNI", "toncoin": "TON", "ton": "TON",
    "shiba": "SHIB", "shib": "SHIB", "near": "NEAR", "aptos": "APT", "apt": "APT", "arbitrum": "ARB", "arb": "ARB",
    "filecoin": "FIL", "fil": "FIL", "algorand": "ALGO", "algo": "ALGO",
}
# Symboles qui sont aussi des mots courants : reconnus seulement s'ils sont écrits en MAJUSCULES (« SOL », « LINK »)
AMBIGUOUS = {"ton", "sol", "uni", "near", "fil", "dot", "apt", "link", "atom", "algo", "ada"}
MULTI = {"bitcoin cash": "BCH", "ethereum classic": "ETC", "binance coin": "BNB", "shiba inu": "SHIB"}
DISPLAY = {
    "BTC": "Bitcoin", "ETH": "Ethereum", "SOL": "Solana", "XRP": "XRP", "ADA": "Cardano", "DOGE": "Dogecoin", "LTC": "Litecoin",
    "DOT": "Polkadot", "LINK": "Chainlink", "AVAX": "Avalanche", "TRX": "TRON", "BNB": "BNB", "XLM": "Stellar", "ATOM": "Cosmos",
    "UNI": "Uniswap", "TON": "Toncoin", "SHIB": "Shiba Inu", "NEAR": "NEAR", "APT": "Aptos", "ARB": "Arbitrum", "FIL": "Filecoin",
    "ALGO": "Algorand", "BCH": "Bitcoin Cash", "ETC": "Ethereum Classic",
}
QUOTES = ("usdt", "usdc", "fdusd", "busd", "eur", "try", "brl", "gbp")
STOP = set("""
le la les un une des du de d l au aux et ou en sur pour par avec sans dans que qui quoi quel quelle quels quelles est es sont va vont
ce cet cette ces mon ma mes ton ta tes son sa ses notre nos votre vos leur leurs il elle on je tu nous vous ils elles
predis predire prediction predictions prevois prevoir analyse analyser analyses donne donner dis dire montre montrer fais faire
marche marches cours prix cryptomonnaie crypto monnaie monnaies actif actifs action actions etf forex demain aujourd hui jour jours
semaine mois monter monte hausse baisse baisser descendre baisse va-t il y a si plutot probablement stp svp merci please
the a an of for on to is will what how go up down price market predict forecast analyze analyse today tomorrow
""".split())


@dataclass(frozen=True)
class Asset:
    base: str
    quote: str
    symbol: str
    display: str
    guessed: bool = False  # vrai si le nom n'est pas dans la liste connue : à valider auprès de Binance

    def label(self) -> str:
        return f"{self.display} ({self.symbol})"


def _norm(text: str) -> str:
    t = unicodedata.normalize("NFKD", text)
    t = "".join(c for c in t if not unicodedata.combining(c))
    return t.lower().replace("’", "'")


def make_asset(base: str, quote: str = "USDT", guessed: bool = False) -> Asset:
    base, quote = base.upper(), quote.upper()
    return Asset(base, quote, base + quote, DISPLAY.get(base, base), guessed)


def extract_asset(text: str, default_quote: str = "USDT") -> Asset | None:
    """Retourne l'actif désigné par le texte, ou None. Le choix du marché reste à l'utilisateur : rien n'est deviné au hasard."""
    t = _norm(text or "").strip()
    if not t:
        return None
    # 1) paire explicite : BTC/USDT, btc-eur, "eth usdt"
    m = re.search(r"\b([a-z0-9]{2,10})\s*[/\-_ ]\s*(" + "|".join(QUOTES) + r")\b", t)
    if m and (m.group(1) in NAMES or m.group(1) not in STOP):
        return make_asset(NAMES.get(m.group(1), m.group(1)), m.group(2))
    tokens = re.findall(r"[a-z0-9]+", t)
    # 2) symbole collé : btcusdt
    for tok in tokens:
        m = re.fullmatch(r"([a-z0-9]{2,10}?)(" + "|".join(QUOTES) + r")", tok)
        if m and (m.group(1) in NAMES or len(m.group(1)) >= 3):
            return make_asset(NAMES.get(m.group(1), m.group(1)), m.group(2))
    # 3) noms composés, puis 4) noms et symboles connus
    joined = " ".join(tokens)
    for name, base in MULTI.items():
        if name in joined:
            return make_asset(base, default_quote)
    for tok in tokens:
        if tok in NAMES and (tok not in AMBIGUOUS or re.search(rf"\b{tok.upper()}\b", text or "")):
            return make_asset(NAMES[tok], default_quote)
    # 5) un seul mot inconnu : on le propose comme symbole, à valider en ligne
    cands = [tok for tok in tokens if tok not in STOP and re.fullmatch(r"[a-z][a-z0-9]{1,9}", tok)]
    if len(cands) == 1:
        return make_asset(cands[0], default_quote, guessed=True)
    return None


def safe_symbol(text: str) -> str:
    """Nom de symbole sûr pour un nom de fichier / dossier (importation CSV : SPY, AAPL, CAC40...)."""
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", (text or "").strip()).strip("._-")
    return (s[:24] or "DATA").upper()


def symbol_from_filename(stem: str) -> str:
    """« BTCUSDT_1d_20261120 » (fichier téléchargé par le logiciel) → BTCUSDT ; sinon nom de fichier nettoyé."""
    m = re.fullmatch(r"([A-Za-z0-9]+)_1d_\d{8}", stem or "")
    return safe_symbol(m.group(1) if m else stem)
