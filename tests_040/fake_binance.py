"""Faux serveur Binance pour tester la récupération et les campagnes SANS réseau : classement par volume, bougies paginées (1000 par page), bougie en cours incluse."""
import json
import urllib.error
import urllib.parse

import numpy as np

from mmlab.synthetic import make_asset

INTERVAL_MS = {"1d": 86_400_000, "4h": 14_400_000}
NOW = 1_735_732_800_000  # 2025-01-01 12:00 UTC


class FakeBinance:
    def __init__(self, lengths: dict, interval: str = "1d", signal: float = 0.0, seed: int = 3, now: int = NOW, on_klines=None):
        self.lengths = dict(lengths)
        self.interval, self.signal, self.seed, self.now = interval, signal, seed, now
        self.on_klines = on_klines  # rappel(symbole, n° de requête de ce symbole) : pour simuler pauses, plantages, pannes
        self.calls: list[str] = []
        self.klines_requests: dict[str, int] = {}
        self.step = INTERVAL_MS[interval]
        n_max = max(self.lengths.values()) + 5
        rng = np.random.default_rng(seed)
        bh = self.step / 3_600_000.0
        self.mkt = 0.025 * np.sqrt(bh / 24.0) * rng.standard_t(5, n_max) / np.sqrt(5.0 / 3.0)
        self._cache: dict[str, list] = {}

    def tickers(self):
        out = []
        for i, sym in enumerate(self.lengths):
            out.append({"symbol": sym, "quoteVolume": str(1e9 / (i + 1))})
        return out

    def _series(self, sym: str):
        if sym not in self._cache:
            n = self.lengths[sym]
            last_open = (self.now // self.step) * self.step - self.step  # dernière barre TERMINÉE
            t0 = last_open - (n - 1) * self.step
            idx = list(self.lengths).index(sym)
            df = make_asset(self.seed * 1000 + idx, n, "2020-01-01", reversal=self.signal, momentum=0.6 * self.signal, market_returns=self.mkt[-n:],
                            beta=0.6 + 0.1 * (idx % 7), bar_hours=self.step / 3_600_000.0)
            rows = []
            for i, r in enumerate(df.itertuples(index=False)):
                o = t0 + i * self.step
                rows.append([o, f"{r.open:.8f}", f"{r.high:.8f}", f"{r.low:.8f}", f"{r.close:.8f}", f"{r.volume:.3f}", o + self.step - 1, "1000.0", 10, "0", "0", "0"])
            o = last_open + self.step  # bougie en cours, non terminée
            rows.append([o, "1", "1", "1", "1", "1", o + self.step - 1, "1", 1, "0", "0", "0"])
            self._cache[sym] = rows
        return self._cache[sym]

    def __call__(self, url: str) -> bytes:
        self.calls.append(url)
        parsed = urllib.parse.urlparse(url)
        q = dict(urllib.parse.parse_qsl(parsed.query))
        if parsed.path.endswith("/ticker/24hr"):
            return json.dumps(self.tickers()).encode()
        if parsed.path.endswith("/klines"):
            sym = q["symbol"]
            self.klines_requests[sym] = self.klines_requests.get(sym, 0) + 1
            if self.on_klines is not None:
                self.on_klines(sym, self.klines_requests[sym])
            if sym not in self.lengths:
                raise urllib.error.URLError("pas de réseau pour ce symbole")
            assert q["interval"] == self.interval, (q["interval"], self.interval)
            rows = [r for r in self._series(sym) if r[0] >= int(q["startTime"])][: int(q["limit"])]
            return json.dumps(rows).encode()
        raise AssertionError(url)

    def pages(self, sym: str) -> int:
        return -(-(self.lengths[sym] + 1) // 1000)
