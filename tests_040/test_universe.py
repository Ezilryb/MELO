"""Constitution de l'univers Binance : sélection, exclusions, bougie du jour écartée, reprise, secours de serveur (réseau SIMULÉ)."""
import json
import unittest
import urllib.error
import urllib.parse

import helpers040 as H
import numpy as np

from mmlab import universe as U
from mmlab.synthetic import make_asset

U.RETRY_SCALE = 0.0  # pas d'attente réelle entre tentatives dans les tests
NOW = 1_735_689_600_000 + 12 * 3_600_000  # 2025-01-01 12:00 UTC : la bougie du 1er janvier est encore ouverte


def _klines(sym: str, n: int, end_ms: int, incomplete: bool = True) -> list[list]:
    df = make_asset(abs(hash(sym)) % 10_000, n, "2021-01-01")
    rows = []
    t0 = end_ms - (n - 1) * U.DAY_MS
    for i, r in enumerate(df.itertuples(index=False)):
        o = t0 + i * U.DAY_MS
        rows.append([o, f"{r.open:.6f}", f"{r.high:.6f}", f"{r.low:.6f}", f"{r.close:.6f}", f"{r.volume:.3f}", o + U.DAY_MS - 1, "1000.0", 10, "0", "0", "0"])
    return rows


class FakeBinance:
    def __init__(self, lengths: dict[str, int], fail_first_base: bool = False):
        self.lengths = lengths
        self.calls = []
        self.fail_first_base = fail_first_base
        self.tickers = [{"symbol": "BTCUSDT", "quoteVolume": "9e9"}, {"symbol": "ETHUSDT", "quoteVolume": "5e9"}, {"symbol": "USDCUSDT", "quoteVolume": "8e9"},
                        {"symbol": "BTCUPUSDT", "quoteVolume": "4e9"}, {"symbol": "JUPUSDT", "quoteVolume": "3e9"}, {"symbol": "WBTCUSDT", "quoteVolume": "2e9"},
                        {"symbol": "DEADUSDT", "quoteVolume": "0"}, {"symbol": "BTCEUR", "quoteVolume": "7e9"}, {"symbol": "SHIBUSDT", "quoteVolume": "1e9"}]

    def __call__(self, url: str) -> bytes:
        self.calls.append(url)
        if self.fail_first_base and "api.binance.com" in url:
            raise urllib.error.HTTPError(url, 451, "Unavailable For Legal Reasons", {}, None)
        parsed = urllib.parse.urlparse(url)
        q = dict(urllib.parse.parse_qsl(parsed.query))
        if parsed.path.endswith("/ticker/24hr"):
            return json.dumps(self.tickers).encode()
        if parsed.path.endswith("/klines"):
            sym = q["symbol"]
            if sym not in self.lengths:
                raise urllib.error.URLError("pas de réseau pour ce symbole")
            n = self.lengths[sym]
            end = (NOW // U.DAY_MS) * U.DAY_MS  # ouverture de la bougie du jour : sa clôture est dans le futur
            rows = _klines(sym, n, end)
            start = int(q["startTime"])
            page = [r for r in rows if r[0] >= start][: int(q["limit"])]
            return json.dumps(page).encode()
        raise AssertionError(url)


class TestSelection(unittest.TestCase):
    def test_top_markets_exclude_stables_wrapped_and_leveraged_but_keep_lookalikes(self):
        out = U.list_usdt_markets(10, FakeBinance({}))
        names = [m["symbol"] for m in out]
        self.assertEqual(names, ["BTCUSDT", "ETHUSDT", "JUPUSDT", "SHIBUSDT"])  # classés par volume
        for banned in ("USDCUSDT", "BTCUPUSDT", "WBTCUSDT", "DEADUSDT", "BTCEUR"):
            self.assertNotIn(banned, names)
        self.assertEqual(len(U.list_usdt_markets(2, FakeBinance({}))), 2)


class TestBuild(unittest.TestCase):
    def test_import_drop_open_candle_report_and_resume(self):
        root = H.tmpdir()
        store = root / "store"
        api = FakeBinance({"BTCUSDT": 2300, "ETHUSDT": 1200, "JUPUSDT": 90, "SHIBUSDT": 700})
        rep = U.build_universe(store, top=4, http_get=api, now_ms=NOW, pause=0)
        self.assertEqual(sorted(i["symbol"] for i in rep["imported"]), ["BTCUSDT", "ETHUSDT", "SHIBUSDT"])
        self.assertEqual([t["symbol"] for t in rep["too_short"]], ["JUPUSDT"])  # trop court pour participer : signalé, pas ignoré
        self.assertEqual(rep["failed"], [])
        self.assertIn("survivant", rep["survivorship_note"])
        m = json.loads((store / "manifests" / "BTCUSDT.json").read_text(encoding="utf-8"))
        self.assertEqual(m["market"], "crypto")
        self.assertEqual(m["dataset"]["n_rows"], 2299)  # 2300 bougies, la dernière (ouverte) écartée
        self.assertTrue((store / "audit" / "BTCUSDT").exists())
        self.assertTrue((store / "universe_report.json").exists())
        # pagination : 2299 bougies demandent plus d'une page de 1000
        self.assertGreaterEqual(len([c for c in api.calls if "klines" in c and "BTCUSDT" in c]), 3)
        # reprise : les marchés à jour ne sont pas retéléchargés
        api2 = FakeBinance({"BTCUSDT": 2300, "ETHUSDT": 1200, "SHIBUSDT": 700, "JUPUSDT": 90})
        rep2 = U.build_universe(store, top=4, http_get=api2, now_ms=NOW, pause=0)
        self.assertEqual(sorted(rep2["fresh"]), ["BTCUSDT", "ETHUSDT", "SHIBUSDT"])
        self.assertEqual(rep2["imported"], [])

    def test_a_failing_market_does_not_stop_the_others(self):
        root = H.tmpdir()
        api = FakeBinance({"BTCUSDT": 400, "SHIBUSDT": 400})  # ETH et JUP : erreur réseau
        rep = U.build_universe(root / "store", top=4, http_get=api, now_ms=NOW, pause=0)
        self.assertEqual(sorted(i["symbol"] for i in rep["imported"]), ["BTCUSDT", "SHIBUSDT"])
        self.assertEqual(sorted(f["symbol"] for f in rep["failed"]), ["ETHUSDT", "JUPUSDT"])

    def test_region_blocked_server_falls_back_to_the_data_mirror(self):
        root = H.tmpdir()
        api = FakeBinance({"BTCUSDT": 300}, fail_first_base=True)
        rep = U.build_universe(root / "store", symbols=["BTCUSDT"], http_get=api, now_ms=NOW, pause=0)
        self.assertEqual([i["symbol"] for i in rep["imported"]], ["BTCUSDT"])
        self.assertTrue(any("data-api.binance.vision" in c for c in api.calls))

    def test_total_network_failure_is_reported_in_plain_language(self):
        def dead(url):
            raise urllib.error.URLError("hors ligne")

        with self.assertRaises(U.UniverseError) as cm:
            U.list_usdt_markets(5, dead)
        self.assertIn("Impossible de joindre Binance", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
