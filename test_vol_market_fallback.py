import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from app.vol_strategies import market


def _raw_chain(spot=26000.0):
    oc = {}
    for k in range(25500, 26550, 50):
        ce = max(spot - k, 0) + 120
        pe = max(k - spot, 0) + 120
        oc[f"{k}.000000"] = {"ce": {"last_price": ce, "implied_volatility": 12.0, "security_id": f"{k}C", "top_bid_price": ce - 0.5, "top_ask_price": ce + 0.5},
                             "pe": {"last_price": pe, "implied_volatility": 12.0, "security_id": f"{k}P", "top_bid_price": pe - 0.5, "top_ask_price": pe + 0.5}}
    return {"last_price": spot, "oc": oc}


class FallbackTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        for target, value in [
            ("SNAPSHOT_FILE", Path(self.tmp.name) / "snap.json"),
            ("data_feed_client", AsyncMock(return_value=object())),
            ("realized_vol", AsyncMock(return_value=(0.1, 0.1))),
            ("_events_until", AsyncMock(return_value=[])),
        ]:
            p = patch.object(market, target, value)
            p.start()
            self.addCleanup(p.stop)
        market._snapshot_saved_at.clear()

    def test_friendly_messages(self):
        self.assertIn("temporarily down", market.friendly_data_error(RuntimeError("502 Server Error: Bad Gateway for url")))
        self.assertIn("token", market.friendly_data_error(RuntimeError("401 Client Error")))
        self.assertIn("timed out", market.friendly_data_error(asyncio.TimeoutError()))

    def test_friendly_messages_use_dhan_error_code(self):
        not_subscribed = 'Dhan data API optionchain HTTP 400: {"data":{"806":"Data APIs not Subscribed"},"status":"failed"}'
        self.assertIn("not subscribed to Data APIs", market.friendly_data_error(RuntimeError(not_subscribed)))
        rate = 'HTTP 429: {"errorCode":"DH-904","errorMessage":"Too many requests"}'
        self.assertIn("rate-limited", market.friendly_data_error(RuntimeError(rate)))
        expired = 'HTTP 401: {"errorCode":"DH-901","errorMessage":"Access token is invalid or expired"}'
        self.assertIn("access token", market.friendly_data_error(RuntimeError(expired)))
        self.assertNotIn("not subscribed", market.friendly_data_error(RuntimeError("security 18060 failed")))

    async def test_live_success_saves_then_outage_uses_snapshot(self):
        with patch.object(market, "_live_chains", AsyncMock(return_value=(["2099-01-06"], {"2099-01-06": _raw_chain()}))):
            live = await market.load_context("NIFTY")
        self.assertEqual(live.data_source, "live")
        self.assertTrue(market.SNAPSHOT_FILE.exists())
        with patch.object(market, "_live_chains", AsyncMock(side_effect=RuntimeError("502 Server Error: Bad Gateway"))):
            stale = await market.load_context("NIFTY")
        self.assertTrue(stale.stale)
        self.assertIn("temporarily down", stale.data_notice)
        self.assertEqual(stale.spot, 26000.0)

    async def test_outage_without_snapshot_gives_friendly_error(self):
        with patch.object(market, "_live_chains", AsyncMock(side_effect=RuntimeError("502 Server Error: Bad Gateway"))):
            with self.assertRaises(HTTPException) as cm:
                await market.load_context("NIFTY")
        self.assertEqual(cm.exception.status_code, 503)
        self.assertIn("temporarily down", cm.exception.detail)

    async def test_expired_snapshot_is_not_used(self):
        market.SNAPSHOT_FILE.write_text(json.dumps({"NIFTY": {"saved_at": "x", "expiries": ["2020-01-02"], "chains": {"2020-01-02": _raw_chain()}}}))
        with patch.object(market, "_live_chains", AsyncMock(side_effect=RuntimeError("502"))):
            with self.assertRaises(HTTPException):
                await market.load_context("NIFTY")


class StalePlacementTests(unittest.TestCase):
    def test_place_refused_on_saved_prices(self):
        from app.vol_strategies import routes, service
        from test_vol_strategies import make_ctx

        ctx = make_ctx()
        ctx.data_source, ctx.data_as_of, ctx.data_notice = "saved", "2026-12-24T15:29", "Dhan down."
        pv = service.build_preview(ctx, "iron_fly", {})
        app = FastAPI()
        routes.register_routes(app)
        with patch.object(service, "preview", AsyncMock(return_value=(pv, ctx))), \
             patch.object(service, "execute", AsyncMock()) as execute:
            r = TestClient(app).post("/api/vol-strategies/place", json={
                "strategy": "iron_fly", "symbol": "NIFTY", "params": {}, "mode": "simulate", "confirm": True,
                "fingerprint": pv["fingerprint"], "accepted_max_loss": pv["metrics"]["max_loss"]})
        self.assertEqual(r.status_code, 409)
        execute.assert_not_called()
        self.assertTrue(pv["warnings"][0].startswith("Live prices unavailable"))


if __name__ == "__main__":
    unittest.main()
