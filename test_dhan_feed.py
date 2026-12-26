import asyncio
import json
import struct
import time
import unittest

from app.api import routes
from app.data.dhan_feed import DhanLiveFeed, parse_packets


def ticker(seg: int, sid: int, ltp: float) -> bytes:
    return struct.pack("<BHBIfI", 2, 16, seg, sid, ltp, 0)


def prev_close(seg: int, sid: int, close: float) -> bytes:
    return struct.pack("<BHBIfI", 6, 16, seg, sid, close, 0)


def disconnect(code: int) -> bytes:
    return struct.pack("<BHBIH", 50, 10, 0, 0, code)


async def _no_creds():
    return None


class FakeWS:
    def __init__(self, messages):
        self.sent = []
        self._messages = list(messages)

    async def send(self, text):
        self.sent.append(json.loads(text))

    def __aiter__(self):
        return self

    async def __anext__(self):
        await asyncio.sleep(0.01)  # let the subscriber run first
        if not self._messages:
            raise StopAsyncIteration
        return self._messages.pop(0)


class ParsePacketsTests(unittest.TestCase):
    def test_concatenated_packets_and_segments(self):
        out = parse_packets(ticker(2, 52175, 101.25) + prev_close(0, 13, 26000.5) + ticker(8, 812345, 7.5))
        self.assertEqual([p["code"] for p in out], [2, 6, 2])
        self.assertEqual((out[0]["segment"], out[0]["security_id"]), ("NSE_FNO", "52175"))
        self.assertAlmostEqual(out[0]["ltp"], 101.25, places=2)
        self.assertNotIn("ltp", out[1])  # previous close must not be used as a live price
        self.assertEqual(out[2]["segment"], "BSE_FNO")

    def test_truncated_packet_is_ignored(self):
        self.assertEqual(parse_packets(ticker(2, 1, 5.0)[:12]), [])


class FeedTests(unittest.IsolatedAsyncioTestCase):
    async def test_pump_subscribes_and_records_prices(self):
        feed = DhanLiveFeed(_no_creds)
        feed.watch([("NSE_FNO", "52175"), ("BAD_SEG", "1"), ("NSE_FNO", "abc")])
        ws = FakeWS([ticker(2, 52175, 88.4), ticker(0, 13, 26010.0), disconnect(807)])
        feed.connected = True

        reason = await feed._pump(ws)

        self.assertEqual(reason, 807)
        subscribed = {(i["ExchangeSegment"], i["SecurityId"]) for m in ws.sent for i in m["InstrumentList"]}
        self.assertEqual(subscribed, {("NSE_FNO", "52175"), ("IDX_I", "13")})
        self.assertTrue(all(m["RequestCode"] == 15 for m in ws.sent))
        self.assertEqual(feed.get_ltp("NSE_FNO", "52175"), 88.4)

    async def test_prices_hidden_when_feed_not_live(self):
        feed = DhanLiveFeed(_no_creds)
        feed.connected = True
        feed.handle_message(ticker(2, 52175, 88.4))
        self.assertEqual(feed.get_ltp("NSE_FNO", "52175"), 88.4)

        feed.last_message_at = time.monotonic() - 120  # silent socket
        self.assertIsNone(feed.get_ltp("NSE_FNO", "52175"))

        feed.last_message_at = time.monotonic()
        feed.connected = False
        self.assertIsNone(feed.get_ltp("NSE_FNO", "52175"))


class ApplyLivePricesTests(unittest.TestCase):
    def payload(self):
        return {
            "status": "ok",
            "positions": [
                # Short straddle leg: sold 75 @ 100, broker last priced it at 95.
                {"account_id": 1, "exchange": "NSE_FNO", "symboltoken": "111", "net_qty": -75,
                 "sell_avg": 100.0, "cost_price": 100.0, "multiplier": 1, "ltp": 0.0,
                 "realised": 0.0, "unrealised": 375.0, "pnl": 375.0},
                # Closed leg: realised only, must not change.
                {"account_id": 1, "exchange": "NSE_FNO", "symboltoken": "222", "net_qty": 0,
                 "cost_price": 0.0, "realised": -500.0, "unrealised": 0.0, "pnl": -500.0},
                # Long hedge with no live tick yet: keeps broker numbers.
                {"account_id": 2, "exchange": "NSE_FNO", "symboltoken": "333", "net_qty": 75,
                 "buy_avg": 10.0, "cost_price": 0.0, "multiplier": 1,
                 "realised": 0.0, "unrealised": -75.0, "pnl": -75.0},
            ],
            "broker_day_pnl": {"realised": -500.0, "unrealised": 300.0, "total": -200.0},
            "accounts": [
                {"account_id": 1, "realised": -500.0, "unrealised": 375.0, "total": -125.0},
                {"account_id": 2, "realised": 0.0, "unrealised": -75.0, "total": -75.0},
            ],
        }

    def test_reprices_open_dhan_rows_and_rebuilds_totals(self):
        prices = {("NSE_FNO", "111"): 90.0}
        out = routes._apply_live_prices(self.payload(), lambda seg, sid: prices.get((seg, sid)), {"live": True})

        short = out["positions"][0]
        self.assertEqual((short["ltp"], short["unrealised"], short["pnl"]), (90.0, 750.0, 750.0))
        self.assertTrue(short["live"])
        self.assertEqual(out["positions"][2]["unrealised"], -75.0)
        self.assertEqual(out["accounts"][0]["total"], 250.0)
        self.assertEqual(out["accounts"][1]["total"], -75.0)
        self.assertEqual(out["broker_day_pnl"], {"realised": -500.0, "unrealised": 675.0, "total": 175.0})
        self.assertEqual(out["live"]["repriced"], 1)

    def test_falls_back_to_average_price_when_cost_missing(self):
        out = routes._apply_live_prices(self.payload(), lambda seg, sid: 12.0 if sid == "333" else None)
        self.assertEqual(out["positions"][2]["unrealised"], 150.0)  # 75 * (12 - 10)

    def test_no_live_prices_keeps_broker_payload(self):
        original = self.payload()
        out = routes._apply_live_prices(original, lambda seg, sid: None)
        self.assertEqual(out["broker_day_pnl"], original["broker_day_pnl"])
        self.assertEqual(out["positions"], original["positions"])
        self.assertEqual(out["live"]["repriced"], 0)


if __name__ == "__main__":
    unittest.main()
