import math
import unittest
from datetime import date

from app.vol_concepts import iv_history, service
from app.vol_strategies.pricing import bs_price
from test_vol_strategies import SPOT, make_ctx


class IvHistoryTests(unittest.TestCase):
    def test_parse_expiry_formats(self):
        self.assertEqual(iv_history.parse_expiry("09APR26"), date(2026, 4, 9))
        self.assertEqual(iv_history.parse_expiry("26D17"), date(2026, 12, 17))
        self.assertEqual(iv_history.parse_expiry("26O08"), date(2026, 10, 8))
        self.assertEqual(iv_history.parse_expiry("26423"), date(2026, 4, 23))
        self.assertIsNone(iv_history.parse_expiry("26DEC"))

    def test_atm_iv_recovered_from_candles_and_expiry_day_skipped(self):
        d, exp = date(2026, 12, 15), "26D17"
        t = iv_history.years_to(date(2026, 12, 17), iv_history.IST.localize(
            __import__("datetime").datetime(2026, 12, 15, 15, 15)))
        rows = []
        for k in (25900.0, 26000.0, 26100.0):
            for opt in ("CE", "PE"):
                rows.append((exp, k, opt, bs_price(26000, k, t, 0.13, opt)))
        rows.append(("26D15", 26000.0, "CE", 5.0))  # stale series label → ignored (nearest label wins)
        self.assertAlmostEqual(iv_history.atm_iv_for_day(d, rows[:-1], date(2026, 12, 17)), 0.13, delta=0.005)
        self.assertIsNone(iv_history.atm_iv_for_day(d, rows[:-1], d))  # expiry day skipped

    def test_rank_and_percentile(self):
        series = {f"2026-{m:02d}-{dd:02d}": 0.10 + 0.001 * i
                  for i, (m, dd) in enumerate([(m, dd) for m in range(1, 7) for dd in range(1, 21)])}
        r = iv_history.rank_stats(0.16, series, date(2026, 12, 1))
        self.assertEqual(r["history_days"], 120)
        self.assertAlmostEqual(r["iv_rank"], round((0.16 - 0.10) / 0.119 * 100), delta=1)
        self.assertEqual(r["iv_percentile"], 50)
        self.assertIsNone(iv_history.rank_stats(0.16, {"2026-01-01": 0.1}, date(2026, 12, 1))["iv_rank"])


class EventRuleTests(unittest.TestCase):
    S, N = date(2027, 1, 27), date(2027, 1, 28)

    def test_session_event_blocks(self):
        ev = service.classify_events([{"date": "2027-01-27", "time_ist": "10:00", "title": "RBI", "impact": "high"}], self.S, self.N)
        self.assertEqual(ev["status"], "block")

    def test_after_close_and_pre_open_events_are_overnight(self):
        ev = service.classify_events([
            {"date": "2027-01-27", "time_ist": "19:00", "title": "US CPI", "impact": "high"},
            {"date": "2027-01-28", "time_ist": "00:30", "title": "FOMC", "impact": "high"},
            {"date": "2027-01-28", "time_ist": "11:00", "title": "Later", "impact": "high"},
            {"date": "2027-01-27", "time_ist": None, "title": "India CPI", "impact": "medium"},
        ], self.S, self.N)
        self.assertEqual(ev["status"], "caution")
        self.assertEqual([e["title"] for e in ev["overnight"]], ["US CPI", "FOMC"])
        self.assertEqual([e["title"] for e in ev["watch"]], ["India CPI"])

    def test_clear(self):
        self.assertEqual(service.classify_events([], self.S, self.N)["status"], "clear")


class SizingAndDecisionTests(unittest.TestCase):
    def test_sizing_numbers(self):
        ctx = make_ctx()
        s = service.sizing(ctx, 0.12)
        sigma = SPOT * 0.12 / math.sqrt(252)
        self.assertAlmostEqual(s["sigma_day_pts"], sigma, delta=0.1)
        self.assertAlmostEqual(s["stop_upper"] - SPOT, SPOT - s["stop_lower"], delta=0.2)
        self.assertGreater(s["loss_at_stop_per_lot"], 0)
        self.assertLess(s["loss_at_stop_per_lot"], s["credit_per_lot"])
        self.assertEqual(s["premium_stop_pts"] > s["straddle_credit_pts"], True)

    def test_decision_rules(self):
        clear = {"status": "clear", "message": "", "today": [], "overnight": []}
        block = {"status": "block", "message": "x", "today": [{"title": "RBI", "date": "d"}], "overnight": []}
        edge = {"status": "edge", "reasons": ["r"]}
        self.assertEqual(service.decide(edge, block, {"iv_percentile": 60}, 3)["action"], "DONT_SELL")
        self.assertEqual(service.decide({"status": "no_edge", "reasons": ["r"]}, clear, {"iv_percentile": 60}, 3)["action"], "DONT_SELL")
        full = service.decide(edge, clear, {"iv_percentile": 60}, 3)
        self.assertEqual((full["action"], full["size_factor"]), ("SELL", 1.0))
        self.assertEqual(service.decide({"status": "marginal", "reasons": []}, clear, {"iv_percentile": 60}, 3)["size_factor"], 0.5)
        self.assertEqual(service.decide(edge, clear, {"iv_percentile": 10}, 3)["action"], "SELL_SMALL")
        self.assertEqual(service.decide(edge, clear, {"iv_percentile": 60}, 0.3)["size_factor"], 0.5)

    def test_edge_verdict_bands(self):
        self.assertEqual(service.edge_verdict(0.12, 0.09, 60)["status"], "edge")
        self.assertEqual(service.edge_verdict(0.12, 0.12, 60)["status"], "marginal")
        self.assertEqual(service.edge_verdict(0.09, 0.12, 60)["status"], "no_edge")


if __name__ == "__main__":
    unittest.main()
