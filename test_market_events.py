import unittest
from datetime import date, datetime
from unittest.mock import AsyncMock, patch

from app.market_events import calendar, news, routes


class CuratedEventTests(unittest.TestCase):
    def test_fomc_decision_converted_to_ist_next_day(self):
        events = calendar.curated_events(date(2027, 1, 26), date(2027, 1, 28))
        fomc = [e for e in events if e["category"] == "fed"]
        # 2:00 PM EST on 27-Jan == 00:30 IST on 28-Jan
        self.assertEqual([(e["date"], e["time_ist"]) for e in fomc], [("2027-01-28", "00:30")])

    def test_fomc_during_us_daylight_saving(self):
        events = calendar.curated_events(date(2027, 3, 17), date(2027, 3, 17))
        self.assertEqual([(e["date"], e["time_ist"]) for e in events if e["category"] == "fed"],
                         [("2027-03-17", "23:30")])

    def test_strategy_meeting_is_low_impact(self):
        events = calendar.curated_events(date(2027, 10, 27), date(2027, 10, 28))
        fed = [e for e in events if e["category"] == "fed"]
        self.assertEqual(len(fed), 1)
        self.assertEqual(fed[0]["impact"], "low")

    def test_rbi_and_budget_in_window(self):
        events = calendar.curated_events(date(2027, 1, 31), date(2027, 2, 6))
        cats = {(e["category"], e["date"]) for e in events}
        self.assertIn(("budget", "2027-02-01"), cats)
        self.assertIn(("rbi", "2027-02-05"), cats)

    def test_india_cpi_weekend_moves_to_monday(self):
        # 12-Jun-2027 is a Saturday
        events = calendar.curated_events(date(2027, 6, 1), date(2027, 6, 30))
        cpi = [e["date"] for e in events if e["title"] == "India CPI inflation"]
        self.assertEqual(cpi, ["2027-06-14"])

    def test_india_cpi_across_year_boundary(self):
        events = calendar.curated_events(date(2026, 12, 25), date(2027, 1, 20))
        cpi = [e["date"] for e in events if e["title"] == "India CPI inflation"]
        self.assertEqual(cpi, ["2027-01-12"])


class FeedParsingTests(unittest.TestCase):
    def test_forexfactory_keeps_usd_high_medium_in_ist(self):
        items = [
            {"title": "Non-Farm Employment Change", "country": "USD", "date": "2027-01-08T08:30:00-05:00",
             "impact": "High", "forecast": "150K", "previous": "120K"},
            {"title": "ADP Weekly", "country": "USD", "date": "2027-01-08T08:15:00-05:00", "impact": "Low"},
            {"title": "ECB Rate", "country": "EUR", "date": "2027-01-08T08:30:00-05:00", "impact": "High"},
        ]
        out = calendar.parse_forexfactory(items, date(2027, 1, 1), date(2027, 1, 31))
        self.assertEqual(len(out), 1)
        self.assertEqual((out[0]["date"], out[0]["time_ist"], out[0]["impact"]), ("2027-01-08", "19:00", "high"))
        self.assertEqual(out[0]["detail"], "Forecast 150K · Prev 120K")

    def test_results_filtered_to_index_constituents_and_deduped(self):
        rows = [
            {"symbol": "TCS", "company": "Tata Consultancy", "purpose": "Financial Results", "date": "12-Jan-2027"},
            {"symbol": "TCS", "company": "Tata Consultancy", "purpose": "Financial Results/Dividend", "date": "12-Jan-2027"},
            {"symbol": "TITAN", "company": "Titan", "purpose": "Financial Results", "date": "14-Jan-2027"},
            {"symbol": "SMALLCO", "company": "Small", "purpose": "Financial Results", "date": "12-Jan-2027"},
            {"symbol": "INFY", "company": "Infosys", "purpose": "Dividend", "date": "13-Jan-2027"},
        ]
        out = calendar.parse_results(rows, {"TCS", "TITAN", "INFY"}, date(2027, 1, 1), date(2027, 1, 31))
        self.assertEqual([(e["title"], e["impact"]) for e in out],
                         [("TCS results", "high"), ("TITAN results", "medium")])


class NewsRankingTests(unittest.TestCase):
    NOW = calendar.IST.localize(datetime(2027, 1, 10, 12, 0))

    def _art(self, title, hours_ago=1, source="economictimes"):
        ts = self.NOW.timestamp() - hours_ago * 3600
        pub = datetime.fromtimestamp(ts, calendar.IST).strftime("%a, %d %b %Y %H:%M:%S %z")
        return {"title": title, "description": "", "link": "x", "source": source, "pub_date": pub}

    def test_policy_news_kept_stock_tips_and_old_news_dropped(self):
        ranked = news.rank_headlines([
            self._art("Stocks to buy today: 5 picks for Nifty traders"),
            self._art("RBI keeps repo rate unchanged, Sensex rallies"),
            self._art("US Fed signals rate cut as inflation cools", hours_ago=5),
            self._art("RBI policy: what changed", hours_ago=30),
        ], now=self.NOW)
        titles = [a["title"] for a in ranked]
        self.assertEqual(sorted(titles), [
            "RBI keeps repo rate unchanged, Sensex rallies",
            "US Fed signals rate cut as inflation cools",
        ])
        fed = next(a for a in ranked if a["title"].startswith("US Fed"))
        self.assertEqual(fed["region"], "US")

    def test_near_duplicate_headlines_collapsed(self):
        ranked = news.rank_headlines([
            self._art("Crude oil prices surge after OPEC output cut", source="livemint"),
            self._art("Crude oil prices surge after OPEC+ output cut", source="ndtv"),
        ], now=self.NOW)
        self.assertEqual(len(ranked), 1)


class AggregatorTests(unittest.IsolatedAsyncioTestCase):
    async def test_failed_source_reported_without_breaking_others(self):
        with patch.object(calendar, "fetch_us_events", AsyncMock(side_effect=RuntimeError("ff down"))), \
             patch.object(calendar, "fetch_results", AsyncMock(return_value=[])), \
             patch.object(calendar, "fetch_holidays", AsyncMock(return_value=[])), \
             patch.object(news, "fetch_top_news", AsyncMock(return_value=[{"title": "n"}])):
            out = await routes.build_market_events(days=7)
        self.assertFalse(out["sources"]["us_data"]["ok"])
        self.assertEqual(out["sources"]["us_data"]["error"], "ff down")
        self.assertTrue(out["sources"]["results"]["ok"])
        self.assertEqual(out["news"], [{"title": "n"}])


if __name__ == "__main__":
    unittest.main()
