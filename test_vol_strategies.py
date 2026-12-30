import unittest
from datetime import date, datetime
from unittest.mock import patch

from fastapi import HTTPException

from app.vol_strategies import analytics, service
from app.vol_strategies.context import IST, ExpiryChain, FutureQuote, MarketContext, Quote
from app.vol_strategies.pricing import bs_greeks, bs_price, implied_vol

NOW = IST.localize(datetime(2027, 1, 4, 10, 0))
SPOT = 26000.0
LOT = 65


def _chain(expiry: date, base_iv: float, skew: float = 0.0) -> ExpiryChain:
    t = (datetime.combine(expiry, datetime.min.time()).replace(hour=15, minute=30) - NOW.replace(tzinfo=None)).total_seconds() / (365 * 86400)
    strikes = {}
    for k in range(24000, 28050, 50):
        k = float(k)
        iv = base_iv + skew * max(0.0, (SPOT - k) / SPOT) * 10
        strikes[k] = {opt: Quote(ltp=round(bs_price(SPOT, k, t, iv, opt), 2), iv=iv, security_id=f"{int(k)}{opt}")
                      for opt in ("CE", "PE")}
    return ExpiryChain(expiry=expiry, strikes=strikes)


def make_ctx(*, next_expiry=True, skew=0.0, rv=0.12, events=None, future=False) -> MarketContext:
    exps = [_chain(date(2027, 1, 12), 0.12, skew)]
    if next_expiry:
        exps.append(_chain(date(2027, 1, 19), 0.11, skew))
    fut = FutureQuote("F1", "NIFTY-Jan2027-FUT", date(2027, 1, 28), SPOT, LOT) if future else None
    return MarketContext(symbol="NIFTY", spot=SPOT, lot_size=LOT, strike_interval=50, exchange="NFO", now=NOW,
                         expiries=exps, rv10=rv, rv20=rv, events=events or [], future=fut)


def preview(strategy, params=None, **ctx_kw):
    ctx = make_ctx(**ctx_kw)
    return service.build_preview(ctx, strategy, params or {}), ctx


class PricingTests(unittest.TestCase):
    def test_put_call_parity_and_iv_round_trip(self):
        import math
        c, p = bs_price(26000, 26100, 0.05, 0.13, "CE"), bs_price(26000, 26100, 0.05, 0.13, "PE")
        self.assertAlmostEqual(c - p, 26000 - 26100 * math.exp(-0.065 * 0.05), places=6)
        self.assertAlmostEqual(implied_vol(c, 26000, 26100, 0.05, "CE"), 0.13, places=4)

    def test_greeks_signs(self):
        g = bs_greeks(26000, 26000, 0.02, 0.12, "PE")
        self.assertLess(g["delta"], 0)
        self.assertGreater(g["gamma"], 0)
        self.assertLess(g["theta"], 0)


class BuilderTests(unittest.TestCase):
    def test_iron_fly_max_loss_is_wing_minus_credit(self):
        pv, _ = preview("iron_fly", {"lots": 2})
        legs, m = pv["legs"], pv["metrics"]
        self.assertEqual([l["side"] for l in legs], ["BUY", "BUY", "SELL", "SELL"])
        short = next(l for l in legs if l["side"] == "SELL")["strike"]
        lp = next(l for l in legs if l["side"] == "BUY" and l["option_type"] == "PE")["strike"]
        lc = next(l for l in legs if l["side"] == "BUY" and l["option_type"] == "CE")["strike"]
        qty = 2 * LOT
        credit = m["net_premium"]
        self.assertGreater(credit, 0)
        worst_wing = max(short - lp, lc - short)
        self.assertAlmostEqual(m["max_loss"], -(worst_wing * qty - credit), delta=qty)
        self.assertAlmostEqual(m["max_profit"], credit, delta=qty)
        self.assertFalse(m["max_loss_unlimited"] or m["max_profit_unlimited"])
        self.assertEqual(len(m["breakevens"]), 2)

    def test_iron_condor_shorts_are_otm_and_inside_wings(self):
        pv, _ = preview("iron_fly", {"variant": "iron_condor", "short_sigma": 0.5, "wing_sigma": 1.5})
        s = {(l["side"], l["option_type"]): l["strike"] for l in pv["legs"]}
        self.assertLess(s[("BUY", "PE")], s[("SELL", "PE")])
        self.assertLess(s[("SELL", "PE")], SPOT)
        self.assertGreater(s[("SELL", "CE")], SPOT)
        self.assertLess(s[("SELL", "CE")], s[("BUY", "CE")])

    def test_event_straddle_loss_is_debit_profit_unlimited(self):
        pv, _ = preview("event_straddle", events=[{"date": "2027-01-08", "title": "RBI", "impact": "high"}])
        m = pv["metrics"]
        self.assertTrue(m["max_profit_unlimited"])
        self.assertAlmostEqual(m["max_loss"], m["net_premium"], delta=LOT)
        self.assertEqual(m["premium_type"], "debit")

    def test_put_backspread_has_limited_loss_and_open_downside_profit(self):
        pv, _ = preview("put_backspread", {"buy_multiplier": 2})
        m = pv["metrics"]
        buy = next(l for l in pv["legs"] if l["side"] == "BUY")
        sell = next(l for l in pv["legs"] if l["side"] == "SELL")
        self.assertEqual(buy["quantity"], 2 * sell["quantity"])
        self.assertTrue(m["max_profit_unlimited"])
        self.assertFalse(m["max_loss_unlimited"])
        expected = -((sell["strike"] - buy["strike"]) * sell["quantity"]) + m["net_premium"]
        self.assertAlmostEqual(m["max_loss"], expected, delta=LOT)

    def test_risk_reversal_flags_unlimited_loss(self):
        pv, _ = preview("skew", {"variant": "risk_reversal"}, skew=0.02)
        self.assertTrue(pv["metrics"]["max_loss_unlimited"])
        self.assertIsNone(pv["metrics"]["max_loss"])
        self.assertTrue(any("Unlimited" in w for w in pv["warnings"]))
        self.assertGreater(pv["extra"]["skew_vol_pts"], 0)

    def test_calendar_needs_next_expiry_and_is_estimated(self):
        with self.assertRaises(HTTPException) as cm:
            preview("calendar", next_expiry=False)
        self.assertEqual(cm.exception.status_code, 422)
        pv, _ = preview("calendar", {"option_type": "BOTH"})
        self.assertEqual(len(pv["legs"]), 4)
        self.assertTrue(pv["metrics"]["estimated"])
        self.assertFalse(pv["metrics"]["max_loss_unlimited"])
        self.assertLess(pv["metrics"]["max_loss"], 0)

    def test_invalid_params_rejected(self):
        with self.assertRaises(HTTPException) as cm:
            preview("iron_fly", {"lots": 0})
        self.assertEqual(cm.exception.status_code, 422)

    def test_expected_pnl_shows_edge_when_iv_exceeds_realized(self):
        fly = preview("iron_fly", rv=0.08)[0]["metrics"]
        self.assertGreater(fly["expected_pnl_rv"], 0)
        self.assertGreater(fly["expected_pnl_rv"], fly["expected_pnl_iv"])
        self.assertEqual(fly["expected_pnl_after_charges"], fly["expected_pnl_rv"] - fly["charges_round_trip"])
        straddle = preview("event_straddle", rv=0.08)[0]["metrics"]
        self.assertLess(straddle["expected_pnl_rv"], 0)

    def test_expected_pnl_near_zero_when_realized_matches_implied(self):
        m = preview("iron_fly", rv=0.12)[0]["metrics"]
        self.assertLess(abs(m["expected_pnl_rv"]), 0.1 * m["max_profit"])


class SignalTests(unittest.TestCase):
    def test_iron_fly_blocked_by_high_impact_event(self):
        ctx = make_ctx(rv=0.12, events=[{"date": "2027-01-08", "title": "RBI policy", "impact": "high"}])
        sig = service.signals(ctx)
        self.assertEqual(sig["iron_fly"]["verdict"], "unfavorable")
        self.assertEqual(sig["event_straddle"]["verdict"], "favorable")
        inflated = service.signals(make_ctx(rv=0.08, events=ctx.events))
        self.assertEqual(inflated["event_straddle"]["verdict"], "neutral")

    def test_rich_iv_favours_selling_and_disfavours_gamma_scalp(self):
        sig = service.signals(make_ctx(rv=0.08))
        self.assertEqual(sig["iron_fly"]["verdict"], "favorable")
        self.assertEqual(sig["gamma_scalp"]["verdict"], "unfavorable")


class PlacementGuardTests(unittest.IsolatedAsyncioTestCase):
    def test_fingerprint_mismatch_and_worse_loss_rejected(self):
        pv, _ = preview("iron_fly")
        with self.assertRaises(HTTPException) as cm:
            service.check_against_preview(pv, "something-else", pv["metrics"]["max_loss"], False)
        self.assertEqual(cm.exception.status_code, 409)
        with self.assertRaises(HTTPException):
            service.check_against_preview(pv, pv["fingerprint"], pv["metrics"]["max_loss"] * 0.5, False)
        service.check_against_preview(pv, pv["fingerprint"], pv["metrics"]["max_loss"], False)

    def test_unlimited_loss_requires_explicit_acceptance(self):
        pv, _ = preview("skew", {"variant": "risk_reversal"}, skew=0.02)
        with self.assertRaises(HTTPException):
            service.check_against_preview(pv, pv["fingerprint"], None, False)
        service.check_against_preview(pv, pv["fingerprint"], None, True)

    async def test_simulate_never_touches_a_broker(self):
        pv, _ = preview("iron_fly")
        with patch("app.api.routes._find_broker_for_account_id") as find:
            results, account = await service.execute(pv["legs"], symbol="NIFTY", exchange="NFO", mode="simulate", account_id=5)
        find.assert_not_called()
        self.assertEqual({r["status"] for r in results}, {"SIMULATED"})
        self.assertEqual([r["side"] for r in results], ["BUY", "BUY", "SELL", "SELL"])

    async def test_live_stops_after_rejected_leg(self):
        from app.execution.broker_base import OrderResponse, OrderStatus

        class Broker:
            calls = 0

            def place_order(self, req):
                Broker.calls += 1
                return OrderResponse(order_id=str(Broker.calls),
                                     status=OrderStatus.REJECTED if Broker.calls == 2 else OrderStatus.COMPLETE)

        pv, _ = preview("iron_fly")
        entry = {"broker": Broker(), "broker_type": "dhan", "account_id": 5, "account_name": "T"}
        with patch("app.api.routes._find_broker_for_account_id", return_value=entry):
            results, _ = await service.execute(pv["legs"], symbol="NIFTY", exchange="NFO", mode="live", account_id=5)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[-1]["status"], "REJECTED")


class PricingRealismTests(unittest.TestCase):
    def test_market_fill_uses_ask_for_buy_bid_for_sell_and_ltp_fallback(self):
        q = Quote(ltp=100, bid=98, ask=102)
        self.assertEqual(q.exec_price("BUY"), (102, "ask"))
        self.assertEqual(q.exec_price("SELL"), (98, "bid"))
        self.assertEqual(Quote(ltp=100).exec_price("BUY"), (100, "ltp"))
        self.assertEqual(Quote(ltp=100, bid=1, ask=400).exec_price("BUY"), (100, "ltp"))

    def test_bid_ask_makes_iron_fly_more_conservative(self):
        ctx = make_ctx()
        for row in ctx.expiries[0].strikes.values():
            for q in row.values():
                q.bid, q.ask = round(q.ltp * 0.98, 2), round(q.ltp * 1.02, 2)
        at_mid = service.build_preview(make_ctx(), "iron_fly", {})["metrics"]
        at_market = service.build_preview(ctx, "iron_fly", {})["metrics"]
        self.assertLess(at_market["net_premium"], at_mid["net_premium"])
        self.assertLess(at_market["max_loss"], at_mid["max_loss"])

    def test_charges_for_one_option_sell(self):
        from app.vol_strategies.charges import order_charges

        # ₹20 brokerage + 0.15% STT + 0.03553% NSE + SEBI + 18% GST on (brokerage+exchange+SEBI)
        self.assertAlmostEqual(order_charges("SELL", "OPTION", 100, 65, "NFO"), 36.08, places=1)
        pv, _ = preview("iron_fly")
        m = pv["metrics"]
        self.assertGreater(m["charges_round_trip"], m["charges_entry"])
        self.assertEqual(m["max_loss_after_charges"], m["max_loss"] - m["charges_round_trip"])


class RecommendationTests(unittest.TestCase):
    def test_rich_iv_without_events_recommends_iron_fly(self):
        ctx = make_ctx(rv=0.08)
        rec = service.recommend(ctx, service.signals(ctx))
        self.assertEqual(rec["strategy"], "iron_fly")
        self.assertEqual(rec["params"]["variant"], "iron_fly")

    def test_event_with_fair_iv_recommends_event_straddle(self):
        ctx = make_ctx(rv=0.12, events=[{"date": "2027-01-08", "title": "RBI policy", "impact": "high"}])
        self.assertEqual(service.recommend(ctx, service.signals(ctx))["strategy"], "event_straddle")

    def test_no_edge_says_so(self):
        ctx = make_ctx(rv=0.12)
        rec = service.recommend(ctx, service.signals(ctx))
        self.assertIsNone(rec["strategy"])
        self.assertTrue(rec["no_edge"])
        self.assertEqual(len(rec["ranking"]), 6)


class GammaHedgeTests(unittest.TestCase):
    def test_hedge_sells_futures_after_rally(self):
        pv, ctx = preview("gamma_scalp", {"lots": 4, "hedge_band_lots": 0.5}, future=True)
        rec = {"id": "x", "strategy": "gamma_scalp", "legs": pv["legs"], "hedges": [], "extra": {"hedge_band_lots": 0.5}}
        ctx.spot = SPOT * 1.02
        ctx.future.ltp = ctx.spot
        plan = service.hedge_plan(ctx, rec)
        self.assertGreater(plan["net_delta_units"], 0)
        self.assertEqual(plan["order"]["side"], "SELL")
        self.assertLess(abs(plan["resulting_delta_lots"]), abs(plan["net_delta_lots"]))

    def test_no_hedge_inside_band(self):
        pv, ctx = preview("gamma_scalp", {"lots": 1}, future=True)
        rec = {"id": "x", "strategy": "gamma_scalp", "legs": pv["legs"], "hedges": [], "extra": {"hedge_band_lots": 0.5}}
        self.assertIsNone(service.hedge_plan(ctx, rec)["order"])


if __name__ == "__main__":
    unittest.main()
