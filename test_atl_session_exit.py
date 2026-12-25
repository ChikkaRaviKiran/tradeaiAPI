import unittest
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pandas as pd

from app.core.instruments import NIFTY
from app.engine.atl_straddle_scanner import (
    ATLLeg,
    ATLStraddleScanner,
    IST,
    MAX_EXIT_ATTEMPTS,
    _strike_candidates,
)
from app.execution.broker_base import Position


def _df(spot=24100.0):
    return pd.DataFrame({"close": [spot]})


class ATLSessionExitTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.set_now(15, 16)
        clock = patch("app.engine.atl_straddle_scanner.datetime", wraps=datetime)
        self.clock = clock.start()
        self.clock.now.side_effect = lambda tz=None: self.now
        self.addCleanup(clock.stop)
        live = patch("app.engine.atl_straddle_scanner.settings.paper_trading", False)
        live.start()
        self.addCleanup(live.stop)
        sleep = patch("app.engine.atl_straddle_scanner.asyncio.sleep", AsyncMock())
        sleep.start()
        self.addCleanup(sleep.stop)
        for method in ("_load_state_from_disk", "_save_state_to_disk"):
            persistence = patch.object(ATLStraddleScanner, method)
            persistence.start()
            self.addCleanup(persistence.stop)

    def set_now(self, h, m):
        self.now = IST.localize(datetime(2026, 12, 10, h, m))

    def scanner(self, positions=None, **overrides):
        self.config = {
            "enabled": True,
            "index": "NIFTY",
            "strategy_type": "ATM_STRADDLE",
            "entry_time": "09:20",
            "exit_time": "15:15",
            "lots": 1,
            "hedge_mode": "premium",
            "live_execution": True,
            "execution_account": "Live (Dhan)",
            **overrides,
        }
        alerts = MagicMock()
        alerts.telegram.send = AsyncMock()
        broker = MagicMock()
        broker.get_positions.return_value = positions or []
        broker.last_error = None
        broker._client.last_error = None
        sc = ATLStraddleScanner(
            client=MagicMock(), alert_manager=alerts, broker=broker,
            instance_id=7, settings_loader=lambda: dict(self.config),
        )
        sc._today_str = self.now.strftime("%Y-%m-%d")
        sc._place_leg_order = AsyncMock(return_value=True)
        st = sc._state
        st.phase, st.entered = "STRADDLE", True
        st.ce = ATLLeg("CE", 24100, symbol="NIFTY11DEC2624100CE")
        st.pe = ATLLeg("PE", 24100, symbol="NIFTY11DEC2624100PE")
        st.hedge_ce = ATLLeg("CE", 24600, symbol="NIFTY11DEC2624600CE")
        st.hedge_pe = ATLLeg("PE", 23600, symbol="NIFTY11DEC2623600PE")
        return sc

    @staticmethod
    def angel_positions():
        return [
            Position(trading_symbol="NIFTY11DEC2624100CE", quantity=-65),
            Position(trading_symbol="NIFTY11DEC2624100PE", quantity=-65),
            Position(trading_symbol="NIFTY11DEC2624600CE", quantity=65),
            Position(trading_symbol="NIFTY11DEC2623600PE", quantity=65),
        ]

    def sides(self, sc):
        return [(c.args[1].strike, c.args[1].option_type, c.args[2]) for c in sc._place_leg_order.await_args_list]

    def test_strike_candidates_cover_compact_broker_symbols(self):
        self.assertIn(24100, _strike_candidates("NIFTY11DEC2624100CE"))        # AngelOne
        self.assertIn(24000, _strike_candidates("NIFTY2612124000CE"))          # Kite weekly
        self.assertIn(24000, _strike_candidates("NIFTY26D1024000PE"))          # Kite weekly (Oct-Dec)
        self.assertIn(80000, _strike_candidates("SENSEX-Dec2026-80000-CE"))    # Dhan

    async def test_exit_time_closes_angel_format_positions_shorts_first(self):
        sc = self.scanner(positions=self.angel_positions())
        await sc.run_cycle(_df(), NIFTY, cycle=1)
        self.assertEqual(
            self.sides(sc),
            [(24100, "CE", "BUY"), (24100, "PE", "BUY"), (24600, "CE", "SELL"), (23600, "PE", "SELL")],
        )
        self.assertTrue(sc._state.done_for_day)
        self.assertFalse(sc.is_in_trade())

    async def test_failed_positions_query_still_places_exits(self):
        # Dhan records errors on its client; AngelOne/Kite on the broker.
        for where in ("client", "broker"):
            with self.subTest(where=where):
                sc = self.scanner(positions=[])
                target = sc.broker._client if where == "client" else sc.broker
                target.last_error = {"code": "DH-901", "message": "token expired"}
                await sc.run_cycle(_df(), NIFTY, cycle=1)
                self.assertEqual(len(sc._place_leg_order.await_args_list), 4)
                self.assertTrue(sc._state.done_for_day)

    async def test_leg_already_closed_at_broker_is_skipped(self):
        positions = [p for p in self.angel_positions() if p.trading_symbol != "NIFTY11DEC2624100CE"]
        sc = self.scanner(positions=positions)
        await sc.run_cycle(_df(), NIFTY, cycle=1)
        self.assertEqual(
            self.sides(sc), [(24100, "PE", "BUY"), (24600, "CE", "SELL"), (23600, "PE", "SELL")],
        )

    async def test_disabled_strategy_still_exits_at_exit_time(self):
        sc = self.scanner(positions=self.angel_positions())
        self.config["enabled"] = False
        await sc.run_cycle(_df(), NIFTY, cycle=1)
        self.assertEqual(len(sc._place_leg_order.await_args_list), 4)
        self.assertFalse(sc.is_in_trade())

    async def test_failed_short_exit_keeps_hedges_and_retries(self):
        sc = self.scanner(positions=self.angel_positions())

        async def place(instrument, leg, side, lots, reason):
            return not (leg.option_type == "PE" and side == "BUY")

        sc._place_leg_order = AsyncMock(side_effect=place)
        await sc.run_cycle(_df(), NIFTY, cycle=1)
        self.assertTrue(sc.is_in_trade())
        self.assertIsNone(sc._state.ce)
        self.assertIsNotNone(sc._state.pe)
        self.assertIsNotNone(sc._state.hedge_ce)
        self.assertEqual(sc._state.pending_exit_reason, "session_exit_time")
        # Hedges are never sold while a short is still open.
        self.assertNotIn("SELL", [s for _, _, s in self.sides(sc)])

        sc._place_leg_order = AsyncMock(return_value=True)
        await sc.run_cycle(_df(), NIFTY, cycle=2)
        self.assertEqual(
            self.sides(sc), [(24100, "PE", "BUY"), (24600, "CE", "SELL"), (23600, "PE", "SELL")],
        )
        self.assertTrue(sc._state.done_for_day)

    async def test_gives_up_after_max_exit_attempts(self):
        sc = self.scanner(positions=self.angel_positions())
        sc._place_leg_order = AsyncMock(return_value=False)
        for cycle in range(MAX_EXIT_ATTEMPTS):
            await sc.run_cycle(_df(), NIFTY, cycle=cycle)
        self.assertTrue(sc._state.done_for_day)

    async def test_check_session_exit_fires_after_pre_close(self):
        sc = self.scanner(positions=self.angel_positions(), exit_time="15:25")
        self.set_now(15, 22)
        self.assertFalse(await sc.check_session_exit(_df(), NIFTY))
        self.set_now(15, 25)
        self.assertTrue(await sc.check_session_exit(_df(), NIFTY))
        self.assertFalse(sc.is_in_trade())

    def test_partial_manual_exit_holds_remaining_legs(self):
        sc = self.scanner()
        cleared = sc.apply_manual_exit(["NIFTY-Dec2026-24100-CE", "BANKNIFTY-Dec2026-24100-PE"])
        self.assertEqual(cleared, ["CE 24100"])
        self.assertTrue(sc.is_in_trade())
        self.assertTrue(sc._state.manual_hold)
        self.assertIsNotNone(sc._state.pe)

    def test_full_manual_exit_completes_for_day(self):
        sc = self.scanner()
        sc.apply_manual_exit([
            "NIFTY-Dec2026-24100-CE", "NIFTY-Dec2026-24100-PE",
            "NIFTY-Dec2026-24600-CE", "NIFTY-Dec2026-23600-PE",
        ])
        self.assertTrue(sc._state.done_for_day)
        self.assertFalse(sc.is_in_trade())

    async def test_manual_hold_skips_adjustments_before_exit_time(self):
        self.set_now(11, 0)
        sc = self.scanner(positions=self.angel_positions(), adjustment_points=50)
        sc._state.ref_spot = 24100
        sc._state.straddle_strike = 24100
        sc._state.manual_hold = True
        sc._fetch_option_quote = AsyncMock(return_value={"ltp": 50.0})
        sc._convert_to_straddle = AsyncMock()
        await sc.run_cycle(_df(24400), NIFTY, cycle=1)
        sc._convert_to_straddle.assert_not_awaited()
        self.assertTrue(sc.is_in_trade())


if __name__ == "__main__":
    unittest.main()
