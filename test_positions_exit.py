import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from app.api import routes
from app.execution.broker_base import OrderResponse, OrderSide, OrderStatus


class PositionsExitTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.broker = MagicMock()
        self.broker.place_order.side_effect = lambda req: OrderResponse(
            order_id="1", status=OrderStatus.COMPLETE,
        )
        entries = [
            {"broker": self.broker, "account_id": 1, "account_name": "acct1", "broker_type": "dhan"},
            {"broker": MagicMock(), "account_id": 2, "account_name": "acct2", "broker_type": "dhan"},
        ]
        for target, value in (
            ("_list_all_active_brokers", AsyncMock(return_value=entries)),
            ("_mark_scanners_completed_for_today", MagicMock()),
        ):
            p = patch.object(routes, target, value)
            p.start()
            self.addCleanup(p.stop)
        p = patch.object(routes.cache, "delete_prefix", AsyncMock())
        p.start()
        self.addCleanup(p.stop)

        self.scanner_acct1 = MagicMock()
        self.scanner_acct2 = MagicMock()
        registry = MagicMock()
        registry.scanners = {10: self.scanner_acct1, 11: self.scanner_acct2}
        registry.account_id_for.side_effect = {10: 1, 11: 2}.get
        orch = MagicMock(strategy_registry=registry)
        p = patch.dict(routes._state, {"orchestrator": orch})
        p.start()
        self.addCleanup(p.stop)

    @staticmethod
    def pos(symbol, net_qty, account_id=1):
        return {"tradingsymbol": symbol, "net_qty": net_qty, "account_id": account_id,
                "exchange": "NSE_FNO", "product": "MARGIN", "symboltoken": "123"}

    async def test_buys_back_shorts_before_selling_hedges(self):
        await routes.exit_broker_positions({"positions": [
            self.pos("NIFTY-Dec2026-24600-CE", 65),
            self.pos("NIFTY-Dec2026-24100-CE", -65),
        ]})
        sides = [c.args[0].side for c in self.broker.place_order.call_args_list]
        self.assertEqual(sides, [OrderSide.BUY, OrderSide.SELL])

    async def test_rejected_exit_is_reported_and_hedge_kept(self):
        self.broker.place_order.side_effect = lambda req: OrderResponse(
            status=OrderStatus.REJECTED if req.side == OrderSide.BUY else OrderStatus.COMPLETE,
            message="margin",
        )
        out = await routes.exit_broker_positions({"positions": [
            self.pos("NIFTY-Dec2026-24100-CE", -65),
            self.pos("NIFTY-Dec2026-24600-CE", 65),
        ]})
        self.assertEqual([r["ok"] for r in out["results"]], [False, False])
        self.assertEqual(self.broker.place_order.call_count, 1)
        self.assertFalse(out["completed_for_today"])
        self.scanner_acct1.apply_manual_exit.assert_not_called()

    async def test_exit_is_applied_only_to_scanners_on_that_account(self):
        await routes.exit_broker_positions({"positions": [self.pos("NIFTY-Dec2026-24100-CE", -65)]})
        self.scanner_acct1.apply_manual_exit.assert_called_once_with(["NIFTY-Dec2026-24100-CE"])
        self.scanner_acct2.apply_manual_exit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
