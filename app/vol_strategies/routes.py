"""HTTP routes for the Vol Strategies page (/api/vol-strategies/*)."""

from __future__ import annotations

from datetime import datetime

from fastapi import FastAPI, HTTPException

from app.vol_strategies import service
from app.vol_strategies.context import IST
from app.vol_strategies.market import load_context
from app.vol_strategies.strategies import public_catalog


def _mode(body: dict) -> str:
    mode = str(body.get("mode") or "simulate").lower()
    if mode not in ("simulate", "live"):
        raise HTTPException(400, "mode must be 'simulate' or 'live'")
    return mode


def register_routes(app: FastAPI) -> None:
    @app.get("/api/vol-strategies/catalog")
    async def catalog():
        return {"strategies": public_catalog()}

    @app.get("/api/vol-strategies/market")
    async def market(symbol: str = "NIFTY"):
        ctx = await load_context(symbol, need_next=True)
        return service.market_summary(ctx)

    @app.post("/api/vol-strategies/preview")
    async def preview(body: dict):
        pv, _ = await service.preview(str(body.get("strategy") or ""), str(body.get("symbol") or "NIFTY"), body.get("params") or {})
        return pv

    @app.post("/api/vol-strategies/place")
    async def place(body: dict):
        """Re-builds the basket from live data, verifies it matches the confirmed preview, then places it."""
        if body.get("confirm") is not True:
            raise HTTPException(400, "Explicit confirmation is required")
        mode = _mode(body)
        if mode == "live" and not body.get("account_id") and body.get("account_id") != 0:
            raise HTTPException(400, "Select a trade account for live orders")
        if not body.get("fingerprint"):
            raise HTTPException(400, "Preview fingerprint missing — preview the strategy first")
        pv, ctx = await service.preview(str(body.get("strategy") or ""), str(body.get("symbol") or "NIFTY"), body.get("params") or {})
        if ctx.stale:
            raise HTTPException(409, {"message": ctx.data_notice or "Live prices unavailable — orders are disabled.", "preview": pv})
        service.check_against_preview(pv, body["fingerprint"], body.get("accepted_max_loss"), bool(body.get("accepted_unlimited_loss")))
        results, account = await service.execute(pv["legs"], symbol=ctx.symbol, exchange=ctx.exchange, mode=mode,
                                                  account_id=body.get("account_id"))
        rec = service.record(pv, results, account, mode)
        return {"execution": rec, "preview": pv}

    @app.get("/api/vol-strategies/executions")
    async def executions(limit: int = 50):
        return {"executions": service.list_executions()[: max(1, min(limit, 300))]}

    @app.post("/api/vol-strategies/gamma/hedge-preview")
    async def hedge_preview(body: dict):
        rec = service.get_execution(str(body.get("execution_id") or ""))
        ctx = await load_context(rec["symbol"], need_next=True, need_future=True)
        return service.hedge_plan(ctx, rec)

    @app.post("/api/vol-strategies/gamma/hedge-place")
    async def hedge_place(body: dict):
        if body.get("confirm") is not True:
            raise HTTPException(400, "Explicit confirmation is required")
        rec = service.get_execution(str(body.get("execution_id") or ""))
        ctx = await load_context(rec["symbol"], need_next=True, need_future=True)
        plan = service.hedge_plan(ctx, rec)
        order = plan["order"]
        if not order:
            raise HTTPException(409, {"message": "No hedge is needed any more.", "plan": plan})
        if order["side"] != body.get("expected_side") or order["lots"] != body.get("expected_lots"):
            raise HTTPException(409, {"message": "The hedge changed since your preview. Review the updated hedge.", "plan": plan})
        mode = "simulate" if rec["mode"] == "simulate" else "live"
        results, _ = await service.execute([order], symbol=ctx.symbol, exchange=ctx.exchange, mode=mode,
                                           account_id=rec.get("account_id"))
        r = results[0]
        hedge = {"at": datetime.now(IST).isoformat(), "side": order["side"], "lots": order["lots"], "quantity": order["quantity"],
                 "price": r.get("fill_price") or order["premium"], "symbol": order["symbol"], "status": r["status"],
                 "order_id": r.get("order_id"), "message": r.get("message"),
                 "complete": r["status"] not in ("REJECTED", "ERROR", "CANCELLED")}
        rec.setdefault("hedges", []).append(hedge)
        service.save_execution(rec)
        return {"hedge": hedge, "execution": rec}
