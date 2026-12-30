"""Preview / execution service for the vol strategies (I/O lives here, logic in builders/analytics)."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Optional

from fastapi import HTTPException

from app.core.config import settings
from app.core.instruments import get_instrument
from app.vol_strategies import analytics
from app.vol_strategies.charges import basket_charges
from app.vol_strategies.context import IST, MarketContext, PreviewError, years_to
from app.vol_strategies.market import load_context, segment_for
from app.vol_strategies.pricing import bs_greeks
from app.vol_strategies.strategies import BUILDERS, CATALOG, skew_metrics

logger = logging.getLogger(__name__)

STORE = Path(__file__).resolve().parent.parent.parent / "data" / "vol_strategy_executions.json"
_store_lock = threading.Lock()
MAX_LOSS_TOLERANCE = 0.10  # live placement refused if max loss worsened >10% since preview

_NAMES = {s["id"]: s["name"] for s in CATALOG}


# ── market summary + suitability signals ─────────────────────────────────
def _verdict(v: str, *reasons: str) -> dict:
    return {"verdict": v, "reasons": [r for r in reasons if r]}


def signals(ctx: MarketContext) -> dict:
    iv = ctx.atm_iv(0)
    rv = ctx.rv20 or ctx.rv10
    ratio = iv / rv if rv else None
    rtxt = f"IV {iv * 100:.1f}% vs realized {rv * 100:.1f}% (ratio {ratio:.2f})" if ratio else "Realized volatility unavailable"
    high = [e for e in ctx.events if e.get("impact") == "high"]
    ev_txt = ("High-impact event before expiry: " + ", ".join(e["title"] for e in high[:3])) if high else "No high-impact event before expiry"
    out = {}

    if high:
        out["iron_fly"] = _verdict("unfavorable", ev_txt, "Selling premium into a scheduled shock is the classic short-gamma loss.")
    elif ratio is None:
        out["iron_fly"] = _verdict("neutral", rtxt)
    elif ratio >= 1.1:
        out["iron_fly"] = _verdict("favorable", rtxt, "Premium is rich relative to actual movement — selling has an edge.")
    elif ratio >= 0.9:
        out["iron_fly"] = _verdict("neutral", rtxt, "Premium is roughly fair; consider smaller size.")
    else:
        out["iron_fly"] = _verdict("unfavorable", rtxt, "Premium is cheap vs actual movement — selling has no edge.")

    if not high:
        out["event_straddle"] = _verdict("unfavorable", ev_txt, "Without a catalyst, time decay usually wins.")
    elif ratio is not None and ratio > 1.15:
        out["event_straddle"] = _verdict("neutral", ev_txt, rtxt, "IV already inflated — the event may be priced in.")
    else:
        out["event_straddle"] = _verdict("favorable", ev_txt, rtxt)

    if len(ctx.expiries) > 1:
        term = (iv - ctx.atm_iv(1)) * 100
        ttxt = f"Near IV {iv * 100:.1f}% vs next {ctx.atm_iv(1) * 100:.1f}% ({term:+.1f} vol pts)"
        if term >= 1.5:
            out["calendar"] = _verdict("favorable", ttxt, "Near expiry is rich — sell it, buy the next.")
        elif term >= 0:
            out["calendar"] = _verdict("neutral", ttxt, "Term structure is flat.")
        else:
            out["calendar"] = _verdict("unfavorable", ttxt, "Next expiry is richer — you'd be buying the expensive option.")
    else:
        out["calendar"] = _verdict("neutral", "Next-expiry data not loaded")

    if ratio is None:
        out["put_backspread"] = _verdict("neutral", rtxt)
    elif ratio <= 0.95:
        out["put_backspread"] = _verdict("favorable", rtxt, "Options are cheap — good time to buy downside convexity.")
    elif ratio <= 1.15:
        out["put_backspread"] = _verdict("neutral", rtxt, "Fairly priced insurance.")
    else:
        out["put_backspread"] = _verdict("unfavorable", rtxt, "Options are expensive — insurance costs more than usual.")

    try:
        sk = skew_metrics(ctx)["skew_vol_pts"]
    except PreviewError:
        sk = None
    stxt = f"Put-wing minus call-wing IV: {sk:+.1f} vol pts" if sk is not None else "Skew unavailable"
    if sk is None:
        out["skew"] = _verdict("neutral", stxt)
    elif sk >= 3:
        out["skew"] = _verdict("favorable", stxt, "Puts are unusually expensive — selling them has an edge.")
    elif sk >= 1:
        out["skew"] = _verdict("neutral", stxt, "Normal skew.")
    else:
        out["skew"] = _verdict("unfavorable", stxt, "Flat/reversed skew — no edge in selling puts.")

    if ratio is None:
        out["gamma_scalp"] = _verdict("neutral", rtxt)
    elif ratio <= 0.85:
        out["gamma_scalp"] = _verdict("favorable", rtxt, "Market moves more than options imply — scalping gamma pays.")
    elif ratio <= 1.0:
        out["gamma_scalp"] = _verdict("neutral", rtxt)
    else:
        out["gamma_scalp"] = _verdict("unfavorable", rtxt, "Options are rich — theta will outrun hedge profits.")
    return out


_BASE = {"favorable": 60, "neutral": 30, "unfavorable": 0}
# Small tie-break toward simpler, defined-risk strategies (catalog order).
_PREFERENCE = {"iron_fly": 5, "event_straddle": 4, "calendar": 3, "put_backspread": 2, "skew": 1, "gamma_scalp": 0}


def _clamp(x: float, lo: float = 0.0, hi: float = 40.0) -> float:
    return max(lo, min(hi, x))


def recommend(ctx: MarketContext, sig: dict) -> dict:
    """Pick the strategy that best fits today's volatility conditions (or say there's no edge)."""
    iv = ctx.atm_iv(0)
    rv = ctx.rv20 or ctx.rv10
    ratio = iv / rv if rv else 1.0
    high = any(e.get("impact") == "high" for e in ctx.events)
    term = (iv - ctx.atm_iv(1)) * 100 if len(ctx.expiries) > 1 else 0.0
    try:
        skew = skew_metrics(ctx)["skew_vol_pts"] or 0.0
    except PreviewError:
        skew = 0.0
    dte = ctx.days_to_expiry(0)
    strength = {
        "iron_fly": _clamp((ratio - 1.0) * 100),
        "event_straddle": _clamp((1.15 - ratio) * 100 + 10) if high else 0.0,
        "calendar": _clamp(term * 8),
        "put_backspread": _clamp((1.0 - ratio) * 100),
        "skew": _clamp((skew - 2.0) * 8),
        "gamma_scalp": _clamp((0.95 - ratio) * 120),
    }
    params = {
        "iron_fly": {"lots": 1, "variant": "iron_fly" if ratio >= 1.25 and dte >= 1 else "iron_condor", "wing_sigma": 1.5, "short_sigma": 0.5},
        "event_straddle": {"lots": 1, "strike_offset": 0},
        "calendar": {"lots": 1, "option_type": "BOTH" if term >= 2.5 else "CE"},
        "put_backspread": {"lots": 1, "buy_multiplier": 2, "long_sigma": 1.0},
        "skew": {"lots": 1, "variant": "put_spread", "distance_sigma": 1.0},
        "gamma_scalp": {"lots": 1, "hedge_band_lots": 0.5},
    }
    ranked = sorted(
        ({"id": k, "name": _NAMES[k], "verdict": v["verdict"],
          "score": round(_BASE[v["verdict"]] + strength.get(k, 0) + _PREFERENCE[k], 1), "reasons": v["reasons"]}
         for k, v in sig.items()),
        key=lambda r: r["score"], reverse=True,
    )
    best = ranked[0]
    cautions = []
    if dte < 1:
        cautions.append("Expiry day: gamma risk is extreme — keep size small and prefer defined-risk structures.")
    if high:
        cautions.append("A high-impact event is due before expiry — expect a volatility spike around it.")
    if best["verdict"] != "favorable":
        return {
            "strategy": None, "no_edge": True,
            "headline": "No strong edge today — staying out (or trading very small) is a valid choice.",
            "reasons": [f"Best available: {best['name']} ({best['verdict']})"] + best["reasons"],
            "params": params[best["id"]], "fallback": best["id"], "cautions": cautions,
            "ranking": [{k: r[k] for k in ("id", "name", "verdict", "score")} for r in ranked],
        }
    return {
        "strategy": best["id"], "no_edge": False,
        "headline": f"{best['name']} fits today's market best.",
        "reasons": best["reasons"], "params": params[best["id"]], "cautions": cautions,
        "ranking": [{k: r[k] for k in ("id", "name", "verdict", "score")} for r in ranked],
    }


def market_summary(ctx: MarketContext) -> dict:
    iv = ctx.atm_iv(0)
    rv = ctx.rv20 or ctx.rv10
    try:
        sk = skew_metrics(ctx)
    except PreviewError:
        sk = None
    sig = signals(ctx)
    return {
        "symbol": ctx.symbol, "spot": ctx.spot, "lot_size": ctx.lot_size, "strike_interval": ctx.strike_interval,
        "expiry": ctx.chain(0).expiry.isoformat(),
        "next_expiry": ctx.expiries[1].expiry.isoformat() if len(ctx.expiries) > 1 else None,
        "days_to_expiry": round(ctx.days_to_expiry(0), 2),
        "atm_strike": ctx.atm_strike(0), "atm_iv": round(iv, 4),
        "next_atm_iv": round(ctx.atm_iv(1), 4) if len(ctx.expiries) > 1 else None,
        "rv10": round(ctx.rv10, 4) if ctx.rv10 else None, "rv20": round(ctx.rv20, 4) if ctx.rv20 else None,
        "iv_rv_ratio": round(iv / rv, 2) if rv else None,
        "sigma_points": round(ctx.sigma_points(0), 1),
        "skew": sk, "events": ctx.events, "signals": sig, "recommendation": recommend(ctx, sig),
        "system_paper_trading": bool(settings.paper_trading),
        "data_source": ctx.data_source, "data_as_of": ctx.data_as_of, "data_notice": ctx.data_notice,
        "generated_at": datetime.now(IST).isoformat(),
    }


# ── preview ──────────────────────────────────────────────────────────────
def _symbol_for(ctx: MarketContext, leg: dict) -> str:
    if leg["instrument_type"] == "FUTURE":
        return leg.get("symbol") or f"{ctx.symbol} FUT"
    inst = get_instrument(ctx.symbol)
    exp = date.fromisoformat(leg["expiry"]).strftime("%d%b%y").upper()
    return inst.build_option_symbol(exp, leg["strike"], leg["option_type"])


def fingerprint(legs: list[dict]) -> str:
    parts = sorted(
        f"{l['side']}:{l['instrument_type']}:{l.get('option_type') or ''}:{(l.get('strike') or 0):g}:{l['expiry']}:{l['quantity']}"
        for l in legs
    )
    return "|".join(parts)


def order_sequence(legs: list[dict]) -> list[dict]:
    """BUY legs first (protection + margin benefit), then SELL legs."""
    ordered = [l for l in legs if l["side"] == "BUY"] + [l for l in legs if l["side"] == "SELL"]
    for i, l in enumerate(ordered, 1):
        l["step"] = i
    return ordered


def build_preview(ctx: MarketContext, strategy: str, params: dict) -> dict:
    if strategy not in BUILDERS:
        raise HTTPException(400, f"Unknown strategy '{strategy}'")
    try:
        built = BUILDERS[strategy](ctx, params or {})
        legs = order_sequence(built["legs"])
        for l in legs:
            l["symbol"] = _symbol_for(ctx, l)
        metrics = analytics.evaluate(ctx, legs)
    except PreviewError as exc:
        raise HTTPException(422, str(exc))
    warnings = analytics.liquidity_warnings(legs)
    ch = basket_charges(legs, ctx.exchange)
    metrics["charges_entry"] = ch["entry"]
    metrics["charges_round_trip"] = ch["round_trip"]
    metrics["max_profit_after_charges"] = None if metrics["max_profit"] is None else metrics["max_profit"] - ch["round_trip"]
    metrics["max_loss_after_charges"] = None if metrics["max_loss"] is None else metrics["max_loss"] - ch["round_trip"]
    ev = metrics["expected_pnl_rv"] if metrics["expected_pnl_rv"] is not None else metrics["expected_pnl_iv"]
    metrics["expected_pnl_after_charges"] = None if ev is None else ev - ch["round_trip"]
    ltp_priced = [f"{l['strike']:g} {l['option_type']}" for l in legs if l.get("price_basis") == "ltp"]
    if ltp_priced:
        warnings.append("No live bid/ask for " + ", ".join(ltp_priced) + " — priced at last traded price; actual fills may be worse.")
    if metrics["max_loss_unlimited"]:
        warnings.insert(0, "Unlimited / very large loss is possible on one side. Use a stop-loss and small size.")
    if metrics["estimated"]:
        warnings.append("Legs span two expiries: payoff after the near expiry is a Black-Scholes estimate.")
    if ctx.stale:
        warnings.insert(0, f"Live prices unavailable — this preview uses prices saved at {ctx.data_as_of}. Orders cannot be placed until live data returns.")
    return {
        "strategy": strategy, "strategy_name": _NAMES[strategy], "symbol": ctx.symbol, "spot": ctx.spot,
        "lot_size": ctx.lot_size, "params": params or {}, "legs": legs, "metrics": metrics,
        "notes": built.get("notes", []), "extra": built.get("extra", {}), "warnings": warnings,
        "fingerprint": fingerprint(legs), "system_paper_trading": bool(settings.paper_trading),
        "data_source": ctx.data_source, "data_as_of": ctx.data_as_of,
        "generated_at": datetime.now(IST).isoformat(),
    }


async def attach_margin(preview: dict, exchange: str) -> dict:
    legs = preview["legs"]
    if not all(l.get("security_id") for l in legs):
        return preview
    try:
        from app.vol_strategies.market import data_feed_client

        client = await data_feed_client()
        payload = {
            "includePosition": True, "includeOrder": True, "dhanClientId": client.client_id,
            "scripList": [{
                "exchangeSegment": segment_for(exchange), "transactionType": l["side"], "quantity": int(l["quantity"]),
                "productType": "MARGIN", "securityId": str(l["security_id"]), "price": float(l["premium"]), "triggerPrice": 0,
            } for l in legs],
        }
        resp = await asyncio.wait_for(asyncio.to_thread(client._data_api_post, "margincalculator/multi", payload), timeout=20)
        data = resp.get("data") if isinstance(resp.get("data"), dict) else resp
        margin = data.get("total_margin", data.get("totalMargin"))
        if margin is not None:
            preview["metrics"]["margin_required"] = round(float(margin), 0)
            preview["metrics"]["margin_source"] = "Dhan margin calculator"
    except Exception as exc:
        logger.info("vol_strategies: margin unavailable: %s", exc)
    return preview


async def preview(strategy: str, symbol: str, params: dict) -> tuple[dict, MarketContext]:
    ctx = await load_context(symbol, need_next=strategy == "calendar", need_future=strategy == "gamma_scalp")
    pv = build_preview(ctx, strategy, params)
    return await attach_margin(pv, ctx.exchange), ctx


# ── execution store ──────────────────────────────────────────────────────
def _read_store() -> list[dict]:
    try:
        return json.loads(STORE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except Exception:
        logger.exception("vol_strategies: execution store unreadable")
        return []


def _write_store(items: list[dict]) -> None:
    STORE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STORE.with_suffix(".tmp")
    tmp.write_text(json.dumps(items[-300:], indent=1, default=str), encoding="utf-8")
    tmp.replace(STORE)


def save_execution(record: dict) -> None:
    with _store_lock:
        items = [x for x in _read_store() if x.get("id") != record["id"]]
        items.append(record)
        _write_store(items)


def list_executions() -> list[dict]:
    with _store_lock:
        return list(reversed(_read_store()))


def get_execution(exec_id: str) -> dict:
    for x in list_executions():
        if x.get("id") == exec_id:
            return x
    raise HTTPException(404, "Execution not found")


# ── order placement ──────────────────────────────────────────────────────
async def _place_leg(entry: dict, symbol: str, leg: dict, exchange: str) -> dict:
    from app.execution.broker_base import OrderRequest, OrderSide, OrderStatus, OrderType, ProductType

    inst = get_instrument(symbol)
    broker, btype = entry["broker"], entry["broker_type"]
    client = getattr(broker, "client", None) or getattr(broker, "_client", None)
    token = ""
    if btype == "dhan":
        token = str(leg.get("security_id") or "")
    elif leg["instrument_type"] == "FUTURE":
        return {"status": "REJECTED", "order_id": "", "message": "Futures hedging is supported on Dhan accounts only"}
    elif hasattr(client, "_search_symbol"):
        info = await asyncio.to_thread(client._search_symbol, leg["symbol"])
        token = str((info or {}).get("symboltoken") or "")
    if not token and btype != "kite":
        return {"status": "REJECTED", "order_id": "", "message": f"Broker token not found for {leg['symbol']}"}
    is_opt = leg["instrument_type"] == "OPTION"
    req = OrderRequest(
        instrument=inst, trading_symbol=leg["symbol"], symbol_token=token, exchange=exchange,
        side=OrderSide(leg["side"]), order_type=OrderType.MARKET, product_type=ProductType.CARRYFORWARD,
        quantity=int(leg["quantity"]), underlying=inst.symbol,
        expiry_date=datetime.fromisoformat(leg["expiry"]),
        strike=leg["strike"] if is_opt else None, option_type=leg["option_type"] if is_opt else None,
        broker_security_id=token if btype == "dhan" else None,
        broker_exchange_segment=segment_for(exchange) if btype == "dhan" else None,
        wait_for_terminal=True, known_ltp=float(leg.get("premium") or 0),
    )
    resp = await asyncio.to_thread(broker.place_order, req)
    status = resp.status.value if hasattr(resp.status, "value") else str(resp.status)
    return {"status": status, "order_id": resp.order_id or "", "message": resp.message or "",
            "fill_price": resp.filled_price or None,
            "rejected": resp.status in (OrderStatus.REJECTED, OrderStatus.CANCELLED)}


async def execute(legs: list[dict], *, symbol: str, exchange: str, mode: str, account_id: Optional[int]) -> tuple[list[dict], dict]:
    """Place legs in order. ``mode='simulate'`` never touches a broker."""
    results: list[dict] = []
    account = {"account_id": None, "account_name": "Simulation"}
    if mode == "simulate":
        for leg in legs:
            results.append({"step": leg["step"], "symbol": leg["symbol"], "side": leg["side"], "quantity": leg["quantity"],
                             "status": "SIMULATED", "order_id": "", "message": "Not sent to broker",
                             "fill_price": leg["premium"]})
        return results, account

    from app.api.routes import _find_broker_for_account_id

    entry = await _find_broker_for_account_id(int(account_id or 0))
    if not entry:
        raise HTTPException(404, "Selected trade account is not active")
    account = {"account_id": entry["account_id"], "account_name": entry["account_name"]}
    for leg in legs:
        try:
            r = await _place_leg(entry, symbol, leg, exchange)
        except Exception as exc:
            logger.exception("vol_strategies: leg placement failed")
            r = {"status": "ERROR", "order_id": "", "message": str(exc), "rejected": True}
        results.append({"step": leg.get("step"), "symbol": leg["symbol"], "side": leg["side"], "quantity": leg["quantity"],
                        **{k: v for k, v in r.items() if k != "rejected"}})
        if r.get("rejected"):
            break
    return results, account


def check_against_preview(new: dict, expected_fp: str, accepted_max_loss, accepted_unlimited: bool) -> None:
    if new["fingerprint"] != expected_fp:
        raise HTTPException(409, {"message": "The market moved and the orders changed since your preview. Review the updated orders.", "preview": new})
    m = new["metrics"]
    if m["max_loss_unlimited"] and not accepted_unlimited:
        raise HTTPException(409, {"message": "Max loss is now unlimited. Review the updated preview.", "preview": new})
    if not m["max_loss_unlimited"] and accepted_max_loss is not None:
        try:
            accepted = float(accepted_max_loss)
        except (TypeError, ValueError):
            raise HTTPException(400, "accepted_max_loss must be a number")
        if m["max_loss"] < accepted * (1 + MAX_LOSS_TOLERANCE) - 1:
            raise HTTPException(409, {"message": f"Max loss worsened from ₹{abs(accepted):,.0f} to ₹{abs(m['max_loss']):,.0f}. Review the updated preview.", "preview": new})


def record(pv: dict, results: list[dict], account: dict, mode: str) -> dict:
    complete = len(results) == len(pv["legs"]) and all(r["status"] not in ("REJECTED", "ERROR", "CANCELLED") for r in results)
    rec = {
        "id": uuid.uuid4().hex[:12], "created_at": datetime.now(IST).isoformat(),
        "strategy": pv["strategy"], "strategy_name": pv["strategy_name"], "symbol": pv["symbol"],
        "mode": "paper" if mode == "live" and pv["system_paper_trading"] else mode,
        **account, "params": pv["params"], "spot_at_entry": pv["spot"], "lot_size": pv["lot_size"],
        "legs": [{k: l.get(k) for k in ("step", "side", "instrument_type", "option_type", "strike", "expiry", "quantity",
                                         "premium", "iv", "security_id", "symbol", "role")} for l in pv["legs"]],
        "metrics": {k: pv["metrics"].get(k) for k in ("max_profit", "max_profit_unlimited", "max_loss", "max_loss_unlimited",
                                                      "net_premium", "premium_type", "breakevens", "margin_required")},
        "results": results, "complete": complete,
        "extra": {"hedge_band_lots": pv["extra"].get("hedge_band_lots")} if pv["strategy"] == "gamma_scalp" else {},
        "hedges": [],
    }
    save_execution(rec)
    return rec


# ── gamma scalping hedge ─────────────────────────────────────────────────
def hedge_plan(ctx: MarketContext, rec: dict) -> dict:
    if rec["strategy"] != "gamma_scalp":
        raise HTTPException(400, "Hedging is only available for Gamma Scalping positions")
    if ctx.stale:
        raise HTTPException(503, ctx.data_notice or "Live prices unavailable — hedging is disabled.")
    if ctx.future is None or ctx.future.ltp <= 0:
        raise HTTPException(503, "Index futures price unavailable — cannot compute a hedge")
    delta = 0.0
    mtm = 0.0
    rows = []
    for leg in rec["legs"]:
        if leg["instrument_type"] != "OPTION":
            continue
        sign = 1 if leg["side"] == "BUY" else -1
        exp = date.fromisoformat(leg["expiry"])
        if exp < ctx.now.date():
            raise HTTPException(400, "This position has expired")
        idx = next((i for i, c in enumerate(ctx.expiries) if c.expiry == exp), None)
        ltp, iv = None, leg.get("iv")
        if idx is not None:
            q = ctx.chain(idx).strikes.get(float(leg["strike"]), {}).get(leg["option_type"])
            if q:
                ltp = q.ltp
                iv = q.iv or iv
        g = bs_greeks(ctx.spot, leg["strike"], years_to(exp, ctx.now), iv or 0.0, leg["option_type"])
        delta += sign * g["delta"] * leg["quantity"]
        if ltp is not None:
            mtm += sign * (ltp - leg["premium"]) * leg["quantity"]
        rows.append({"symbol": leg["symbol"], "side": leg["side"], "quantity": leg["quantity"], "entry": leg["premium"], "ltp": ltp,
                     "delta_units": round(sign * g["delta"] * leg["quantity"], 1)})
    fut_qty = 0
    for h in rec.get("hedges", []):
        if h.get("complete"):
            q = int(h["quantity"])
            fut_qty += q if h["side"] == "BUY" else -q
            mtm += (ctx.future.ltp - float(h["price"])) * (q if h["side"] == "BUY" else -q)
    net = delta + fut_qty
    lot = ctx.future.lot_size or ctx.lot_size
    band = float((rec.get("extra") or {}).get("hedge_band_lots") or 0.5)
    lots = int(round(-net / lot)) if abs(net) / lot >= band else 0
    order = None
    if lots:
        order = {"step": 1, "side": "BUY" if lots > 0 else "SELL", "instrument_type": "FUTURE", "option_type": None, "strike": None,
                 "expiry": ctx.future.expiry.isoformat(), "quantity": abs(lots) * lot, "lots": abs(lots),
                 "premium": ctx.future.ltp, "security_id": ctx.future.security_id, "symbol": ctx.future.symbol}
    return {
        "execution_id": rec["id"], "spot": ctx.spot, "future_ltp": ctx.future.ltp, "future_symbol": ctx.future.symbol,
        "option_delta_units": round(delta, 1), "futures_qty": fut_qty, "net_delta_units": round(net, 1),
        "net_delta_lots": round(net / lot, 2), "band_lots": band, "lot_size": lot,
        "resulting_delta_lots": round((net + (lots * lot)) / lot, 2),
        "order": order, "legs": rows, "mtm_pnl": round(mtm, 0),
        "message": (f"{order['side']} {abs(lots)} lot(s) of {ctx.future.symbol} to bring delta back near zero."
                    if order else f"Net delta {net / lot:+.2f} lots is inside the ±{band:g} lot band — no hedge needed."),
    }
