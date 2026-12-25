"""Live market snapshot for the vol-strategy builders (Dhan data feed + DB)."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from datetime import date, datetime
from typing import Optional

from fastapi import HTTPException

from app.core.instruments import get_instrument
from app.vol_strategies.context import IST, ExpiryChain, FutureQuote, MarketContext, Quote

logger = logging.getLogger(__name__)

# Dhan's option-chain endpoint allows ~1 request / 3 s.
_CHAIN_MIN_SPACING = 3.2
_CHAIN_TTL = 20.0
_EXPIRY_TTL = 300.0
_RV_TTL = 1800.0

_chain_cache: dict[tuple[str, str], tuple[float, dict]] = {}
_expiry_cache: dict[str, tuple[float, list[str]]] = {}
_rv_cache: dict[str, tuple[float, tuple[Optional[float], Optional[float]]]] = {}
_future_cache: dict[str, tuple[float, Optional[dict]]] = {}
_chain_lock = asyncio.Lock()
_last_chain_call = 0.0

SUPPORTED = ("NIFTY", "SENSEX")


async def data_feed_client():
    from app.api.routes import _list_all_active_brokers

    for entry in await _list_all_active_brokers():
        if entry.get("is_data_feed") and entry.get("broker_type") == "dhan":
            broker = entry["broker"]
            client = getattr(broker, "client", None) or getattr(broker, "_client", None)
            if client is not None:
                return client
    raise HTTPException(503, "No active Dhan data-feed account. Mark a Dhan account as the data feed in Settings → Accounts.")


def segment_for(exchange: str) -> str:
    return "BSE_FNO" if exchange == "BFO" else "NSE_FNO"


def _f(v) -> float:
    try:
        return float(v or 0)
    except (TypeError, ValueError):
        return 0.0


def parse_chain(data: dict) -> tuple[float, dict[float, dict[str, Quote]]]:
    spot = _f(data.get("last_price"))
    strikes: dict[float, dict[str, Quote]] = {}
    for strike_text, contracts in (data.get("oc") or {}).items():
        try:
            k = float(strike_text)
        except ValueError:
            continue
        row = {}
        for side, key in (("ce", "CE"), ("pe", "PE")):
            raw = (contracts or {}).get(side) or {}
            ltp = _f(raw.get("last_price"))
            if ltp <= 0:
                continue
            iv = _f(raw.get("implied_volatility"))
            row[key] = Quote(
                ltp=ltp, bid=_f(raw.get("top_bid_price")), ask=_f(raw.get("top_ask_price")),
                iv=iv / 100.0 if iv > 0 else None, security_id=str(raw.get("security_id") or ""),
                oi=_f(raw.get("oi")), volume=_f(raw.get("volume")),
            )
        if row:
            strikes[k] = row
    return spot, strikes


async def _expiries(client, symbol: str) -> list[str]:
    hit = _expiry_cache.get(symbol)
    if hit and time.monotonic() - hit[0] < _EXPIRY_TTL:
        return hit[1]
    sec = await asyncio.to_thread(client.resolve_underlying_security_id, symbol)
    if not sec:
        raise HTTPException(503, f"Dhan underlying id not found for {symbol}")
    exps = await asyncio.to_thread(client.get_option_expiry_list, sec)
    today = datetime.now(IST).date().isoformat()
    exps = sorted(e for e in exps if e >= today)
    _expiry_cache[symbol] = (time.monotonic(), exps)
    return exps


async def _chain(client, symbol: str, expiry: str) -> dict:
    global _last_chain_call
    key = (symbol, expiry)
    async with _chain_lock:
        hit = _chain_cache.get(key)
        if hit and time.monotonic() - hit[0] < _CHAIN_TTL:
            return hit[1]
        wait = _CHAIN_MIN_SPACING - (time.monotonic() - _last_chain_call)
        if wait > 0:
            await asyncio.sleep(wait)
        sec = await asyncio.to_thread(client.resolve_underlying_security_id, symbol)
        try:
            resp = await asyncio.wait_for(asyncio.to_thread(client._data_api_post, "optionchain", {
                "UnderlyingScrip": int(sec), "UnderlyingSeg": "IDX_I", "Expiry": expiry,
            }), timeout=30)
        finally:
            _last_chain_call = time.monotonic()
        data = resp.get("data") or {}
        _chain_cache[key] = (time.monotonic(), data)
        return data


async def realized_vol(symbol: str) -> tuple[Optional[float], Optional[float]]:
    """Annualised close-to-close realized volatility over the last 10 and 20 sessions."""
    hit = _rv_cache.get(symbol)
    if hit and time.monotonic() - hit[0] < _RV_TTL:
        return hit[1]
    try:
        from sqlalchemy import text
        from app.db.models import AsyncSessionLocal

        async with AsyncSessionLocal() as s:
            rows = (await s.execute(text(
                "SELECT DISTINCT ON (date) date, close FROM index_candles "
                "WHERE instrument = :sym AND close > 0 ORDER BY date DESC, timestamp DESC LIMIT 25"
            ), {"sym": symbol})).all()
        closes = [float(r[1]) for r in sorted(rows, key=lambda r: r[0])]
        today = datetime.now(IST).date().isoformat()
        if rows and max(r[0] for r in rows) == today and datetime.now(IST).hour < 16:
            closes = closes[:-1]  # today's partial session

        def rv(n: int) -> Optional[float]:
            c = closes[-(n + 1):]
            if len(c) < n + 1:
                return None
            rets = [math.log(c[i] / c[i - 1]) for i in range(1, len(c))]
            mean = sum(rets) / len(rets)
            var = sum((x - mean) ** 2 for x in rets) / (len(rets) - 1)
            return math.sqrt(var) * math.sqrt(252)

        out = (rv(10), rv(20))
    except Exception:
        logger.warning("vol_strategies: realized vol unavailable for %s", symbol, exc_info=True)
        out = (None, None)
    _rv_cache[symbol] = (time.monotonic(), out)
    return out


async def _events_until(expiry: date) -> list[dict]:
    try:
        from app.market_events.routes import build_market_events

        days = max(1, (expiry - datetime.now(IST).date()).days + 1)
        data = await asyncio.wait_for(build_market_events(days=min(days, 60), news_limit=1), timeout=25)
        return [e for e in data["events"] if e["impact"] in ("high", "medium") and e["date"] <= expiry.isoformat()]
    except Exception:
        logger.warning("vol_strategies: events unavailable", exc_info=True)
        return []


async def _future(client, symbol: str, exchange: str) -> Optional[FutureQuote]:
    hit = _future_cache.get(symbol)
    if hit and time.monotonic() - hit[0] < 3600:
        info = hit[1]
    else:
        try:
            info = await asyncio.to_thread(client.resolve_index_future, symbol, exchange)
        except Exception:
            logger.warning("vol_strategies: future lookup failed for %s", symbol, exc_info=True)
            info = None
        _future_cache[symbol] = (time.monotonic(), info)
    if not info or not info.get("security_id"):
        return None
    ltp = await asyncio.to_thread(client.get_ltp, segment_for(exchange), info["security_id"])
    return FutureQuote(security_id=str(info["security_id"]), symbol=info.get("trading_symbol") or f"{symbol} FUT",
                       expiry=info["expiry"], ltp=float(ltp or 0), lot_size=int(info.get("lot_size") or 0))


async def load_context(symbol: str, *, need_next: bool = False, need_future: bool = False) -> MarketContext:
    symbol = symbol.upper()
    if symbol not in SUPPORTED:
        raise HTTPException(400, f"Supported indices: {', '.join(SUPPORTED)}")
    inst = get_instrument(symbol)
    client = await data_feed_client()
    exps = await _expiries(client, symbol)
    if not exps:
        raise HTTPException(503, f"Dhan returned no active expiries for {symbol}")
    wanted = exps[:2] if need_next else exps[:1]
    chains, spot = [], 0.0
    try:
        for e in wanted:
            data = await _chain(client, symbol, e)
            s, strikes = parse_chain(data)
            spot = spot or s
            if strikes:
                chains.append(ExpiryChain(expiry=date.fromisoformat(e), strikes=strikes))
    except asyncio.TimeoutError:
        raise HTTPException(504, "Dhan option-chain request timed out")
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("vol_strategies: chain fetch failed")
        raise HTTPException(502, f"Dhan option-chain request failed: {exc}")
    if not chains or spot <= 0:
        raise HTTPException(503, "Option chain is empty (market closed or data feed unavailable)")

    rv10, rv20 = await realized_vol(symbol)
    events = await _events_until(chains[0].expiry)
    exchange = inst.option_exchange.value
    ctx = MarketContext(
        symbol=symbol, spot=spot, lot_size=int(inst.lot_size), strike_interval=float(inst.strike_interval),
        exchange=exchange, now=datetime.now(IST), expiries=chains, rv10=rv10, rv20=rv20, events=events,
    )
    if need_future:
        fut = await _future(client, symbol, exchange)
        if fut and fut.ltp <= 0:
            k = ctx.atm_strike(0)
            fut.ltp = round(k + ctx.quote(0, k, "CE").ltp - ctx.quote(0, k, "PE").ltp, 2)
        if fut and fut.lot_size <= 0:
            fut.lot_size = ctx.lot_size
        ctx.future = fut
    return ctx
