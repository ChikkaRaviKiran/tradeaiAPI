"""Volatility checklist: edge filter, event-day rule, volatility-based stop & sizing."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from datetime import date, datetime
from typing import Optional

from app.vol_concepts import iv_history
from app.vol_strategies.charges import basket_charges
from app.vol_strategies.context import IST, MarketContext, PreviewError
from app.vol_strategies.pricing import bs_price

logger = logging.getLogger(__name__)

SYMBOLS = ("NIFTY", "SENSEX")
TRADING_DAYS = 252
_CACHE_TTL = 90.0
_cache: dict[str, tuple[float, dict]] = {}
_lock = asyncio.Lock()


# ── 1. volatility-edge filter ─────────────────────────────────────────────
def edge_verdict(iv: float, rv: Optional[float], iv_pctl: Optional[float]) -> dict:
    ratio = iv / rv if rv else None
    reasons = []
    if ratio is None:
        status = "unknown"
        reasons.append("Realized volatility unavailable.")
    elif ratio >= 1.1:
        status = "edge"
        reasons.append(f"IV {iv * 100:.1f}% is {ratio:.2f}× realized {rv * 100:.1f}% — options are expensive, selling has an edge.")
    elif ratio >= 0.9:
        status = "marginal"
        reasons.append(f"IV {iv * 100:.1f}% ≈ realized {rv * 100:.1f}% (ratio {ratio:.2f}) — premium is only fairly priced.")
    else:
        status = "no_edge"
        reasons.append(f"IV {iv * 100:.1f}% is below realized {rv * 100:.1f}% (ratio {ratio:.2f}) — options are cheap, selling has no edge.")
    if iv_pctl is not None:
        if iv_pctl >= 50:
            reasons.append(f"IV Percentile {iv_pctl:.0f}: IV is higher than on {iv_pctl:.0f}% of the past year's days (supports selling).")
        elif iv_pctl < 20:
            reasons.append(f"IV Percentile {iv_pctl:.0f}: IV is near its 1-year low — premium is thin.")
        else:
            reasons.append(f"IV Percentile {iv_pctl:.0f}: IV is mid-range for the year.")
    return {"status": status, "iv_rv_ratio": round(ratio, 2) if ratio else None, "reasons": reasons}


# ── 2. event-day rule ─────────────────────────────────────────────────────
def classify_events(events: list[dict], session: date, next_session: date) -> dict:
    """Split high-impact events into the trading session vs overnight-before-next-open."""
    today, overnight, watch = [], [], []
    for e in events:
        try:
            d = date.fromisoformat(e["date"])
        except (KeyError, ValueError):
            continue
        t = e.get("time_ist") or ""
        in_session = d == session and (not t or t < "15:30")
        is_overnight = (d == session and t >= "15:30") or (session < d < next_session) or (d == next_session and t and t < "09:15")
        item = {k: e.get(k) for k in ("date", "time_ist", "title", "country", "category", "impact")}
        if e.get("impact") == "high":
            if in_session:
                today.append(item)
            elif is_overnight:
                overnight.append(item)
        elif e.get("impact") == "medium" and (in_session or is_overnight):
            watch.append(item)
    if today:
        status, msg = "block", "High-impact event during the session — don't sell premium today."
    elif overnight:
        status, msg = "caution", "High-impact event overnight — avoid carrying short options into it; intraday-only is OK."
    else:
        status, msg = "clear", "No high-impact event today or overnight."
    return {"status": status, "message": msg, "today": today, "overnight": overnight, "watch": watch}


# ── 3. volatility-based stop & sizing ─────────────────────────────────────
def sizing(ctx: MarketContext, iv: float) -> dict:
    """Per-lot numbers for a short ATM straddle (the reference premium-selling position)."""
    spot, lot = ctx.spot, ctx.lot_size
    sigma_day = spot * iv / math.sqrt(TRADING_DAYS)
    k = ctx.atm_strike(0)
    ce, pe = ctx.quote(0, k, "CE"), ctx.quote(0, k, "PE")
    ce_px, _ = ce.exec_price("SELL")
    pe_px, _ = pe.exec_price("SELL")
    credit_pts = ce_px + pe_px
    t = ctx.t_years(0)
    iv_ce, iv_pe = ctx.iv(0, k, "CE") or iv, ctx.iv(0, k, "PE") or iv

    def straddle(s: float) -> float:
        return bs_price(s, k, t, iv_ce, "CE") + bs_price(s, k, t, iv_pe, "PE")

    base = straddle(spot)
    move_loss_pts = max(straddle(spot + sigma_day), straddle(spot - sigma_day)) - base
    slippage_pts = max(0.0, (ce.ltp - ce_px)) + max(0.0, (pe.ltp - pe_px))
    loss_pts = move_loss_pts + slippage_pts
    legs = [{"side": "SELL", "instrument_type": "OPTION", "premium": ce_px, "quantity": lot},
            {"side": "SELL", "instrument_type": "OPTION", "premium": pe_px, "quantity": lot}]
    charges = basket_charges(legs, ctx.exchange)["round_trip"]
    loss_per_lot = loss_pts * lot + charges
    return {
        "lot_size": lot, "atm_strike": k,
        "sigma_day_pts": round(sigma_day, 1), "sigma_day_pct": round(iv / math.sqrt(TRADING_DAYS) * 100, 2),
        "sigma_expiry_pts": round(ctx.sigma_points(0), 1),
        "stop_upper": round(spot + sigma_day, 1), "stop_lower": round(spot - sigma_day, 1),
        "straddle_credit_pts": round(credit_pts, 2), "credit_per_lot": round(credit_pts * lot, 0),
        "loss_at_stop_per_lot": round(loss_per_lot, 0),
        "premium_stop_pts": round(credit_pts + loss_pts, 2),
        "premium_stop_pct": round(loss_pts / credit_pts * 100, 0) if credit_pts else None,
        "charges_per_lot": charges,
        "margin_per_lot": None,
    }


def decide(edge: dict, events: dict, rank: dict, dte: float) -> dict:
    reasons = []
    if events["status"] == "block":
        return {"action": "DONT_SELL", "label": "Don't sell premium", "size_factor": 0.0,
                "reasons": [events["message"]] + [f"{e['title']} ({e['date']})" for e in events["today"]]}
    if edge["status"] == "no_edge":
        return {"action": "DONT_SELL", "label": "Don't sell premium", "size_factor": 0.0, "reasons": edge["reasons"][:1]}
    factor = 1.0
    if edge["status"] in ("marginal", "unknown"):
        factor = 0.5
        reasons.append("Edge is marginal → half size.")
    if rank.get("iv_percentile") is not None and rank["iv_percentile"] < 20:
        factor = min(factor, 0.5)
        reasons.append("IV near its 1-year low → half size.")
    if dte < 1:
        factor = min(factor, 0.5)
        reasons.append("Expiry day: gamma risk is extreme → half size, tight stop.")
    if events["status"] == "caution":
        reasons.append("Overnight event → intraday only; close before 15:30.")
    if factor == 1.0:
        return {"action": "SELL", "label": "Sell premium — full size", "size_factor": 1.0,
                "reasons": ["Volatility edge present, no blocking event."] + reasons}
    return {"action": "SELL_SMALL", "label": "Sell premium — small size", "size_factor": factor, "reasons": reasons}


# ── orchestration ─────────────────────────────────────────────────────────
async def _session_dates() -> tuple[date, date, bool]:
    from app.core.holidays import is_market_holiday, next_trading_date

    now = datetime.now(IST)
    today = now.date()
    open_today = not await asyncio.to_thread(is_market_holiday, today)
    session = today if open_today and now.time() < datetime.strptime("15:30", "%H:%M").time() else await asyncio.to_thread(next_trading_date, today)
    nxt = await asyncio.to_thread(next_trading_date, session)
    return session, nxt, open_today


async def _margin_per_lot(ctx: MarketContext, k: float) -> Optional[float]:
    from app.vol_strategies.service import attach_margin

    legs = []
    for opt in ("CE", "PE"):
        q = ctx.quote(0, k, opt)
        legs.append({"side": "SELL", "quantity": ctx.lot_size, "security_id": q.security_id, "premium": q.exec_price("SELL")[0]})
    pv = await attach_margin({"legs": legs, "metrics": {}}, ctx.exchange)
    return pv["metrics"].get("margin_required")


async def symbol_checklist(symbol: str, events: list[dict], session: date, nxt: date, open_today: bool) -> dict:
    from app.vol_strategies.market import load_context

    ctx = await load_context(symbol)
    dte = ctx.days_to_expiry(0)
    if dte < 1:
        ctx = await load_context(symbol, need_next=True)
    iv_live = ctx.atm_iv(0)
    iv_rank_basis = ctx.atm_iv(1) if dte < 1 and len(ctx.expiries) > 1 else iv_live

    try:
        await asyncio.wait_for(iv_history.ensure_backfill(symbol), timeout=40)
    except asyncio.TimeoutError:
        logger.warning("vol_concepts: IV backfill still running for %s", symbol)
    today = datetime.now(IST).date()
    if open_today and not ctx.stale and datetime.now(IST).time() >= datetime.strptime("09:30", "%H:%M").time():
        iv_history.record(symbol, today, iv_rank_basis)
    rank = iv_history.rank_stats(iv_rank_basis, iv_history.history(symbol), today)

    rv = ctx.rv20 or ctx.rv10
    edge = edge_verdict(iv_rank_basis, rv, rank["iv_percentile"])
    ev = classify_events(events, session, nxt)
    size = sizing(ctx, iv_live)
    try:
        size["margin_per_lot"] = await _margin_per_lot(ctx, size["atm_strike"])
    except Exception:
        logger.info("vol_concepts: margin unavailable for %s", symbol, exc_info=True)
    return {
        "symbol": symbol, "spot": ctx.spot, "expiry": ctx.chain(0).expiry.isoformat(), "days_to_expiry": round(dte, 2),
        "data_source": ctx.data_source, "data_as_of": ctx.data_as_of, "data_notice": ctx.data_notice,
        "atm_iv": round(iv_live, 4), "iv_rank_basis": round(iv_rank_basis, 4),
        "rv10": round(ctx.rv10, 4) if ctx.rv10 else None, "rv20": round(ctx.rv20, 4) if ctx.rv20 else None,
        **rank, "edge": edge, "events": ev, "sizing": size, "decision": decide(edge, ev, rank, dte),
    }


async def checklist() -> dict:
    async with _lock:
        hit = _cache.get("all")
        if hit and time.monotonic() - hit[0] < _CACHE_TTL:
            return hit[1]
        session, nxt, open_today = await _session_dates()
        try:
            from app.market_events.routes import build_market_events

            events = (await asyncio.wait_for(build_market_events(days=10, news_limit=1), timeout=30))["events"]
        except Exception:
            logger.warning("vol_concepts: events unavailable", exc_info=True)
            events = []
        out = {"generated_at": datetime.now(IST).isoformat(), "session_date": session.isoformat(),
               "next_session": nxt.isoformat(), "market_open_today": open_today, "symbols": {}}
        for sym in SYMBOLS:
            try:
                out["symbols"][sym] = await symbol_checklist(sym, events, session, nxt, open_today)
            except PreviewError as exc:
                out["symbols"][sym] = {"symbol": sym, "error": str(exc)}
            except Exception as exc:
                detail = getattr(exc, "detail", None) or str(exc)
                logger.warning("vol_concepts: %s failed: %s", sym, detail)
                out["symbols"][sym] = {"symbol": sym, "error": str(detail)}
        _cache["all"] = (time.monotonic(), out)
        return out
