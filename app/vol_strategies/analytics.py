"""Payoff analytics for an order basket: max profit / max loss, breakevens, POP, Greeks."""

from __future__ import annotations

import math

from app.vol_strategies.context import MarketContext
from app.vol_strategies.pricing import bs_greeks, bs_price, intrinsic, lognormal_pdf

_SIGN = {"BUY": 1, "SELL": -1}


def _horizon_idx(legs: list[dict]) -> int:
    opt_idx = [l["expiry_idx"] for l in legs if l["instrument_type"] == "OPTION"]
    return min(opt_idx) if opt_idx else 0


def _value(ctx: MarketContext, leg: dict, spot: float, t_left: float) -> float:
    if leg["instrument_type"] == "FUTURE":
        return spot
    if t_left <= 1e-9:
        return intrinsic(spot, leg["strike"], leg["option_type"])
    return bs_price(spot, leg["strike"], t_left, leg.get("iv") or 0.0, leg["option_type"])


def pnl_at(ctx: MarketContext, legs: list[dict], spot: float, at_horizon: bool = True) -> float:
    """Basket P&L (₹). ``at_horizon`` = at the nearest option expiry, else theoretical value now."""
    h = _horizon_idx(legs)
    t_h = ctx.t_years(h)
    total = 0.0
    for leg in legs:
        if leg["instrument_type"] == "OPTION":
            t_leg = ctx.t_years(leg["expiry_idx"])
            t_left = (t_leg - t_h) if at_horizon else t_leg
            val = _value(ctx, leg, spot, max(t_left, 0.0))
        else:
            val = spot
        total += _SIGN[leg["side"]] * (val - leg["premium"]) * leg["quantity"]
    return total


def _grid(ctx: MarketContext, legs: list[dict], sigma_pts: float) -> list[float]:
    s = ctx.spot
    half = max(0.10 * s, 5 * sigma_pts)
    lo, hi = max(s - half, s * 0.05), s + half
    n = 600
    pts = {lo + (hi - lo) * i / n for i in range(n + 1)}
    pts |= {l["strike"] for l in legs if l["instrument_type"] == "OPTION" and lo <= l["strike"] <= hi}
    pts.add(s)
    return sorted(pts)


def _breakevens(xs: list[float], ys: list[float]) -> list[float]:
    out = []
    for i in range(1, len(xs)):
        a, b = ys[i - 1], ys[i]
        if a == 0 and (not out or abs(out[-1] - xs[i - 1]) > 1e-6):
            out.append(xs[i - 1])
        elif a * b < 0:
            out.append(xs[i - 1] + (xs[i] - xs[i - 1]) * (-a) / (b - a))
    return [round(x, 1) for x in out]


def _edge_trend(ctx: MarketContext, legs: list[dict], side: str) -> float:
    """P&L slope far beyond the grid: >0 means profit keeps growing, <0 loss keeps growing."""
    s = ctx.spot
    if side == "up":
        return pnl_at(ctx, legs, s * 1.60) - pnl_at(ctx, legs, s * 1.50)
    return pnl_at(ctx, legs, s * 0.40) - pnl_at(ctx, legs, s * 0.50)


def position_greeks(ctx: MarketContext, legs: list[dict]) -> dict:
    g = {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}
    for leg in legs:
        sign = _SIGN[leg["side"]] * leg["quantity"]
        if leg["instrument_type"] == "FUTURE":
            g["delta"] += sign
            continue
        lg = bs_greeks(ctx.spot, leg["strike"], ctx.t_years(leg["expiry_idx"]), leg.get("iv") or 0.0, leg["option_type"])
        for k in g:
            g[k] += sign * lg[k]
    return {
        "delta_units": round(g["delta"], 2),
        "delta_lots": round(g["delta"] / ctx.lot_size, 3),
        "gamma": round(g["gamma"], 4),
        "theta_per_day": round(g["theta"], 0),
        "vega_per_vol_pt": round(g["vega"], 0),
    }


def _outcome_stats(ctx: MarketContext, xs: list[float], ys: list[float], t: float, sigma: float):
    """(probability of profit, expected P&L) at the horizon under a driftless lognormal."""
    if not sigma or sigma <= 0 or t <= 0:
        return None, None
    pop_num = ev_num = den = 0.0
    for i in range(1, len(xs)):
        w = (xs[i] - xs[i - 1]) * 0.5 * (lognormal_pdf(xs[i], ctx.spot, t, sigma) + lognormal_pdf(xs[i - 1], ctx.spot, t, sigma))
        mid = (ys[i] + ys[i - 1]) / 2
        den += w
        ev_num += w * mid
        if mid > 0:
            pop_num += w
    if not den:
        return None, None
    return pop_num / den, ev_num / den


def evaluate(ctx: MarketContext, legs: list[dict]) -> dict:
    h = _horizon_idx(legs)
    t_h = ctx.t_years(h)
    sigma = ctx.atm_iv(h)
    sigma_pts = ctx.spot * sigma * math.sqrt(t_h)
    xs = _grid(ctx, legs, sigma_pts)
    ys = [pnl_at(ctx, legs, x) for x in xs]
    today = [pnl_at(ctx, legs, x, at_horizon=False) for x in xs]

    eps = 1.0
    up, down = _edge_trend(ctx, legs, "up"), _edge_trend(ctx, legs, "down")
    profit_unlimited = up > eps or down > eps
    loss_unlimited = up < -eps or down < -eps
    max_profit = max(ys)
    max_loss = min(ys)

    pop, ev_iv = _outcome_stats(ctx, xs, ys, t_h, sigma)
    rv = ctx.rv20 or ctx.rv10
    ev_rv = _outcome_stats(ctx, xs, ys, t_h, rv)[1] if rv else None

    net_premium = sum(-_SIGN[l["side"]] * l["premium"] * l["quantity"] for l in legs if l["instrument_type"] == "OPTION")

    scenarios = []
    for label, move in [("-10%", -0.10), ("-5%", -0.05), ("-2%", -0.02), ("-1σ", -sigma_pts / ctx.spot), ("Unchanged", 0.0),
                        ("+1σ", sigma_pts / ctx.spot), ("+2%", 0.02), ("+5%", 0.05), ("+10%", 0.10)]:
        px = ctx.spot * (1 + move)
        scenarios.append({"label": label, "spot": round(px, 1), "pnl": round(pnl_at(ctx, legs, px), 0)})

    step = max(1, len(xs) // 160)
    chart = [{"spot": round(xs[i], 1), "expiry": round(ys[i], 0), "today": round(today[i], 0)} for i in range(0, len(xs), step)]

    estimated = len({l["expiry_idx"] for l in legs if l["instrument_type"] == "OPTION"}) > 1
    rr = (max_profit / abs(max_loss)) if (not profit_unlimited and not loss_unlimited and max_loss < 0) else None
    return {
        "max_profit": None if profit_unlimited else round(max_profit, 0),
        "max_profit_unlimited": profit_unlimited,
        "max_loss": None if loss_unlimited else round(max_loss, 0),
        "max_loss_unlimited": loss_unlimited,
        "max_loss_in_range": round(max_loss, 0),
        "max_profit_in_range": round(max_profit, 0),
        "range": [round(xs[0], 0), round(xs[-1], 0)],
        "breakevens": _breakevens(xs, ys),
        "net_premium": round(net_premium, 0),
        "premium_type": "credit" if net_premium > 0 else "debit",
        "probability_of_profit": round(pop, 3) if pop is not None else None,
        "reward_to_risk": round(rr, 2) if rr is not None else None,
        # Expected P&L at the horizon. At implied vol it is ~0 minus the
        # bid/ask paid (options are priced for that); the edge shows up when
        # the index keeps moving like it has (realized vol).
        "expected_pnl_iv": round(ev_iv, 0) if ev_iv is not None else None,
        "expected_pnl_rv": round(ev_rv, 0) if ev_rv is not None else None,
        "realized_vol": round(rv, 4) if rv else None,
        "greeks": position_greeks(ctx, legs),
        "scenarios": scenarios,
        "chart": chart,
        "horizon_expiry": ctx.chain(h).expiry.isoformat(),
        "sigma_points": round(sigma_pts, 1),
        "estimated": estimated,
    }


def liquidity_warnings(legs: list[dict]) -> list[str]:
    out = []
    for l in legs:
        if l["instrument_type"] != "OPTION":
            continue
        name = f"{l['strike']:g} {l['option_type']}"
        if l["premium"] < 1:
            out.append(f"{name}: premium below ₹1 — fills may be poor.")
        bid, ask = l.get("bid") or 0, l.get("ask") or 0
        if bid > 0 and ask > 0 and (ask - bid) / max(l["premium"], 0.05) > 0.10:
            out.append(f"{name}: wide bid/ask ({bid:g}/{ask:g}); market order may slip.")
        if not l.get("iv"):
            out.append(f"{name}: implied volatility unavailable; Greeks for this leg are approximate.")
    return out
