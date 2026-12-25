"""Black-Scholes pricing, Greeks and implied-volatility solver (European index options)."""

from __future__ import annotations

import math
from typing import Optional

RISK_FREE_RATE = 0.065
MIN_T = 1.0 / (365 * 24)  # one hour, avoids zero-time singularities intraday

_SQRT2 = math.sqrt(2.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)


def ncdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / _SQRT2))


def npdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / _SQRT_2PI


def intrinsic(spot: float, strike: float, option_type: str) -> float:
    return max(spot - strike, 0.0) if option_type == "CE" else max(strike - spot, 0.0)


def _d1_d2(spot: float, strike: float, t: float, sigma: float, r: float) -> tuple[float, float]:
    vt = sigma * math.sqrt(t)
    d1 = (math.log(spot / strike) + (r + 0.5 * sigma * sigma) * t) / vt
    return d1, d1 - vt


def bs_price(spot: float, strike: float, t: float, sigma: float, option_type: str,
             r: float = RISK_FREE_RATE) -> float:
    if t <= 0 or sigma <= 0 or spot <= 0:
        return intrinsic(spot, strike, option_type)
    d1, d2 = _d1_d2(spot, strike, t, sigma, r)
    disc = math.exp(-r * t)
    if option_type == "CE":
        return spot * ncdf(d1) - strike * disc * ncdf(d2)
    return strike * disc * ncdf(-d2) - spot * ncdf(-d1)


def bs_greeks(spot: float, strike: float, t: float, sigma: float, option_type: str,
              r: float = RISK_FREE_RATE) -> dict:
    """Per-unit Greeks. theta is per calendar day, vega per 1 volatility point."""
    t = max(t, MIN_T)
    if sigma <= 0 or spot <= 0:
        itm = intrinsic(spot, strike, option_type) > 0
        delta = (1.0 if option_type == "CE" else -1.0) if itm else 0.0
        return {"delta": delta, "gamma": 0.0, "theta": 0.0, "vega": 0.0}
    d1, d2 = _d1_d2(spot, strike, t, sigma, r)
    disc = math.exp(-r * t)
    pdf = npdf(d1)
    gamma = pdf / (spot * sigma * math.sqrt(t))
    vega = spot * pdf * math.sqrt(t) / 100.0
    common = -spot * pdf * sigma / (2.0 * math.sqrt(t))
    if option_type == "CE":
        delta = ncdf(d1)
        theta = (common - r * strike * disc * ncdf(d2)) / 365.0
    else:
        delta = ncdf(d1) - 1.0
        theta = (common + r * strike * disc * ncdf(-d2)) / 365.0
    return {"delta": delta, "gamma": gamma, "theta": theta, "vega": vega}


def implied_vol(price: float, spot: float, strike: float, t: float, option_type: str,
                r: float = RISK_FREE_RATE) -> Optional[float]:
    """Bisection IV solver. Returns None when the price is outside no-arbitrage bounds."""
    if price is None or price <= 0 or spot <= 0 or t <= 0:
        return None
    lo_bound = max(bs_price(spot, strike, t, 1e-4, option_type, r), 0.0)
    if price < lo_bound - 1e-6:
        return None
    lo, hi = 1e-4, 5.0
    if bs_price(spot, strike, t, hi, option_type, r) < price:
        return None
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if bs_price(spot, strike, t, mid, option_type, r) < price:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-6:
            break
    return 0.5 * (lo + hi)


def lognormal_pdf(x: float, spot: float, t: float, sigma: float) -> float:
    if x <= 0 or t <= 0 or sigma <= 0:
        return 0.0
    vt = sigma * math.sqrt(t)
    z = (math.log(x / spot) + 0.5 * vt * vt) / vt
    return npdf(z) / (x * vt)
