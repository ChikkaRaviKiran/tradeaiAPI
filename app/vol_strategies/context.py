"""Market snapshot used by the strategy builders (pure data, no I/O)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, time
from typing import Optional

import pytz

from app.vol_strategies.pricing import MIN_T, implied_vol

IST = pytz.timezone("Asia/Kolkata")
EXPIRY_CLOSE = time(15, 30)


class PreviewError(Exception):
    """A strategy can't be built from the current market data / parameters."""


def years_to(expiry: date, now: datetime) -> float:
    """Years until 15:30 IST on ``expiry`` (floored at one hour)."""
    close = IST.localize(datetime.combine(expiry, EXPIRY_CLOSE))
    now = now if now.tzinfo else IST.localize(now)
    return max((close - now).total_seconds() / (365 * 86400), MIN_T)


@dataclass
class Quote:
    ltp: float
    bid: float = 0.0
    ask: float = 0.0
    iv: Optional[float] = None  # decimal (0.12 == 12%), as published by the broker
    security_id: str = ""
    oi: float = 0.0
    volume: float = 0.0

    def exec_price(self, side: str) -> tuple[float, str]:
        """Expected MARKET fill: BUY at ask, SELL at bid; LTP when the quote is missing or implausible."""
        if self.bid > 0 and self.ask >= self.bid:
            px = self.ask if side == "BUY" else self.bid
            if 0.5 * self.ltp <= px <= 1.5 * self.ltp + 1:
                return px, "ask" if side == "BUY" else "bid"
        return self.ltp, "ltp"


@dataclass
class ExpiryChain:
    expiry: date
    strikes: dict[float, dict[str, Quote]]


@dataclass
class FutureQuote:
    security_id: str
    symbol: str
    expiry: date
    ltp: float
    lot_size: int


@dataclass
class MarketContext:
    symbol: str
    spot: float
    lot_size: int
    strike_interval: float
    exchange: str  # NFO / BFO
    now: datetime
    expiries: list[ExpiryChain]
    rv10: Optional[float] = None
    rv20: Optional[float] = None
    events: list[dict] = field(default_factory=list)
    future: Optional[FutureQuote] = None
    data_source: str = "live"  # "live" or "saved" (last good snapshot during a data outage)
    data_as_of: Optional[str] = None
    data_notice: Optional[str] = None

    @property
    def stale(self) -> bool:
        return self.data_source != "live"

    # ── time ────────────────────────────────────────────────────────────
    def t_years(self, idx: int) -> float:
        return years_to(self.chain(idx).expiry, self.now)

    def days_to_expiry(self, idx: int = 0) -> float:
        return self.t_years(idx) * 365

    # ── chain access ────────────────────────────────────────────────────
    def chain(self, idx: int) -> ExpiryChain:
        if idx >= len(self.expiries):
            raise PreviewError("Next-week expiry data is not available for this strategy")
        return self.expiries[idx]

    def _tradable(self, idx: int, strike: float, opt: str) -> bool:
        q = self.chain(idx).strikes.get(strike, {}).get(opt)
        return q is not None and q.ltp > 0

    def quote(self, idx: int, strike: float, opt: str) -> Quote:
        q = self.chain(idx).strikes.get(float(strike), {}).get(opt)
        if q is None or q.ltp <= 0:
            raise PreviewError(f"No live price for {self.symbol} {strike:g} {opt} ({self.chain(idx).expiry})")
        return q

    def atm_strike(self, idx: int = 0) -> float:
        both = [k for k in self.chain(idx).strikes if self._tradable(idx, k, "CE") and self._tradable(idx, k, "PE")]
        if not both:
            raise PreviewError("Option chain has no strikes with both CE and PE prices")
        return min(both, key=lambda k: (abs(k - self.spot), k))

    def snap(self, idx: int, target: float, opt: str, direction: str = "nearest") -> float:
        """Closest tradable strike to ``target``; 'down' => <= target, 'up' => >= target."""
        strikes = sorted(k for k in self.chain(idx).strikes if self._tradable(idx, k, opt))
        if not strikes:
            raise PreviewError(f"No tradable {opt} strikes in the chain")
        if direction == "down":
            cands = [k for k in strikes if k <= target + 1e-9]
            if cands:
                return cands[-1]
        elif direction == "up":
            cands = [k for k in strikes if k >= target - 1e-9]
            if cands:
                return cands[0]
        return min(strikes, key=lambda k: abs(k - target))

    # ── volatility ──────────────────────────────────────────────────────
    def iv(self, idx: int, strike: float, opt: str) -> Optional[float]:
        q = self.quote(idx, strike, opt)
        if q.iv and q.iv > 0:
            return q.iv
        return implied_vol(q.ltp, self.spot, strike, self.t_years(idx), opt)

    def atm_iv(self, idx: int = 0) -> float:
        k = self.atm_strike(idx)
        vals = [v for v in (self.iv(idx, k, "CE"), self.iv(idx, k, "PE")) if v]
        if not vals:
            raise PreviewError("Could not determine ATM implied volatility")
        return sum(vals) / len(vals)

    def sigma_points(self, idx: int = 0) -> float:
        """1-standard-deviation move (index points) expected by the market until expiry."""
        return self.spot * self.atm_iv(idx) * math.sqrt(self.t_years(idx))
