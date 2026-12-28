"""Daily ATM implied-volatility history (for IV Rank / IV Percentile).

Backfilled once from ``option_candles`` (ATM straddle at 15:15 on the nearest
expiry, expiry days skipped) and then kept current from the live chain.
Stored in ``data/iv_history.json`` as ``{symbol: {"YYYY-MM-DD": iv}}``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Optional

from app.vol_strategies.context import IST, years_to
from app.vol_strategies.pricing import implied_vol

logger = logging.getLogger(__name__)

STORE = Path(__file__).resolve().parent.parent.parent / "data" / "iv_history.json"
LOOKBACK_DAYS = 400
RANK_WINDOW = 252
MIN_HISTORY = 60
# Weekly expiries moved to NIFTY=Tuesday / SENSEX=Thursday in Sept 2025; older
# rows can't be dated with the current weekday rule.
HISTORY_FLOOR = date(2025, 9, 1)
IV_SANE = (0.04, 0.60)
BACKFILL_BLOCKED_FROM = time(9, 0)
BACKFILL_BLOCKED_UNTIL = time(15, 45)

_lock = threading.Lock()
_backfill_lock = asyncio.Lock()
_backfilled: set[str] = set()

_BFO_MONTH = {c: i + 1 for i, c in enumerate("123456789OND")}


def parse_expiry(s: str) -> Optional[date]:
    """DDMMMYY (09APR26), numeric YYMDD/YYMMDD (26423), BFO weekly YY+M+DD (26D17)."""
    s = (s or "").strip().upper()
    try:
        return datetime.strptime(s, "%d%b%y").date()
    except ValueError:
        pass
    if len(s) == 5 and s[:2].isdigit() and s[2] in _BFO_MONTH and s[3:].isdigit():
        try:
            return date(2000 + int(s[:2]), _BFO_MONTH[s[2]], int(s[3:]))
        except ValueError:
            return None
    if s.isdigit() and 5 <= len(s) <= 6:
        try:
            return date(2000 + int(s[:2]), int(s[2:-2]), int(s[-2:]))
        except ValueError:
            return None
    return None


def atm_iv_for_day(d: date, rows: list[tuple], expiry: date) -> Optional[float]:
    """ATM IV on day ``d`` from 15:15 closes.

    ``rows``: (expiry_str, strike, option_type, close). The stored expiry label is
    only used to pick the nearest contract series; time-to-expiry comes from the
    exchange ``expiry`` date (stored labels were wrong after the Sept-2025 weekday
    change). Expiry days and implausible values are skipped.
    """
    if expiry <= d:
        return None
    by_label: dict[date, dict[float, dict[str, float]]] = {}
    for exp_s, strike, opt, close in rows:
        lab = parse_expiry(exp_s)
        if lab is None or not close or close <= 0:
            continue
        by_label.setdefault(lab, {}).setdefault(float(strike), {})[opt] = float(close)
    if not by_label:
        return None
    series = by_label[min(by_label)]
    pairs = [(k, v["CE"], v["PE"]) for k, v in series.items() if "CE" in v and "PE" in v]
    if not pairs:
        return None
    k, ce, pe = min(pairs, key=lambda x: abs(x[1] - x[2]))
    if abs(ce - pe) > 0.6 * (ce + pe):
        return None  # no balanced ATM pair in the stored strikes
    spot = k + ce - pe
    t = years_to(expiry, IST.localize(datetime.combine(d, datetime.min.time()).replace(hour=15, minute=15)))
    ivs = [v for v in (implied_vol(ce, spot, k, t, "CE"), implied_vol(pe, spot, k, t, "PE")) if v]
    if not ivs:
        return None
    iv = sum(ivs) / len(ivs)
    return iv if IV_SANE[0] <= iv <= IV_SANE[1] else None


def _read() -> dict:
    try:
        return json.loads(STORE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except Exception:
        logger.exception("iv_history: store unreadable")
        return {}


def _write(data: dict) -> None:
    STORE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STORE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=0, sort_keys=True), encoding="utf-8")
    tmp.replace(STORE)


def history(symbol: str) -> dict[str, float]:
    with _lock:
        return dict(_read().get(symbol, {}))


def record(symbol: str, d: date, iv: float) -> None:
    with _lock:
        data = _read()
        series = data.setdefault(symbol, {})
        series[d.isoformat()] = round(float(iv), 5)
        cutoff = (d - timedelta(days=LOOKBACK_DAYS)).isoformat()
        data[symbol] = {k: v for k, v in series.items() if k >= cutoff}
        _write(data)


def rank_stats(current: float, series: dict[str, float], today: date) -> dict:
    """IV Rank = position of today's IV within the 1-year min..max; IV Percentile = % of days below."""
    past = [v for k, v in sorted(series.items()) if k < today.isoformat()][-RANK_WINDOW:]
    if len(past) < MIN_HISTORY:
        return {"iv_rank": None, "iv_percentile": None, "history_days": len(past),
                "iv_low": None, "iv_high": None}
    lo, hi = min(past), max(past)
    rank = (current - lo) / (hi - lo) if hi > lo else 0.5
    pctl = sum(1 for v in past if v < current) / len(past)
    return {"iv_rank": round(max(0.0, min(1.0, rank)) * 100, 0), "iv_percentile": round(pctl * 100, 0),
            "history_days": len(past), "iv_low": round(lo, 4), "iv_high": round(hi, 4)}


def _compute_series(symbol: str, by_day: dict[str, list[tuple]]) -> dict[str, float]:
    from app.core.holidays import compute_weekly_expiry
    from app.core.instruments import get_instrument

    weekday = get_instrument(symbol).expiry_weekday
    out = {}
    for d_s, day_rows in by_day.items():
        try:
            d = date.fromisoformat(d_s)
        except ValueError:
            continue
        iv = atm_iv_for_day(d, day_rows, compute_weekly_expiry(d, weekday))
        if iv:
            out[d_s] = round(iv, 5)
    return out


def _in_market_window(now: Optional[datetime] = None) -> bool:
    t = (now or datetime.now(IST)).time()
    return BACKFILL_BLOCKED_FROM <= t <= BACKFILL_BLOCKED_UNTIL


async def ensure_backfill(symbol: str) -> None:
    """One-time backfill from option_candles.

    The query scans the whole option_candles table (millions of rows, GBs) and
    swap-thrashed the small production box into a 10-minute freeze during
    market hours, so it never runs between 09:00 and 15:45 IST and is attempted
    at most once per process — a timeout/cancel must not trigger a re-scan.
    """
    if symbol in _backfilled or _in_market_window():
        return
    async with _backfill_lock:
        if symbol in _backfilled:
            return
        _backfilled.add(symbol)
        existing = history(symbol)
        if len(existing) >= MIN_HISTORY:
            return
        try:
            from sqlalchemy import text
            from app.db.models import AsyncSessionLocal

            since = max(datetime.now(IST).date() - timedelta(days=LOOKBACK_DAYS), HISTORY_FLOOR).isoformat()
            async with AsyncSessionLocal() as s:
                rows = (await s.execute(text(
                    "SELECT date, expiry, strike, option_type, close FROM option_candles "
                    "WHERE instrument = :sym AND date >= :since "
                    "AND extract(hour from timestamp) = 15 AND extract(minute from timestamp) = 15"
                ), {"sym": symbol, "since": since})).all()
            by_day: dict[str, list[tuple]] = {}
            for d, exp, k, opt, close in rows:
                by_day.setdefault(d, []).append((exp, k, opt, close))
            computed = await asyncio.to_thread(_compute_series, symbol, by_day)
            with _lock:
                data = _read()
                merged = {**computed, **data.get(symbol, {})}
                data[symbol] = merged
                _write(data)
            logger.info("iv_history: backfilled %s with %d days", symbol, len(computed))
        except Exception:
            logger.exception("iv_history: backfill failed for %s", symbol)
