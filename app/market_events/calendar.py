"""Upcoming market-moving events: RBI policy, Union Budget, FOMC, India CPI,
US economic data, NIFTY 50 quarterly results and NSE trading holidays.

Sources (all free, no API key):
- Curated policy dates below (RBI MPC, Budget, FOMC) — update yearly.
- ``data/market_events_custom.json`` — optional user-maintained extra events.
- ForexFactory weekly JSON — US high/medium impact data (current week only).
- NSE event calendar — board meetings for financial results, filtered to
  NIFTY 50 constituents.
- NSE holiday master (via ``app.core.holidays``).
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import httpx
import pytz

logger = logging.getLogger(__name__)

IST = pytz.timezone("Asia/Kolkata")
_ET = pytz.timezone("America/New_York")

_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
}
NSE_BASE = "https://www.nseindia.com"
NSE_EVENT_CALENDAR_URL = f"{NSE_BASE}/api/event-calendar"
NIFTY50_CSV_URL = "https://nsearchives.nseindia.com/content/indices/ind_nifty50list.csv"
FF_THIS_WEEK_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"

CUSTOM_EVENTS_FILE = Path(__file__).resolve().parent.parent.parent / "data" / "market_events_custom.json"

# RBI MPC 2026-27 schedule (RBI press release, 23-Mar-2026). The policy
# decision is announced at 10:00 IST on the last day of each meeting.
# The 2027-28 schedule is published around March 2027 — add it here then.
RBI_POLICY_DECISIONS = [
    (date(2026, 4, 8), "Apr 6-8"),
    (date(2026, 6, 5), "Jun 3-5"),
    (date(2026, 8, 5), "Aug 3-5"),
    (date(2026, 10, 7), "Oct 5-7"),
    (date(2026, 12, 4), "Dec 2-4"),
    (date(2027, 2, 5), "Feb 3-5"),
]

# Union Budget — presented at 11:00 IST on 1-Feb by convention.
BUDGET_DAYS = [
    (date(2027, 2, 1), "Union Budget 2027-28 (expected; pending official confirmation)"),
]

# FOMC 2027 (Fed revised tentative schedule, 12-Nov-2026). Statement at
# 14:00 ET on the second day; the 26-27 Oct meeting is a strategy review
# with no policy decision.
FOMC_DECISIONS = [
    date(2027, 1, 27),
    date(2027, 3, 17),
    date(2027, 4, 28),
    date(2027, 6, 9),
    date(2027, 7, 28),
    date(2027, 9, 15),
    date(2027, 11, 17),
]
FOMC_NO_DECISION = [date(2027, 10, 27)]

# Used when the NIFTY 50 constituent CSV can't be fetched. HIGH_IMPACT
# names are the heavyweights whose results routinely move the index.
HIGH_IMPACT_RESULTS = {
    "HDFCBANK", "ICICIBANK", "RELIANCE", "INFY", "TCS", "BHARTIARTL",
    "SBIN", "KOTAKBANK", "AXISBANK", "LT", "ITC", "HCLTECH",
}

_RESULTS_LOOKAHEAD_MAX_DAYS = 45

# key -> (expires_at_epoch, value)
_cache: dict[str, tuple[float, object]] = {}


def _cache_get(key: str) -> object | None:
    hit = _cache.get(key)
    if hit and hit[0] > datetime.now().timestamp():
        return hit[1]
    return None


def _cache_get_stale(key: str) -> object | None:
    hit = _cache.get(key)
    return hit[1] if hit else None


def _cache_put(key: str, value: object, ttl_seconds: int) -> None:
    _cache[key] = (datetime.now().timestamp() + ttl_seconds, value)


def _event(
    d: date,
    title: str,
    *,
    country: str,
    category: str,
    impact: str,
    time_ist: Optional[str] = None,
    detail: str = "",
    source: str = "curated",
) -> dict:
    return {
        "date": d.isoformat(),
        "time_ist": time_ist,
        "title": title,
        "country": country,
        "category": category,
        "impact": impact,
        "detail": detail,
        "source": source,
    }


def _india_cpi_release(year: int, month: int) -> date:
    """MoSPI releases CPI on the 12th; a weekend 12th moves to Monday."""
    d = date(year, month, 12)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


def curated_events(start: date, end: date) -> list[dict]:
    """Fixed-schedule policy events that fall within [start, end]."""
    out: list[dict] = []

    for d, meeting in RBI_POLICY_DECISIONS:
        if start <= d <= end:
            out.append(_event(
                d, "RBI monetary policy decision",
                country="IN", category="rbi", impact="high", time_ist="10:00",
                detail=f"MPC meeting {meeting}; repo rate + stance, Governor's press conference",
            ))

    for d, detail in BUDGET_DAYS:
        if start <= d <= end:
            out.append(_event(
                d, "Union Budget", country="IN", category="budget",
                impact="high", time_ist="11:00", detail=detail,
            ))

    for d in FOMC_DECISIONS + FOMC_NO_DECISION:
        decision_ist = _ET.localize(datetime(d.year, d.month, d.day, 14, 0)).astimezone(IST)
        d_ist = decision_ist.date()
        if not (start <= d_ist <= end):
            continue
        if d in FOMC_NO_DECISION:
            out.append(_event(
                d_ist, "FOMC meeting (strategy review, no rate decision)",
                country="US", category="fed", impact="low",
                time_ist=decision_ist.strftime("%H:%M"),
                detail=f"US date {d.isoformat()}",
            ))
        else:
            out.append(_event(
                d_ist, "US Fed (FOMC) rate decision",
                country="US", category="fed", impact="high",
                time_ist=decision_ist.strftime("%H:%M"),
                detail=f"Statement 2:00 PM ET on {d.isoformat()}; Powell press conference 30 min later",
            ))

    m = date(start.year, start.month, 1)
    while m <= end:
        d = _india_cpi_release(m.year, m.month)
        if start <= d <= end:
            out.append(_event(
                d, "India CPI inflation", country="IN", category="macro",
                impact="medium", time_ist="16:00",
                detail="MoSPI retail inflation release (scheduled date)",
            ))
        m = date(m.year + (m.month == 12), m.month % 12 + 1, 1)

    return out


def custom_events(start: date, end: date) -> list[dict]:
    """User-maintained extra events from ``data/market_events_custom.json``.

    Each entry: ``{"date": "YYYY-MM-DD", "title": "...", "country": "IN",
    "category": "macro", "impact": "high", "time_ist": "10:00", "detail": ""}``.
    """
    if not CUSTOM_EVENTS_FILE.exists():
        return []
    try:
        raw = json.loads(CUSTOM_EVENTS_FILE.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("market_events: bad %s: %s", CUSTOM_EVENTS_FILE.name, exc)
        return []
    out = []
    for item in raw if isinstance(raw, list) else []:
        try:
            d = date.fromisoformat(str(item["date"]))
            title = str(item["title"]).strip()
        except (KeyError, ValueError, TypeError):
            continue
        if title and start <= d <= end:
            out.append(_event(
                d, title,
                country=str(item.get("country") or "IN").upper(),
                category=str(item.get("category") or "custom"),
                impact=str(item.get("impact") or "medium").lower(),
                time_ist=item.get("time_ist") or None,
                detail=str(item.get("detail") or ""),
                source="custom",
            ))
    return out


def parse_forexfactory(items: list[dict], start: date, end: date) -> list[dict]:
    """US high/medium impact rows from the ForexFactory weekly feed."""
    out = []
    for item in items:
        if item.get("country") != "USD":
            continue
        impact = str(item.get("impact") or "").lower()
        if impact not in ("high", "medium"):
            continue
        try:
            when = datetime.fromisoformat(str(item["date"])).astimezone(IST)
        except (KeyError, ValueError):
            continue
        if not (start <= when.date() <= end):
            continue
        bits = []
        if item.get("forecast"):
            bits.append(f"Forecast {item['forecast']}")
        if item.get("previous"):
            bits.append(f"Prev {item['previous']}")
        out.append(_event(
            when.date(), f"US {item.get('title', '').strip()}",
            country="US", category="macro", impact=impact,
            time_ist=when.strftime("%H:%M"), detail=" · ".join(bits),
            source="forexfactory",
        ))
    return out


async def fetch_us_events(start: date, end: date) -> list[dict]:
    items = _cache_get("ff_week")
    if items is None:
        try:
            async with httpx.AsyncClient(timeout=15, headers=_HEADERS) as client:
                resp = await client.get(FF_THIS_WEEK_URL)
                resp.raise_for_status()
                items = resp.json()
            _cache_put("ff_week", items, 3600)
        except Exception:
            items = _cache_get_stale("ff_week")
            if items is None:
                raise
            logger.warning("market_events: ForexFactory fetch failed, using stale copy")
    return parse_forexfactory(items, start, end)


async def _fetch_nifty50_symbols(client: httpx.AsyncClient) -> set[str]:
    cached = _cache_get("nifty50")
    if cached is not None:
        return cached
    try:
        resp = await client.get(NIFTY50_CSV_URL)
        resp.raise_for_status()
        symbols = {
            (row.get("Symbol") or "").strip().upper()
            for row in csv.DictReader(io.StringIO(resp.text))
        } - {""}
        if len(symbols) < 40:
            raise ValueError(f"only {len(symbols)} symbols parsed")
        _cache_put("nifty50", symbols, 24 * 3600)
        return symbols
    except Exception as exc:
        logger.warning("market_events: NIFTY 50 list fetch failed (%s); using heavyweights", exc)
        return _cache_get_stale("nifty50") or set(HIGH_IMPACT_RESULTS)


def parse_results(rows: list[dict], symbols: set[str], start: date, end: date) -> list[dict]:
    """NIFTY 50 'Financial Results' board meetings, one per symbol/date."""
    out, seen = [], set()
    for row in rows:
        sym = str(row.get("symbol") or "").upper()
        if sym not in symbols or "financial result" not in str(row.get("purpose") or "").lower():
            continue
        try:
            d = datetime.strptime(str(row["date"]), "%d-%b-%Y").date()
        except (KeyError, ValueError):
            continue
        if not (start <= d <= end) or (sym, d) in seen:
            continue
        seen.add((sym, d))
        out.append(_event(
            d, f"{sym} results",
            country="IN", category="results",
            impact="high" if sym in HIGH_IMPACT_RESULTS else "medium",
            detail=str(row.get("company") or ""), source="nse",
        ))
    return out


async def fetch_results(start: date, end: date) -> list[dict]:
    end = min(end, start + timedelta(days=_RESULTS_LOOKAHEAD_MAX_DAYS))
    key = f"nse_results:{start}:{end}"
    rows = _cache_get(key)
    async with httpx.AsyncClient(timeout=20, follow_redirects=True, headers=_HEADERS) as client:
        symbols = await _fetch_nifty50_symbols(client)
        if rows is None:
            try:
                await client.get(NSE_BASE)  # NSE needs the session cookie
                resp = await client.get(NSE_EVENT_CALENDAR_URL, params={
                    "index": "equities",
                    "from_date": start.strftime("%d-%m-%Y"),
                    "to_date": end.strftime("%d-%m-%Y"),
                })
                resp.raise_for_status()
                rows = resp.json()
                if not isinstance(rows, list):
                    raise ValueError("unexpected NSE event-calendar payload")
                _cache_put(key, rows, 6 * 3600)
            except Exception:
                rows = _cache_get_stale(key)
                if rows is None:
                    raise
                logger.warning("market_events: NSE results fetch failed, using stale copy")
    return parse_results(rows, symbols, start, end)


def _holiday_events(start: date, end: date) -> list[dict]:
    from app.core.holidays import is_market_holiday

    out, d = [], start
    while d <= end:
        if d.weekday() < 5 and is_market_holiday(d):
            out.append(_event(
                d, "NSE trading holiday", country="IN", category="holiday",
                impact="low", detail="Equity & F&O markets closed", source="nse",
            ))
        d += timedelta(days=1)
    return out


async def fetch_holidays(start: date, end: date) -> list[dict]:
    return await asyncio.to_thread(_holiday_events, start, end)
