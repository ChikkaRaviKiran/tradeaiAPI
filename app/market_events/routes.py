"""``GET /api/market-events`` — upcoming events + top market news."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta

from fastapi import FastAPI, Query

from app.market_events import calendar, news

logger = logging.getLogger(__name__)

_IMPACT_ORDER = {"high": 0, "medium": 1, "low": 2}


async def build_market_events(days: int = 30, news_limit: int = 12) -> dict:
    now = datetime.now(calendar.IST)
    start = now.date()
    end = start + timedelta(days=days)

    events = calendar.curated_events(start, end) + calendar.custom_events(start, end)
    sources: dict[str, dict] = {
        "curated": {"ok": True, "count": len(events)},
    }

    names = ("us_data", "results", "holidays", "news")
    outcomes = await asyncio.gather(
        calendar.fetch_us_events(start, end),
        calendar.fetch_results(start, end),
        calendar.fetch_holidays(start, end),
        news.fetch_top_news(limit=news_limit),
        return_exceptions=True,
    )
    top_news: list[dict] = []
    for name, outcome in zip(names, outcomes):
        if isinstance(outcome, Exception):
            logger.warning("market_events: source %s failed: %s", name, outcome)
            sources[name] = {"ok": False, "count": 0, "error": str(outcome) or type(outcome).__name__}
            continue
        sources[name] = {"ok": True, "count": len(outcome)}
        if name == "news":
            top_news = outcome
        else:
            events.extend(outcome)

    events.sort(key=lambda e: (
        e["date"], e["time_ist"] or "99:99", _IMPACT_ORDER.get(e["impact"], 3), e["title"],
    ))
    return {
        "generated_at": now.isoformat(),
        "window": {"start": start.isoformat(), "end": end.isoformat()},
        "events": events,
        "news": top_news,
        "sources": sources,
    }


def register_routes(app: FastAPI) -> None:
    @app.get("/api/market-events")
    async def get_market_events(
        days: int = Query(30, ge=1, le=60),
        news_limit: int = Query(12, ge=1, le=30),
    ):
        """Upcoming RBI/Budget/FOMC/macro/results/holiday events + top news."""
        return await build_market_events(days=days, news_limit=news_limit)
