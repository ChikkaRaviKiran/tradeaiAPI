"""Top market-moving headlines from the existing RSS feeds.

Headlines are ranked with a keyword impact score (no LLM, no cost):
policy/macro/geopolitical/flow topics score high, single-stock tips score
negative. Near-duplicate stories from different outlets are collapsed.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
from typing import Optional

import httpx

from app.data.rss_news import RSS_FEEDS, _HEADERS, _parse_rss_xml
from app.market_events.calendar import IST

logger = logging.getLogger(__name__)

# (pattern, weight, tag) — tags/weights come from the title; the description
# only adds half weight so a passing mention can't mis-tag a story.
_RULES: list[tuple[re.Pattern, int, str]] = [
    (re.compile(p, re.I), w, tag)
    for p, w, tag in [
        (r"\brbi\b|repo rate|monetary policy|\bmpc\b|reserve bank", 5, "RBI"),
        (r"\bfed\b|\bfomc\b|powell|federal reserve|us rate (cut|hike)", 5, "Fed"),
        (r"\bbudget\b|fiscal deficit|sitharaman|finance minist", 4, "Budget"),
        (r"inflation|\bcpi\b|\bwpi\b|\bgdp\b|\biip\b|\bpmi\b|payroll|jobless|unemployment|retail sales", 4, "Macro"),
        (r"tariff|trade war|trade deal|trade truce|sanction|\bwar\b|missile|ceasefire|geopolitic|election", 4, "Geopolitics"),
        (r"crude|\boil\b|brent|\bopec|hormuz", 3, "Crude"),
        (r"\brupee\b|dollar index|bond yield|treasury yield|\bbonds?\b|\byields?\b", 3, "FX/Bonds"),
        (r"\bfii|\bfpi|\bdii\b|foreign investors|foreign fund|outflow|inflow", 3, "Flows"),
        (r"\bsebi\b|\bf&o\b|derivative|\bstt\b|expiry", 3, "Regulation"),
        (r"sensex|\bnifty|india vix|\bvix\b|benchmarks?|d-?street|dalal street|"
         r"markets? (fall|falls|crash|slump|tumble|rise|rises|jump|surge)|sell-?off|bloodbath|"
         r"\brall(y|ies)\b|record high", 2, "Market"),
        (r"wall street|nasdaq|\bdow\b|s&p 500|global (markets|cues)|asian markets|china|japan|nikkei", 2, "Global"),
        (r"\bq[1-4]\b|results|earnings|net profit|guidance", 1, "Earnings"),
        (r"hdfc bank|icici bank|reliance|infosys|\btcs\b|airtel|\bsbi\b|kotak|axis bank|larsen|\bitc\b", 1, "Heavyweight"),
    ]
]

_INDIA = re.compile(
    r"india|\brbi\b|sensex|\bnifty|rupee|d-?street|dalal|\bsebi\b|\bfii|\bfpi|\bdii\b|budget|sitharaman|"
    r"\bmpc\b|mospi|hdfc|icici|reliance|infosys|\btcs\b|\bsbi\b",
    re.I,
)
_US = re.compile(r"\bus\b|u\.s\.|\bfed\b|fomc|powell|wall street|nasdaq|\bdow\b|s&p|treasury|trump", re.I)
_FOREIGN = re.compile(
    r"china|japan|asia|europe|\buk\b|nikkei|hang seng|korea|hormuz|opec|brent|russia|ukraine|middle east|iran|israel",
    re.I,
)

_PENALTIES = re.compile(
    r"stocks? to (buy|watch)|buy or sell|multibagger|penny stock|target price|"
    r"stock recommendation|top picks|shares? (to|for) (buy|watch)|\bipo\b|gmp\b|"
    r"mutual fund|\bsip\b|personal finance|horoscope|\d{2,}% in \d+ (sessions|days)|explosive",
    re.I,
)

_cache: dict[str, tuple[float, list[dict]]] = {}
_NEWS_TTL_SECONDS = 600


def _parse_pub_date(raw: str) -> Optional[datetime]:
    if not raw:
        return None
    try:
        dt = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = IST.localize(dt)
    return dt.astimezone(IST)


def score_headline(title: str, description: str = "") -> tuple[int, list[str], str]:
    """Return (score, tags, region) for a headline. Region is IN/US/GLOBAL."""
    desc = description[:200]
    score, tags = 0, []
    for pattern, weight, tag in _RULES:
        if pattern.search(title):
            score += weight
            tags.append(tag)
        elif desc and pattern.search(desc):
            score += weight // 2
    if _PENALTIES.search(title):
        score -= 4
    # Feeds are Indian outlets: an un-located "markets fall" story is India.
    if _INDIA.search(title):
        region = "IN"
        score += 1
    elif _US.search(title):
        region = "US"
    elif _FOREIGN.search(title):
        region = "GLOBAL"
    else:
        region = "IN"
    return score, tags, region


def _tokens(title: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", title.lower()) if len(w) > 2}


def rank_headlines(
    articles: list[dict], *, now: datetime, max_age_hours: int = 24, limit: int = 12,
) -> list[dict]:
    cutoff = now - timedelta(hours=max_age_hours)
    candidates = []
    for art in articles:
        title = (art.get("title") or "").strip()
        if not title:
            continue
        published = _parse_pub_date(art.get("pub_date", ""))
        if published is not None and (published < cutoff or published > now + timedelta(hours=1)):
            continue
        score, tags, region = score_headline(title, art.get("description") or "")
        if score < 3:
            continue
        if published is not None and published >= now - timedelta(hours=3):
            score += 1
        candidates.append({
            "title": title,
            "summary": (art.get("description") or "")[:240],
            "link": art.get("link") or "",
            "source": art.get("source") or "",
            "published_at": published.isoformat() if published else None,
            "score": score,
            "tags": tags,
            "region": region,
        })

    candidates.sort(key=lambda a: (a["score"], a["published_at"] or ""), reverse=True)
    picked: list[dict] = []
    picked_tokens: list[set[str]] = []
    for cand in candidates:
        toks = _tokens(cand["title"])
        if any(toks and len(toks & seen) / len(toks | seen) >= 0.5 for seen in picked_tokens):
            continue
        picked.append(cand)
        picked_tokens.append(toks)
        if len(picked) >= limit:
            break
    return picked


async def _fetch_all_articles() -> list[dict]:
    articles: list[dict] = []
    async with httpx.AsyncClient(timeout=15, follow_redirects=True) as client:
        for feed in RSS_FEEDS:
            try:
                resp = await client.get(feed["url"], headers=_HEADERS)
                if resp.status_code == 200:
                    articles.extend(_parse_rss_xml(resp.text, feed["source"]))
                else:
                    logger.debug("market_events: RSS %s returned %d", feed["name"], resp.status_code)
            except Exception as exc:
                logger.debug("market_events: RSS %s failed: %s", feed["name"], exc)
    return articles


async def fetch_top_news(limit: int = 12) -> list[dict]:
    hit = _cache.get("articles")
    now_ts = datetime.now().timestamp()
    if hit and hit[0] > now_ts:
        articles = hit[1]
    else:
        articles = await _fetch_all_articles()
        if not articles and hit:
            articles = hit[1]
        elif not articles:
            raise RuntimeError("all RSS feeds failed")
        _cache["articles"] = (now_ts + _NEWS_TTL_SECONDS, articles)
    return rank_headlines(articles, now=datetime.now(IST), limit=limit)
