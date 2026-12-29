"""AngelOne SmartAPI client for market data fetching."""

from __future__ import annotations

import json
import logging
import threading
import time
import math
from datetime import datetime, timedelta
from typing import Optional, TYPE_CHECKING

import pandas as pd
import pyotp
import pytz
from SmartApi import SmartConnect

_IST = pytz.timezone("Asia/Kolkata")

from app.core.config import settings
from app.core.models import Candle, OptionsChainRow

if TYPE_CHECKING:
    from app.data.angelone_ws import AngelOneWebSocket

logger = logging.getLogger(__name__)

ANGEL_MASTER_URL = "https://margincalculator.angelone.in/OpenAPI_File/files/OpenAPIScripMaster.json"
_MASTER_RETRY_SECONDS = 600

# Process-wide, filtered instrument master shared by every AngelOneClient
# (one per account plus collectors); the full list is ~160 MB per copy.
_MASTER_LOCK = threading.Lock()
_MASTER: list[dict] = []
_MASTER_DATE = None
_MASTER_FAILED_AT = 0.0
_DERIV_INDEX: dict[str, dict] = {}
_LOT_BY_NAME: dict[str, int] = {}


def _iter_json_array(text: str):
    """Yield the objects of a top-level JSON array one at a time."""
    decoder = json.JSONDecoder()
    i, n = text.index("[") + 1, len(text)
    while True:
        while i < n and text[i] in " \t\r\n,":
            i += 1
        if i >= n or text[i] == "]":
            return
        obj, i = decoder.raw_decode(text, i)
        yield obj


def _keep_master_item(item: dict, underlyings: set[str], today, horizon) -> bool:
    if item.get("exch_seg") not in ("NFO", "BFO") or item.get("name") not in underlyings:
        return False
    kind = item.get("instrumenttype")
    if kind not in ("OPTIDX", "FUTIDX"):
        return False
    try:
        expiry = datetime.strptime(item.get("expiry", ""), "%d%b%Y").date()
    except ValueError:
        return False
    if expiry < today:
        return False
    return kind == "FUTIDX" or expiry <= horizon


def _mask_proxy(url: str) -> str:
    """Return a proxy URL with credentials masked, for safe log output."""
    try:
        from urllib.parse import urlparse, urlunparse
        p = urlparse(url)
        if p.username:
            netloc = f"***:***@{p.hostname}"
            if p.port:
                netloc += f":{p.port}"
            return urlunparse((p.scheme, netloc, p.path, "", "", ""))
    except Exception:
        pass
    return url


class AngelOneClient:
    """Wrapper around AngelOne SmartAPI for authentication and data retrieval."""

    def __init__(self, credentials: Optional[dict] = None) -> None:
        # When ``credentials`` is provided (multi-account path), those
        # values are used verbatim; otherwise the client falls back to
        # global ``settings.angelone_*`` env vars (legacy singleton path).
        # Expected keys (all strings, all optional):
        #   api_key, client_id, mpin (or password), totp_secret
        self._credentials_override = credentials
        self._smart_api: Optional[SmartConnect] = None
        self._auth_token: Optional[str] = None
        self._feed_token: Optional[str] = None
        self._last_auth: Optional[datetime] = None
        self._instrument_master: Optional[list] = None  # Cached instrument master
        # NIFTY token on AngelOne
        self.nifty_token = "99926000"
        self.nifty_symbol = "NIFTY"
        self.exchange = "NSE"
        self.nfo_exchange = "NFO"
        self._nfo_symbol_index: dict[str, dict] = {}  # symbol -> {tradingsymbol, symboltoken}
        # WebSocket streaming (initialised via start_websocket)
        self.ws: Optional[AngelOneWebSocket] = None
        self._ws_bootstrapped: set[str] = set()  # tokens already bootstrapped

    # ── Instrument Master Cache ─────────────────────────────────────────

    def _get_instrument_master(self) -> list:
        """Return the shared, filtered AngelOne instrument master.

        Keeps only near-expiry options and futures of the enabled indices
        (see ``master_underlyings``); reloaded once per IST day. Also exposes
        the NFO/BFO symbol index used for O(1) option lookups.
        """
        today = datetime.now(_IST).date()
        if _MASTER_DATE != today and time.monotonic() - _MASTER_FAILED_AT > _MASTER_RETRY_SECONDS:
            with _MASTER_LOCK:
                if _MASTER_DATE != today and time.monotonic() - _MASTER_FAILED_AT > _MASTER_RETRY_SECONDS:
                    self._load_instrument_master(today)
        self._instrument_master = _MASTER
        self._nfo_symbol_index = _DERIV_INDEX
        return _MASTER

    def _load_instrument_master(self, today) -> None:
        global _MASTER, _MASTER_DATE, _MASTER_FAILED_AT, _DERIV_INDEX, _LOT_BY_NAME
        from urllib.request import urlopen
        from urllib.error import URLError
        from app.core.instruments import MASTER_OPTION_WINDOW_DAYS, master_underlyings

        text = None
        for attempt in range(3):
            timeout = 60 + (attempt * 30)  # 60s, 90s, 120s
            try:
                logger.info(
                    "Downloading AngelOne instrument master (~20MB) attempt %d/3 (timeout=%ds)...",
                    attempt + 1, timeout,
                )
                with urlopen(ANGEL_MASTER_URL, timeout=timeout) as resp:
                    text = resp.read().decode()
                break
            except (URLError, TimeoutError, OSError) as e:
                logger.warning("Instrument master download attempt %d/3 failed: %s", attempt + 1, e)
                if attempt < 2:
                    time.sleep(5)
        if text is None:
            _MASTER_FAILED_AT = time.monotonic()
            logger.error(
                "Failed to download instrument master after 3 attempts; %s",
                "keeping previous copy" if _MASTER else "no instruments available",
            )
            return

        underlyings = master_underlyings()
        horizon = today + timedelta(days=MASTER_OPTION_WINDOW_DAYS)
        kept: list[dict] = []
        index: dict[str, dict] = {}
        lots: dict[str, int] = {}
        seen = 0
        for item in _iter_json_array(text):
            seen += 1
            name = item.get("name")
            if item.get("exch_seg") == "NFO" and name and name not in lots:
                try:
                    lots[name] = int(item["lotsize"])
                except (KeyError, ValueError, TypeError):
                    pass
            if not _keep_master_item(item, underlyings, today, horizon):
                continue
            kept.append(item)
            sym = item.get("symbol", "")
            if sym:
                index[sym] = {
                    "tradingsymbol": sym,
                    "symboltoken": item.get("token", ""),
                    "exch_seg": item.get("exch_seg", ""),
                }
        del text
        if not any(i.get("instrumenttype") == "OPTIDX" for i in kept):
            logger.error("AngelOne master: no %s options kept from %d rows", sorted(underlyings), seen)
        _MASTER, _DERIV_INDEX, _LOT_BY_NAME, _MASTER_DATE = kept, index, lots, today
        logger.info(
            "Instrument master loaded: kept %d of %d instruments (%s, options <= %s)",
            len(kept), seen, ",".join(sorted(underlyings)), horizon,
        )

    def get_lot_size(self, symbol_name: str) -> int | None:
        """Look up the NFO lot size for a given instrument from the instrument master.

        Args:
            symbol_name: Instrument name (e.g. "NIFTY", "FINNIFTY", "RELIANCE").

        Returns:
            Lot size as int, or None if not found.
        """
        self._get_instrument_master()
        return _LOT_BY_NAME.get(symbol_name)

    # ── Authentication ────────────────────────────────────────────────────

    def authenticate(self) -> bool:
        """Authenticate with AngelOne SmartAPI using TOTP.

        Uses MPIN if configured (required by AngelOne since 2025),
        otherwise falls back to password.
        """
        try:
            creds = self._credentials_override or {}
            api_key = creds.get("api_key") or settings.angelone_api_key
            client_id = creds.get("client_id") or settings.angelone_client_id
            totp_secret = creds.get("totp_secret") or settings.angelone_totp_secret
            credential = (
                creds.get("mpin")
                or creds.get("password")
                or creds.get("credential")
                or settings.angelone_mpin
                or settings.angelone_password
            )
            proxy_url = (creds.get("proxy_url") or "").strip()
            proxies = None
            if proxy_url:
                proxies = {"http": proxy_url, "https": proxy_url}
                logger.info("AngelOneClient routing via proxy %s", _mask_proxy(proxy_url))
            try:
                self._smart_api = SmartConnect(api_key=api_key, proxies=proxies)
            except TypeError:
                # Older smartapi-python versions don't accept 'proxies' kwarg
                self._smart_api = SmartConnect(api_key=api_key)
            totp = pyotp.TOTP(totp_secret).now()
            data = self._smart_api.generateSession(
                client_id,
                credential,
                totp,
            )
            if not data or data.get("status") is False:
                logger.error("AngelOne authentication failed: %s", data)
                return False

            self._auth_token = data["data"]["jwtToken"]
            self._feed_token = self._smart_api.getfeedToken()
            self._last_auth = datetime.now(_IST)
            logger.info("AngelOne authenticated successfully.")
            # Update WebSocket credentials so reconnects use fresh tokens
            if self.ws:
                self.ws.update_credentials(self._auth_token, self._feed_token)
            return True
        except Exception:
            logger.exception("AngelOne authentication error")
            return False

    def ensure_authenticated(self) -> None:
        """Re-authenticate if token is stale (>2 hours) or missing."""
        if (
            self._smart_api is None
            or self._last_auth is None
            or (datetime.now(_IST) - self._last_auth) > timedelta(hours=2)
        ):
            if not self.authenticate():
                raise ConnectionError("Failed to authenticate with AngelOne")

    # ── Historical Candle Data ────────────────────────────────────────────

    def get_candle_data(
        self,
        symbol_token: str,
        exchange: str,
        interval: str = "ONE_MINUTE",
        from_date: Optional[str] = None,
        to_date: Optional[str] = None,
    ) -> list[Candle]:
        """Fetch historical candle data.

        Args:
            symbol_token: AngelOne symbol token.
            exchange: Exchange (NSE, NFO).
            interval: Candle interval (ONE_MINUTE, FIVE_MINUTE, etc.).
            from_date: Start date in YYYY-MM-DD HH:MM format.
            to_date: End date in YYYY-MM-DD HH:MM format.
        """
        self.ensure_authenticated()
        now = datetime.now(_IST)
        if to_date is None:
            to_date = now.strftime("%Y-%m-%d %H:%M")
        if from_date is None:
            from_date = (now - timedelta(days=1)).strftime("%Y-%m-%d 09:15")

        params = {
            "exchange": exchange,
            "symboltoken": symbol_token,
            "interval": interval,
            "fromdate": from_date,
            "todate": to_date,
        }
        try:
            # Retry up to 3 times — AngelOne occasionally returns AB1004 or rate limit errors
            for attempt in range(3):
                try:
                    resp = self._smart_api.getCandleData(params)
                except Exception as api_err:
                    err_str = str(api_err)
                    if "exceeding access rate" in err_str.lower() or "rate" in err_str.lower():
                        wait = 3 + (attempt * 3)  # 3s, 6s, 9s backoff
                        logger.warning(
                            "Rate limited on candle fetch attempt %d — waiting %ds: %s",
                            attempt + 1, wait, err_str[:100],
                        )
                        time.sleep(wait)
                        continue
                    raise  # Re-raise non-rate-limit errors
                if resp and resp.get("status") is True:
                    break
                error_code = resp.get("errorcode", "") if resp else ""
                logger.warning(
                    "Candle data attempt %d failed: %s", attempt + 1, resp
                )
                # AB1004 often means session expired — force re-auth on 2nd attempt
                if attempt == 1 and error_code in ("AB1004", "AB1010"):
                    logger.info("Forcing re-authentication after repeated AB errors...")
                    self._last_auth = None  # Force ensure_authenticated to re-auth
                    self.ensure_authenticated()
                time.sleep(1 + attempt)
            else:
                logger.error("Failed to fetch candle data after 3 attempts")
                return []

            candles: list[Candle] = []
            for row in resp.get("data", []):
                candles.append(
                    Candle(
                        symbol=symbol_token,
                        timestamp=datetime.strptime(row[0], "%Y-%m-%dT%H:%M:%S%z"),
                        open=float(row[1]),
                        high=float(row[2]),
                        low=float(row[3]),
                        close=float(row[4]),
                        volume=int(row[5]),
                    )
                )
            return candles
        except Exception:
            logger.exception("Error fetching candle data")
            return []

    def get_nifty_candles(
        self,
        interval: str = "ONE_MINUTE",
        from_date: Optional[str] = None,
        to_date: Optional[str] = None,
    ) -> list[Candle]:
        """Fetch NIFTY index candle data."""
        return self.get_candle_data(
            self.nifty_token, self.exchange, interval, from_date, to_date
        )

    def get_index_futures_candles(
        self,
        index_name: str = "NIFTY",
        interval: str = "ONE_MINUTE",
        from_date: Optional[str] = None,
        to_date: Optional[str] = None,
    ) -> list[Candle]:
        """Fetch current month index Futures candle data.

        Index futures have real volume, unlike the spot index (always 0).
        Used to get volume data for VWAP computation and volume analysis.
        Works for NIFTY, BANKNIFTY, FINNIFTY, etc.
        """
        token = self._get_index_fut_token(index_name)
        if not token:
            logger.warning("Could not find %s Futures token — no volume data", index_name)
            return []
        return self.get_candle_data(token, self.nfo_exchange, interval, from_date, to_date)

    def get_daily_candles(
        self,
        symbol_token: str,
        exchange: str,
        days: int = 25,
    ) -> list[Candle]:
        """Fetch daily OHLCV candles for Donchian channel computation.

        Args:
            symbol_token: AngelOne symbol token.
            exchange: Exchange (NSE, NFO).
            days: Number of calendar days to look back (default 25 covers ~20 trading days).

        Returns:
            List of daily Candle objects.
        """
        now = datetime.now(_IST)
        from_date = (now - timedelta(days=days)).strftime("%Y-%m-%d 09:15")
        to_date = now.strftime("%Y-%m-%d 15:30")
        return self.get_candle_data(
            symbol_token, exchange, "ONE_DAY", from_date, to_date,
        )

    # Keep backward compat
    def get_nifty_futures_candles(self, **kwargs) -> list[Candle]:
        return self.get_index_futures_candles("NIFTY", **kwargs)

    def _get_index_fut_token(self, index_name: str = "NIFTY") -> Optional[str]:
        """Find the current month futures symbol token for a given index.

        Uses the instrument master JSON to find the nearest futures contract.
        """
        cache_attr = f"_fut_token_cache_{index_name}"
        if hasattr(self, cache_attr) and getattr(self, cache_attr):
            return getattr(self, cache_attr)

        try:
            instruments = self._get_instrument_master()

            today = datetime.now(_IST).date()
            best_token = None
            best_symbol = None
            best_expiry = None

            # Determine instrument type — FUTIDX for indices, FUTSTK for stocks
            fut_type = "FUTIDX"

            # SENSEX/BANKEX futures live on BFO; everything else on NFO.
            target_segment = "BFO" if index_name.upper() in {"SENSEX", "BANKEX"} else "NFO"

            for inst in instruments:
                name = inst.get("name", "")
                exch_seg = inst.get("exch_seg", "")
                symbol = inst.get("symbol", "")
                expiry_str = inst.get("expiry", "")
                inst_type = inst.get("instrumenttype", "")

                if exch_seg != target_segment or name != index_name:
                    continue
                if inst_type != fut_type:
                    continue
                if not symbol.endswith("FUT"):
                    continue
                if not expiry_str:
                    continue

                try:
                    exp_date = datetime.strptime(expiry_str, "%d%b%Y").date()
                except ValueError:
                    continue

                if exp_date < today:
                    continue

                if best_expiry is None or exp_date < best_expiry:
                    best_expiry = exp_date
                    best_token = inst.get("token", "")
                    best_symbol = symbol

            if best_token:
                setattr(self, cache_attr, best_token)
                logger.info(
                    "%s Futures token: %s (%s, expiry=%s)",
                    index_name, best_token, best_symbol, best_expiry,
                )
                return best_token

            logger.warning("No %s Futures contract found in instrument master", index_name)
        except Exception:
            logger.exception("Error fetching %s futures token", index_name)
        return None

    # ── LTP / Quote ──────────────────────────────────────────────────────

    def get_ltp(self, exchange: str, symbol: str, token: str) -> Optional[float]:
        """Get last traded price for a symbol."""
        self.ensure_authenticated()
        try:
            data = self._smart_api.ltpData(exchange, symbol, token)
            if data and data.get("status"):
                return float(data["data"]["ltp"])
        except Exception:
            logger.exception("Error fetching LTP for %s", symbol)
        return None

    def get_option_quote(
        self, exchange: str, symbol: str, token: str
    ) -> Optional[dict]:
        """Get full quote with bid/ask/ltp for an option contract.

        Uses getMarketData(FULL) which returns depth data including
        best bid/ask prices. Falls back to ltpData if FULL fails.

        Returns:
            dict with keys: ltp, best_bid, best_ask, spread, spread_pct
            or None if fetch fails.
        """
        self.ensure_authenticated()
        try:
            exchange_tokens = {exchange: [token]}
            data = self._smart_api.getMarketData("FULL", exchange_tokens)
            if data and data.get("status") and data.get("data"):
                fetched = data["data"].get("fetched", [])
                if fetched:
                    item = fetched[0]
                    ltp = float(item.get("ltp", 0))
                    # Extract best bid/ask from depth data
                    depth = item.get("depth", {})
                    buy_depth = depth.get("buy", [])
                    sell_depth = depth.get("sell", [])
                    best_bid = float(buy_depth[0].get("price", 0)) if buy_depth else 0.0
                    best_ask = float(sell_depth[0].get("price", 0)) if sell_depth else 0.0

                    # Stale depth detection: if LTP is far outside the bid-ask
                    # range, the depth data is stale (common for illiquid monthly
                    # contracts). Zero out depth so the liquidity gate blocks entry.
                    if best_bid > 0 and best_ask > 0 and ltp > 0:
                        if ltp < best_bid * 0.80 or ltp > best_ask * 1.20:
                            logger.warning(
                                "Stale depth detected for %s: LTP=%.2f outside "
                                "bid=%.2f/ask=%.2f — zeroing depth",
                                symbol, ltp, best_bid, best_ask,
                            )
                            best_bid = 0.0
                            best_ask = 0.0

                    # Compute spread
                    spread = best_ask - best_bid if best_bid > 0 and best_ask > 0 else 0.0
                    mid = (best_bid + best_ask) / 2 if best_bid > 0 and best_ask > 0 else ltp
                    spread_pct = (spread / mid * 100) if mid > 0 else 0.0
                    return {
                        "ltp": ltp,
                        "best_bid": best_bid,
                        "best_ask": best_ask,
                        "spread": round(spread, 2),
                        "spread_pct": round(spread_pct, 2),
                    }
        except Exception:
            logger.warning("getMarketData(FULL) failed for %s, falling back to ltpData", symbol)
        # Fallback: ltpData (no bid/ask available)
        try:
            data = self._smart_api.ltpData(exchange, symbol, token)
            if data and data.get("status"):
                ltp = float(data["data"]["ltp"])
                return {"ltp": ltp, "best_bid": 0.0, "best_ask": 0.0, "spread": 0.0, "spread_pct": 0.0}
        except Exception:
            logger.exception("Error fetching quote for %s", symbol)
        return None

    # ── Options Chain ────────────────────────────────────────────────────

    def get_option_chain(
        self,
        expiry_date: str,
        symbol_prefix: str = "NIFTY",
        spot_price: Optional[float] = None,
        strike_interval: float = 50,
    ) -> list[OptionsChainRow]:
        """Fetch options chain for a given instrument and expiry.

        Batches token lookups then uses getMarketData(FULL) in batches
        of up to 50 tokens to minimise API calls and get real OI/volume.

        Args:
            expiry_date: Expiry in DDMMMYY format (e.g., '06MAR26').
            symbol_prefix: Option symbol prefix (e.g., 'NIFTY', 'FINNIFTY', 'RELIANCE').
            spot_price: Current spot price. If None, fetches NIFTY LTP.
            strike_interval: Strike gap (50 for NIFTY/FINNIFTY, 100 for BANKNIFTY, etc.).
        """
        self.ensure_authenticated()
        rows: list[OptionsChainRow] = []

        if spot_price is None:
            spot_price = self.get_ltp(self.exchange, self.nifty_symbol, self.nifty_token)
        if spot_price is None:
            return rows

        # Max pain needs OI from a broad strike universe. A fixed ±1000-point
        # window truncates SENSEX materially; its apparent max-pain can then
        # land on the sampled boundary instead of the true minimum.
        step = int(strike_interval)
        base = int(round(spot_price / strike_interval) * strike_interval)
        range_points = max(1000, int(math.ceil((float(spot_price) * 0.05) / step)) * step)
        strikes = list(range(base - range_points, base + range_points + step, step))

        # Phase 1: Search all symbol tokens (uses instrument master — no API calls)
        token_map: dict[str, dict] = {}  # token -> symbol_info
        strike_tokens: dict[int, dict] = {}  # strike -> {ce_token, pe_token}
        for strike in strikes:
            ce_symbol = f"{symbol_prefix}{expiry_date}{strike}CE"
            pe_symbol = f"{symbol_prefix}{expiry_date}{strike}PE"
            ce_info = self._search_symbol(ce_symbol)
            pe_info = self._search_symbol(pe_symbol)
            entry: dict = {}
            if ce_info:
                t = ce_info.get("symboltoken", "")
                entry["ce_token"] = t
                token_map[t] = ce_info
            if pe_info:
                t = pe_info.get("symboltoken", "")
                entry["pe_token"] = t
                token_map[t] = pe_info
            strike_tokens[strike] = entry

        # Phase 2: Batch getMarketData(FULL) by derivative segment. SENSEX
        # options are BFO instruments; requesting their tokens under NFO
        # produces empty OI and makes max pain collapse to the first strike.
        tokens_by_exchange: dict[str, list[str]] = {}
        for token, symbol_info in token_map.items():
            exchange = str(symbol_info.get("exch_seg") or self.nfo_exchange).upper()
            tokens_by_exchange.setdefault(exchange, []).append(token)
        quotes: dict[str, dict] = {}  # token -> market data
        batch_size = 50
        for exchange, tokens in tokens_by_exchange.items():
            for i in range(0, len(tokens), batch_size):
                batch = tokens[i : i + batch_size]
                try:
                    data = self._smart_api.getMarketData("FULL", {exchange: batch})
                    if data and data.get("status") and data.get("data"):
                        for item in data["data"].get("fetched", []):
                            quotes[str(item.get("symbolToken", ""))] = item
                except Exception as e:
                    logger.warning("Batch market data failed for %s: %s", exchange, e)
                time.sleep(0.3)  # Rate limiting between batches

        # Phase 3: Build rows
        for strike in strikes:
            entry = strike_tokens.get(strike, {})
            row = OptionsChainRow(strike_price=float(strike))
            ce_q = quotes.get(entry.get("ce_token", ""), {})
            if ce_q:
                row.call_ltp = ce_q.get("ltp", 0.0)
                row.call_oi = ce_q.get("opnInterest", 0)
                row.call_volume = ce_q.get("exchTradVol", 0)
            pe_q = quotes.get(entry.get("pe_token", ""), {})
            if pe_q:
                row.put_ltp = pe_q.get("ltp", 0.0)
                row.put_oi = pe_q.get("opnInterest", 0)
                row.put_volume = pe_q.get("exchTradVol", 0)
            rows.append(row)

        return rows

    def _search_symbol(self, trading_symbol: str) -> Optional[dict]:
        """Search for a symbol token using the O(1) NFO index."""
        # Ensure instrument master (and index) is loaded
        self._get_instrument_master()
        result = self._nfo_symbol_index.get(trading_symbol)
        if result:
            return result
        return None

    def _get_quote(self, exchange: str, symbol_info: dict) -> Optional[dict]:
        """Get full market data for a symbol including OI and volume.

        Uses getMarketData(FULL) which returns:
          ltp, open, high, low, close, opnInterest, exchTradVol, totBuyQuan, totSelQuan, etc.
        """
        try:
            token = symbol_info.get("symboltoken", "")
            exchange_tokens = {exchange: [token]}
            data = self._smart_api.getMarketData("FULL", exchange_tokens)
            if data and data.get("status") and data.get("data"):
                fetched = data["data"].get("fetched", [])
                if fetched:
                    return fetched[0]
        except Exception:
            pass
        # Fallback to ltpData if getMarketData fails
        try:
            token = symbol_info.get("symboltoken", "")
            tsym = symbol_info.get("tradingsymbol", "")
            data = self._smart_api.ltpData(exchange, tsym, token)
            if data and data.get("status"):
                return data.get("data", {})
        except Exception:
            pass
        return None

    # ── Instrument List ──────────────────────────────────────────────────

    def get_nifty_option_tokens(
        self, expiry: str, strike: float, option_type: str
    ) -> Optional[dict]:
        """Get token info for a specific NIFTY option.

        Args:
            expiry: Expiry in DDMMMYY (e.g. '06MAR26').
            strike: Strike price.
            option_type: 'CE' or 'PE'.
        """
        symbol = f"NIFTY{expiry}{int(strike)}{option_type}"
        return self._search_symbol(symbol)

    # ── Expiry Discovery ─────────────────────────────────────────────────

    def get_nearest_weekly_expiry(self, instrument_name: str = "NIFTY") -> Optional[str]:
        """Find the nearest valid weekly expiry for an instrument.

        Uses the OpenAPI instrument master, filters for the given instrument's
        option contracts, and returns the nearest expiry in DDMMMYY format.

        Args:
            instrument_name: Instrument name in the master (e.g. 'NIFTY', 'FINNIFTY', 'BANKNIFTY').
        """
        self.ensure_authenticated()
        try:
            logger.info("Fetching AngelOne instrument master for %s expiry discovery...", instrument_name)

            instruments = self._get_instrument_master()

            today = datetime.now(_IST).date()
            expiry_dates: set[datetime] = set()

            # SENSEX & BANKEX options trade on BSE (BFO segment), everything
            # else (NIFTY, BANKNIFTY, FINNIFTY, MIDCPNIFTY) is on NFO.
            target_segment = "BFO" if instrument_name.upper() in {"SENSEX", "BANKEX"} else "NFO"

            for inst in instruments:
                name = inst.get("name", "")
                exch_seg = inst.get("exch_seg", "")
                symbol = inst.get("symbol", "")
                expiry_str = inst.get("expiry", "")

                if exch_seg != target_segment or name != instrument_name:
                    continue
                # Only option contracts (CE/PE in symbol)
                if "CE" not in symbol and "PE" not in symbol:
                    continue
                if not expiry_str:
                    continue

                try:
                    exp_date = datetime.strptime(expiry_str, "%d%b%Y").date()
                    if exp_date >= today:
                        expiry_dates.add(exp_date)
                except ValueError:
                    continue

            if not expiry_dates:
                logger.warning("No %s expiry dates found in instrument master", instrument_name)
                return None

            nearest = min(expiry_dates)
            result = nearest.strftime("%d%b%y").upper()
            logger.info("Nearest %s weekly expiry from instrument master: %s", instrument_name, result)
            return result

        except Exception:
            logger.exception("Error fetching expiry from instrument master")
            return None

    def candles_to_dataframe(self, candles: list[Candle]) -> pd.DataFrame:
        """Convert candle list to a pandas DataFrame."""
        if not candles:
            return pd.DataFrame()
        data = [c.model_dump() for c in candles]
        df = pd.DataFrame(data)
        df.set_index("timestamp", inplace=True)
        df.index = pd.to_datetime(df.index, utc=True).tz_convert("Asia/Kolkata")
        df.sort_index(inplace=True)
        # Remove duplicate timestamps (keep first occurrence)
        if df.index.has_duplicates:
            n_dups = df.index.duplicated().sum()
            logger.warning("Dropping %d duplicate timestamp candles", n_dups)
            df = df[~df.index.duplicated(keep="first")]
        return df

    # ── WebSocket Streaming ──────────────────────────────────────────────

    def start_websocket(self) -> bool:
        """Create and connect WebSocket using current auth credentials.

        Call after authenticate() succeeds.  Returns True if connected.
        """
        if not self._auth_token or not self._feed_token:
            logger.error("Cannot start WebSocket — not authenticated")
            return False

        from app.data.angelone_ws import AngelOneWebSocket

        self.ws = AngelOneWebSocket(
            auth_token=self._auth_token,
            api_key=settings.angelone_api_key,
            client_code=settings.angelone_client_id,
            feed_token=self._feed_token,
        )
        ok = self.ws.connect()
        if ok:
            logger.info("WebSocket streaming started")
        else:
            logger.warning("WebSocket connection failed — will use API polling fallback")
            self.ws = None
        return ok

    def stop_websocket(self) -> None:
        if self.ws:
            self.ws.disconnect()
            self.ws = None

    def subscribe_instrument(
        self, spot_token: str, spot_exchange: str, futures_token: Optional[str] = None,
    ) -> None:
        """Subscribe to spot (and optionally futures) tokens for streaming.

        Tokens are subscribed in Quote mode so we get LTP + volume for
        candle aggregation.
        """
        if not self.ws or not self.ws.is_connected:
            return
        from app.data.angelone_ws import AngelOneWebSocket

        self.ws.subscribe(spot_exchange, [spot_token], AngelOneWebSocket.MODE_QUOTE)

        if futures_token:
            self.ws.subscribe(self.nfo_exchange, [futures_token], AngelOneWebSocket.MODE_QUOTE)

    def bootstrap_ws_candles(
        self, token: str, exchange: str, from_date: str, to_date: str,
    ) -> None:
        """Fetch historical candles via API and seed the WebSocket CandleBuilder.

        Called once per token at the start of the trading day so the
        builder already contains previous-day data needed for indicator
        warmup (EMA200, etc.).
        """
        if not self.ws:
            return

        cache_key = f"{exchange}:{token}"
        if cache_key in self._ws_bootstrapped:
            return

        candles = self.get_candle_data(token, exchange, "ONE_MINUTE", from_date, to_date)
        df = self.candles_to_dataframe(candles)
        if not df.empty:
            self.ws.bootstrap_candles(exchange, token, df)
            self._ws_bootstrapped.add(cache_key)

    def get_live_candles(self, token: str, exchange: str) -> pd.DataFrame:
        """Get 1-min candle DataFrame from WebSocket if available.

        Falls through to empty DataFrame when WebSocket is not connected
        or token is not subscribed, allowing the caller to use the API
        fallback.
        """
        if self.ws and self.ws.is_connected:
            df = self.ws.get_candles_df(exchange, token)
            if not df.empty:
                return df
        return pd.DataFrame()

    def get_live_futures_candles(self, index_name: str) -> pd.DataFrame:
        """Get 1-min futures candle DataFrame from WebSocket."""
        if not self.ws or not self.ws.is_connected:
            return pd.DataFrame()

        token = self._get_index_fut_token(index_name)
        if not token:
            return pd.DataFrame()

        return self.ws.get_candles_df(self.nfo_exchange, token)
