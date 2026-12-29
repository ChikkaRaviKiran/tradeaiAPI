"""DhanHQ client wrapper for order execution.

Used when ``TRADING_ACCOUNT=dhan``. Data continues to flow from AngelOne
(quotes, candles, option chain); only order placement and exits are routed
through Dhan. Mirrors the design of :mod:`app.data.kite_client`.

Authentication: Dhan uses a static access token (JWT) generated from the
Dhan web portal (no OAuth flow). Combined with ``DHAN_CLIENT_ID``.

Symbol resolution: Dhan orders require a numeric ``securityId`` rather than
a tradingsymbol. We download the published scrip-master CSV once per IST
trading day and resolve by structured fields (underlying + expiry + strike
+ option_type + exchange) so we never depend on broker-specific symbol
formats.
"""

from __future__ import annotations

import csv
import logging
import threading
import time
from datetime import datetime, date, timedelta
from typing import Optional

import pytz
import requests

try:
    from dhanhq import dhanhq as _DhanSDK  # type: ignore
except Exception:  # pragma: no cover — soft import so app boots without dhanhq installed
    _DhanSDK = None  # type: ignore

# v3.x of the SDK requires a DhanContext wrapper rather than passing
# (client_id, access_token) directly to dhanhq(). Import is optional so
# older v2.x installs still work.
try:
    from dhanhq import DhanContext as _DhanContext  # type: ignore
except Exception:  # pragma: no cover
    _DhanContext = None  # type: ignore

logger = logging.getLogger(__name__)
_IST = pytz.timezone("Asia/Kolkata")

EXCHANGE_NSE_FNO = "NSE_FNO"
EXCHANGE_BSE_FNO = "BSE_FNO"
EXCHANGE_NSE_EQ = "NSE_EQ"
EXCHANGE_BSE_EQ = "BSE_EQ"

# Dhan publishes the scrip master daily. The "detailed" CSV contains
# expiry/strike/option_type fields needed for option resolution.
SCRIP_MASTER_URL = "https://images.dhan.co/api-data/api-scrip-master-detailed.csv"

# Process-wide scrip master cache. The CSV is ~240k rows (~15s to download
# and parse) and identical for every account, so all DhanClient instances
# share one copy plus an O(1) option-contract index. A background thread
# prewarms it at startup and each morning so the first order of the day
# does not pay the download + linear-scan cost at entry time.
_SCRIP_LOCK = threading.Lock()
_SCRIP_ROWS: list[dict] = []
_SCRIP_DATE: Optional[date] = None
# securityId -> lot size for every index derivative (all expiries), so the
# kill switch can split any open index position even outside the kept window.
_SCRIP_LOT_BY_SECURITY: dict[str, int] = {}
_INDEX_LOCK = threading.Lock()
_OPTION_INDEX: dict[tuple, dict] = {}
_OPTION_INDEX_ROWS: Optional[list] = None
_PREWARM_LOCK = threading.Lock()
_PREWARM_STARTED = False
SCRIP_MASTER_CACHE_SECONDS = 12 * 3600

# Map our generic exchange tokens → Dhan exchange-segment values
_EXCHANGE_SEGMENT_MAP = {
    "NFO": "NSE_FNO",
    "BFO": "BSE_FNO",
    "NSE": "NSE_EQ",
    "BSE": "BSE_EQ",
    "NSE_FNO": "NSE_FNO",
    "BSE_FNO": "BSE_FNO",
    "NSE_EQ": "NSE_EQ",
    "BSE_EQ": "BSE_EQ",
}

# Reverse: dhan exchange-segment → BaseBroker exchange token
_EXCHANGE_REVERSE = {
    "NSE_FNO": "NFO",
    "BSE_FNO": "BFO",
    "NSE_EQ": "NSE",
    "BSE_EQ": "BSE",
}


def _to_dhan_exchange_segment(exchange: str) -> str:
    return _EXCHANGE_SEGMENT_MAP.get((exchange or "").upper(), "NSE_FNO")


def _mask_dhan_proxy(url: str) -> str:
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


class DhanClient:
    """Thin wrapper around the ``dhanhq`` SDK for order placement.

    Threading note: the SDK is synchronous. Wrap calls in
    ``asyncio.to_thread(...)`` from async contexts.
    """

    def __init__(self, client_id: str, access_token: str, proxy_url: str = "") -> None:
        if _DhanSDK is None:
            raise RuntimeError(
                "dhanhq is not installed. Run `pip install dhanhq`."
            )
        if not client_id or not access_token:
            raise RuntimeError("DhanClient requires client_id and access_token")
        self.client_id = client_id
        self.access_token = access_token
        self.proxy_url = (proxy_url or "").strip()
        # socks5h resolves DNS on the proxy, which then reaches api.dhan.co
        # over IPv6 — Dhan's static-IP whitelist is IPv4, so orders get
        # DH-905 "Invalid IP". socks5 resolves locally (IPv4) instead.
        if self.proxy_url.lower().startswith("socks5h://"):
            self.proxy_url = "socks5://" + self.proxy_url[len("socks5h://"):]
        # Populated by wrapper methods on API-level failure so callers can
        # distinguish "no data" from "auth expired". Cleared at the start of
        # every wrapped call. Shape: {"code": "DH-901", "message": "..."}.
        self.last_error: Optional[dict] = None
        # SDK shape changed in v3.x: dhanhq(client_id, token) → dhanhq(DhanContext(...))
        # Try the new style first, fall back to legacy positional args.
        if _DhanContext is not None:
            try:
                ctx = _DhanContext(client_id, access_token)
                self._dhan = _DhanSDK(ctx)
            except TypeError:
                self._dhan = _DhanSDK(client_id, access_token)
        else:
            self._dhan = _DhanSDK(client_id, access_token)
        # Route all outbound HTTP through the per-account proxy so this Dhan
        # login uses its dedicated Lightsail IP (matches the OptionSelling
        # multi-account isolation pattern).
        if self.proxy_url:
            self._install_proxy_on_sdk_session(self.proxy_url)
            logger.info(
                "DhanClient[%s] routing via proxy %s",
                self.client_id, _mask_dhan_proxy(self.proxy_url),
            )
        self._instrument_cache: list[dict] = []
        self._instrument_cache_date: Optional[date] = None
        _ensure_scrip_prewarm(self)

    def _install_proxy_on_sdk_session(self, proxy_url: str) -> None:
        """Install the proxy on the SDK transport, or fail closed."""
        proxies = {"http": proxy_url, "https": proxy_url}
        candidates: list = []
        for obj in (self._dhan, getattr(self._dhan, "dhan_context", None),
                    getattr(self._dhan, "context", None)):
            if obj is None:
                continue
            candidates.append(obj)
            # SDKs commonly hold the session on one of these attributes
            for attr in ("dhan_http", "session", "_session", "http_session", "_http", "api", "_api"):
                child = getattr(obj, attr, None)
                if child is not None:
                    candidates.append(child)
        for c in candidates:
            sess = getattr(c, "session", None) if not hasattr(c, "proxies") else c
            if sess is None:
                sess = getattr(c, "_session", None)
            if sess is not None and hasattr(sess, "proxies"):
                sess.proxies.update(proxies)
                sess.trust_env = False
                return
        raise RuntimeError("Dhan SDK HTTP session not found; refusing direct connection")

    # ── Profile / health ─────────────────────────────────────────────

    def get_fund_limits(self) -> dict:
        """Return account fund limits / available margin."""
        try:
            resp = self._dhan.get_fund_limits()
            if isinstance(resp, dict) and resp.get("status") == "success":
                return resp.get("data", {}) or {}
        except Exception:
            logger.exception("Dhan get_fund_limits failed")
        return {}

    # ── Market data ─────────────────────────────────────────────────

    def _data_api_post(self, path: str, payload: dict) -> dict:
        """Call a Dhan Data API endpoint using this account's credentials."""
        headers = {
            "Content-Type": "application/json",
            "access-token": self.access_token,
            "client-id": self.client_id,
        }
        proxies = {"http": self.proxy_url, "https": self.proxy_url} if self.proxy_url else None
        response = requests.post(
            f"https://api.dhan.co/v2/{path.lstrip('/')}",
            json=payload,
            headers=headers,
            proxies=proxies,
            timeout=20,
        )
        if not response.ok:
            # raise_for_status() drops Dhan's JSON body (errorCode / data code),
            # which is the only way to tell "token expired" from "Data API not
            # subscribed" or "rate limited".
            raise RuntimeError(
                f"Dhan data API {path} HTTP {response.status_code}: {(response.text or '').strip()[:300]}"
            )
        data = response.json()
        valid_status = str(data.get("status", "")).lower() in {"success", "ok"}
        valid_margin = isinstance(data, dict) and (data.get("totalMargin") is not None or data.get("total_margin") is not None)
        if not isinstance(data, dict) or (not valid_status and not valid_margin):
            raise RuntimeError(str(data))
        return data

    def resolve_underlying_security_id(self, underlying: str) -> Optional[str]:
        """Resolve an index security ID from Dhan's scrip master."""
        target = (underlying or "").upper().strip()
        known = {"NIFTY": "13", "SENSEX": "51"}
        for row in self._load_scrip_master():
            symbol = self._row_get(row, "SM_SYMBOL_NAME", "SYMBOL_NAME", "UNDERLYING_SYMBOL").upper()
            instrument = self._row_get(row, "SEM_INSTRUMENT_NAME", "INSTRUMENT", "INSTRUMENT_TYPE").upper()
            if symbol == target and instrument in {"INDEX", ""}:
                security_id = self._row_get(row, "SEM_SMST_SECURITY_ID", "SECURITY_ID")
                if security_id:
                    return security_id
        return known.get(target)

    def get_option_expiry_list(self, underlying_scrip: str, underlying_segment: str = "IDX_I") -> list[str]:
        data = self._data_api_post("optionchain/expirylist", {
            "UnderlyingScrip": int(underlying_scrip),
            "UnderlyingSeg": underlying_segment,
        })
        return [str(x) for x in (data.get("data") or [])]

    def get_dhan_option_chain(self, underlying: str, expiry: Optional[str] = None) -> dict:
        """Return Dhan's full live option-chain response for an index."""
        security_id = self.resolve_underlying_security_id(underlying)
        if not security_id:
            raise RuntimeError(f"Dhan underlying security ID not found for {underlying}")
        expiries = self.get_option_expiry_list(security_id)
        selected_expiry = expiry if expiry in expiries else (expiries[0] if expiries else "")
        if not selected_expiry:
            raise RuntimeError(f"Dhan returned no active expiry for {underlying}")
        response = self._data_api_post("optionchain", {
            "UnderlyingScrip": int(security_id),
            "UnderlyingSeg": "IDX_I",
            "Expiry": selected_expiry,
        })
        response["expiry"] = selected_expiry
        return response

    def calculate_multi_order_margin(self, legs: list[dict]) -> dict:
        """Calculate combined margin for a basket of Dhan orders."""
        scripts = [{
            "exchangeSegment": "NSE_FNO",
            "transactionType": str(leg["side"]).upper(),
            "quantity": int(leg["quantity"]),
            "productType": "MARGIN",
            "securityId": str(leg["security_id"]),
            "price": float(leg.get("premium") or 0),
            "triggerPrice": 0,
        } for leg in legs if leg.get("security_id")]
        if not scripts:
            raise RuntimeError("No Dhan security IDs available for margin calculation")
        return self._data_api_post("margincalculator/multi", {
            "includePosition": True,
            "includeOrder": True,
            "dhanClientId": self.client_id,
            "scripList": scripts,
        })

    # ── Orders ───────────────────────────────────────────────────────

    def place_order(
        self,
        security_id: str,
        exchange_segment: str,
        transaction_type: str,
        quantity: int,
        order_type: str = "MARKET",
        product_type: str = "INTRADAY",
        price: float = 0.0,
        trigger_price: float = 0.0,
        validity: str = "DAY",
    ) -> dict:
        """Place an order. Returns the raw Dhan response dict.

        Dhan expects string constants for transaction/order/product types.
        Both the order_type and price are normalised here as a safety
        net so a bad caller can never accidentally place a LIMIT order
        when MARKET was intended (Dhan treats any non-zero price on a
        MARKET payload as a LIMIT order in some account configs, leaving
        the order pending in the order book).
        """
        order_type_norm = (order_type or "MARKET").upper().strip()
        if order_type_norm not in {"LIMIT", "MARKET", "STOP_LOSS", "STOP_LOSS_MARKET"}:
            order_type_norm = "MARKET"
        # MARKET / SL-MARKET must have price=0 and trigger_price=0 (for MARKET)
        if order_type_norm == "MARKET":
            price = 0.0
            trigger_price = 0.0
        elif order_type_norm == "STOP_LOSS_MARKET":
            price = 0.0

        payload_log = {
            "security_id": str(security_id),
            "exchange_segment": exchange_segment,
            "transaction_type": transaction_type,
            "quantity": int(quantity),
            "order_type": order_type_norm,
            "product_type": product_type,
            "price": float(price or 0),
            "trigger_price": float(trigger_price or 0),
            "validity": validity,
        }
        logger.info("DHAN PLACE_ORDER payload: %s", payload_log)

        try:
            resp = self._dhan.place_order(
                security_id=str(security_id),
                exchange_segment=exchange_segment,
                transaction_type=transaction_type,
                quantity=int(quantity),
                order_type=order_type_norm,
                product_type=product_type,
                price=float(price or 0),
                trigger_price=float(trigger_price or 0),
                validity=validity,
            )
            logger.info("DHAN PLACE_ORDER response: %s", resp)
            return resp if isinstance(resp, dict) else {"status": "failure", "raw": str(resp)}
        except Exception as exc:
            logger.exception("Dhan place_order failed")
            return {"status": "failure", "remarks": {"error_message": str(exc)}}

    def cancel_order(self, order_id: str) -> bool:
        try:
            resp = self._dhan.cancel_order(order_id)
            return isinstance(resp, dict) and resp.get("status") == "success"
        except Exception:
            logger.exception("Dhan cancel_order failed for %s", order_id)
            return False

    def modify_order(
        self,
        order_id: str,
        order_type: Optional[str] = None,
        quantity: Optional[int] = None,
        price: Optional[float] = None,
        trigger_price: Optional[float] = None,
        validity: str = "DAY",
        leg_name: str = "ENTRY_LEG",
    ) -> bool:
        try:
            resp = self._dhan.modify_order(
                order_id=order_id,
                order_type=order_type or "MARKET",
                leg_name=leg_name,
                quantity=int(quantity) if quantity is not None else 0,
                price=float(price) if price is not None else 0.0,
                trigger_price=float(trigger_price) if trigger_price is not None else 0.0,
                disclosed_quantity=0,
                validity=validity,
            )
            return isinstance(resp, dict) and resp.get("status") == "success"
        except Exception:
            logger.exception("Dhan modify_order failed for %s", order_id)
            return False

    def get_order_by_id(self, order_id: str) -> dict:
        try:
            resp = self._dhan.get_order_by_id(order_id)
            if isinstance(resp, dict) and resp.get("status") == "success":
                data = resp.get("data")
                if isinstance(data, list) and data:
                    return data[0]
                if isinstance(data, dict):
                    return data
        except Exception:
            logger.exception("Dhan get_order_by_id failed for %s", order_id)
        return {}

    def get_order_list(self) -> list[dict]:
        try:
            resp = self._dhan.get_order_list()
            if isinstance(resp, dict) and resp.get("status") == "success":
                data = resp.get("data") or []
                return data if isinstance(data, list) else []
        except Exception:
            logger.exception("Dhan get_order_list failed")
        return []

    def get_positions(self) -> list[dict]:
        self.last_error = None
        try:
            resp = self._dhan.get_positions()
            if isinstance(resp, dict):
                if resp.get("status") == "success":
                    data = resp.get("data") or []
                    return data if isinstance(data, list) else []
                # Explicit API-level failure — record it so callers (e.g. EOD
                # snapshot writer) can distinguish auth expiry from a real
                # "zero positions" day and skip destructive writes.
                remarks = resp.get("remarks") or {}
                if isinstance(remarks, dict):
                    err_code = str(remarks.get("error_code") or "")
                    err_msg = str(remarks.get("error_message") or "")
                else:
                    err_code, err_msg = "", str(remarks)
                self.last_error = {"code": err_code, "message": err_msg}
                logger.error(
                    "Dhan get_positions returned failure status: %s - %s",
                    err_code or "?",
                    err_msg or "?",
                )
        except Exception as e:
            self.last_error = {"code": "SDK_EXCEPTION", "message": str(e)}
            logger.exception("Dhan get_positions failed")
        return []

    def get_ltp(self, exchange_segment: str, security_id: str) -> Optional[float]:
        """Best-effort LTP fetch using the SDK's quote endpoint."""
        try:
            payload = {exchange_segment: [int(security_id)]}
            if hasattr(self._dhan, "ticker_data"):
                resp = self._dhan.ticker_data(payload)
            elif hasattr(self._dhan, "quote_data"):
                resp = self._dhan.quote_data(payload)
            else:
                return None
            if isinstance(resp, dict) and resp.get("status") == "success":
                data = (resp.get("data") or {}).get("data") or resp.get("data") or {}
                seg = data.get(exchange_segment) if isinstance(data, dict) else None
                if isinstance(seg, dict):
                    row = seg.get(str(security_id)) or seg.get(int(security_id))
                    if isinstance(row, dict):
                        ltp = row.get("last_price") or row.get("LTP") or row.get("ltp")
                        if ltp is not None:
                            return float(ltp)
        except Exception:
            logger.debug("Dhan LTP fetch failed for %s/%s", exchange_segment, security_id)
        return None

    # ── Instrument master ────────────────────────────────────────────

    def _load_scrip_master(self, force: bool = False) -> list[dict]:
        global _SCRIP_ROWS, _SCRIP_DATE, _SCRIP_LOT_BY_SECURITY
        today = datetime.now(_IST).date()
        if not force and _SCRIP_ROWS and _SCRIP_DATE == today:
            return _SCRIP_ROWS
        with _SCRIP_LOCK:
            if not force and _SCRIP_ROWS and _SCRIP_DATE == today:
                return _SCRIP_ROWS
            try:
                from app.core.instruments import MASTER_OPTION_WINDOW_DAYS, master_underlyings

                underlyings = master_underlyings()
                horizon = today + timedelta(days=MASTER_OPTION_WINDOW_DAYS)
                rows: list[dict] = []
                lots: dict[str, int] = {}
                seen = 0
                # Stream + filter: holding the whole CSV as dicts costs ~400 MB.
                with requests.get(SCRIP_MASTER_URL, timeout=60, stream=True) as r:
                    r.raise_for_status()
                    r.encoding = "utf-8-sig"
                    for row in csv.DictReader(r.iter_lines(decode_unicode=True)):
                        seen += 1
                        if self._keep_scrip_row(row, underlyings, today, horizon, lots):
                            rows.append(row)
                if not any(
                    self._row_get(r_, "SEM_INSTRUMENT_NAME", "INSTRUMENT", "INSTRUMENT_TYPE").upper() == "OPTIDX"
                    for r_ in rows
                ):
                    logger.error(
                        "Dhan scrip master: no %s options kept from %d rows — schema change?",
                        sorted(underlyings), seen,
                    )
                _SCRIP_ROWS = rows
                _SCRIP_DATE = today
                _SCRIP_LOT_BY_SECURITY = lots
                self._instrument_cache = rows
                self._instrument_cache_date = today
                logger.info(
                    "Dhan scrip master loaded: kept %d of %d rows (%s, options ≤ %s)",
                    len(rows), seen, ",".join(sorted(underlyings)), horizon,
                )
                return rows
            except Exception:
                logger.exception("Dhan scrip master download failed")
                return _SCRIP_ROWS  # may be empty or yesterday's copy

    @classmethod
    def _keep_scrip_row(
        cls, row: dict, underlyings: set[str], today: date, horizon: date, lots: dict[str, int],
    ) -> bool:
        """Keep index rows, plus futures and near-expiry options of ``underlyings``."""
        instr = cls._row_get(row, "SEM_INSTRUMENT_NAME", "INSTRUMENT", "INSTRUMENT_TYPE").upper()
        if instr == "INDEX":
            return True
        if instr not in {"OPTIDX", "FUTIDX"}:
            return False
        sec_id = cls._row_get(row, "SEM_SMST_SECURITY_ID", "SECURITY_ID")
        if sec_id:
            try:
                lot = int(float(cls._row_get(row, "SEM_LOT_UNITS", "LOT_SIZE", "LOT_UNITS") or 0))
            except ValueError:
                lot = 0
            if lot > 0:
                lots[sec_id] = lot
        under = cls._row_get(row, "SM_SYMBOL_NAME", "UNDERLYING_SYMBOL", "SYMBOL_NAME", "DISPLAY_NAME").upper()
        if under not in underlyings:
            return False
        expiry = cls._parse_expiry(cls._row_get(row, "SEM_EXPIRY_DATE", "SM_EXPIRY_DATE", "EXPIRY_DATE"))
        if not expiry or expiry < today:
            return False
        return instr == "FUTIDX" or expiry <= horizon

    def _option_row_key(self, row: dict) -> Optional[tuple]:
        """Index key mirroring the exact-underlying match in _find_option_row."""
        instr = self._row_get(row, "SEM_INSTRUMENT_NAME", "INSTRUMENT", "INSTRUMENT_TYPE")
        if instr.upper() not in {"OPTIDX", "OPTSTK", "OPTFUT"}:
            return None
        seg = self._row_get(row, "SEM_EXM_EXCH_ID", "EXCH_ID", "exchange_segment")
        segment = self._row_get(row, "SEM_SEGMENT", "SEGMENT")
        if seg == "NSE" and segment in {"D", "E"}:
            row_segment = "NSE_FNO"
        elif seg == "BSE" and segment in {"D", "E"}:
            row_segment = "BSE_FNO"
        else:
            return None
        under = self._row_get(
            row, "SM_SYMBOL_NAME", "UNDERLYING_SYMBOL",
            "SYMBOL_NAME", "DISPLAY_NAME",
        ).upper()
        if not under:
            return None
        opt = self._row_get(row, "SEM_OPTION_TYPE", "OPTION_TYPE").upper()
        try:
            strike = float(self._row_get(row, "SEM_STRIKE_PRICE", "STRIKE_PRICE") or 0)
        except ValueError:
            return None
        exp_str = self._row_get(row, "SEM_EXPIRY_DATE", "SM_EXPIRY_DATE", "EXPIRY_DATE")
        if not exp_str:
            return None
        expiry = self._parse_expiry(exp_str)
        if not expiry:
            return None
        return (row_segment, under, opt, strike, expiry)

    def _get_option_index(self) -> dict:
        global _OPTION_INDEX, _OPTION_INDEX_ROWS
        rows = self._load_scrip_master()
        if rows and _OPTION_INDEX_ROWS is rows:
            return _OPTION_INDEX
        with _INDEX_LOCK:
            if rows and _OPTION_INDEX_ROWS is rows:
                return _OPTION_INDEX
            started = time.monotonic()
            idx: dict[tuple, dict] = {}
            for row in rows:
                key = self._option_row_key(row)
                if key is not None and key not in idx:
                    idx[key] = row
            _OPTION_INDEX = idx
            _OPTION_INDEX_ROWS = rows
            logger.info(
                "Dhan option index built: %d contracts in %.1fs",
                len(idx), time.monotonic() - started,
            )
            return idx

    def prewarm_scrip_master(self) -> None:
        try:
            self._get_option_index()
        except Exception:
            logger.exception("Dhan scrip master prewarm failed")

    def refresh_scrip_master(self, force: bool = True) -> int:
        rows = self._load_scrip_master(force=force)
        return len(rows)

    @staticmethod
    def _row_get(row: dict, *keys: str) -> str:
        for k in keys:
            v = row.get(k)
            if v is not None and str(v).strip() != "":
                return str(v).strip()
        return ""

    def resolve_option_security_id(
        self,
        underlying: str,
        expiry: date,
        strike: float,
        option_type: str,
        exchange: str,
    ) -> Optional[str]:
        """Find Dhan ``securityId`` for an option contract."""
        row = self._find_option_row(underlying, expiry, strike, option_type, exchange)
        if not row:
            return None
        sec_id = self._row_get(row, "SEM_SMST_SECURITY_ID", "SECURITY_ID")
        return sec_id or None

    def get_lot_size_for_security_id(self, security_id: str) -> int:
        """Return the exchange-published lot size for a known ``securityId``.

        Used by the kill-switch force-close path, which only has the
        broker's positions payload (securityId, no structured
        underlying/expiry/strike) to work with.
        """
        target = str(security_id or "").strip()
        if not target:
            return 0
        self._load_scrip_master()
        lot = _SCRIP_LOT_BY_SECURITY.get(target)
        if lot:
            return lot
        for row in self._load_scrip_master():
            sec_id = self._row_get(row, "SEM_SMST_SECURITY_ID", "SECURITY_ID")
            if sec_id == target:
                raw = self._row_get(row, "SEM_LOT_UNITS", "LOT_SIZE", "LOT_UNITS")
                try:
                    ls = int(float(raw)) if raw else 0
                    return ls if ls > 0 else 0
                except (ValueError, TypeError):
                    return 0
        return 0

    def resolve_index_future(self, underlying: str, exchange: str = "NFO") -> Optional[dict]:
        """Nearest-expiry index future (FUTIDX) for ``underlying``.

        Returns ``{"security_id", "trading_symbol", "expiry", "lot_size"}`` or None.
        """
        target_under = (underlying or "").upper().strip()
        target_segment = _to_dhan_exchange_segment(exchange)
        today = datetime.now(_IST).date()
        best: Optional[tuple] = None
        for row in self._load_scrip_master():
            instr = self._row_get(row, "SEM_INSTRUMENT_NAME", "INSTRUMENT", "INSTRUMENT_TYPE").upper()
            if instr != "FUTIDX":
                continue
            seg = self._row_get(row, "SEM_EXM_EXCH_ID", "EXCH_ID", "exchange_segment")
            row_segment = {"NSE": "NSE_FNO", "BSE": "BSE_FNO"}.get(seg, "")
            if row_segment != target_segment:
                continue
            under = self._row_get(row, "SM_SYMBOL_NAME", "UNDERLYING_SYMBOL", "SYMBOL_NAME").upper()
            if under != target_under:
                continue
            expiry = self._parse_expiry(self._row_get(row, "SEM_EXPIRY_DATE", "SM_EXPIRY_DATE", "EXPIRY_DATE"))
            if not expiry or expiry < today:
                continue
            if best is None or expiry < best[0]:
                best = (expiry, row)
        if best is None:
            return None
        expiry, row = best
        try:
            lot = int(float(self._row_get(row, "SEM_LOT_UNITS", "LOT_SIZE", "LOT_UNITS") or 0))
        except ValueError:
            lot = 0
        return {
            "security_id": self._row_get(row, "SEM_SMST_SECURITY_ID", "SECURITY_ID"),
            "trading_symbol": self._row_get(row, "SEM_TRADING_SYMBOL", "SEM_CUSTOM_SYMBOL", "DISPLAY_NAME"),
            "expiry": expiry,
            "lot_size": lot,
        }

    def resolve_option_lot_size(
        self,
        underlying: str,
        expiry: date,
        strike: float,
        option_type: str,
        exchange: str,
    ) -> Optional[int]:
        """Return the exchange-published lot size for an option contract.

        Critical for expiries straddling SEBI lot-size revisions: existing
        (older-issued) contracts retain their original lot size while newly
        issued ones use the revised value. Using a stale static lot_size
        from instrument config causes "Invalid Quantity" rejections.
        """
        row = self._find_option_row(underlying, expiry, strike, option_type, exchange)
        if not row:
            return None
        raw = self._row_get(row, "SEM_LOT_UNITS", "LOT_SIZE", "LOT_UNITS")
        try:
            ls = int(float(raw)) if raw else 0
            return ls if ls > 0 else None
        except (ValueError, TypeError):
            return None

    def _find_option_row(
        self,
        underlying: str,
        expiry: date,
        strike: float,
        option_type: str,
        exchange: str,
    ) -> Optional[dict]:
        """Locate the scrip-master row for a specific option contract.

        Args:
            underlying: e.g. "NIFTY", "BANKNIFTY", "SENSEX".
            expiry: contract expiry as ``date``.
            strike: numeric strike price.
            option_type: "CE" or "PE".
            exchange: "NFO", "BFO", or Dhan-segment string.
        """
        if not underlying or not expiry or not strike or not option_type:
            return None
        target_segment = _to_dhan_exchange_segment(exchange)
        target_strike = float(strike)
        target_opt = option_type.upper()
        target_under = underlying.upper()

        try:
            hit = self._get_option_index().get(
                (target_segment, target_under, target_opt, target_strike, expiry)
            )
        except Exception:
            hit = None
            logger.debug("Dhan option index lookup failed", exc_info=True)
        if hit is not None:
            return hit

        for row in self._load_scrip_master():
            seg = self._row_get(row, "SEM_EXM_EXCH_ID", "EXCH_ID", "exchange_segment")
            # SEM_EXM_EXCH_ID is "NSE"/"BSE"; SEM_SEGMENT denotes "D" (derivative).
            # Dhan's "detailed" CSV uses SEGMENT (no SEM_ prefix), so fall
            # back to that — without the fallback every option row was
            # silently rejected and the resolver returned None for all
            # contracts (NIFTY+SENSEX) starting from the day Dhan changed
            # the master schema.
            segment = self._row_get(row, "SEM_SEGMENT", "SEGMENT")
            instr = self._row_get(row, "SEM_INSTRUMENT_NAME", "INSTRUMENT", "INSTRUMENT_TYPE")
            if instr.upper() not in {"OPTIDX", "OPTSTK", "OPTFUT"}:
                continue
            # Map row to a dhan exchange segment
            if seg == "NSE" and segment in {"D", "E"}:
                row_segment = "NSE_FNO"
            elif seg == "BSE" and segment in {"D", "E"}:
                row_segment = "BSE_FNO"
            else:
                row_segment = ""
            if row_segment != target_segment:
                continue

            # Exact-match against the dedicated underlying-symbol column.
            # A substring match would wrongly route NIFTY → FINNIFTY /
            # MIDCPNIFTY / BANKNIFTY because "NIFTY" is contained in all
            # of them. Compare against SM_SYMBOL_NAME (or equivalents)
            # exactly; fall back to a trading-symbol PREFIX match only
            # when the underlying column is missing so older master
            # schemas still resolve.
            under_exact = self._row_get(
                row, "SM_SYMBOL_NAME", "UNDERLYING_SYMBOL",
                "SYMBOL_NAME", "DISPLAY_NAME",
            ).upper()
            if under_exact:
                if under_exact != target_under:
                    continue
            else:
                tsym = self._row_get(row, "SEM_TRADING_SYMBOL").upper()
                if not tsym.startswith(target_under):
                    continue
                # Ensure prefix isn't accidentally matching a longer
                # underlying (e.g. NIFTY vs FINNIFTY). The character
                # right after the prefix must NOT be a letter — option
                # trading symbols put the expiry digits/format next.
                tail = tsym[len(target_under):len(target_under) + 1]
                if tail.isalpha():
                    continue
            opt = self._row_get(row, "SEM_OPTION_TYPE", "OPTION_TYPE").upper()
            if opt != target_opt:
                continue
            try:
                row_strike = float(
                    self._row_get(row, "SEM_STRIKE_PRICE", "STRIKE_PRICE") or 0
                )
            except ValueError:
                continue
            if row_strike != target_strike:
                continue
            exp_str = self._row_get(row, "SEM_EXPIRY_DATE", "SM_EXPIRY_DATE", "EXPIRY_DATE")
            if not exp_str:
                continue
            row_expiry = self._parse_expiry(exp_str)
            if not row_expiry or row_expiry != expiry:
                continue
            return row
        return None

    @staticmethod
    def _parse_expiry(s: str) -> Optional[date]:
        s = s.strip()
        # Dhan typically uses "2026-04-09" or "2026-04-09 14:30:00"
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%d-%b-%Y", "%d/%m/%Y"):
            try:
                return datetime.strptime(s.split(".")[0], fmt).date()
            except ValueError:
                continue
        return None

    def resolve_from_angel_symbol(
        self, angel_symbol: str, exchange: str
    ) -> Optional[str]:
        """Convert AngelOne-format option symbol to Dhan ``securityId``.

        Supported formats mirror :meth:`KiteClient.resolve_from_angel_symbol`:
          - NFO:  ``NIFTY09APR2622500CE`` (DDMMMYY + strike + CE/PE)
          - BFO:  ``SENSEX2640923900CE``  (YY + month_int + DD + strike + CE/PE)
        """
        if not angel_symbol:
            return None
        import re

        m = re.match(
            r"^(NIFTY|BANKNIFTY|FINNIFTY|MIDCPNIFTY)(\d{2})([A-Z]{3})(\d{2})(\d+)(CE|PE)$",
            angel_symbol,
        )
        if m:
            name, day, mon, year, strike, opt = m.groups()
            try:
                expiry = datetime.strptime(f"{day}{mon}{year}", "%d%b%y").date()
            except ValueError:
                return None
            return self.resolve_option_security_id(
                underlying=name, expiry=expiry, strike=float(strike),
                option_type=opt, exchange=exchange,
            )

        m = re.match(r"^(SENSEX|BANKEX)(\d+)(CE|PE)$", angel_symbol)
        if m:
            name, mid, opt = m.groups()
            for month_width in (2, 1):
                prefix_len = 2 + month_width + 2
                if len(mid) <= prefix_len:
                    continue
                try:
                    yy = int(mid[0:2])
                    mm = int(mid[2 : 2 + month_width])
                    dd = int(mid[2 + month_width : 4 + month_width])
                    strike_part = mid[prefix_len:]
                    if not (1 <= mm <= 12) or not (1 <= dd <= 31) or not strike_part.isdigit():
                        continue
                    expiry = datetime(2000 + yy, mm, dd).date()
                    sec = self.resolve_option_security_id(
                        underlying=name, expiry=expiry, strike=float(strike_part),
                        option_type=opt, exchange=exchange,
                    )
                    if sec:
                        return sec
                except (ValueError, TypeError):
                    continue
        return None


def _ensure_scrip_prewarm(client: "DhanClient") -> None:
    """Start one daemon thread that keeps the shared scrip master + option
    index warm: immediately, then every day at 08:45 IST before market open."""
    global _PREWARM_STARTED
    with _PREWARM_LOCK:
        if _PREWARM_STARTED:
            return
        _PREWARM_STARTED = True

    def _loop() -> None:
        while True:
            client.prewarm_scrip_master()
            now = datetime.now(_IST)
            nxt = now.replace(hour=8, minute=45, second=0, microsecond=0)
            if nxt <= now:
                nxt += timedelta(days=1)
            time.sleep(max(60.0, (nxt - now).total_seconds()))

    threading.Thread(target=_loop, name="dhan-scrip-prewarm", daemon=True).start()
