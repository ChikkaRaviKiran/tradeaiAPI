"""Dhan Live Market Feed (WebSocket v2) — a shared, process-wide LTP table.

One connection serves every consumer: callers ``watch()`` the instruments
they care about and read prices with ``get_ltp()``. Prices are pushed by
Dhan on every trade, so readers get tick-fresh values without spending the
REST quote budget (1 request/second per user).

Dhan allows 5 feed connections per user; opening a 6th disconnects the
oldest (code 805), so this module deliberately keeps a single connection.
"""

from __future__ import annotations

import asyncio
import json
import logging
import struct
import time
from typing import Awaitable, Callable, Iterable, Optional

logger = logging.getLogger(__name__)

FEED_URL = "wss://api-feed.dhan.co"
SUBSCRIBE_TICKER = 15
MAX_PER_MESSAGE = 100
MAX_INSTRUMENTS = 5000
STALE_AFTER_SECONDS = 30.0
HEARTBEAT_INSTRUMENT = ("IDX_I", "13")  # NIFTY 50 index

# Numeric segment codes used in binary packets.
SEGMENT_NAMES = {
    0: "IDX_I",
    1: "NSE_EQ",
    2: "NSE_FNO",
    3: "NSE_CURRENCY",
    4: "BSE_EQ",
    5: "MCX_COMM",
    7: "BSE_CURRENCY",
    8: "BSE_FNO",
}
_KNOWN_SEGMENTS = set(SEGMENT_NAMES.values())

# Response code -> packet size in bytes. Packets carrying an LTP keep it
# as a float32 at bytes 8..11.
_PACKET_SIZES = {2: 16, 3: 112, 4: 50, 5: 12, 6: 16, 7: 8, 8: 162, 50: 10}
_LTP_PACKETS = {2, 3, 4, 8}
_DISCONNECT = 50

DISCONNECT_REASONS = {
    805: "too many feed connections for this Dhan user",
    806: "Data API subscription required",
    807: "access token expired",
    808: "invalid client id",
    809: "authentication failed",
}
# Reasons that will not fix themselves by reconnecting straight away.
_SLOW_RETRY_REASONS = {805, 806, 807, 808, 809}

Credentials = tuple[str, str]
CredentialsProvider = Callable[[], Awaitable[Optional[Credentials]]]


def parse_packets(message: bytes) -> list[dict]:
    """Decode one feed message, which may hold several binary packets."""
    out: list[dict] = []
    offset = 0
    while offset + 8 <= len(message):
        code = message[offset]
        size = _PACKET_SIZES.get(code)
        if size is None or offset + size > len(message):
            break
        _, _, seg, sid = struct.unpack_from("<BHBI", message, offset)
        packet = {"code": code, "segment": SEGMENT_NAMES.get(seg, str(seg)), "security_id": str(sid)}
        if code in _LTP_PACKETS:
            packet["ltp"] = struct.unpack_from("<f", message, offset + 8)[0]
        elif code == 6:
            packet["prev_close"] = struct.unpack_from("<f", message, offset + 8)[0]
        elif code == _DISCONNECT:
            packet["reason"] = struct.unpack_from("<H", message, offset + 8)[0]
        out.append(packet)
        offset += size
    return out


def normalize_segment(segment: str) -> Optional[str]:
    seg = (segment or "").strip().upper()
    return seg if seg in _KNOWN_SEGMENTS else None


class DhanLiveFeed:
    """Keeps one Dhan feed connection alive and a table of last prices."""

    def __init__(self, credentials_provider: CredentialsProvider) -> None:
        self._credentials_provider = credentials_provider
        self._prices: dict[tuple[str, str], tuple[float, float]] = {}
        self._wanted: set[tuple[str, str]] = {HEARTBEAT_INSTRUMENT}
        self._subscribed: set[tuple[str, str]] = set()
        self._wake = asyncio.Event()
        self._task: Optional[asyncio.Task] = None
        self.connected = False
        self.last_message_at: Optional[float] = None
        self.last_error = ""

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.get_running_loop().create_task(self._run(), name="dhan-live-feed")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None
        self.connected = False

    def watch(self, instruments: Iterable[tuple[str, str]]) -> None:
        added = False
        for segment, security_id in instruments:
            seg = normalize_segment(segment)
            sid = str(security_id or "").strip()
            if not seg or not sid.isdigit() or (seg, sid) in self._wanted:
                continue
            if len(self._wanted) >= MAX_INSTRUMENTS:
                logger.warning("Dhan feed: instrument cap %d reached; not watching %s:%s", MAX_INSTRUMENTS, seg, sid)
                break
            self._wanted.add((seg, sid))
            added = True
        if added:
            self._wake.set()

    def get_ltp(self, segment: str, security_id: str) -> Optional[float]:
        if not self.is_live:
            return None
        seg = normalize_segment(segment)
        hit = self._prices.get((seg, str(security_id))) if seg else None
        return hit[0] if hit else None

    @property
    def is_live(self) -> bool:
        """Connected and ticks arriving. NIFTY is always watched, so during
        market hours a silent socket means the feed is not delivering."""
        if not self.connected or self.last_message_at is None:
            return False
        return time.monotonic() - self.last_message_at < STALE_AFTER_SECONDS

    def status(self) -> dict:
        age = None if self.last_message_at is None else round(time.monotonic() - self.last_message_at, 1)
        return {
            "connected": self.connected,
            "live": self.is_live,
            "watching": len(self._wanted),
            "priced": len(self._prices),
            "last_message_age_s": age,
            "error": self.last_error,
        }

    def handle_message(self, message) -> Optional[int]:
        """Apply one feed message; returns a disconnect reason code if sent."""
        if not isinstance(message, (bytes, bytearray)):
            return None
        self.last_message_at = time.monotonic()
        for p in parse_packets(bytes(message)):
            if p["code"] == _DISCONNECT:
                return int(p["reason"])
            ltp = p.get("ltp")
            if ltp is not None and ltp > 0:
                self._prices[(p["segment"], p["security_id"])] = (round(float(ltp), 2), self.last_message_at)
        return None

    async def _run(self) -> None:
        import websockets

        backoff = 2.0
        while True:
            opened_at: Optional[float] = None
            reason: Optional[int] = None
            try:
                creds = await self._credentials_provider()
                if not creds:
                    self.last_error = "no active Dhan account with an access token"
                    reason = -1
                else:
                    client_id, token = creds
                    url = f"{FEED_URL}?version=2&token={token}&clientId={client_id}&authType=2"
                    async with websockets.connect(url, open_timeout=15, max_size=2**20) as ws:
                        self.connected = True
                        self.last_error = ""
                        self._subscribed = set()
                        opened_at = time.monotonic()
                        logger.info("Dhan live feed connected (client %s)", client_id)
                        reason = await self._pump(ws)
                    if reason is not None:
                        text = DISCONNECT_REASONS.get(reason, "unknown reason")
                        self.last_error = f"Dhan closed the feed: {reason} ({text})"
                        logger.warning("Dhan live feed: %s", self.last_error)
            except asyncio.CancelledError:
                self.connected = False
                raise
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"[:300]
                logger.warning("Dhan live feed error: %s", self.last_error)
            self.connected = False
            # A session that stayed up resets the backoff; one that failed or
            # dropped straight away keeps growing it.
            if opened_at is not None and time.monotonic() - opened_at > 60:
                backoff = 2.0
            else:
                backoff = min(backoff * 2, 60.0)
            slow = reason == -1 or reason in _SLOW_RETRY_REASONS
            await asyncio.sleep(120.0 if slow else backoff)

    async def _pump(self, ws) -> Optional[int]:
        """Run subscribe + receive until the socket closes or Dhan disconnects us."""
        self._wake.set()

        async def subscriber() -> None:
            while True:
                await self._wake.wait()
                self._wake.clear()
                pending = sorted(self._wanted - self._subscribed)
                for i in range(0, len(pending), MAX_PER_MESSAGE):
                    batch = pending[i:i + MAX_PER_MESSAGE]
                    await ws.send(json.dumps({
                        "RequestCode": SUBSCRIBE_TICKER,
                        "InstrumentCount": len(batch),
                        "InstrumentList": [{"ExchangeSegment": s, "SecurityId": sid} for s, sid in batch],
                    }))
                    self._subscribed.update(batch)

        sub_task = asyncio.create_task(subscriber())
        try:
            async for message in ws:
                reason = self.handle_message(message)
                if reason is not None:
                    return reason
            return None
        finally:
            sub_task.cancel()
