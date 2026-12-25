"""Estimated Indian F&O transaction charges (Dhan, rates effective 1-Apr-2026).

Estimates only — the broker contract note is authoritative.
"""

from __future__ import annotations

BROKERAGE_PER_ORDER = 20.0
GST = 0.18
SEBI = 0.000001
STT = {"OPTION": 0.0015, "FUTURE": 0.0005}          # sell side
STAMP = {"OPTION": 0.00003, "FUTURE": 0.00002}      # buy side
EXCHANGE = {
    ("NFO", "OPTION"): 0.0003553, ("NFO", "FUTURE"): 0.0000183,
    ("BFO", "OPTION"): 0.000325, ("BFO", "FUTURE"): 0.0,
}


def order_charges(side: str, instrument_type: str, price: float, quantity: int, exchange: str) -> float:
    turnover = max(price, 0.0) * max(int(quantity), 0)
    exch = turnover * EXCHANGE.get((exchange, instrument_type), EXCHANGE[("NFO", instrument_type)])
    sebi = turnover * SEBI
    stt = turnover * STT[instrument_type] if side == "SELL" else 0.0
    stamp = turnover * STAMP[instrument_type] if side == "BUY" else 0.0
    return BROKERAGE_PER_ORDER + stt + exch + sebi + stamp + GST * (BROKERAGE_PER_ORDER + exch + sebi)


def basket_charges(legs: list[dict], exchange: str) -> dict:
    """Entry charges, plus a round trip assuming each leg is closed at its entry price."""
    entry = exit_ = 0.0
    for l in legs:
        entry += order_charges(l["side"], l["instrument_type"], l["premium"], l["quantity"], exchange)
        opposite = "SELL" if l["side"] == "BUY" else "BUY"
        exit_ += order_charges(opposite, l["instrument_type"], l["premium"], l["quantity"], exchange)
    return {"entry": round(entry, 0), "round_trip": round(entry + exit_, 0)}
