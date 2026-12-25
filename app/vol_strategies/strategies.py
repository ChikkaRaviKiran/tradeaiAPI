"""The six Natenberg strategies: catalog (shown in the UI) + leg builders."""

from __future__ import annotations

from typing import Callable

from app.vol_strategies.context import MarketContext, PreviewError

MAX_LOTS = 50

_LOTS = {"key": "lots", "label": "Lots", "type": "int", "default": 1, "min": 1, "max": MAX_LOTS,
         "help": "Number of lots per leg (multiplied by the exchange lot size)."}


def _leg(ctx: MarketContext, side: str, idx: int, strike: float, opt: str, lots: int, role: str) -> dict:
    q = ctx.quote(idx, strike, opt)
    exp = ctx.chain(idx).expiry
    price, basis = q.exec_price(side)
    return {
        "side": side, "instrument_type": "OPTION", "option_type": opt, "strike": float(strike),
        "expiry": exp.isoformat(), "expiry_idx": idx, "lots": int(lots), "quantity": int(lots) * ctx.lot_size,
        "premium": round(price, 2), "ltp": round(q.ltp, 2), "price_basis": basis, "bid": q.bid, "ask": q.ask, "oi": q.oi,
        "iv": ctx.iv(idx, strike, opt), "security_id": q.security_id, "role": role,
    }


def _int(params: dict, key: str, default: int, lo: int, hi: int) -> int:
    try:
        v = int(params.get(key, default))
    except (TypeError, ValueError):
        raise PreviewError(f"'{key}' must be a whole number")
    if not lo <= v <= hi:
        raise PreviewError(f"'{key}' must be between {lo} and {hi}")
    return v


def _num(params: dict, key: str, default: float, lo: float, hi: float) -> float:
    try:
        v = float(params.get(key, default))
    except (TypeError, ValueError):
        raise PreviewError(f"'{key}' must be a number")
    if not lo <= v <= hi:
        raise PreviewError(f"'{key}' must be between {lo:g} and {hi:g}")
    return v


def _choice(params: dict, key: str, default: str, options: list[str]) -> str:
    v = str(params.get(key, default))
    if v not in options:
        raise PreviewError(f"'{key}' must be one of {', '.join(options)}")
    return v


def _below(ctx: MarketContext, idx: int, target: float, opt: str, must_be_below: float) -> float:
    k = ctx.snap(idx, min(target, must_be_below - ctx.strike_interval), opt, "down")
    if k >= must_be_below:
        raise PreviewError("Not enough strikes in the chain below the short strike for the wing")
    return k


def _above(ctx: MarketContext, idx: int, target: float, opt: str, must_be_above: float) -> float:
    k = ctx.snap(idx, max(target, must_be_above + ctx.strike_interval), opt, "up")
    if k <= must_be_above:
        raise PreviewError("Not enough strikes in the chain above the short strike for the wing")
    return k


# ── 1. Iron Fly / Iron Condor ─────────────────────────────────────────────
def build_iron(ctx: MarketContext, p: dict) -> dict:
    lots = _int(p, "lots", 1, 1, MAX_LOTS)
    variant = _choice(p, "variant", "iron_fly", ["iron_fly", "iron_condor"])
    wing = _num(p, "wing_sigma", 1.5, 0.5, 4.0)
    short = _num(p, "short_sigma", 0.5, 0.1, 2.0)
    sig = ctx.sigma_points(0)
    atm = ctx.atm_strike(0)
    if variant == "iron_fly":
        sp = sc = atm
    else:
        sp = ctx.snap(0, atm - short * sig, "PE", "down")
        sc = ctx.snap(0, atm + short * sig, "CE", "up")
        if sp >= atm:
            sp = _below(ctx, 0, atm, "PE", atm)
        if sc <= atm:
            sc = _above(ctx, 0, atm, "CE", atm)
    lp = _below(ctx, 0, atm - wing * sig, "PE", sp)
    lc = _above(ctx, 0, atm + wing * sig, "CE", sc)
    legs = [
        _leg(ctx, "BUY", 0, lp, "PE", lots, "Protective put wing"),
        _leg(ctx, "BUY", 0, lc, "CE", lots, "Protective call wing"),
        _leg(ctx, "SELL", 0, sp, "PE", lots, "Short put (premium)"),
        _leg(ctx, "SELL", 0, sc, "CE", lots, "Short call (premium)"),
    ]
    return {"legs": legs, "notes": [
        f"Expected move to expiry (1σ): ±{sig:.0f} pts. Wings at ~{wing:g}σ cap the loss.",
        "Profit is highest if the index stays near the short strike(s) until expiry.",
    ], "extra": {"sigma_points": round(sig, 1), "atm_strike": atm}}


# ── 2. Event Long Straddle ────────────────────────────────────────────────
def build_event_straddle(ctx: MarketContext, p: dict) -> dict:
    lots = _int(p, "lots", 1, 1, MAX_LOTS)
    offset = _int(p, "strike_offset", 0, -5, 5)
    k = ctx.snap(0, ctx.atm_strike(0) + offset * ctx.strike_interval, "CE")
    legs = [_leg(ctx, "BUY", 0, k, "CE", lots, "Long call"), _leg(ctx, "BUY", 0, k, "PE", lots, "Long put")]
    implied_move = legs[0]["ltp"] + legs[1]["ltp"]
    rv = ctx.rv20 or ctx.rv10
    rv_move = ctx.spot * rv * (ctx.t_years(0) ** 0.5) * 0.8 if rv else None
    big = [e for e in ctx.events if e.get("impact") == "high"]
    notes = [f"The market is pricing a move of about ±{implied_move:.0f} pts (straddle cost) by expiry."]
    if not big:
        notes.append("⚠ No high-impact event before this expiry — long straddles usually lose to time decay without a catalyst.")
    else:
        notes.append("Catalysts before expiry: " + "; ".join(f"{e['date']} {e['title']}" for e in big[:4]))
    notes.append("Plan: exit soon after the event; implied volatility usually collapses right after the announcement.")
    return {"legs": legs, "notes": notes, "extra": {
        "implied_move": round(implied_move, 1),
        "realized_move_estimate": round(rv_move, 1) if rv_move else None,
        "edge_ratio": round(rv_move / implied_move, 2) if rv_move and implied_move else None,
        "catalysts": big,
    }}


# ── 3. Calendar Spread ────────────────────────────────────────────────────
def build_calendar(ctx: MarketContext, p: dict) -> dict:
    lots = _int(p, "lots", 1, 1, MAX_LOTS)
    opt_choice = _choice(p, "option_type", "CE", ["CE", "PE", "BOTH"])
    ctx.chain(1)
    k = ctx.atm_strike(0)
    opts = ["CE", "PE"] if opt_choice == "BOTH" else [opt_choice]
    legs = []
    for opt in opts:
        legs.append(_leg(ctx, "BUY", 1, k, opt, lots, f"Long next-expiry {opt}"))
    for opt in opts:
        legs.append(_leg(ctx, "SELL", 0, k, opt, lots, f"Short near-expiry {opt}"))
    near_iv, next_iv = ctx.atm_iv(0), ctx.atm_iv(1)
    return {"legs": legs, "notes": [
        f"Near-expiry ATM IV {near_iv * 100:.1f}% vs next-expiry {next_iv * 100:.1f}% "
        f"({(near_iv - next_iv) * 100:+.1f} vol pts). Best when the near expiry is the richer one.",
        "Payoff at the near expiry is estimated with Black-Scholes for the longer option (assumes its IV is unchanged).",
    ], "extra": {"near_iv": round(near_iv, 4), "next_iv": round(next_iv, 4), "strike": k}}


# ── 4. Put Backspread ─────────────────────────────────────────────────────
def build_put_backspread(ctx: MarketContext, p: dict) -> dict:
    lots = _int(p, "lots", 1, 1, MAX_LOTS)
    mult = _int(p, "buy_multiplier", 2, 2, 3)
    dist = _num(p, "long_sigma", 1.0, 0.25, 3.0)
    atm = ctx.atm_strike(0)
    lk = _below(ctx, 0, atm - dist * ctx.sigma_points(0), "PE", atm)
    legs = [
        _leg(ctx, "BUY", 0, lk, "PE", lots * mult, f"Long OTM puts ({mult}x)"),
        _leg(ctx, "SELL", 0, atm, "PE", lots, "Short ATM put (finances the longs)"),
    ]
    return {"legs": legs, "notes": [
        f"Sell 1 ATM put, buy {mult} puts at {lk:g}. Gains accelerate in a sharp fall (crash insurance).",
        f"Worst case is a slow drift down to about {lk:g} at expiry.",
    ], "extra": {"long_strike": lk, "short_strike": atm}}


# ── 5. Skew trades ────────────────────────────────────────────────────────
def skew_metrics(ctx: MarketContext) -> dict:
    sig = ctx.sigma_points(0)
    atm = ctx.atm_strike(0)
    kp = ctx.snap(0, atm - sig, "PE", "down")
    kc = ctx.snap(0, atm + sig, "CE", "up")
    ivp, ivc, iva = ctx.iv(0, kp, "PE"), ctx.iv(0, kc, "CE"), ctx.atm_iv(0)
    return {
        "put_wing_strike": kp, "call_wing_strike": kc,
        "put_wing_iv": round(ivp, 4) if ivp else None, "call_wing_iv": round(ivc, 4) if ivc else None,
        "atm_iv": round(iva, 4),
        "skew_vol_pts": round((ivp - ivc) * 100, 2) if ivp and ivc else None,
    }


def build_skew(ctx: MarketContext, p: dict) -> dict:
    lots = _int(p, "lots", 1, 1, MAX_LOTS)
    variant = _choice(p, "variant", "put_spread", ["put_spread", "risk_reversal"])
    dist = _num(p, "distance_sigma", 1.0, 0.25, 3.0)
    sig = ctx.sigma_points(0)
    atm = ctx.atm_strike(0)
    sk = skew_metrics(ctx)
    low_put = _below(ctx, 0, atm - dist * sig, "PE", atm)
    if variant == "put_spread":
        legs = [
            _leg(ctx, "BUY", 0, atm, "PE", lots, "Long ATM put (cheaper IV)"),
            _leg(ctx, "SELL", 0, low_put, "PE", lots, "Short OTM put (richer IV)"),
        ]
        notes = ["Bearish put spread that sells the expensive (high-IV) downside put to finance the ATM put. Risk is capped."]
    else:
        call = _above(ctx, 0, atm + dist * sig, "CE", atm)
        legs = [
            _leg(ctx, "BUY", 0, call, "CE", lots, "Long OTM call (cheap IV)"),
            _leg(ctx, "SELL", 0, low_put, "PE", lots, "Short OTM put (expensive IV)"),
        ]
        notes = ["Bullish risk reversal: sells the over-priced put to buy the cheap call.",
                 "⚠ The short put has unlimited-style downside risk in a crash. Use small size."]
    if sk["skew_vol_pts"] is not None:
        notes.insert(0, f"Put-wing IV {sk['put_wing_iv'] * 100:.1f}% vs call-wing IV {sk['call_wing_iv'] * 100:.1f}% "
                        f"→ skew {sk['skew_vol_pts']:+.1f} vol pts.")
    return {"legs": legs, "notes": notes, "extra": sk}


# ── 6. Gamma Scalping ─────────────────────────────────────────────────────
def build_gamma_scalp(ctx: MarketContext, p: dict) -> dict:
    lots = _int(p, "lots", 1, 1, MAX_LOTS)
    band = _num(p, "hedge_band_lots", 0.5, 0.25, 3.0)
    k = ctx.atm_strike(0)
    legs = [_leg(ctx, "BUY", 0, k, "CE", lots, "Long call"), _leg(ctx, "BUY", 0, k, "PE", lots, "Long put")]
    fut = ctx.future
    notes = [
        "Step 1 (now): buy the ATM straddle. Step 2 (during the day): use 'Check hedge' to re-neutralise delta with index futures.",
        f"Hedge when the net delta exceeds ±{band:g} lot(s); each hedge locks in profit from the swing.",
        "Profitable when the index moves more than the implied volatility predicts; time decay is the cost.",
    ]
    if fut is None:
        notes.append("⚠ Index futures contract could not be resolved — hedging will be unavailable.")
    return {"legs": legs, "notes": notes, "extra": {
        "hedge_band_lots": band,
        "future": {"symbol": fut.symbol, "expiry": fut.expiry.isoformat(), "ltp": fut.ltp, "lot_size": fut.lot_size} if fut else None,
    }}


CATALOG: list[dict] = [
    {
        "id": "iron_fly", "name": "Iron Fly / Iron Condor", "rank": "Best", "view": "Sell volatility", "risk": "Defined",
        "tagline": "Sell premium like your ATM straddle, but with protective wings so a big move can't wipe you out.",
        "how": ["Sell ATM (fly) or slightly OTM (condor) call + put", "Buy further-OTM call + put as wings",
                "Keep the credit if the index stays inside the range"],
        "when": "IV is higher than realized volatility and no big event is due before expiry.",
        "avoid": "Before RBI/Fed/Budget/major results or when IV is cheap.",
        "params": [_LOTS,
                   {"key": "variant", "label": "Variant", "type": "select", "default": "iron_fly",
                    "options": [{"value": "iron_fly", "label": "Iron Fly (sell ATM)"}, {"value": "iron_condor", "label": "Iron Condor (sell OTM)"}],
                    "help": "Fly collects more premium; condor has a wider profit zone."},
                   {"key": "wing_sigma", "label": "Wing distance (σ)", "type": "number", "default": 1.5, "min": 0.5, "max": 4, "step": 0.25,
                    "help": "How far the protective wings are, in expected moves. Closer = smaller max loss, less credit."},
                   {"key": "short_sigma", "label": "Condor short distance (σ)", "type": "number", "default": 0.5, "min": 0.1, "max": 2, "step": 0.1,
                    "help": "Iron Condor only: how far OTM the sold options are.", "show_if": {"variant": "iron_condor"}}],
        "build": build_iron,
    },
    {
        "id": "event_straddle", "name": "Event Long Straddle", "rank": "Better", "view": "Buy volatility", "risk": "Defined",
        "tagline": "Buy the ATM straddle before a big scheduled event when the market underprices the likely move.",
        "how": ["Buy ATM call + ATM put", "Profit from a large move in either direction", "Exit shortly after the event (IV crush)"],
        "when": "A high-impact event (RBI, Fed, Budget, heavyweight results) is due and IV is not already inflated.",
        "avoid": "No catalyst before expiry, or IV already very high.",
        "params": [_LOTS,
                   {"key": "strike_offset", "label": "Strike offset (strikes from ATM)", "type": "int", "default": 0, "min": -5, "max": 5,
                    "help": "0 = ATM. Positive shifts both legs up, negative down."}],
        "build": build_event_straddle,
    },
    {
        "id": "calendar", "name": "Calendar Spread", "rank": "Better", "view": "Term structure", "risk": "Defined (estimated)",
        "tagline": "Sell this week's ATM option and buy next week's at the same strike to harvest fast near-term decay.",
        "how": ["Sell near-expiry ATM option", "Buy next-expiry ATM option (same strike)", "Profit if the index stays near the strike"],
        "when": "Near-expiry IV is higher than next-expiry IV (inverted term structure).",
        "avoid": "Large expected moves or when next-week IV is much higher.",
        "params": [_LOTS,
                   {"key": "option_type", "label": "Option type", "type": "select", "default": "CE",
                    "options": [{"value": "CE", "label": "Call calendar"}, {"value": "PE", "label": "Put calendar"},
                                {"value": "BOTH", "label": "Double calendar (call + put)"}],
                    "help": "Double calendar has a wider profit zone at twice the cost."}],
        "build": build_calendar,
    },
    {
        "id": "put_backspread", "name": "Put Backspread", "rank": "Good", "view": "Buy volatility (downside)", "risk": "Defined",
        "tagline": "Crash insurance that can cost little or nothing: sell 1 ATM put, buy 2+ cheaper OTM puts.",
        "how": ["Sell 1 ATM put", "Buy 2 (or 3) OTM puts", "Big profits in a sharp fall; small, known loss otherwise"],
        "when": "IV is cheap and you want protection for a short-premium book.",
        "avoid": "Expecting a slow grind lower to the long strike.",
        "params": [_LOTS,
                   {"key": "buy_multiplier", "label": "Puts bought per put sold", "type": "int", "default": 2, "min": 2, "max": 3,
                    "help": "2 = classic 1×2 backspread."},
                   {"key": "long_sigma", "label": "Long put distance (σ)", "type": "number", "default": 1.0, "min": 0.25, "max": 3, "step": 0.25,
                    "help": "How far below ATM the bought puts are, in expected moves."}],
        "build": build_put_backspread,
    },
    {
        "id": "skew", "name": "Skew Trades", "rank": "Good", "view": "Exploit expensive puts", "risk": "Depends on variant",
        "tagline": "NIFTY puts usually carry higher IV than calls. When that skew is steep, sell the expensive side.",
        "how": ["Put spread: buy ATM put, sell the high-IV OTM put (defined risk)",
                "Risk reversal: sell the high-IV OTM put, buy the cheap OTM call (large downside risk)"],
        "when": "Put-wing IV is several vol points above call-wing IV.",
        "avoid": "Flat or reversed skew; risk reversal around crash-risk events.",
        "params": [_LOTS,
                   {"key": "variant", "label": "Variant", "type": "select", "default": "put_spread",
                    "options": [{"value": "put_spread", "label": "Put spread (defined risk)"},
                                {"value": "risk_reversal", "label": "Risk reversal (large downside risk)"}]},
                   {"key": "distance_sigma", "label": "OTM distance (σ)", "type": "number", "default": 1.0, "min": 0.25, "max": 3, "step": 0.25,
                    "help": "Distance of the OTM option(s) from ATM, in expected moves."}],
        "build": build_skew,
    },
    {
        "id": "gamma_scalp", "name": "Gamma Scalping", "rank": "Good (advanced)", "view": "Buy volatility + hedge", "risk": "Defined (premium)",
        "tagline": "Buy the ATM straddle and repeatedly hedge delta with futures, locking in profit from every swing.",
        "how": ["Buy ATM call + put", "When delta drifts past the band, trade futures back to neutral",
                "Each hedge banks a profit; theta is the daily cost"],
        "when": "IV is below realized volatility (options are cheap vs actual movement).",
        "avoid": "Quiet, range-bound markets or when IV is rich.",
        "params": [_LOTS,
                   {"key": "hedge_band_lots", "label": "Hedge band (lots of delta)", "type": "number", "default": 0.5, "min": 0.25, "max": 3, "step": 0.25,
                    "help": "Hedge with futures once net delta exceeds this many lots."}],
        "build": build_gamma_scalp,
    },
]

BUILDERS: dict[str, Callable[[MarketContext, dict], dict]] = {s["id"]: s["build"] for s in CATALOG}


def public_catalog() -> list[dict]:
    return [{k: v for k, v in s.items() if k != "build"} for s in CATALOG]
