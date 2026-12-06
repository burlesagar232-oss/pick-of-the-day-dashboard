"""Indian futures & options (NSE F&O) helpers for the dashboard. Read-only, simulation only.

Contracts: Upstox's public instrument file (no login needed) gives every live NSE F&O contract with
its real expiry, strike and lot size. If that download fails, fo_mktlots.csv (NSE lot sizes) is used
for the list of underlyings, with monthly expiries estimated as the last Tuesday of the month.

Prices:
- With an Upstox token: live LTP for contracts and the option chain (GET /v2/option/chain), read-only.
- Without a token: ESTIMATES. Spot and 20-day realised volatility come from Yahoo Finance; futures use
  fair value spot x e^(rT) and options use Black-Scholes. These are not traded prices.

Nothing here places, modifies or cancels orders with any broker.
"""

from __future__ import annotations

import gzip
import json
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from backtest import bs_price

MASTER_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
LOTS_CSV = Path(__file__).with_name("fo_mktlots.csv")
IST = timezone(timedelta(hours=5, minutes=30))
RATE = 0.065          # risk-free rate used for fair values (approx. Indian T-bill yield)
MARGIN_PCT = 0.18     # rough SPAN + exposure margin as a share of contract value (estimate only)
INDEX_YF = {"NIFTY": "^NSEI", "BANKNIFTY": "^NSEBANK", "FINNIFTY": "NIFTY_FIN_SERVICE.NS",
            "MIDCPNIFTY": "NIFTY_MID_SELECT.NS", "NIFTYNXT50": "^NSMIDCP"}


# ---------------- contracts ----------------

def _last_tuesday(y: int, m: int) -> date:
    d = (date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1))
    return d - timedelta(days=(d.weekday() - 1) % 7)


def load_contracts() -> tuple[pd.DataFrame, str]:
    """All NSE F&O contracts. Returns (frame, source note)."""
    try:
        r = requests.get(MASTER_URL, timeout=90)
        r.raise_for_status()
        rows = [h for h in json.loads(gzip.decompress(r.content)) if h.get("segment") == "NSE_FO"]
        df = pd.DataFrame(rows)
        df = pd.DataFrame({
            "key": df["instrument_key"], "trading_symbol": df["trading_symbol"],
            "underlying": df["underlying_symbol"], "name": df["name"], "kind": df["instrument_type"],
            "expiry": pd.to_datetime(df["expiry"], unit="ms", utc=True).dt.tz_convert(IST).dt.date,
            "strike": df["strike_price"].astype(float), "lot": df["lot_size"].astype(int),
            "underlying_key": df["underlying_key"], "underlying_type": df["underlying_type"],
        })
        return df[df["expiry"] >= date.today()], "Upstox public instrument file"
    except Exception as e:  # offline fallback: futures only, estimated expiries
        lots = pd.read_csv(LOTS_CSV, skipinitialspace=True)
        lots.columns = [c.strip() for c in lots.columns]
        lots = lots.apply(lambda c: c.str.strip() if c.dtype == object else c)
        mcols = [c for c in lots.columns if c not in ("UNDERLYING", "SYMBOL")][:3]
        rows = []
        for _, r in lots.iterrows():
            for mc in mcols:
                lot = pd.to_numeric(r[mc], errors="coerce")
                if pd.isna(lot):
                    continue
                dt = datetime.strptime(mc, "%b-%y")
                sym = r["SYMBOL"]
                rows.append({"key": None, "trading_symbol": None, "underlying": sym, "name": r["UNDERLYING"],
                             "kind": "FUT", "expiry": _last_tuesday(dt.year, dt.month), "strike": 0.0,
                             "lot": int(lot), "underlying_key": None,
                             "underlying_type": "INDEX" if sym in INDEX_YF else "EQUITY"})
        df = pd.DataFrame(rows)
        return df[df["expiry"] >= date.today()], f"fo_mktlots.csv (instrument file unavailable: {e})"


def underlyings(contracts: pd.DataFrame) -> pd.DataFrame:
    fut = contracts[contracts["kind"] == "FUT"].sort_values("expiry")
    first = fut.groupby("underlying").first().reset_index()
    n_opt = contracts[contracts["kind"] != "FUT"].groupby("underlying")["expiry"].nunique()
    out = first[["underlying", "name", "underlying_type", "lot", "expiry", "key", "underlying_key"]].rename(
        columns={"expiry": "near_expiry", "key": "near_fut_key", "lot": "lot_size", "underlying_type": "type"})
    out["option_expiries"] = out["underlying"].map(n_opt).fillna(0).astype(int)
    return out.sort_values(["type", "underlying"], ascending=[False, True]).reset_index(drop=True)


def label(u: str, kind: str, expiry: date, strike: float | None = None) -> str:
    e = expiry.strftime("%d%b%y").upper()
    return f"{u} {e} FUT" if kind == "FUT" else f"{u} {e} {strike:g} {kind}"


def strike_step(spot: float, is_index: bool) -> float:
    if is_index:
        return 100.0 if spot > 40000 else 50.0 if spot > 10000 else 25.0
    for lim, step in ((100, 1), (250, 2.5), (500, 5), (1000, 10), (2500, 20), (5000, 50), (10000, 100)):
        if spot <= lim:
            return float(step)
    return 250.0


# ---------------- estimates (no token) ----------------

def yf_symbol(u: str) -> str:
    return INDEX_YF.get(u, f"{u}.NS")


def spot_vol(u: str) -> tuple[float | None, float, str | None]:
    """Last close, 20-day annualised realised volatility, as-of date (Yahoo Finance)."""
    import yfinance as yf
    h = yf.Ticker(yf_symbol(u)).history(period="3mo")["Close"].dropna()
    if h.empty:
        return None, 0.25, None
    vol = float(h.pct_change().rolling(20).std().iloc[-1] * math.sqrt(252)) if len(h) > 21 else 0.25
    if not vol or math.isnan(vol):
        vol = 0.25
    return float(h.iloc[-1]), vol, str(h.index[-1].date())


def spot_on(u: str, d: date) -> float | None:
    """Closing price of the underlying on (or just before) date d, for expiry settlement."""
    import yfinance as yf
    h = yf.Ticker(yf_symbol(u)).history(start=d - timedelta(days=7), end=d + timedelta(days=1))["Close"].dropna()
    return float(h.iloc[-1]) if not h.empty else None


def years_to(expiry: date) -> float:
    close = datetime(expiry.year, expiry.month, expiry.day, 15, 30, tzinfo=IST)
    return max((close - datetime.now(IST)).total_seconds() / (365 * 86400), 0.0)


def est_price(kind: str, spot: float, strike: float, expiry: date, vol: float) -> float:
    T = years_to(expiry)
    if kind == "FUT":
        return spot * math.exp(RATE * T)
    return bs_price(spot, strike, T, vol, call=kind == "CE")


def bs_delta(kind: str, spot: float, strike: float, expiry: date, vol: float) -> float:
    T = years_to(expiry)
    if T <= 0 or vol <= 0:
        return float((spot > strike) if kind == "CE" else -(spot < strike))
    d1 = (math.log(spot / strike) + 0.5 * vol ** 2 * T) / (vol * math.sqrt(T))
    nd1 = 0.5 * (1 + math.erf(d1 / math.sqrt(2)))
    return nd1 if kind == "CE" else nd1 - 1


def intrinsic(kind: str, spot: float, strike: float) -> float:
    if kind == "FUT":
        return spot
    return max(0.0, spot - strike) if kind == "CE" else max(0.0, strike - spot)


def estimated_chain(contracts: pd.DataFrame, u: str, expiry: date, spot: float, vol: float,
                    width: int = 12) -> pd.DataFrame:
    strikes = sorted(contracts[(contracts["underlying"] == u) & (contracts["expiry"] == expiry)
                               & (contracts["kind"] != "FUT")]["strike"].unique())
    if not strikes:
        step = strike_step(spot, u in INDEX_YF)
        atm = round(spot / step) * step
        strikes = [atm + i * step for i in range(-width, width + 1)]
    i = int(np.argmin([abs(k - spot) for k in strikes]))
    strikes = strikes[max(0, i - width): i + width + 1]
    rows = [{"CE delta": round(bs_delta("CE", spot, k, expiry, vol), 2),
             "CE est.": round(est_price("CE", spot, k, expiry, vol), 2), "strike": k,
             "PE est.": round(est_price("PE", spot, k, expiry, vol), 2),
             "PE delta": round(bs_delta("PE", spot, k, expiry, vol), 2)} for k in strikes]
    return pd.DataFrame(rows)


# ---------------- Upstox live (read-only) ----------------

def upstox_chain(token: str, underlying_key: str, expiry: date) -> pd.DataFrame:
    import live_data as ld
    body = ld.Upstox(token)._get("/v2/option/chain",
                                 {"instrument_key": underlying_key, "expiry_date": expiry.isoformat()})
    rows = []
    for r in body.get("data") or []:
        c, p = r.get("call_options") or {}, r.get("put_options") or {}
        cm, pm = c.get("market_data") or {}, p.get("market_data") or {}
        cg, pg = c.get("option_greeks") or {}, p.get("option_greeks") or {}
        rows.append({"CE OI": cm.get("oi"), "CE chg OI": (cm.get("oi") or 0) - (cm.get("prev_oi") or 0),
                     "CE IV": cg.get("iv"), "CE delta": cg.get("delta"), "CE LTP": cm.get("ltp"),
                     "strike": r.get("strike_price"),
                     "PE LTP": pm.get("ltp"), "PE delta": pg.get("delta"), "PE IV": pg.get("iv"),
                     "PE chg OI": (pm.get("oi") or 0) - (pm.get("prev_oi") or 0), "PE OI": pm.get("oi"),
                     "spot": r.get("underlying_spot_price"), "pcr": r.get("pcr"),
                     "CE key": c.get("instrument_key"), "PE key": p.get("instrument_key")})
    return pd.DataFrame(rows).sort_values("strike").reset_index(drop=True) if rows else pd.DataFrame()


def pcr_and_max_pain(chain: pd.DataFrame) -> tuple[float | None, float | None]:
    if chain.empty or "CE OI" not in chain:
        return None, None
    ce, pe = chain["CE OI"].fillna(0), chain["PE OI"].fillna(0)
    pcr = float(pe.sum() / ce.sum()) if ce.sum() else None
    ks = chain["strike"].to_numpy()
    pain = [float((np.maximum(0, s - ks) * ce).sum() + (np.maximum(0, ks - s) * pe).sum()) for s in ks]
    return pcr, float(ks[int(np.argmin(pain))])


def live_ltp(token: str, keys: list[str]) -> dict[str, dict]:
    import live_data as ld
    return ld.Upstox(token).ltp(keys)


def margin_estimate(kind: str, side: str, qty: int, spot: float, premium: float) -> float:
    """Rough funds blocked. Option buy = premium paid; futures or option writing ~ MARGIN_PCT of value."""
    if kind != "FUT" and side == "BUY":
        return premium * qty
    return MARGIN_PCT * spot * qty
