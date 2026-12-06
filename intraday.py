"""Intraday chart and trade plan for each pick.

Data: Upstox v3 minute candles (read-only: historical + today's intraday endpoint) when a token is
set, otherwise Yahoo Finance (.NS, 5 or 15 minute bars, may be delayed). Daily candles for ATR and
the previous day's levels come from the same sources.

Trade plan (opening-range breakout, checked against VWAP):
  - Opening range (OR): high and low of the first OR_MINUTES after 09:15 IST.
  - Long  (upside bias):   entry above the OR high, stop at the OR low or 0.5 x ATR below entry,
                           whichever is tighter. Targets at 1R and 2R.
  - Short (downside bias): the mirror image below the OR low.
  - "Either side" and other biases get both plans.
  - Half the position is booked at target 1 and the stop on the rest moves to entry.
    Anything still open is closed at 15:15. Results are in R (multiples of the risk per share).
  - The status replays today's candles against those levels: waiting, triggered, target hit,
    stopped out, closed at 15:15, or not triggered. A candle that touches both the stop and a
    target counts as a stop (conservative).

This is a rule-based screening aid, not advice. It places no orders.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import pandas as pd
import requests

UPSTOX_BASE = "https://api.upstox.com"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
OPEN = dt.time(9, 15)
CLOSE = dt.time(15, 30)
EXIT = dt.time(15, 15)
OR_MINUTES = 15
ATR_STOP = 0.5          # max stop distance, in daily ATRs
MIN_RISK_PCT = 0.2      # min stop distance, % of entry (avoids a zero-width stop on a tiny range)


# ---------------- data ----------------

def _upstox_candles(token: str, key: str, path: str) -> pd.DataFrame:
    url = f"{UPSTOX_BASE}/v3/historical-candle/{path}"
    r = requests.get(url, headers={"Authorization": f"Bearer {token}", "Accept": "application/json"}, timeout=20)
    r.raise_for_status()
    candles = (r.json().get("data") or {}).get("candles") or []
    if not candles:
        return pd.DataFrame()
    df = pd.DataFrame([c[:6] for c in candles], columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.tz_convert(IST).dt.tz_localize(None)
    return df.set_index("ts").sort_index().astype(float)


def load_upstox_intraday(token: str, key: str, minutes: int, days: int = 7) -> pd.DataFrame:
    q = requests.utils.quote(key, safe="")
    today = dt.datetime.now(IST).date()
    frames = []
    try:  # earlier sessions (v3 historical, minute bars)
        frames.append(_upstox_candles(token, key, f"{q}/minutes/{minutes}/{today.isoformat()}/"
                                                  f"{(today - dt.timedelta(days=days)).isoformat()}"))
    except requests.RequestException:
        pass
    frames.append(_upstox_candles(token, key, f"intraday/{q}/minutes/{minutes}"))  # today so far
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames)
    return df[~df.index.duplicated(keep="last")].sort_index()


def load_yahoo_intraday(symbols: list[str], minutes: int, days: int = 5) -> dict[str, pd.DataFrame]:
    """One Yahoo request for all symbols. Returns {symbol: candles indexed by IST time}."""
    import yfinance as yf
    tickers = [f"{s}.NS" for s in symbols]
    raw = yf.download(tickers, period=f"{days}d", interval=f"{minutes}m", group_by="ticker",
                      auto_adjust=False, progress=False, threads=True)
    out = {}
    for s, t in zip(symbols, tickers):
        try:
            df = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
        except KeyError:
            continue
        df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna(
            subset=["open", "high", "low", "close"])
        if df.empty:
            continue
        idx = pd.to_datetime(df.index)
        idx = idx.tz_localize("UTC") if idx.tz is None else idx
        df.index = idx.tz_convert(IST).tz_localize(None)
        out[s] = df.astype(float).sort_index()
    return out


# ---------------- levels ----------------

def vwap(day: pd.DataFrame) -> pd.Series:
    tp = (day["high"] + day["low"] + day["close"]) / 3
    vol = day["volume"].fillna(0)
    if vol.sum() <= 0:  # no volume (e.g. some Yahoo bars): fall back to the running mean price
        return tp.expanding().mean()
    return (tp * vol).cumsum() / vol.cumsum().replace(0, pd.NA)


def atr(daily: pd.DataFrame, n: int = 14) -> float | None:
    if daily is None or len(daily) < 2:
        return None
    pc = daily["close"].shift()
    tr = pd.concat([daily["high"] - daily["low"], (daily["high"] - pc).abs(), (daily["low"] - pc).abs()],
                   axis=1).max(axis=1).dropna()
    return float(tr.tail(n).mean()) if not tr.empty else None


@dataclass
class Plan:
    side: str                     # "Long" or "Short"
    entry: float | None = None
    stop: float | None = None
    t1: float | None = None
    t2: float | None = None
    status: str = "Waiting for the opening range"
    tone: str = "gray"            # Streamlit colour for the status
    entry_time: pd.Timestamp | None = None
    exit_time: pd.Timestamp | None = None
    exit_price: float | None = None
    r_multiple: float | None = None   # realised (closed) or open, in R
    vwap_ok: bool | None = None       # was price on the right side of VWAP at the trigger?
    notes: list[str] = field(default_factory=list)


@dataclass
class Setup:
    symbol: str
    session: dt.date | None = None
    day: pd.DataFrame = field(default_factory=pd.DataFrame)   # session candles + vwap column
    or_high: float | None = None
    or_low: float | None = None
    or_done: bool = False
    pdh: float | None = None
    pdl: float | None = None
    pdc: float | None = None
    atr: float | None = None
    last: float | None = None
    plans: list[Plan] = field(default_factory=list)
    source: str = ""
    error: str | None = None


def sides_for(bias: str) -> list[str]:
    b = (bias or "").lower()
    if "upside" in b:
        return ["Long"]
    if "downside" in b:
        return ["Short"]
    return ["Long", "Short"]


def _plan_levels(side: str, or_high: float, or_low: float, a: float | None) -> Plan:
    long = side == "Long"
    entry = or_high if long else or_low
    risk = or_high - or_low
    if a:
        risk = min(risk, ATR_STOP * a)
    risk = max(risk, entry * MIN_RISK_PCT / 100)
    d = 1 if long else -1
    return Plan(side, entry=entry, stop=entry - d * risk, t1=entry + d * risk, t2=entry + 2 * d * risk)


def _replay(p: Plan, after: pd.DataFrame, session_over: bool) -> None:
    """Walk the candles after the opening range and set the plan's status."""
    long = p.side == "Long"
    d = 1 if long else -1
    risk = abs(p.entry - p.stop)
    stop, hit1 = p.stop, False
    for ts, c in after.iterrows():
        if p.entry_time is None:
            if ts.time() >= EXIT:
                break
            if (c.high >= p.entry) if long else (c.low <= p.entry):
                p.entry_time = ts
                p.vwap_ok = bool((c.close > c.vwap) if long else (c.close < c.vwap)) if pd.notna(c.vwap) else None
            continue
        if ts.time() >= EXIT:  # square off at the 15:15 bar's open
            p.exit_time, p.exit_price = ts, float(c.open)
            break
        if (c.low <= stop) if long else (c.high >= stop):
            p.exit_time, p.exit_price = ts, stop
            break
        if not hit1 and ((c.high >= p.t1) if long else (c.low <= p.t1)):
            hit1, stop = True, p.entry  # stop to break-even
        if hit1 and ((c.high >= p.t2) if long else (c.low <= p.t2)):
            p.exit_time, p.exit_price = ts, p.t2
            break

    last = float(after["close"].iloc[-1]) if not after.empty else None
    if p.entry_time is None:
        over = session_over or (not after.empty and after.index[-1].time() >= EXIT)
        p.status, p.tone = ("Not triggered", "gray") if over else ("Waiting for entry", "blue")
        return
    if p.exit_time is None and session_over and last is not None:
        p.exit_time, p.exit_price = after.index[-1], last
    def r_of(px):  # half booked at target 1 once it is hit, the rest exits at px
        r = d * (px - p.entry) / risk
        return round(0.5 * 1 + 0.5 * r if hit1 else r, 2) + 0.0
    if p.exit_time is not None:
        p.r_multiple = r_of(p.exit_price)
        if p.exit_price == p.t2:
            p.status, p.tone = "Target 2 hit", "green"
        elif hit1 and p.exit_price == p.entry:
            p.status, p.tone = "Target 1 hit, rest out at entry", "green"
        elif p.exit_price == p.stop:
            p.status, p.tone = "Stopped out", "red"
        else:
            p.status = "Closed at 15:15" + (" after target 1" if hit1 else "")
            p.tone = "green" if p.r_multiple > 0 else "red"
    else:
        p.r_multiple = r_of(last) if last is not None else None
        p.status = "In trade, target 1 hit (stop at entry)" if hit1 else "In trade"
        p.tone = "orange"


def build_setup(symbol: str, bias: str, candles: pd.DataFrame, daily: pd.DataFrame | None,
                now: dt.datetime | None = None, source: str = "") -> Setup:
    s = Setup(symbol, source=source)
    if candles is None or candles.empty:
        s.error = "No intraday candles."
        return s
    now = now or dt.datetime.now(IST).replace(tzinfo=None)
    candles = candles[(candles.index.time >= OPEN) & (candles.index.time < CLOSE)]
    if candles.empty:
        s.error = "No candles inside market hours."
        return s
    s.session = candles.index[-1].date()
    day = candles[candles.index.date == s.session].copy()
    day["vwap"] = vwap(day)
    s.day, s.last = day, float(day["close"].iloc[-1])

    # previous day's levels and ATR: daily candles before the session, else earlier intraday days
    prior = None
    if daily is not None and not daily.empty:
        prior = daily[pd.to_datetime(daily.index).date < s.session]
    if prior is None or prior.empty:
        earlier = candles[candles.index.date < s.session]
        if not earlier.empty:
            prior = earlier.groupby(earlier.index.date).agg(
                {"open": "first", "high": "max", "low": "min", "close": "last"})
    if prior is not None and not prior.empty:
        s.pdh, s.pdl, s.pdc = (float(prior[k].iloc[-1]) for k in ("high", "low", "close"))
        s.atr = atr(prior)

    or_end = (dt.datetime.combine(s.session, OPEN) + dt.timedelta(minutes=OR_MINUTES)).time()
    rng = day[day.index.time < or_end]
    after = day[day.index.time >= or_end]
    session_over = s.session < now.date() or now.time() >= CLOSE
    s.or_done = not after.empty or session_over
    if not rng.empty:
        s.or_high, s.or_low = float(rng["high"].max()), float(rng["low"].min())

    for side in sides_for(bias):
        if not s.or_done or s.or_high is None:
            p = Plan(side)
            if s.pdh is not None:
                p.notes.append(f"Opening range forms at {or_end:%H:%M}. Until then watch the previous day's "
                               f"{'high' if side == 'Long' else 'low'} "
                               f"{s.pdh if side == 'Long' else s.pdl:,.2f}.")
            s.plans.append(p)
            continue
        p = _plan_levels(side, s.or_high, s.or_low, s.atr)
        _replay(p, after, session_over)
        if side == "Long" and s.pdh and p.entry < s.pdh < p.t1:
            p.notes.append(f"Previous day high {s.pdh:,.2f} sits before target 1: expect resistance there.")
        if side == "Short" and s.pdl and p.t1 < s.pdl < p.entry:
            p.notes.append(f"Previous day low {s.pdl:,.2f} sits before target 1: expect support there.")
        if p.vwap_ok is False:
            p.notes.append("At the trigger, price closed on the wrong side of VWAP: a weaker signal.")
        s.plans.append(p)
    return s


# ---------------- chart ----------------

def chart(s: Setup, height: int = 380):
    import plotly.graph_objects as go
    day = s.day
    fig = go.Figure(go.Candlestick(x=day.index, open=day["open"], high=day["high"], low=day["low"],
                                   close=day["close"], name="Price", increasing_line_color="#2e9e5b",
                                   decreasing_line_color="#d1453b"))
    fig.add_trace(go.Scatter(x=day.index, y=day["vwap"], name="VWAP", mode="lines",
                             line=dict(color="#7b61ff", width=1.6)))
    x0 = dt.datetime.combine(s.session, OPEN)
    x1 = x0 + dt.timedelta(minutes=OR_MINUTES)
    if s.or_high is not None:
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=s.or_low, y1=s.or_high, fillcolor="rgba(255,193,7,0.18)",
                      line_width=0, layer="below")
        for y, lbl in ((s.or_high, "OR high"), (s.or_low, "OR low")):
            fig.add_hline(y=y, line=dict(color="#e0a800", width=1), annotation_text=lbl,
                          annotation_position="top left", annotation_font_size=10)
    for y, lbl in ((s.pdh, "Prev high"), (s.pdl, "Prev low"), (s.pdc, "Prev close")):
        if y is not None:
            fig.add_hline(y=y, line=dict(color="#888", width=1, dash="dot"), annotation_text=lbl,
                          annotation_position="bottom right", annotation_font_size=10)
    primary = next((p for p in s.plans if p.entry_time is not None), None) or (
        s.plans[0] if len(s.plans) == 1 else None)
    if primary and primary.entry is not None:
        for y, lbl, col in ((primary.stop, "Stop", "#d1453b"), (primary.t1, "T1", "#2e9e5b"),
                            (primary.t2, "T2", "#2e9e5b")):
            fig.add_hline(y=y, line=dict(color=col, width=1, dash="dash"), annotation_text=lbl,
                          annotation_position="top right", annotation_font_size=10)
    for p in s.plans:
        if p.entry_time is not None:
            fig.add_trace(go.Scatter(x=[p.entry_time], y=[p.entry], mode="markers", name=f"{p.side} entry",
                                     marker=dict(symbol="triangle-up" if p.side == "Long" else "triangle-down",
                                                 size=12, color="#2e9e5b" if p.side == "Long" else "#d1453b")))
        if p.exit_time is not None:
            fig.add_trace(go.Scatter(x=[p.exit_time], y=[p.exit_price], mode="markers", name=f"{p.side} exit",
                                     marker=dict(symbol="x", size=10, color="#444")))
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), xaxis_rangeslider_visible=False,
                      showlegend=False, xaxis=dict(range=[x0, dt.datetime.combine(s.session, CLOSE)]))
    return fig
