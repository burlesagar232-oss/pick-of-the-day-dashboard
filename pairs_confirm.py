"""Pairs check for a pick's bias, using only what is known before the 09:15 open of its session.

Two signals, the same ideas as the dashboard's Pairs tab (Market & news > Pairs):

  US-listed pairs   the pick's US ADR / US peers (us_pairs.US_PAIRS). For each partner with a lead correlation
                    of at least us_pairs.MIN_LEAD over the 250 sessions BEFORE the pick's day, implied move =
                    beta x the return of the last US session that closed before the Indian session.
                    The average implied move counts when it is at least US_MIN %.
  NSE pairs         the pick's closest NSE pairs: stocks in the same Sector movers list (sectors.json) whose daily
                    returns had a 1-year correlation of at least NSE_MIN_CORR with it (top 3), measured before the
                    day. Catch-up gap = the pairs' average move on the previous session minus the pick's own move.
                    Pairs that rose more than the pick point up for the pick (it tends to catch up), and the
                    reverse. Counts when the gap is at least NSE_GAP %.

Each signal scores +1 (agrees with the bias), -1 (against) or 0 (too small, or no pair).
Pairs check: "Confirms" when the total is above 0, "Against" below 0, "Neutral" at 0, "No pair data" with
no usable pair. Educational only.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

import us_pairs as usp

HERE = Path(__file__).resolve().parent
US_MIN = 0.2          # % implied move needed to count
NSE_MIN_CORR = 0.6    # same floor as the Pairs tab
NSE_TOP = 3
NSE_GAP = 0.5         # % catch-up gap needed to count
LOOKBACK = 250


def _sector_peers() -> dict[str, set[str]]:
    p = HERE / "sectors.json"
    if not p.exists():
        return {}
    secs = json.loads(p.read_text(encoding="utf-8")).get("sectors", {})
    peers: dict[str, set[str]] = {}
    for info in secs.values():
        syms = [s["symbol"] for s in info.get("stocks", [])]
        for s in syms:
            peers.setdefault(s, set()).update(x for x in syms if x != s)
    return peers


def _closes(symbols: list[str], suffix: str) -> pd.DataFrame:
    import yfinance as yf
    if not symbols:
        return pd.DataFrame()
    tick = [f"{s}{suffix}" for s in symbols]
    raw = yf.download(tick, period="2y", interval="1d", auto_adjust=False, progress=False, threads=True,
                      group_by="ticker")
    out = {}
    for s, t in zip(symbols, tick):
        try:
            sub = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
            c = sub["Close"].astype(float).dropna()
            if not c.empty:
                c.index = pd.to_datetime(c.index).tz_localize(None).normalize()
                out[s] = c
        except Exception:
            continue
    return pd.DataFrame(out)


def _us_signal(sym: str, day: pd.Timestamp, nse_c: pd.Series, us_close: pd.DataFrame) -> tuple[float | None, str]:
    parts, used = [], []
    ret = (nse_c.pct_change() * 100).dropna()
    hist = ret[ret.index < day].tail(LOOKBACK)
    for t, _rel, _why in usp.US_PAIRS.get(sym, []):
        if t not in us_close:
            continue
        u = us_close[t].dropna()
        ur = (u.pct_change() * 100).dropna()
        prev = usp._prev_us(u, hist.index)
        df = pd.DataFrame({"r": hist, "u": prev}).dropna()
        if len(df) < 60:
            continue
        lead = df["r"].corr(df["u"])
        if not (lead >= usp.MIN_LEAD):
            continue
        beta = df["r"].cov(df["u"]) / df["u"].var()
        before = ur[ur.index < day]
        if before.empty:
            continue
        parts.append(beta * float(before.iloc[-1]))
        used.append(f"{t} {before.iloc[-1]:+.1f}% (lead {lead:.2f})")
    if not parts:
        return None, ""
    return float(np.mean(parts)), ", ".join(used)


def _nse_signal(sym: str, day: pd.Timestamp, nse: pd.DataFrame, peers: set[str]) -> tuple[float | None, str]:
    if sym not in nse:
        return None, ""
    rets = nse.pct_change() * 100
    before = rets[rets.index < day]
    if len(before) < 60:
        return None, ""
    hist = before.tail(LOOKBACK)
    cands = [p for p in peers if p in hist]
    if not cands:
        return None, ""
    corr = hist[cands].corrwith(hist[sym]).dropna()
    top = corr[corr >= NSE_MIN_CORR].sort_values(ascending=False).head(NSE_TOP)
    if top.empty:
        return None, ""
    last = before.iloc[-1]
    if pd.isna(last[sym]):
        return None, ""
    peer_mv = last[top.index].mean()
    gap = float(peer_mv - last[sym])
    return gap, ", ".join(f"{p} {last[p]:+.1f}%" for p in top.index) + f" vs {sym} {last[sym]:+.1f}%"


def signals(recs: list[dict]) -> dict[tuple[str, str], dict]:
    """{(date iso, symbol): {"US pairs implied %", "US pairs", "NSE pairs gap %", "NSE pairs", "Pairs check"}}"""
    if not recs:
        return {}
    peers = _sector_peers()
    syms = sorted({r["symbol"] for r in recs})
    nse_syms = sorted(set(syms) | {p for s in syms for p in peers.get(s, ())})
    us_syms = sorted({t for s in syms for t, *_ in usp.US_PAIRS.get(s, [])})
    nse = _closes(nse_syms, ".NS")
    us = _closes(us_syms, "")
    out = {}
    for r in recs:
        sym, day = r["symbol"], pd.Timestamp(r["date"])
        bias = (r.get("bias") or "").lower()
        d = 1 if "upside" in bias else -1 if "downside" in bias else 0
        usv, usw = _us_signal(sym, day, nse[sym], us) if sym in nse and not us.empty else (None, "")
        nsv, nsw = _nse_signal(sym, day, nse, peers.get(sym, set()))
        s_us = 0 if usv is None or abs(usv) < US_MIN else int(np.sign(usv)) * d
        s_ns = 0 if nsv is None or abs(nsv) < NSE_GAP else int(np.sign(nsv)) * d
        if usv is None and nsv is None:
            check = "No pair data"
        elif not d:
            check = "No bias"
        else:
            tot = s_us + s_ns
            check = "Confirms" if tot > 0 else "Against" if tot < 0 else "Neutral"
        out[(r["date"], sym)] = {
            "US pairs implied %": None if usv is None else round(usv, 2), "US pairs": usw,
            "NSE pairs gap %": None if nsv is None else round(nsv, 2), "NSE pairs": nsw, "Pairs check": check}
    return out
