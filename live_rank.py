"""Live re-ranking of the pick-of-the-day stocks.

Every 15 minutes the dashboard re-scores each pick (and its sector peers, as possible new candidates)
from what has changed since the research was written:

  news     tone of the last day's Moneycontrol and Investing.com headlines that name the stock
  global   US / Europe / Asia drivers that the dashboard links to the stock's sector
  price    today's % move (Upstox live when a token is set, else Yahoo Finance)
  setups   trader-strategy setups that are live on the stock (long +, short -)
  research the original research bias (upside +1, downside -1)

The sum gives a live score: above +1.5 reads as an upside bias, below -1.5 as a downside bias,
in between as neutral. It is a rules-based screen, not a forecast and not advice.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd

import news_brief as nb

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
SLOT_MIN = 15
THRESH = 1.5


def slot(now: dt.datetime | None = None) -> str:
    """The current 15-minute slot, e.g. '2026-12-07 09:15'. Rankings are frozen within a slot."""
    now = now or dt.datetime.now(IST)
    m = now.minute - now.minute % SLOT_MIN
    return now.replace(minute=m, second=0, microsecond=0).strftime("%Y-%m-%d %H:%M")


def _clip(x: float, lo: float = -3.0, hi: float = 3.0) -> float:
    return max(lo, min(hi, x))


def _research(bias: str) -> float:
    b = (bias or "").lower()
    return 1.0 if "upside" in b else -1.0 if "downside" in b else 0.0


def news_score(news: pd.DataFrame, keywords: list[str], now: dt.datetime) -> tuple[float, int, str]:
    """Recency-weighted tone of headlines naming the stock. Returns (score, hits, top headline)."""
    if news is None or news.empty or not keywords:
        return 0.0, 0, ""
    import re
    kws = [k for k in keywords if len(k) > 2]
    if not kws:
        return 0.0, 0, ""
    pat = re.compile(r"\b(?:" + "|".join(re.escape(k) for k in kws) + r")\b", re.I)
    text = news["title"].fillna("") + " " + news.get("summary", pd.Series("", index=news.index)).fillna("")
    hits = news[text.str.contains(pat)]
    if hits.empty:
        return 0.0, 0, ""
    ts = pd.to_datetime(hits.get("published"), errors="coerce", utc=True)
    score, top = 0.0, ""
    for (_, r), t in zip(hits.iterrows(), ts):
        age_h = (now - t.to_pydatetime()).total_seconds() / 3600 if pd.notna(t) else 12
        w = 1.0 if age_h <= 6 else 0.6 if age_h <= 24 else 0.3
        s = nb.tone(f"{r['title']} {r.get('summary', '') or ''}")
        score += s * w
        if s and not top:
            top = str(r["title"])
    return _clip(score, -2.5, 2.5), len(hits), top


def global_score(sym: str, regions: dict, gl_map: dict) -> tuple[float, list[str]]:
    """Sum of the linked global drivers' moves (in % points, capped)."""
    total, notes = 0.0, []
    for region, cfg in regions.items():
        for tkr, inverse, sector, names in cfg["links"]:
            r = gl_map.get(tkr)
            if r is None or sym not in names or r.chg_pct is None:
                continue
            eff = -r.chg_pct if inverse else r.chg_pct
            total += eff
            notes.append(f"{r.name} {r.chg_pct:+.1f}%")
    return _clip(total / 1.5, -2.0, 2.0), notes


def rank(picks: list[dict], news: pd.DataFrame, regions: dict, gl_map: dict, prices: dict,
         setup_rows: list[dict], now: dt.datetime | None = None, with_peers: bool = True) -> pd.DataFrame:
    """prices: {symbol: (last, chg_pct)}. setup_rows: rows from the trader-strategy scan."""
    now = now or dt.datetime.now(IST)
    setups: dict[str, float] = {}
    for r in setup_rows or []:
        if r.get("Status") in (None, "No setup"):
            continue
        side = str(r.get("Side") or "")
        setups[r["Pick"]] = setups.get(r["Pick"], 0.0) + (1.0 if side == "Long" else -1.0 if side == "Short" else 0.0)

    cands: list[tuple[dict, str, bool]] = []
    seen = set()
    for p in picks:
        sym = (p.get("nse_symbols") or [p["symbol"]])[0]
        if sym not in seen:
            seen.add(sym)
            cands.append((p, sym, True))
    if with_peers:
        for p in picks:
            for s in p.get("peer_symbols", []):
                if s not in seen:
                    seen.add(s)
                    cands.append(({"name": s, "symbol": s, "sector": p["sector"], "bias": "",
                                   "keywords": [s]}, s, False))

    rows = []
    for p, sym, is_pick in cands:
        n_s, n_hits, top = news_score(news, p.get("keywords") or [sym], now)
        g_s, g_notes = global_score(sym, regions, gl_map)
        last, chg = prices.get(sym, (None, None))
        p_s = _clip((chg or 0.0) / 1.0, -2.5, 2.5) if chg is not None else 0.0
        s_s = _clip(setups.get(sym, 0.0), -2.0, 2.0)
        r_s = _research(p.get("bias", ""))
        total = n_s + g_s + p_s + s_s + r_s
        live = "Upside" if total >= THRESH else "Downside" if total <= -THRESH else "Neutral"
        parts = sorted([("news", n_s), ("global cues", g_s), ("price move", p_s), ("trader setups", s_s),
                        ("research", r_s)], key=lambda x: -abs(x[1]))
        why = ", ".join(f"{k} {'+' if v > 0 else '-'}" for k, v in parts if abs(v) >= 0.3)[:80] or "no strong signal"
        research = p.get("bias") or "-"
        changed = is_pick and ((live == "Upside" and r_s < 0) or (live == "Downside" and r_s > 0))
        rows.append({"Stock": sym, "Pick": "★" if is_pick else "peer", "Sector": p.get("sector", ""),
                     "Research bias": research, "Live bias": live, "Score": round(total, 2),
                     "News": round(n_s, 2), "Headlines": n_hits, "Global": round(g_s, 2),
                     "Price %": round(chg, 2) if chg is not None else None, "Setups": s_s,
                     "Drivers": why, "Bias flipped": changed, "Top headline": top,
                     "Global drivers": ", ".join(g_notes[:3])})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["_abs"] = df["Score"].abs()
    df = df.sort_values(["_abs"], ascending=False).drop(columns="_abs").reset_index(drop=True)
    df.insert(0, "Rank", range(1, len(df) + 1))
    return df
