"""Sector movers: best and worst stock of the last trading day in each NSE sector.

- Universe: official NSE sector index constituents downloaded from niftyindices.com and cached in
  sectors.json (refreshed weekly), plus a few curated sectors that have no constituent file.
  If the download fails, a built-in list of the main liquid stocks per sector is used.
- Prices: Upstox v3 LTP (read-only) gives the last price and previous close; daily candles give the
  previous completed session and the 20-day average volume. Without a token, Yahoo Finance (.NS).
- Reasons: the latest matching headline from the feeds the dashboard already fetched. When none
  matches, a plain description of what the data shows. Nothing is invented.

This module never places, modifies or cancels orders.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

import live_data as ld

HERE = Path(__file__).parent
SECTORS_FILE = HERE / "sectors.json"
LOTS_FILE = HERE / "fo_mktlots.csv"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
NI_BASE = "https://www.niftyindices.com/IndexConstituent/"
GAP_PP = 1.5  # a stock this many percentage points below (above) its peer median is flagged

# sector: (niftyindices file or None, Upstox index trading symbol, news keywords for the sector)
SECTORS = {
    "Bank": ("ind_niftybanklist", "BANKNIFTY", ["bank stocks", "banking", "Bank Nifty", "lenders"]),
    "PSU Bank": ("ind_niftypsubanklist", "NIFTY PSU BANK", ["PSU bank", "public sector bank", "state-run bank"]),
    "Private Bank": (None, "NIFTY PVT BANK", ["private bank", "private lender"]),
    "Financial Services": ("ind_niftyfinancelist", "FINNIFTY", ["financial services", "financials"]),
    "NBFC": (None, None, ["NBFC", "NBFCs", "non-bank lender", "gold loan", "microfinance"]),
    "Capital Markets": ("ind_niftycapitalmarkets_list", "NIFTY CAPITAL MKT", ["capital market stocks", "brokerage",
                                                                             "AMC", "exchange stocks", "SEBI"]),
    "IT": ("ind_niftyitlist", "NIFTY IT", ["IT stocks", "IT services", "Nifty IT", "tech stocks", "Accenture"]),
    "Auto": ("ind_niftyautolist", "NIFTY AUTO", ["auto stocks", "auto sales", "automaker", "carmaker",
                                                 "two-wheeler", "EV"]),
    "Pharma": ("ind_niftypharmalist", "NIFTY PHARMA", ["pharma", "drugmaker", "USFDA", "US FDA"]),
    "Healthcare": ("ind_niftyhealthcarelist", "NIFTY HEALTHCARE", ["healthcare", "hospital"]),
    "FMCG": ("ind_niftyfmcglist", "NIFTY FMCG", ["FMCG", "consumer staples", "rural demand"]),
    "Metal": ("ind_niftymetallist", "NIFTY METAL", ["metal stocks", "steel", "aluminium", "copper", "iron ore"]),
    "Realty": ("ind_niftyrealtylist", "NIFTY REALTY", ["realty", "real estate", "housing sales", "property"]),
    "Oil & Gas": ("ind_niftyoilgaslist", "NIFTY OIL AND GAS", ["crude", "oil prices", "OMC", "gas prices",
                                                              "refining"]),
    "Energy": ("ind_niftyenergylist", "NIFTY ENERGY", ["power stocks", "power demand", "energy stocks",
                                                       "renewable"]),
    "Media": ("ind_niftymedialist", "NIFTY MEDIA", ["media stocks", "broadcaster", "OTT"]),
    "Consumer Durables": ("ind_niftyconsumerdurableslist", "NIFTY CONSR DURBL", ["consumer durables",
                                                                                 "jewellery", "appliances"]),
    "Defence": ("ind_niftyindiadefence_list", "NIFTY IND DEFENCE", ["defence stocks", "defence order",
                                                                    "Ministry of Defence"]),
    "Capital Goods": (None, None, ["capital goods", "order inflow", "capex", "engineering"]),
    "Cement": (None, "NIFTY CEMENT", ["cement"]),
    "Chemicals": (None, "NIFTY CHEMICALS", ["chemical stocks", "specialty chemicals", "agrochemical"]),
    "Telecom": (None, None, ["telecom", "tariff hike", "AGR", "spectrum"]),
}

RATE_SENSITIVE = {"Bank", "PSU Bank", "Private Bank", "Financial Services", "NBFC", "Realty", "Auto"}

# Built-in lists: used for sectors without a constituent file, and for every sector if downloads fail.
CURATED = {
    "Bank": "HDFCBANK ICICIBANK SBIN KOTAKBANK AXISBANK INDUSINDBK BANKBARODA PNB CANBK IDFCFIRSTB FEDERALBNK AUBANK",
    "PSU Bank": "SBIN BANKBARODA PNB CANBK UNIONBANK BANKINDIA INDIANB IOB UCOBANK CENTRALBK BANKMAHA PSB",
    "Private Bank": "HDFCBANK ICICIBANK KOTAKBANK AXISBANK INDUSINDBK IDFCFIRSTB FEDERALBNK BANDHANBNK RBLBANK "
                    "YESBANK AUBANK",
    "Financial Services": "HDFCBANK ICICIBANK SBIN AXISBANK KOTAKBANK BAJFINANCE BAJAJFINSV SHRIRAMFIN CHOLAFIN "
                          "HDFCLIFE SBILIFE PFC RECLTD ICICIGI JIOFIN",
    "NBFC": "BAJFINANCE BAJAJFINSV CHOLAFIN SHRIRAMFIN MUTHOOTFIN MANAPPURAM LICHSGFIN PFC RECLTD M&MFIN LTF "
            "POONAWALLA SBICARD ABCAPITAL IRFC",
    "Capital Markets": "BSE MCX CDSL CAMS ANGELONE KFINTECH HDFCAMC NUVAMA MOTILALOFS 360ONE",
    "IT": "TCS INFY HCLTECH WIPRO TECHM LTIM PERSISTENT COFORGE MPHASIS OFSS",
    "Auto": "MARUTI M&M TATAMOTORS BAJAJ-AUTO EICHERMOT HEROMOTOCO TVSMOTOR ASHOKLEY BHARATFORG BOSCHLTD "
            "MOTHERSON EXIDEIND",
    "Pharma": "SUNPHARMA DRREDDY CIPLA DIVISLAB LUPIN AUROPHARMA ZYDUSLIFE TORNTPHARM ALKEM GLENMARK BIOCON "
              "MANKIND",
    "Healthcare": "SUNPHARMA APOLLOHOSP MAXHEALTH FORTIS DRREDDY CIPLA DIVISLAB LUPIN LALPATHLAB SYNGENE",
    "FMCG": "HINDUNILVR ITC NESTLEIND BRITANNIA TATACONSUM DABUR MARICO GODREJCP COLPAL VBL UBL PATANJALI",
    "Metal": "TATASTEEL JSWSTEEL HINDALCO VEDL SAIL JINDALSTEL NMDC NATIONALUM HINDZINC APLAPOLLO JSL HINDCOPPER",
    "Realty": "DLF GODREJPROP OBEROIRLTY PRESTIGE PHOENIXLTD LODHA BRIGADE SOBHA",
    "Oil & Gas": "RELIANCE ONGC IOC BPCL HINDPETRO GAIL OIL PETRONET IGL MGL GUJGASLTD",
    "Energy": "RELIANCE NTPC POWERGRID ONGC TATAPOWER ADANIGREEN ADANIPOWER COALINDIA NHPC JSWENERGY",
    "Media": "ZEEL SUNTV PVRINOX NAZARA NETWORK18 SAREGAMA TIPSMUSIC",
    "Consumer Durables": "TITAN HAVELLS VOLTAS DIXON BLUESTARCO CROMPTON KALYANKJIL WHIRLPOOL AMBER",
    "Defence": "HAL BEL BDL MAZDOCK COCHINSHIP GRSE SOLARINDS DATAPATTNS BEML ASTRAMICRO",
    "Capital Goods": "LT SIEMENS ABB BHEL CGPOWER CUMMINSIND THERMAX POLYCAB KEI SUZLON HAVELLS",
    "Cement": "ULTRACEMCO SHREECEM AMBUJACEM ACC DALBHARAT JKCEMENT RAMCOCEM NUVOCO",
    "Chemicals": "PIDILITIND SRF DEEPAKNTR AARTIIND NAVINFLUOR ATUL PIIND UPL TATACHEM GUJFLUORO",
    "Telecom": "BHARTIARTL IDEA INDUSTOWER TATACOMM HFCL TEJASNET",
}


# ---------------- Universe ----------------

def _clean_name(name: str) -> str:
    n = re.sub(r"\b(Ltd|Limited)\b\.?", "", str(name), flags=re.I)
    n = re.sub(r"\((India|I)\)", "", n)
    return re.sub(r"\s+", " ", n).strip(" .,")


def _download(fname: str) -> pd.DataFrame | None:
    try:
        r = requests.get(NI_BASE + fname + ".csv", headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        if r.status_code != 200 or not r.text.startswith("Company Name"):
            return None
        return pd.read_csv(io.StringIO(r.text))
    except Exception:
        return None


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_universe() -> dict:
    """{sector: {"stocks": [{symbol, name}], "source": ...}}. Cached in sectors.json for a week."""
    try:
        cached = json.loads(SECTORS_FILE.read_text(encoding="utf-8"))
        if time.time() - cached.get("fetched", 0) < 7 * 86400 and cached.get("sectors"):
            return cached
    except Exception:
        cached = None
    out, n_ok = {}, 0
    for sector, (fname, _, _) in SECTORS.items():
        df = _download(fname) if fname else None
        if df is not None and "Symbol" in df.columns:
            n_ok += 1
            if "Series" in df.columns:
                df = df[df["Series"].astype(str).str.strip() == "EQ"]
            names = df["Company Name"] if "Company Name" in df.columns else df["Symbol"]
            stocks = [{"symbol": str(s).strip(), "name": _clean_name(n)} for s, n in zip(df["Symbol"], names)]
            out[sector] = {"stocks": stocks, "source": "NSE index constituents (niftyindices.com)"}
        else:
            prev = (cached or {}).get("sectors", {}).get(sector)
            out[sector] = prev or {"stocks": [{"symbol": s, "name": ""} for s in CURATED[sector].split()],
                                   "source": "built-in list of main stocks"}
    data = {"fetched": time.time() if n_ok else (cached or {}).get("fetched", 0), "sectors": out}
    if n_ok:
        try:
            SECTORS_FILE.write_text(json.dumps(data, indent=1), encoding="utf-8")
        except OSError:
            pass
    return data


@st.cache_data(ttl=7 * 86400, show_spinner=False)
def fno_symbols() -> set[str]:
    try:
        df = pd.read_csv(LOTS_FILE)
        col = next(c for c in df.columns if c.strip().upper() == "SYMBOL")
        return {str(s).strip() for s in df[col]}
    except Exception:
        return set()


@st.cache_data(ttl=86400, show_spinner="Loading the NSE instrument list...")
def instrument_map() -> tuple[dict, dict]:
    """({NSE symbol: instrument key}, {index trading symbol: instrument key}) from Upstox's public file."""
    m = ld.Upstox.master(ld.Upstox.__new__(ld.Upstox), "NSE")
    eq = {h["trading_symbol"]: h["instrument_key"] for h in m
          if h.get("segment") == "NSE_EQ" and h.get("instrument_type") in ("EQ", None)}
    idx = {h["trading_symbol"]: h["instrument_key"] for h in m if h.get("segment") == "NSE_INDEX"}
    return eq, idx


# ---------------- Prices ----------------

def session_date(now: dt.datetime) -> dt.date:
    """Date of the latest NSE session that has started (weekends skipped; exchange holidays are not known)."""
    d = now.date()
    if now.weekday() < 5 and now.time() >= dt.time(9, 15):
        return d
    d -= dt.timedelta(days=1)
    while d.weekday() >= 5:
        d -= dt.timedelta(days=1)
    return d


def _candles(up: ld.Upstox, key: str) -> list:
    to = dt.date.today()
    fr = to - dt.timedelta(days=380)
    for attempt in range(6):
        try:
            r = up.s.get(f"{ld.UPSTOX_BASE}/v3/historical-candle/{key}/days/1/{to}/{fr}", timeout=ld.TIMEOUT)
        except requests.RequestException:
            time.sleep(1 + attempt)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(1.5 * (attempt + 1))
            continue
        if not r.ok:
            return []
        return (r.json().get("data") or {}).get("candles") or []
    return []


@st.cache_data(ttl=3600, show_spinner="Fetching one year of daily candles (cached 1 hour)...")
def daily_history(token: str, keys: tuple[str, ...], day: str) -> dict:
    """{key: [(date, close, volume, high, low), ...] newest first} from Upstox daily candles."""
    up = ld.Upstox(token)
    keys = sorted(keys, key=lambda k: not k.startswith("NSE_INDEX"))  # sector indices first
    with ThreadPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(lambda k: (k, _candles(up, k)), keys))
    return {k: [(c[0][:10], c[4], c[5], c[2], c[3]) for c in cs] for k, cs in res}


@st.cache_data(ttl=60, show_spinner=False)
def upstox_ltp(token: str, keys: tuple[str, ...]) -> dict:
    return ld.Upstox(token).ltp(list(keys))


@st.cache_data(ttl=600, show_spinner="Fetching prices from Yahoo Finance...")
def yahoo_daily(symbols: tuple[str, ...]) -> dict:
    """Fallback without a token: {symbol: [(date, close, volume), ...] newest first}."""
    import yfinance as yf

    df = yf.download([f"{s}.NS" for s in symbols], period="13mo", interval="1d", group_by="ticker",
                     threads=True, progress=False, auto_adjust=False)
    out = {}
    for s in symbols:
        try:
            sub = df[f"{s}.NS"].dropna(subset=["Close"])
            out[s] = [(str(i.date()), float(r.Close), float(r.Volume), float(r.High), float(r.Low))
                      for i, r in sub[::-1].iterrows()]
        except Exception:
            pass
    return out


# Trading sessions back for each period
PERIODS = {"1D": 1, "1W": 5, "1M": 21, "3M": 63}
PERF_COLS = ["chg", "p_1w", "p_1m", "p_3m", "p_ytd", "from_high", "from_low"]


def _perf(series: list, chg_1d: float | None = None, vol_now: float | None = None) -> dict:
    """Performance of the newest entry of `series` [(date, close, volume, high, low), ...] newest first."""
    out = {k: None for k in ["ltp", "vol_ratio"] + PERF_COLS}
    if not series or not series[0][1]:
        return out
    d0, last = series[0][0], series[0][1]
    out["ltp"] = last

    def back(n):
        return (last / series[n][1] - 1) * 100 if len(series) > n and series[n][1] else None

    out["chg"] = chg_1d if chg_1d is not None else back(1)
    out["p_1w"], out["p_1m"], out["p_3m"] = back(5), back(21), back(63)
    ye = next((h[1] for h in series if h[0] < f"{d0[:4]}-01-01"), None)
    out["p_ytd"] = (last / ye - 1) * 100 if ye else None
    yr = [h for h in series[:250]]
    hi = max((h[3] or h[1]) for h in yr)
    lo = min((h[4] or h[1]) for h in yr)
    out["from_high"] = (last / hi - 1) * 100 if hi else None
    out["from_low"] = (last / lo - 1) * 100 if lo else None
    vol = vol_now if vol_now is not None else series[0][2]
    base = [h[2] for h in series[1:21] if h[2]]
    out["vol_ratio"] = vol / (sum(base) / len(base)) if vol and base else None
    return out


def _series(hist: list, day: str, mode: str, quote: dict | None) -> tuple[list, float | None, float | None]:
    """(series newest first, 1-day % override, live volume) for the chosen session."""
    done = [h for h in hist if h[0] < day]  # completed sessions before the latest one
    if mode == "previous":
        return done, None, None
    if quote and quote.get("last_price"):
        lp = quote["last_price"]
        return [(day, lp, quote.get("volume"), lp, lp)] + done, quote.get("chg_pct"), quote.get("volume")
    return hist, None, None  # no live quote (Yahoo): the newest candle is the latest session


def build_table(token: str, mode: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Rows per (sector, stock) and per sector index. mode: "today" (latest session) or "previous"."""
    uni = load_universe()
    now = dt.datetime.now(IST)
    day = str(session_date(now))
    meta = {"source": "", "day": day, "errors": [], "fetched": now.strftime("%H:%M:%S"),
            "universe_fetched": uni.get("fetched", 0)}
    rows = []
    for sector, info in uni["sectors"].items():
        for s in info["stocks"]:
            rows.append({"sector": sector, "symbol": s["symbol"], "name": s.get("name") or s["symbol"]})
    df = pd.DataFrame(rows)
    syms = tuple(sorted(df["symbol"].unique()))
    px = {}
    idx_rows = []
    if token:
        meta["source"] = "Upstox"
        eq, idx = instrument_map()
        sym_key = {s: eq[s] for s in syms if s in eq}
        missing = [s for s in syms if s not in eq]
        if missing:
            meta["errors"].append(f"Not found on NSE (renamed or delisted?): {', '.join(missing[:15])}")
        idx_key = {sec: idx[v[1]] for sec, v in SECTORS.items() if v[1] and v[1] in idx}
        keys = tuple(sorted(set(sym_key.values()) | set(idx_key.values())))
        hist = daily_history(token, keys, day)
        q = upstox_ltp(token, keys) if mode == "today" else {}
        for s, k in sym_key.items():
            px[s] = _perf(*_series(hist.get(k, []), day, mode, q.get(k)))
        for sec, k in idx_key.items():
            p = _perf(*_series(hist.get(k, []), day, mode, q.get(k)))
            idx_rows.append({"sector": sec, "index": SECTORS[sec][1], "idx_chg": p["chg"], "idx_1w": p["p_1w"],
                             "idx_1m": p["p_1m"]})
        empty = [k for k in keys if not hist.get(k)]
        if empty:
            meta["errors"].append(f"Daily history unavailable for {len(empty)} instruments (Upstox rate limit?); "
                                  "their 1W/1M figures show n/a until the next hourly refresh.")
        prev_days = sorted({h[0] for v in hist.values() for h in v if h[0] < day}, reverse=True)
        meta["prev_day"] = prev_days[0] if prev_days else None
    else:
        meta["source"] = "Yahoo Finance (may be delayed)"
        hist = yahoo_daily(syms)
        days = sorted({h[0] for v in hist.values() for h in v}, reverse=True)
        latest = days[0] if days else day
        for s in syms:
            px[s] = _perf(*_series(hist.get(s, []), latest, mode, None))
        meta["prev_day"] = days[1] if len(days) > 1 else None
        meta["day"] = latest
    for c in ["ltp", "vol_ratio"] + PERF_COLS:
        df[c] = df["symbol"].map(lambda s, c=c: px.get(s, {}).get(c))
    df = df.dropna(subset=["chg"]).copy()
    med = df.groupby("sector")["chg"].median()
    df["peer_median"] = df["sector"].map(med)
    # Median of the *other* stocks in the sector, so a big mover does not pull its own benchmark.
    df["gap"] = df.apply(lambda r: r.chg - df[(df.sector == r.sector) & (df.symbol != r.symbol)]["chg"].median(),
                         axis=1)
    idx_df = pd.DataFrame(idx_rows, columns=["sector", "index", "idx_chg", "idx_1w", "idx_1m"])
    return df, idx_df, meta


# ---------------- Reasons ----------------

STOP_PREFIX = {"bank", "indian", "india", "the", "state", "national", "central", "union", "hindustan", "bharat",
               "tata", "adani", "jsw", "bajaj", "godrej", "aditya", "max", "gujarat"}


def stock_keywords(symbol: str, name: str) -> list[str]:
    kw = []
    n = _clean_name(name)
    if n and n.upper() != symbol:
        kw.append(n)
        words = n.split()
        if len(words) > 2 and words[0].lower() not in STOP_PREFIX and words[1].lower() not in ("of", "and", "&"):
            kw.append(" ".join(words[:2]))
        elif len(words) >= 2 and words[0].lower() not in STOP_PREFIX and len(words[0]) >= 5:
            kw.append(words[0])
    if len(symbol) >= 4 and symbol.isalpha():
        kw.append(symbol)
    return kw


GENERIC_TITLE = re.compile(r"gainers and losers|stocks? that moved|stocks to watch|buzzing stocks|top gainers|"
                           r"top losers|market live|closing bell|opening bell", re.I)


def recent_news(news: pd.DataFrame, days: int = 3) -> pd.DataFrame:
    """Headlines from the last few days (undated ones are kept)."""
    if news is None or news.empty:
        return pd.DataFrame(columns=["title", "link", "published"])
    ts = pd.to_datetime(news["published"], errors="coerce", utc=True, format="mixed")
    cut = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)
    out = news.assign(_t=ts)
    return out[out["_t"].isna() | (out["_t"] >= cut)].sort_values("_t", ascending=False, na_position="last")


def latest_match(news: pd.DataFrame, keywords: list[str], skip_generic: bool = False):
    """Newest headline whose *title* names one of the keywords (summaries often just quote a broker)."""
    if news is None or news.empty or not keywords:
        return None
    kws = [k for k in keywords if len(k) > 2]
    if not kws:
        return None
    pat = re.compile(r"\b(?:" + "|".join(re.escape(k) for k in kws) + r")\b", re.I)
    titles = news["title"].fillna("")
    hits = news[titles.str.contains(pat)]
    if skip_generic:
        hits = hits[~hits["title"].fillna("").str.contains(GENERIC_TITLE)]
    return None if hits.empty else hits.iloc[0]


def _gnews_one(query: str) -> list[dict]:
    import feedparser

    url = "https://news.google.com/rss/search"
    params = {"q": f"\"{query}\" share OR stock when:2d", "hl": "en-IN", "gl": "IN", "ceid": "IN:en"}
    try:
        r = requests.get(url, params=params, timeout=12, headers={"User-Agent": "Mozilla/5.0 (spotlight-dashboard)"})
        r.raise_for_status()
        f = feedparser.parse(r.content)
    except Exception:
        return []
    out = []
    for e in f.entries[:5]:
        title = re.sub(r"\s+-\s+[^-]+$", "", e.get("title", "")).strip()  # drop " - Publisher"
        src = (e.get("source") or {}).get("title", "")
        out.append({"title": title, "link": e.get("link", ""), "published": e.get("published", ""),
                    "summary": "", "feed": f"Google News · {src}".strip(" ·")})
    return out


@st.cache_data(ttl=1800, show_spinner="Searching recent headlines for the flagged stocks (cached 30 min)...")
def stock_headlines(names: tuple[str, ...]) -> pd.DataFrame:
    """Recent Indian business headlines for each company name, from Google News search (last 2 days)."""
    with ThreadPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(_gnews_one, names))
    rows = [h for hs in res for h in hs]
    return pd.DataFrame(rows, columns=["title", "link", "published", "summary", "feed"]).drop_duplicates("title")


def reason_for(r, sec_chg: float | None, news: pd.DataFrame, macro: dict) -> tuple[str, str | None]:
    """(reason text, link) for one stock row. News when a headline matches; otherwise data only."""
    h = latest_match(news, stock_keywords(r.symbol, r.name))
    if h is not None:
        src = str(h.get("feed") or "").split("–")[0].strip()
        return f"Latest headline{f' ({src})' if src else ''}: {h['title']}", h.get("link") or None
    vol = ""
    if r.vol_ratio is not None and not pd.isna(r.vol_ratio):
        if r.vol_ratio >= 1.5:
            vol = f" on {r.vol_ratio:.1f}× normal volume"
        elif r.vol_ratio <= 0.6:
            vol = f" on light volume ({r.vol_ratio:.1f}× normal)"
    sec = f"sector {sec_chg:+.1f}%" if sec_chg is not None and not pd.isna(sec_chg) else "sector"
    if r.gap <= -GAP_PP:
        txt = f"Lagged peers by {abs(r.gap):.1f} pp ({r.chg:+.1f}% vs {sec}){vol}. No matching headline in " \
              f"today's feeds; check NSE announcements and block deals."
    elif r.gap >= GAP_PP:
        txt = f"Beat peers by {r.gap:.1f} pp ({r.chg:+.1f}% vs {sec}){vol}. No matching headline in today's " \
              f"feeds; check NSE announcements."
    else:
        word = "Fell" if r.chg < 0 else "Rose"
        txt = f"{word} in line with its sector ({sec}){vol}."
    if r.sector in RATE_SENSITIVE and "repo" in macro and abs(r.gap) >= GAP_PP:
        txt += f" Rate-sensitive sector: {macro['repo'].get('label', 'RBI repo rate')}."
    return txt, None


def sector_news(news: pd.DataFrame, sector: str):
    return latest_match(news, SECTORS[sector][2], skip_generic=True)


# ---------------- Page ----------------

def _style_gap(v):
    if v is None or pd.isna(v):
        return ""
    if v <= -GAP_PP:
        return "background-color: rgba(220, 38, 38, 0.22)"
    if v >= GAP_PP:
        return "background-color: rgba(22, 163, 74, 0.22)"
    return ""


def _pct_color(v):
    if v is None or pd.isna(v):
        return ""
    return "color: #dc2626" if v < 0 else "color: #16a34a" if v > 0 else ""


COLS = {
    "symbol": st.column_config.TextColumn("Stock", pinned=True),
    "name": st.column_config.TextColumn("Company", width="medium"),
    "sector": st.column_config.TextColumn("Sector"),
    "ltp": st.column_config.NumberColumn("Last price", format="%.2f"),
    "chg": st.column_config.NumberColumn("1D %", format="%+.2f%%"),
    "p_1w": st.column_config.NumberColumn("1W %", format="%+.2f%%"),
    "p_1m": st.column_config.NumberColumn("1M %", format="%+.2f%%"),
    "p_3m": st.column_config.NumberColumn("3M %", format="%+.2f%%"),
    "p_ytd": st.column_config.NumberColumn("YTD %", format="%+.2f%%"),
    "from_high": st.column_config.NumberColumn("From 52W high", format="%+.1f%%"),
    "from_low": st.column_config.NumberColumn("From 52W low", format="%+.1f%%"),
    "peer_median": st.column_config.NumberColumn("Sector median %", format="%+.2f%%"),
    "gap": st.column_config.NumberColumn("Gap vs peers (pp)", format="%+.2f",
                                         help="Stock % change minus the median % change of the other stocks in "
                                              "its sector."),
    "vol_ratio": st.column_config.NumberColumn("Volume vs 20-day avg", format="%.1f×"),
    "flag": st.column_config.TextColumn("Flag"),
    "reason": st.column_config.TextColumn("Reason", width="large"),
    "link": st.column_config.LinkColumn("Source", display_text="Open"),
}


def _show(df: pd.DataFrame, cols: list[str], alt: str, height="auto"):
    view = df[cols].reset_index(drop=True)
    pcts = [c for c in ("chg", "p_1w", "p_1m", "p_3m", "p_ytd") if c in cols]
    sty = view.style.map(_style_gap, subset=["gap"]).map(_pct_color, subset=pcts)
    if "flag" in cols:  # tint the whole row of a flagged stock
        sty = sty.apply(lambda r: [_style_gap(r["gap"]) if c in ("symbol", "flag") else "" for c in r.index],
                        axis=1)
    st.dataframe(sty, hide_index=True, column_config={c: COLS[c] for c in cols if c in COLS}, height=height,
                 alt=alt)


def render(token: str, news: pd.DataFrame, macro: dict, market_open: bool):
    st.subheader("Sector movers: best and worst stock of the last trading day")
    st.caption(f"Stocks {GAP_PP:.1f} percentage points or more below the median of their sector peers are "
               f"highlighted :red-background[red] as underperformers; {GAP_PP:.1f} pp or more above, "
               ":green-background[green].")

    uni = load_universe()
    all_sectors = list(uni["sectors"])
    with st.container(horizontal=True, vertical_alignment="bottom"):
        pick = st.multiselect("Sectors", all_sectors, default=all_sectors, key="sm_sectors", width=520)
        only_fo = st.toggle("Only F&O stocks", value=False, key="sm_fo",
                            help="Keep only stocks that trade in NSE futures and options.")
        mode = "today"
        if market_open:
            choice = st.segmented_control("Session", ["Today so far", "Previous session"], default="Today so far",
                                          key="sm_mode")
            mode = "previous" if choice == "Previous session" else "today"

    try:
        df, idx_df, meta = build_table(token, mode)
    except Exception as e:
        st.error(f"Could not load sector prices: {e}")
        return
    if df.empty:
        st.warning("No prices came back for any sector. Try again in a minute.")
        return

    day = meta.get("prev_day") if mode == "previous" else meta["day"]
    label = "today so far" if (mode == "today" and market_open) else "last trading day"
    try:
        day_txt = dt.date.fromisoformat(str(day)).strftime("%a %d %b %Y")
    except Exception:
        day_txt = str(day)
    st.caption(f":material/schedule: {label.capitalize()}: {day_txt} · prices from {meta['source']}, fetched "
               f"{meta['fetched']} IST (cached ~1 min, follows auto refresh) · sector lists: "
               f"{'official NSE constituents' if uni.get('fetched') else 'built-in lists'}"
               " · exchange holidays are not checked")

    fo = fno_symbols()
    if only_fo:
        df = df[df["symbol"].isin(fo)]
    df = df[df["sector"].isin(pick)]
    if df.empty:
        st.info("No stocks match these filters.")
        return
    # Recompute medians and gaps for the filtered peer set.
    df = df.copy()
    df["peer_median"] = df["sector"].map(df.groupby("sector")["chg"].median())
    df["gap"] = df.apply(lambda r: r.chg - df[(df.sector == r.sector) & (df.symbol != r.symbol)]["chg"].median(),
                         axis=1)

    idx_map = dict(zip(idx_df["sector"], idx_df["idx_chg"]))
    sec_rows = []
    for sec, g in df.groupby("sector"):
        best, worst = g.loc[g["chg"].idxmax()], g.loc[g["chg"].idxmin()]
        ic = idx_map.get(sec)
        sec_rows.append({"sector": sec, "idx_chg": ic, "median": g["chg"].median(),
                         "move": ic if ic is not None and not pd.isna(ic) else g["chg"].median(),
                         "best": f"{best.symbol} {best.chg:+.2f}%", "worst": f"{worst.symbol} {worst.chg:+.2f}%",
                         "n": len(g), "under": int((g["gap"] <= -GAP_PP).sum()),
                         "over": int((g["gap"] >= GAP_PP).sum())})
    sec_df = pd.DataFrame(sec_rows).sort_values("move", ascending=False)

    # Reasons for every row (cheap: regex over the already-fetched headlines of the last 3 days).
    # The dashboard feeds are mostly market-wide, so also search headlines for the stocks that matter
    # here: every underperformer/outperformer and each sector's best and worst stock.
    focus = df[df["gap"].abs() >= GAP_PP]
    ends = pd.concat([df.loc[df.groupby("sector")["chg"].idxmax()], df.loc[df.groupby("sector")["chg"].idxmin()]])
    focus = pd.concat([focus, ends]).drop_duplicates("symbol")
    names = tuple(sorted({(r.name if r.name and r.name != r.symbol else r.symbol) for r in focus.itertuples()}))
    try:
        extra = stock_headlines(names)
    except Exception:
        extra = pd.DataFrame()
    news = recent_news(pd.concat([d for d in (news, extra) if d is not None and not d.empty], ignore_index=True)
                       if (news is not None and not news.empty) or not extra.empty else news)
    sec_move = dict(zip(sec_df["sector"], sec_df["move"]))
    # Stock reasons use Indian sources only: international feeds mention same-named foreign companies.
    india_news = news[~news.get("feed", pd.Series("", index=news.index)).fillna("").str.startswith("Investing.com")] \
        if not news.empty else news
    rs = [reason_for(r, sec_move.get(r.sector), india_news, macro) for r in df.itertuples()]
    df["reason"] = [t for t, _ in rs]
    df["link"] = [l for _, l in rs]
    df["flag"] = df["gap"].map(lambda g: "Underperformer" if g <= -GAP_PP else "Outperformer" if g >= GAP_PP
                               else "")

    # ---- Summary ----
    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.markdown("**:material/trending_up: Best sectors**")
        with st.container(horizontal=True):
            for r in sec_df.head(3).itertuples():
                st.metric(r.sector, f"{r.move:+.2f}%", f"Top: {r.best}", delta_color="off", border=False)
    with c2.container(border=True):
        st.markdown("**:material/trending_down: Worst sectors**")
        with st.container(horizontal=True):
            for r in sec_df.tail(3).iloc[::-1].itertuples():
                st.metric(r.sector, f"{r.move:+.2f}%", f"Worst: {r.worst}", delta_color="off", border=False)

    # ---- Sector table: click a row to open that sector ----
    order = sec_df["sector"].tolist()
    st.session_state["_sm_order"] = order
    if st.session_state.get("sm_sector_choice") not in order:
        st.session_state["sm_sector_choice"] = order[0]

    def _on_click():
        rows = st.session_state["sm_sector_pick"].selection.rows
        if rows and rows[0] < len(st.session_state["_sm_order"]):
            st.session_state["sm_sector_choice"] = st.session_state["_sm_order"][rows[0]]

    st.markdown("**Sector overview** · click a row to see that sector's stocks · sector index % where Upstox "
                "has it, else the median of its stocks")
    ov = sec_df.reset_index(drop=True).rename(columns={"sector": "Sector"})
    ov["idx_1w"] = ov["Sector"].map(dict(zip(idx_df["sector"], idx_df["idx_1w"])))
    ov["idx_1m"] = ov["Sector"].map(dict(zip(idx_df["sector"], idx_df["idx_1m"])))
    st.dataframe(
        ov[["Sector", "idx_chg", "idx_1w", "idx_1m", "median", "best", "worst", "under", "over", "n"]]
        .style.map(_pct_color, subset=["idx_chg", "idx_1w", "idx_1m", "median"]),
        hide_index=True,
        key="sm_sector_pick",
        on_select=_on_click,
        selection_mode="single-row",
        column_config={
            "idx_chg": st.column_config.NumberColumn("Index 1D %", format="%+.2f%%"),
            "idx_1w": st.column_config.NumberColumn("Index 1W %", format="%+.2f%%"),
            "idx_1m": st.column_config.NumberColumn("Index 1M %", format="%+.2f%%"),
            "median": st.column_config.NumberColumn("Median stock 1D %", format="%+.2f%%"),
            "best": st.column_config.TextColumn("Best stock"),
            "worst": st.column_config.TextColumn("Worst stock"),
            "under": st.column_config.NumberColumn("Underperformers"),
            "over": st.column_config.NumberColumn("Outperformers"),
            "n": st.column_config.NumberColumn("Stocks"),
        },
        alt="Each sector's move with its best and worst stock; select a row to open the sector",
    )
    sel = st.selectbox("Or choose a sector", order, key="sm_sector_choice",
                       help="Same as clicking a row in the table above; handy on touch screens.")

    render_sector(sel, df, ov, news)

    under = (df[df["gap"] <= -GAP_PP].sort_values("gap")
             .drop_duplicates("symbol"))  # a stock in several sectors is listed once, at its widest gap
    st.markdown(f"**:material/report: Underperformers vs their peers, all sectors** · {len(under)} stocks lagged "
                f"their sector median by {GAP_PP:.1f} pp or more")
    if under.empty:
        st.success("No stock lagged its sector peers by that much.")
    else:
        _show(under, ["symbol", "name", "sector", "chg", "peer_median", "gap", "vol_ratio", "reason", "link"],
              "Underperformers vs peers")
    st.caption(":material/info: Reasons are automated: the latest headline from the last 2-3 days that names "
               "the company (dashboard feeds and a Google News search), otherwise a description of the price and "
               "volume data. A headline is not always the cause of the move: verify via the links and NSE "
               "announcements before acting. Not financial advice.")
    for e in meta["errors"]:
        st.caption(f"⚠ {e}")


CHART_PERIODS = {"1D": "chg", "1W": "p_1w", "1M": "p_1m", "3M": "p_3m", "YTD": "p_ytd"}


def render_sector(sector: str, df: pd.DataFrame, ov: pd.DataFrame, news: pd.DataFrame):
    """The 'Stocks in <sector>' panel: summary, bar chart and the full performance table."""
    import plotly.graph_objects as go

    g = df[df["sector"] == sector].sort_values("chg", ascending=False)
    if g.empty:
        return
    o = ov[ov["Sector"] == sector].iloc[0]
    with st.container(border=True):
        st.markdown(f"#### :material/category: Stocks in {sector}")

        def pct(v):
            return f"{v:+.2f}%" if v is not None and not pd.isna(v) else "n/a"

        with st.container(horizontal=True):
            st.metric("Index 1D", pct(o.idx_chg), border=True)
            st.metric("Index 1W", pct(o.idx_1w), border=True)
            st.metric("Index 1M", pct(o.idx_1m), border=True)
            st.metric("Median stock 1D", pct(o["median"]), border=True)
            st.metric("Up / down", f"{int((g['chg'] > 0).sum())} / {int((g['chg'] < 0).sum())}", border=True)
        sn = sector_news(news, sector)
        if sn is not None:
            st.caption(f":material/newspaper: Sector news: [{sn['title']}]({sn.get('link', '')})")

        per = st.segmented_control("Chart period", list(CHART_PERIODS), default="1D", key="sm_chart_period") or "1D"
        col = CHART_PERIODS[per]
        cd = g.dropna(subset=[col]).sort_values(col)
        fig = go.Figure(go.Bar(
            x=cd[col], y=cd["symbol"], orientation="h",
            marker_color=["#dc2626" if v < 0 else "#16a34a" for v in cd[col]],
            text=[f"{v:+.1f}%" for v in cd[col]], textposition="outside",
            hovertemplate="%{y}: %{x:+.2f}%<extra></extra>"))
        fig.update_layout(height=max(260, 22 * len(cd) + 60), margin=dict(l=10, r=40, t=10, b=10),
                          xaxis_title=f"{per} % change", yaxis_title=None)
        st.plotly_chart(fig, key=f"sm_chart_{sector}_{per}")

        _show(g, ["symbol", "name", "ltp", "chg", "p_1w", "p_1m", "p_3m", "p_ytd", "gap", "vol_ratio",
                  "from_high", "from_low", "flag", "reason", "link"], f"Performance of {sector} stocks")
        st.caption("1W/1M/3M = 5/21/63 trading sessions back · YTD vs last close of the previous year · "
                   "52-week high/low from daily highs and lows · gap and highlight use the 1-day move.")
