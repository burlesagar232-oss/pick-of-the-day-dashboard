"""Pairs: stocks that tend to move together, and where they have drifted apart.

- Universe: the sector lists of the Sector movers tab (sectors.json), F&O stocks by default, plus today's picks.
- Prices: one year of daily closes, from Sector movers' cached Upstox candle loader (read-only API) or Yahoo
  Finance without a token. During market hours the last price (Upstox LTP) is added as today's close.
- Statistics, all on daily data: correlation of daily returns (1 year, 3 months), beta, Engle-Granger
  cointegration test, z-score of the 60-day log price ratio and its half-life.

Educational only. Correlation describes the past; pairs can stop moving together at any time.
This module never places, modifies or cancels orders.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import live_data as ld
import sector_movers as sm
import us_pairs as usp

YEAR = 250          # trading days of returns used for the 1-year statistics
QUARTER = 63        # 3 months
Z_WIN = 60          # window of the spread z-score and rolling correlation
MIN_CORR = 0.6      # pairs below this 1-year correlation are not kept at all
Z_FLAG = 2.0        # |z| at or above this is flagged
GAP_FLAG = 2.0      # last-day gap (pp) at or above this is flagged
OPP_FLOOR = 0.3     # both legs must move at least this much (%) for "opposite moves" to count

# Engle-Granger critical values, 2 variables with a constant (MacKinnon 2010): (b_inf, b1, b2), crit = b_inf+b1/T+b2/T^2
EG_CRIT = {"1%": (-3.89644, -10.9519, -22.527), "5%": (-3.33613, -6.1101, -6.823),
           "10%": (-3.04445, -4.2412, -2.720)}

try:  # exact p-values when statsmodels is installed; otherwise the critical values above
    from statsmodels.tsa.adfvalues import mackinnonp as _mackinnonp
except Exception:  # pragma: no cover - statsmodels is optional
    _mackinnonp = None


# ---------------- Data ----------------

def _universe() -> tuple[dict, dict]:
    """({symbol: [sectors]}, {sector: number of stocks}) from the Sector movers lists."""
    uni = sm.load_universe()
    member: dict[str, list[str]] = {}
    size = {}
    for sec, info in uni["sectors"].items():
        size[sec] = len(info["stocks"])
        for s in info["stocks"]:
            member.setdefault(s["symbol"], []).append(sec)
    return member, size


def _keys(token: str, symbols: list[str]) -> tuple[dict, tuple]:
    """Instrument keys, built exactly as Sector movers builds them so its candle and LTP caches are shared."""
    eq, idx = sm.instrument_map()
    sym_key = {s: eq[s] for s in symbols if s in eq}
    idx_key = {sec: idx[v[1]] for sec, v in sm.SECTORS.items() if v[1] and v[1] in idx}
    return sym_key, tuple(sorted(set(sym_key.values()) | set(idx_key.values())))


def _names() -> dict:
    """{symbol: company name} from the Sector movers lists."""
    return {s["symbol"]: s.get("name") or s["symbol"]
            for info in sm.load_universe()["sectors"].values() for s in info["stocks"]}


def load_closes(token: str, extra: tuple[str, ...], day: str) -> pd.DataFrame:
    return load_prices(token, extra, day)["close"]


@st.cache_data(ttl=6 * 3600, max_entries=4, show_spinner="Loading one year of daily closes for the pairs (cached 6 h)...")
def load_prices(token: str, extra: tuple[str, ...], day: str) -> dict:
    """{"close": df, "volume": df}: daily data, dates ascending, one column per symbol (universe plus `extra`)."""
    member, _ = _universe()
    syms = sorted(member)
    rows, vols = {}, {}
    if token:
        sym_key, keys = _keys(token, syms)
        hist = sm.daily_history(token, keys, day)  # same call as Sector movers: shares its cache
        more, _ = _keys(token, [s for s in extra if s not in sym_key])
        more = {s: k for s, k in more.items() if s not in sym_key}
        if more:
            hist = {**hist, **sm.daily_history(token, tuple(sorted(more.values())), day)}
        # Instruments that came back empty (usually an Upstox rate limit): retry them once, one at a time.
        empty = [k for k in {**sym_key, **more}.values() if not hist.get(k)][:30]
        if empty:
            up = ld.Upstox(token)
            hist = dict(hist)
            for k in empty:
                cs = sm._candles(up, k)
                if cs:
                    hist[k] = [(c[0][:10], c[4], c[5], c[2], c[3]) for c in cs]
        for s, k in {**sym_key, **more}.items():
            if hist.get(k):
                rows[s] = {h[0]: h[1] for h in hist[k]}
                vols[s] = {h[0]: h[2] for h in hist[k]}
    else:
        hist = sm.yahoo_daily(tuple(sorted(set(syms) | set(extra))))
        for s, h in hist.items():
            if h:
                rows[s] = {r[0]: r[1] for r in h}
                vols[s] = {r[0]: r[2] for r in h}
    out = {}
    for name, d in (("close", rows), ("volume", vols)):
        df = pd.DataFrame(d)
        df.index = df.index.astype(str)
        out[name] = df.sort_index().astype(float)
    return out


def with_live(closes: pd.DataFrame, token: str, market_open: bool) -> tuple[pd.DataFrame, bool]:
    """During market hours, add today's last price as the newest close (Upstox LTP, cached ~1 min)."""
    if not (token and market_open) or closes.empty:
        return closes, False
    member, _ = _universe()
    sym_key, keys = _keys(token, sorted(member))
    try:
        q = sm.upstox_ltp(token, keys)  # same call as Sector movers
    except Exception:
        return closes, False
    day = str(sm.session_date(dt.datetime.now(sm.IST)))
    live = {s: q[k]["last_price"] for s, k in sym_key.items() if q.get(k, {}).get("last_price")}
    if not live:
        return closes, False
    out = closes.copy()
    if day not in out.index:
        out.loc[day] = out.iloc[-1]  # stocks without a quote keep their last close
    for s, p in live.items():
        if s in out.columns:
            out.loc[day, s] = p
    return out.sort_index(), True


# ---------------- P/E (valuation) ----------------
# Source: an uploaded InvestingPro CSV with a P/E column when there is one, else Yahoo Finance (yfinance
# Ticker.info: trailingPE, forwardPE, priceToBook). Values only are cached on disk for 24 h in pe_cache.json.

PE_FILE = Path(__file__).parent / "pe_cache.json"
PE_TTL = 24 * 3600
PE_FAIL_TTL = 6 * 3600   # a failed lookup is retried after this long
PE_BATCH = 60            # most stocks fetched per page run (the page shows first, then fills in)


def _valid_pe(v) -> float | None:
    """A usable multiple: positive and finite. Loss-making (negative) or missing values are None (shown n/a)."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) and 0 < f < 5000 else None


def _pe_disk() -> dict:
    try:
        return json.loads(PE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _pe_fresh(e: dict | None) -> bool:
    return bool(e) and time.time() - e.get("ts", 0) < (PE_TTL if e.get("ok") else PE_FAIL_TTL)


def _pe_one(s: str) -> dict:
    import yfinance as yf

    for attempt in range(2):
        try:
            i = yf.Ticker(f"{s}.NS").info or {}
            ok = any(k in i for k in ("trailingPE", "forwardPE", "priceToBook", "regularMarketPrice"))
            return {"pe": _valid_pe(i.get("trailingPE")), "fpe": _valid_pe(i.get("forwardPE")),
                    "pb": _valid_pe(i.get("priceToBook")), "ts": time.time(), "ok": ok}
        except Exception:
            time.sleep(1 + attempt)
    return {"pe": None, "fpe": None, "pb": None, "ts": time.time(), "ok": False}


def fetch_pe(symbols: list[str]) -> None:
    """Fetch P/E for `symbols` from Yahoo Finance (6 at a time) and merge them into pe_cache.json."""
    with ThreadPoolExecutor(max_workers=6) as ex:
        got = dict(zip(symbols, ex.map(_pe_one, symbols)))
    disk = _pe_disk()
    disk.update(got)
    try:
        PE_FILE.write_text(json.dumps(disk, indent=0), encoding="utf-8")
    except OSError:
        pass


def _ip_pe(ip: pd.DataFrame | None) -> dict:
    """{symbol: P/E} from an InvestingPro export, if it has a P/E column."""
    if ip is None or ip.empty or "symbol" not in ip.columns:
        return {}
    col = next((c for c in ip.columns if re.search(r"\bp\s*/\s*e\b|price\s*/\s*earnings|\bpe ratio\b", str(c), re.I)
                and not re.search(r"forward|fwd|peg", str(c), re.I)), None)
    if col is None:
        return {}
    vals = pd.to_numeric(ip[col].astype(str).str.replace(r"[x×,]", "", regex=True), errors="coerce")
    return {s: _valid_pe(v) for s, v in zip(ip["symbol"], vals)}


def pe_lookup(symbols: set[str], ip: pd.DataFrame | None) -> tuple[dict, list[str], str]:
    """({symbol: {"pe", "fpe", "pb", "src"}}, symbols still to fetch, as-of text)."""
    disk = _pe_disk()
    ipv = _ip_pe(ip)
    out, missing, ts = {}, [], []
    for s in symbols:
        e = disk.get(s)
        if s in ipv:
            out[s] = {"pe": ipv[s], "fpe": (e or {}).get("fpe"), "pb": (e or {}).get("pb"), "src": "InvestingPro"}
        elif e:
            out[s] = {**e, "src": "Yahoo"}
        if not _pe_fresh(e) and s not in ipv:
            missing.append(s)
        if e and e.get("ok"):
            ts.append(e["ts"])
    asof = dt.datetime.fromtimestamp(max(ts), sm.IST).strftime("%d %b %H:%M IST") if ts else "not yet fetched"
    return out, sorted(missing), asof


def pe_txt(v) -> str:
    v = _valid_pe(v)
    return f"{v:.1f}×" if v else "n/a"


def _pe(pe: dict, s: str):
    return (pe.get(s) or {}).get("pe")


# ---------------- Lead / lag in minutes (Upstox 1-minute candles) ----------------
# For each pair: 1-minute log returns on each of the last ~10 sessions (09:20-15:30 IST; the first 5 minutes
# and overnight gaps are dropped), cross-correlated at lags -15..+15 minutes per day and averaged over days.
# Positive lag L: A's move at minute t lines up with B's move at t+L, i.e. A leads B by L minutes.
# Results (numbers only) are cached on disk for 6 h in leadlag_cache.json.

LL_FILE = Path(__file__).parent / "leadlag_cache.json"
LL_TTL = 6 * 3600
LL_MAXLAG = 15
LL_DAYS = 10
LL_TOP = 30              # most-correlated pairs of the current filter that get a lead/lag
LL_MIN_GAIN = 0.05       # peak correlation must beat lag 0 by this much ...
LL_MIN_AGREE = 0.7       # ... and this share of days must have their own peak on the same side
LL_BATCH = 40            # most pairs computed per page run


def _minute_candles(up: ld.Upstox, key: str, live: bool) -> list:
    to = dt.date.today()
    fr = to - dt.timedelta(days=LL_DAYS * 7 // 5 + 6)
    out = []
    urls = [f"{ld.UPSTOX_BASE}/v3/historical-candle/{key}/minutes/1/{to}/{fr}"]
    if live:
        urls.append(f"{ld.UPSTOX_BASE}/v3/historical-candle/intraday/{key}/minutes/1")
    for url in urls:
        for attempt in range(5):
            try:
                r = up.s.get(url, timeout=ld.TIMEOUT)
            except Exception:
                time.sleep(1 + attempt)
                continue
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(1.5 * (attempt + 1))
                continue
            if r.ok:
                out += (r.json().get("data") or {}).get("candles") or []
            break
    return out


@st.cache_data(ttl=LL_TTL, max_entries=4, show_spinner=False)
def load_minutes(token: str, symbols: tuple[str, ...], day: str, live: bool) -> dict:
    """{symbol: Series of 1-minute closes indexed by IST timestamp} for the last LL_DAYS sessions."""
    eq, _ = sm.instrument_map()
    up = ld.Upstox(token)
    keys = {s: eq[s] for s in symbols if s in eq}

    def one(item):
        s, k = item
        cs = _minute_candles(up, k, live)
        if not cs:
            return s, None
        ser = pd.Series({pd.Timestamp(c[0][:19]): float(c[4]) for c in cs}).sort_index()
        ser = ser[(ser.index.time >= dt.time(9, 20)) & (ser.index.time <= dt.time(15, 30))]
        days = sorted(set(ser.index.date))[-LL_DAYS:]
        return s, ser[np.isin(ser.index.date, days)]

    with ThreadPoolExecutor(max_workers=3) as ex:  # Upstox allows a few requests a second
        return {s: v for s, v in ex.map(one, keys.items()) if v is not None and len(v) > 100}


def lead_lag(a: pd.Series, b: pd.Series) -> dict | None:
    """Cross-correlation of 1-minute returns by lag, averaged over the sessions both stocks traded."""
    curves = []
    da, db = a.index.date, b.index.date
    for d in sorted(set(da) & set(db)):
        grid = pd.date_range(dt.datetime.combine(d, dt.time(9, 20)), dt.datetime.combine(d, dt.time(15, 30)),
                             freq="1min")
        pa = a[da == d].reindex(grid).ffill(limit=5)
        pb = b[db == d].reindex(grid).ffill(limit=5)
        ra, rb = np.log(pa).diff().to_numpy(), np.log(pb).diff().to_numpy()
        if min(np.isfinite(ra).sum(), np.isfinite(rb).sum()) < 200:
            continue
        ra, rb = np.nan_to_num(ra), np.nan_to_num(rb)  # a missing minute counts as no move
        n, cur = len(ra), []
        for L in range(-LL_MAXLAG, LL_MAXLAG + 1):  # corr(a[t], b[t+L])
            x, y = (ra[:n - L], rb[L:]) if L >= 0 else (ra[-L:], rb[:n + L])
            sx, sy = x.std(), y.std()
            cur.append(float(((x - x.mean()) * (y - y.mean())).mean() / (sx * sy)) if sx and sy else np.nan)
        curves.append(cur)
    if len(curves) < 5:
        return None
    C = np.array(curves, dtype=float)
    avg = np.nanmean(C, axis=0)
    lags = np.arange(-LL_MAXLAG, LL_MAXLAG + 1)
    pk = int(lags[np.nanargmax(avg)])
    c0, cpk = float(avg[LL_MAXLAG]), float(np.nanmax(avg))
    day_pk = lags[np.nanargmax(np.nan_to_num(C, nan=-9), axis=1)]
    agree = int((np.sign(day_pk) == np.sign(pk)).sum()) if pk else int((day_pk == 0).sum())
    reliable = bool(pk) and cpk - c0 >= LL_MIN_GAIN and agree >= LL_MIN_AGREE * len(curves)
    return {"lag": pk if reliable else 0, "peak": pk, "c0": c0, "cpk": cpk, "agree": agree, "days": len(curves),
            "reliable": reliable, "curve": [None if np.isnan(v) else round(float(v), 4) for v in avg],
            "ts": time.time()}


def _ll_disk() -> dict:
    try:
        return json.loads(LL_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def ll_lookup(pairs: set[tuple[str, str]]) -> tuple[dict, list]:
    """({(a, b): result or None}, pairs still to compute). Keys are stored as 'A|B' with A < B."""
    disk = _ll_disk()
    got, missing = {}, []
    for a, b in pairs:
        k = "|".join(sorted((a, b)))
        e = disk.get(k)
        if e is not None and time.time() - e.get("ts", 0) < LL_TTL:
            got[(a, b)] = e if e.get("curve") is not None else None
        else:
            missing.append((a, b))
    return got, sorted(missing)


def compute_ll(token: str, pairs: list[tuple[str, str]], live: bool) -> None:
    syms = tuple(sorted({s for p in pairs for s in p}))
    mins = load_minutes(token, syms, str(sm.session_date(dt.datetime.now(sm.IST))), live)
    disk = _ll_disk()
    for a, b in pairs:
        a0, b0 = sorted((a, b))
        r = lead_lag(mins[a0], mins[b0]) if a0 in mins and b0 in mins else None
        disk[f"{a0}|{b0}"] = r or {"curve": None, "ts": time.time()}
    try:
        LL_FILE.write_text(json.dumps(disk), encoding="utf-8")
    except OSError:
        pass


def ll_get(ll: dict, a: str, b: str) -> tuple[dict | None, int]:
    """(result, sign): result is stored for sorted(a, b); sign flips the lag so it reads as 'a vs b'."""
    for key in ((a, b), (b, a)):
        if key in ll:
            return ll[key], (1 if a <= b else -1)
    return None, 1


def ll_txt(ll: dict, a: str, b: str, pending: bool = False) -> str:
    r, sgn = ll_get(ll, a, b)
    if r is None:
        return "…" if pending else "n/a"
    lag = r["lag"] * sgn
    if not r["reliable"] or lag == 0:
        return "Together (0 min)"
    lead, follow = (a, b) if lag > 0 else (b, a)
    return f"{lead} leads {follow} by ~{abs(lag)} min"


# ---------------- Statistics ----------------

def _clean(closes: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Last YEAR+1 closes with short gaps filled; stocks without a full year are dropped (and listed)."""
    c = closes.iloc[-(YEAR + 1):].ffill(limit=3)
    ok = c.columns[c.notna().all() & (c > 0).all()]
    return c[ok], sorted(set(closes.columns) - set(ok))


def _eg_bucket(t: np.ndarray, n: int) -> list[str]:
    crit = {k: b0 + b1 / n + b2 / n ** 2 for k, (b0, b1, b2) in EG_CRIT.items()}
    return ["< 1%" if v < crit["1%"] else "< 5%" if v < crit["5%"] else "< 10%" if v < crit["10%"] else "> 10%"
            for v in t]


@st.cache_data(ttl=6 * 3600, max_entries=6, show_spinner="Computing pair statistics...")
def compute(closes: pd.DataFrame) -> dict:
    """All pairs with 1-year return correlation >= MIN_CORR, with their statistics, plus the full matrices."""
    c, dropped = _clean(closes)
    syms = list(c.columns)
    L = np.log(c.to_numpy())                       # (T+1) x N
    R = np.diff(L, axis=0)                          # T x N daily log returns
    c1 = np.corrcoef(R.T)
    c3 = np.corrcoef(R[-QUARTER:].T)
    chg = (c.iloc[-1] / c.iloc[-2] - 1) * 100
    I, J = np.where(np.triu(c1 >= MIN_CORR, k=1))
    out = {"syms": syms, "corr1": pd.DataFrame(c1, index=syms, columns=syms),
           "corr3": pd.DataFrame(c3, index=syms, columns=syms), "chg": chg, "dropped": dropped,
           "last_day": c.index[-1], "prev_day": c.index[-2]}
    if len(I) == 0:
        out["pairs"] = pd.DataFrame()
        return out

    Ri, Rj = R[:, I], R[:, J]
    beta = ((Ri - Ri.mean(0)) * (Rj - Rj.mean(0))).sum(0) / ((Rj - Rj.mean(0)) ** 2).sum(0)

    S = L[:, I] - L[:, J]                           # log price ratio A/B
    w = S[-Z_WIN:]
    z = (S[-1] - w.mean(0)) / w.std(0, ddof=1)

    # Half-life of the log ratio: d S_t = a + b S_{t-1}  ->  hl = -ln 2 / ln(1 + b)
    x, dy = S[:-1], np.diff(S, axis=0)
    xc = x - x.mean(0)
    b = (xc * (dy - dy.mean(0))).sum(0) / (xc ** 2).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        hl = np.where((b < 0) & (b > -1), -math.log(2) / np.log1p(b), np.nan)

    # Engle-Granger: OLS log A = a + g log B, then ADF (one lag, no constant) on the residual.
    Li, Lj = L[:, I], L[:, J]
    Ljc = Lj - Lj.mean(0)
    g = (Ljc * (Li - Li.mean(0))).sum(0) / (Ljc ** 2).sum(0)
    e = (Li - Li.mean(0)) - g * Ljc
    de = np.diff(e, axis=0)
    y, x1, x2 = de[1:], e[1:-1], de[:-1]
    s11, s22, s12 = (x1 * x1).sum(0), (x2 * x2).sum(0), (x1 * x2).sum(0)
    det = s11 * s22 - s12 ** 2
    t1, t2 = (x1 * y).sum(0), (x2 * y).sum(0)
    gam = (s22 * t1 - s12 * t2) / det
    phi = (s11 * t2 - s12 * t1) / det
    u = y - gam * x1 - phi * x2
    n = y.shape[0]
    s2 = (u * u).sum(0) / (n - 2)
    tstat = gam / np.sqrt(s2 * s22 / det)
    if _mackinnonp is not None:
        coint = [f"{_mackinnonp(float(v), regression='c', N=2):.3f}" for v in tstat]
    else:
        coint = _eg_bucket(tstat, n)

    A = [syms[i] for i in I]
    B = [syms[j] for j in J]
    df = pd.DataFrame({"a": A, "b": B, "corr1": c1[I, J], "corr3": c3[I, J], "beta": beta, "z": z,
                       "half_life": hl, "eg_t": tstat, "coint": coint,
                       "chg_a": chg.reindex(A).to_numpy(), "chg_b": chg.reindex(B).to_numpy()})
    out["pairs"] = df
    return out


def divergence(z: float, ca: float, cb: float) -> str:
    """Why a pair is flagged ('' when it is not)."""
    why = []
    if z is not None and not pd.isna(z) and abs(z) >= Z_FLAG:
        why.append(f"spread {z:+.1f}σ")
    if not (pd.isna(ca) or pd.isna(cb)):
        if ca * cb < 0 and min(abs(ca), abs(cb)) >= OPP_FLOOR:
            why.append("opposite moves")
        if abs(ca - cb) >= GAP_FLAG:
            why.append(f"gap {ca - cb:+.1f} pp")
    return ", ".join(why)


def pair_series(closes: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """One year of the pair: rebased prices, ratio with rolling bands, z-score and rolling correlation."""
    c = closes[[a, b]].iloc[-(YEAR + Z_WIN + 1):].ffill(limit=3).dropna()
    lr = np.log(c[a] / c[b])
    m, s = lr.rolling(Z_WIN).mean(), lr.rolling(Z_WIN).std()
    rets = np.log(c).diff()
    df = pd.DataFrame({
        "ratio": c[a] / c[b], "mid": np.exp(m),
        "up1": np.exp(m + s), "dn1": np.exp(m - s), "up2": np.exp(m + 2 * s), "dn2": np.exp(m - 2 * s),
        "z": (lr - m) / s, "rcorr": rets[a].rolling(Z_WIN).corr(rets[b]),
    }).iloc[-(YEAR + 1):]
    base = c.iloc[-(YEAR + 1):]
    df["norm_a"] = base[a] / base[a].iloc[0] * 100
    df["norm_b"] = base[b] / base[b].iloc[0] * 100
    df.index = pd.to_datetime(df.index)
    return df


# ---------------- Page ----------------

def _pct_color(v):
    if v is None or pd.isna(v):
        return ""
    return "color: #dc2626" if v < 0 else "color: #16a34a" if v > 0 else ""


RED = "background-color: rgba(220, 38, 38, 0.22)"
AMBER = "background-color: rgba(234, 179, 8, 0.22)"

COLS = {
    "pair": st.column_config.TextColumn("Pair (A / B)", pinned=True),
    "sector": st.column_config.TextColumn("Sector"),
    "corr1": st.column_config.NumberColumn("Corr 1Y", format="%.2f",
                                           help="Correlation of daily returns over the last year."),
    "corr3": st.column_config.NumberColumn("Corr 3M", format="%.2f",
                                           help="Correlation of daily returns over the last 3 months."),
    "beta": st.column_config.NumberColumn("Beta A vs B", format="%.2f",
                                          help="Average % move of A for a 1% move of B (1-year daily returns)."),
    "coint": st.column_config.TextColumn("Cointegration p", help=(
        "Engle-Granger test of log prices over 1 year. Lower is stronger evidence that the spread tends to revert. "
        + ("Exact p-value (statsmodels)." if _mackinnonp else
           "statsmodels is not installed, so this shows the p-value band from MacKinnon's critical values."))),
    "z": st.column_config.NumberColumn("Spread z", format="%+.2f", help=(
        "How many 60-day standard deviations the log price ratio A/B is from its 60-day average. "
        "Positive: A is rich vs B; negative: A is cheap vs B.")),
    "half_life": st.column_config.NumberColumn("Half-life (days)", format="%.0f", help=(
        "Trading days a gap in the log ratio has historically taken to halve (1-year mean-reversion fit). "
        "Blank: the ratio showed no reversion.")),
    "chg_a": st.column_config.NumberColumn("A last day %", format="%+.2f%%"),
    "chg_b": st.column_config.NumberColumn("B last day %", format="%+.2f%%"),
    "flag": st.column_config.TextColumn("Divergence", width="medium"),
    "pe_a": st.column_config.TextColumn("P/E A", help="Trailing 12-month price/earnings. n/a: loss-making or "
                                                      "not available."),
    "pe_b": st.column_config.TextColumn("P/E B", help="Trailing 12-month price/earnings. n/a: loss-making or "
                                                      "not available."),
    "leadlag": st.column_config.TextColumn("Lead/lag", width="medium", help=(
        "From 1-minute returns over the last 10 sessions: which stock has tended to move first, and by how many "
        "minutes. 'Together' when no lead is reliable. n/a: outside the top 30 pairs, or too little data. "
        "… : being calculated.")),
    "pe_ratio": st.column_config.NumberColumn("P/E ratio (A÷B)", format="%.2f", help=(
        "Below 1: A is cheaper than B on earnings; above 1: dearer. Blank when either P/E is n/a.")),
}


def render(token: str, picks: list[dict], market_open: bool, news: pd.DataFrame | None = None,
           ip: pd.DataFrame | None = None):
    mode = st.segmented_control("Pairs view", ["NSE pairs", "US-listed pairs"], default="NSE pairs",
                                key="pr_mode", label_visibility="collapsed") or "NSE pairs"
    if mode == "US-listed pairs":
        render_us(picks, news)
        return
    st.subheader("Pairs: stocks that move together")
    st.caption("Pairs of NSE stocks whose daily returns have been closely correlated over the past year, and "
               "where they have drifted apart. :orange-background[Amber] rows are divergences "
               f"(spread |z| ≥ {Z_FLAG:.0f}, opposite moves of {OPP_FLOOR}% or more, or a last-day gap of "
               f"{GAP_FLAG:.0f} pp or more). Educational only: pairs can stop moving together at any time.")

    member, size = _universe()
    fo = sm.fno_symbols()
    with st.container(horizontal=True, vertical_alignment="bottom"):
        sec_pick = st.selectbox("Sector", ["All sectors"] + sorted(size), key="pr_sector", width=220)
        min_c = st.slider("Minimum 1-year correlation", MIN_CORR, 0.95, 0.70, 0.05, key="pr_min", width=260)
        only_fo = st.toggle("Only F&O stocks", value=True, key="pr_fo",
                            help="Keep only stocks that trade in NSE futures and options.")
        cross = st.toggle("Include cross-sector pairs", value=False, key="pr_cross")
        only_div = st.toggle("Divergences only", value=False, key="pr_div")

    pick_syms = tuple(sorted({p["symbol"] for p in picks}))
    day = str(sm.session_date(dt.datetime.now(sm.IST)))
    try:
        prices = load_prices(token, pick_syms, day)
        closes, volumes = prices["close"], prices["volume"]
    except Exception as e:
        st.error(f"Could not load daily prices: {e}")
        return
    if closes.shape[1] < 2:
        st.warning("No daily prices came back. Try again in a minute.")
        return
    closes, live = with_live(closes, token, market_open)
    res = compute(closes)
    allp = res["pairs"]
    no_px = sorted((set(member) | set(pick_syms)) - set(closes.columns))
    res["dropped"] = sorted(set(res["dropped"]) | set(no_px))

    try:
        last_txt = dt.date.fromisoformat(res["last_day"]).strftime("%a %d %b %Y")
    except ValueError:
        last_txt = res["last_day"]
    st.caption(f":material/schedule: Last day: {last_txt}{' (live, so far today)' if live else ''} · "
               f"{len(res['syms'])} stocks with a full year of prices · daily closes from "
               f"{'Upstox' if token else 'Yahoo Finance'} (cached 6 h)"
               + ("" if not res["dropped"] else f" · skipped, no full year of prices (new listing, or no data from the source): "
                                                 f"{', '.join(res['dropped'][:12])}"
                                                 f"{' …' if len(res['dropped']) > 12 else ''}"))

    # ---- Pair table ----
    pe, pe_missing, pe_asof = {}, [], "not yet fetched"
    ll, ll_missing = {}, []
    if allp.empty:
        st.info("No pair reaches the minimum correlation.")
        df = allp
    else:
        df = allp[allp["corr1"] >= min_c].copy()
        sec_a = [set(member.get(s, [])) for s in df["a"]]
        sec_b = [set(member.get(s, [])) for s in df["b"]]
        shared = [x & y for x, y in zip(sec_a, sec_b)]
        df["same"] = [bool(s) for s in shared]

        def primary(s):  # most specific sector of a stock (the smallest list it is in)
            secs = member.get(s, [])
            return min(secs, key=lambda x: size[x]) if secs else "Today's pick"

        df["sector"] = [min(s, key=lambda x: size[x]) if s else f"{primary(a)} / {primary(b)}"
                        for s, a, b in zip(shared, df["a"], df["b"])]
        # Sector filter: a same-sector pair must share it; a cross-sector pair needs one leg in it.
        df["in_sec"] = [sec_pick in (s if s else (x | y)) for s, x, y in zip(shared, sec_a, sec_b)]
        # .loc with bool masks: an empty object-dtype mask would otherwise select columns.
        if not cross:
            df = df.loc[df["same"].astype(bool)]
        if only_fo:
            df = df.loc[df["a"].isin(fo) & df["b"].isin(fo)]
        if sec_pick != "All sectors":
            df = df.loc[df["in_sec"].astype(bool)]
        df["flag"] = [divergence(z, a, b) for z, a, b in zip(df["z"], df["chg_a"], df["chg_b"])]
        df["pair"] = df["a"] + " / " + df["b"]
        n_all = len(df)
        n_div = int((df["flag"] != "").sum())
        div_src = df.loc[(df["flag"] != "").astype(bool)].copy()
        if only_div:
            df = df.loc[(df["flag"] != "").astype(bool)]
        df = df.sort_values("corr1", ascending=False).reset_index(drop=True)

        # P/E for every stock this page shows (pairs, diverging stocks' sector peers, picks and their partners).
        need = set(df["a"]) | set(df["b"]) | set(pick_syms)
        for s in set(div_src["a"]) | set(div_src["b"]):
            for sec in member.get(s, []):
                need |= {x for x, secs in member.items() if sec in secs}
        for others in pick_partners(res, picks, fo if only_fo else None).values():
            need |= {o for o, _ in others}
        pe, pe_missing, pe_asof = pe_lookup(need & set(closes.columns) | set(pick_syms), ip)
        df["pe_a"] = df["a"].map(lambda s: pe_txt(_pe(pe, s)))
        df["pe_b"] = df["b"].map(lambda s: pe_txt(_pe(pe, s)))
        df["pe_ratio"] = [(_valid_pe(_pe(pe, a)) or np.nan) / (_valid_pe(_pe(pe, b)) or np.nan)
                          for a, b in zip(df["a"], df["b"])]

        # Lead/lag in minutes: the top pairs shown, diverging pairs, and today's picks with their partners.
        if token:
            want = set(zip(df["a"].head(LL_TOP), df["b"].head(LL_TOP))) | set(zip(div_src["a"], div_src["b"]))
            for s, others in pick_partners(res, picks, fo if only_fo else None).items():
                want |= {(s, o) for o, _ in others}
            ll, ll_missing = ll_lookup(want)
        pend = {frozenset(p) for p in ll_missing}
        df["leadlag"] = [ll_txt(ll, a, b, frozenset((a, b)) in pend) for a, b in zip(df["a"], df["b"])]

        with st.container(horizontal=True):
            st.metric("Pairs", n_all, border=True)
            st.metric("Diverging", n_div, border=True)
            if not df.empty:
                top = df.iloc[0]
                wide = df.loc[df["z"].abs().idxmax()]
                st.metric("Tightest pair", top["pair"], f"corr {top['corr1']:.2f}", delta_color="off", border=True)
                st.metric("Widest spread", wide["pair"], f"z {wide['z']:+.1f}", delta_color="off", border=True)

        render_diverging(div_src, closes, volumes, res, member, size, picks, news, live, pe, ll)

    if df.empty:
        st.info("No pairs match these filters. Lower the minimum correlation, include cross-sector pairs or "
                "switch off 'Only F&O stocks'.")
    else:
        cols = ["pair", "sector", "corr1", "corr3", "beta", "coint", "z", "half_life", "chg_a", "chg_b",
                "pe_a", "pe_b", "pe_ratio", "leadlag", "flag"]
        view = df[cols]
        sty = (view.style.map(_pct_color, subset=["chg_a", "chg_b"])
               .apply(lambda r: [AMBER if r["flag"] and c in ("pair", "flag") else "" for c in r.index], axis=1))
        st.session_state["_pr_order"] = df["pair"].tolist()

        def _on_click():
            rows = st.session_state["pr_table"].selection.rows
            order = st.session_state.get("_pr_order", [])
            if rows and rows[0] < len(order):
                st.session_state["pr_choice"] = order[rows[0]]

        st.markdown(f"**Top pairs by 1-year correlation** · {len(df)} shown · click a row for the pair detail")
        st.dataframe(sty, hide_index=True, column_config={c: COLS[c] for c in cols}, key="pr_table",
                     on_select=_on_click, selection_mode="single-row", height=min(38 + 35 * len(df), 460),
                     alt="Correlated stock pairs with spread z-score, half-life and divergence flags")
        if st.session_state.get("pr_choice") not in df["pair"].tolist():
            st.session_state["pr_choice"] = df["pair"].iloc[0]
        choice = st.selectbox("Or choose a pair", df["pair"].tolist(), key="pr_choice",
                              help="Same as clicking a row in the table above.")
        render_detail(closes, df[df["pair"] == choice].iloc[0], pe, ll)

    render_picks(res, closes, picks, member, fo if only_fo else None, pe, ll)
    st.caption(":material/info: All figures use daily closes. Correlation, beta and half-life describe the past "
               "year only; a wide spread can keep widening (news, results, index changes). Cointegration "
               "p-value: Engle-Granger test, one lag. Not financial advice.")
    n_pe = sum(1 for v in pe.values() if _valid_pe(v.get("pe")))
    src = "InvestingPro CSV where uploaded, else Yahoo Finance" if _ip_pe(ip) else "Yahoo Finance"
    st.caption(f":material/request_quote: P/E: trailing 12 months, from {src} (fetched {pe_asof}, cached 24 h) · "
               f"{n_pe} of {len(pe) + len(set(pe_missing) - set(pe))} stocks have a P/E · n/a: loss-making or not "
               "available. P/E gaps between companies are often structural (growth, balance sheet, "
               "one-off items), not a sign of mispricing.")
    # Fill in missing P/E after the page has been drawn, then redraw with them.
    if token:
        st.caption(f":material/timer: Lead/lag: Upstox 1-minute candles, last {LL_DAYS} sessions, lags up to "
                   f"±{LL_MAXLAG} min (cached 6 h). A lead is shown only when the best lag beats lag 0 by "
                   f"{LL_MIN_GAIN} in correlation and at least {LL_MIN_AGREE:.0%} of days agree on the direction; "
                   "otherwise 'Together'. Past timing only, not a trading signal.")
    else:
        st.caption(":material/timer: Lead/lag needs an Upstox token (1-minute candles).")
    # Fill in missing P/E, then lead/lag, after the page has been drawn; then redraw with them.
    runs = st.session_state.get("_pe_runs", 0)
    if not (pe_missing or ll_missing):
        st.session_state["_pe_runs"] = 0
    elif runs < 12:  # bounded, in case a cache file cannot be written
        st.session_state["_pe_runs"] = runs + 1
        if pe_missing:
            batch = pe_missing[:PE_BATCH]
            with st.spinner(f"Fetching P/E for {len(batch)} stocks from Yahoo Finance "
                            f"({len(pe_missing)} left; the tables fill in when done)..."):
                fetch_pe(batch)
        else:
            batch = ll_missing[:LL_BATCH]
            with st.spinner(f"Measuring lead/lag from 1-minute candles for {len(batch)} pairs "
                            f"({len(ll_missing)} left)..."):
                compute_ll(token, batch, live)
        st.rerun()


GREEN = "background-color: rgba(22, 163, 74, 0.22)"


# ---------------- US-listed pairs ----------------

@st.cache_data(ttl=1800, show_spinner=False)
def _us_data(nse: tuple, us: tuple, slot: str) -> dict:
    return usp.load(list(nse), list(us))


def render_us(picks: list[dict], news: pd.DataFrame | None = None):
    st.subheader("US-listed pairs: what the US session says for Indian stocks")
    st.caption("Each NSE stock against its US-listed ADR (the same company) and its closest US-listed peers. "
               "The US closes at about 02:30 IST, so its move can only reach Indian prices in the next Indian "
               "session. **Lead corr** measures how often that happened over the past year; **implied move** is "
               "the US stock's latest move times that historical beta. Yahoo Finance daily closes. Educational "
               "only: not a forecast.")
    member, _ = _universe()
    pick_syms = [(p.get("nse_symbols") or [p["symbol"]])[0] for p in picks]
    with st.container(horizontal=True, vertical_alignment="bottom"):
        scope = st.segmented_control("Stocks", ["Today's picks", "All mapped stocks"], default="All mapped stocks",
                                     key="us_scope")
        rel = st.segmented_control("Relation", ["All", "ADRs only", "Peers only"], default="All", key="us_rel")
        min_lead = st.slider("Minimum lead correlation", 0.0, 0.6, 0.0, 0.05, key="us_min", width=240)
        only_sig = st.toggle("Signals only", value=False, key="us_sig",
                             help=f"US moves big enough to matter: |implied move| ≥ {usp.IMPLIED_FLAG}% and lead "
                                  f"correlation ≥ {usp.MIN_LEAD}, not yet reflected in an Indian close.")
    syms = pick_syms if scope == "Today's picks" else list(dict.fromkeys(pick_syms + list(usp.US_PAIRS)))
    pairs_ = usp.pairs_for(syms)
    unmapped = [s for s in pick_syms if s not in usp.US_PAIRS]
    if not pairs_:
        st.info("None of these stocks has a US-listed partner in the map (us_pairs.py).")
        return
    nse = tuple(sorted({a for a, *_ in pairs_}))
    us = tuple(sorted({b for _, b, *_ in pairs_}))
    slot = dt.datetime.now(sm.IST).strftime("%Y-%m-%d %H") + ("a" if dt.datetime.now(sm.IST).minute < 30 else "b")
    with st.spinner(f"Loading a year of prices for {len(nse)} NSE stocks and {len(us)} US tickers..."):
        try:
            data = _us_data(nse, us, slot)
        except Exception as e:
            st.error(f"Could not load prices from Yahoo Finance: {e}")
            return
    df = usp.table(data, pairs_)
    if df.empty:
        st.warning("No prices came back from Yahoo Finance. Try again in a minute.")
        return
    if rel == "ADRs only":
        df = df[df["Relation"] == "ADR"]
    elif rel == "Peers only":
        df = df[df["Relation"] == "Peer"]
    df = df[df["lead_corr"] >= min_lead]
    sig = df[df["signal"] != ""]
    if only_sig:
        df = sig

    last_us = max(data["us_close"].dropna(how="all").index).date() if not data["us_close"].empty else None
    last_in = max(data["nse_close"].dropna(how="all").index).date() if not data["nse_close"].empty else None
    fresh = last_us is not None and last_in is not None and last_us >= last_in
    st.caption(f":material/schedule: Latest US session {last_us:%a %d %b} · latest NSE close {last_in:%a %d %b}. "
               + ("The US moves below have not reached Indian prices yet: they point to the next Indian session."
                  if fresh else "The last US session is already in the latest Indian close; the next US close "
                                "updates the signals.") if last_us and last_in else "")
    with st.container(horizontal=True):
        st.metric("Pairs", len(df), border=True)
        st.metric("US signals", len(sig), border=True)
        ups = sig[sig["signal"] == "up"]["NSE"].unique().tolist()
        downs = sig[sig["signal"] == "down"]["NSE"].unique().tolist()
        st.metric("Point up", len(ups), border=True)
        st.metric("Point down", len(downs), border=True)
    if not sig.empty:
        txt = []
        for r in sig.sort_values("implied", key=lambda x: -x.abs()).head(8).to_dict("records"):
            star = " ★" if r["NSE"] in pick_syms else ""
            txt.append(f"**{r['NSE']}{star}** {r['implied']:+.1f}% ({r['US']} {r['last_us']:+.1f}%, "
                       f"lead corr {r['lead_corr']:.2f})")
        st.info("US moves pointing to the next Indian session: " + " · ".join(txt), icon=":material/flight_land:")
    conflict = [s for s in pick_syms if s in ups and s in downs]
    if conflict:
        st.caption("Mixed US signals for: " + ", ".join(conflict))

    view = df.assign(pick=df["NSE"].isin(pick_syms))[[
        "pick", "NSE", "US", "Relation", "Why", "lead_corr", "gap_corr", "same_corr", "beta", "agree",
        "last_us", "last_us_date", "implied", "implied_gap", "nse_chg", "adr_prem", "adr_z", "signal"]]

    def paint(r):
        c = GREEN if r["signal"] == "up" else RED if r["signal"] == "down" else ""
        return [c if c and k in ("NSE", "US", "implied", "signal") else "" for k in r.index]

    st.dataframe(view.style.apply(paint, axis=1).format(
        {"lead_corr": "{:.2f}", "gap_corr": "{:.2f}", "same_corr": "{:.2f}", "beta": "{:.2f}", "agree": "{:.0f}%",
         "last_us": "{:+.2f}%", "implied": "{:+.2f}%", "implied_gap": "{:+.2f}%", "nse_chg": "{:+.2f}%",
         "adr_prem": "{:+.2f}%", "adr_z": "{:+.1f}"}, na_rep="-"),
        hide_index=True, width="stretch", height=min(38 + 35 * len(view), 520),
        column_config={"pick": st.column_config.CheckboxColumn("Pick"),
                       "Why": st.column_config.TextColumn("Link", width="medium"),
                       "lead_corr": st.column_config.NumberColumn("Lead corr", help="US return (last US session "
                                                                  "before the Indian day) vs the Indian day's return."),
                       "gap_corr": st.column_config.NumberColumn("Gap corr", help="Same, vs the Indian opening gap."),
                       "same_corr": st.column_config.NumberColumn("Same-day corr"),
                       "beta": st.column_config.NumberColumn("Beta", help="Indian next-day % per 1% US move."),
                       "agree": st.column_config.NumberColumn("Follows big US moves", help="After US moves above 1%, "
                                                              "share of next Indian sessions that moved the same way."),
                       "last_us": st.column_config.NumberColumn("Last US move"),
                       "last_us_date": st.column_config.DateColumn("US session"),
                       "implied": st.column_config.NumberColumn("Implied next-day move"),
                       "implied_gap": st.column_config.NumberColumn("Implied open gap"),
                       "nse_chg": st.column_config.NumberColumn("NSE last day"),
                       "adr_prem": st.column_config.NumberColumn("ADR vs 60-day norm", help="ADR price in rupees / "
                                                                 "NSE price, vs its 60-day average. Positive: ADR "
                                                                 "richer than usual, often pulls the NSE share up."),
                       "adr_z": st.column_config.NumberColumn("ADR spread z"),
                       "signal": st.column_config.TextColumn("Signal")})
    if unmapped and scope == "Today's picks":
        st.caption("No US-listed partner mapped for: " + ", ".join(unmapped) + ". Add them in us_pairs.py.")

    if not df.empty:
        labels = [f"{r['NSE']} / {r['US']}" for r in df.to_dict("records")]
        choice = st.selectbox("Pair detail", labels, key="us_choice")
        a, b = choice.split(" / ")
        r = df[(df["NSE"] == a) & (df["US"] == b)].iloc[0]
        s = usp.series(data, a, b)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=s.index, y=s["nse"], name=f"{a} (NSE)", line=dict(width=1.8)))
        fig.add_trace(go.Scatter(x=s.index, y=s["us"], name=f"{b} (US)", line=dict(width=1.8, dash="dot")))
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Rebased to 100",
                          legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fig, width="stretch", key="us_chart")
        bits = [f"{r['Why']}", f"lead corr {r['lead_corr']:.2f}", f"beta {r['beta']:.2f}",
                f"same-day corr {r['same_corr']:.2f}"]
        if not pd.isna(r["agree"]):
            bits.append(f"followed {r['agree']:.0f}% of big US moves")
        if r["Relation"] == "ADR" and not pd.isna(r["adr_prem"]):
            bits.append(f"ADR {r['adr_prem']:+.1f}% vs its 60-day norm (z {r['adr_z']:+.1f})")
        st.caption(" · ".join(bits) + f". {r['n']} sessions.")
        if news is not None and not news.empty:
            hits = ld.match_news(news, [b, r["Why"].split(":")[0].replace(" ADR", "").strip()])
            for h in hits.head(3).itertuples():
                st.markdown(f":material/public: [{h.title}]({h.link})")
    st.caption(":material/info: Daily closes from Yahoo Finance (cached 30 min). A US move is matched to the first "
               "Indian session that starts after it. Peers are chosen by business overlap (same clients, products or "
               "commodity), not by statistics; edit the map in us_pairs.py. Not financial advice.")


def _primary(s: str, member: dict, size: dict) -> str | None:
    secs = member.get(s, [])
    return min(secs, key=lambda x: size[x]) if secs else None


def diverging_stocks(div: pd.DataFrame, closes: pd.DataFrame, volumes: pd.DataFrame, res: dict, member: dict,
                     size: dict, live: bool) -> pd.DataFrame:
    """One row per stock that has drifted from at least one usual partner (flagged pairs only).

    In each flagged pair, the stock that diverged is the leg that moved further from its own sector's median:
    on the last day for gap / opposite-move flags, over 20 trading days when only the spread is wide."""
    chg = res["chg"]
    c = closes[res["syms"]]
    r20 = (c.iloc[-1] / c.iloc[-21] - 1) * 100 if len(c) > 21 else chg * np.nan
    med1, med20 = {}, {}
    for sec in size:
        mem = [s for s, secs in member.items() if sec in secs and s in chg.index]
        if mem:
            med1[sec], med20[sec] = chg[mem].median(), r20[mem].median()

    per: dict[str, list] = {}
    for r in div.itertuples():
        shared = set(member.get(r.a, [])) & set(member.get(r.b, []))
        sec = {s: (min(shared, key=lambda x: size[x]) if shared else _primary(s, member, size)) for s in (r.a, r.b)}
        spread_only = not ("gap" in r.flag or "opposite" in r.flag)
        if spread_only:
            dev = {s: r20[s] - med20.get(sec[s], r20[s]) if sec[s] else r20[s] for s in (r.a, r.b)}
        else:
            dev = {s: chg[s] - med1.get(sec[s], chg[s]) if sec[s] else chg[s] for s in (r.a, r.b)}
        leg = r.a if abs(dev[r.a]) >= abs(dev[r.b]) else r.b
        other = r.b if leg == r.a else r.a
        per.setdefault(leg, []).append({
            "partner": other, "chg_p": chg[other], "gap": chg[leg] - chg[other],
            "z": r.z if leg == r.a else -r.z, "corr1": r.corr1, "spread_only": spread_only,
            "r20": r20[leg], "r20_p": r20[other], "sector": sec[leg], "dev": dev[leg], "dev_p": dev[other]})

    rows = []
    for s, ents in per.items():
        main = max(ents, key=lambda e: (not e["spread_only"], abs(e["gap"]) if not e["spread_only"] else abs(e["z"])))
        lag = main["z"] < 0 if main["spread_only"] else main["gap"] < 0
        vr = None
        if not live and s in volumes.columns:
            v = volumes[s].dropna()
            base = v.iloc[-21:-1]
            vr = float(v.iloc[-1] / base.mean()) if len(base) >= 10 and base.mean() else None
        rows.append({
            "stock": s, "sector": main["sector"] or "", "chg": chg[s], "vol_ratio": vr,
            "partners": ", ".join(f"{e['partner']} {e['chg_p']:+.1f}%" for e in
                                  sorted(ents, key=lambda e: -abs(e["gap"]))),
            "gap": main["gap"], "z": max((e["z"] for e in ents), key=abs), "corr1": max(e["corr1"] for e in ents),
            "direction": ("Lagging" if lag else "Running ahead")
                         + (" (60-day spread)" if main["spread_only"] else " (last day)"), "lag": lag, "main": main, "entries": ents,
            "sec_med": med1.get(main["sector"]) if main["sector"] else None})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.assign(_k=out["gap"].abs()).sort_values("_k", ascending=False).drop(columns="_k").reset_index(drop=True)


NOT_A_REASON = re.compile(r"stock price|share price today|quote|allotment status|trade spotlight|"
                          r"physical securities window|stocks to (buy|watch)|how should you trade", re.I)
# Company names that appear inside other company names ("Bank of India" in "Central Bank of India").
CONTAINED = {"BANKINDIA": re.compile(r"Central Bank of India", re.I)}


def _match(news: pd.DataFrame, s: str, name: str):
    """Newest headline that names the company and reads as company news (not a quote page or a stock list)."""
    if news is None or news.empty:
        return None
    n = news[~news["title"].fillna("").str.contains(NOT_A_REASON)]
    if s in CONTAINED:
        n = n[~n["title"].fillna("").str.contains(CONTAINED[s])]
    return sm.latest_match(n, sm.stock_keywords(s, name), skip_generic=True)


def _reason(row, news: pd.DataFrame, names: dict) -> tuple[str, str | None]:
    """Why the stock diverged: a headline naming it, else its partner's headline, else what the data shows."""
    s = row["stock"]
    h = _match(news, s, names.get(s, s))
    if h is not None:
        src = str(h.get("feed") or "").split("–")[0].strip()
        return f"Headline{f' ({src})' if src else ''}: {h['title']}", h.get("link") or None
    m = row["main"]
    for e in sorted(row["entries"], key=lambda e: -abs(e["dev_p"])):
        p = e["partner"]
        if abs(e["dev_p"]) > abs(e["dev"]):
            hp = _match(news, p, names.get(p, p))
            if hp is not None:
                return (f"Partner-specific move: {p} {e['chg_p']:+.1f}% on its own news (\"{hp['title']}\"); "
                        f"{s} {row['chg']:+.1f}%."), hp.get("link") or None
    vol = ""
    vr = row["vol_ratio"]
    if vr is not None and not pd.isna(vr):
        vol = f" on {vr:.1f}× normal volume" if vr >= 1.5 else f" on light volume ({vr:.1f}× normal)" if vr <= 0.6 \
            else ""
    if m["spread_only"]:
        txt = (f"Spread vs {m['partner']} has widened over recent weeks ({m['z']:+.1f}σ; 20 days: {s} "
               f"{m['r20']:+.1f}% vs {m['partner']} {m['r20_p']:+.1f}%). No headline found in the last 2-3 days.")
    else:
        word = "Lagged" if m["gap"] < 0 else "Outran"
        sec = f"; sector median {row['sec_med']:+.1f}%" if row["sec_med"] is not None and not pd.isna(
            row["sec_med"]) else ""
        txt = (f"{word} {m['partner']} by {abs(m['gap']):.1f} pp ({s} {row['chg']:+.1f}% vs {m['chg_p']:+.1f}%"
               f"{sec}){vol}. No headline found; check NSE announcements, block deals and results.")
    return txt, None


def render_diverging(div: pd.DataFrame, closes: pd.DataFrame, volumes: pd.DataFrame, res: dict, member: dict,
                     size: dict, picks: list[dict], news: pd.DataFrame | None, live: bool, pe: dict | None = None,
                     ll: dict | None = None):
    pe, ll = pe or {}, ll or {}
    with st.container(border=True):
        st.markdown("#### :material/call_split: Diverging now")
        if div.empty:
            st.success("No stock is diverging from its usual partners under these filters.")
            return
        ds = diverging_stocks(div, closes, volumes, res, member, size, live)
        names = _names()
        pk = {p["symbol"]: p for p in picks}
        for s, p in pk.items():
            names.setdefault(s, p.get("name") or s)
        # Headlines: the dashboard's feeds plus a Google News search for these stocks and their partners
        # (cached 30 min, same lookup as Sector movers). Indian sources only for company reasons.
        look = set(ds["stock"]) | {e["partner"] for ents in ds["entries"] for e in ents}
        qn = tuple(sorted({names.get(s, s) if names.get(s, s) != s else s for s in look}))
        try:
            extra = sm.stock_headlines(qn)
        except Exception:
            extra = pd.DataFrame()
        frames = [d for d in (news, extra) if d is not None and not d.empty]
        allnews = sm.recent_news(pd.concat(frames, ignore_index=True) if frames else None)
        if not allnews.empty and "feed" in allnews.columns:
            allnews = allnews[~allnews["feed"].fillna("").str.startswith("Investing.com")]
        rs = [_reason(r, allnews, names) for _, r in ds.iterrows()]
        ds["reason"] = [t for t, _ in rs]
        ds["link"] = [l for _, l in rs]
        ds["pick"] = ds["stock"].map(lambda s: f"Yes · {pk[s].get('bias', '')}".strip(" ·") if s in pk else "")
        ds["pe"] = ds["stock"].map(lambda s: pe_txt(_pe(pe, s)))
        ds["pe_partners"] = [", ".join(f"{e['partner']} {pe_txt(_pe(pe, e['partner']))}" for e in
                                       sorted(ents, key=lambda e: -abs(e["gap"]))) for ents in ds["entries"]]

        def sec_pe(sec):
            vals = [v for s, secs in member.items() if sec in secs and (v := _valid_pe(_pe(pe, s)))]
            return f"{np.median(vals):.1f}× ({sec}, {len(vals)} stocks)" if len(vals) >= 3 else "n/a"

        ds["pe_sector"] = ds["sector"].map(lambda s: sec_pe(s) if s else "n/a")
        ds["leadlag"] = ["; ".join(f"vs {e['partner']}: {ll_txt(ll, s, e['partner'])}" for e in
                                   sorted(ents, key=lambda e: -abs(e["gap"])))
                         for s, ents in zip(ds["stock"], ds["entries"])]

        n_lag = int(ds["lag"].sum())
        st.caption(f"{len(ds)} stocks have drifted from a usual partner (1-year correlation ≥ "
                   f"{div['corr1'].min():.2f}): :red-background[{n_lag} lagging] and "
                   f":green-background[{len(ds) - n_lag} running ahead]. Each stock is listed once with all its "
                   "diverging partners, sorted by the size of the last-day gap.")
        cols = ["stock", "pick", "direction", "chg", "partners", "gap", "z", "corr1", "leadlag", "pe",
                "pe_partners", "pe_sector", "vol_ratio", "reason", "link"]
        view = ds[cols]

        def tint(r):
            colr = RED if ds.loc[r.name, "lag"] else GREEN
            return [colr if c in ("stock", "direction") else "" for c in r.index]

        sty = view.style.map(_pct_color, subset=["chg", "gap"]).apply(tint, axis=1)
        st.dataframe(sty, hide_index=True, alt="Stocks diverging from their usual partners, with reasons",
                     column_config={
                         "stock": st.column_config.TextColumn("Stock", pinned=True),
                         "pick": st.column_config.TextColumn("Today's pick"),
                         "direction": st.column_config.TextColumn("Direction"),
                         "chg": st.column_config.NumberColumn("Last day %", format="%+.2f%%"),
                         "partners": st.column_config.TextColumn("Usual partners (last day %)", width="medium"),
                         "gap": st.column_config.NumberColumn("Gap (pp)", format="%+.2f",
                                                              help="Stock minus its most divergent partner, last day."),
                         "z": st.column_config.NumberColumn("Spread z", format="%+.2f", help=(
                             "Widest 60-day spread z-score vs a partner. Negative: the stock is cheap vs its "
                             "partner; positive: rich.")),
                         "corr1": COLS["corr1"],
                         "leadlag": st.column_config.TextColumn("Lead/lag with partners", width="medium",
                                                                help=COLS["leadlag"].get("help") if isinstance(
                                                                    COLS["leadlag"], dict) else None),
                         "pe": st.column_config.TextColumn("P/E", help="Trailing 12-month price/earnings."),
                         "pe_partners": st.column_config.TextColumn("Partners' P/E", width="medium"),
                         "pe_sector": st.column_config.TextColumn("Sector median P/E", help=(
                             "Median trailing P/E of the stocks in the sector that have one.")),
                         "vol_ratio": st.column_config.NumberColumn("Volume vs 20-day avg", format="%.1f×"),
                         "reason": st.column_config.TextColumn("Reason", width="large"),
                         "link": st.column_config.LinkColumn("Source", display_text="Open"),
                     })
        st.caption(":material/info: Reasons are automated: the newest headline from the last 2-3 days that names "
                   "the company (dashboard feeds and a Google News search), else the partner's own headline, else "
                   "a description of the price and volume data. A headline is not proof of the cause. Educational "
                   "only, not advice.")


def pe_line(a: str, b: str, z: float, pe: dict) -> str:
    """'BPCL trades at 8.1× earnings vs IOC 4.3× (88% dearer); but BPCL looks cheap on price spread (−2.1σ).'"""
    pa, pb = _valid_pe(_pe(pe, a)), _valid_pe(_pe(pe, b))
    if not (pa and pb):
        miss = " and ".join(s for s, v in ((a, pa), (b, pb)) if not v)
        return f"P/E n/a for {miss} (loss-making or not available)."
    diff = pa / pb - 1
    cheap_pe = pa < pb
    word = f"{abs(diff) * 100:.0f}% {'cheaper' if cheap_pe else 'dearer'}" if abs(diff) >= 0.05 else "about the same"
    txt = f"{a} trades at {pa:.1f}× earnings vs {b} {pb:.1f}× ({word})"
    if abs(z) < 1 or abs(diff) < 0.05:
        return txt + (f"; the price spread is near normal ({z:+.1f}σ)." if abs(z) < 1 else
                      f"; on price spread {a} looks {'cheap' if z < 0 else 'rich'} ({z:+.1f}σ).")
    cheap_px = z < 0
    if cheap_pe == cheap_px:
        return txt + f"; {a} also looks {'cheap' if cheap_px else 'rich'} on price spread ({z:+.1f}σ): " \
                     f"{'cheaper' if cheap_px else 'dearer'} on both."
    return txt + f"; but {a} looks {'cheap' if cheap_px else 'rich'} on price spread ({z:+.1f}σ): the two " \
                 "measures disagree."


def render_detail(closes: pd.DataFrame, r: pd.Series, pe: dict | None = None, ll: dict | None = None):
    a, b = r["a"], r["b"]
    pe, ll = pe or {}, ll or {}
    ps = pair_series(closes, a, b)
    with st.container(border=True):
        st.markdown(f"#### :material/compare_arrows: {a} vs {b}")
        with st.container(horizontal=True):
            st.metric("Corr 1Y", f"{r['corr1']:.2f}", border=True)
            st.metric("Corr 3M", f"{r['corr3']:.2f}", border=True)
            st.metric("Beta A vs B", f"{r['beta']:.2f}", border=True)
            st.metric("Spread z", f"{r['z']:+.2f}", border=True)
            st.metric("Half-life", f"{r['half_life']:.0f} days" if not pd.isna(r["half_life"]) else "n/a",
                      border=True)
            st.metric("Cointegration p", r["coint"], border=True)
            st.metric(f"P/E {a}", pe_txt(_pe(pe, a)), border=True)
            st.metric(f"P/E {b}", pe_txt(_pe(pe, b)), border=True)

        z = r["z"]
        together = "Usually moves together" if r["corr1"] >= 0.8 else "Often moves together"
        txt = f"{together} (1-year correlation {r['corr1']:.2f}, last 3 months {r['corr3']:.2f}). "
        if abs(z) >= 1:
            rich, cheap = (a, b) if z > 0 else (b, a)
            txt += f"The spread is {abs(z):.1f} standard deviations from its 60-day average: {rich} is rich vs {cheap}. "
            if not pd.isna(r["half_life"]):
                txt += f"Over the past year, such gaps have typically halved in about {r['half_life']:.0f} trading days. "
            else:
                txt += "Over the past year the ratio has not shown a tendency to revert. "
        else:
            txt += f"The spread is within one standard deviation of its 60-day average ({z:+.1f}). "
        if r["corr3"] < r["corr1"] - 0.15:
            txt += "Correlation has weakened over the last 3 months. "
        if r["coint"] == "> 10%" or (r["coint"][:1].isdigit() and float(r["coint"]) > 0.1):
            txt += "The cointegration test is weak, so the gap may not close. "
        txt += "Valuation: " + pe_line(a, b, z, pe) + " "
        txt += "Educational, not advice: pairs can stop moving together, and a gap can keep widening."
        st.info(txt, icon=":material/school:")

        cl, cr = st.columns(2)
        with cl:
            fig = go.Figure()
            fig.add_scatter(x=ps.index, y=ps["norm_a"], name=a, mode="lines")
            fig.add_scatter(x=ps.index, y=ps["norm_b"], name=b, mode="lines")
            fig.update_layout(title="Price, rebased to 100 a year ago", height=320, margin=dict(l=10, r=10, t=40, b=10),
                              legend=dict(orientation="h", y=-0.15), hovermode="x unified")
            st.plotly_chart(fig, key=f"pr_norm_{a}_{b}")
        with cr:
            fig = go.Figure()
            for k, dash, nm in (("up2", "dot", "+2σ"), ("up1", "dash", "+1σ"), ("mid", "solid", "60-day average"),
                                ("dn1", "dash", "−1σ"), ("dn2", "dot", "−2σ")):
                fig.add_scatter(x=ps.index, y=ps[k], name=nm, mode="lines",
                                line=dict(dash=dash, width=1, color="#94a3b8"))
            fig.add_scatter(x=ps.index, y=ps["ratio"], name=f"{a} / {b}", mode="lines", line=dict(color="#2563eb"))
            fig.update_layout(title=f"Price ratio {a} / {b} with ±1σ / ±2σ bands", height=320,
                              margin=dict(l=10, r=10, t=40, b=10), showlegend=False, hovermode="x unified")
            st.plotly_chart(fig, key=f"pr_ratio_{a}_{b}")
        fig = go.Figure()
        fig.add_scatter(x=ps.index, y=ps["rcorr"], name="60-day correlation", mode="lines")
        fig.add_hline(y=r["corr1"], line_dash="dash", line_color="#94a3b8",
                      annotation_text=f"1-year {r['corr1']:.2f}")
        fig.update_layout(title="Rolling 60-day correlation of daily returns", height=260,
                          margin=dict(l=10, r=10, t=40, b=10), yaxis_range=[-0.2, 1])
        st.plotly_chart(fig, key=f"pr_rcorr_{a}_{b}")

        lr, sgn = ll_get(ll, a, b)
        st.markdown("**:material/timer: Lead/lag in minutes**")
        if lr is None or lr.get("curve") is None:
            st.caption("Not measured for this pair (outside the top 30 pairs, still being calculated, too little "
                       "1-minute data, or no Upstox token).")
            return
        lags = list(range(-LL_MAXLAG, LL_MAXLAG + 1))
        curve = lr["curve"] if sgn == 1 else lr["curve"][::-1]  # positive lag always means a leads b
        lag = lr["lag"] * sgn
        if lr["reliable"] and lag:
            lead, follow = (a, b) if lag > 0 else (b, a)
            note = (f"When {lead} moves, {follow} has tended to follow within ~{abs(lag)} minute"
                    f"{'s' if abs(lag) > 1 else ''} over the last {lr['days']} sessions (correlation "
                    f"{lr['cpk']:.2f} at {abs(lag)} min vs {lr['c0']:.2f} at the same minute; {lr['agree']} of "
                    f"{lr['days']} days agreed).")
        else:
            note = (f"Moves together: no reliable lead (best lag {lr['peak'] * sgn:+d} min, correlation "
                    f"{lr['cpk']:.2f} vs {lr['c0']:.2f} at the same minute; {lr['agree']} of {lr['days']} days "
                    "agreed).")
        st.caption(note + " This can change and is not a trading signal.")
        fig = go.Figure(go.Bar(x=lags, y=curve, marker_color=["#2563eb" if L == lag else "#94a3b8" for L in lags],
                               hovertemplate="lag %{x} min: corr %{y:.3f}<extra></extra>"))
        fig.update_layout(title=f"Correlation of 1-minute returns by lag (positive: {a} moves first)", height=240,
                          margin=dict(l=10, r=10, t=40, b=10), xaxis_title="minutes", yaxis_title=None)
        st.plotly_chart(fig, key=f"pr_ll_{a}_{b}")


def pick_partners(res: dict, picks: list[dict], fo: set | None) -> dict:
    """{pick: [(stock, 1-year corr), ...]}: each pick's 3 most correlated stocks, any sector."""
    corr1 = res["corr1"]
    out = {}
    for p in picks:
        s = p["symbol"]
        if s in corr1.index:
            cand = corr1[s].drop(s)
            if fo is not None:
                cand = cand[cand.index.isin(fo)]
            out[s] = list(cand.nlargest(3).items())
    return out


def render_picks(res: dict, closes: pd.DataFrame, picks: list[dict], member: dict, fo: set | None,
                 pe: dict | None = None, ll: dict | None = None):
    st.markdown("**:material/star: Pairs for today's picks** · each pick's 3 most correlated stocks (1 year, any "
                "sector). :red-background[Red]: the pick diverged and lagged its pair on the last day.")
    pe, ll = pe or {}, ll or {}
    corr3, chg = res["corr3"], res["chg"]
    partners = pick_partners(res, picks, fo)
    rows, missing = [], []
    for p in picks:
        s = p["symbol"]
        if s not in partners:
            missing.append(s)
            continue
        for o, c in partners[s]:
            ps = closes[[s, o]].iloc[-(Z_WIN + 1):].ffill(limit=3).dropna()
            lr = np.log(ps[s] / ps[o]).iloc[-Z_WIN:]
            z = (lr.iloc[-1] - lr.mean()) / lr.std() if len(lr) > 10 else np.nan
            flag = divergence(z, chg[s], chg[o])
            rows.append({"pick": s, "bias": p.get("bias", ""), "other": o,
                         "sector": ", ".join(member.get(o, [])[:2]) or "Today's pick",
                         "corr1": c, "corr3": corr3.loc[s, o], "chg_p": chg[s], "chg_o": chg[o],
                         "gap": chg[s] - chg[o], "z": z, "pe_p": pe_txt(_pe(pe, s)), "pe_o": pe_txt(_pe(pe, o)), "leadlag": ll_txt(ll, s, o),
                         "flag": flag, "lagged": bool(flag) and chg[s] < chg[o]})
    if not rows:
        st.info("No price history for today's picks.")
        return
    df = pd.DataFrame(rows)
    sty = (df.drop(columns="lagged").style.map(_pct_color, subset=["chg_p", "chg_o", "gap"])
           .apply(lambda r: [RED if df.loc[r.name, "lagged"] else "" for _ in r.index], axis=1))
    st.dataframe(sty, hide_index=True, alt="For each pick, its three most correlated stocks and last-day divergence",
                 column_config={
                     "pick": st.column_config.TextColumn("Pick", pinned=True),
                     "bias": st.column_config.TextColumn("Pick bias"),
                     "other": st.column_config.TextColumn("Moves with"),
                     "sector": st.column_config.TextColumn("Its sector"),
                     "corr1": COLS["corr1"], "corr3": COLS["corr3"],
                     "chg_p": st.column_config.NumberColumn("Pick last day %", format="%+.2f%%"),
                     "chg_o": st.column_config.NumberColumn("Pair last day %", format="%+.2f%%"),
                     "gap": st.column_config.NumberColumn("Gap (pp)", format="%+.2f"),
                     "z": st.column_config.NumberColumn("Spread z (pick / pair)", format="%+.2f"),
                     "pe_p": st.column_config.TextColumn("Pick P/E"),
                     "pe_o": st.column_config.TextColumn("Pair P/E"),
                     "leadlag": COLS["leadlag"],
                     "flag": COLS["flag"],
                 })
    if missing:
        st.caption(f"No full year of prices for: {', '.join(missing)}")
