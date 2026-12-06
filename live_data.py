"""Live data sources for the Spotlight dashboard.

- Upstox REST API (official, read-only calls only): LTP for stocks, indices and MCX futures.
  Token comes from the UPSTOX_ACCESS_TOKEN environment variable or the app's sidebar.
  It is never written to disk.
- Moneycontrol public RSS feeds: latest headlines, matched to each pick by keyword.
- InvestingPro: no public API, so the app reads a CSV you export from InvestingPro
  (watchlist or screener export) and joins it by symbol.

This module never places, modifies or cancels orders.
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

UPSTOX_BASE = "https://api.upstox.com"
KEY_CACHE = Path(__file__).with_name("instrument_keys.json")
TIMEOUT = 15


class UpstoxError(RuntimeError):
    pass


class Upstox:
    """Minimal read-only Upstox client (instrument search + LTP)."""

    def __init__(self, token: str):
        if not token:
            raise UpstoxError("No Upstox access token.")
        self.s = requests.Session()
        self.s.headers.update({"Authorization": f"Bearer {token}", "Accept": "application/json"})
        self.cache = json.loads(KEY_CACHE.read_text()) if KEY_CACHE.exists() else {}

    def _get(self, path: str, params: dict) -> dict:
        r = self.s.get(f"{UPSTOX_BASE}{path}", params=params, timeout=TIMEOUT)
        if r.status_code == 401:
            raise UpstoxError("Upstox token rejected (401). Tokens expire daily; generate a new one.")
        if r.status_code == 429:
            raise UpstoxError("Upstox rate limit hit (429). Wait a minute and refresh.")
        if not r.ok:
            raise UpstoxError(f"Upstox {path} returned {r.status_code}: {r.text[:200]}")
        body = r.json()
        if body.get("status") not in (None, "success"):
            raise UpstoxError(f"Upstox {path}: {body}")
        return body

    def _save_cache(self):
        try:
            KEY_CACHE.write_text(json.dumps(self.cache, indent=1))
        except OSError:
            pass

    def search(self, query: str, **params) -> list[dict]:
        body = self._get("/v2/instruments/search", {"query": query, **params})
        return body.get("data") or []

    _master: dict = {}

    def master(self, exchange: str) -> list[dict]:
        """Upstox's public instrument file (no login needed). Used when search isn't allowed,
        e.g. with a read-only Analytics token."""
        if exchange not in self._master:
            import gzip
            url = f"https://assets.upstox.com/market-quote/instruments/exchange/{exchange}.json.gz"
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            self._master[exchange] = json.loads(gzip.decompress(r.content))
        return self._master[exchange]

    def equity_key(self, symbol: str) -> str | None:
        ck = f"NSE_EQ:{symbol}"
        if ck in self.cache:
            return self.cache[ck]
        try:
            hits = self.search(symbol, exchanges="NSE", segments="EQ", records=10)
        except UpstoxError:
            hits = [h for h in self.master("NSE") if h.get("segment") == "NSE_EQ"]
        key = next((h["instrument_key"] for h in hits if h.get("trading_symbol", "").upper() == symbol.upper()), None)
        if key:
            self.cache[ck] = key
            self._save_cache()
        return key

    def mcx_front_month(self, name: str) -> tuple[str, str] | None:
        """Nearest-expiry MCX future for a commodity (e.g. GOLD, CRUDEOIL). Not cached: rolls monthly."""
        try:
            hits = self.search(name, exchanges="MCX", segments="FUT", records=30)
        except UpstoxError:
            hits = [h for h in self.master("MCX") if h.get("instrument_type") in ("FUT", "FUTCOM")]
        futs = [h for h in hits if str(h.get("trading_symbol", "")).upper().split(" ")[0] == name.upper()
                and h.get("instrument_type", "FUT") in ("FUT", "FUTCOM")]
        if not futs:
            return None
        def exp(h):
            e = h.get("expiry")
            try:
                return float(e) if isinstance(e, (int, float)) else datetime.fromisoformat(str(e)[:10]).timestamp()
            except Exception:
                return float("inf")
        today = time.time() - 86400
        futs = sorted([h for h in futs if exp(h) >= today] or futs, key=exp)
        return futs[0]["instrument_key"], futs[0].get("trading_symbol", name)

    def ltp(self, keys: list[str]) -> dict[str, dict]:
        """Return {instrument_key: {last_price, prev_close, chg_pct, volume}} (v3 LTP, batches of 50)."""
        out = {}
        keys = [k for k in dict.fromkeys(keys) if k]
        for i in range(0, len(keys), 50):
            body = self._get("/v3/market-quote/ltp", {"instrument_key": ",".join(keys[i:i + 50])})
            for _, q in (body.get("data") or {}).items():
                tok = q.get("instrument_token")
                lp, cp = q.get("last_price"), q.get("cp")
                chg = (lp / cp - 1) * 100 if lp and cp else None
                out[tok] = {"last_price": lp, "prev_close": cp, "chg_pct": chg, "volume": q.get("volume")}
        return out


def live_board(token: str, picks: list[dict], live_cfg: dict) -> dict:
    """Fetch everything the dashboard shows live. Returns dataframes plus any errors."""
    up = Upstox(token)
    errors = []

    symbols = []
    for p in picks:
        symbols += p.get("nse_symbols", []) + p.get("peer_symbols", [])
    symbols = list(dict.fromkeys(symbols))

    sym_key = {}
    for s in symbols:
        try:
            k = up.equity_key(s)
            if k:
                sym_key[s] = k
            else:
                errors.append(f"No NSE instrument found for {s}")
        except Exception as e:
            errors.append(f"{s}: {e}")

    mcx_key = {}
    for label, name in live_cfg.get("mcx", {}).items():
        try:
            r = up.mcx_front_month(name)
            if r:
                mcx_key[label] = r
        except Exception as e:
            errors.append(f"MCX {name}: {e}")

    idx = live_cfg.get("indices", {})
    quotes = up.ltp(list(sym_key.values()) + list(idx.values()) + [k for k, _ in mcx_key.values()])

    stocks = pd.DataFrame(
        [{"symbol": s, **quotes.get(k, {})} for s, k in sym_key.items()]
    )
    indices = pd.DataFrame([{"index": n, **quotes.get(k, {})} for n, k in idx.items()])
    mcx = pd.DataFrame([{"commodity": l, "contract": c, **quotes.get(k, {})} for l, (k, c) in mcx_key.items()])
    return {"stocks": stocks, "indices": indices, "mcx": mcx, "errors": errors,
            "fetched_at": datetime.now().strftime("%d %b %Y %H:%M:%S")}


# ---------------- Moneycontrol news (RSS) ----------------

def fetch_news(feeds: dict[str, str]) -> tuple[pd.DataFrame, list[str]]:
    """Read Moneycontrol RSS feeds. Returns (headlines, errors)."""
    import feedparser

    rows, errors = [], []
    for name, url in feeds.items():
        try:
            r = requests.get(url, timeout=TIMEOUT, headers={"User-Agent": "Mozilla/5.0 (spotlight-dashboard)"})
            r.raise_for_status()
            f = feedparser.parse(r.content)
            for e in f.entries:
                rows.append({
                    "feed": name,
                    "title": e.get("title", "").strip(),
                    "summary": re.sub("<[^>]+>", "", e.get("summary", ""))[:300],
                    "link": e.get("link", ""),
                    "published": e.get("published", ""),
                })
        except Exception as ex:
            errors.append(f"{name}: {ex}")
    df = pd.DataFrame(rows).drop_duplicates("title") if rows else pd.DataFrame(
        columns=["feed", "title", "summary", "link", "published"])
    return df, errors


def match_news(news: pd.DataFrame, keywords: list[str]) -> pd.DataFrame:
    if news.empty or not keywords:
        return news.iloc[0:0]
    pat = re.compile(r"\b(?:" + "|".join(re.escape(k) for k in keywords if len(k) > 2) + r")\b", re.I)
    text = news["title"].fillna("") + " " + news["summary"].fillna("")
    return news[text.str.contains(pat)]


# ---------------- InvestingPro CSV ----------------

SYMBOL_COLS = ("symbol", "ticker", "nse symbol", "code")


def read_investingpro_csv(file) -> pd.DataFrame:
    """Load an InvestingPro export and normalise the symbol column to 'symbol'."""
    df = pd.read_csv(file)
    cols = {c.lower().strip(): c for c in df.columns}
    sym_col = next((cols[c] for c in SYMBOL_COLS if c in cols), None)
    if sym_col is None:
        raise ValueError(f"No symbol column found. Columns: {list(df.columns)}")
    df = df.rename(columns={sym_col: "symbol"})
    df["symbol"] = df["symbol"].astype(str).str.upper().str.replace(r"^(NSE:|BSE:)", "", regex=True).str.strip()
    return df


# ---------------- Global markets (Yahoo Finance via yfinance, optional) ----------------

def fetch_global(tickers: dict[str, str]) -> tuple[pd.DataFrame, list[str]]:
    """Last price and % change vs previous close for global tickers. Needs `pip install yfinance`."""
    try:
        import yfinance as yf
    except ImportError:
        return pd.DataFrame(), ["yfinance is not installed (pip install yfinance)"]
    rows, errors = [], []
    for label, tk in tickers.items():
        try:
            h = yf.Ticker(tk).history(period="5d")["Close"].dropna()
            if len(h) >= 2:
                last, prev = float(h.iloc[-1]), float(h.iloc[-2])
                rows.append({"name": label, "ticker": tk, "last": last, "chg_pct": (last / prev - 1) * 100,
                             "as_of": str(h.index[-1])[:16]})
            else:
                errors.append(f"{label}: no data")
        except Exception as e:
            errors.append(f"{label}: {e}")
    return pd.DataFrame(rows), errors
