"""NSE public data used by the win-rate panel: corporate announcements (filings), block and bulk deals,
and the event calendar (results and board meetings).

These are the JSON endpoints behind nseindia.com's own pages. NSE has no official public API: it needs
a browser-like request with cookies from its home page, and it often refuses cloud servers. Every call
here is best-effort and returns empty data with an error note instead of raising.
Read-only. Nothing is sent to NSE except the page requests.
"""

from __future__ import annotations

import datetime as dt

import requests

BASE = "https://www.nseindia.com"
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                   "Chrome/131.0 Safari/537.36"),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-IN,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}
TIMEOUT = 12


class NSE:
    def __init__(self):
        self.s = requests.Session()
        self.s.headers.update(HEADERS)
        self.ready = False

    def _warm(self):
        if not self.ready:
            self.s.get(BASE, timeout=TIMEOUT)
            self.ready = True

    def get(self, path: str, params: dict | None = None):
        self._warm()
        r = self.s.get(f"{BASE}{path}", params=params, timeout=TIMEOUT)
        if r.status_code in (401, 403):   # cookies expired: warm up once more
            self.ready = False
            self._warm()
            r = self.s.get(f"{BASE}{path}", params=params, timeout=TIMEOUT)
        r.raise_for_status()
        return r.json()


def _date(s: str | None) -> dt.date | None:
    for fmt in ("%d-%b-%Y", "%d-%b-%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return dt.datetime.strptime(str(s).strip(), fmt).date()
        except (TypeError, ValueError):
            continue
    return None


def announcements(symbols: list[str], days: int = 2) -> tuple[dict[str, list[dict]], list[str]]:
    """{symbol: [filings from the last `days` days]}"""
    nse, out, errs = NSE(), {}, []
    since = dt.date.today() - dt.timedelta(days=days)
    for sym in symbols:
        try:
            rows = nse.get("/api/corporate-announcements", {"index": "equities", "symbol": sym}) or []
            if isinstance(rows, dict):
                rows = rows.get("data") or []
            keep = []
            for r in rows:
                d = _date(r.get("an_dt") or r.get("sort_date"))
                if d is None or d >= since:
                    keep.append({"desc": r.get("desc", ""), "attchmntText": r.get("attchmntText", ""),
                                 "date": str(d) if d else "", "link": r.get("attchmntFile", "")})
            out[sym] = keep[:10]
        except Exception as e:
            errs.append(f"NSE filings {sym}: {e}")
            if len(errs) >= 2 and not out:   # NSE is refusing this machine: stop early
                break
    return out, errs


def large_deals() -> tuple[dict[str, list[dict]], list[str]]:
    """{symbol: [block and bulk deals from NSE's latest large-deals snapshot]}"""
    try:
        j = NSE().get("/api/snapshot-capital-market-largedeal") or {}
    except Exception as e:
        return {}, [f"NSE block/bulk deals: {e}"]
    out: dict[str, list[dict]] = {}
    for kind, key in (("Block", "BLOCK_DEALS_DATA"), ("Bulk", "BULK_DEALS_DATA")):
        for r in j.get(key) or []:
            sym = str(r.get("symbol", "")).upper()
            out.setdefault(sym, []).append({"kind": kind, "buySell": r.get("buySell", ""),
                                            "qty": r.get("qty") or 0, "price": r.get("watp"),
                                            "client": r.get("clientName", ""), "date": r.get("date", "")})
    return out, []


def event_calendar() -> tuple[dict[str, dt.date], list[str]]:
    """{symbol: next results / board-meeting date} from NSE's event calendar."""
    try:
        rows = NSE().get("/api/event-calendar", {"index": "equities"}) or []
    except Exception as e:
        return {}, [f"NSE event calendar: {e}"]
    out: dict[str, dt.date] = {}
    today = dt.date.today()
    for r in rows if isinstance(rows, list) else rows.get("data", []):
        purpose = f"{r.get('purpose', '')} {r.get('bm_desc', '')}".lower()
        if not any(k in purpose for k in ("result", "financial")):
            continue
        d = _date(r.get("date"))
        sym = str(r.get("symbol", "")).upper()
        if d and d >= today and (sym not in out or d < out[sym]):
            out[sym] = d
    return out, []
