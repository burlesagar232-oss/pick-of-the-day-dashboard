"""Win-rate tools for the pick of the day: scorecard, ATR exits, entry confirmation, market mood,
news and F&O reads, seasonality and a confidence score that ranks the picks.

Everything here is plain pandas, with no Streamlit, so it can be tested and reused. The page that
shows it is pages_edge.py; NSE filings, block deals and results dates come from nse_data.py.

How a pick becomes a trade plan:
  direction    Upside bias -> Long, Downside bias -> Short. "Either side" takes the side that the first
               15-30 minutes confirm, and has no trade until one side does.
  exits        stop = entry -/+ STOP_ATR x 14-day ATR, target = entry +/- TARGET_ATR x ATR,
               anything still open is closed at 15:15.
  confirmation at 09:15 + window: price on the right side of VWAP, the opening gap holds, and volume so far
               is at least a normal share of the day's average volume.
  mood         India VIX, the GIFT Nifty gap, FII/DII cash flows, the S&P 500 and the Nifty's own move
               decide how many picks to take and how big.
  confidence   0-100, starting at 50: research and live signals, news (headlines, NSE filings, block and
               bulk deals, priced-in check), confirmation, mood, F&O (OI buildup, PCR, max pain),
               seasonality and the scorecard's own record for the sector and bias.

The scorecard replays every logged pick on that day's candles with the same rules, so the win rate
shown is measured, not assumed. A screening aid, not advice.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
OPEN, EXIT = dt.time(9, 15), dt.time(15, 15)
STOP_ATR, TARGET_ATR = 1.0, 1.5
CONFIRM_MIN = 30
COST_PCT = 0.10                 # brokerage, STT, slippage for a round trip, in % of entry
MIN_CONFIDENCE = 55
OPEN_VOL_SHARE = {15: 0.12, 30: 0.20}   # typical share of the day's volume traded in the first N minutes
SCORECARD_FILE = Path(__file__).with_name("scorecard.json")
HISTORY_FILE = Path(__file__).with_name("pick_history.json")
LOG_UNTIL = dt.time(10, 0)      # a day's record keeps updating until this time, then it is frozen


def direction_of(bias: str) -> int:
    b = (bias or "").lower()
    return 1 if "upside" in b else -1 if "downside" in b else 0


def side_name(d: int) -> str:
    return "Long" if d > 0 else "Short" if d < 0 else "No side yet"


def clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def atr(daily: pd.DataFrame | None, n: int = 14) -> float | None:
    if daily is None or len(daily) < 3:
        return None
    pc = daily["close"].shift()
    tr = pd.concat([daily["high"] - daily["low"], (daily["high"] - pc).abs(), (daily["low"] - pc).abs()],
                   axis=1).max(axis=1).dropna()
    return float(tr.tail(n).mean()) if not tr.empty else None


def levels(entry: float, a: float, d: int, stop_atr: float = STOP_ATR, target_atr: float = TARGET_ATR) -> dict:
    """ATR stop and target for a long (d=1) or short (d=-1) entry."""
    stop = entry - d * stop_atr * a
    tgt = entry + d * target_atr * a
    return {"entry": round(entry, 2), "stop": round(stop, 2), "target": round(tgt, 2),
            "risk": round(abs(entry - stop), 2), "rr": round(target_atr / stop_atr, 2)}


def position_size(risk_rupees: float, entry: float, stop: float, size_mult: float = 1.0) -> int:
    per = abs(entry - stop)
    return int(max(0, math.floor(risk_rupees * size_mult / per))) if per > 0 else 0


# ---------------- 2. entry confirmation ----------------

def _vwap(day: pd.DataFrame) -> pd.Series:
    if "vwap" in day:
        return day["vwap"]
    tp = (day["high"] + day["low"] + day["close"]) / 3
    vol = day["volume"].fillna(0)
    if vol.sum() <= 0:
        return tp.expanding().mean()
    return (tp * vol).cumsum() / vol.cumsum().replace(0, np.nan)


@dataclass
class Confirmation:
    status: str = "No intraday data"      # Confirmed / Partly confirmed / Not confirmed / Waiting / No intraday data
    side: int = 0                          # side that was checked (or found, for Either side)
    price: float | None = None             # close of the last bar in the window: the confirmed entry
    time: str | None = None
    checks: dict = field(default_factory=dict)   # name -> True / False / None (no data)
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == "Confirmed"


def _check_side(win: pd.DataFrame, d: int, prev_close: float | None, avg_vol: float | None,
                window: int) -> dict:
    o = float(win["open"].iloc[0])
    last = float(win["close"].iloc[-1])
    vw = float(_vwap(win).iloc[-1]) if not win.empty else np.nan
    checks = {}
    checks["Holds VWAP"] = None if np.isnan(vw) else bool((last > vw) if d > 0 else (last < vw))
    if prev_close:
        gap = (o / prev_close - 1) * 100
        if d > 0:
            if gap > 0.25:      # gap up must not be filled
                ok = float(win["low"].min()) > prev_close and last >= o * 0.997
            elif gap < -0.25:   # gap down must be bought back above the open
                ok = last > o
            else:
                ok = last > o
        else:
            if gap < -0.25:
                ok = float(win["high"].max()) < prev_close and last <= o * 1.003
            elif gap > 0.25:
                ok = last < o
            else:
                ok = last < o
        checks["Gap holds" if abs(gap) > 0.25 else "Moves away from open"] = bool(ok)
    else:
        checks["Moves away from open"] = bool((last > o) if d > 0 else (last < o))
    vol = float(win["volume"].fillna(0).sum())
    if avg_vol and vol > 0:
        need = avg_vol * OPEN_VOL_SHARE.get(window, window / 150)
        checks["Volume above normal"] = bool(vol >= need)
    else:
        checks["Volume above normal"] = None
    return checks


def confirm(day: pd.DataFrame | None, bias_dir: int, prev_close: float | None, avg_vol: float | None,
            now: dt.datetime | None = None, window: int = CONFIRM_MIN) -> Confirmation:
    """Check the first `window` minutes of a session. `day` holds that session's candles (IST, naive index).
    bias_dir 0 (Either side) tries both sides and keeps the one that passes."""
    if day is None or day.empty:
        return Confirmation()
    session = day.index[-1].date()
    end = (dt.datetime.combine(session, OPEN) + dt.timedelta(minutes=window)).time()
    win = day[day.index.time < end]
    after = day[day.index.time >= end]
    now = now or dt.datetime.now(IST).replace(tzinfo=None)
    done = not after.empty or session < now.date() or now.time() >= end
    if win.empty:
        return Confirmation("Waiting", bias_dir, notes=[f"Opening window ends at {end:%H:%M} IST."])
    if not done:
        return Confirmation("Waiting", bias_dir, notes=[f"Checks run at {end:%H:%M} IST."])
    price, at = float(win["close"].iloc[-1]), f"{end:%H:%M}"

    def grade(ch: dict) -> str:
        vals = [v for v in ch.values() if v is not None]
        if ch.get("Holds VWAP") is False:
            return "Not confirmed"
        if all(vals):
            return "Confirmed"
        return "Partly confirmed" if sum(vals) >= len(vals) - 1 else "Not confirmed"

    if bias_dir:
        ch = _check_side(win, bias_dir, prev_close, avg_vol, window)
        return Confirmation(grade(ch), bias_dir, price, at, ch)
    best = None
    for d in (1, -1):
        ch = _check_side(win, d, prev_close, avg_vol, window)
        g = grade(ch)
        if g == "Confirmed":
            return Confirmation(g, d, price, at, ch, [f"Either side: the {side_name(d).lower()} side confirmed."])
        if best is None or (g == "Partly confirmed" and best.status != "Partly confirmed"):
            best = Confirmation(g, 0, price, at, ch)
    best.notes.append("Either side: neither side confirmed, so no trade.")
    best.status = "Not confirmed"
    return best


# ---------------- 3. market mood ----------------

def market_mood(vix: float | None = None, vix_chg: float | None = None, gift_gap: float | None = None,
                fii: float | None = None, dii: float | None = None, spx_chg: float | None = None,
                nifty_chg: float | None = None) -> dict:
    """Risk-off points from India VIX, the GIFT Nifty gap (%), FII/DII net cash (Rs cr), the S&P 500's last
    move and the Nifty's move today. More points -> fewer and smaller picks, and longs need more proof."""
    pts, why = 0, []
    if vix is not None:
        if vix >= 20:
            pts += 2; why.append(f"India VIX high at {vix:.1f}")
        elif vix >= 16:
            pts += 1; why.append(f"India VIX elevated at {vix:.1f}")
        elif vix < 12.5:
            pts -= 1; why.append(f"India VIX calm at {vix:.1f}")
    if vix_chg is not None and vix_chg >= 5:
        pts += 1; why.append(f"VIX up {vix_chg:.1f}% today")
    if gift_gap is not None:
        if gift_gap <= -0.7:
            pts += 2; why.append(f"GIFT Nifty points to a {gift_gap:+.2f}% gap down")
        elif gift_gap <= -0.3:
            pts += 1; why.append(f"GIFT Nifty points to a {gift_gap:+.2f}% weak start")
        elif gift_gap >= 0.3:
            pts -= 1; why.append(f"GIFT Nifty points to a {gift_gap:+.2f}% firm start")
    if fii is not None:
        if fii <= -2000:
            pts += 1; why.append(f"FIIs sold Rs {abs(fii):,.0f} cr")
        elif fii >= 1500:
            pts -= 1; why.append(f"FIIs bought Rs {fii:,.0f} cr")
    if fii is not None and dii is not None and fii + dii <= -1500:
        pts += 1; why.append(f"FII + DII net Rs {fii + dii:,.0f} cr")
    if spx_chg is not None:
        if spx_chg <= -1:
            pts += 1; why.append(f"S&P 500 {spx_chg:+.1f}%")
        elif spx_chg >= 0.7:
            pts -= 1; why.append(f"S&P 500 {spx_chg:+.1f}%")
    if nifty_chg is not None:
        if nifty_chg <= -0.8:
            pts += 1; why.append(f"Nifty {nifty_chg:+.2f}% today")
        elif nifty_chg >= 0.8:
            pts -= 1; why.append(f"Nifty {nifty_chg:+.2f}% today")
    if pts >= 4:
        m = dict(label="Risk-off", color="red", max_picks=1, size=0.25, long_adj=-12, short_adj=5)
    elif pts >= 2:
        m = dict(label="Cautious", color="orange", max_picks=2, size=0.5, long_adj=-6, short_adj=2)
    elif pts <= -2:
        m = dict(label="Risk-on", color="green", max_picks=3, size=1.0, long_adj=4, short_adj=-4)
    else:
        m = dict(label="Neutral", color="blue", max_picks=3, size=1.0, long_adj=0, short_adj=0)
    m.update(points=pts, reasons=why or ["No strong risk signal"])
    return m


# ---------------- 5. news: filings, deals, priced in ----------------

FILING_POS = ("order", "contract", "award", "acquisition", "acquire", "buyback", "buy-back", "bonus",
              "dividend", "approval", "approved", "usfda", "launch", "capacity", "expansion", "upgrade",
              "record date", "allotment of", "fund raising", "partnership", "agreement")
FILING_NEG = ("resign", "resignation", "penalty", "fine", "show cause", "sebi order", "litigation",
              "fire", "shutdown", "default", "downgrade", "pledge", "invocation", "fraud", "raid", "search",
              "warning letter", "import alert", "observations", "suspension", "insolvency", "forensic")
ROUTINE = ("trading window", "newspaper", "compliance certificate", "investor meet", "analyst",
           "loss of share certificate", "duplicate", "esop", "esos", "copy of", "intimation of record date")


def filing_score(rows: list[dict]) -> tuple[float, list[str]]:
    """Score NSE announcements (desc + subject text) from -2 to +2. Routine filings count zero."""
    s, notes = 0.0, []
    for r in rows or []:
        t = f"{r.get('desc', '')} {r.get('attchmntText', '') or r.get('subject', '')}".lower()
        if any(k in t for k in ROUTINE):
            continue
        p = sum(k in t for k in FILING_POS)
        n = sum(k in t for k in FILING_NEG)
        if p or n:
            v = 1 if p > n else -1 if n > p else 0
            s += v
            if v:
                notes.append(("+ " if v > 0 else "- ") + str(r.get("desc") or "")[:70])
    return clip(s, -2, 2), notes[:3]


def deal_score(deals: list[dict]) -> tuple[float, list[str]]:
    """Net of block and bulk deals in the stock: buys +, sells -, capped at +/-1.5."""
    buy = sum(float(d.get("qty") or 0) for d in deals if str(d.get("buySell", "")).upper().startswith("B"))
    sell = sum(float(d.get("qty") or 0) for d in deals if str(d.get("buySell", "")).upper().startswith("S"))
    if buy + sell <= 0:
        return 0.0, []
    net = (buy - sell) / (buy + sell)
    note = f"Block/bulk deals: {buy:,.0f} bought, {sell:,.0f} sold"
    return round(clip(net * 1.5, -1.5, 1.5), 2), [note]


def priced_in(daily: pd.DataFrame | None, d: int, a: float | None, gap_pct: float | None = None,
              session: dt.date | None = None) -> tuple[bool, str]:
    """A move in the pick's direction over the last two sessions of 2+ ATRs, or an opening gap of 1+ ATR,
    means much of the news is already in the price."""
    if daily is None or len(daily) < 4 or not a or not d:
        return False, ""
    prior = daily[pd.to_datetime(daily.index).date < session] if session else daily
    if len(prior) < 3:
        return False, ""
    c = prior["close"]
    move = float(c.iloc[-1] - c.iloc[-3])
    if d * move >= 2 * a:
        return True, f"Already moved {move / a * d:+.1f} ATR in the pick's direction over 2 sessions"
    if gap_pct is not None:
        gap_atr = gap_pct / 100 * float(c.iloc[-1]) / a
        if d * gap_atr >= 1:
            return True, f"Opened with a {gap_pct:+.2f}% gap ({gap_atr * d:.1f} ATR) in the pick's direction"
    return False, ""


# ---------------- 6. F&O ----------------

def oi_buildup(price_chg: float | None, oi_chg_pct: float | None) -> tuple[str, float]:
    if price_chg is None or oi_chg_pct is None:
        return "n/a", 0.0
    if abs(oi_chg_pct) < 1:
        return "Little OI change", 0.0
    if price_chg > 0 and oi_chg_pct > 0:
        return "Long buildup", 1.0
    if price_chg < 0 and oi_chg_pct > 0:
        return "Short buildup", -1.0
    if price_chg > 0 and oi_chg_pct < 0:
        return "Short covering", 0.5
    return "Long unwinding", -0.5


def fno_read(price_chg: float | None, oi_chg_pct: float | None, pcr: float | None, max_pain: float | None,
             spot: float | None, ce_chg_oi: float | None = None, pe_chg_oi: float | None = None,
             expiry_week: bool = False) -> dict:
    """Returns a score from -2.5 to +2.5 (positive = bullish) and notes."""
    label, s = oi_buildup(price_chg, oi_chg_pct)
    notes = [f"Futures: {label}" + (f" (OI {oi_chg_pct:+.1f}%)" if oi_chg_pct is not None else "")]
    if pcr is not None:
        if pcr >= 1.3:
            s += 0.5; notes.append(f"PCR {pcr:.2f}: heavy put writing (support)")
        elif pcr <= 0.7:
            s -= 0.5; notes.append(f"PCR {pcr:.2f}: heavy call writing (cap)")
        else:
            notes.append(f"PCR {pcr:.2f}: neutral")
    if ce_chg_oi is not None and pe_chg_oi is not None and (abs(ce_chg_oi) + abs(pe_chg_oi)) > 0:
        if pe_chg_oi > 1.5 * max(ce_chg_oi, 1):
            s += 0.5; notes.append("Fresh put writing outpaces calls today")
        elif ce_chg_oi > 1.5 * max(pe_chg_oi, 1):
            s -= 0.5; notes.append("Fresh call writing outpaces puts today")
    if max_pain and spot:
        dist = (spot / max_pain - 1) * 100
        notes.append(f"Max pain {max_pain:,.0f} ({dist:+.1f}% away)")
        if expiry_week and abs(dist) >= 2:   # expiry week: price tends to drift toward max pain
            s += -0.5 if dist > 0 else 0.5
    return {"label": label, "score": clip(s, -2.5, 2.5), "notes": notes}


# ---------------- 8. seasonality ----------------

RESULT_SEASONS = ((1, 10, 2, 15), (4, 10, 5, 20), (7, 10, 8, 15), (10, 10, 11, 15))


def in_results_season(d: dt.date) -> bool:
    for m1, d1, m2, d2 in RESULT_SEASONS:
        if dt.date(d.year, m1, d1) <= d <= dt.date(d.year, m2, d2):
            return True
    return False


def last_tuesday(y: int, m: int) -> dt.date:
    d = dt.date(y + (m == 12), m % 12 + 1, 1) - dt.timedelta(days=1)
    return d - dt.timedelta(days=(d.weekday() - 1) % 7)


def monthly_expiry(d: dt.date) -> dt.date:
    e = last_tuesday(d.year, d.month)
    if e < d:
        nm = d.replace(day=28) + dt.timedelta(days=4)
        e = last_tuesday(nm.year, nm.month)
    return e


def month_stats(daily: pd.DataFrame | None, month: int) -> dict | None:
    """The stock's return in this calendar month for each past year."""
    if daily is None or len(daily) < 300:
        return None
    c = daily["close"].copy()
    c.index = pd.to_datetime(c.index)
    m = c.resample("ME").last().pct_change().dropna() * 100
    m = m[m.index.month == month]
    if len(m) < 3:
        return None
    return {"years": int(len(m)), "avg %": round(float(m.mean()), 2), "up %": round(float((m > 0).mean() * 100))}


def expiry_week_stats(daily: pd.DataFrame | None) -> dict | None:
    """Average daily move and up-day share in monthly-expiry weeks vs other weeks (last 3 years)."""
    if daily is None or len(daily) < 250:
        return None
    c = daily["close"].copy()
    c.index = pd.to_datetime(c.index)
    r = c.pct_change().dropna() * 100
    r = r[r.index >= r.index[-1] - pd.Timedelta(days=3 * 365)]
    exp = pd.Series([monthly_expiry(x.date()) for x in r.index], index=r.index)
    days_to = pd.Series([(e - x.date()).days for e, x in zip(exp, r.index)], index=r.index)
    ew = r[days_to <= 6]
    if len(ew) < 20:
        return None
    return {"exp-week avg %": round(float(ew.mean()), 2), "exp-week up %": round(float((ew > 0).mean() * 100)),
            "exp-week range %": round(float(ew.abs().mean()), 2), "other range %": round(float(r[days_to > 6].abs().mean()), 2)}


def seasonality_read(daily: pd.DataFrame | None, d: int, today: dt.date, results_date: dt.date | None) -> dict:
    s, notes = 0.0, []
    ms = month_stats(daily, today.month)
    if ms:
        notes.append(f"{today:%B}: avg {ms['avg %']:+.1f}%, up in {ms['up %']}% of {ms['years']} years")
        if d:
            aligned_up = ms["up %"] if d > 0 else 100 - ms["up %"]
            if aligned_up >= 65 and d * ms["avg %"] > 0:
                s += 5
            elif aligned_up <= 35 and d * ms["avg %"] < 0:
                s -= 5
    exp = monthly_expiry(today)
    exp_week = (exp - today).days <= 6
    if exp_week:
        notes.append(f"Expiry week (monthly F&O expiry {exp:%a %d %b})")
        es = expiry_week_stats(daily)
        if es and es["exp-week range %"] > 1.2 * es["other range %"]:
            notes.append(f"Moves {es['exp-week range %']:.1f}% a day in expiry weeks vs {es['other range %']:.1f}%: wider swings")
            s -= 2
    if results_date is not None:
        days = (results_date - today).days
        if 0 <= days <= 2:
            s -= 8
            notes.append(f"Results / board meeting {results_date:%a %d %b}: event risk, stops may gap")
        elif 0 <= days <= 10:
            notes.append(f"Results due {results_date:%d %b}")
    elif in_results_season(today):
        notes.append("Results season: check the results date before holding")
    return {"score": s, "notes": notes, "expiry_week": exp_week, "expiry": exp}


# ---------------- 7. confidence ----------------

def trend_dir(daily: pd.DataFrame | None, session: dt.date | None = None) -> int:
    if daily is None or len(daily) < 55:
        return 0
    c = daily["close"]
    if session is not None:
        c = c[pd.to_datetime(c.index).date < session]
    if len(c) < 55:
        return 0
    last, ma20, ma50 = float(c.iloc[-1]), float(c.rolling(20).mean().iloc[-1]), float(c.rolling(50).mean().iloc[-1])
    r20 = last / float(c.iloc[-21]) - 1
    if last > ma20 > ma50 and r20 > 0:
        return 1
    if last < ma20 < ma50 and r20 < 0:
        return -1
    return 0


def confidence(d: int, parts: dict) -> tuple[int, list[tuple[str, float]]]:
    """parts: named point adjustments already signed for the trade direction. Returns (0-100, breakdown)."""
    items = [(k, round(float(v), 1)) for k, v in parts.items() if v]
    score = 50 + sum(v for _, v in items)
    if not d:
        score = min(score, 45)
    return int(round(clip(score, 0, 100))), sorted(items, key=lambda x: -abs(x[1]))


def history_adjust(stats: pd.DataFrame | None, sector: str, bias_group: str, min_n: int = 5) -> tuple[float, list[str]]:
    """Scorecard feedback: sectors and bias groups that keep losing get marked down."""
    if stats is None or stats.empty:
        return 0.0, []
    adj, notes = 0.0, []
    for kind, key in (("Sector", sector), ("Bias", bias_group)):
        row = stats[(stats["Group"] == kind) & (stats["Value"] == key)]
        if row.empty:
            continue
        n, wr = int(row["Trades"].iloc[0]), float(row["Win rate %"].iloc[0])
        if n < min_n:
            continue
        if wr < 40:
            adj -= 8; notes.append(f"{kind} {key}: {wr:.0f}% wins in {n} trades (dropped)")
        elif wr > 60:
            adj += 4; notes.append(f"{kind} {key}: {wr:.0f}% wins in {n} trades")
    return adj, notes


# ---------------- 1. scorecard ----------------

def bias_group(bias: str) -> str:
    b = (bias or "").lower()
    return "Upside" if "upside" in b else "Downside" if "downside" in b else "Either side"


def load_scorecard(path: Path = SCORECARD_FILE) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"records": []}


def save_scorecard(sc: dict, path: Path = SCORECARD_FILE) -> None:
    try:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(sc, indent=1, default=str), encoding="utf-8")
        tmp.replace(path)
    except OSError:
        pass


def upsert_records(sc: dict, rows: list[dict], now: dt.datetime) -> int:
    """Log today's plan. A day's records keep updating until LOG_UNTIL, then they are frozen, so the
    scorecard measures what the dashboard said in the morning. Confirmation fields are kept once set."""
    have = {(r["date"], r["symbol"]): r for r in sc.setdefault("records", [])}
    n = 0
    for row in rows:
        k = (row["date"], row["symbol"])
        old = have.get(k)
        if old is None:
            row = dict(row, logged_at=now.strftime("%Y-%m-%d %H:%M"), late=now.time() > LOG_UNTIL)
            sc["records"].append(row); have[k] = row; n += 1
        elif not old.get("frozen") and old.get("result") is None:
            if now.time() > LOG_UNTIL and not old.get("late"):
                old["frozen"] = True
                continue
            for f in ("confirm_price", "confirm_time"):
                if old.get(f) is not None:
                    row.pop(f, None)
            old.update(row); n += 1
    return n


def _session_bars(intra: pd.DataFrame | None, day: dt.date) -> pd.DataFrame | None:
    if intra is None or intra.empty:
        return None
    d = intra[(intra.index.date == day) & (intra.index.time >= OPEN) & (intra.index.time < dt.time(15, 30))]
    return d if len(d) >= 10 else None


def _walk(bars: pd.DataFrame, d: int, entry: float, stop: float, tgt: float) -> tuple[float, str]:
    """Walk candles after entry. A bar touching both stop and target counts as the stop."""
    for ts, c in bars.iterrows():
        if ts.time() >= EXIT:
            return float(c["open"]), "Closed 15:15"
        hit_s = (c["low"] <= stop) if d > 0 else (c["high"] >= stop)
        hit_t = (c["high"] >= tgt) if d > 0 else (c["low"] <= tgt)
        if hit_s:
            return stop, "Stop"
        if hit_t:
            return tgt, "Target"
    return float(bars["close"].iloc[-1]) if not bars.empty else entry, "Closed"


def evaluate(rec: dict, daily: pd.DataFrame | None, intra: pd.DataFrame | None,
             stop_atr: float = STOP_ATR, target_atr: float = TARGET_ATR, window: int = CONFIRM_MIN) -> dict | None:
    """Replay one logged pick on its session. Returns result fields, or None if the data is not in yet.
    raw:       enter at the open in the pick's direction (Either side picks have none)
    confirmed: enter at the end of the confirmation window only if confirmed (Either side takes the side
               that confirmed)."""
    day = dt.date.fromisoformat(rec["date"])
    if daily is None or daily.empty:
        return None
    idx = pd.to_datetime(daily.index).date
    if day not in set(idx):
        return None
    bar = daily[idx == day].iloc[0]
    prior = daily[idx < day]
    a = atr(prior)
    if not a:
        return None
    prev_close = float(prior["close"].iloc[-1])
    avg_vol = float(prior["volume"].tail(20).mean()) if "volume" in prior else None
    out = {"atr": round(a, 2), "open": float(bar["open"]), "close": float(bar["close"])}
    d0 = direction_of(rec.get("bias", ""))
    bars = _session_bars(intra, day)
    # raw entry at the open
    if d0:
        lv = levels(float(bar["open"]), a, d0, stop_atr, target_atr)
        if bars is not None:
            px, how = _walk(bars, d0, lv["entry"], lv["stop"], lv["target"])
        else:
            hit_s = (bar["low"] <= lv["stop"]) if d0 > 0 else (bar["high"] >= lv["stop"])
            hit_t = (bar["high"] >= lv["target"]) if d0 > 0 else (bar["low"] <= lv["target"])
            px, how = (lv["stop"], "Stop") if hit_s else (lv["target"], "Target") if hit_t else (float(bar["close"]), "Closed")
        out["raw_ret"] = round(d0 * (px / lv["entry"] - 1) * 100 - COST_PCT, 2)
        out["raw_exit"] = how
    else:
        out["raw_ret"], out["raw_exit"] = None, "No side"
    # confirmed entry
    if bars is not None:
        cf = confirm(bars, d0, prev_close, avg_vol, now=dt.datetime.combine(day, dt.time(16, 0)), window=window)
        out["confirm"] = cf.status
        out["checks"] = cf.checks
        if cf.ok and cf.side:
            lv = levels(cf.price, a, cf.side, stop_atr, target_atr)
            end = (dt.datetime.combine(day, OPEN) + dt.timedelta(minutes=window)).time()
            px, how = _walk(bars[bars.index.time >= end], cf.side, lv["entry"], lv["stop"], lv["target"])
            out["conf_ret"] = round(cf.side * (px / lv["entry"] - 1) * 100 - COST_PCT, 2)
            out["conf_exit"], out["conf_side"] = how, side_name(cf.side)
        else:
            out["conf_ret"], out["conf_exit"] = None, "No entry"
    else:
        out["confirm"], out["conf_ret"], out["conf_exit"] = "No intraday data", None, "n/a"
    out["result"] = "done"
    return out


def stats_table(records: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(summary of strategies, per-group table for the confirmed-or-raw result)."""
    df = pd.DataFrame([r for r in records if r.get("result") == "done"])
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    def line(name, s, rs=None):
        s = s.dropna()
        if s.empty:
            return {"Rule": name, "Trades": 0, "Win rate %": None, "Net P&L ₹": None, "Avg P&L ₹": None,
                    "Avg %": None, "Total %": None}
        rs = rs.reindex(s.index).dropna() if rs is not None else pd.Series(dtype=float)
        return {"Rule": name, "Trades": int(len(s)), "Win rate %": round(float((s > 0).mean() * 100), 1),
                "Net P&L ₹": round(float(rs.sum()), 0) if len(rs) else None,
                "Avg P&L ₹": round(float(rs.mean()), 0) if len(rs) else None,
                "Avg %": round(float(s.mean()), 2), "Total %": round(float(s.sum()), 2)}

    top = df["top"].fillna(False).astype(bool) if "top" in df else pd.Series(False, index=df.index)
    logged = df["source"].fillna("") == "dashboard" if "source" in df else pd.Series(False, index=df.index)
    if "late" in df:
        logged &= ~df["late"].fillna(False).astype(bool)
    conf = df["conf_ret"] if "conf_ret" in df else pd.Series(dtype=float)
    raw_rs = df["raw_rs"] if "raw_rs" in df else None
    conf_rs = df["conf_rs"] if "conf_rs" in df else None
    summary = pd.DataFrame([
        line("Every research pick, entered at the open", df["raw_ret"], raw_rs),
        line("Only picks the first 30 minutes confirmed", conf, conf_rs),
        line("Top-ranked picks (dashboard log), at the open", df.loc[top & logged, "raw_ret"], raw_rs),
        line("Top-ranked and confirmed", conf[top & logged] if not conf.empty else conf, conf_rs),
    ])
    df["best"] = conf.where(conf.notna(), df["raw_ret"]) if not conf.empty else df["raw_ret"]
    df["bias group"] = df["bias"].map(bias_group)
    rows = []
    for kind, col in (("Sector", "sector"), ("Bias", "bias group"), ("Confirmation", "confirm")):
        if col not in df:
            continue
        for val, g in df.groupby(col):
            s = g["raw_ret"].dropna()
            if s.empty:
                continue
            rs = g["raw_rs"].dropna() if "raw_rs" in g else pd.Series(dtype=float)
            rows.append({"Group": kind, "Value": val, "Trades": int(len(s)),
                         "Win rate %": round(float((s > 0).mean() * 100), 1),
                         "Net P&L ₹": round(float(rs.sum()), 0) if len(rs) else None,
                         "Avg %": round(float(s.mean()), 2)})
    return summary, pd.DataFrame(rows)
