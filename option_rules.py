"""Option trading rules shared by the Best picks section (best_picks.py) and the ATM-options P&L record
(lot_pnl.py / daily_performance.py), so the dashboard and the record always follow the same rules.

Defaults come from research/option_variants.py (62 Upside/Downside picks, 7-16 Dec 2026, 5-minute candles):
  current rule (09:15 open, ATM)                      +Rs 3,753   Rs 61/trade    drawdown -Rs 95,799
  09:45 entry + gap filter + one strike ITM (chosen)  +Rs 82,402  Rs 1,373/trade drawdown -Rs 45,051
Tighter targets (0.5 or 0.75 ATR), a 12:30 time stop, a Nifty-direction filter and requiring full confirmation
all lowered net P&L in that sample, so they are off by default (each can be switched on).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass, replace

import pandas as pd


@dataclass(frozen=True)
class Rules:
    entry_0945: bool = True          # enter at the 30-minute confirmation price (09:45), not the 09:15 open
    only_confirmed: bool = False     # require the 30-minute check to be fully Confirmed
    gap_filter: bool = True          # skip when the opening gap in the bias direction is already > gap_max_atr
    gap_max_atr: float = 0.5
    nifty_filter: bool = False       # skip when Nifty 50 moved against the bias by 09:45
    itm_steps: int = 1               # strikes in the money (0 = ATM)
    t1_atr: float = 1.0
    t2_atr: float = 2.0
    sl_atr: float = 1.0
    time_stop: bool = False          # exit both lots at time_stop_at if Target 1 is not hit
    time_stop_at: dt.time = dt.time(12, 30)
    roll_days: int = 7               # roll to next month's expiry when this many days or fewer are left
    skip_results: bool = True        # skip results day and the day before (NSE event calendar, best effort)

    def label(self) -> str:
        bits = ["09:45 entry" if self.entry_0945 else "09:15 open entry",
                f"T1 {self.t1_atr:g} / T2 {self.t2_atr:g} / SL {self.sl_atr:g} ATR",
                f"{self.itm_steps} strike ITM" if self.itm_steps else "ATM"]
        if self.only_confirmed:
            bits.append("confirmed only")
        if self.gap_filter:
            bits.append(f"skip gap > {self.gap_max_atr:g} ATR")
        if self.nifty_filter:
            bits.append("Nifty filter")
        if self.time_stop:
            bits.append(f"time stop {self.time_stop_at:%H:%M}")
        bits.append(f"roll at {self.roll_days} days")
        if self.skip_results:
            bits.append("skip results days")
        return ", ".join(bits)


DEFAULT = Rules()
# The rule the options record used until 16 Dec 2026, kept for the comparison row in the P&L ledger.
PREVIOUS = Rules(entry_0945=False, gap_filter=False, itm_steps=0, roll_days=3, skip_results=False)


def as_dict(r: Rules) -> dict:
    return asdict(r)


def with_changes(r: Rules, **kw) -> Rules:
    return replace(r, **kw)


def strike(entry: float, side: int, r: Rules) -> float:
    import lot_pnl
    return lot_pnl.atm_strike(entry) - side * r.itm_steps * lot_pnl.strike_step(entry)


def expiry(day: dt.date, r: Rules) -> dt.date:
    """Monthly expiry (last Tuesday), rolled to next month when r.roll_days or fewer calendar days are left."""
    import edge
    exp = edge.monthly_expiry(day)
    if (exp - day).days <= r.roll_days:
        exp = edge.monthly_expiry(exp + dt.timedelta(days=1))
    return exp


def gap_atr(open_: float | None, prev_close: float | None, atr: float | None, side: int) -> float | None:
    """Opening gap in the bias direction, in ATRs (positive = already moved the pick's way)."""
    if not open_ or not prev_close or not atr or not side:
        return None
    return (open_ - prev_close) * side / atr


def nifty_move(nifty_bars: pd.DataFrame | None, day: dt.date, side: int, minutes: int = 30) -> float | None:
    """Nifty 50 % move from the open to the end of the confirmation window, signed by the pick's side."""
    if nifty_bars is None or nifty_bars.empty:
        return None
    n = nifty_bars[nifty_bars.index.date == day]
    end = (dt.datetime.combine(day, dt.time(9, 15)) + dt.timedelta(minutes=minutes)).time()
    n = n[n.index.time < end]
    if n.empty:
        return None
    return (float(n["close"].iloc[-1]) / float(n["open"].iloc[0]) - 1) * 100 * side


def load_nifty_5m() -> pd.DataFrame:
    try:
        import yfinance as yf
        n = yf.download("^NSEI", interval="5m", period="30d", progress=False, auto_adjust=False)
        n.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in n.columns]
        n.index = pd.to_datetime(n.index).tz_convert("Asia/Kolkata").tz_localize(None)
        return n
    except Exception:
        return pd.DataFrame()


def results_calendar() -> dict[str, dt.date]:
    """{symbol: next results / board-meeting date}. NSE only publishes upcoming events, so past days in the
    record are checked against whatever the calendar still lists (best effort)."""
    try:
        import nse_data
        cal, _ = nse_data.event_calendar()
        return cal or {}
    except Exception:
        return {}


def results_near(sym: str, day: dt.date, cal: dict) -> bool:
    d = cal.get(sym)
    return bool(d and (d == day or d == day + dt.timedelta(days=1)
                       or (day.weekday() == 4 and d == day + dt.timedelta(days=3))))


def checks(r: Rules, *, side: int, gap: float | None, confirm_status: str | None, nifty: float | None,
           results: bool) -> dict[str, bool | None]:
    """Each rule's pass (True), fail (False) or not checked (None). Only switched-on rules are listed."""
    out: dict[str, bool | None] = {}
    if r.only_confirmed:
        out["Fully confirmed"] = None if confirm_status in (None, "", "Waiting", "No intraday data") \
            else confirm_status == "Confirmed"
    if r.gap_filter:
        out[f"Gap ≤ {r.gap_max_atr:g} ATR"] = None if gap is None else gap <= r.gap_max_atr
    if r.nifty_filter:
        out["Nifty with the bias"] = None if nifty is None else nifty >= 0
    if r.skip_results:
        out["No results today/tomorrow"] = not results
    return out


def failed(ch: dict) -> list[str]:
    return [k for k, v in ch.items() if v is False]


def summary(ch: dict) -> str:
    if not ch:
        return "-"
    return " · ".join(f"{'✓' if v else '✗' if v is False else '?'} {k}" for k, v in ch.items())
