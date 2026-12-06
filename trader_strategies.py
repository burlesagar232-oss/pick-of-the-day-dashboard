"""Rule-based setups modelled on the published methods of well-known traders.

IMPORTANT: every strategy here is a published interpretation of that trader's method, coded from
books, interviews and widely circulated summaries. None of them is the trader's exact system, and
none is endorsed by the trader. Parameters are defaults you can change in the app.

Each strategy turns daily (or intraday) OHLCV bars into *orders for the next bar*:

  kind "stop"         buy-stop / sell-stop at `trigger` (a gap through the trigger fills at the open)
  kind "open_offset"  trigger is the next bar's open +/- `offset` (Crabel's "stretch"); stop is the
                      open -/+ `stop_offset`
  kind "reclaim"      the next bar must trade beyond `trigger` and then come back through it
                      (Raschke's 80-20); fill at `trigger`, stop at that bar's extreme

`simulate()` replays those orders with stops, R-multiple targets, optional trailing exits and a
maximum holding period, and returns trades in the same columns as backtest.simulate(), so
backtest.metrics() and the existing Backtest page work on them unchanged.

Daily bars cannot show the order of events inside a bar, so when a bar touches both the stop and
the entry or target, the stop is counted first (conservative).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

import backtest as bt

DISCLAIMER = ("Published interpretation of this trader's method, coded from public sources. "
              "Not the trader's exact system and not endorsed by them. A screening aid, not advice.")


@dataclass(frozen=True)
class Strategy:
    key: str
    trader: str
    name: str
    timeframe: str          # "Intraday" or "Swing"
    rules: tuple[str, ...]
    source: str
    defaults: dict
    long_only: bool = False

    @property
    def label(self) -> str:
        return f"{self.trader}: {self.name}"


STRATEGIES: dict[str, Strategy] = {s.key: s for s in [
    Strategy(
        "crabel_nr7", "Toby Crabel", "NR7 opening range breakout", "Intraday",
        ("Setup: yesterday's high-low range was the narrowest of the last 7 days (NR7), optionally also an "
         "inside day. Narrow days tend to be followed by range expansion.",
         "Entry: buy at today's open + stretch, or sell short at the open - stretch. Stretch is the 10-day "
         "average of the smaller of (high - open) and (open - low).",
         "Stop: the other side (open -/+ stretch). Exit at the close of the day, or earlier at the target."),
        "T. Crabel, Day Trading with Short Term Price Patterns and Opening Range Breakout (1990)",
        {"filter": "NR7", "hold": 1, "target_r": None}),
    Strategy(
        "holy_grail", "Linda Raschke", "Holy Grail (ADX pullback to 20 EMA)", "Intraday",
        ("Setup: ADX(14) above 30 shows a strong trend; +DI above -DI for longs (below for shorts).",
         "Trigger: the first pullback that touches the 20-period EMA. Buy above that bar's high "
         "(sell below its low in a downtrend).",
         "Stop: the pullback low (high). Target: the recent swing high (low) of the last 20 bars, or 2R "
         "if that is too close."),
        "L. Raschke & L. Connors, Street Smarts (1995)",
        {"adx_min": 30.0, "hold": 5, "target_r": 2.0}),
    Strategy(
        "r80_20", "Linda Raschke", "80-20 reversal", "Intraday",
        ("Setup: yesterday opened in the top 20% of its range and closed in the bottom 20% (long setup), "
         "or opened in the bottom 20% and closed in the top 20% (short setup).",
         "Trigger: today trades below yesterday's low and then comes back above it: buy there. Short is "
         "the mirror image around yesterday's high.",
         "Stop: today's low (high) before the reversal. Exit at the close of the day or at 2R."),
        "L. Raschke & L. Connors, Street Smarts (1995)",
        {"hold": 1, "target_r": 2.0}),
    Strategy(
        "minervini_vcp", "Mark Minervini", "Trend Template + VCP breakout", "Swing",
        ("Trend Template: price above the 50, 150 and 200 day averages; 50 > 150 > 200; the 200-day "
         "rising for a month; price at least 30% above its 52-week low and within 25% of its 52-week high.",
         "VCP: over the last ~60 days the pullbacks get smaller (e.g. 20% → 10% → 5%) and volume dries "
         "up (10-day average below the 50-day).",
         "Entry: buy-stop at the pivot (high of the last contraction). Stop: the contraction low, never "
         "more than 8% below entry. Target 3R, or exit after 30 days."),
        "M. Minervini, Trade Like a Stock Market Wizard (2013)",
        {"hold": 30, "target_r": 3.0, "max_stop_pct": 8.0, "max_last_depth": 12.0}, long_only=True),
    Strategy(
        "turtle", "Richard Dennis's Turtle Traders", "Donchian breakout", "Swing",
        ("Entry: buy on a break of the 20-day high (System 1) or 55-day high (System 2); sell short on a "
         "break of the matching low.",
         "Stop: 2N from entry, where N is the 20-day average true range.",
         "Exit: on a break of the opposite 10-day extreme (System 1) or 20-day extreme (System 2)."),
        "C. Faith, Way of the Turtle (2007); 'The Original Turtle Trading Rules' (public PDF)",
        {"lookback": 20, "exit_n": 10, "n_stop": 2.0, "near_n": 0.5, "hold": 120, "target_r": None}),
    Strategy(
        "darvas", "Nicolas Darvas", "Box breakout", "Swing",
        ("Setup: the stock makes a new 52-week high. The box top is a high that is not exceeded for the "
         "next 3 days; the box bottom is the low after it that holds for 3 days.",
         "Entry: buy-stop just above the box top (Darvas also wanted rising volume on the breakout).",
         "Stop: just below the box bottom, raised to the bottom of each new, higher box (trailing)."),
        "N. Darvas, How I Made $2,000,000 in the Stock Market (1960)",
        {"high_lookback": 252, "max_box_pct": 15.0, "hold": 120, "target_r": None}, long_only=True),
]}


# ---------------- indicators ----------------

def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def true_range(df: pd.DataFrame) -> pd.Series:
    pc = df["close"].shift()
    return pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)


def wilder_atr(df: pd.DataFrame, n: int = 20) -> pd.Series:
    return true_range(df).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def adx(df: pd.DataFrame, n: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Wilder's ADX with +DI and -DI."""
    up, dn = df["high"].diff(), -df["low"].diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    atr_ = true_range(df).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    pdi = 100 * pdm.ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / atr_
    mdi = 100 * mdm.ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / atr_
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False, min_periods=n).mean(), pdi, mdi


# ---------------- order generators ----------------
# Each returns {bar position i: [order, ...]} for orders placed after bar i closes (valid for bar i+1),
# and optionally a trailing-exit frame with columns long/short (levels known at the close of each bar).

def _o(side, kind, trigger=None, stop=None, target=None, offset=None, stop_offset=None, note=""):
    return {"side": side, "kind": kind, "trigger": trigger, "stop": stop, "target": target,
            "offset": offset, "stop_offset": stop_offset, "note": note}


def crabel_nr7_orders(df: pd.DataFrame, p: dict):
    o, h, l = df["open"], df["high"], df["low"]
    rng = h - l
    nr7 = rng <= rng.rolling(7).min()
    nr4 = rng <= rng.rolling(4).min()
    inside = (h <= h.shift()) & (l >= l.shift())
    flt = p.get("filter", "NR7")
    cond = {"NR7": nr7, "NR4": nr4, "NR7 + inside day": nr7 & inside, "NR4 + inside day": nr4 & inside,
            "Inside day": inside}.get(flt, nr7)
    stretch = pd.concat([h - o, o - l], axis=1).min(axis=1).rolling(10).mean()
    out = {}
    for i in np.flatnonzero(cond.to_numpy()):
        st = stretch.iloc[i]
        if pd.isna(st) or st <= 0:
            continue
        note = f"{flt} day; stretch {st:,.2f}"
        out[i] = [_o(1, "open_offset", offset=st, stop_offset=st, note=note),
                  _o(-1, "open_offset", offset=st, stop_offset=st, note=note)]
    return out, None


def holy_grail_orders(df: pd.DataFrame, p: dict):
    h, l = df["high"], df["low"]
    e20 = ema(df["close"], 20)
    a, pdi, mdi = adx(df, 14)
    strong = a.shift(1) > p.get("adx_min", 30.0)        # trend was strong going into the pullback
    hh20, ll20 = h.rolling(20).max(), l.rolling(20).min()
    out = {}
    for i in range(21, len(df)):
        if not strong.iloc[i]:
            continue
        if pdi.iloc[i] > mdi.iloc[i] and l.iloc[i] <= e20.iloc[i] and l.iloc[i - 1] > e20.iloc[i - 1]:
            trig, stop = float(h.iloc[i]), float(l.iloc[i - 2: i + 1].min())
            tgt = float(hh20.iloc[i])
            out[i] = [_o(1, "stop", trig, stop, tgt if tgt > trig else None,
                         note=f"ADX {a.iloc[i]:.0f}, first touch of 20 EMA {e20.iloc[i]:,.2f}")]
        elif mdi.iloc[i] > pdi.iloc[i] and h.iloc[i] >= e20.iloc[i] and h.iloc[i - 1] < e20.iloc[i - 1]:
            trig, stop = float(l.iloc[i]), float(h.iloc[i - 2: i + 1].max())
            tgt = float(ll20.iloc[i])
            out[i] = [_o(-1, "stop", trig, stop, tgt if tgt < trig else None,
                         note=f"ADX {a.iloc[i]:.0f}, first touch of 20 EMA {e20.iloc[i]:,.2f}")]
    return out, None


def r80_20_orders(df: pd.DataFrame, p: dict):
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    rng = (h - l).replace(0, np.nan)
    pos_o, pos_c = (o - l) / rng, (c - l) / rng
    out = {}
    for i in np.flatnonzero(((pos_o >= 0.8) & (pos_c <= 0.2)).to_numpy()):
        out[i] = [_o(1, "reclaim", trigger=float(l.iloc[i]), note="Opened top 20%, closed bottom 20%")]
    for i in np.flatnonzero(((pos_o <= 0.2) & (pos_c >= 0.8)).to_numpy()):
        out[i] = [_o(-1, "reclaim", trigger=float(h.iloc[i]), note="Opened bottom 20%, closed top 20%")]
    return out, None


def trend_template(df: pd.DataFrame) -> pd.DataFrame:
    """Minervini's Trend Template criteria (the relative-strength rank criterion is left out: it needs a
    ranking of the whole market). One boolean column per criterion."""
    c = df["close"]
    m50, m150, m200 = c.rolling(50).mean(), c.rolling(150).mean(), c.rolling(200).mean()
    lo52, hi52 = df["low"].rolling(252, min_periods=200).min(), df["high"].rolling(252, min_periods=200).max()
    return pd.DataFrame({
        "Price > 150 & 200 DMA": (c > m150) & (c > m200),
        "150 DMA > 200 DMA": m150 > m200,
        "200 DMA rising 1 month": m200 > m200.shift(21),
        "50 DMA > 150 & 200 DMA": (m50 > m150) & (m50 > m200),
        "Price > 50 DMA": c > m50,
        "≥ 30% above 52w low": c >= 1.3 * lo52,
        "Within 25% of 52w high": c >= 0.75 * hi52,
    })


def _depth(seg: pd.DataFrame) -> float:
    top = seg["high"].max()
    return (top - seg["low"].min()) / top * 100 if top > 0 else np.nan


def vcp_check(df: pd.DataFrame, i: int, p: dict) -> dict | None:
    """Volatility contraction over the 60 bars ending at i, as three segments of 30/20/10 bars."""
    if i < 60:
        return None
    s1, s2, s3 = df.iloc[i - 59: i - 29], df.iloc[i - 29: i - 9], df.iloc[i - 9: i + 1]
    d1, d2, d3 = _depth(s1), _depth(s2), _depth(s3)
    v = df["volume"]
    dry = v.iloc[i - 9: i + 1].mean() < v.iloc[max(0, i - 49): i + 1].mean()
    ok = d1 > d2 > d3 and d3 <= p.get("max_last_depth", 12.0) and dry
    return {"ok": bool(ok), "depths": (round(d1, 1), round(d2, 1), round(d3, 1)), "dry": bool(dry),
            "pivot": float(s3["high"].max()), "low": float(s3["low"].min())}


def minervini_orders(df: pd.DataFrame, p: dict):
    tt = trend_template(df).all(axis=1)
    out = {}
    cap = p.get("max_stop_pct", 8.0) / 100
    for i in np.flatnonzero(tt.to_numpy()):
        v = vcp_check(df, i, p)
        if not v or not v["ok"] or df["close"].iloc[i] > v["pivot"]:
            continue
        trig = v["pivot"]
        stop = max(v["low"], trig * (1 - cap))
        d = v["depths"]
        out[i] = [_o(1, "stop", trig, stop, note=f"Trend Template 7/7; contractions {d[0]}% → {d[1]}% → {d[2]}%")]
    return out, None


def turtle_orders(df: pd.DataFrame, p: dict):
    n, xn, k = int(p.get("lookback", 20)), int(p.get("exit_n", 10)), float(p.get("n_stop", 2.0))
    h, l, c = df["high"], df["low"], df["close"]
    hh, ll, N = h.rolling(n).max(), l.rolling(n).min(), wilder_atr(df, 20)
    out = {}
    for i in range(n, len(df)):
        if pd.isna(N.iloc[i]):
            continue
        orders = []
        if c.iloc[i] < hh.iloc[i]:
            t = float(hh.iloc[i])
            orders.append(_o(1, "stop", t, t - k * N.iloc[i], note=f"{n}-day high; N {N.iloc[i]:,.2f}"))
        if c.iloc[i] > ll.iloc[i]:
            t = float(ll.iloc[i])
            orders.append(_o(-1, "stop", t, t + k * N.iloc[i], note=f"{n}-day low; N {N.iloc[i]:,.2f}"))
        out[i] = orders
    trail = pd.DataFrame({"long": l.rolling(xn).min(), "short": h.rolling(xn).max()})
    return out, trail


def darvas_boxes(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Darvas box state machine. Columns: top, bottom (the current completed box, else NaN) and
    trail (bottom of the latest completed box, used as a rising stop)."""
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    hi52 = df["high"].rolling(int(p.get("high_lookback", 252)), min_periods=120).max().to_numpy()
    n = len(df)
    top_a, bot_a, trail_a = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    top = bot = None
    top_i = bot_i = 0
    top_ok = bot_ok = False
    trail = np.nan
    for i in range(n):
        if top_ok and bot_ok:
            if h[i] > top:                     # breakout: a new box starts from this high
                top, top_i, top_ok, bot, bot_ok = h[i], i, False, None, False
            elif l[i] < bot:                   # box broken on the downside
                top = bot = None
                top_ok = bot_ok = False
                trail = np.nan
        else:
            if top is None:
                if not np.isnan(hi52[i]) and h[i] >= hi52[i]:
                    top, top_i = h[i], i
            elif not top_ok:
                if h[i] > top:
                    top, top_i = h[i], i
                elif i - top_i >= 3:
                    top_ok = True
                    seg = l[top_i: i + 1]
                    bot, bot_i = float(seg.min()), top_i + int(seg.argmin())
            elif not bot_ok:
                if h[i] > top:
                    top, top_i, top_ok, bot = h[i], i, False, None
                elif l[i] < bot:
                    bot, bot_i = l[i], i
            if top_ok and bot is not None and not bot_ok and i - bot_i >= 3:
                bot_ok = True
                trail = bot
        if top_ok and bot_ok:
            top_a[i], bot_a[i] = top, bot
        trail_a[i] = trail
    return pd.DataFrame({"top": top_a, "bottom": bot_a, "trail": trail_a}, index=df.index)


def darvas_orders(df: pd.DataFrame, p: dict):
    bx = darvas_boxes(df, p)
    out = {}
    mx = p.get("max_box_pct", 15.0)
    for i in range(len(df)):
        t, b = bx["top"].iloc[i], bx["bottom"].iloc[i]
        if pd.isna(t) or df["close"].iloc[i] > t or (t - b) / t * 100 > mx:
            continue
        out[i] = [_o(1, "stop", float(t) * 1.001, float(b) * 0.999,
                     note=f"Box {b:,.2f}–{t:,.2f} ({(t - b) / t * 100:.1f}% tall)")]
    trail = pd.DataFrame({"long": bx["trail"] * 0.999, "short": np.nan}, index=df.index)
    return out, trail


GENERATORS = {"crabel_nr7": crabel_nr7_orders, "holy_grail": holy_grail_orders, "r80_20": r80_20_orders,
              "minervini_vcp": minervini_orders, "turtle": turtle_orders, "darvas": darvas_orders}


def params(key: str, overrides: dict | None = None) -> dict:
    return {**STRATEGIES[key].defaults, **(overrides or {})}


def orders(df: pd.DataFrame, key: str, p: dict | None = None):
    p = params(key, p)
    out, trail = GENERATORS[key](df, p)
    if not p.get("allow_short", True) or STRATEGIES[key].long_only:
        out = {i: [o for o in os_ if o["side"] > 0] for i, os_ in out.items()}
    if p.get("short_only"):
        out = {i: [o for o in os_ if o["side"] < 0] for i, os_ in out.items()}
    return {i: v for i, v in out.items() if v}, trail


# ---------------- simulation ----------------

def _fill(o: dict, bar) -> tuple[float, float] | None:
    """(entry, stop) if the order fills on this bar, else None."""
    d, op, hi, lo = o["side"], bar.open, bar.high, bar.low
    if o["kind"] == "open_offset":
        trig, stop = op + d * o["offset"], op - d * o["stop_offset"]
        if (d > 0 and hi >= trig) or (d < 0 and lo <= trig):
            return trig, stop
        return None
    if o["kind"] == "reclaim":
        t = o["trigger"]
        if d > 0 and lo < t <= hi:
            return t, lo
        if d < 0 and hi > t >= lo:
            return t, hi
        return None
    t = o["trigger"]
    if d > 0 and op >= t:
        return op, o["stop"]
    if d < 0 and op <= t:
        return op, o["stop"]
    if (d > 0 and hi >= t) or (d < 0 and lo <= t):
        return t, o["stop"]
    return None


def _trade(df, bars, vol, i, e, o, entry, stop, p, trail, trail_stop=True, first_bar_stop=True):
    """Manage one filled order from bar e. Returns (trade dict, exit bar position)."""
    d, hold, tr, dte = o["side"], int(p.get("hold", 5)), p.get("target_r"), p.get("dte", 30)
    idx = df.index
    risk = (entry - stop) * d
    # R uses a floor on risk: a stop a few paise away (e.g. an 80-20 reclaim right at the day's low) would
    # otherwise turn ordinary moves into huge R multiples. Floor: 25% of the 14-day ATR or 0.2% of entry.
    a14 = p.get("_atr14")
    floor = max(0.002 * entry, 0.25 * float(a14.iloc[i]) if a14 is not None and pd.notna(a14.iloc[i]) else 0.0)
    risk = max(risk, floor)
    tgt = o.get("target") or (entry + d * tr * risk if tr else None)
    exit_px, reason, j, trailed, stop0 = None, "time", e, False, stop
    for j in range(e, min(e + hold, len(df))):
        b = bars[j]
        if j > e and trail is not None and trail_stop:
            lvl = trail["long" if d > 0 else "short"].iloc[j - 1]
            if pd.notna(lvl) and ((d > 0 and lvl > stop) or (d < 0 and lvl < stop)):
                stop, trailed = float(lvl), True
        if j > e and ((d > 0 and b.open <= stop) or (d < 0 and b.open >= stop)):
            exit_px, reason = b.open, "trailing exit (gap)" if trailed else "stop (gap)"
            break
        if (j > e or first_bar_stop) and ((d > 0 and b.low <= stop) or (d < 0 and b.high >= stop)):
            exit_px, reason = stop, "trailing exit" if trailed else "stop"
            break
        if tgt is not None and ((d > 0 and b.high >= tgt) or (d < 0 and b.low <= tgt)):
            exit_px = (max(tgt, b.open) if d > 0 else min(tgt, b.open)) if j > e else tgt
            reason = "target"
            break
    if exit_px is None:
        exit_px = bars[j].close
        if j == len(df) - 1 and j - e + 1 < hold:
            reason = "open (last close)"
    ret = (exit_px / entry - 1) * 100 * d
    sigma = float(vol.iloc[i]) if pd.notna(vol.iloc[i]) else np.nan
    days = (idx[j] - idx[e]).days
    opt_ret = np.nan
    if pd.notna(sigma) and sigma > 0:
        o_in = bt.bs_price(entry, entry, dte / 365, sigma, call=d > 0)
        o_out = bt.bs_price(exit_px, entry, max(0, dte - days) / 365, sigma, call=d > 0)
        opt_ret = (o_out / o_in - 1) * 100 if o_in > 0 else np.nan
    return {"symbol": None, "strategy": None, "side": "LONG" if d > 0 else "SHORT",
            "signal_date": idx[i].date(), "entry_date": idx[e].date(), "exit_date": idx[j].date(),
            "entry": round(entry, 2), "initial_stop": round(stop0, 2),
            "target": round(tgt, 2) if tgt is not None else None, "exit": round(exit_px, 2),
            "exit_reason": reason, "r_multiple": round((exit_px - entry) * d / risk, 2),
            "stock_ret_pct": round(ret, 2),
            "atm_option_ret_pct": round(opt_ret, 1) if pd.notna(opt_ret) else np.nan,
            "vol_20d": round(sigma * 100, 1) if pd.notna(sigma) else np.nan, "setup": o["note"]}, j


def simulate(df: pd.DataFrame, key: str, symbol: str, p: dict | None = None) -> list[dict]:
    p = params(key, p)
    ords, trail = orders(df, key, p)
    p["_atr14"] = wilder_atr(df, 14)
    vol = df["close"].pct_change().rolling(20).std() * math.sqrt(252)
    bars = list(df.itertuples())
    trades, i = [], 0
    while i < len(df) - 1:
        os_ = ords.get(i)
        fills = []
        if os_:
            bar = bars[i + 1]
            fills = [(o, f) for o in os_ if (f := _fill(o, bar)) is not None and (f[0] - f[1]) * o["side"] > 0]
        if not fills:
            i += 1
            continue
        e = i + 1
        if len(fills) > 1:
            # Both sides triggered inside one daily bar. Assume the usual bar path: open -> low -> high -> close
            # on an up bar, open -> high -> low -> close on a down bar. The first side is stopped out at the
            # other side's trigger; the second side's entry comes after that, so its stop is not checked on
            # the entry bar.
            up_bar = bars[e].close >= bars[e].open
            fills.sort(key=lambda x: x[0]["side"] > 0 if up_bar else x[0]["side"] < 0)
            (o1, (en1, st1)), (o2, (en2, st2)) = fills[0], fills[1]
            t1, _ = _trade(df, bars, vol, i, e, {**o1, "target": None}, en1, st1, {**p, "hold": 1, "target_r": None}, None)
            t1.update(exit=round(st1, 2), exit_reason="stop (both sides hit)",
                      r_multiple=round((st1 - en1) * o1["side"] / max(abs(en1 - st1), 0.002 * en1), 2), stock_ret_pct=round((st1 / en1 - 1) * 100 * o1["side"], 2))
            t2, j = _trade(df, bars, vol, i, e, o2, en2, st2, p, trail, first_bar_stop=False)
            new = [t1, t2]
        else:
            o, (entry, stop) = fills[0]
            t, j = _trade(df, bars, vol, i, e, o, entry, stop, p, trail,
                          first_bar_stop=o["kind"] != "reclaim")   # a reclaim bar's extreme came before entry
            new = [t]
        for t in new:
            t.update(symbol=symbol, strategy=STRATEGIES[key].label)
        trades += new
        i = j + 1
    return trades


def run(frames: dict[str, pd.DataFrame], key: str, p: dict | None = None) -> pd.DataFrame:
    trades = []
    for s, df in frames.items():
        if df is None or len(df) < 60:
            continue
        trades += simulate(df, key, s, p)
    return pd.DataFrame(trades)


# ---------------- live scan ----------------

def latest_setup(df: pd.DataFrame, key: str, p: dict | None = None) -> dict:
    """The order (if any) placed after the last bar, i.e. for the next session/bar."""
    p = params(key, p)
    row = {"Strategy": STRATEGIES[key].label, "Timeframe": STRATEGIES[key].timeframe, "Status": "No setup",
           "Side": None, "Trigger": None, "Stop": None, "Target": None, "Detail": ""}
    if df is None or len(df) < 30:
        row["Detail"] = "Not enough history."
        return row
    if key == "minervini_vcp":
        need = 200
        if len(df) < need:
            row["Detail"] = f"Needs {need}+ daily bars."
            return row
        tt = trend_template(df).iloc[-1]
        v = vcp_check(df, len(df) - 1, p)
        bits = [f"Trend Template {int(tt.sum())}/{len(tt)}"]
        if not tt.all():
            bits.append("fails: " + ", ".join(k for k, ok in tt.items() if not ok))
        if v:
            bits.append(f"contractions {v['depths'][0]}% → {v['depths'][1]}% → {v['depths'][2]}%"
                        + ("" if v["dry"] else ", volume not drying up"))
        row["Detail"] = "; ".join(bits)
    ords, _ = orders(df, key, p)
    last = len(df) - 1
    os_ = ords.get(last, [])
    if not os_:
        if key == "darvas":
            bx = darvas_boxes(df, p).iloc[-1]
            row["Detail"] = (f"Box {bx['bottom']:,.2f}–{bx['top']:,.2f}, price above it or box too tall"
                             if pd.notna(bx["top"]) else "No completed box after a 52-week high.")
        return row
    o = os_[0] if len(os_) == 1 else None
    row["Status"] = "Setup for next session"
    if key == "crabel_nr7":
        st_ = os_[0]["offset"]
        row.update(Side="Both", Trigger=None, Detail=f"{os_[0]['note']}. Buy at open + {st_:,.2f}, "
                   f"sell at open - {st_:,.2f}; stop on the other side; exit by the close.")
        row["_stretch"] = st_
        return row
    if key == "turtle":
        lng = [x for x in os_ if x["side"] > 0]
        sht = [x for x in os_ if x["side"] < 0]
        bits = []
        if lng:
            bits.append(f"buy-stop {lng[0]['trigger']:,.2f} (stop {lng[0]['stop']:,.2f})")
        if sht:
            bits.append(f"sell-stop {sht[0]['trigger']:,.2f} (stop {sht[0]['stop']:,.2f})")
        c = float(df["close"].iloc[-1])
        o = min(os_, key=lambda x: abs(x["trigger"] - c))      # the nearer side
        n_ = abs(o["trigger"] - o["stop"]) / p.get("n_stop", 2.0)
        near = abs(o["trigger"] - c) <= p.get("near_n", 1.0) * n_
        row["Detail"] = "; ".join(bits) + f". Exit on the opposite {p.get('exit_n', 10)}-day extreme."
        if not near:
            row["Detail"] = f"Price is more than {p.get('near_n', 1.0):g} N from either breakout. " + row["Detail"]
            row["Status"] = "No setup"
            return row
        row["Status"] = "Near breakout"
    o = o or os_[0]
    tgt = o.get("target")
    if o["kind"] == "stop" and tgt is None and p.get("target_r") and o["stop"] is not None:
        tgt = o["trigger"] + o["side"] * p["target_r"] * abs(o["trigger"] - o["stop"])
    row.update(Side="Long" if o["side"] > 0 else "Short", Trigger=o["trigger"], Stop=o["stop"], Target=tgt)
    if key == "r80_20":
        row["Detail"] = (f"{o['note']}. Wait for a trade {'below' if o['side'] > 0 else 'above'} "
                         f"{o['trigger']:,.2f}, then enter when price comes back through it; stop at the day's "
                         f"{'low' if o['side'] > 0 else 'high'}.")
    elif key == "minervini_vcp":
        row["Detail"] = o["note"] + ". Buy only if the breakout comes on rising volume."
    elif key == "darvas":
        row["Detail"] = o["note"] + ". Darvas wanted rising volume on the breakout."
    elif key != "turtle":
        row["Detail"] = o["note"]
    return row


def scan(daily: pd.DataFrame, keys: list[str] | None = None, overrides: dict | None = None) -> list[dict]:
    return [latest_setup(daily, k, (overrides or {}).get(k)) for k in (keys or list(STRATEGIES))]


def live_intraday_status(row: dict, key: str, day: pd.DataFrame | None) -> dict:
    """Refine a daily setup with today's intraday candles: Crabel's actual levels from today's open,
    and whether the 80-20 reclaim has happened."""
    if day is None or day.empty or row["Status"] == "No setup":
        return row
    row = dict(row)
    op, lo, hi, last = (float(day["open"].iloc[0]), float(day["low"].min()), float(day["high"].max()),
                        float(day["close"].iloc[-1]))
    if key == "crabel_nr7" and row.get("_stretch"):
        s = row["_stretch"]
        b, sl = op + s, op - s
        state = ("Long triggered" if hi >= b else "") + (" / " if hi >= b and lo <= sl else "") + \
                ("Short triggered" if lo <= sl else "")
        row.update(Status=f"Today: {state}" if state else "Today: waiting", Side="Both", Trigger=None,
                   Detail=f"Open {op:,.2f}: buy above {b:,.2f} (stop {sl:,.2f}), sell below {sl:,.2f} "
                          f"(stop {b:,.2f}). Exit by the close.")
    elif key == "r80_20" and row.get("Trigger"):
        t = row["Trigger"]
        if row["Side"] == "Long":
            if lo < t <= last:
                row.update(Status="Today: triggered", Stop=lo)
            elif lo < t:
                row.update(Status="Today: broke below, waiting to reclaim", Stop=lo)
            else:
                row["Status"] = "Today: waiting for a trade below"
        else:
            if hi > t >= last:
                row.update(Status="Today: triggered", Stop=hi)
            elif hi > t:
                row.update(Status="Today: broke above, waiting to reclaim", Stop=hi)
            else:
                row["Status"] = "Today: waiting for a trade above"
    return row
