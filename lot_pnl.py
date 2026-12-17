"""Two-lot ATM option-buying ledger for the Pick of the Day stocks, with rupee profit and loss.

Only option purchases: an Upside-bias pick buys 2 lots of the at-the-money CALL (CE), a Downside-bias
pick buys 2 lots of the at-the-money PUT (PE). Nothing is ever sold short.
  rules      option_rules.Rules (shared with the dashboard's Best picks): by default entry at the 09:45
             30-minute confirmation price, skip when the gap is already > 0.5 ATR in the bias direction,
             one strike in the money, roll at 7 days, skip results days. Bias picks only.
  pairs      with pairs_confirm signals (US-listed and NSE pairs, known before the open), a pick whose Pairs
             check is "Against" the bias is skipped; "Confirms" is marked but not required (as in Best picks).
  strike     the strike nearest the entry price (NSE-style strike steps); monthly expiry (last Tuesday),
             rolled to the next month when 3 days or fewer are left.
  exits      set on the STOCK price, with ATR = 14-day average true range before the session:
             lot 1 sells at Target 1 (entry +/- T1_ATR x ATR) or Stop loss 1 (entry -/+ SL1_ATR x ATR);
             lot 2 sells at Target 2 (entry +/- T2_ATR x ATR) or Stop loss 2, which starts at Stop loss 1
             and moves to the entry price (break-even on the stock) once Target 1 is hit.
             Anything still open is sold at 15:15.
  premiums   ESTIMATED with Black-Scholes from the stock price, the strike, the time left to expiry and
             the stock's 20-day realised volatility (IV is usually higher, so real premiums cost more).
             Real option prices also carry bid-ask spreads. Treat the rupee P&L as an estimate.
  costs      BROKERAGE_PER_ORDER per order plus STT and charges of CHARGES_PCT of the premium traded.
A stock with no F&O options (not in fo_mktlots.csv) has no trade. Replays use 5-minute candles when
available (about the last month), else the daily candle: if one candle touches a stop and a target, the
stop counts (conservative). Educational only, not advice. Places no orders.
"""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import numpy as np
import pandas as pd

import edge

T1_ATR, T2_ATR = 1.0, 2.0
SL1_ATR = 1.0
LOTS = 2
BROKERAGE_PER_ORDER = 20.0     # rupees, per buy or sell order
CHARGES_PCT = 0.15             # STT on the sell premium plus exchange charges, GST, stamp (approx., % of premium)
MIN_VOL, MAX_VOL = 0.15, 1.2
ROLL_DAYS = 3
LOTS_CSV = Path(__file__).with_name("fo_mktlots.csv")


def lot_sizes() -> pd.DataFrame:
    df = pd.read_csv(LOTS_CSV, skipinitialspace=True, dtype=str)
    df.columns = [c.strip() for c in df.columns]
    df = df.apply(lambda c: c.str.strip())
    return df.set_index("SYMBOL")


def lot_for(sizes: pd.DataFrame, sym: str, day: dt.date) -> int | None:
    if sym not in sizes.index:
        return None
    row = sizes.loc[sym]
    col = day.strftime("%b-%y")
    for c in ([col] if col in row.index else []) + [c for c in row.index if c != "UNDERLYING"]:
        v = pd.to_numeric(row.get(c), errors="coerce")
        if pd.notna(v) and v > 0:
            return int(v)
    return None


def strike_step(spot: float) -> float:
    for lim, step in ((100, 1), (250, 2.5), (500, 5), (1000, 10), (2500, 20), (5000, 50), (10000, 100)):
        if spot <= lim:
            return float(step)
    return 250.0


def atm_strike(spot: float) -> float:
    st = strike_step(spot)
    return round(round(spot / st) * st, 2)


def expiry_for(day: dt.date) -> dt.date:
    e = edge.monthly_expiry(day)
    if (e - day).days <= ROLL_DAYS:
        e = edge.monthly_expiry(e + dt.timedelta(days=1))
    return e


def _ncdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs(S: float, K: float, T: float, vol: float, call: bool, r: float = 0.065) -> float:
    if T <= 0 or vol <= 0:
        return max(0.0, S - K) if call else max(0.0, K - S)
    d1 = (math.log(S / K) + (r + 0.5 * vol ** 2) * T) / (vol * math.sqrt(T))
    d2 = d1 - vol * math.sqrt(T)
    if call:
        return S * _ncdf(d1) - K * math.exp(-r * T) * _ncdf(d2)
    return K * math.exp(-r * T) * _ncdf(-d2) - S * _ncdf(-d1)


def years_left(at: dt.datetime, expiry: dt.date) -> float:
    close = dt.datetime.combine(expiry, dt.time(15, 30))
    return max((close - at).total_seconds() / (365 * 86400), 0.0)


def realised_vol(prior: pd.DataFrame) -> float:
    r = np.log(prior["close"]).diff().dropna().tail(20)
    v = float(r.std() * math.sqrt(252)) if len(r) > 5 else 0.3
    return min(max(v if v == v else 0.3, MIN_VOL), MAX_VOL)


def _walk(bars: pd.DataFrame, d: int, entry: float, t1: float, t2: float, sl: float, day: dt.date,
          time_stop: dt.time | None = None) -> dict:
    """Walk stock candles after entry. Returns {lot: (stock price, time, reason)}. With time_stop, both lots
    are sold at that time if Target 1 has not been hit."""
    out = {"l1": None, "l2": None}
    sl1 = sl2 = sl
    eod = dt.datetime.combine(day, edge.EXIT)
    intraday = len(bars) > 1
    for ts, c in bars.iterrows():
        t = ts.to_pydatetime() if intraday else eod
        if intraday and (ts.time() >= edge.EXIT or (time_stop and ts.time() >= time_stop and out["l1"] is None)):
            why = "Sold 15:15" if ts.time() >= edge.EXIT else f"Time stop {time_stop:%H:%M}"
            for k in ("l1", "l2"):
                if out[k] is None:
                    out[k] = (float(c["open"]), t, why)
            return out
        hi, lo = float(c["high"]), float(c["low"])
        adverse = (lambda lvl: lo <= lvl) if d > 0 else (lambda lvl: hi >= lvl)
        favour = (lambda lvl: hi >= lvl) if d > 0 else (lambda lvl: lo <= lvl)
        trail = False
        if out["l1"] is None:
            if adverse(sl1):
                out["l1"] = (sl1, t, "Stop loss 1")
            elif favour(t1):
                out["l1"] = (t1, t, "Target 1")
                trail = True
        if out["l2"] is None:
            if adverse(sl2):
                out["l2"] = (sl2, t, "Stop loss 2" + (" (break-even)" if sl2 == entry else ""))
            elif favour(t2):
                out["l2"] = (t2, t, "Target 2")
        if trail:
            sl2 = entry          # lot 2's stop moves to break-even from the next candle on
        if out["l1"] and out["l2"]:
            return out
    last = float(bars["close"].iloc[-1]) if not bars.empty else entry
    for k in ("l1", "l2"):
        if out[k] is None:
            out[k] = (last, eod, "Sold 15:15" if intraday else "Sold at close")
    return out


def trades(recs: list[dict], daily: dict, intra: dict, window: int = edge.CONFIRM_MIN,
           pairs: dict | None = None, rules=None, nifty: pd.DataFrame | None = None,
           results: dict | None = None) -> pd.DataFrame:
    """Replay the bias picks under option_rules.Rules (default: option_rules.DEFAULT).
    pairs: pairs_confirm.signals() output. Pairs are score points only: a pick whose Pairs check is "Against"
    the bias is skipped (its "If taken: net P&L ₹" shows what it would have made); all others are traded.
    A pick that fails a switched-on rule (gap, confirmation, Nifty, results day) is not traded at all."""
    import option_rules as orl
    r = rules or orl.DEFAULT
    if r.nifty_filter and nifty is None:
        nifty = orl.load_nifty_5m()
    if r.skip_results and results is None:
        results = orl.results_calendar()
    sizes = lot_sizes()
    rows = []
    for h in sorted(recs, key=lambda x: (x["date"], x["symbol"])):
        s, day = h["symbol"], dt.date.fromisoformat(h["date"])
        base = {"Date": day, "Symbol": s, "Bias": h.get("bias", "")}
        lot = lot_for(sizes, s, day)
        if not lot:
            rows.append({**base, "Option": "-", "Result": "No trade (no F&O options on this stock)"})
            continue
        d = daily.get(s)
        if d is None or d.empty:
            continue
        idx = pd.to_datetime(d.index).date
        if day not in set(idx):
            continue
        bar = d[idx == day].iloc[0]
        prior = d[idx < day]
        a = edge.atr(prior)
        if not a or prior.empty:
            continue
        side = edge.direction_of(h.get("bias", ""))
        if not side:   # bias picks only: Either side picks are not traded
            rows.append({**base, "Option": "-", "Result": "No trade (Either side: bias picks only)"})
            continue
        bars = edge._session_bars(intra.get(s), day)
        prev_close = float(prior["close"].iloc[-1])
        entry, entry_at, path = float(bar["open"]), dt.datetime.combine(day, edge.OPEN), None
        cf_status = None
        if bars is not None and (r.entry_0945 or r.only_confirmed):
            avg_vol = float(prior["volume"].tail(20).mean()) if "volume" in prior else None
            cf = edge.confirm(bars, side, prev_close, avg_vol, now=dt.datetime.combine(day, dt.time(16, 0)),
                              window=window)
            cf_status = cf.status
            if r.entry_0945 and cf.price is not None:
                end = (dt.datetime.combine(day, edge.OPEN) + dt.timedelta(minutes=window)).time()
                entry, entry_at = float(cf.price), dt.datetime.combine(day, end)
                path = bars[bars.index.time >= end]
        ch = orl.checks(r, side=side, gap=orl.gap_atr(float(bar["open"]), prev_close, a, side),
                        confirm_status=cf_status, nifty=orl.nifty_move(nifty, day, side, window),
                        results=orl.results_near(s, day, results or {}))
        pc = (pairs or {}).get((h["date"], s), {})
        base = {**base, **pc, "Rule checks": orl.summary(ch), "Confirmation": cf_status or "-"}
        bad = orl.failed(ch)
        if bad:
            rows.append({**base, "Option": "-", "Result": "No trade (rule: " + ", ".join(bad) + ")"})
            continue
        if path is None or path.empty:
            path = bars if bars is not None and not bars.empty else pd.DataFrame([bar])
        call = side > 0
        K, exp, vol = orl.strike(entry, side, r), orl.expiry(day, r), realised_vol(prior)
        t1, t2 = entry + side * r.t1_atr * a, entry + side * r.t2_atr * a
        sl = entry - side * r.sl_atr * a
        ex = _walk(path, side, entry, t1, t2, sl, day, r.time_stop_at if r.time_stop else None)
        prem_in = bs(entry, K, years_left(entry_at, exp), vol, call)
        p1 = bs(ex["l1"][0], K, years_left(ex["l1"][1], exp), vol, call)
        p2 = bs(ex["l2"][0], K, years_left(ex["l2"][1], exp), vol, call)
        pnl1, pnl2 = (p1 - prem_in) * lot, (p2 - prem_in) * lot
        cost = 4 * BROKERAGE_PER_ORDER + CHARGES_PCT / 100 * (prem_in * 2 + p1 + p2) * lot
        net = pnl1 + pnl2 - cost
        paid = prem_in * lot * LOTS
        rows.append({
            **base, "Option": f"{s} {exp:%d%b%y}".upper() + f" {K:g} {'CE' if call else 'PE'}",
            "Strike type": f"{r.itm_steps} ITM" if r.itm_steps else "ATM",
            "Expiry": exp, "Strike": K, "Lot size": lot, "Lots": LOTS,
            "Entry time": entry_at.strftime("%H:%M"), "Stock entry": round(entry, 2), "ATR": round(a, 2),
            "Vol used %": round(vol * 100, 1), "Premium paid": round(prem_in, 2),
            "Target 1": round(t1, 2), "Target 2": round(t2, 2), "Stop loss 1": round(sl, 2),
            "Stop loss 2": f"{sl:,.2f}, then {entry:,.2f} after T1",
            "Lot 1 exit reason": ex["l1"][2], "Lot 1 stock exit": round(ex["l1"][0], 2),
            "Lot 1 exit time": ex["l1"][1].strftime("%H:%M"), "Lot 1 premium sold": round(p1, 2),
            "Lot 2 exit reason": ex["l2"][2], "Lot 2 stock exit": round(ex["l2"][0], 2),
            "Lot 2 exit time": ex["l2"][1].strftime("%H:%M"), "Lot 2 premium sold": round(p2, 2),
            "Capital (premium) ₹": round(paid, 0), "Lot 1 P&L ₹": round(pnl1, 0), "Lot 2 P&L ₹": round(pnl2, 0),
            "Costs ₹": round(cost, 0), "Net P&L ₹": round(net, 0),
            "Return on premium %": round(net / paid * 100, 1) if paid else None,
            "Result": "Profit" if net > 0 else "Loss",
            "If taken: net P&L ₹": round(net, 0),
            "Candles": "5-minute" if bars is not None and len(path) > 1 else "daily only",
            "Rules": r.label()})
        if pairs is not None and pc.get("Pairs check") == "Against":
            rows[-1].update({"Lot 1 P&L ₹": None, "Lot 2 P&L ₹": None, "Costs ₹": None, "Net P&L ₹": None,
                             "Return on premium %": None,
                             "Result": f"Skipped (pairs check: {pc.get('Pairs check', 'No pair data')})"})
    return pd.DataFrame(rows)


def ledger(tr: pd.DataFrame, prev: pd.DataFrame | None = None) -> pd.DataFrame:
    """Day-by-day P&L with a running total. prev: the same picks under option_rules.PREVIOUS (comparison row)."""
    if tr.empty or "Net P&L ₹" not in tr:
        return pd.DataFrame()
    t = tr[tr["Net P&L ₹"].notna()]
    if t.empty:
        return pd.DataFrame()
    g = t.groupby("Date").agg(**{
        "Trades": ("Symbol", "count"), "Profitable": ("Net P&L ₹", lambda x: int((x > 0).sum())),
        "Premium paid ₹": ("Capital (premium) ₹", "sum"), "Costs ₹": ("Costs ₹", "sum"),
        "Net P&L ₹": ("Net P&L ₹", "sum"), "Best ₹": ("Net P&L ₹", "max"), "Worst ₹": ("Net P&L ₹", "min"),
        "Target 1 hits": ("Lot 1 exit reason", lambda x: int((x == "Target 1").sum())),
        "Target 2 hits": ("Lot 2 exit reason", lambda x: int((x == "Target 2").sum())),
        "Stop loss 1 hits": ("Lot 1 exit reason", lambda x: int((x == "Stop loss 1").sum()))}).reset_index()
    g["Win rate %"] = (g["Profitable"] / g["Trades"] * 100).round(1)
    g["Return on premium %"] = (g["Net P&L ₹"] / g["Premium paid ₹"] * 100).round(1)
    g = g.sort_values("Date")
    g["Cumulative net P&L ₹"] = g["Net P&L ₹"].cumsum()
    g["Drawdown ₹"] = g["Cumulative net P&L ₹"] - g["Cumulative net P&L ₹"].cummax().clip(lower=0)
    tot = {"Date": "All days", "Trades": int(g["Trades"].sum()), "Profitable": int(g["Profitable"].sum()),
           "Premium paid ₹": g["Premium paid ₹"].sum(), "Costs ₹": g["Costs ₹"].sum(),
           "Net P&L ₹": g["Net P&L ₹"].sum(), "Best ₹": g["Best ₹"].max(), "Worst ₹": g["Worst ₹"].min(),
           "Target 1 hits": int(g["Target 1 hits"].sum()), "Target 2 hits": int(g["Target 2 hits"].sum()),
           "Stop loss 1 hits": int(g["Stop loss 1 hits"].sum()),
           "Win rate %": round(g["Profitable"].sum() / g["Trades"].sum() * 100, 1),
           "Return on premium %": round(g["Net P&L ₹"].sum() / g["Premium paid ₹"].sum() * 100, 1),
           "Cumulative net P&L ₹": g["Net P&L ₹"].sum(), "Drawdown ₹": g["Drawdown ₹"].min()}
    g = g.sort_values("Date", ascending=False)
    g["Date"] = g["Date"].map(lambda d: d.strftime("%a %d %b %Y"))
    rows = [tot]
    if "If taken: net P&L ₹" in tr:   # the same bias picks without the pairs filter, for comparison
        a = tr[tr["If taken: net P&L ₹"].notna()]
        if not a.empty:
            prem = a["Capital (premium) ₹"].sum()
            rows.append({"Date": "Bias only, no pairs filter (comparison)", "Trades": len(a),
                         "Profitable": int((a["If taken: net P&L ₹"] > 0).sum()), "Premium paid ₹": prem,
                         "Net P&L ₹": a["If taken: net P&L ₹"].sum(),
                         "Best ₹": a["If taken: net P&L ₹"].max(), "Worst ₹": a["If taken: net P&L ₹"].min(),
                         "Win rate %": round((a["If taken: net P&L ₹"] > 0).mean() * 100, 1),
                         "Return on premium %": round(a["If taken: net P&L ₹"].sum() / prem * 100, 1) if prem else None})
    if "Pairs check" in tr and "If taken: net P&L ₹" in tr:   # the stricter rule used until 16 Dec
        a = tr[tr["If taken: net P&L ₹"].notna() & (tr["Pairs check"] == "Confirms")]
        if not a.empty:
            prem = a["Capital (premium) ₹"].sum()
            rows.append({"Date": "Pairs-confirmed only (comparison)", "Trades": len(a),
                         "Profitable": int((a["If taken: net P&L ₹"] > 0).sum()), "Premium paid ₹": prem,
                         "Net P&L ₹": a["If taken: net P&L ₹"].sum(),
                         "Best ₹": a["If taken: net P&L ₹"].max(), "Worst ₹": a["If taken: net P&L ₹"].min(),
                         "Win rate %": round((a["If taken: net P&L ₹"] > 0).mean() * 100, 1),
                         "Return on premium %": round(a["If taken: net P&L ₹"].sum() / prem * 100, 1) if prem else None})
    if prev is not None and not prev.empty and "If taken: net P&L ₹" in prev:
        a = prev[prev["If taken: net P&L ₹"].notna()]
        if not a.empty:
            prem = a["Capital (premium) ₹"].sum()
            rows.append({"Date": "Previous rule (09:15 open, ATM), bias only (comparison)", "Trades": len(a),
                         "Profitable": int((a["If taken: net P&L ₹"] > 0).sum()), "Premium paid ₹": prem,
                         "Net P&L ₹": a["If taken: net P&L ₹"].sum(),
                         "Best ₹": a["If taken: net P&L ₹"].max(), "Worst ₹": a["If taken: net P&L ₹"].min(),
                         "Win rate %": round((a["If taken: net P&L ₹"] > 0).mean() * 100, 1),
                         "Return on premium %": round(a["If taken: net P&L ₹"].sum() / prem * 100, 1) if prem else None})
    return pd.concat([pd.DataFrame(rows), g], ignore_index=True)
