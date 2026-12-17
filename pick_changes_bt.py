"""Backtest of the Pick changes signals on 5-minute candles (Yahoo, about the last 30 sessions).

Each day is replayed bar by bar using only what was known at that bar:
  Verge         first bar (09:30-14:30) where a stock has moved < max ATR from yesterday's close, volume so far
                >= verge volume x normal for the time of day, price within near ATR of the day's high/low so far or
                yesterday's high/low, and a score >= the minimum (volume, nearness, squeeze, VWAP; futures OI is not
                in the candle history, so the backtest score has no OI points). Trade: buy 2 lots of the 1-ITM
                option when a later bar breaks the trigger (day high so far / yesterday's high for CE, low for PE).
  New candidate first bar (09:20-14:30) with a move >= candidate ATR on >= candidate volume x normal; buy at
                that bar's close in the move's direction.
  Exits         option_rules.py: T1 1 ATR (lot 1), T2 2 ATR (lot 2), SL1 1 ATR, SL2 to entry after T1, 15:15.
                Premiums are Black-Scholes estimates (20-day realised volatility), with lot_pnl's costs.
  Pressure      for logged picks (pick_history.json) in the window: flagged when, by 10:30, the pick moved the
                pressure ATR against its bias on 1.5x volume. Compares flagged vs not flagged picks (bias-direction
                close rate, options record P&L) and a swap: the first new-candidate trade after the flag.
Small samples: treat the numbers as a first look, not proof. A research tool, not advice.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import big_movers as bm
import edge
import lot_pnl
import option_rules as orl

HERE = Path(__file__).resolve().parent
OPEN, LAST_SIGNAL, PRESS_BY = dt.time(9, 15), dt.time(14, 30), dt.time(10, 30)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _daily(symbols: tuple, day: dt.date) -> dict:
    import yfinance as yf
    raw = yf.download([f"{s}.NS" for s in symbols], period="6mo", interval="1d", group_by="ticker",
                      auto_adjust=False, progress=False, threads=True)
    out = {}
    for s in symbols:
        try:
            d = raw[f"{s}.NS"].rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna()
            d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
            if len(d) > 40:
                out[s] = d.astype(float)
        except Exception:
            continue
    return out


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _intraday(symbols: tuple, day: dt.date) -> dict:
    import intraday
    out = {}
    syms = list(symbols)
    for i in range(0, len(syms), 50):
        try:
            out.update(intraday.load_yahoo_intraday(syms[i:i + 50], 5, days=30))
        except Exception:
            continue
    return out


def _opt_pnl(sym: str, day: dt.date, d: int, entry: float, entry_at: dt.datetime, path: pd.DataFrame,
             a: float, vol: float, sizes) -> dict | None:
    lot = lot_pnl.lot_for(sizes, sym, day)
    if not lot or path is None or path.empty:
        return None
    R = orl.DEFAULT
    K, exp = orl.strike(entry, d, R), orl.expiry(day, R)
    t1, t2, sl = entry + d * R.t1_atr * a, entry + d * R.t2_atr * a, entry - d * R.sl_atr * a
    ex = lot_pnl._walk(path, d, entry, t1, t2, sl, day)
    call = d > 0
    pin = lot_pnl.bs(entry, K, lot_pnl.years_left(entry_at, exp), vol, call)
    p1 = lot_pnl.bs(ex["l1"][0], K, lot_pnl.years_left(ex["l1"][1], exp), vol, call)
    p2 = lot_pnl.bs(ex["l2"][0], K, lot_pnl.years_left(ex["l2"][1], exp), vol, call)
    cost = 4 * lot_pnl.BROKERAGE_PER_ORDER + lot_pnl.CHARGES_PCT / 100 * (pin * 2 + p1 + p2) * lot
    net = (p1 - pin) * lot + (p2 - pin) * lot - cost
    return {"Net P&L ₹": round(net), "Lot 1 exit": ex["l1"][2], "Lot 2 exit": ex["l2"][2],
            "Premium": round(pin, 2), "Option": f"{sym} {exp:%d%b%y}".upper() + f" {K:g} {'CE' if call else 'PE'}"}


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def run(universe: str, cand_atr: float, cand_vol: float, v_vol: float, v_near: float, v_min: int,
        press_atr: float, day: dt.date) -> dict:
    u = bm._universe()
    syms = tuple(u["underlying"])
    daily = _daily(syms, day)
    if universe != "All F&O stocks":
        turn = {s: float((d["close"] * d["volume"]).tail(20).mean()) for s, d in daily.items()}
        syms = tuple(sorted(turn, key=turn.get, reverse=True)[:60])
    intra = _intraday(syms, day)
    sizes = lot_pnl.lot_sizes()
    smap = {}
    try:
        import pick_changes
        smap = pick_changes.sector_map()
    except Exception:
        pass
    verge, cand = [], []
    for s in syms:
        dd, ii = daily.get(s), intra.get(s)
        if dd is None or ii is None or ii.empty:
            continue
        for day_ in sorted(set(ii.index.date)):
            prior = dd[dd.index.date < day_]
            if len(prior) < 30:
                continue
            a = edge.atr(prior)
            if not a:
                continue
            bars = ii[(ii.index.date == day_) & (ii.index.time >= OPEN) & (ii.index.time < dt.time(15, 30))]
            if len(bars) < 20:
                continue
            pc, ph, pl = float(prior["close"].iloc[-1]), float(prior["high"].iloc[-1]), float(prior["low"].iloc[-1])
            avg_vol = float(prior["volume"].tail(20).mean())
            rng = prior["high"] - prior["low"]
            squeeze = bool(rng.iloc[-1] <= rng.tail(7).min()) or float(rng.tail(10).mean() / rng.tail(50).mean()) < 0.75
            vol = float(np.log(prior["close"]).diff().tail(20).std() * np.sqrt(252)) or 0.3
            vol = min(1.2, max(0.15, vol))
            cv = bars["volume"].cumsum().values
            pv = (bars["close"] * bars["volume"]).cumsum().values
            hi = bars["high"].cummax().values
            lo = bars["low"].cummin().values
            closes, times = bars["close"].values, bars.index
            day_close = float(closes[-1])
            v_done = c_done = False
            for i, ts in enumerate(times):
                end = ts + pd.Timedelta(minutes=5)
                if end.time() > LAST_SIGNAL:
                    break
                vx = cv[i] / (avg_vol * bm._session_share(end.to_pydatetime())) if avg_vol else 0
                last = float(closes[i])
                mv = (last - pc) / a
                if not c_done and ts.time() >= dt.time(9, 20) and abs(mv) >= cand_atr and vx >= cand_vol:
                    c_done = True
                    d = 1 if mv > 0 else -1
                    o = _opt_pnl(s, day_, d, last, end.to_pydatetime(), bars.iloc[i + 1:], a, vol, sizes)
                    if o:
                        cand.append({"Date": day_, "Stock": s, "Sector": smap.get(s, "-"), "Time": end.strftime("%H:%M"),
                                     "Side": "CE" if d > 0 else "PE", "Entry": round(last, 2),
                                     "Continued": (day_close - last) * d > 0, **o})
                if not v_done and ts.time() >= dt.time(9, 30) and abs(mv) < 1.0 and vx >= v_vol:
                    lv = {"high": max(hi[i], ph), "low": min(lo[i], pl)}
                    dist_h = min(abs(last - hi[i]), abs(last - ph)) / a
                    dist_l = min(abs(last - lo[i]), abs(last - pl)) / a
                    d = 1 if dist_h <= dist_l else -1
                    near = min(dist_h, dist_l)
                    if near > v_near:
                        continue
                    vw = pv[i] / cv[i] if cv[i] else last
                    score = (25 if vx >= 2 else 15) + 25 + (20 if squeeze else 0) + (10 if (last - vw) * d > 0 else 0)
                    if score < v_min:
                        continue
                    v_done = True
                    trig = lv["high"] if d > 0 else lv["low"]
                    rest = bars.iloc[i + 1:]
                    brk = rest[rest["high"] >= trig] if d > 0 else rest[rest["low"] <= trig]
                    brk = brk[brk.index.time < dt.time(15, 0)]
                    after = bars.iloc[i:]
                    big = bool(((after["high"] - pc) / a).max() >= 1.0) if d > 0 else bool(((pc - after["low"]) / a).max() >= 1.0)
                    row = {"Date": day_, "Stock": s, "Time": end.strftime("%H:%M"), "Side": "CE" if d > 0 else "PE",
                           "Score": score, "Trigger": round(trig, 2), "Big move after": big,
                           "Triggered": not brk.empty}
                    if not brk.empty:
                        t0 = brk.index[0]
                        o = _opt_pnl(s, day_, d, trig, (t0 + pd.Timedelta(minutes=5)).to_pydatetime(),
                                     bars[bars.index >= t0], a, vol, sizes)
                        if o:
                            row.update({"Entry time": (t0 + pd.Timedelta(minutes=5)).strftime("%H:%M"), **o})
                    verge.append(row)
            if v_done and c_done:
                continue
    # ---- picks under pressure ----
    press = []
    try:
        hist = json.loads((HERE / "pick_history.json").read_text(encoding="utf-8"))
    except Exception:
        hist = []
    rec = {}
    try:
        ot = pd.read_csv(HERE / "reports" / "options_trades.csv", encoding="utf-8-sig")
        col = "If taken: net P&L ₹"
        if col in ot:
            rec = {(str(r["Date"]), r["Symbol"]): r[col] for r in ot.to_dict("records") if pd.notna(r.get(col))}
    except Exception:
        pass
    cdf = pd.DataFrame(cand)
    allintra = intra if universe == "All F&O stocks" else {**intra, **_intraday(tuple(sorted({h["symbol"] for h in hist})), day)}
    for h in hist:
        s, d = h["symbol"], edge.direction_of(h.get("bias", ""))
        day_ = dt.date.fromisoformat(h["date"])
        dd = daily.get(s)
        ii = allintra.get(s)
        if not d or dd is None or ii is None or day_ >= day:
            continue
        prior = dd[dd.index.date < day_]
        bars = ii[(ii.index.date == day_) & (ii.index.time >= OPEN) & (ii.index.time < dt.time(15, 30))]
        if len(prior) < 30 or len(bars) < 20:
            continue
        a, pc = edge.atr(prior), float(prior["close"].iloc[-1])
        avg_vol = float(prior["volume"].tail(20).mean())
        cv = bars["volume"].cumsum()
        flag_t = None
        for ts, c in bars.iterrows():
            end = ts + pd.Timedelta(minutes=5)
            if end.time() > PRESS_BY:
                break
            vx = cv[ts] / (avg_vol * bm._session_share(end.to_pydatetime())) if avg_vol else 0
            if (c["close"] - pc) * d / a <= -press_atr and vx >= 1.5:
                flag_t = end.strftime("%H:%M")
                break
        swap = None
        if flag_t and not cdf.empty:
            c2 = cdf[(cdf["Date"] == day_) & (cdf["Time"] >= flag_t) & (cdf["Stock"] != s)]
            if not c2.empty:
                same = c2[c2["Sector"] == smap.get(s, "?")]
                pickc = (same if not same.empty else c2).sort_values("Time").iloc[0]
                swap = {"Swap to": pickc["Stock"], "Swap P&L ₹": pickc["Net P&L ₹"]}
        press.append({"Date": day_, "Stock": s, "Bias": h.get("bias"), "Flagged": bool(flag_t), "Flag time": flag_t,
                      "Closed in bias direction": (float(bars["close"].iloc[-1]) - pc) * d > 0,
                      "Options P&L ₹": rec.get((h["date"], s)), **(swap or {})})
    return {"verge": pd.DataFrame(verge), "cand": cdf, "press": pd.DataFrame(press),
            "n_stocks": len(syms), "n_days": len({d for s in intra.values() for d in set(s.index.date)})}


def _stats(t: pd.DataFrame) -> dict:
    t = t[t["Net P&L ₹"].notna()] if "Net P&L ₹" in t else pd.DataFrame()
    if t.empty:
        return {"Trades": 0}
    p = t["Net P&L ₹"]
    eq = t.sort_values(["Date"])["Net P&L ₹"].cumsum()
    return {"Trades": len(t), "Win rate %": round((p > 0).mean() * 100, 1), "Net P&L ₹": round(p.sum()),
            "Expectancy ₹": round(p.mean()), "Avg win ₹": round(p[p > 0].mean()) if (p > 0).any() else 0,
            "Avg loss ₹": round(p[p <= 0].mean()) if (p <= 0).any() else 0,
            "Max drawdown ₹": round(min(0, (eq - eq.cummax().clip(lower=0)).min()))}


def headline(res: dict) -> pd.DataFrame:
    v, c = res["verge"], res["cand"]
    rows = []
    if not v.empty:
        trd = v[v["Triggered"]] if "Triggered" in v else v.iloc[0:0]
        rows.append({"Signal": "On the verge", "Signals": len(v),
                     "Big move after %": round(v["Big move after"].mean() * 100, 1),
                     "Trigger hit %": round(v["Triggered"].mean() * 100, 1), **_stats(trd)})
    if not c.empty:
        rows.append({"Signal": "New candidate", "Signals": len(c),
                     "Continued to close %": round(c["Continued"].mean() * 100, 1), **_stats(c)})
    return pd.DataFrame(rows)


def render(token: str) -> None:
    st.subheader("Pick changes backtest")
    st.caption("Replays the New candidates and On the verge signals on 5-minute candles (Yahoo, about the last 30 "
               "sessions), bar by bar, using only data known at each bar, and trades them with the option rules "
               "(1 strike in the money, 2 lots, T1/T2/SL1 at 1/2/1 ATR, SL2 to entry after T1, out by 15:15, "
               "Black-Scholes premiums, same costs as the options record). Also checks whether the 'under "
               "pressure' warning on logged picks was useful. Research only, not advice.")
    with st.form("pcbt"):
        a, b, c, d = st.columns(4)
        uni = a.selectbox("Universe", ["Top 60 liquid F&O stocks", "All F&O stocks"], key="pcbt_u")
        cand_atr = b.number_input("Candidate move (ATR)", 0.5, 3.0, 1.0, 0.25, key="pcbt_ca")
        cand_vol = c.number_input("Candidate volume (x normal)", 1.0, 5.0, 2.0, 0.25, key="pcbt_cv")
        press_atr = d.number_input("Pressure move (ATR)", 0.25, 2.0, 0.5, 0.25, key="pcbt_pa")
        a, b, c = st.columns(3)
        v_vol = a.number_input("Verge volume (x normal)", 1.0, 5.0, 1.5, 0.25, key="pcbt_vv")
        v_near = b.number_input("Verge distance to level (ATR)", 0.05, 1.0, 0.3, 0.05, key="pcbt_vn")
        v_min = c.number_input("Verge minimum score", 0, 80, 50, 5, key="pcbt_vm")
        go = st.form_submit_button("Run backtest", type="primary", icon=":material/play_arrow:")
    if go:
        st.session_state["pcbt_args"] = (uni, cand_atr, cand_vol, v_vol, v_near, int(v_min), press_atr)
    args = st.session_state.get("pcbt_args")
    if not args:
        st.caption("Set the rules and press Run. The first run loads about 30 days of 5-minute candles "
                   "(a minute or two for the top 60; longer for all F&O stocks).")
        return
    with st.spinner("Replaying 5-minute candles..."):
        res = run(*args, dt.date.today())
    hd = headline(res)
    st.caption(f"{res['n_stocks']} stocks · {res['n_days']} sessions of 5-minute candles.")
    if hd.empty:
        st.info("No signals with these settings.")
        return
    small = hd["Trades"].fillna(0).min() < 30 if "Trades" in hd else True
    if small:
        st.warning("Small sample: fewer than 30 trades for at least one signal. Treat these numbers as a first "
                   "look, not proof.", icon=":material/science:")
    fm = {c: "₹{:,.0f}" for c in ("Net P&L ₹", "Expectancy ₹", "Avg win ₹", "Avg loss ₹", "Max drawdown ₹")}
    st.dataframe(hd.style.format(fm, na_rep="-"), hide_index=True, width="stretch",
                 alt="Backtest headline per signal type: trades, win rate, net rupee P&L, expectancy, drawdown")
    # equity curve
    import plotly.graph_objects as go_
    fig = go_.Figure()
    for name, t in (("New candidate", res["cand"]), ("On the verge", res["verge"])):
        if not t.empty and "Net P&L ₹" in t:
            tt = t[t["Net P&L ₹"].notna()].sort_values(["Date", "Time"])
            fig.add_trace(go_.Scatter(x=list(range(1, len(tt) + 1)), y=tt["Net P&L ₹"].cumsum(), name=name,
                                      text=tt["Date"].astype(str) + " " + tt["Stock"]))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="Trade number",
                      yaxis_title="Cumulative P&L (₹)", legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")
    # pressure
    pr = res["press"]
    st.markdown("**Was the 'under pressure' warning useful?** (logged picks)")
    if pr.empty:
        st.caption("No logged picks inside the candle window.")
    else:
        g = pr.groupby("Flagged").agg(Picks=("Stock", "count"),
                                      **{"Closed in bias direction %": ("Closed in bias direction",
                                                                        lambda x: round(x.mean() * 100, 1)),
                                         "Options P&L ₹": ("Options P&L ₹", "sum"),
                                         "Picks with options P&L": ("Options P&L ₹", "count")}).reset_index()
        g["Flagged"] = g["Flagged"].map({True: "Flagged under pressure", False: "Not flagged"})
        st.dataframe(g.style.format({"Options P&L ₹": "₹{:,.0f}"}), hide_index=True, width="stretch",
                     alt="Logged picks flagged under pressure vs not flagged")
        sw = pr[pr["Flagged"] & pr.get("Swap to", pd.Series(dtype=object)).notna()] if "Swap to" in pr else pr.iloc[0:0]
        if not sw.empty:
            st.caption(f"Swap test on {len(sw)} flagged picks: keeping them made "
                       f"₹{sw['Options P&L ₹'].fillna(0).sum():,.0f} (options record); swapping each to the first new "
                       f"candidate after the flag would have made ₹{sw['Swap P&L ₹'].sum():,.0f}.")
    with st.expander("Per day", icon=":material/calendar_month:"):
        allt = pd.concat([res["cand"].assign(Signal="New candidate"), res["verge"].assign(Signal="On the verge")],
                         ignore_index=True)
        if not allt.empty and "Net P&L ₹" in allt:
            pday = allt[allt["Net P&L ₹"].notna()].groupby(["Date", "Signal"])["Net P&L ₹"].agg(["count", "sum"])
            st.dataframe(pday.rename(columns={"count": "Trades", "sum": "Net P&L ₹"}), width="stretch")
    with st.expander("Per stock", icon=":material/list:"):
        if not allt.empty and "Net P&L ₹" in allt:
            pst = allt[allt["Net P&L ₹"].notna()].groupby(["Stock", "Signal"])["Net P&L ₹"].agg(["count", "sum"])
            st.dataframe(pst.sort_values("sum").rename(columns={"count": "Trades", "sum": "Net P&L ₹"}), width="stretch")
    with st.expander("Every signal", icon=":material/table:"):
        st.dataframe(allt, hide_index=True, width="stretch")
        if not pr.empty:
            st.dataframe(pr, hide_index=True, width="stretch")
    st.caption("Futures OI is not in the candle history, so the backtest's verge score has no OI points (the live "
               "tab adds +20 for OI building with price). Yahoo keeps 5-minute candles for about 60 days, so the "
               "sample grows only as time passes.")
