"""Big movers (options): a real-time screen of every NSE F&O stock for big moves, now and likely next.

Data (read-only, nothing is ever ordered):
  stocks      Upstox full market quotes for all F&O stocks in one or two batched calls (last price, day OHLC,
              VWAP, volume, change). Without a token, Yahoo's last close is used and option data is skipped.
  history     Yahoo daily candles (one batched call, cached 6 h): 14-day ATR, 20-day average volume, NR7 and
              the 10- vs 50-day range squeeze.
  futures     Upstox quote for each stock's near-month future: OI now vs yesterday's closing OI (Upstox daily
              candle), giving the buildup (price up + OI up = long buildup, down + up = short buildup,
              up + down = short covering, down + down = long unwinding). Shortlist only.
  options     Upstox option chain (near monthly expiry, rolled per option_rules.py) for the top 20 shortlisted
              stocks: ATM and 1-ITM CE/PE price, % change, volume, OI, OI change, IV, bid/ask spread, PCR.
Every call is cached for 60 s, so a refresh never calls Upstox more than once a minute per request.

Moving big now: sorted by |move| / ATR; option premium moves of 50% or more are highlighted.
Likely to move big: a 0-100 score (see SCORE below), with a direction, the suggested option (1 strike in the
money, as in option_rules.py), a trigger level, T1/T2/SL1 from the ATR rules and the liquidity flag.
A screen, not advice.
"""

from __future__ import annotations

import datetime as dt
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import streamlit as st

import edge
import lot_pnl
import option_rules as orl

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
SHORTLIST = 20          # option chains per refresh
FUT_SHORTLIST = 40      # futures OI checks per refresh
REFRESH_S = 60
SCORE = {
    "Breakout with volume": 25,   # at/through the day's high (low) with volume >= 2x normal for the time of day
    "Volume >= 2x": 10,           # volume alone, when there is no breakout
    "Beyond VWAP with trend": 10, # last price on the move's side of the day's VWAP, move >= 0.5 ATR
    "OI buildup with price": 15,  # long buildup on an up move, short buildup on a down move
    "Squeeze before": 15,         # NR7 yesterday, or 10-day range < 75% of the 50-day range
    "Results today/tomorrow": 10, # NSE event calendar
    "IV rising": 10,              # ATM IV up 5%+ since the first read today
    "PCR shift with price": 5,    # PCR moved 0.1+ since the first read today, in the move's direction
}


def market_open(now: dt.datetime) -> bool:
    return now.weekday() < 5 and dt.time(9, 15) <= now.time() <= dt.time(15, 30)


def _session_share(now: dt.datetime) -> float:
    """Share of a normal day's volume traded by now (U-shaped day: heavier at the open)."""
    if not market_open(now):
        return 1.0
    mins = (now.hour * 60 + now.minute) - (9 * 60 + 15)
    x = max(1, mins) / 375
    return float(min(1.0, max(0.08, 0.15 + 0.85 * x if mins > 15 else 0.12 * mins / 15 + 0.03)))


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _universe() -> pd.DataFrame:
    import fno
    cons, src = fno.load_contracts()
    u = fno.underlyings(cons)
    u = u[u["type"] == "EQUITY"].copy()
    return u[["underlying", "name", "lot_size", "near_fut_key", "underlying_key"]].reset_index(drop=True)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _history(symbols: tuple, day: dt.date) -> dict:
    import yfinance as yf
    raw = yf.download([f"{s}.NS" for s in symbols], period="4mo", interval="1d", group_by="ticker",
                      auto_adjust=False, progress=False, threads=True)
    out = {}
    for s in symbols:
        try:
            d = raw[f"{s}.NS"].rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna()
            d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
            d = d[d.index.date < day]
            if len(d) < 30:
                continue
            rng = d["high"] - d["low"]
            out[s] = {"atr": edge.atr(d), "avg_vol": float(d["volume"].tail(20).mean()),
                      "prev_close": float(d["close"].iloc[-1]),
                      "prev_high": float(d["high"].iloc[-1]), "prev_low": float(d["low"].iloc[-1]),
                      "nr7": bool(rng.iloc[-1] <= rng.tail(7).min()),
                      "squeeze": float(rng.tail(10).mean() / rng.tail(50).mean()) if rng.tail(50).mean() else None,
                      "vol20": float(np.log(d["close"]).diff().tail(20).std() * np.sqrt(252))}
        except Exception:
            continue
    return out


@st.cache_data(ttl=REFRESH_S, show_spinner=False)
def _quotes(token: str, keys: tuple) -> dict:
    import live_data as ld
    up, out = ld.Upstox(token), {}
    for i in range(0, len(keys), 450):
        body = up._get("/v2/market-quote/quotes", {"instrument_key": ",".join(keys[i:i + 450])})
        for v in (body.get("data") or {}).values():
            out[v.get("instrument_token")] = v
    return out


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _prev_oi(token: str, fut_key: str, day: dt.date) -> float | None:
    import live_data as ld
    k = urllib.parse.quote(fut_key, safe="")
    body = ld.Upstox(token)._get(f"/v2/historical-candle/{k}/day/{day}/{day - dt.timedelta(days=10)}", {})
    for c in (body.get("data") or {}).get("candles") or []:
        if dt.date.fromisoformat(c[0][:10]) < day:
            return float(c[6]) if len(c) > 6 else None
    return None


@st.cache_data(ttl=REFRESH_S, show_spinner=False)
def _chain(token: str, ukey: str, expiry: dt.date) -> pd.DataFrame:
    import live_data as ld
    body = ld.Upstox(token)._get("/v2/option/chain", {"instrument_key": ukey, "expiry_date": expiry.isoformat()})
    rows = []
    for r in body.get("data") or []:
        row = {"strike": r.get("strike_price"), "pcr": r.get("pcr")}
        for side, k in (("CE", "call_options"), ("PE", "put_options")):
            o = r.get(k) or {}
            m, g = o.get("market_data") or {}, o.get("option_greeks") or {}
            row.update({f"{side} ltp": m.get("ltp"), f"{side} close": m.get("close_price"),
                        f"{side} vol": m.get("volume"), f"{side} oi": m.get("oi"), f"{side} prev_oi": m.get("prev_oi"),
                        f"{side} bid": m.get("bid_price"), f"{side} ask": m.get("ask_price"), f"{side} iv": g.get("iv")})
        rows.append(row)
    return pd.DataFrame(rows).sort_values("strike").reset_index(drop=True) if rows else pd.DataFrame()


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _results_cal() -> dict:
    return orl.results_calendar()


@st.cache_resource
def _first_reads() -> dict:
    """First IV / PCR read per (day, symbol), to measure the shift during the day."""
    return {}


def _pct(a, b):
    return (a / b - 1) * 100 if a is not None and b else None


def _buildup(px_chg: float | None, oi_chg: float | None) -> str:
    if px_chg is None or oi_chg is None:
        return "-"
    if px_chg >= 0:
        return "Long buildup" if oi_chg >= 0 else "Short covering"
    return "Short buildup" if oi_chg >= 0 else "Long unwinding"


def _opt_cols(ch: pd.DataFrame, spot: float, side: int) -> dict:
    """ATM CE/PE and the 1-ITM option in the move's direction."""
    if ch is None or ch.empty:
        return {}
    i = int((ch["strike"] - spot).abs().idxmin())
    atm = ch.loc[i]
    step = lot_pnl.strike_step(spot)
    itm_k = lot_pnl.atm_strike(spot) - side * orl.DEFAULT.itm_steps * step
    j = int((ch["strike"] - itm_k).abs().idxmin())
    itm, s = ch.loc[j], ("CE" if side >= 0 else "PE")
    spread = lambda b, a: (a - b) / ((a + b) / 2) * 100 if b and a else None  # noqa: E731
    out = {"ATM strike": atm["strike"],
           "ATM CE": atm["CE ltp"], "ATM CE %": _pct(atm["CE ltp"], atm["CE close"]),
           "ATM PE": atm["PE ltp"], "ATM PE %": _pct(atm["PE ltp"], atm["PE close"]),
           "ATM IV": np.nanmean([atm["CE iv"] or np.nan, atm["PE iv"] or np.nan]),
           "ATM option vol": (atm["CE vol"] or 0) + (atm["PE vol"] or 0),
           "ATM CE spread %": spread(atm["CE bid"], atm["CE ask"]), "ATM PE spread %": spread(atm["PE bid"], atm["PE ask"]),
           "PCR": atm["pcr"],
           "ITM strike": itm["strike"], "ITM side": s, "ITM ltp": itm[f"{s} ltp"],
           "ITM %": _pct(itm[f"{s} ltp"], itm[f"{s} close"]), "ITM OI": itm[f"{s} oi"],
           "ITM OI chg %": _pct(itm[f"{s} oi"], itm[f"{s} prev_oi"]),
           "ITM spread %": spread(itm[f"{s} bid"], itm[f"{s} ask"])}
    return out


def build(token: str, now: dt.datetime) -> tuple[pd.DataFrame, list[str]]:
    notes = []
    u = _universe()
    syms = tuple(u["underlying"])
    hist = _history(syms, now.date())
    rows = []
    quotes = {}
    if token:
        try:
            quotes = _quotes(token, tuple(k for k in u["underlying_key"]) + tuple(k for k in u["near_fut_key"] if k))
        except Exception as e:
            notes.append(f"Upstox quotes failed ({e}). Live moves and option data need a working Upstox token.")
    else:
        notes.append("No Upstox token: add it in the sidebar. Live moves and option data need it.")
    share = _session_share(now)
    for r in u.itertuples():
        h = hist.get(r.underlying)
        if not h or not h["atr"]:
            continue
        q = quotes.get(r.underlying_key) or {}
        fq = quotes.get(r.near_fut_key) or {}
        if q:
            last, chg = q.get("last_price"), q.get("net_change")
            prev = last - chg if last is not None and chg is not None else h["prev_close"]
            o = q.get("ohlc") or {}
            hi, lo, op, vwap, vol = o.get("high"), o.get("low"), o.get("open"), q.get("average_price"), q.get("volume")
        else:
            continue
        if not last or not prev:
            continue
        move = last - prev
        rows.append({"Stock": r.underlying, "Name": r.name, "Lot": r.lot_size, "Last": last,
                     "Change %": move / prev * 100, "Move / ATR": move / h["atr"], "ATR": h["atr"],
                     "Volume x normal": (vol or 0) / (h["avg_vol"] * share) if h["avg_vol"] else None,
                     "Open": op, "High": hi, "Low": lo, "VWAP": vwap, "Fut key": r.near_fut_key,
                     "Fut OI": fq.get("oi"), "Fut last": fq.get("last_price"), "Fut chg": fq.get("net_change"),
                     "ukey": r.underlying_key, "nr7": h["nr7"], "squeeze": h["squeeze"], "vol20": h["vol20"],
                     "Prev high": h.get("prev_high"), "Prev low": h.get("prev_low"), "Prev close": prev})
    df = pd.DataFrame(rows)
    if df.empty:
        return df, notes
    df["abs"] = df["Move / ATR"].abs()
    # futures OI change for the biggest movers
    short = df.sort_values("abs", ascending=False).head(FUT_SHORTLIST)
    if token:
        def oi(k):
            try:
                return k, _prev_oi(token, k, now.date())
            except Exception:
                return k, None
        with ThreadPoolExecutor(8) as ex:
            prev_oi = dict(ex.map(oi, [k for k in short["Fut key"] if k]))
        df["Fut OI chg %"] = [(_pct(o, prev_oi.get(k)) if k in prev_oi else None) for k, o in zip(df["Fut key"], df["Fut OI"])]
    else:
        df["Fut OI chg %"] = None
    df["Buildup"] = [_buildup(c, o) for c, o in zip(df["Fut chg"], df["Fut OI chg %"])]
    return df, notes


def score(df: pd.DataFrame, now: dt.datetime, cal: dict) -> pd.DataFrame:
    df = df.copy()
    out = []
    for r in df.to_dict("records"):
        d = 1 if r["Move / ATR"] >= 0 else -1
        pts, why = 0, []
        vx = r["Volume x normal"] or 0
        near = (r["High"] and r["Last"] >= r["High"] - 0.1 * r["ATR"]) if d > 0 else \
               (r["Low"] and r["Last"] <= r["Low"] + 0.1 * r["ATR"])
        if near and abs(r["Move / ATR"]) >= 0.5 and vx >= 2:
            pts += SCORE["Breakout with volume"]; why.append("breakout with volume")
        elif vx >= 2:
            pts += SCORE["Volume >= 2x"]; why.append(f"volume {vx:.1f}x")
        if r["VWAP"] and abs(r["Move / ATR"]) >= 0.5 and (r["Last"] - r["VWAP"]) * d > 0:
            pts += SCORE["Beyond VWAP with trend"]; why.append("beyond VWAP")
        if (d > 0 and r["Buildup"] == "Long buildup") or (d < 0 and r["Buildup"] == "Short buildup"):
            pts += SCORE["OI buildup with price"]; why.append(r["Buildup"].lower())
        if r["nr7"] or (r["squeeze"] and r["squeeze"] < 0.75):
            pts += SCORE["Squeeze before"]; why.append("NR7" if r["nr7"] else "range squeeze")
        if orl.results_near(r["Stock"], now.date(), cal):
            pts += SCORE["Results today/tomorrow"]; why.append("results")
        if r.get("IV shift %") is not None and r["IV shift %"] >= 5:
            pts += SCORE["IV rising"]; why.append("IV rising")
        if r.get("PCR shift") is not None and r["PCR shift"] * d >= 0.1:
            pts += SCORE["PCR shift with price"]; why.append("PCR shift")
        out.append((min(100, pts), "; ".join(why), d))
    df["Score"], df["Why"], df["d"] = zip(*out) if out else ([], [], [])
    return df


def _plan(r: dict, now: dt.datetime) -> dict:
    """Trigger, levels and the 1-ITM option, per option_rules.DEFAULT."""
    R, d, a = orl.DEFAULT, r["d"], r["ATR"]
    trig = (r["High"] if d > 0 else r["Low"]) or r["Last"]
    K, exp = r.get("ITM strike") or orl.strike(trig, d, R), orl.expiry(now.date(), R)
    prem = r.get("ITM ltp")
    if not prem:
        at = now if market_open(now) else dt.datetime.combine(now.date(), dt.time(15, 15))
        prem = lot_pnl.bs(trig, K, lot_pnl.years_left(at, exp), r["vol20"] or 0.3, d > 0)
    sp = r.get("ITM spread %")
    liq = "Check liquidity" if sp is None else ("OK" if sp <= 2 else "Thin: wide spread")
    return {"Direction": "Up: buy CE" if d > 0 else "Down: buy PE",
            "Option": f"{r['Stock']} {exp:%d%b%y}".upper() + f" {K:g} {'CE' if d > 0 else 'PE'}",
            "Trigger": trig, "T1": trig + d * R.t1_atr * a, "T2": trig + d * R.t2_atr * a,
            "SL1": trig - d * R.sl_atr * a, "Est. premium": prem, "2 lots ₹": prem * r["Lot"] * 2,
            "Liquidity": liq}


def render(token: str) -> None:
    st.header("Big movers (options)")
    st.caption("Every NSE F&O stock, screened for big moves now and big moves likely next, with their options. "
               "Prices from Upstox (read-only); refreshes every minute in market hours. A screen, not advice: "
               "check the live option price, spread and your risk before any trade.")

    @st.fragment(run_every=REFRESH_S if market_open(dt.datetime.now(IST).replace(tzinfo=None)) else None)
    def live():
        now = dt.datetime.now(IST).replace(tzinfo=None)
        tab_now, tab_next = st.tabs([":material/bolt: Moving big now", ":material/radar: Likely to move big"])
        with st.spinner("Reading quotes for every F&O stock..."):
            df, notes = build(token, now)
        if df.empty:
            st.warning("No quotes loaded. " + " ".join(notes))
            return
        is_open = market_open(now)
        stamp = f"Updated {now:%H:%M:%S} IST"
        stamp += " · refreshes every 60 s" if is_open else \
            " · market closed: these are the last session's moves (no refresh until 09:15 IST)"
        # option chains for the top movers and the top setups
        cal = _results_cal()
        pre = score(df, now, cal)
        top = pd.concat([df.sort_values("abs", ascending=False).head(SHORTLIST // 2),
                         pre.sort_values("Score", ascending=False).head(SHORTLIST // 2)])["Stock"].unique()
        firsts = _first_reads()
        extra = {}
        if token and len(top):
            exp = orl.expiry(now.date(), orl.DEFAULT)
            idx = df.set_index("Stock")

            def one(s):
                try:
                    r = idx.loc[s]
                    return s, _opt_cols(_chain(token, r["ukey"], exp), r["Last"], 1 if r["Move / ATR"] >= 0 else -1)
                except Exception as e:
                    return s, {"_err": str(e)}
            with ThreadPoolExecutor(5) as ex:
                for s, o in ex.map(one, top):
                    if "_err" in o:
                        notes.append(f"{s} option chain: {o['_err'][:80]}")
                        continue
                    f = firsts.setdefault((now.date(), s), {"iv": o.get("ATM IV"), "pcr": o.get("PCR")})
                    o["IV shift %"] = _pct(o.get("ATM IV"), f["iv"])
                    o["PCR shift"] = (o["PCR"] - f["pcr"]) if o.get("PCR") is not None and f["pcr"] is not None else None
                    extra[s] = o
        for col in ("ATM strike", "ATM CE", "ATM CE %", "ATM PE", "ATM PE %", "ATM IV", "ATM option vol",
                    "ATM CE spread %", "ATM PE spread %", "PCR", "ITM strike", "ITM side", "ITM ltp", "ITM %",
                    "ITM OI", "ITM OI chg %", "ITM spread %", "IV shift %", "PCR shift"):
            df[col] = df["Stock"].map(lambda s, c=col: extra.get(s, {}).get(c))
        scored = score(df, now, cal)

        with tab_now:
            st.caption(stamp)
            n = st.slider("Show top", 10, 60, 25, 5, key="bm_n")
            v = df.sort_values("abs", ascending=False).head(n)
            show = v[["Stock", "Last", "Change %", "Move / ATR", "Volume x normal", "Fut OI chg %", "Buildup",
                      "ATM strike", "ATM CE", "ATM CE %", "ATM PE", "ATM PE %", "ATM IV", "ATM option vol",
                      "ATM CE spread %", "ATM PE spread %"]]

            def paint(row):
                big = any(pd.notna(row[c]) and abs(row[c]) >= 50 for c in ("ATM CE %", "ATM PE %"))
                tone = "rgba(255,193,7,0.28)" if big else ("rgba(46,158,91,0.16)" if row["Change %"] > 0
                                                            else "rgba(209,69,59,0.14)")
                return [f"background-color: {tone}"] * len(row)

            st.dataframe(show.style.apply(paint, axis=1).format(
                {"Last": "{:,.2f}", "Change %": "{:+.2f}", "Move / ATR": "{:+.2f}", "Volume x normal": "{:.1f}x",
                 "Fut OI chg %": "{:+.1f}", "ATM strike": "{:,.0f}", "ATM CE": "{:,.2f}", "ATM CE %": "{:+.0f}%",
                 "ATM PE": "{:,.2f}", "ATM PE %": "{:+.0f}%", "ATM IV": "{:.1f}", "ATM option vol": "{:,.0f}",
                 "ATM CE spread %": "{:.1f}", "ATM PE spread %": "{:.1f}"}, na_rep="-"),
                hide_index=True, width="stretch", height=min(40 + 35 * len(show), 900),
                alt="F&O stocks with the biggest moves now, with their at-the-money option premiums")
            st.caption("Sorted by the move in ATRs (move ÷ 14-day average true range), so a 2 ATR move in a quiet "
                       "stock ranks above a 2% move in a volatile one. Yellow rows: an ATM option premium has moved "
                       "50% or more today. Volume x normal compares today's volume with the 20-day average for "
                       "this time of day. Buildup uses the near-month future's OI against yesterday's close "
                       f"(top {FUT_SHORTLIST} movers). Option columns cover the top {SHORTLIST} shortlisted stocks.")

        with tab_next:
            st.caption(stamp)
            w = scored.sort_values(["Score", "abs"], ascending=False).head(15)
            plans = [{**r, **_plan(r, now)} for r in w.to_dict("records")]
            p = pd.DataFrame(plans)
            show = p[["Stock", "Score", "Why", "Direction", "Last", "Change %", "Move / ATR", "Option", "Trigger",
                      "T1", "T2", "SL1", "Est. premium", "2 lots ₹", "Liquidity", "Buildup", "Volume x normal"]]
            st.dataframe(show.style.format(
                {"Last": "{:,.2f}", "Change %": "{:+.2f}", "Move / ATR": "{:+.2f}", "Trigger": "{:,.2f}",
                 "T1": "{:,.2f}", "T2": "{:,.2f}", "SL1": "{:,.2f}", "Est. premium": "{:,.2f}", "2 lots ₹": "₹{:,.0f}",
                 "Volume x normal": "{:.1f}x"}, na_rep="-"),
                hide_index=True, width="stretch",
                alt="F&O stocks scored for a likely big move, with direction, option, trigger and levels",
                column_config={"Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100,
                                                                        format="%d")})
            with st.expander("How the score works", icon=":material/info:"):
                st.markdown("\n".join(f"- **{k}**: +{v}" for k, v in SCORE.items()))
                st.caption("Direction is the side of today's move. Trigger is the day's high (CE) or low (PE): "
                           "enter only on a break of it. T1/T2/SL1 are 1 / 2 / 1 ATR from the trigger and the option "
                           "is 1 strike in the money, as in option_rules.py. Est. premium is the live price of that "
                           "option when its chain was read, else a Black-Scholes estimate. Liquidity is OK when the "
                           "bid-ask spread is 2% or less. IV and PCR shifts are measured from the first read today, "
                           "so they start counting once this tab has been open during the session.")
        if notes:
            with st.expander(f"Data notes ({len(notes)})", icon=":material/warning:"):
                for n_ in notes:
                    st.caption(n_)

    live()
