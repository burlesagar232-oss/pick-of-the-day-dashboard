"""Paper-trading and backtest views for the Streamlit dashboard."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import backtest as bt
import fno
import live_data as ld
import pages_fno
import pages_traders
import live_pnl
import rupees
from paper import PaperBook

ORDER_HELP = {
    "MARKET": "Fills at the current price.",
    "LIMIT": "BUY fills at or below your price; SELL at or above.",
    "SL": "Stop-limit. When price crosses the trigger, a LIMIT order at your price becomes active.",
    "SL-M": "Stop-market. When price crosses the trigger, it fills at the current price.",
    "GTT": "Good-till-triggered. Rests (across days) until price crosses the trigger, then places a LIMIT at your price.",
    "OCO": "Two-leg GTT for an open position: a target and a stop-loss. Whichever hits first fills; the other is cancelled.",
}


def _universe(data: dict) -> list[str]:
    syms = []
    for p in data["picks"]:
        syms += p.get("nse_symbols", []) + p.get("peer_symbols", [])
    return sorted(dict.fromkeys(syms))


def render_paper_hub(data: dict, live_px: dict, token: str):
    """Paper trading tab: equity and F&O books, each with a live P&L panel."""
    st.title("Paper trading")
    st.info("Simulation only. Nothing here is sent to Upstox or any broker. Orders are matched locally "
            "against live Upstox prices (when your token is set) or prices you enter.", icon=":material/science:")
    every = live_pnl.refresh_control(token)
    t_eq, t_fo = st.tabs([":material/show_chart: Equity", ":material/candlestick_chart: F&O"],
                         key="paper_tabs", on_change="rerun")
    if t_eq.open:
        with t_eq:
            render_paper(data, live_px, token, every)
    if t_fo.open:
        with t_fo:
            pages_fno.render_fno_paper(data, token, every)


def _manual_prices(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            try:
                out[k.strip().upper()] = float(v)
            except ValueError:
                st.warning(f"Ignored: {line}")
    return out


def render_paper(data: dict, live_px: dict, token: str = "", every: int = 0):
    base = {s: v[0] for s, v in live_px.items() if v and v[0] is not None}

    with st.expander("Manual prices (use when live prices are off or the market is closed)"):
        manual = _manual_prices(st.text_area("One per line: SYMBOL=PRICE", placeholder="SBIN=1120\nMCX=4100"))

    def current_prices(book: PaperBook) -> tuple[dict, str | None]:
        syms = {o["symbol"] for o in book.s["orders"] if o["status"] == "OPEN"}
        syms |= {s for s, p in book.s["positions"].items() if p["qty"]}
        prices, err = dict(base), None
        if token and syms:
            keys = live_pnl.equity_keys(token, tuple(sorted(syms)))
            q, err = live_pnl.ltp_by_key(token, keys.values())
            prices.update({s: q[k] for s, k in keys.items() if k in q})
        prices.update(manual)
        return prices, err

    # ---- live account panel: re-runs on its own every `every` seconds ----
    @st.fragment(run_every=every or None)
    def live_panel():
        book = PaperBook()
        prices, err = current_prices(book)
        for e in book.process(prices):
            st.toast(e)
        summ = book.summary(prices)
        c = st.columns(5)
        c[0].metric("Equity", f"₹{summ['equity']:,.0f}")
        c[1].metric("Cash", f"₹{summ['cash']:,.0f}")
        c[2].metric("Total P&L", f"₹{summ['pnl']:,.0f}")
        c[3].metric("Realised", f"₹{summ['realised']:,.0f}")
        c[4].metric("Unrealised", f"₹{summ['unrealised']:,.0f}")
        st.subheader("Positions")
        pos = [r for r in book.positions(prices) if r["qty"] or r["realised"]]
        if pos:
            st.dataframe(pd.DataFrame(pos), hide_index=True, width="stretch")
        else:
            st.caption("No positions.")
        st.subheader("Open orders")
        open_o = [o for o in book.s["orders"] if o["status"] == "OPEN"]
        if open_o:
            df = pd.DataFrame(open_o)[["id", "time", "symbol", "side", "qty", "type", "price", "trigger",
                                       "target", "stop", "triggered", "note"]]
            df["ltp"] = df["symbol"].map(prices)
            st.dataframe(df, hide_index=True, width="stretch")
        else:
            st.caption("No open orders.")
        live_pnl.stamp(err, every)

    live_panel()

    book = PaperBook()
    prices, _ = current_prices(book)
    open_o = [o for o in book.s["orders"] if o["status"] == "OPEN"]
    if open_o:
        a, b = st.columns([3, 1])
        cx = a.selectbox("Cancel order", ["—"] + [o["id"] for o in open_o], key="pp_cx")
        if b.button("Cancel selected", key="pp_cxb") and cx != "—":
            book.cancel(cx)
            st.rerun()

    st.subheader("New order")
    for m in st.session_state.pop("pp_msgs", []):
        st.success(m)
    uni = _universe(data)
    with st.form("order", clear_on_submit=False):
        a, b, c2, d = st.columns(4)
        sym = a.selectbox("Symbol", uni + ["Other…"])
        other = a.text_input("Other symbol", "") if sym == "Other…" else ""
        side = b.radio("Side", ["BUY", "SELL"], horizontal=True)
        qty = c2.number_input("Quantity", min_value=1, value=1, step=1)
        otype = d.selectbox("Order type", list(ORDER_HELP))
        st.caption(ORDER_HELP[otype])
        e, f, g, h = st.columns(4)
        price = e.number_input("Limit price", min_value=0.0, value=0.0, step=0.05,
                               disabled=otype not in ("LIMIT", "SL", "GTT"))
        trigger = f.number_input("Trigger price", min_value=0.0, value=0.0, step=0.05,
                                 disabled=otype not in ("SL", "SL-M", "GTT"))
        target = g.number_input("Target (OCO)", min_value=0.0, value=0.0, step=0.05, disabled=otype != "OCO")
        stop = h.number_input("Stop-loss (OCO)", min_value=0.0, value=0.0, step=0.05, disabled=otype != "OCO")
        add_oco = st.checkbox("After a BUY/SELL fills, attach an OCO exit (target and stop-loss % below)")
        t_pct, s_pct = st.columns(2)
        tp = t_pct.number_input("Target %", min_value=0.1, value=4.0, step=0.5)
        sp = s_pct.number_input("Stop-loss %", min_value=0.1, value=2.0, step=0.5)
        go_ = st.form_submit_button("Place paper order")
    if go_:
        s = (other or sym).upper()
        ref = prices.get(s)
        if ref is None and token:
            keys = live_pnl.equity_keys(token, (s,))
            q, _ = live_pnl.ltp_by_key(token, keys.values())
            ref = q.get(keys.get(s))
        try:
            o = book.place(s, side, int(qty), otype, price or None, trigger or None, target or None, stop or None,
                           ref_price=ref)
            msgs = [f"Paper order {o['id']} placed: {side} {qty} {s} {otype}"]
            if add_oco and otype in ("MARKET", "LIMIT"):
                base_px = price or ref
                if base_px:
                    exit_side = "SELL" if side == "BUY" else "BUY"
                    tgt = base_px * (1 + tp / 100) if side == "BUY" else base_px * (1 - tp / 100)
                    stp = base_px * (1 - sp / 100) if side == "BUY" else base_px * (1 + sp / 100)
                    o2 = book.place(s, exit_side, int(qty), "OCO", target=round(tgt, 2), stop=round(stp, 2),
                                    ref_price=ref, note=f"exit for {o['id']}")
                    msgs.append(f"OCO exit {o2['id']} attached: target {tgt:,.2f}, stop {stp:,.2f}")
                else:
                    st.warning("No price known for this symbol, so the OCO exit was not attached.")
            if ref is not None:
                msgs += book.process({**prices, s: ref})
            st.session_state["pp_msgs"] = msgs
            st.rerun()
        except ValueError as e:
            st.error(str(e))

    st.subheader("Trade log")
    if book.s["trades"]:
        st.dataframe(pd.DataFrame(book.s["trades"][::-1]), hide_index=True, width="stretch")
    else:
        st.caption("No fills yet.")

    with st.expander("Reset paper account"):
        cap = st.number_input("Starting capital (₹)", min_value=10000.0, value=1_000_000.0, step=10000.0)
        if st.button("Reset (clears all paper orders and trades)"):
            book.reset(cap)
            st.rerun()
    st.caption("Positions, P&L and order fills update on the live timer above using Upstox prices. "
               "State is saved in paper_trades.json.")


@st.cache_data(ttl=3600, show_spinner=False)
def _load(sym: str, token: str, start: date, end: date) -> pd.DataFrame:
    if token:
        try:
            up = ld.Upstox(token)
            key = up.equity_key(sym)
            if key:
                df = bt.load_upstox(token, key, start, end)
                if not df.empty:
                    return df
        except Exception:
            pass
    try:
        return bt.load_yahoo(sym, start, end)
    except Exception:
        return pd.DataFrame()


def _bias_group(bias: str) -> str:
    b = (bias or "").lower()
    return "Downside" if "downside" in b else "Upside" if "upside" in b else "Either side"


def _red_rows(df: pd.DataFrame, flag_col: str):
    """Styler that paints rows red where flag_col is True."""
    def paint(row):
        style = "background-color: rgba(209, 69, 59, 0.30); color: #ff8a80; font-weight: bold" if row[flag_col] else ""
        return [style] * len(row)
    return df.style.apply(paint, axis=1).format(precision=2)


def render_backtest(data: dict, token: str):
    st.title("Backtest: pick-of-the-day stocks")
    st.caption("Test today's picks (and their sector peers) on history with the strategies discussed: the pick's "
               "own bias, the famous-trader strategies, your own custom rules, and F&O versions of them.")
    t_pick, t_trader, t_custom, t_fno = st.tabs([":material/star: Pick of the day bias",
                                                 ":material/school: Trader strategies",
                                                 ":material/tune: Custom strategy",
                                                 ":material/candlestick_chart: F&O backtest"],
                                                key="bt_tabs", on_change="rerun")
    if t_pick.open:
        with t_pick:
            _render_pick_backtest(data, token)
    if t_trader.open:
        with t_trader:
            pages_traders.render_trader_backtest(data, token, _universe(data))
    if t_custom.open:
        with t_custom:
            _render_custom_backtest(data, token)
    if t_fno.open:
        with t_fno:
            _render_fno_backtest(data, token)


@st.cache_data(ttl=3600, show_spinner=False)
def _load_index(sym: str, start: date, end: date) -> pd.DataFrame:
    import yfinance as yf
    df = yf.Ticker(fno.INDEX_YF[sym]).history(start=start, end=end + timedelta(days=1), auto_adjust=False)
    if df.empty:
        return df
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].astype(float)
    return df.dropna(subset=["open", "high", "low", "close"])


FNO_INSTRUMENTS = {
    "FUT": "Futures (long / short)",
    "BUY_OPT": "Buy options (CE on long, PE on short)",
    "SELL_OPT": "Sell options (PE on long, CE on short)",
    "BULL_BEAR_SPREAD": "Debit spread (bull call / bear put)",
    "SHORT_STRADDLE": "Short straddle (neutral)",
    "SHORT_STRANGLE": "Short strangle (neutral)",
    "IRON_CONDOR": "Iron condor (neutral)",
}
NEUTRAL = {"SHORT_STRADDLE", "SHORT_STRANGLE", "IRON_CONDOR"}


def _render_fno_backtest(data: dict, token: str):
    st.caption("Backtests futures and option strategies on NSE F&O stocks and indices using daily history. "
               "P&L is in rupees with real lot sizes. Option premiums are ESTIMATES (Black-Scholes with "
               "20-day realised volatility), because historical option prices are not available here. "
               "Past results do not predict future returns.")
    cons, _src = pages_fno._contracts()
    unds = fno.underlyings(cons) if not cons.empty else pd.DataFrame(columns=["underlying", "lot_size", "type"])
    lots = dict(zip(unds["underlying"], unds["lot_size"]))
    picks = [s for p in data["picks"] for s in p.get("nse_symbols", []) if s in lots]
    down_research = {s for p in data["picks"] if "downside" in p["bias"].lower() for s in p.get("nse_symbols", [])}
    all_u = list(dict.fromkeys(picks + [u for u in ("NIFTY", "BANKNIFTY", "FINNIFTY") if u in lots]
                               + sorted(lots)))

    with st.form("fno_bt"):
        a, b = st.columns([3, 1])
        default = picks + [u for u in ("NIFTY", "BANKNIFTY") if u in lots]
        syms = a.multiselect("Underlyings (today's picks and indices preselected)", all_u, default=default,
                             key="fb_syms")
        years = b.slider("History (years)", 1, 5, 2, key="fb_years")
        c, d, e = st.columns(3)
        inst = c.selectbox("Instrument / structure", list(FNO_INSTRUMENTS), key="fb_inst",
                           format_func=FNO_INSTRUMENTS.get)
        rule = d.selectbox("Entry rule", ["trend", "breakout", "rsi_reversion", "volume_spike", "schedule"],
                           key="fb_rule",
                           format_func=lambda s: {"trend": "Trend score (20/50-day average + momentum)",
                                                  "breakout": "Breakout (20-day high/low)",
                                                  "rsi_reversion": "RSI mean reversion",
                                                  "volume_spike": "Volume spike + big move",
                                                  "schedule": "Fixed schedule (every N days)"}[s])
        direction = e.segmented_control("Direction", ["Both", "Long only", "Short only"], default="Both",
                                        key="fb_dir")
        f, g, h, i = st.columns(4)
        otm = f.number_input("Strike distance OTM %", 0.0, 15.0, 0.0, 0.5, key="fb_otm",
                             help="0 = at the money. Used for options and spreads.")
        width = g.number_input("Spread / wing width %", 0.5, 15.0, 3.0, 0.5, key="fb_width")
        dte = h.number_input("Days to expiry at entry", 3, 90, 30, key="fb_dte")
        n_lots = i.number_input("Lots per trade", 1, 50, 1, key="fb_lots")
        j, k, l, m = st.columns(4)
        hold = j.number_input("Max holding days", 1, 60, 5, key="fb_hold")
        stop = k.number_input("Underlying stop-loss %", 0.5, 30.0, 3.0, 0.5, key="fb_stop")
        tgt = l.number_input("Underlying target %", 0.5, 50.0, 6.0, 0.5, key="fb_tgt")
        cost = m.number_input("Costs per lot per leg (₹)", 0.0, 2000.0, 100.0, 10.0, key="fb_cost",
                              help="Brokerage, STT, exchange and GST for the round trip (estimate).")
        run = st.form_submit_button("Run F&O backtest", type="primary")
    if not run:
        st.caption("Neutral structures (straddle, strangle, iron condor) ignore direction and exit on days held; "
                   "use the fixed schedule rule with them.")
        return
    if not syms:
        st.warning("Choose at least one underlying.")
        return

    end = date.today()
    start = end - timedelta(days=365 * years + 60)
    frames, missing = {}, []
    bar = st.progress(0.0, "Loading history...")
    for n, s in enumerate(syms):
        df = _load_index(s, start, end) if s in fno.INDEX_YF else _load(s, token, start, end)
        if df is None or df.empty or len(df) < 60:
            missing.append(s)
        else:
            frames[s] = df
        bar.progress((n + 1) / len(syms), f"Loaded {s}")
    bar.empty()
    if missing:
        st.warning("No history for: " + ", ".join(missing))
    if not frames:
        st.error("No data loaded.")
        return

    neutral = inst in NEUTRAL
    p = {"lookback": 20, "rsi_low": 30, "rsi_high": 70, "vol_mult": 2.0, "min_move": 2.0, "hold": int(hold),
         "stop_pct": 1000.0 if neutral else stop, "target_pct": 1000.0 if neutral else tgt, "dte": int(dte),
         "allow_short": direction != "Long only" and not neutral, "short_only": direction == "Short only"}
    und = bt.run(frames, rule, p)
    if und.empty:
        st.info("No trades with these settings.")
        return
    ft = bt.fno_pnl(und, inst, lots, n_lots=int(n_lots), otm_pct=otm, dte=int(dte),
                    margin_pct=fno.MARGIN_PCT, cost_per_lot=cost, width_pct=width).sort_values("exit_date")

    rm = bt.rupee_metrics(ft)
    losing = rm.get("Net P&L (₹)", 0) < 0
    (st.error if losing else st.success)(
        f"{FNO_INSTRUMENTS[inst]}: net ₹{rm['Net P&L (₹)']:,.0f} over {rm['Trades']} trades, "
        f"win rate {rm['Win rate %']}%, profit factor {rm['Profit factor']}.",
        title="Losing strategy" if losing else "Profitable on this history",
        icon=":material/trending_down:" if losing else ":material/trending_up:")
    cols = st.columns(5)
    for col, key in zip(cols, ["Net P&L (₹)", "Win rate %", "Profit factor", "Max drawdown (₹)",
                               "Avg capital per trade (₹)"]):
        v = rm[key]
        col.metric(key, f"{v:,.0f}" if "₹" in key else f"{v}")

    eq = ft.assign(equity=ft["pnl_rs"].cumsum())
    fig = go.Figure(go.Scatter(x=eq["exit_date"], y=eq["equity"], name="Cumulative P&L (₹)",
                               line=dict(color="#d1453b" if losing else "#2e9e5b")))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="₹",
                      title="Cumulative P&L (₹)")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Results per underlying")
    by = ft.groupby("symbol").agg(trades=("pnl_rs", "size"),
                                  win_rate=("pnl_rs", lambda r: round((r > 0).mean() * 100, 1)),
                                  net_pnl_rs=("pnl_rs", "sum"), avg_pnl_rs=("pnl_rs", "mean"),
                                  avg_capital_rs=("capital_rs", "mean"),
                                  avg_ret_on_capital=("ret_on_capital_pct", "mean")).round(1).reset_index()
    by.insert(1, "lot_size", by["symbol"].map(lots))
    trend_down = set()
    for s, df in frames.items():
        try:
            if bt.trend_check(df)["trend"] == "Downside":
                trend_down.add(s)
        except Exception:
            pass
    by["downside"] = by["symbol"].isin(trend_down | down_research)
    by["red"] = (by["net_pnl_rs"] < 0) | by["downside"]
    by = by.sort_values("net_pnl_rs")
    st.dataframe(_red_rows(by.drop(columns=["red"]).assign(_r=by["red"]), "_r").hide(["_r"], axis=1),
                 hide_index=True, width="stretch",
                 column_config={"downside": st.column_config.CheckboxColumn("Downside trend / bias")})
    st.caption("Red rows lost money on this history or are trending down now (below 20- and 50-day averages "
               "and down over 20 days) or carry a downside research bias.")

    with st.expander(f"All F&O trades ({len(ft)})"):
        st.dataframe(ft, hide_index=True, width="stretch")
        st.download_button("Download trades CSV", ft.to_csv(index=False), "fno_backtest_trades.csv")
    st.caption("Estimates: premiums use realised volatility (real implied volatility is usually higher, which "
               "makes option buying costlier and selling richer than shown). Futures use fair value. Margin "
               f"≈ {fno.MARGIN_PCT:.0%} of contract value; real SPAN margins differ.")


def _render_pick_backtest(data: dict, token: str):
    st.caption("Only today's pick-of-the-day shares. Checks their current price trend and tests each research "
               "bias on history: Upside picks are tested long only, Downside picks short only, Either side both "
               "ways. Past results do not predict future returns.")
    groups = ["Upside", "Downside", "Either side"]
    chosen = st.pills("Bias to include", groups, selection_mode="multi", default=groups,
                      key="pk_bias")
    rows = []
    for p in data["picks"]:
        g = _bias_group(p["bias"])
        if g in (chosen or []):
            for s in p.get("nse_symbols", []):
                rows.append({"symbol": s, "name": p["name"], "bias": p["bias"], "group": g})
    if not rows:
        st.info("No picks match the selected bias. Add 'Either side' to include the rest of today's picks.")
        return
    if "Downside" in (chosen or []) and not any(r["group"] == "Downside" for r in rows):
        st.caption("No pick has a downside bias in today's research. The trend check below still flags any "
                   "pick whose price is trending down.")

    end = date.today()
    start = end - timedelta(days=365 * 2 + 60)
    frames, missing = {}, []
    with st.spinner("Loading price history for the picks..."):
        for r in rows:
            df = _load(r["symbol"], token, start, end)
            if df is None or df.empty or len(df) < 60:
                missing.append(r["symbol"])
            else:
                frames[r["symbol"]] = df
    if missing:
        st.warning("No history for: " + ", ".join(missing))
    if not frames:
        st.error("No data loaded. Set your Upstox token in the sidebar or install yfinance.")
        return

    # ---- Trend check ----
    st.subheader("Current trend check")
    tc = []
    for r in rows:
        if r["symbol"] in frames:
            tc.append({"symbol": r["symbol"], "name": r["name"], "research bias": r["bias"],
                       **bt.trend_check(frames[r["symbol"]])})
    tcdf = pd.DataFrame(tc)
    tcdf["downside"] = (tcdf["trend"] == "Downside") | tcdf["research bias"].str.lower().str.contains("downside")
    tcdf = tcdf.sort_values(["downside", "20d %"], ascending=[False, True])
    down = tcdf[tcdf["downside"]]
    if not down.empty:
        st.error(", ".join(f"{r['name']} ({r['symbol']}, {r['trend'].lower()} trend, 20d {r['20d %']:+.2f}%)"
                           for r in down.to_dict("records")),
                 title="Downside bias", icon=":material/trending_down:")
    else:
        st.success("None of the selected picks is trending down right now.", icon=":material/trending_up:")
    st.dataframe(_red_rows(tcdf, "downside"), hide_index=True, width="stretch",
                 column_config={"downside": st.column_config.CheckboxColumn("Downside")})
    st.caption("Red rows are downside bias: research bias is downside, or price is below its 20- and 50-day "
               "averages and down over 20 days. Daily closes, so this reflects the last completed session.")

    # ---- Bias backtest ----
    st.subheader("Does the bias work on history?")
    with st.form("pick_bt"):
        a, b, c, d = st.columns(4)
        strat = a.selectbox("Entry rule", ["breakout", "rsi_reversion", "volume_spike"], key="pk_strat",
                            format_func=lambda s: {"breakout": "Breakout (N-day high/low)",
                                                   "rsi_reversion": "RSI mean reversion",
                                                   "volume_spike": "Volume spike + big move"}[s])
        hold = b.number_input("Max holding days", 1, 30, 5, key="pk_hold")
        stop = c.number_input("Stop-loss %", 0.5, 20.0, 3.0, 0.5, key="pk_stop")
        tgt = d.number_input("Target %", 0.5, 40.0, 6.0, 0.5, key="pk_tgt")
        run = st.form_submit_button("Run pick-of-the-day backtest", type="primary")
    if not run:
        return
    base = {"lookback": 20, "rsi_low": 30, "rsi_high": 70, "vol_mult": 2.0, "min_move": 2.0, "hold": hold,
            "stop_pct": stop, "target_pct": tgt, "dte": 30}
    all_trades, summary = [], []
    for r in rows:
        s = r["symbol"]
        if s not in frames:
            continue
        p = dict(base, allow_short=r["group"] != "Upside", short_only=r["group"] == "Downside")
        tr = bt.run({s: frames[s]}, strat, p)
        tr = _rs(tr, stop)
        tested = {"Upside": "Long only", "Downside": "Short only"}.get(r["group"], "Long and short")
        m = bt.metrics(tr) if not tr.empty else {}
        summary.append({"symbol": s, "name": r["name"], "research bias": r["bias"], "tested": tested,
                        "trades": m.get("Trades", 0), "win rate %": m.get("Win rate %"),
                        "net P&L ₹": round(tr["P&L ₹"].sum()) if not tr.empty else None,
                        "avg return %": m.get("Avg return %"), "sum of returns %": m.get("Sum of returns %"),
                        "avg option %": round(tr["atm_option_ret_pct"].mean(), 1) if not tr.empty else None,
                        "downside": r["group"] == "Downside"})
        if not tr.empty:
            all_trades.append(tr.assign(bias=r["bias"]))
    sm = pd.DataFrame(summary)
    st.dataframe(_red_rows(sm, "downside").format({c: rupees.fmt for c in ["net P&L ₹"] if c in sm}, na_rep="-"), hide_index=True,
                 width="stretch", alt="Pick-of-the-day backtest by stock with net P&L in rupees",
                 column_config={"downside": st.column_config.CheckboxColumn("Downside")})
    st.caption(rupees.CAPTION)
    if all_trades:
        trades = pd.concat(all_trades).sort_values("entry_date")
        st.metric("Net P&L, all picks", rupees.fmt(trades["P&L ₹"].sum()), border=True, width="content")
        st.dataframe(pd.DataFrame({"Stock (per trade)": bt.metrics(trades, "stock_ret_pct"),
                                   "ATM option estimate": bt.metrics(trades, "atm_option_ret_pct")}),
                     width="stretch")
        with st.expander(f"All trades ({len(trades)})"):
            st.dataframe(trades, hide_index=True, width="stretch")
    else:
        st.info("No trades with these settings.")


def _rs(trades: pd.DataFrame, stop_pct: float) -> pd.DataFrame:
    """Adds Qty and P&L ₹ (rupees.py sizing; the stop is stop_pct below/above entry)."""
    if trades is None or trades.empty:
        return trades
    t = trades.assign(_stop=trades["entry"] * (1 - stop_pct / 100))
    return rupees.add(t, stop_col="_stop").drop(columns="_stop")


def _render_custom_backtest(data: dict, token: str):
    st.caption("Tests a stock-picking rule on daily history, then estimates what an at-the-money option on each "
               "pick would have returned. Past results do not predict future returns.")
    uni = _universe(data)
    c1, c2 = st.columns([2, 1])
    syms = c1.multiselect("Stocks (F&O names from the picks and their peers)", uni, default=uni[:15])
    extra = c1.text_input("Add more NSE symbols (comma-separated)", "")
    syms += [s.strip().upper() for s in extra.split(",") if s.strip()]
    years = c2.slider("History (years)", 1, 5, 2)
    strat = c2.selectbox("Strategy", ["breakout", "rsi_reversion", "volume_spike", "momentum_rank"],
                         format_func=lambda s: {"breakout": "Breakout (N-day high/low)",
                                                "rsi_reversion": "RSI mean reversion",
                                                "volume_spike": "Volume spike + big move",
                                                "momentum_rank": "Momentum ranking (top/bottom K)"}[s])
    p = {}
    a, b, c, d = st.columns(4)
    if strat in ("breakout", "momentum_rank"):
        p["lookback"] = a.number_input("Lookback days", 5, 120, 20)
    if strat == "momentum_rank":
        p["top_k"] = b.number_input("Top/bottom K", 1, 10, 3)
    if strat == "rsi_reversion":
        p["rsi_low"] = a.number_input("RSI buy below", 5, 50, 30)
        p["rsi_high"] = b.number_input("RSI sell above", 50, 95, 70)
    if strat == "volume_spike":
        p["vol_mult"] = a.number_input("Volume × 20-day avg", 1.0, 10.0, 2.0, 0.5)
        p["min_move"] = b.number_input("Min day move %", 0.5, 10.0, 2.0, 0.5)
    p["hold"] = c.number_input("Max holding days", 1, 30, 5)
    p["allow_short"] = d.checkbox("Allow shorts (PE)", value=True)
    e, f, g = st.columns(3)
    p["stop_pct"] = e.number_input("Stop-loss %", 0.5, 20.0, 3.0, 0.5)
    p["target_pct"] = f.number_input("Target %", 0.5, 40.0, 6.0, 0.5)
    p["dte"] = g.number_input("Option days to expiry at entry", 7, 90, 30)

    if not st.button("Run backtest", type="primary"):
        return
    end = date.today()
    start = end - timedelta(days=365 * years + 60)
    frames, missing = {}, []
    bar = st.progress(0.0, "Loading history...")
    for i, s in enumerate(syms):
        df = _load(s, token, start, end)
        if df is None or df.empty:
            missing.append(s)
        else:
            frames[s] = df
        bar.progress((i + 1) / max(1, len(syms)), f"Loaded {s}")
    bar.empty()
    if missing:
        st.warning("No history for: " + ", ".join(missing))
    if not frames:
        st.error("No data loaded. Set your Upstox token in the sidebar or install yfinance.")
        return
    trades = bt.run(frames, strat, p)
    if trades.empty:
        st.info("No trades with these settings.")
        return
    trades = _rs(trades.sort_values("entry_date"), p["stop_pct"])
    ms, mo = bt.metrics(trades, "stock_ret_pct"), bt.metrics(trades, "atm_option_ret_pct")
    st.subheader("Results")
    k1, k2, k3 = st.columns(3)
    k1.metric("Trades", len(trades))
    k2.metric("Net P&L", rupees.fmt(trades["P&L ₹"].sum()))
    k3.metric("Avg P&L per trade", rupees.fmt(trades["P&L ₹"].mean()))
    st.dataframe(pd.DataFrame({"Stock (per trade)": ms, "ATM option estimate": mo}), width="stretch")

    eq = trades.sort_values("exit_date").assign(cum_rs=lambda t: t["P&L ₹"].cumsum())
    fig = go.Figure(go.Scatter(x=eq["exit_date"], y=eq["cum_rs"], name="Cumulative P&L (₹)"))
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Cumulative P&L (₹)")
    st.plotly_chart(fig, width="stretch")
    st.caption(rupees.CAPTION + " The % tables above are the same trades as a share of the entry price.")

    st.subheader("Which stocks the rule picks best")
    by = trades.groupby("symbol").agg(trades=("stock_ret_pct", "size"),
                                      win_rate=("stock_ret_pct", lambda r: round((r > 0).mean() * 100, 1)),
                                      net_pnl=("P&L ₹", "sum"),
                                      avg_stock_ret=("stock_ret_pct", "mean"),
                                      avg_option_ret=("atm_option_ret_pct", "mean")).round(2)
    by = by.rename(columns={"net_pnl": "Net P&L ₹"})
    st.dataframe(by.sort_values("Net P&L ₹", ascending=False).style.format({"Net P&L ₹": rupees.fmt}, na_rep="-"),
                 width="stretch", alt="Backtest by stock with net P&L in rupees")

    st.subheader("Latest signals (would trigger on the next open)")
    latest = []
    sigs = bt.momentum_rank(frames, p) if strat == "momentum_rank" else None
    for s, df in frames.items():
        sg = sigs[s] if sigs else bt.signals(df, strat, p)
        if len(sg) and sg.iloc[-1] != 0:
            latest.append({"symbol": s, "signal": "LONG / CE" if sg.iloc[-1] > 0 else "SHORT / PE",
                           "last_close": round(df["close"].iloc[-1], 2), "date": df.index[-1].date()})
    st.dataframe(pd.DataFrame(latest), hide_index=True, width="stretch") if latest else st.caption("No signals on the last bar.")

    with st.expander(f"All trades ({len(trades)})"):
        st.dataframe(trades, hide_index=True, width="stretch")
        st.download_button("Download trades CSV", trades.to_csv(index=False), "backtest_trades.csv")
