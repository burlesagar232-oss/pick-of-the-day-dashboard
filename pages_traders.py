"""Streamlit views for the trader strategies (see trader_strategies.py).

- Backtest → "Trader strategies" tab: rules, backtest one strategy or compare all six, latest setups,
  and a button that sends a setup to Paper trading as a stop order with a bracket exit.
- Dashboard → "Trader strategy setups" under the intraday trade plans: today's setups on each pick.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import backtest as bt
import rupees
import trader_strategies as ts
from paper import PaperBook

HISTORY_DAYS = 420          # enough daily bars for 200-day averages and 52-week highs


def _load(sym: str, token: str, start: date, end: date) -> pd.DataFrame:
    import pages_extra  # local import: pages_extra imports this module
    return pages_extra._load(sym, token, start, end)


def rules_box(key: str):
    s = ts.STRATEGIES[key]
    with st.container(border=True):
        st.markdown(f"**{s.label}** · {s.timeframe}")
        st.caption(f":material/info: {ts.DISCLAIMER}")
        for r in s.rules:
            st.markdown(f"- {r}")
        st.caption(f"Source: {s.source}")


def _params_ui(key: str, prefix: str) -> dict:
    s = ts.STRATEGIES[key]
    d, p = s.defaults, {}
    a, b, c, e = st.columns(4)
    if key == "crabel_nr7":
        p["filter"] = a.selectbox("Setup day", ["NR7", "NR4", "NR7 + inside day", "NR4 + inside day", "Inside day"],
                                  key=f"{prefix}flt")
    if key == "holy_grail":
        p["adx_min"] = a.number_input("ADX above", 15.0, 60.0, d["adx_min"], 1.0, key=f"{prefix}adx")
    if key == "minervini_vcp":
        p["max_stop_pct"] = a.number_input("Max stop %", 2.0, 20.0, d["max_stop_pct"], 0.5, key=f"{prefix}ms")
        p["max_last_depth"] = b.number_input("Last contraction ≤ %", 3.0, 30.0, d["max_last_depth"], 1.0,
                                             key=f"{prefix}ld")
    if key == "turtle":
        sysn = a.radio("System", ["System 1 (20/10)", "System 2 (55/20)"], key=f"{prefix}sys", horizontal=True)
        p["lookback"], p["exit_n"] = (20, 10) if sysn.startswith("System 1") else (55, 20)
        p["n_stop"] = b.number_input("Stop in N (ATR)", 0.5, 5.0, d["n_stop"], 0.5, key=f"{prefix}n")
    if key == "darvas":
        p["max_box_pct"] = a.number_input("Max box height %", 3.0, 40.0, d["max_box_pct"], 1.0, key=f"{prefix}bx")
    p["hold"] = c.number_input("Max holding days", 1, 250, int(d["hold"]), key=f"{prefix}hold")
    tr = e.number_input("Target in R (0 = none)", 0.0, 10.0, float(d.get("target_r") or 0.0), 0.5,
                        key=f"{prefix}tr")
    p["target_r"] = tr or None
    if not s.long_only:
        p["allow_short"] = st.checkbox("Allow shorts", value=True, key=f"{prefix}sh")
    return p


def _load_frames(syms: list[str], token: str, days: int) -> dict[str, pd.DataFrame]:
    end = date.today()
    start = end - timedelta(days=days)
    frames, missing = {}, []
    bar = st.progress(0.0, "Loading daily history...")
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
    return frames


def render_trader_backtest(data: dict, token: str, universe: list[str]):
    st.caption("Strategies modelled on the published methods of well-known traders, tested on daily candles from "
               "Upstox (or Yahoo Finance). Each one is a published interpretation, not the trader's exact system. "
               "Past results do not predict future returns.")
    keys = list(ts.STRATEGIES)
    c1, c2 = st.columns([2, 1])
    mode = c2.radio("Mode", ["One strategy", "Compare all six"], key="tr_mode", horizontal=True)
    syms = c1.multiselect("Stocks", universe, default=universe[:15], key="tr_syms")
    extra = c1.text_input("Add more NSE symbols (comma-separated)", "", key="tr_extra")
    syms += [s.strip().upper() for s in extra.split(",") if s.strip()]
    years = c2.slider("History (years)", 1, 5, 2, key="tr_years")

    if mode == "Compare all six":
        for k in keys:
            with st.expander(ts.STRATEGIES[k].label, icon=":material/person:"):
                rules_box(k)
        if not st.button("Run all six", type="primary", key="tr_all"):
            return
        frames = _load_frames(syms, token, 365 * years + HISTORY_DAYS)
        if not frames:
            st.error("No data loaded. Set your Upstox token in the sidebar or install yfinance.")
            return
        cutoff = date.today() - timedelta(days=365 * years)
        rows, all_t = [], []
        for k in keys:
            t = ts.run(frames, k)
            t = t[t["entry_date"] >= cutoff] if not t.empty else t
            t = rupees.add(t, stop_col="initial_stop")
            m = {"Trades": 0}
            if not t.empty:
                m = {"Net P&L ₹": round(t["P&L ₹"].sum()), "Avg P&L ₹": round(t["P&L ₹"].mean()), **bt.metrics(t)}
                m["Avg R"] = round(t["r_multiple"].mean(), 2)
                m["Total R"] = round(t["r_multiple"].sum(), 1)
                all_t.append(t)
            rows.append({"Strategy": ts.STRATEGIES[k].label, "Timeframe": ts.STRATEGIES[k].timeframe, **m})
        st.subheader("Comparison (default settings)")
        st.dataframe(pd.DataFrame(rows).style.format({"Net P&L ₹": rupees.fmt, "Avg P&L ₹": rupees.fmt}, na_rep="-"),
                     hide_index=True, width="stretch", alt="Strategy comparison with net P&L in rupees")
        st.caption(rupees.CAPTION + " Avg R and Total R are the same results in units of the risk taken on each "
                   "trade (entry to stop). "
                   "The intraday strategies are tested on daily candles here, which only approximates them: "
                   "Crabel and 80-20 trades exit at the day's close, and the 80-20 stop (the day's low or high) "
                   "is not re-checked on the entry day.")
        if all_t:
            t = pd.concat(all_t).sort_values("exit_date")
            fig = go.Figure()
            for name, g in t.groupby("strategy"):
                fig.add_trace(go.Scatter(x=g["exit_date"], y=g["P&L ₹"].cumsum(), name=name))
            fig.update_layout(height=400, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Cumulative P&L (₹)",
                              legend=dict(orientation="h"))
            st.plotly_chart(fig, width="stretch")
        return

    key = st.selectbox("Strategy", keys, format_func=lambda k: f"{ts.STRATEGIES[k].label} ({ts.STRATEGIES[k].timeframe})",
                       key="tr_key")
    rules_box(key)
    p = _params_ui(key, f"tr_{key}_")
    p["dte"] = 30
    if st.button("Run backtest", type="primary", key="tr_run"):
        st.session_state["tr_last"] = {"key": key, "p": p, "syms": list(syms), "years": years}
    last = st.session_state.get("tr_last")
    if not last or last["key"] != key:     # results stay on screen (e.g. for the paper-trade form) until changed
        return
    p, syms, years = last["p"], last["syms"], last["years"]
    frames = _load_frames(syms, token, 365 * years + HISTORY_DAYS)
    if not frames:
        st.error("No data loaded. Set your Upstox token in the sidebar or install yfinance.")
        return
    trades = ts.run(frames, key, p)
    cutoff = date.today() - timedelta(days=365 * years)
    if not trades.empty:
        trades = trades[trades["entry_date"] >= cutoff].sort_values("entry_date")
        trades = rupees.add(trades, stop_col="initial_stop")
    if trades.empty:
        st.info("No trades with these settings.")
    else:
        ms, mo = bt.metrics(trades, "stock_ret_pct"), bt.metrics(trades, "atm_option_ret_pct")
        st.subheader("Results")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Trades", len(trades))
        k2.metric("Win rate", f"{(trades['r_multiple'] > 0).mean() * 100:.1f}%")
        k3.metric("Avg P&L per trade", rupees.fmt(trades["P&L ₹"].mean()),
                  help=f"{trades['r_multiple'].mean():+.2f}R per trade")
        k4.metric("Net P&L", rupees.fmt(trades["P&L ₹"].sum()), help=f"{trades['r_multiple'].sum():+.1f}R in total")
        st.caption(rupees.CAPTION)
        st.dataframe(pd.DataFrame({"Stock (per trade)": ms, "ATM option estimate": mo}), width="stretch")
        fig = go.Figure(go.Scatter(x=trades.sort_values("exit_date")["exit_date"],
                                   y=trades.sort_values("exit_date")["P&L ₹"].cumsum(), name="Cumulative P&L (₹)"))
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Cumulative P&L (₹)")
        st.plotly_chart(fig, width="stretch")
        st.caption("Exits: " + ", ".join(f"{k} {v}" for k, v in trades["exit_reason"].value_counts().items()) +
                   ". When a daily candle touches both the stop and the entry or target, the stop is counted.")
        by = trades.groupby("symbol").agg(trades=("r_multiple", "size"),
                                          win_rate=("r_multiple", lambda r: round((r > 0).mean() * 100, 1)),
                                          net_pnl_rs=("P&L ₹", "sum"), avg_pnl_rs=("P&L ₹", "mean"),
                                          avg_R=("r_multiple", "mean"), total_R=("r_multiple", "sum"),
                                          avg_stock_ret=("stock_ret_pct", "mean")).round(2)
        by = by.rename(columns={"net_pnl_rs": "Net P&L ₹", "avg_pnl_rs": "Avg P&L ₹"})
        st.dataframe(by.sort_values("Net P&L ₹", ascending=False).style.format(
            {"Net P&L ₹": rupees.fmt, "Avg P&L ₹": rupees.fmt}, na_rep="-"), width="stretch",
            alt="Backtest results by stock with rupee P&L")
        with st.expander(f"All trades ({len(trades)})"):
            st.dataframe(trades, hide_index=True, width="stretch")
            st.download_button("Download trades CSV", trades.to_csv(index=False), f"{key}_trades.csv")

    st.subheader("Setups for the next session")
    rows = []
    for s, df in frames.items():
        r = ts.latest_setup(df, key, p)
        if r["Status"] != "No setup":
            rows.append({"Symbol": s, "Last close": round(float(df["close"].iloc[-1]), 2), **r})
    if rows:
        out = pd.DataFrame(rows).drop(columns=["Strategy", "Timeframe", "_stretch"], errors="ignore")
        st.dataframe(out, hide_index=True, width="stretch")
        paper_form(rows, key, p, "tr_paper")
    else:
        st.caption("No setups on the last bar.")


def paper_form(rows: list[dict], key: str, p: dict, form_key: str):
    """Send a setup to Paper trading: a stop order at the trigger, with an OCO bracket that is attached
    when it fills (target = the setup's target, else 2R)."""
    rows = [r for r in rows if r.get("Trigger") and r.get("Stop") and r.get("Side") in ("Long", "Short")]
    if not rows:
        return
    with st.form(form_key):
        st.markdown("**Send a setup to Paper trading** (local simulator, nothing goes to a broker)")
        a, b = st.columns([2, 1])
        pick = a.selectbox("Setup", range(len(rows)),
                           format_func=lambda i: f"{rows[i]['Symbol']} {rows[i]['Side']} @ {rows[i]['Trigger']:,.2f}")
        qty = b.number_input("Quantity", 1, 100000, 1)
        go_ = st.form_submit_button("Place paper order", icon=":material/send:")
    if not go_:
        return
    r = rows[pick]
    long = r["Side"] == "Long"
    trig, stop = float(r["Trigger"]), float(r["Stop"])
    tgt = r.get("Target") or trig + (2 if long else -2) * abs(trig - stop)
    try:
        o = PaperBook().place(r["Symbol"], "BUY" if long else "SELL", int(qty), "SL-M", trigger=round(trig, 2),
                              ref_price=r.get("Last close"), then_target=round(float(tgt), 2),
                              then_stop=round(stop, 2), note=f"{ts.STRATEGIES[key].label} setup")
        st.success(f"Paper order {o['id']} placed: {o['side']} {qty} {r['Symbol']} stop-market at {trig:,.2f}. "
                   f"On fill, an OCO exit is attached (target {tgt:,.2f}, stop {stop:,.2f}). "
                   f"It fills when Paper trading sees live prices.")
    except ValueError as e:
        st.error(f"{e} The setup's trigger may already be behind the last price.")


@st.cache_data(ttl=1800, show_spinner=False)
def _daily(sym: str, token: str, today: date) -> pd.DataFrame:
    return _load(sym, token, today - timedelta(days=HISTORY_DAYS), today)


def render_pick_setups(picks: list[dict], token: str, setups: dict, pick_symbol, today: date):
    """Dashboard table: each pick against all six strategies, refined with today's intraday candles."""
    st.subheader("Trader strategy setups")
    st.caption("Each pick checked against six strategies modelled on well-known traders' published methods. "
               "These are interpretations, not the traders' exact systems. A screening aid, not advice.")
    if not st.toggle("Scan picks for trader setups", value=True, key="tr_scan"):
        return []
    keys = list(ts.STRATEGIES)
    only = st.segmented_control("Show", ["Setups only", "Everything"], default="Setups only", key="tr_show")
    rows = []
    with st.spinner("Scanning picks..."):
        for p in picks:
            sym = pick_symbol(p)
            if any(r["Pick"] == sym for r in rows):
                continue
            daily = _daily(sym, token, today)
            if daily is None or daily.empty:
                continue
            s = setups.get(sym)
            day = s.day if s is not None and not s.error and s.session == today else None
            if day is not None:          # today's session is live: judge setups on bars before today
                daily = daily[pd.to_datetime(daily.index).date < today]
            for k in keys:
                r = ts.latest_setup(daily, k)
                # Holy Grail also runs on the intraday candles, where Raschke traded it
                if k == "holy_grail" and s is not None and not s.error and len(s.day) > 40:
                    ri = ts.latest_setup(s.day[["open", "high", "low", "close", "volume"]], k)
                    if ri["Status"] != "No setup":
                        r = {**ri, "Detail": ri["Detail"] + " (intraday candles)"}
                r = ts.live_intraday_status(r, k, day)
                rows.append({"Pick": sym, "Last": round(float(daily["close"].iloc[-1]), 2), **r})
    if not rows:
        st.caption("No daily history loaded for the picks.")
        return []
    df = pd.DataFrame(rows).drop(columns=["Timeframe", "_stretch"], errors="ignore")
    shown = df if only == "Everything" else df[df["Status"] != "No setup"]
    if shown.empty:
        st.caption("No pick has a trader-strategy setup today. Choose Everything to see why.")
    else:
        st.dataframe(shown.style.format({c: "{:,.2f}" for c in ("Last", "Trigger", "Stop", "Target")}, na_rep="-"),
                     hide_index=True, width="stretch")
    with st.expander("Strategy rules", icon=":material/menu_book:"):
        for k in keys:
            rules_box(k)
    hits = [{"Symbol": r["Pick"], "Last close": r["Last"], **r} for r in rows
            if r["Status"] != "No setup"]
    for k in keys:
        kr = [r for r in hits if r["Strategy"] == ts.STRATEGIES[k].label]
        if kr and any(r.get("Trigger") for r in kr):
            with st.expander(f"Paper trade a {ts.STRATEGIES[k].label} setup", icon=":material/send:"):
                paper_form(kr, k, ts.params(k), f"pick_paper_{k}")
    return rows


BT_YEARS = 2


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _stock_strategy_stats(sym: str, token: str, today: date) -> pd.DataFrame:
    """Each of the six strategies backtested on this one stock over the last BT_YEARS years."""
    df = _load(sym, token, today - timedelta(days=365 * BT_YEARS + HISTORY_DAYS), today)
    if df is None or len(df) < 60:
        return pd.DataFrame()
    cutoff = today - timedelta(days=365 * BT_YEARS)
    out = []
    for k in ts.STRATEGIES:
        try:
            t = pd.DataFrame(ts.simulate(df, k, sym))
        except Exception:
            t = pd.DataFrame()
        t = t[t["entry_date"] >= cutoff] if not t.empty else t
        if t.empty:
            out.append({"key": k, "Trades": 0})
            continue
        r = t["r_multiple"]
        t = rupees.add(t, stop_col="initial_stop")
        out.append({"key": k, "Trades": len(t), "Win rate %": round((t["stock_ret_pct"] > 0).mean() * 100, 1),
                    "Net P&L ₹": round(t["P&L ₹"].sum()), "Avg R": round(r.mean(), 2), "Total R": round(r.sum(), 1),
                    "Return %": round(t["stock_ret_pct"].sum(), 1)})
    return pd.DataFrame(out)


def render_pick_strategies(sym: str, token: str, today: date, setup_rows: list[dict]):
    """Inside a pick card: all six trader strategies for this stock, today's setup and how each did on it."""
    with st.expander(f"Trader strategies for {sym}", icon=":material/school:"):
        today_rows = {r["Strategy"]: r for r in setup_rows if r.get("Pick") == sym}
        with st.spinner(f"Backtesting six strategies on {sym}..."):
            stats = _stock_strategy_stats(sym, token, today)
        rows = []
        for k, strat in ts.STRATEGIES.items():
            r = today_rows.get(strat.label, {})
            m = stats[stats["key"] == k].iloc[0].to_dict() if not stats.empty and (stats["key"] == k).any() else {}
            rows.append({"Strategy": strat.label, "Today": r.get("Status", "n/a"), "Side": r.get("Side"),
                         "Trigger": r.get("Trigger"), "Stop": r.get("Stop"), "Target": r.get("Target"),
                         f"Trades ({BT_YEARS}y)": m.get("Trades", 0), "Win rate %": m.get("Win rate %"),
                         "Net P&L ₹": m.get("Net P&L ₹"), "Avg R": m.get("Avg R"), "Total R": m.get("Total R")})
        df = pd.DataFrame(rows)
        live = df[~df["Today"].isin(["No setup", "n/a"])]
        if not live.empty:
            st.success("Setup today: " + "; ".join(
                f"**{r.Strategy}** {r.Side or ''} at {r.Trigger:,.2f}" if pd.notna(r.Trigger) else f"**{r.Strategy}** {r.Today}"
                for r in live.itertuples()), icon=":material/bolt:")
        else:
            st.caption("No trader-strategy setup on this stock for the next session.")
        sort_col = "Net P&L ₹" if df["Net P&L ₹"].notna().any() else "Total R"
        tested = df[df[f"Trades ({BT_YEARS}y)"] > 0].sort_values(sort_col, ascending=False)
        if not tested.empty:
            b = tested.iloc[0]
            st.markdown(f"Best on {sym} over {BT_YEARS} years: **{b['Strategy']}** "
                        f"({int(b[f'Trades ({BT_YEARS}y)'])} trades, {b['Win rate %']:.0f}% wins, net "
                        f"{rupees.fmt(b['Net P&L ₹'])}, {b['Total R']:+.1f}R).")
        st.dataframe(df.style.format({c: "{:,.2f}" for c in ("Trigger", "Stop", "Target", "Avg R")}
                                     | {"Win rate %": "{:.1f}", "Total R": "{:+.1f}", "Net P&L ₹": rupees.fmt},
                                     na_rep="-"),
                     hide_index=True, width="stretch", alt=f"Six trader strategies on {sym} with rupee P&L")
        st.caption(rupees.CAPTION)
        d = setup_rows and next((r for r in setup_rows if r.get("Pick") == sym and r.get("Detail")
                                 and r.get("Status") != "No setup"), None)
        if d:
            st.caption(f"{d['Strategy']}: {d['Detail']}")
        st.caption("R = result in units of the risk from entry to stop. Daily candles, default settings. "
                   "Interpretations of each trader's published method, not advice.")
