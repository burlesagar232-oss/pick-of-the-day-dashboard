"""Best picks of the day: one ranking that combines the dashboard's components, with entry, exits and stops.

Built on the win-rate plan (pages_edge.py), which already scores every pick from 0 to 100 on:
trend (20/50-day), global cues, trader setups, headlines, NSE filings, block/bulk deals, a priced-in check,
the 30-minute confirmation, market mood, F&O open interest and option chain, seasonality and the pick
scorecard's track record. On top of that this panel adds:

  Pairs check      US-listed pairs (ADR / US peers, overnight move x beta) and NSE pairs (catch-up gap to the
                   closest correlated stocks), from pairs_confirm.py: Confirms +8, Against -10.
  Intraday plan    the opening-range breakout plan on the pick card: in trade +2, target hit +5, stopped out -10.
  Option rules     option_rules.py, the same rules as the options P&L record: 09:45 entry, skip a gap already
                   > 0.5 ATR in the bias direction, one strike in the money, roll at 7 days, skip results days
                   (each editable in the "Option rules" expander; the time stop, Nifty filter and
                   confirmed-only filter are off by default because they cut net P&L in the backtest).

Best score = confidence + those adjustments, 0-100. A best pick must have an Upside or Downside bias, be
tradable in the win-rate plan, not have pairs Against or a stopped-out intraday plan, and pass every
switched-on option rule. At most as many as the market mood allows (1-3).
Rules-based screen, not advice. Places no orders.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import streamlit as st

import edge
import lot_pnl
import option_rules as orl
import pages_traders
import prob

PAIRS_ADJ = {"Confirms": 8, "Against": -10}
GREEN, RED = "rgba(46,158,91,0.20)", "rgba(209,69,59,0.16)"


@st.cache_data(ttl=3600, show_spinner=False)
def _pairs(day: dt.date, picks: tuple) -> dict:
    import pairs_confirm
    recs = [{"date": day.isoformat(), "symbol": s, "bias": b} for s, b in picks]
    try:
        return pairs_confirm.signals(recs)
    except Exception as e:
        return {"_error": str(e)}


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _results_cal() -> dict:
    return orl.results_calendar()


@st.cache_data(ttl=300, show_spinner=False)
def _nifty(day: dt.date) -> pd.DataFrame:
    return orl.load_nifty_5m()


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _ukeys() -> dict:
    try:
        import fno
        cons, _ = fno.load_contracts()
        u = fno.underlyings(cons)
        return dict(zip(u["underlying"], u["underlying_key"]))
    except Exception:
        return {}


@st.cache_data(ttl=60, show_spinner=False)
def _liquidity(token: str, sym: str, expiry: dt.date, strike: float, call: bool) -> dict:
    """OI and bid-ask spread of the chosen strike from the Upstox option chain and quote depth."""
    if not token:
        return {"Liquidity": "Check liquidity (no Upstox token)"}
    try:
        import fno
        import live_data as ld
        ukey = _ukeys().get(sym)
        if not ukey:
            return {"Liquidity": "Check liquidity (underlying not found)"}
        ch = fno.upstox_chain(token, ukey, expiry)
        if ch.empty:
            return {"Liquidity": "Check liquidity (no chain for this expiry)"}
        row = ch.iloc[(ch["strike"] - strike).abs().argmin()]
        side = "CE" if call else "PE"
        oi, key, ltp = row.get(f"{side} OI"), row.get(f"{side} key"), row.get(f"{side} LTP")
        bid = ask = None
        if key:
            q = ld.Upstox(token)._get("/v2/market-quote/quotes", {"instrument_key": key}).get("data") or {}
            depth = (next(iter(q.values()), {}) or {}).get("depth") or {}
            b, s = (depth.get("buy") or [{}])[0], (depth.get("sell") or [{}])[0]
            bid, ask = b.get("price") or None, s.get("price") or None
        spread = (ask - bid) / ((ask + bid) / 2) * 100 if bid and ask else None
        ok = (oi or 0) > 0 and (spread is None or spread <= 2.0)
        return {"OI": oi, "LTP": ltp, "Bid": bid, "Ask": ask, "Spread %": spread,
                "Liquidity": ("OK" if ok else "Thin: check before buying") if spread is not None or oi
                else "Check liquidity (no quote)"}
    except Exception as e:
        return {"Liquidity": f"Check liquidity ({str(e)[:60]})"}


def _orb_adj(setup, side: str, today: dt.date) -> tuple[int, str]:
    if setup is None or setup.error or setup.session != today:
        return 0, "-"
    for p in setup.plans:
        if p.side != side or p.entry is None:
            continue
        s = p.status or ""
        if s.startswith("Stopped"):
            return -10, s
        if "target" in s.lower():
            return 5, s
        if s.startswith("In trade"):
            return 2, s
        return 0, s
    return 0, "-"


def rules_ui() -> orl.Rules:
    """The 'Option rules' expander. Values persist in session_state; defaults are option_rules.DEFAULT."""
    D = orl.DEFAULT
    with st.expander("Option rules (shared with the options P&L record)", icon=":material/tune:"):
        st.caption("Defaults come from a replay of 62 picks (7-16 Dec 2026): the 09:45 entry, the gap filter and "
                   "one strike in the money lifted net P&L from +₹3,753 to +₹82,402. The time stop, the Nifty "
                   "filter and the confirmed-only filter lowered it, so they start off. Changes here apply to "
                   "this page only; the daily record keeps the defaults in option_rules.py.")
        a, b, c = st.columns(3)
        r = dict(
            entry_0945=a.toggle("Enter at 09:45 (after the 30-minute check)", D.entry_0945, key="or_0945"),
            only_confirmed=a.toggle("Only fully confirmed picks", D.only_confirmed, key="or_conf"),
            gap_filter=b.toggle("Skip if already gapped in the bias direction", D.gap_filter, key="or_gap"),
            nifty_filter=b.toggle("Skip if Nifty is against the bias by 09:45", D.nifty_filter, key="or_nifty"),
            skip_results=c.toggle("Skip results day and the day before", D.skip_results, key="or_res"),
            time_stop=c.toggle("Time stop if Target 1 not hit", D.time_stop, key="or_ts"),
        )
        a, b, c, d = st.columns(4)
        r["gap_max_atr"] = a.number_input("Max gap (ATR)", 0.1, 3.0, D.gap_max_atr, 0.1, key="or_gapv")
        r["itm_steps"] = b.number_input("Strikes in the money", 0, 3, D.itm_steps, 1, key="or_itm")
        r["roll_days"] = c.number_input("Roll expiry at days left", 0, 20, D.roll_days, 1, key="or_roll")
        r["time_stop_at"] = d.time_input("Time stop at", D.time_stop_at, key="or_tsat", step=900)
        a, b, c = st.columns(3)
        r["t1_atr"] = a.number_input("Target 1 (× ATR)", 0.25, 5.0, D.t1_atr, 0.25, key="or_t1")
        r["t2_atr"] = b.number_input("Target 2 (× ATR)", 0.25, 8.0, D.t2_atr, 0.25, key="or_t2")
        r["sl_atr"] = c.number_input("Stop loss 1 (× ATR)", 0.25, 5.0, D.sl_atr, 0.25, key="or_sl")
    return orl.Rules(**r)


def _option(sym: str, d: int, entry: float, a: float, token: str, now: dt.datetime, R: orl.Rules) -> dict | None:
    lot = lot_pnl.lot_for(lot_pnl.lot_sizes(), sym, now.date())
    if not lot:
        return None
    daily = pages_traders._daily(sym, token, now.date())
    prior = daily[pd.to_datetime(daily.index).date < now.date()] if daily is not None and not daily.empty else None
    vol = lot_pnl.realised_vol(prior) if prior is not None and len(prior) > 6 else 0.3
    call = d > 0
    K, exp = orl.strike(entry, d, R), orl.expiry(now.date(), R)
    at = max(now, dt.datetime.combine(now.date(), edge.OPEN)) if now.time() < edge.EXIT else \
        dt.datetime.combine(now.date(), edge.OPEN)
    T = lot_pnl.years_left(at, exp)
    px = lambda s: lot_pnl.bs(s, K, T, vol, call)  # noqa: E731
    t1, t2, sl = entry + d * R.t1_atr * a, entry + d * R.t2_atr * a, entry - d * R.sl_atr * a
    p0 = px(entry)
    return {"Option": f"{sym} {exp:%d%b%y}".upper() + f" {K:g} {'CE' if call else 'PE'}", "Lot size": lot,
            "Strike": K, "Strike type": f"{R.itm_steps} ITM" if R.itm_steps else "ATM",
            "Premium at entry": p0, "Premium at T1": px(t1), "Premium at T2": px(t2), "Premium at SL1": px(sl),
            "Premium for 2 lots": p0 * lot * 2, "Vol": vol, "Expiry": exp, "call": call}


def _day_facts(sym: str, setup, token: str, today: dt.date) -> dict:
    """Today's open, previous close and VWAP for the gap check and the entry zone."""
    out = {"open": None, "prev": None, "vwap": None}
    if setup is not None and not setup.error and setup.session == today and not setup.day.empty:
        out["open"] = float(setup.day["open"].iloc[0])
        v = setup.day["vwap"].iloc[-1] if "vwap" in setup.day else None
        out["vwap"] = float(v) if v is not None and pd.notna(v) else None
    daily = pages_traders._daily(sym, token, today)
    if daily is not None and not daily.empty:
        prior = daily[pd.to_datetime(daily.index).date < today]
        if not prior.empty:
            out["prev"] = float(prior["close"].iloc[-1])
    return out


def render(token: str, setups: dict, now: dt.datetime) -> None:
    st.header("Best picks of the day")
    plan = st.session_state.get("_edge_plan")
    if not plan or plan.get("date") != now.date():
        st.info("The best picks are built from the win-rate plan below, which has not finished loading.",
                icon=":material/hourglass_top:")
        return
    R = rules_ui()
    df, details, mood, cap, window = plan["df"], plan["details"], plan["mood"], plan["cap"], plan["window"]
    today = now.date()
    end_conf = (dt.datetime.combine(today, edge.OPEN) + dt.timedelta(minutes=window)).time()
    before = now.time() < end_conf
    bias_rows = df[df["Bias"].str.contains("Upside|Downside", case=False, na=False)]
    with st.spinner("Checking US-listed and NSE pairs..."):
        pc = _pairs(today, tuple((r["Stock"], r["Bias"]) for r in bias_rows.to_dict("records")))
    pair_err = pc.pop("_error", None) if isinstance(pc, dict) else None
    cal = _results_cal() if R.skip_results else {}
    nifty = _nifty(today) if R.nifty_filter else None

    rows, facts = [], {}
    for r in df.to_dict("records"):
        sym, side = r["Stock"], r["Side"]
        d = 1 if side == "Long" else -1 if side == "Short" else 0
        bias_ok = any(k in (r["Bias"] or "") for k in ("Upside", "Downside"))
        pr = pc.get((today.isoformat(), sym), {}) if bias_ok else {}
        check = pr.get("Pairs check", "No pair data" if bias_ok else "-")
        p_adj = PAIRS_ADJ.get(check, 0)
        o_adj, o_status = _orb_adj(setups.get(sym), side, today)
        score = int(max(0, min(100, r["Confidence"] + p_adj + o_adj)))
        a = details[sym]["atr"]
        f = facts[sym] = _day_facts(sym, setups.get(sym), token, today) if d else {}
        ch = orl.checks(R, side=d, gap=orl.gap_atr(f.get("open"), f.get("prev"), a, d) if d else None,
                        confirm_status=r["Confirmation"], nifty=orl.nifty_move(nifty, today, d, window) if d else None,
                        results=orl.results_near(sym, today, cal)) if d else {}
        why = []
        if not bias_ok:
            why.append("Either side (bias picks only)")
        if not r["Tradable"]:
            why.append(r["Why not"] or "not tradable in the win-rate plan")
        if check == "Against":
            why.append("pairs against the bias")
        if o_adj < 0:
            why.append("intraday plan stopped out")
        why += [f"rule failed: {x}" for x in orl.failed(ch)]
        entry = r["Entry"]
        lv = {}
        if d and entry and a:
            lv = {"Target 1": entry + d * R.t1_atr * a, "Target 2": entry + d * R.t2_atr * a,
                  "Stop loss 1": entry - d * R.sl_atr * a}
        elif not why:
            why.append("no entry price or ATR yet")
        gap = orl.gap_atr(f.get("open"), f.get("prev"), a, d) if d else None
        rows.append({"Stock": sym, "Bias": r["Bias"], "Side": side, "Best score": score,
                     "Confidence": r["Confidence"], "P(bias) %": r.get("P(bias) %"), "Pairs check": check, "Pairs pts": p_adj,
                     "Intraday plan": o_status, "Intraday pts": o_adj, "Confirmation": r["Confirmation"],
                     "Option rules": orl.summary(ch), "Gap (ATR)": gap,
                     "Entry": entry, "ATR": a, **lv, "Eligible": not why, "Why not": "; ".join(why),
                     "US pairs": pr.get("US pairs", ""), "NSE pairs": pr.get("NSE pairs", ""),
                     "Sector": r["Sector"], "d": d})
    all_ = pd.DataFrame(rows).sort_values(["Eligible", "Best score"], ascending=[False, False]).reset_index(drop=True)
    best = all_[all_["Eligible"]].head(cap)
    opts = {r["Stock"]: _option(r["Stock"], r["d"], r["Entry"], r["ATR"], token, now, R)
            for r in best.to_dict("records")}
    liq = {s: _liquidity(token, s, o["Expiry"], o["Strike"], o["call"]) for s, o in opts.items() if o}

    strike_word = f"{R.itm_steps} strike in the money" if R.itm_steps else "at the money"
    st.caption(f"One ranking from every part of the dashboard: the win-rate plan's confidence (trend, global cues, "
               f"trader setups, headlines, NSE filings and deals, F&O, seasonality, track record, market mood and "
               f"the {window}-minute confirmation), plus the Pairs tab, the intraday plan and the option rules. "
               f"Bias picks only. Market mood **{mood['label']}** allows up to **{cap}**. Buy 2 lots of the option "
               f"{strike_word}: CE for Upside, PE for Downside. Rules: {R.label()}. Rules-based screen, not advice.")
    if pair_err:
        st.caption(f":material/warning: Pairs check unavailable: {pair_err}")
    t_best, t_entry, t_exit, t_stop = st.tabs([":material/star: Best picks", ":material/login: Entry",
                                               ":material/flag: Exit (targets)", ":material/block: Stop loss"])

    with t_best:
        if best.empty:
            st.info("No pick clears every check right now. On days like this, not trading is the plan.",
                    icon=":material/block:", title="No best pick")
        else:
            cols = st.columns(len(best))
            for col, r in zip(cols, best.to_dict("records")):
                o = opts.get(r["Stock"])
                with col.container(border=True, height="stretch"):
                    tone = "green" if r["d"] > 0 else "red"
                    st.markdown(f"**{r['Stock']}** · :{tone}-badge[{'Buy CE' if r['d'] > 0 else 'Buy PE'}] · "
                                f"best score **{r['Best score']}**")
                    st.caption(f"{r['Bias']} · {r['Sector']}")
                    st.markdown(f"Entry ₹{r['Entry']:,.2f} · T1 ₹{r['Target 1']:,.2f} · T2 ₹{r['Target 2']:,.2f} · "
                                f"SL1 ₹{r['Stop loss 1']:,.2f}")
                    if o:
                        lq = liq.get(r["Stock"], {}).get("Liquidity", "Check liquidity")
                        st.caption(f"{o['Option']} ({o['Strike type']}) · lot {o['Lot size']} · est. premium "
                                   f"₹{o['Premium at entry']:,.2f} (₹{o['Premium for 2 lots']:,.0f} for 2 lots) · {lq}")
                    else:
                        st.caption("No F&O options on this stock: trade the shares instead.")
                    st.caption(f"Confidence {r['Confidence']} · pairs {r['Pairs check']} ({r['Pairs pts']:+d}) · "
                               f"intraday {r['Intraday plan']} ({r['Intraday pts']:+d}) · {r['Confirmation']}")
                    st.caption(f"Option rules: {r['Option rules']}")
                    dd = details.get(r["Stock"], {})
                    if dd.get("prob"):
                        with st.popover(prob.badge(dd["prob"], plan.get("prov", False)), icon=":material/percent:",
                                        width="stretch"):
                            prob.explain(st, r["Stock"], r, dd, dd["prob"], plan.get("prov", False))
            if before and R.entry_0945:
                st.caption(f":material/schedule: Enter only at {end_conf:%H:%M} IST, after the {window}-minute "
                           "check. Until then the entry is the last price.")

        def paint(row):
            c = GREEN if row["Stock"] in set(best["Stock"]) else (RED if not row["Eligible"] else "")
            return [f"background-color: {c}" if c else ""] * len(row)

        show = all_[["Stock", "Bias", "Side", "Best score", "P(bias) %", "Confidence", "Pairs check", "Pairs pts", "Intraday plan",
                     "Intraday pts", "Confirmation", "Option rules", "Gap (ATR)", "Eligible", "Why not", "US pairs",
                     "NSE pairs", "Sector"]]
        st.dataframe(show.style.apply(paint, axis=1).format({"Gap (ATR)": "{:+.2f}"}, na_rep="-"),
                     hide_index=True, width="stretch",
                     alt="All picks ranked by best score, with the pairs, intraday and option-rule checks",
                     column_config={"Best score": st.column_config.ProgressColumn("Best score", min_value=0,
                                                                                 max_value=100, format="%d"),
                                    "Eligible": st.column_config.CheckboxColumn("Eligible"),
                                    "P(bias) %": st.column_config.NumberColumn("P(bias) %", format="%d%%")})
        st.caption("Green rows are the best picks; red rows fail a check (see Why not). Option rules: ✓ passed, "
                   "✗ failed, ? not known yet (e.g. before the open). Gap (ATR) is the opening gap in the pick's "
                   "direction. The win-rate plan below shows every point behind each confidence score.")

    lv_cols = {"Entry": "{:,.2f}", "Target 1": "{:,.2f}", "Target 2": "{:,.2f}", "Stop loss 1": "{:,.2f}",
               "Stop loss 2": "{:,.2f}", "ATR": "{:,.2f}", "Premium at entry": "{:,.2f}", "Premium at T1": "{:,.2f}",
               "Premium at T2": "{:,.2f}", "Premium at SL1": "{:,.2f}", "Premium for 2 lots": "{:,.0f}",
               "Gain at targets (2 lots)": "₹{:+,.0f}", "Loss at SL1 (2 lots)": "₹{:+,.0f}",
               "VWAP": "{:,.2f}", "Limit (pullback)": "{:,.2f}", "Strike": "{:,.2f}", "OI": "{:,.0f}",
               "Bid": "{:,.2f}", "Ask": "{:,.2f}", "Spread %": "{:.1f}"}
    with t_entry:
        if best.empty:
            st.caption("No best pick, so no entry today.")
        else:
            e = []
            for r in best.to_dict("records"):
                o, f, a, d = opts.get(r["Stock"]), facts.get(r["Stock"], {}), r["ATR"], r["d"]
                vw = f.get("vwap")
                # buy on a pullback toward VWAP, but never chase more than half an ATR back
                lim = None
                if r["Entry"] and a:
                    lo, hi = sorted((r["Entry"], r["Entry"] - d * 0.5 * a))
                    lim = vw if vw is not None and lo <= vw <= hi else r["Entry"] - d * 0.25 * a
                lq = liq.get(r["Stock"], {})
                e.append({"Stock": r["Stock"],
                          "Action": "Buy 2 lots " + (o["Option"] if o else "(shares: no F&O options)"),
                          "Strike": o["Strike"] if o else None, "Strike type": o["Strike type"] if o else None,
                          "When": (f"At {end_conf:%H:%M}, after the {window}-minute check" if R.entry_0945
                                   else "At the 09:15 open") + (" (pending)" if before else ""),
                          "Entry": r["Entry"], "VWAP": vw, "Limit (pullback)": lim,
                          "Lot size": o["Lot size"] if o else None,
                          "Premium at entry": o["Premium at entry"] if o else None,
                          "Premium for 2 lots": o["Premium for 2 lots"] if o else None,
                          "OI": lq.get("OI"), "Bid": lq.get("Bid"), "Ask": lq.get("Ask"),
                          "Spread %": lq.get("Spread %"), "Liquidity": lq.get("Liquidity", "Check liquidity"),
                          "ATR": a})
            st.dataframe(pd.DataFrame(e).style.format(lv_cols, na_rep="-"), hide_index=True, width="stretch",
                         alt="Entry for each best pick: option, entry price, VWAP limit zone, premium and liquidity")
            st.caption(f"Entry is the stock price at {end_conf:%H:%M} (the {window}-minute confirmation price), else "
                       "the last price. Entry zone: place a limit order for the option when the stock pulls back to "
                       "the Limit (pullback) level: VWAP when it sits within half an ATR behind the entry, else a "
                       "quarter ATR back. If it doesn't pull back, the entry price is the fallback. "
                       f"Strike: {strike_word}; expiry rolls to next month at {R.roll_days} days or fewer. "
                       "Premiums are Black-Scholes estimates; check the live price, OI and bid-ask spread "
                       "(Liquidity) before buying.")
    with t_exit:
        if best.empty:
            st.caption("No best pick, so no exits today.")
        else:
            x = []
            ts = f"Both lots at {R.time_stop_at:%H:%M} if Target 1 is not hit, else 15:15" if R.time_stop else \
                "Off: hold to 15:15 (a 12:30 time stop cut net P&L in the backtest)"
            for r in best.to_dict("records"):
                o = opts.get(r["Stock"])
                g = ((o["Premium at T1"] - o["Premium at entry"]) + (o["Premium at T2"] - o["Premium at entry"])) \
                    * o["Lot size"] if o else None
                x.append({"Stock": r["Stock"], "Lot 1 sells at": "Target 1", "Target 1": r["Target 1"],
                          "Lot 2 sells at": "Target 2", "Target 2": r["Target 2"],
                          "Premium at T1": o["Premium at T1"] if o else None,
                          "Premium at T2": o["Premium at T2"] if o else None,
                          "Gain at targets (2 lots)": g, "Time stop": ts, "Day end": "15:15 for anything still open"})
            st.dataframe(pd.DataFrame(x).style.format(lv_cols, na_rep="-"), hide_index=True, width="stretch",
                         alt="Exit targets for each best pick: Target 1 for lot 1, Target 2 for lot 2, and the time stop")
            st.caption(f"Targets are on the stock price: Target 1 = entry ± {R.t1_atr:g} × ATR (sell lot 1), "
                       f"Target 2 = entry ± {R.t2_atr:g} × ATR (sell lot 2). Premiums at the targets are "
                       "estimates at today's time to expiry.")
    with t_stop:
        if best.empty:
            st.caption("No best pick, so no stops today.")
        else:
            s_ = []
            for r in best.to_dict("records"):
                o = opts.get(r["Stock"])
                loss = (o["Premium at SL1"] - o["Premium at entry"]) * o["Lot size"] * 2 if o else None
                s_.append({"Stock": r["Stock"], "Stop loss 1": r["Stop loss 1"],
                           "Stop loss 1 applies to": "both lots until Target 1",
                           "Stop loss 2": r["Entry"], "Stop loss 2 applies to": "lot 2 once Target 1 is hit",
                           "Premium at SL1": o["Premium at SL1"] if o else None, "Loss at SL1 (2 lots)": loss,
                           "Time stop": f"{R.time_stop_at:%H:%M} if T1 not hit" if R.time_stop else "Off"})
            st.dataframe(pd.DataFrame(s_).style.format(lv_cols, na_rep="-"), hide_index=True, width="stretch",
                         alt="Stop losses for each best pick: Stop loss 1 for both lots, Stop loss 2 at entry")
            st.caption(f"Stop loss 1 = entry ∓ {R.sl_atr:g} × ATR on the stock price, for both lots. After "
                       "Target 1 is booked, lot 2's stop (Stop loss 2) moves to the entry price, so it cannot turn "
                       "into a loss. Loss at SL1 is the estimated premium lost on both lots.")
