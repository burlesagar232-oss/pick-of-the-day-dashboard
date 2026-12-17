"""Dashboard panel: win-rate plan for the pick of the day (Pick of the day view, top of the page).

Shows today's market mood, the picks ranked by a confidence score with an ATR stop and target, the
first-30-minute confirmation, F&O, news and seasonality reads, and the scorecard that replays every
logged pick to measure the real win rate. Logic lives in edge.py; NSE data in nse_data.py.
A screening aid, not advice. Places no orders.
"""

from __future__ import annotations

import datetime as dt
import json

import pandas as pd
import requests
import streamlit as st

import edge
import fno
import intraday
import live_data as ld
import live_rank
import nse_data
import pages_extra
import pages_fno
import pages_traders
import prob
import rupees

IST = edge.IST


# ---------------- cached data ----------------

@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _long_daily(sym: str, token: str, today: dt.date) -> pd.DataFrame:
    """About 10 years of daily candles, for seasonality."""
    return pages_extra._load(sym, token, today - dt.timedelta(days=3650), today)


@st.cache_data(ttl=120, show_spinner=False)
def _mood_quotes(today: dt.date, slot: str) -> dict:
    df, _ = ld.fetch_global({"India VIX": "^INDIAVIX", "Nifty 50": "^NSEI", "S&P 500": "^GSPC"})
    return {r.name: (r.last, r.chg_pct) for r in df.itertuples()} if not df.empty else {}


@st.cache_data(ttl=900, show_spinner=False)
def _nse(symbols: tuple, slot: str) -> dict:
    ann, e1 = nse_data.announcements(list(symbols))
    deals, e2 = nse_data.large_deals()
    cal, e3 = nse_data.event_calendar()
    return {"ann": ann, "deals": deals, "cal": cal, "errors": e1 + e2 + e3}


@st.cache_data(ttl=300, show_spinner=False)
def _fno_signals(token: str, symbols: tuple, slot: str) -> tuple[dict, list[str]]:
    """Futures OI change and option-chain PCR / max pain for each pick that trades in F&O (needs Upstox)."""
    out, errs = {}, []
    try:
        cons, _ = pages_fno._contracts()
        unds = fno.underlyings(cons).set_index("underlying")
    except Exception as e:
        return {}, [f"F&O contracts: {e}"]
    up = ld.Upstox(token)
    for sym in symbols:
        if sym not in unds.index:
            continue
        u = unds.loc[sym]
        row = {"lot": int(u["lot_size"]), "expiry": u["near_expiry"]}
        try:
            fk = u["near_fut_key"]
            q = (up._get("/v2/market-quote/quotes", {"instrument_key": fk}).get("data") or {})
            q = next(iter(q.values()), {}) if q else {}
            row["fut_price"], row["oi"] = q.get("last_price"), q.get("oi")
            net = q.get("net_change")
            if row["fut_price"] and net is not None and row["fut_price"] != net:
                row["price_chg"] = net / (row["fut_price"] - net) * 100
            today = dt.datetime.now(IST).date()
            hist = up._get(f"/v3/historical-candle/{requests.utils.quote(fk, safe='')}/days/1/{today.isoformat()}/"
                           f"{(today - dt.timedelta(days=10)).isoformat()}", {})
            candles = sorted((hist.get("data") or {}).get("candles") or [], key=lambda c: c[0])
            prev = [c for c in candles if str(c[0])[:10] < today.isoformat() and len(c) > 6]
            if prev and row.get("oi"):
                p_oi = float(prev[-1][6])
                row["oi_chg_pct"] = (float(row["oi"]) / p_oi - 1) * 100 if p_oi else None
                if row.get("price_chg") is None and row.get("fut_price"):
                    row["price_chg"] = (row["fut_price"] / float(prev[-1][4]) - 1) * 100
        except Exception as e:
            errs.append(f"{sym} futures: {e}")
        try:
            opt = cons[(cons["underlying"] == sym) & (cons["kind"] != "FUT")]
            if not opt.empty:
                exp = min(opt["expiry"])
                ch = fno.upstox_chain(token, u["underlying_key"], exp)
                pcr, mp = fno.pcr_and_max_pain(ch)
                row.update(pcr=pcr, max_pain=mp, spot=float(ch["spot"].dropna().iloc[0]) if not ch.empty
                           and ch["spot"].notna().any() else None,
                           ce_chg_oi=float(ch["CE chg OI"].sum()) if not ch.empty else None,
                           pe_chg_oi=float(ch["PE chg OI"].sum()) if not ch.empty else None, opt_expiry=exp)
        except Exception as e:
            errs.append(f"{sym} option chain: {e}")
        out[sym] = row
    return out, errs


@st.cache_data(ttl=3600, show_spinner=False)
def _eval_intraday(token: str, symbols: tuple, today: dt.date) -> dict:
    """5-minute candles for the last month, for replaying logged picks."""
    out = {}
    if token:
        try:
            up = ld.Upstox(token)
            for s in symbols:
                try:
                    k = up.equity_key(s)
                    df = intraday.load_upstox_intraday(token, k, 5, days=30) if k else pd.DataFrame()
                    if not df.empty:
                        out[s] = df
                except Exception:
                    pass
        except Exception:
            pass
    rest = [s for s in symbols if s not in out]
    if rest:
        try:
            out.update(intraday.load_yahoo_intraday(rest, 5, days=30))
        except Exception:
            pass
    return out


# ---------------- scorecard ----------------

def _seed_history(sc: dict) -> int:
    """Add the research picks of past sessions (pick_history.json) so the scorecard starts with a record."""
    try:
        hist = json.loads(edge.HISTORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        return 0
    have = {(r["date"], r["symbol"]) for r in sc.setdefault("records", [])}
    n = 0
    for h in hist:
        if (h["date"], h["symbol"]) not in have:
            sc["records"].append(dict(h, source="history"))
            n += 1
    return n


def _update_scorecard(sc: dict, token: str, now: dt.datetime, stop_atr: float, tgt_atr: float,
                      window: int) -> int:
    today = now.date()
    done_today = now.time() >= dt.time(15, 35)
    pend = [r for r in sc["records"] if r.get("result") is None
            and (r["date"] < today.isoformat() or (r["date"] == today.isoformat() and done_today))]
    if not pend:
        return 0
    syms = tuple(sorted({r["symbol"] for r in pend}))
    recent = tuple(s for s in syms if any(r["symbol"] == s and r["date"] >= (today - dt.timedelta(days=28)).isoformat()
                                          for r in pend))
    intra = _eval_intraday(token, recent, today) if recent else {}
    n = 0
    for r in pend:
        daily = pages_traders._daily(r["symbol"], token, today)
        res = edge.evaluate(r, daily, intra.get(r["symbol"]), stop_atr, tgt_atr, window)
        if res is None:
            if r["date"] < (today - dt.timedelta(days=7)).isoformat():
                r["result"] = "no data"
            continue
        r.update(res)
        n += 1
    return n


# ---------------- panel ----------------

def _gift_gap(macro: dict) -> float | None:
    g, n = macro.get("giftnifty") or {}, macro.get("nifty") or {}
    if g.get("value") and n.get("value"):
        return (float(g["value"]) / float(n["value"]) - 1) * 100
    return g.get("chg_pct")


def render(data: dict, picks: list[dict], token: str, setups: dict, live: dict | None, live_px: dict,
           all_news: pd.DataFrame, now: dt.datetime, session_ok: bool, pick_symbol) -> None:
    st.header("Win-rate plan: today's top picks")
    st.caption("Ranks the picks by a confidence score, gives each an ATR stop and target, waits for the first "
               "30 minutes to confirm, trades fewer picks on risk-off days, and keeps a scorecard of how every "
               "pick actually did. A rules-based screen, not advice.")
    today = now.date()
    slot = live_rank.slot(now)
    macro = {m["key"]: m for m in data.get("macro", [])}

    with st.expander("Plan settings", icon=":material/tune:"):
        a, b, c = st.columns(3)
        stop_atr = a.number_input("Stop (x ATR)", 0.3, 3.0, edge.STOP_ATR, 0.1, key="eg_stop")
        tgt_atr = b.number_input("Target (x ATR)", 0.5, 6.0, edge.TARGET_ATR, 0.1, key="eg_tgt")
        window = c.segmented_control("Confirm after", [15, 30], default=edge.CONFIRM_MIN, key="eg_win",
                                     format_func=lambda m: f"{m} min") or edge.CONFIRM_MIN
        a, b, c = st.columns(3)
        max_n = a.slider("Most picks to trade", 1, 5, 3, key="eg_max")
        min_conf = b.slider("Minimum confidence", 30, 90, edge.MIN_CONFIDENCE, key="eg_min")
        risk_rs = c.number_input("Risk per trade (Rs)", 100, 1_000_000, 2000, 100, key="eg_risk")
        use_nse = st.toggle("NSE filings, block/bulk deals and results dates", value=True, key="eg_nse",
                            help="Read from nseindia.com. NSE sometimes refuses automated requests; the panel "
                                 "then works without them.")

    # ---- scorecard first: its record feeds the confidence score ----
    sc = edge.load_scorecard()
    changed = _seed_history(sc)
    with st.spinner("Updating the pick scorecard..."):
        changed += _update_scorecard(sc, token, now, stop_atr, tgt_atr, window)
    summary, groups = edge.stats_table(_with_rupees(sc["records"]))
    pm = prob.model(sc.get("records", []))

    # ---- 3. market mood ----
    q = _mood_quotes(today, slot)
    up_idx = {r.index: r for r in live["indices"].itertuples()} if live is not None and not live["indices"].empty else {}
    vix = up_idx["India VIX"].last_price if "India VIX" in up_idx else (q.get("India VIX") or (None, None))[0]
    vix_chg = up_idx["India VIX"].chg_pct if "India VIX" in up_idx else (q.get("India VIX") or (None, None))[1]
    nifty_chg = up_idx["Nifty 50"].chg_pct if "Nifty 50" in up_idx else (q.get("Nifty 50") or (None, None))[1]
    market_live = now.weekday() < 5 and dt.time(9, 15) <= now.time() <= dt.time(15, 30)
    mood = edge.market_mood(vix=vix, vix_chg=vix_chg, gift_gap=_gift_gap(macro),
                            fii=(macro.get("fii") or {}).get("value"), dii=(macro.get("dii") or {}).get("value"),
                            spx_chg=(q.get("S&P 500") or (None, None))[1],
                            nifty_chg=nifty_chg if market_live else None)
    cap = min(max_n, mood["max_picks"])
    with st.container(border=True):
        st.markdown(f"**Market mood:** :{mood['color']}-badge[{mood['label']}] · trade up to **{cap}** "
                    f"pick{'s' if cap != 1 else ''} at **{mood['size']:.0%}** of normal size")
        st.caption(" · ".join(mood["reasons"]))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("India VIX", f"{vix:.2f}" if vix else "n/a", f"{vix_chg:+.1f}%" if vix_chg else None,
                  delta_color="inverse")
        gg = _gift_gap(macro)
        m2.metric("GIFT Nifty gap", f"{gg:+.2f}%" if gg is not None else "n/a",
                  help="GIFT Nifty vs the Nifty's last close, from the morning research snapshot.")
        fii, dii = (macro.get("fii") or {}).get("value"), (macro.get("dii") or {}).get("value")
        m3.metric("FII net (Rs cr)", f"{fii:,.0f}" if fii is not None else "n/a")
        m4.metric("DII net (Rs cr)", f"{dii:,.0f}" if dii is not None else "n/a")

    # ---- inputs per pick ----
    syms = list(dict.fromkeys(pick_symbol(p) for p in picks))
    nse = {"ann": {}, "deals": {}, "cal": {}, "errors": []}
    if use_nse and syms:
        with st.spinner("Reading NSE filings, deals and results dates..."):
            nse = _nse(tuple(syms), slot)
    fo, fo_err = ({}, [])
    if token and syms:
        with st.spinner("Reading F&O open interest and option chains..."):
            fo, fo_err = _fno_signals(token, tuple(syms), slot)
    lr = st.session_state.get("_live_rank")
    lr_df = lr[1] if lr and len(lr) > 1 and isinstance(lr[1], pd.DataFrame) else pd.DataFrame()
    lr_map = {r["Stock"]: r for r in lr_df.to_dict("records")} if not lr_df.empty else {}

    rows, details, log_rows = [], {}, []
    for p in picks:
        sym = pick_symbol(p)
        if sym in details:
            continue
        d0 = edge.direction_of(p.get("bias", ""))
        daily = pages_traders._daily(sym, token, today)
        prior = daily[pd.to_datetime(daily.index).date < today] if daily is not None and not daily.empty else None
        a = edge.atr(prior)
        prev_close = float(prior["close"].iloc[-1]) if prior is not None and not prior.empty else None
        avg_vol = float(prior["volume"].tail(20).mean()) if prior is not None and not prior.empty else None
        s = setups.get(sym)
        day = s.day if s is not None and not s.error and s.session == today else None
        cf = edge.confirm(day, d0, prev_close, avg_vol, now.replace(tzinfo=None), window) if day is not None \
            else edge.Confirmation("Waiting" if not market_live and now.time() < dt.time(9, 15) else "No intraday data", d0)
        d = d0 or (cf.side if cf.ok else 0)
        last = (live_px.get(sym) or (None, None))[0] or (s.last if s is not None and not s.error else None) or prev_close
        entry = cf.price if cf.ok and cf.price else last
        gap = (float(day["open"].iloc[0]) / prev_close - 1) * 100 if day is not None and prev_close else None

        parts, notes = {}, []
        td = edge.trend_dir(daily, today)
        if d and td:
            parts["Trend (20/50-day)"] = 6 if td == d else -6
        r = lr_map.get(sym)
        if d and r:
            parts["Global cues"] = d * float(r.get("Global") or 0) * 3
            parts["Trader setups"] = d * float(r.get("Setups") or 0) * 3
        n_s, n_hits, top_h = live_rank.news_score(all_news, p.get("keywords") or [sym], now)
        if d and n_s:
            parts["Headlines"] = d * n_s * 3
        f_s, f_notes = edge.filing_score(nse["ann"].get(sym, []))
        if d and f_s:
            parts["NSE filings"] = d * f_s * 4
        dl_s, dl_notes = edge.deal_score(nse["deals"].get(sym, []))
        if d and dl_s:
            parts["Block/bulk deals"] = d * dl_s * 4
        pi, pi_note = edge.priced_in(daily, d, a, gap, today)
        if pi:
            parts["Priced in"] = -10
        parts["Confirmation"] = {"Confirmed": 15, "Partly confirmed": 3, "Not confirmed": -20}.get(cf.status, 0)
        if d:
            parts["Market mood"] = mood["long_adj"] if d > 0 else mood["short_adj"]
        f = fo.get(sym)
        fr = None
        if f:
            fr = edge.fno_read(f.get("price_chg"), f.get("oi_chg_pct"), f.get("pcr"), f.get("max_pain"),
                               f.get("spot") or last, f.get("ce_chg_oi"), f.get("pe_chg_oi"),
                               expiry_week=(edge.monthly_expiry(today) - today).days <= 6)
            if d and fr["score"]:
                parts["F&O"] = d * fr["score"] * 5
        sea = edge.seasonality_read(_long_daily(sym, token, today) if d else None, d, today, nse["cal"].get(sym))
        if sea["score"]:
            parts["Seasonality"] = sea["score"]
        h_adj, h_notes = edge.history_adjust(groups, p.get("sector", ""), edge.bias_group(p.get("bias", "")))
        if d and h_adj:
            parts["Track record"] = h_adj
        conf, breakdown = edge.confidence(d, parts)
        pr = prob.probability(pm, conf if d else 50, p.get("bias", ""), cf.status)
        lv = edge.levels(entry, a, d, stop_atr, tgt_atr) if (entry and a and d) else None
        qty = edge.position_size(risk_rs, lv["entry"], lv["stop"], mood["size"]) if lv else 0
        tradable = bool(d and lv and cf.status != "Not confirmed" and conf >= min_conf)
        why_not = ("no side confirmed yet" if not d else "not confirmed" if cf.status == "Not confirmed"
                   else f"confidence below {min_conf}" if conf < min_conf else "no ATR" if not lv else "")
        rows.append({"Stock": sym, "Bias": p.get("bias", ""), "Side": edge.side_name(d), "Confidence": conf,
                     "Confirmation": cf.status, "Entry": lv["entry"] if lv else (round(entry, 2) if entry else None),
                     "Stop": lv["stop"] if lv else None, "Target": lv["target"] if lv else None,
                     "Qty": qty or None, "F&O": fr["label"] if fr else ("needs token" if not token else "-"),
                     "Headlines": n_hits, "Priced in": pi, "Tradable": tradable, "Why not": why_not,
                     "Sector": p.get("sector", ""), "P(bias) %": round(pr["p"] * 100)})
        details[sym] = {"p": p, "cf": cf, "breakdown": breakdown, "fo": fr, "sea": sea, "f_notes": f_notes,
                        "dl_notes": dl_notes, "pi": pi_note, "h_notes": h_notes, "top_h": top_h, "lv": lv,
                        "atr": a, "vol_note": None, "prob": pr}
    if not rows:
        st.caption("No picks to rank.")
        return
    df = pd.DataFrame(rows).sort_values(["Tradable", "Confidence"], ascending=[False, False]).reset_index(drop=True)
    df.insert(0, "Rank", range(1, len(df) + 1))
    df["Top"] = df["Tradable"] & (df["Rank"] <= cap)
    if df["Top"].sum() < cap:   # fewer tradable than the cap
        df["Top"] = df["Tradable"] & (df.index < cap)
    # shared with the Best picks panel (best_picks.py), which builds on this ranking
    prov = prob.provisional(now.replace(tzinfo=None), window)
    st.session_state["_edge_plan"] = {"df": df.copy(), "details": details, "mood": mood, "cap": cap, "prov": prov,
                                      "window": window, "min_conf": min_conf, "date": today}

    # ---- top picks ----
    top = df[df["Top"]]
    before_confirm = now.time() < (dt.datetime.combine(today, edge.OPEN) + dt.timedelta(minutes=window)).time()
    if top.empty:
        st.info("No pick clears the bar right now: none has a confirmed side and enough confidence. On days "
                "like this, not trading is the plan.", icon=":material/block:")
    else:
        cols = st.columns(len(top))
        for col, r in zip(cols, top.to_dict("records")):
            dd = details[r["Stock"]]
            with col.container(border=True):
                tone = "green" if r["Side"] == "Long" else "red"
                st.markdown(f"**#{r['Rank']} {r['Stock']}** · :{tone}-badge[{r['Side']}] · "
                            f"confidence **{r['Confidence']}**")
                if dd["lv"]:
                    lv = dd["lv"]
                    st.markdown(f"Entry ₹{lv['entry']:,.2f} · Stop ₹{lv['stop']:,.2f} · Target ₹{lv['target']:,.2f}")
                    st.caption(f"Risk ₹{lv['risk']:,.2f}/share · reward:risk {lv['rr']} · "
                               f"qty {r['Qty'] or 0} for ₹{risk_rs * mood['size']:,.0f} risk · ATR ₹{dd['atr']:,.2f}")
                cf = dd["cf"]
                st.markdown(f"Confirmation: **{cf.status}**" + (f" at {cf.time}" if cf.time else ""))
                if cf.checks:
                    st.caption(" · ".join(f"{'✓' if v else '✗' if v is False else '–'} {k}" for k, v in cf.checks.items()))
                if cf.status == "Waiting" or before_confirm:
                    st.caption(f"Wait for the {window}-minute checks before entering.")
                st.caption("Top reasons: " + ", ".join(f"{k} {v:+.0f}" for k, v in dd["breakdown"][:4]))
                with st.popover(prob.badge(dd["prob"], prov), icon=":material/percent:", width="stretch"):
                    prob.explain(st, r["Stock"], r, dd, dd["prob"], prov)

    # ---- full ranking ----
    def paint(row):
        c = "rgba(46,158,91,0.20)" if row["Top"] else ("rgba(209,69,59,0.14)" if row["Confirmation"] == "Not confirmed" else "")
        return [f"background-color: {c}" if c else ""] * len(row)

    show = df[["Rank", "Top", "Stock", "Bias", "Side", "Confidence", "P(bias) %", "Confirmation", "Entry", "Stop", "Target",
               "Qty", "F&O", "Headlines", "Priced in", "Why not", "Sector"]]
    st.dataframe(show.style.apply(paint, axis=1).format({"Entry": "{:,.2f}", "Stop": "{:,.2f}", "Target": "{:,.2f}",
                                                         "Qty": "{:,.0f}"}, na_rep="-"),
                 hide_index=True, width="stretch",
                 column_config={"Top": st.column_config.CheckboxColumn("Trade"),
                                "Priced in": st.column_config.CheckboxColumn("Priced in"),
                                "Confidence": st.column_config.ProgressColumn("Confidence", min_value=0,
                                                                              max_value=100, format="%d"),
                                "P(bias) %": st.column_config.NumberColumn(
                                    "P(bias) %", format="%d%%",
                                    help="Chance of moving in the bias direction: the confidence score blended "
                                         "with the scorecard's real hit rate. Tap a pick below for the reasons.")})
    st.markdown("**Why this probability?** Tap a pick" + (" (provisional until 09:45)" if prov else ""))
    pcols = st.columns(4)
    for i, r in enumerate(df.to_dict("records")):
        dd = details[r["Stock"]]
        with pcols[i % 4].popover(f"{r['Stock']} · {dd['prob']['p'] * 100:.0f}%", width="stretch"):
            prob.explain(st, r["Stock"], r, dd, dd["prob"], prov)
    st.caption(f"Green rows are the {cap} to trade. Stop {stop_atr} x ATR and target {tgt_atr} x ATR from the entry "
               f"(the {window}-minute confirmation price once confirmed, else the last price). Anything open "
               "is closed at 15:15. Either side picks only get a side once the opening window confirms one.")

    with st.expander("Why each pick scored what it did", icon=":material/fact_check:"):
        for r in df.to_dict("records"):
            dd = details[r["Stock"]]
            st.markdown(f"**{r['Stock']}** · {r['Side']} · confidence {r['Confidence']}")
            bits = [f"{k} {v:+.1f}" for k, v in dd["breakdown"]] or ["no adjustments (starts at 50)"]
            st.caption("Points: " + ", ".join(bits))
            extra = (dd["f_notes"] + dd["dl_notes"] + ([dd["pi"]] if dd["pi"] else []) + dd["h_notes"]
                     + (dd["fo"]["notes"] if dd["fo"] else []) + dd["sea"]["notes"] + dd["cf"].notes)
            if dd["top_h"]:
                extra.insert(0, f"Headline: {dd['top_h']}")
            for e in extra:
                st.caption(f"- {e}")
    errs = nse["errors"] + fo_err
    if errs:
        with st.expander(f"Data notes ({len(errs)})"):
            for e in errs[:20]:
                st.caption(e)
            if any("NSE" in e for e in nse["errors"]):
                st.caption("NSE refused or timed out, so filings, deals and results dates were skipped this time.")

    # ---- log today's plan ----
    if session_ok and today.weekday() < 5:
        recs = []
        for r in df.to_dict("records"):
            dd = details[r["Stock"]]
            recs.append({"date": today.isoformat(), "symbol": r["Stock"], "name": dd["p"].get("name", ""),
                         "sector": r["Sector"], "bias": r["Bias"], "side": r["Side"], "confidence": r["Confidence"],
                         "rank": r["Rank"], "top": bool(r["Top"]), "mood": mood["label"],
                         "confirm": dd["cf"].status, "confirm_price": dd["cf"].price if dd["cf"].ok else None,
                         "confirm_time": dd["cf"].time if dd["cf"].ok else None,
                         "entry": r["Entry"], "stop": r["Stop"], "target": r["Target"],
                         "points": dict(dd["breakdown"]), "source": "dashboard"})
        changed += edge.upsert_records(sc, recs, now.replace(tzinfo=None))
    if changed:
        edge.save_scorecard(sc)

    render_scorecard({"records": _with_rupees(sc.get("records", []))}, summary, groups)


def _with_rupees(records: list[dict]) -> list[dict]:
    """Copies of the scorecard records with rupee P&L (rupees.py sizing: 2 F&O lots, else Rs risk sizing).
    The confirmed entry uses the day's open as its price (the logged confirmation price where there is one)."""
    out = []
    for r in records:
        r = dict(r)
        if r.get("result") == "done" and r.get("open"):
            risk = edge.STOP_ATR * r["atr"] if r.get("atr") else None
            r["raw_rs"] = rupees.pnl(r.get("symbol"), r.get("date"), r["open"], r.get("raw_ret"), risk)
            r["conf_rs"] = rupees.pnl(r.get("symbol"), r.get("date"), r.get("confirm_price") or r["open"],
                                      r.get("conf_ret"), risk)
        out.append(r)
    return out


def render_scorecard(sc: dict, summary: pd.DataFrame, groups: pd.DataFrame):
    st.subheader("Pick scorecard: how the picks actually did")
    recs = [r for r in sc.get("records", []) if r.get("result") == "done"]
    if summary.empty:
        st.caption("No finished sessions to score yet. Each pick is replayed after 15:35 on its day.")
        return
    st.caption(f"{len(recs)} picks replayed on their own session's candles, net of {edge.COST_PCT}% costs. "
               "A win is any trade that ends above zero. 'At the open' enters at 09:15 in the research direction; "
               "'confirmed' enters only when the opening window confirms. Top-ranked rows count only plans the "
               "dashboard logged before 10:00 IST.")
    rs_fmt = {"Net P&L ₹": rupees.fmt, "Avg P&L ₹": rupees.fmt}
    for k in rs_fmt:
        summary[k] = pd.to_numeric(summary[k], errors="coerce")
    tot = summary.iloc[0]
    if pd.notna(tot.get("Net P&L ₹")):
        st.metric("Net P&L, every research pick at the open", rupees.fmt(tot["Net P&L ₹"]), border=True,
                  width="content")
    st.dataframe(summary.style.format(rs_fmt, na_rep="-"), hide_index=True, width="stretch",
                 alt="Scorecard by rule: trades, win rate and net P&L in rupees",
                 column_config={"Win rate %": st.column_config.ProgressColumn("Win rate %", min_value=0,
                                                                              max_value=100, format="%.0f%%")})
    st.caption(rupees.CAPTION + " Avg % and Total % are the same trades as a share of the entry price.")
    if not groups.empty:
        bad = groups[(groups["Trades"] >= 5) & (groups["Win rate %"] < 40)]
        good = groups[(groups["Trades"] >= 5) & (groups["Win rate %"] > 60)]
        if not bad.empty:
            st.error("Keep losing (marked down 8 points in the confidence score): " + ", ".join(
                f"{r['Group'].lower()} **{r['Value']}** ({r['Win rate %']:.0f}% of {r['Trades']})"
                for r in bad.to_dict("records")), icon=":material/thumb_down:")
        if not good.empty:
            st.success("Working (marked up 4 points): " + ", ".join(
                f"{r['Group'].lower()} **{r['Value']}** ({r['Win rate %']:.0f}% of {r['Trades']})"
                for r in good.to_dict("records")), icon=":material/thumb_up:")
        with st.expander("Win rate by sector, bias and confirmation"):
            st.dataframe(groups.sort_values(["Group", "Win rate %"]).style.format({"Net P&L ₹": rupees.fmt},
                                                                                  na_rep="-"),
                         hide_index=True, width="stretch", alt="Win rate and rupee P&L by sector, bias and confirmation")
    log = pd.DataFrame(recs)
    cols = [c for c in ["date", "symbol", "sector", "bias", "source", "top", "confidence", "confirm",
                        "raw_rs", "raw_ret", "raw_exit", "conf_side", "conf_rs", "conf_ret", "conf_exit", "atr"]
            if c in log]
    log = log[cols].sort_values(["date", "symbol"], ascending=[False, True])
    with st.expander(f"Every scored pick ({len(log)})"):
        shown = log.rename(columns={"raw_rs": "open entry P&L ₹", "raw_ret": "open entry %", "raw_exit": "open exit",
                                    "conf_rs": "confirmed P&L ₹", "conf_ret": "confirmed %",
                                    "conf_exit": "confirmed exit", "conf_side": "confirmed side"})
        st.dataframe(shown.style.format({c: rupees.fmt for c in ("open entry P&L ₹", "confirmed P&L ₹")
                                         if c in shown}, na_rep="-"),
                     hide_index=True, width="stretch", alt="Every scored pick with its rupee P&L")
        st.download_button("Download scorecard (CSV)", log.to_csv(index=False).encode(), "scorecard.csv",
                           "text/csv", key="eg_dl")
