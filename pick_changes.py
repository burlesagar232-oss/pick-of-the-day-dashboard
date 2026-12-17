"""Pick changes: how today's picks of the day are affected, in real time, by big moves and heavy volume in
other F&O stocks. Reuses big_movers.py's data and caches (Upstox quotes, futures OI, option chains).

Sections (sub-tabs):
  New candidates     F&O stocks NOT in today's picks moving >= CAND_ATR x ATR on >= CAND_VOL x normal volume for
                     the time of day: direction, OI buildup, 1-ITM option (option_rules.py), trigger, T1/T2/SL1 and
                     which pick it could replace (a pick in the same sector, else the weakest pick).
  Picks under        today's picks whose own price, sector peers or a big mover in the same sector is moving
  pressure           against the bias on heavy volume, or whose P(bias move) (prob.py) is below 50%.
  On the verge       F&O stocks that have not moved big yet (|move| < 1 ATR) but are building up: volume >= 1.5x
                     normal, price within 0.3 ATR of the day's or yesterday's high/low, a squeeze before, futures
                     OI rising with price. When one breaks its trigger it is logged and moves to New candidates.
  Change log         every new candidate, pressure flag and verge breakout of the day, with the time first seen
                     (kept on disk in reports/pick_changes_<date>.json).
  Backtest           pick_changes_bt.py: replays these signals on 5-minute candles.
It only suggests: it never edits picks.json. A screen, not advice.
"""

from __future__ import annotations

import datetime as dt
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import streamlit as st

import big_movers as bm
import option_rules as orl

HERE = Path(__file__).resolve().parent
CAND_ATR, CAND_VOL = 1.0, 2.0
PRESS_ATR, PRESS_VOL = 0.5, 1.5
VERGE = dict(max_atr=1.0, vol=1.5, near_atr=0.3, min_score=50)


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def sector_map() -> dict:
    try:
        d = json.loads((HERE / "sectors.json").read_text(encoding="utf-8"))
        out = {}
        for name, v in (d.get("sectors") or {}).items():
            for s in v.get("stocks", []):
                out.setdefault(s["symbol"] if isinstance(s, dict) else s, name)
        return out
    except Exception:
        return {}


def _log_path(day: dt.date) -> Path:
    p = HERE / "reports"
    p.mkdir(exist_ok=True)
    return p / f"pick_changes_{day.isoformat()}.json"


def load_log(day: dt.date) -> list[dict]:
    try:
        return json.loads(_log_path(day).read_text(encoding="utf-8"))
    except Exception:
        return []


def add_log(day: dt.date, now: dt.datetime, events: list[tuple[str, str, str]]) -> list[dict]:
    """events: (kind, stock, text). An event is logged once per (kind, stock) a day; returns the full log."""
    log = load_log(day)
    seen = {(e["kind"], e["stock"]) for e in log}
    new = [{"time": now.strftime("%H:%M:%S"), "kind": k, "stock": s, "event": t}
           for k, s, t in events if (k, s) not in seen]
    if new:
        log += new
        try:
            _log_path(day).write_text(json.dumps(log, indent=1), encoding="utf-8")
        except OSError:
            pass
    return log


def verge_table(df: pd.DataFrame, picks: set, v: dict = VERGE) -> pd.DataFrame:
    rows = []
    for r in df.to_dict("records"):
        a, last = r["ATR"], r["Last"]
        if not a or abs(r["Move / ATR"]) >= v["max_atr"]:
            continue
        vx = r["Volume x normal"] or 0
        if vx < v["vol"]:
            continue
        lv = {"day high": r["High"], "day low": r["Low"], "yesterday's high": r.get("Prev high"),
              "yesterday's low": r.get("Prev low")}
        dist = {k: abs(last - x) / a for k, x in lv.items() if x}
        if not dist:
            continue
        near_k = min(dist, key=dist.get)
        if dist[near_k] > v["near_atr"]:
            continue
        d = 1 if "high" in near_k else -1
        pts, why = 0, []
        pts += 25 if vx >= 2 else 15
        why.append(f"volume {vx:.1f}x")
        pts += 25
        why.append(f"{dist[near_k]:.2f} ATR from {near_k}")
        if r["nr7"] or (r["squeeze"] and r["squeeze"] < 0.75):
            pts += 20
            why.append("NR7" if r["nr7"] else "range squeeze")
        if (d > 0 and r["Buildup"] == "Long buildup") or (d < 0 and r["Buildup"] == "Short buildup"):
            pts += 20
            why.append(r["Buildup"].lower())
        if r["VWAP"] and (last - r["VWAP"]) * d > 0:
            pts += 10
            why.append("on the right side of VWAP")
        if pts < v["min_score"]:
            continue
        trig = max(r["High"], r.get("Prev high") or 0) if d > 0 else min(r["Low"], r.get("Prev low") or 1e12)
        rows.append({**r, "d": d, "Score": min(100, pts), "Why": "; ".join(why), "Trigger level": trig,
                     "Near": near_k, "In picks": r["Stock"] in picks})
    return pd.DataFrame(rows)


def _attach_options(df: pd.DataFrame, token: str, now: dt.datetime, limit: int = 12) -> pd.DataFrame:
    if df.empty or not token:
        return df
    exp = orl.expiry(now.date(), orl.DEFAULT)
    top = df.head(limit)

    def one(r):
        try:
            return r["Stock"], bm._opt_cols(bm._chain(token, r["ukey"], exp), r["Last"], r["d"])
        except Exception:
            return r["Stock"], {}
    with ThreadPoolExecutor(5) as ex:
        got = dict(ex.map(one, top.to_dict("records")))
    df = df.copy()
    for c in ("ITM strike", "ITM ltp", "ITM spread %"):
        df[c] = df["Stock"].map(lambda s, c=c: got.get(s, {}).get(c))
    return df


def _plans(df: pd.DataFrame, now: dt.datetime, trigger_col: str | None = None) -> pd.DataFrame:
    if df.empty:
        return df
    out = []
    for r in df.to_dict("records"):
        rr = dict(r)
        if trigger_col:   # _plan uses the day's high/low as the trigger; verge uses its own level
            rr["High" if r["d"] > 0 else "Low"] = r[trigger_col]
        out.append({**r, **bm._plan(rr, now)})
    return pd.DataFrame(out)


FMT = {"Last": "{:,.2f}", "Change %": "{:+.2f}", "Move / ATR": "{:+.2f}", "Volume x normal": "{:.1f}x",
       "Trigger": "{:,.2f}", "T1": "{:,.2f}", "T2": "{:,.2f}", "SL1": "{:,.2f}", "Est. premium": "{:,.2f}",
       "2 lots ₹": "₹{:,.0f}", "Fut OI chg %": "{:+.1f}", "P(bias) %": "{:.0f}%"}


def render(token: str, data: dict) -> None:
    st.header("Pick changes")
    st.caption("How today's picks are affected, live, by big moves and heavy volume in other F&O stocks. It only "
               "suggests and never changes the picks. A screen, not advice.")
    mode = st.segmented_control("Pick changes view", ["Live", "Backtest"], default="Live", key="pc_mode",
                                label_visibility="collapsed") or "Live"
    if mode == "Backtest":
        import pick_changes_bt
        pick_changes_bt.render(token)
        return

    @st.fragment(run_every=bm.REFRESH_S if bm.market_open(dt.datetime.now(bm.IST).replace(tzinfo=None)) else None)
    def live():
        now = dt.datetime.now(bm.IST).replace(tzinfo=None)
        t_new, t_press, t_verge, t_log = st.tabs(
            [":material/add_circle: New candidates", ":material/warning: Picks under pressure",
             ":material/trending_up: On the verge (F&O)", ":material/history: Change log"])
        picks = {p["symbol"]: p for p in data.get("picks", [])}
        with st.spinner("Reading quotes for every F&O stock..."):
            df, notes = bm.build(token, now)
        if df.empty:
            for t in (t_new, t_press, t_verge):
                with t:
                    st.warning("No live quotes. " + " ".join(notes))
            return
        is_open = bm.market_open(now)
        stamp = f"Updated {now:%H:%M:%S} IST · " + ("refreshes every 60 s" if is_open else
                                                     "market closed: last session's data")
        smap = sector_map()
        df["Sector"] = df["Stock"].map(lambda s: smap.get(s, "-"))
        df["d"] = df["Move / ATR"].map(lambda x: 1 if x >= 0 else -1)
        plan = st.session_state.get("_edge_plan") or {}
        pb = {}
        if plan.get("date") == now.date():
            pb = dict(zip(plan["df"]["Stock"], plan["df"]["P(bias) %"])) if "P(bias) %" in plan["df"] else {}
        # weakest pick: lowest P(bias), else the last one
        weakest = min(picks, key=lambda s: pb.get(s, 100)) if picks else None
        events = []

        # ---- new candidates ----
        cand = df[(~df["Stock"].isin(picks)) & (df["abs"] >= CAND_ATR) &
                  (df["Volume x normal"].fillna(0) >= CAND_VOL)].sort_values("abs", ascending=False)
        cand = _plans(_attach_options(cand, token, now), now)
        if not cand.empty:
            def replaces(r):
                same = [s for s in picks if smap.get(s) and smap.get(s) == r["Sector"]]
                return f"{same[0]} (same sector)" if same else (f"{weakest} (weakest pick)" if weakest else "-")
            cand["Could replace"] = [replaces(r) for r in cand.to_dict("records")]
            events += [("New candidate", r["Stock"], f"{r['Direction']}: {r['Change %']:+.1f}% "
                        f"({r['Move / ATR']:+.1f} ATR) on {r['Volume x normal']:.1f}x volume, {r['Buildup']}")
                       for r in cand.to_dict("records")]

        # ---- verge ----
        vg = verge_table(df, set(picks))
        vg = vg.sort_values("Score", ascending=False) if not vg.empty else vg
        vg = _plans(_attach_options(vg, token, now, 8), now, "Trigger level") if not vg.empty else vg
        if not vg.empty:
            events += [("On the verge", r["Stock"], f"{r['Why']} · trigger {r['Trigger level']:,.2f}")
                       for r in vg.to_dict("records")]
        prior_verge = {e["stock"] for e in load_log(now.date()) if e["kind"] == "On the verge"}
        if not cand.empty:
            events += [("Verge breakout", s, "broke out of its verge setup; now a new candidate")
                       for s in cand["Stock"] if s in prior_verge]

        # ---- pressure ----
        idx = df.set_index("Stock")
        press = []
        for s, p in picks.items():
            d = orl_dir(p.get("bias", ""))
            if not d or s not in idx.index:
                continue
            r = idx.loc[s]
            why = []
            if r["Move / ATR"] * d <= -PRESS_ATR and (r["Volume x normal"] or 0) >= PRESS_VOL:
                why.append(f"own price {r['Change %']:+.1f}% against the bias on {r['Volume x normal']:.1f}x volume")
            peers = [x for x in (p.get("peer_symbols") or []) if x in idx.index]
            if peers:
                pm = float(idx.loc[peers, "Change %"].mean())
                if pm * d <= -1.0:
                    why.append(f"sector peers {', '.join(peers)} average {pm:+.1f}%")
            sec = smap.get(s)
            if sec:
                mv = df[(df["Sector"] == sec) & (df["Stock"] != s) & (df["abs"] >= CAND_ATR) &
                        (df["Volume x normal"].fillna(0) >= CAND_VOL) & (df["d"] == -d)]
                if not mv.empty:
                    why.append("big mover against the bias in the same sector: " +
                               ", ".join(f"{x} {c:+.1f}%" for x, c in zip(mv["Stock"], mv["Change %"])))
            if pb.get(s) is not None and pb[s] < 50:
                why.append(f"P(bias move) down to {pb[s]:.0f}%")
            if why:
                press.append({"Stock": s, "Bias": p.get("bias"), "Last": r["Last"], "Change %": r["Change %"],
                              "Move / ATR": r["Move / ATR"], "Volume x normal": r["Volume x normal"],
                              "P(bias) %": pb.get(s), "Reason": "; ".join(why)})
                events.append(("Pick under pressure", s, "; ".join(why)))
        # log only while the market is open, so the last session's moves never enter today's log
        log = add_log(now.date(), now, events) if is_open else load_log(now.date())
        first = {(e["kind"], e["stock"]): e["time"] for e in log}

        with t_new:
            st.caption(stamp)
            if cand.empty:
                st.info(f"No F&O stock outside the picks is moving {CAND_ATR:g}+ ATR on {CAND_VOL:g}x+ volume right now.",
                        icon=":material/check_circle:")
            else:
                cand["Since"] = cand["Stock"].map(lambda s: first.get(("New candidate", s)))
                st.dataframe(cand[["Stock", "Since", "Direction", "Change %", "Move / ATR", "Volume x normal",
                                   "Buildup", "Option", "Trigger", "T1", "T2", "SL1", "Est. premium", "2 lots ₹",
                                   "Liquidity", "Could replace", "Sector"]].style.format(FMT, na_rep="-"),
                             hide_index=True, width="stretch",
                             alt="F&O stocks outside today's picks moving big on heavy volume")
            st.caption(f"Stocks not in today's picks moving at least {CAND_ATR:g} ATR on at least {CAND_VOL:g}x normal "
                       "volume for the time of day. Trigger is the day's high (CE) or low (PE); option is 1 strike in "
                       "the money with T1/T2/SL1 at 1/2/1 ATR (option_rules.py). Could replace: a pick in the same "
                       "sector, else the pick with the lowest P(bias move).")
        with t_press:
            st.caption(stamp)
            if not press:
                st.success("No pick is under pressure right now.", icon=":material/check_circle:")
            else:
                pdf = pd.DataFrame(press)
                pdf["Since"] = pdf["Stock"].map(lambda s: first.get(("Pick under pressure", s)))
                st.dataframe(pdf[["Stock", "Since", "Bias", "Last", "Change %", "Move / ATR", "Volume x normal",
                                  "P(bias) %", "Reason"]].style.format(FMT, na_rep="-"),
                             hide_index=True, width="stretch", alt="Picks of the day under pressure, with the reason")
            st.caption(f"A pick is flagged when its price moves {PRESS_ATR:g}+ ATR against the bias on "
                       f"{PRESS_VOL:g}x+ volume, its sector peers average 1%+ against it, a big mover in its sector "
                       "moves against it, or its P(bias move) drops below 50% (needs the Pick of the day view to "
                       "have run today). Either side picks are not checked.")
        with t_verge:
            st.caption(stamp)
            if vg.empty:
                st.info("No F&O stock is on the verge of a big move right now.", icon=":material/hourglass_empty:")
            else:
                st.dataframe(vg[["Stock", "Score", "Why", "Direction", "Last", "Change %", "Move / ATR",
                                 "Volume x normal", "Option", "Trigger", "T1", "T2", "SL1", "Est. premium",
                                 "2 lots ₹", "Liquidity", "In picks"]].style.format(FMT, na_rep="-"),
                             hide_index=True, width="stretch",
                             alt="F&O stocks building up for a big move, with trigger and option",
                             column_config={"Score": st.column_config.ProgressColumn("Score", min_value=0,
                                                                                     max_value=100, format="%d"),
                                            "In picks": st.column_config.CheckboxColumn("In picks")})
            st.caption(f"Not moved big yet (under {VERGE['max_atr']:g} ATR) but building up. Score: volume "
                       f"{VERGE['vol']:g}x+ normal (+15, or +25 at 2x), within {VERGE['near_atr']:g} ATR of the "
                       "day's or yesterday's high/low (+25), squeeze before (NR7 or tight 10-day range, +20), "
                       f"futures OI building with price (+20), right side of VWAP (+10); shown from {VERGE['min_score']}. "
                       "Trigger: a break of the nearer high (CE) or low (PE). A stock that breaks out is logged and "
                       "moves to New candidates.")
        with t_log:
            st.caption(stamp)
            if not log:
                st.caption("Nothing logged yet today.")
            else:
                st.dataframe(pd.DataFrame(log).iloc[::-1], hide_index=True, width="stretch",
                             alt="Today's change log: new candidates, pressure flags and verge breakouts")
            st.caption("Each event is logged once a day, at the time it was first seen while this page was open.")
        if notes:
            with t_log.expander(f"Data notes ({len(notes)})", icon=":material/warning:"):
                for n in notes:
                    st.caption(n)

    live()


def orl_dir(bias: str) -> int:
    import edge
    return edge.direction_of(bias)
