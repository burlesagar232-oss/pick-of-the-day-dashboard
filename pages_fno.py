"""F&O market view and F&O paper trading for the Streamlit dashboard.

Simulation only: nothing here sends orders to Upstox or any broker. Upstox is used only for read-only
quotes and the option chain when a token is set in the sidebar.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

import fno
import live_pnl
from paper import PaperBook

FNO_STATE = Path(__file__).with_name("fno_paper_trades.json")
ORDER_TYPES = {
    "MARKET": "Fills at the current price.",
    "LIMIT": "BUY fills at or below your price; SELL at or above.",
    "SL": "Stop-limit: when price crosses the trigger, a LIMIT at your price becomes active.",
    "SL-M": "Stop-market: when price crosses the trigger, it fills at the current price.",
    "GTT": "Rests across days until price crosses the trigger, then places a LIMIT at your price.",
    "OCO": "Exit for an open position: target and stop-loss; whichever hits first fills.",
}


# ---------------- cached data ----------------

@st.cache_data(ttl=6 * 3600, show_spinner="Loading NSE F&O contracts...")
def _contracts():
    return fno.load_contracts()


@st.cache_data(ttl=300, show_spinner=False)
def _spot_vol(u: str):
    try:
        return fno.spot_vol(u)
    except Exception:
        return None, 0.25, None


@st.cache_data(ttl=3600, show_spinner=False)
def _spot_on(u: str, d: date):
    try:
        return fno.spot_on(u, d)
    except Exception:
        return None


@st.cache_data(ttl=55, show_spinner=False)
def _ltp(token: str, keys: tuple):
    return fno.live_ltp(token, list(keys))


@st.cache_data(ttl=55, show_spinner=False)
def _chain(token: str, ukey: str, expiry: date):
    return fno.upstox_chain(token, ukey, expiry)


# Short-lived caches that the dashboard's "Refresh now" button clears.
LIVE_CACHES = [_spot_vol, _ltp, _chain]


def _pick_syms(data: dict) -> list[str]:
    return list(dict.fromkeys(s for p in data["picks"] for s in p.get("nse_symbols", [])))


def _underlying_choices(unds: pd.DataFrame, data: dict) -> list[str]:
    picks = [s for s in _pick_syms(data) if s in set(unds["underlying"])]
    idx = [u for u in unds[unds["type"] == "INDEX"]["underlying"] if u not in picks]
    rest = [u for u in unds["underlying"] if u not in picks and u not in idx]
    return picks + idx + rest


def _fmt_u(u: str, picks: set) -> str:
    return f"★ {u}" if u in picks else u


def _hl_rows(df: pd.DataFrame, mask: pd.Series, color: str = "rgba(255, 193, 7, 0.22)"):
    def paint(row):
        return [f"background-color: {color}; font-weight: bold" if mask.loc[row.name] else ""] * len(row)
    return df.style.apply(paint, axis=1).format(precision=2, na_rep="")


# ---------------- F&O market ----------------

def render_fno_market(data: dict, token: str):
    st.title("F&O market: stock and index futures and options")
    cons, src = _contracts()
    if cons.empty:
        st.error("No F&O contracts could be loaded.")
        return
    unds = fno.underlyings(cons)
    picks = set(_pick_syms(data))
    st.caption(f"Contracts from {src}: {len(unds)} underlyings, {len(cons):,} live contracts. "
               + ("Prices are live from Upstox (read-only)." if token else
                  "No Upstox token, so prices are estimates (Yahoo spot, fair value for futures, Black-Scholes "
                  "for options). OI, IV, PCR and max pain need a token."))

    # ---- list of F&O underlyings ----
    st.subheader("F&O stocks and indices")
    c1, c2, c3 = st.columns([2, 1, 1], vertical_alignment="bottom")
    q = c1.text_input("Search symbol or company", key="fm_q", placeholder="e.g. SBIN or State Bank")
    only_picks = c2.toggle("Only today's picks", key="fm_picks")
    kind = c3.segmented_control("Type", ["All", "Stocks", "Indices"], default="All", key="fm_type")
    view = unds.copy()
    view.insert(0, "pick", view["underlying"].isin(picks))
    if q:
        ql = q.lower()
        view = view[view["underlying"].str.lower().str.contains(ql, regex=False)
                    | view["name"].str.lower().str.contains(ql, regex=False)]
    if only_picks:
        view = view[view["pick"]]
    if kind == "Stocks":
        view = view[view["type"] == "EQUITY"]
    elif kind == "Indices":
        view = view[view["type"] == "INDEX"]
    if token and not view.empty:
        try:
            sub = view.head(200)
            qts = _ltp(token, tuple(k for k in list(sub["near_fut_key"]) + list(sub["underlying_key"]) if k))
            view["fut LTP"] = view["near_fut_key"].map(lambda k: (qts.get(k) or {}).get("last_price"))
            view["fut chg %"] = view["near_fut_key"].map(lambda k: (qts.get(k) or {}).get("chg_pct"))
            view["spot"] = view["underlying_key"].map(lambda k: (qts.get(k) or {}).get("last_price"))
            view["basis"] = view["fut LTP"] - view["spot"]
        except Exception as e:
            st.warning(f"Live futures quotes unavailable: {e}")
    view = view.sort_values("pick", ascending=False)
    st.dataframe(_hl_rows(view.drop(columns=["near_fut_key", "underlying_key"]), view["pick"]),
                 hide_index=True, width="stretch", height=360,
                 column_config={"pick": st.column_config.CheckboxColumn("Today's pick"),
                                "lot_size": st.column_config.NumberColumn("Lot size"),
                                "near_expiry": st.column_config.DateColumn("Near expiry"),
                                "option_expiries": st.column_config.NumberColumn("Option expiries")})
    st.caption("Highlighted rows are today's picks. Contract value = price × lot size.")

    # ---- option chain ----
    st.subheader("Option chain")
    choices = _underlying_choices(unds, data)
    a, b = st.columns(2)
    u = a.selectbox("Underlying", choices, key="fm_u", format_func=lambda s: _fmt_u(s, picks))
    exps = sorted(cons[(cons["underlying"] == u) & (cons["kind"] != "FUT")]["expiry"].unique())
    if not exps:
        exps = sorted(cons[(cons["underlying"] == u)]["expiry"].unique())
    expiry = b.selectbox("Expiry", exps, key="fm_exp", format_func=lambda d: d.strftime("%d %b %Y"))
    urow = unds[unds["underlying"] == u].iloc[0]
    lot = int(urow["lot_size"])
    fut = cons[(cons["underlying"] == u) & (cons["kind"] == "FUT")].sort_values("expiry")

    chain, live = pd.DataFrame(), False
    if token and urow["underlying_key"]:
        try:
            chain = _chain(token, urow["underlying_key"], expiry)
            live = not chain.empty
        except Exception as e:
            st.warning(f"Upstox option chain unavailable ({e}); showing estimates.")
    spot, vol, asof = _spot_vol(u)
    if live and chain["spot"].notna().any():
        spot = float(chain["spot"].dropna().iloc[0])
    if spot is None:
        st.error(f"No spot price for {u}.")
        return
    if not live:
        chain = fno.estimated_chain(cons, u, expiry, spot, vol)
    else:
        i = int((chain["strike"] - spot).abs().idxmin())
        chain = chain.iloc[max(0, i - 12): i + 13].reset_index(drop=True)
    atm_i = (chain["strike"] - spot).abs().idxmin()
    pcr, pain = fno.pcr_and_max_pain(chain) if live else (None, None)

    fut_px = None
    if not fut.empty:
        if token and fut.iloc[0]["key"]:
            try:
                fut_px = (_ltp(token, (fut.iloc[0]["key"],)).get(fut.iloc[0]["key"]) or {}).get("last_price")
            except Exception:
                fut_px = None
        if fut_px is None:
            fut_px = fno.est_price("FUT", spot, 0, fut.iloc[0]["expiry"], vol)
    m = st.columns(6)
    m[0].metric("Spot", f"{spot:,.2f}", help=f"As of {asof}" if not live and asof else None)
    m[1].metric("Near future" + ("" if token else " (fair value)"), f"{fut_px:,.2f}" if fut_px else "n/a")
    m[2].metric("Lot size", f"{lot:,}")
    m[3].metric("Days to expiry", f"{max((expiry - date.today()).days, 0)}")
    m[4].metric("PCR (OI)" if live else "Realised vol 20d", f"{pcr:.2f}" if pcr else f"{vol * 100:.1f}%")
    m[5].metric("Max pain" if live else "ATM strike",
                f"{pain:,.0f}" if pain else f"{chain.loc[atm_i, 'strike']:,.2f}")
    show = chain.drop(columns=[c for c in ("spot", "pcr", "CE key", "PE key") if c in chain.columns])
    st.dataframe(_hl_rows(show, pd.Series(show.index == atm_i, index=show.index)), hide_index=True, width="stretch", height=520)
    st.caption(("Live Upstox chain. " if live else "Estimated premiums (Black-Scholes with 20-day realised "
                "volatility, not traded prices). ") + "Highlighted row is at-the-money. Calls on the left, "
                "puts on the right. Premium × lot size = cost of one lot.")


# ---------------- F&O paper trading ----------------

def _meta_from(cons, u, kind, expiry, strike) -> dict:
    sel = cons[(cons["underlying"] == u) & (cons["kind"] == kind) & (cons["expiry"] == expiry)]
    if kind != "FUT":
        sel = sel[sel["strike"] == strike]
    row = sel.iloc[0] if not sel.empty else None
    lot = int(row["lot"]) if row is not None else int(cons[cons["underlying"] == u]["lot"].iloc[0])
    return {"underlying": u, "kind": kind, "expiry": expiry.isoformat(), "strike": float(strike or 0),
            "lot": lot, "key": row["key"] if row is not None else None,
            "ukey": row["underlying_key"] if row is not None else None}


def _price_all(metas: dict[str, dict], token: str) -> tuple[dict, dict, dict]:
    """Return (contract prices, underlying spots, price source) for every contract in metas."""
    prices, spots, src = {}, {}, {}
    qts = {}
    if token:
        keys = [m["key"] for m in metas.values() if m.get("key")] + [m["ukey"] for m in metas.values() if m.get("ukey")]
        if keys:
            try:
                qts = _ltp(token, tuple(sorted(set(keys))))
            except Exception as e:
                st.warning(f"Upstox quotes unavailable ({e}); using estimates.")
    for sym, m in metas.items():
        u, exp = m["underlying"], date.fromisoformat(m["expiry"])
        s_live = (qts.get(m.get("ukey")) or {}).get("last_price") if m.get("ukey") else None
        spot, vol, _ = _spot_vol(u)
        spot = s_live or spot
        if spot is not None:
            spots[u] = spot
        c_live = (qts.get(m.get("key")) or {}).get("last_price") if m.get("key") else None
        if c_live is not None:
            prices[sym], src[sym] = float(c_live), "live"
        elif spot is not None:
            prices[sym], src[sym] = round(fno.est_price(m["kind"], spot, m["strike"], exp, vol), 2), "estimate"
    return prices, spots, src


def _settle_expired(book: PaperBook) -> list[str]:
    msgs, today = [], date.today()
    metas = book.s.setdefault("meta", {})
    for o in book.s["orders"]:
        m = metas.get(o["symbol"])
        if o["status"] == "OPEN" and m and date.fromisoformat(m["expiry"]) < today:
            o["status"] = "EXPIRED"
    for sym, pos in list(book.s["positions"].items()):
        m = metas.get(sym)
        if not m or not pos["qty"] or date.fromisoformat(m["expiry"]) >= today:
            continue
        exp = date.fromisoformat(m["expiry"])
        sp = _spot_on(m["underlying"], exp)
        if sp is None:
            msgs.append(f"{sym} expired but no closing price for {m['underlying']} on {exp}; enter it manually.")
            continue
        px = round(fno.intrinsic(m["kind"], sp, m["strike"]), 2)
        side = "SELL" if pos["qty"] > 0 else "BUY"
        book.place(sym, side, abs(pos["qty"]), "MARKET", note=f"expiry settlement at {px} (spot {sp:,.2f})")
        book.process({sym: px})
        msgs.append(f"{sym} settled at expiry: {px} (underlying close {sp:,.2f})")
    book.save()
    return msgs


def render_fno_paper(data: dict, token: str, every: int = 0):
    st.subheader("F&O paper trading")
    st.caption("Futures and options are traded in lots; fills use live Upstox prices when your token is set, "
               "otherwise estimated prices or prices you enter.")
    cons, src = _contracts()
    if cons.empty:
        st.error("No F&O contracts could be loaded.")
        return
    unds = fno.underlyings(cons)
    picks = set(_pick_syms(data))
    book = PaperBook(FNO_STATE)
    metas = book.s.setdefault("meta", {})
    for msg in _settle_expired(book):
        st.toast(msg)

    # ---- contract picker ----
    st.subheader("New order")
    a, b, c, d = st.columns(4)
    u = a.selectbox("Underlying", _underlying_choices(unds, data), key="fp_u", format_func=lambda s: _fmt_u(s, picks))
    kind = b.segmented_control("Instrument", ["FUT", "CE", "PE"], default="FUT", key="fp_kind") or "FUT"
    exps = sorted(cons[(cons["underlying"] == u) & (cons["kind"] == kind)]["expiry"].unique())
    if not exps:
        st.warning(f"No {kind} contracts for {u}.")
        return
    expiry = c.selectbox("Expiry", exps, key="fp_exp", format_func=lambda x: x.strftime("%d %b %Y"))
    spot, vol, _ = _spot_vol(u)
    strike = 0.0
    if kind != "FUT":
        ks = sorted(cons[(cons["underlying"] == u) & (cons["kind"] == kind) & (cons["expiry"] == expiry)]["strike"].unique())
        atm = min(ks, key=lambda k: abs(k - spot)) if spot and ks else (ks[len(ks) // 2] if ks else 0)
        strike = d.selectbox("Strike", ks, index=ks.index(atm) if ks else 0, key=f"fp_k_{u}_{kind}_{expiry}",
                             format_func=lambda k: f"{k:g}" + ("  (ATM)" if k == atm else ""))
    sym = fno.label(u, kind, expiry, strike)
    meta = _meta_from(cons, u, kind, expiry, strike)

    with st.expander("Manual prices (use when the market is closed or to override estimates)"):
        manual = st.text_area("One per line: CONTRACT=PRICE", key="fp_manual",
                              placeholder=f"{sym}=123.45")

    all_metas = {**metas, sym: meta}
    prices, spots, srcs = _price_all(all_metas, token)
    for line in manual.splitlines():
        if "=" in line:
            k, v = line.rsplit("=", 1)
            try:
                prices[k.strip().upper()] = float(v)
                srcs[k.strip().upper()] = "manual"
            except ValueError:
                st.warning(f"Ignored: {line}")

    px = prices.get(sym)
    spot_now = spots.get(u, spot)
    e, f, g, h = st.columns(4)
    e.metric(f"{sym}", f"{px:,.2f}" if px is not None else "n/a", help=f"Price source: {srcs.get(sym, 'none')}")
    f.metric(f"{u} spot", f"{spot_now:,.2f}" if spot_now else "n/a")
    f2_lot = meta["lot"]
    g.metric("Lot size", f"{f2_lot:,}")
    h.metric("Price source", srcs.get(sym, "none").title())

    with st.form("fno_order"):
        a, b, c, d = st.columns(4)
        side = a.segmented_control("Side", ["BUY", "SELL"], default="BUY", key="fp_side")
        lots = b.number_input("Lots", min_value=1, value=1, step=1, key="fp_lots")
        otype = c.selectbox("Order type", list(ORDER_TYPES), key="fp_otype")
        d.caption(ORDER_TYPES.get(otype, ""))
        e, f, g, h = st.columns(4)
        lim = e.number_input("Limit price", min_value=0.0, value=0.0, step=0.05, key="fp_lim")
        trg = f.number_input("Trigger price", min_value=0.0, value=0.0, step=0.05, key="fp_trg")
        tgt = g.number_input("Target (OCO)", min_value=0.0, value=0.0, step=0.05, key="fp_tgt")
        stp = h.number_input("Stop-loss (OCO)", min_value=0.0, value=0.0, step=0.05, key="fp_stp")
        go_ = st.form_submit_button("Place paper order", type="primary")

    side = side or "BUY"
    qty = int(lots) * meta["lot"]
    if px is not None and spot_now:
        need = fno.margin_estimate(kind, side, qty, spot_now, px)
        what = "Premium payable" if (kind != "FUT" and side == "BUY") else \
            f"Estimated margin (~{fno.MARGIN_PCT:.0%} of contract value)"
        st.caption(f"{lots} lot(s) = {qty:,} units · contract value ₹{px * qty:,.0f} · {what}: ₹{need:,.0f}")

    if go_:
        try:
            o = book.place(sym, side, qty, otype, lim or None, trg or None, tgt or None, stp or None, ref_price=px)
            metas[o["symbol"]] = meta
            book.save()
            st.success(f"Paper order {o['id']} placed: {side} {lots} lot(s) ({qty:,}) {sym} {otype}")
        except ValueError as ex:
            st.error(str(ex))

    manual_syms = {k for k, v in srcs.items() if v == "manual"}

    # ---- live account panel: re-runs on its own every `every` seconds ----
    @st.fragment(run_every=every or None)
    def live_panel():
        bk = PaperBook(FNO_STATE)
        mts = bk.s.setdefault("meta", {})
        px_now, sp_now, src_now = dict(prices), dict(spots), dict(srcs)
        syms = {o["symbol"] for o in bk.s["orders"] if o["status"] == "OPEN"}
        syms |= {x for x, p in bk.s["positions"].items() if p["qty"]}
        err = None
        if token and syms:
            keys = [mts.get(x, {}).get(f) for x in syms for f in ("key", "ukey")]
            q, err = live_pnl.ltp_by_key(token, keys)
            for x in syms:
                m = mts.get(x, {})
                if m.get("ukey") in q:
                    sp_now[m["underlying"]] = q[m["ukey"]]
                if m.get("key") in q and x not in manual_syms:
                    px_now[x], src_now[x] = float(q[m["key"]]), "live"
        for ev in bk.process(px_now):
            st.toast(ev)

        pos_rows = []
        margin_used = 0.0
        for r in bk.positions(px_now):
            m = mts.get(r["symbol"], {})
            if r["qty"]:
                sp = sp_now.get(m.get("underlying"))
                ltp = r["ltp"] if r["ltp"] is not None else r["avg_price"]
                if sp:
                    margin_used += fno.margin_estimate(m.get("kind", "FUT"), "BUY" if r["qty"] > 0 else "SELL",
                                                       abs(r["qty"]), sp, ltp)
            if r["qty"] or r["realised"]:
                lot = m.get("lot") or 1
                pos_rows.append({"contract": r["symbol"], "lots": r["qty"] / lot, "qty": r["qty"],
                                 "avg": r["avg_price"], "ltp": r["ltp"], "source": src_now.get(r["symbol"], ""),
                                 "unrealised": r["unrealised"], "realised": r["realised"],
                                 "expiry": m.get("expiry")})
        summ = bk.summary(px_now)
        k = st.columns(5)
        k[0].metric("Equity", f"₹{summ['equity']:,.0f}")
        k[1].metric("Total P&L", f"₹{summ['pnl']:,.0f}")
        k[2].metric("Realised", f"₹{summ['realised']:,.0f}")
        k[3].metric("Unrealised", f"₹{summ['unrealised']:,.0f}")
        k[4].metric("Est. margin in use", f"₹{margin_used:,.0f}",
                    help=f"Rough estimate: premium for long options, ~{fno.MARGIN_PCT:.0%} of contract value for "
                         "futures and short options. Real SPAN margins differ.")

        st.subheader("Positions")
        if pos_rows:
            st.dataframe(pd.DataFrame(pos_rows), hide_index=True, width="stretch")
            st.caption("Options settle at intrinsic value and futures at the underlying's close after expiry "
                       "(checked when this page loads).")
        else:
            st.caption("No positions.")

        st.subheader("Open orders")
        open_o = [o for o in bk.s["orders"] if o["status"] == "OPEN"]
        if open_o:
            df = pd.DataFrame(open_o)[["id", "time", "symbol", "side", "qty", "type", "price", "trigger",
                                       "target", "stop", "triggered", "note"]]
            df["ltp"] = df["symbol"].map(px_now)
            st.dataframe(df, hide_index=True, width="stretch")
        else:
            st.caption("No open orders.")
        live_pnl.stamp(err, every)

    live_panel()

    book = PaperBook(FNO_STATE)
    open_o = [o for o in book.s["orders"] if o["status"] == "OPEN"]
    if open_o:
        a, b = st.columns([3, 1])
        cx = a.selectbox("Cancel order", ["—"] + [o["id"] for o in open_o], key="fp_cx")
        if b.button("Cancel selected", key="fp_cxb") and cx != "—":
            book.cancel(cx)
            st.rerun()

    st.subheader("Trade log")
    if book.s["trades"]:
        st.dataframe(pd.DataFrame(book.s["trades"][::-1]), hide_index=True, width="stretch")
    else:
        st.caption("No fills yet.")

    with st.expander("Reset F&O paper account"):
        cap = st.number_input("Starting capital (₹)", min_value=100000.0, value=1_000_000.0, step=50000.0,
                              key="fp_cap")
        if st.button("Reset (clears all F&O paper orders and trades)", key="fp_reset"):
            book.reset(cap)
            st.rerun()
    st.caption(f"Contracts from {src}. State is saved in {FNO_STATE.name}, separate from equity paper trading. "
               "Positions and P&L update on the live timer above.")
