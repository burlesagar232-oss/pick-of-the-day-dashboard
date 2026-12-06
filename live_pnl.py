"""Fast Upstox LTP polling for the live P&L panels on the paper-trading pages.

Read-only quotes. One batched LTP call per refresh, cached for 1 second so several panels (or a
quick rerun) share it. Upstox allows about 50 quote calls a second and 2,000 per 30 minutes, so
one call a second stays inside the limits; on a 429 the last good prices are kept.
"""

from __future__ import annotations

import datetime as dt

import streamlit as st

import live_data as ld

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
REFRESH = {"Every second": 1, "Every 5 seconds": 5, "Every 30 seconds": 30, "Off": 0}


@st.cache_data(ttl=1, show_spinner=False)
def _ltp(token: str, keys: tuple) -> dict:
    q = ld.Upstox(token).ltp(list(keys))
    return {k: v["last_price"] for k, v in q.items() if v.get("last_price") is not None}


def ltp_by_key(token: str, keys) -> tuple[dict, str | None]:
    """{instrument_key: last_price}, plus an error note. Falls back to the last good quotes."""
    keys = tuple(sorted({k for k in keys if k}))
    if not token or not keys:
        return {}, None
    store = st.session_state.setdefault("_live_pnl_last", {})
    try:
        got = _ltp(token, keys)
        store.update(got)
        return got, None
    except Exception as e:  # rate limit, expired token, network
        return {k: store[k] for k in keys if k in store}, str(e)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def equity_keys(token: str, syms: tuple) -> dict:
    up = ld.Upstox(token)
    out = {}
    for s in syms:
        try:
            k = up.equity_key(s)
        except Exception:
            k = None
        if k:
            out[s] = k
    return out


def refresh_control(token: str) -> int:
    """Picker for the live P&L refresh rate. Returns seconds (0 = off)."""
    if not token:
        st.info("Add your Upstox access token in the sidebar to see live P&L that refreshes every second. "
                "Without it, orders fill against prices you type in.", icon=":material/key:")
        return 0
    lbl = st.segmented_control("Live P&L refresh", list(REFRESH), default="Every second", key="pnl_every")
    return REFRESH.get(lbl or "Off", 0)


def stamp(err: str | None, every: int):
    now = dt.datetime.now(IST)
    msg = f"Live P&L updated {now:%H:%M:%S} IST" + (f" · every {every}s" if every else " · auto refresh off")
    if err:
        st.caption(f":orange[{msg} · Upstox: {err[:120]} (showing last prices)]")
    else:
        st.caption(msg)
