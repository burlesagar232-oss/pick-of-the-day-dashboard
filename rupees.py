"""Rupee sizing for every P&L the dashboard shows.

One rule everywhere, the same as the ATM-options P&L record (lot_pnl.py):
  F&O stock      quantity = 2 lots of its NSE F&O lot size for that month (fo_mktlots.csv)
  other stocks   quantity = RISK_RS / risk per share (the entry-to-stop distance where the trade has a stop,
                 else 1% of the entry price), as in the win-rate plan's "Risk per trade (Rs)"
P&L in rupees = return % x entry price x quantity (net of the same costs as the % figure).
"""

from __future__ import annotations

import datetime as dt
import math
from functools import lru_cache

import pandas as pd

LOTS = 2
RISK_RS = 2000.0
CAPTION = ("P&L in rupees: 2 lots of each stock's F&O lot size (fo_mktlots.csv); stocks outside F&O are sized "
           f"to risk ₹{RISK_RS:,.0f} per trade (entry to stop, or 1% of the price where a trade has no stop).")


@lru_cache(maxsize=1)
def _sizes():
    import lot_pnl
    try:
        return lot_pnl.lot_sizes()
    except Exception:
        return None


def lot(sym: str, day) -> int | None:
    import lot_pnl
    s = _sizes()
    if s is None or not sym:
        return None
    d = pd.Timestamp(day).date() if day is not None else dt.date.today()
    return lot_pnl.lot_for(s, str(sym), d)


def qty(sym: str, day, entry: float | None, risk_per_share: float | None = None) -> int | None:
    n = lot(sym, day)
    if n:
        return LOTS * n
    if not entry or entry != entry:
        return None
    risk = risk_per_share if risk_per_share and risk_per_share == risk_per_share and risk_per_share > 0 \
        else 0.01 * entry
    return max(1, math.floor(RISK_RS / risk))


def pnl(sym: str, day, entry: float | None, ret_pct: float | None, risk_per_share: float | None = None) -> float | None:
    if ret_pct is None or entry is None or pd.isna(ret_pct) or pd.isna(entry):
        return None
    q = qty(sym, day, entry, risk_per_share)
    return round(ret_pct / 100 * entry * q, 0) if q else None


def add(df: pd.DataFrame, ret_col: str = "stock_ret_pct", sym_col: str = "symbol", day_col: str = "entry_date",
        entry_col: str = "entry", stop_col: str | None = None, out: str = "P&L ₹") -> pd.DataFrame:
    """Adds "Qty" and the rupee P&L column to a trades table."""
    if df is None or df.empty or ret_col not in df:
        return df
    df = df.copy()
    q, p = [], []
    for r in df.to_dict("records"):
        risk = abs(r[entry_col] - r[stop_col]) if stop_col and stop_col in r and pd.notna(r.get(stop_col)) else None
        qq = qty(r.get(sym_col), r.get(day_col), r.get(entry_col), risk)
        q.append(qq)
        p.append(round(r[ret_col] / 100 * r[entry_col] * qq, 0) if qq and pd.notna(r.get(ret_col)) else None)
    df["Qty"], df[out] = q, p
    return df


def fmt(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"-₹{abs(v):,.0f}" if v < 0 else f"₹{v:,.0f}"


def col(label: str, help: str | None = None):
    import streamlit as st
    return st.column_config.NumberColumn(label, format="₹%,d", help=help)
