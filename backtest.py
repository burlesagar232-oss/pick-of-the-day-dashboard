"""Backtester for picking F&O stocks (and estimating an ATM option on them).

Data: Upstox daily candles (v3 historical API, read-only) or Yahoo Finance (.NS) as a fallback.

Strategies (daily bars, signal on close, enter next day's open):
  breakout        close above the N-day high -> long; below the N-day low -> short
  rsi_reversion   RSI(14) below lower band -> long; above upper band -> short
  volume_spike    volume > X * 20-day average and |day move| > Y% -> follow the move
  momentum_rank   each day, long the top-K by N-day return and short the bottom-K

Exit: after `hold` days, or earlier at stop-loss % / target % (checked on daily high/low).

Option estimate: for every trade, prices an at-the-money option (CE for long, PE for short)
with Black-Scholes at entry and exit, using the stock's 20-day realised volatility,
30 days to expiry at entry and zero rates. It is a rough proxy: real premiums include
implied-volatility moves, skew, spreads and lot sizes.
"""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

UPSTOX_BASE = "https://api.upstox.com"


# ---------------- data ----------------

def load_upstox(token: str, instrument_key: str, start: date, end: date) -> pd.DataFrame:
    url = (f"{UPSTOX_BASE}/v3/historical-candle/{requests.utils.quote(instrument_key, safe='')}"
           f"/days/1/{end.isoformat()}/{start.isoformat()}")
    r = requests.get(url, headers={"Authorization": f"Bearer {token}", "Accept": "application/json"}, timeout=30)
    r.raise_for_status()
    candles = (r.json().get("data") or {}).get("candles") or []
    df = pd.DataFrame(candles, columns=["ts", "open", "high", "low", "close", "volume", "oi"][: len(candles[0])] if candles else None)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["ts"]).dt.tz_localize(None).dt.normalize()
    return df.set_index("date").sort_index()[["open", "high", "low", "close", "volume"]].astype(float)


def load_yahoo(symbol: str, start: date, end: date) -> pd.DataFrame:
    import yfinance as yf
    df = yf.Ticker(f"{symbol}.NS").history(start=start, end=end + timedelta(days=1), auto_adjust=False)
    if df.empty:
        return df
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].astype(float)
    return df.dropna(subset=["open", "high", "low", "close"])  # Yahoo can add a blank row for today


# ---------------- indicators ----------------

def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def signals(df: pd.DataFrame, strategy: str, p: dict) -> pd.Series:
    """+1 long, -1 short, 0 none, on each bar's close."""
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
    s = pd.Series(0, index=df.index)
    if strategy == "breakout":
        n = p.get("lookback", 20)
        s[c > h.shift(1).rolling(n).max()] = 1
        s[c < l.shift(1).rolling(n).min()] = -1
    elif strategy == "rsi_reversion":
        r = rsi(c, 14)
        s[r < p.get("rsi_low", 30)] = 1
        s[r > p.get("rsi_high", 70)] = -1
    elif strategy == "schedule":           # enter every `hold` bars regardless of trend (for neutral structures)
        s.iloc[::max(1, int(p.get("hold", 5)))] = 1
    elif strategy == "trend":              # pick-of-the-day trend score: above/below 20 & 50 DMA with 20d momentum
        m20, m50, r20 = c.rolling(20).mean(), c.rolling(50).mean(), c.pct_change(20)
        s[(c > m20) & (c > m50) & (r20 > 0)] = 1
        s[(c < m20) & (c < m50) & (r20 < 0)] = -1
    elif strategy == "volume_spike":
        avg = v.shift(1).rolling(20).mean()
        mv = c.pct_change() * 100
        spike = v > p.get("vol_mult", 2.0) * avg
        s[spike & (mv > p.get("min_move", 2.0))] = 1
        s[spike & (mv < -p.get("min_move", 2.0))] = -1
    if not p.get("allow_short", True):
        s[s < 0] = 0
    if p.get("short_only"):
        s[s > 0] = 0
    return s


def trend_check(df: pd.DataFrame) -> dict:
    """Simple price-trend snapshot on daily bars: Downside when price is below both the 20- and 50-day
    averages and down over 20 days; Upside when the opposite; otherwise Mixed."""
    c = df["close"].dropna()
    last = float(c.iloc[-1])
    ma20, ma50 = float(c.rolling(20).mean().iloc[-1]), float(c.rolling(50).mean().iloc[-1])
    r1 = (last / float(c.iloc[-2]) - 1) * 100 if len(c) > 1 else np.nan
    r5 = (last / float(c.iloc[-6]) - 1) * 100 if len(c) > 5 else np.nan
    r20 = (last / float(c.iloc[-21]) - 1) * 100 if len(c) > 20 else np.nan
    if last < ma20 and last < ma50 and r20 < 0:
        trend = "Downside"
    elif last > ma20 and last > ma50 and r20 > 0:
        trend = "Upside"
    else:
        trend = "Mixed"
    return {"last_close": round(last, 2), "1d %": round(r1, 2), "5d %": round(r5, 2), "20d %": round(r20, 2),
            "vs 20DMA %": round((last / ma20 - 1) * 100, 2), "vs 50DMA %": round((last / ma50 - 1) * 100, 2),
            "RSI 14": round(float(rsi(c, 14).iloc[-1]), 1), "trend": trend, "as_of": c.index[-1].date()}


# ---------------- option pricing ----------------

def _ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs_price(S, K, T, sigma, call=True):
    if T <= 0 or sigma <= 0:
        return max(0.0, S - K) if call else max(0.0, K - S)
    d1 = (math.log(S / K) + 0.5 * sigma ** 2 * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S * _ncdf(d1) - K * _ncdf(d2) if call else K * _ncdf(-d2) - S * _ncdf(-d1)


# ---------------- trade simulation ----------------

def simulate(df: pd.DataFrame, sig: pd.Series, symbol: str, p: dict) -> list[dict]:
    hold, sl, tgt = p.get("hold", 5), p.get("stop_pct", 3.0), p.get("target_pct", 6.0)
    dte = p.get("dte", 30)
    vol = df["close"].pct_change().rolling(20).std() * math.sqrt(252)
    trades, i, idx = [], 0, df.index
    while i < len(df) - 1:
        d = int(sig.iloc[i])
        if d == 0 or pd.isna(vol.iloc[i]):
            i += 1
            continue
        e = i + 1
        entry = df["open"].iloc[e]
        stop_px = entry * (1 - sl / 100) if d > 0 else entry * (1 + sl / 100)
        tgt_px = entry * (1 + tgt / 100) if d > 0 else entry * (1 - tgt / 100)
        exit_px, reason, j = None, "time", e
        for j in range(e, min(e + hold, len(df))):
            hi, lo = df["high"].iloc[j], df["low"].iloc[j]
            if d > 0 and lo <= stop_px:
                exit_px, reason = stop_px, "stop"; break
            if d < 0 and hi >= stop_px:
                exit_px, reason = stop_px, "stop"; break
            if d > 0 and hi >= tgt_px:
                exit_px, reason = tgt_px, "target"; break
            if d < 0 and lo <= tgt_px:
                exit_px, reason = tgt_px, "target"; break
        if exit_px is None:
            exit_px = df["close"].iloc[j]
        ret = (exit_px / entry - 1) * 100 * d
        sigma = float(vol.iloc[i])
        days = (idx[j] - idx[e]).days
        o_in = bs_price(entry, entry, dte / 365, sigma, call=d > 0)
        o_out = bs_price(exit_px, entry, max(0, dte - days) / 365, sigma, call=d > 0)
        opt_ret = (o_out / o_in - 1) * 100 if o_in > 0 else np.nan
        trades.append({"symbol": symbol, "side": "LONG" if d > 0 else "SHORT", "signal_date": idx[i].date(),
                       "entry_date": idx[e].date(), "exit_date": idx[j].date(), "entry": round(entry, 2),
                       "exit": round(exit_px, 2), "exit_reason": reason, "stock_ret_pct": round(ret, 2),
                       "atm_option_ret_pct": round(opt_ret, 1), "vol_20d": round(sigma * 100, 1)})
        i = j + 1
    return trades


def momentum_rank(frames: dict[str, pd.DataFrame], p: dict) -> dict[str, pd.Series]:
    n, k = p.get("lookback", 20), p.get("top_k", 3)
    closes = pd.DataFrame({s: f["close"] for s, f in frames.items()}).dropna(how="all")
    mom = closes.pct_change(n)
    out = {s: pd.Series(0, index=frames[s].index) for s in frames}
    rebalance = mom.index[n::p.get("hold", 5)]
    for dt in rebalance:
        row = mom.loc[dt].dropna().sort_values()
        for s in row.index[-k:]:
            if dt in out[s].index:
                out[s].loc[dt] = 1
        if p.get("allow_short", True):
            for s in row.index[:k]:
                if dt in out[s].index:
                    out[s].loc[dt] = -1
    return out


def run(frames: dict[str, pd.DataFrame], strategy: str, p: dict) -> pd.DataFrame:
    trades = []
    sigs = momentum_rank(frames, p) if strategy == "momentum_rank" else None
    for s, df in frames.items():
        if df is None or len(df) < 40:
            continue
        sg = sigs[s] if sigs else signals(df, strategy, p)
        trades += simulate(df, sg, s, p)
    return pd.DataFrame(trades)


def fno_pnl(trades: pd.DataFrame, instrument: str, lots: dict[str, int], n_lots: int = 1,
            otm_pct: float = 0.0, dte: int = 30, margin_pct: float = 0.18, cost_per_lot: float = 100.0,
            rate: float = 0.065, width_pct: float = 3.0) -> pd.DataFrame:
    """Turn underlying trades from run() into F&O trades in rupees.

    instrument:
      FUT               long/short the future (fair value spot x e^(rT))
      BUY_OPT           long signal buys a CE, short signal buys a PE (strike otm_pct out of the money)
      SELL_OPT          long signal sells a PE, short signal sells a CE
      BULL_BEAR_SPREAD  debit spread in the signal's direction, legs width_pct apart
      SHORT_STRADDLE    sell ATM CE + PE (direction ignored)
      SHORT_STRANGLE    sell OTM CE + PE (direction ignored)
      IRON_CONDOR       short strangle plus wings width_pct further out (direction ignored)
    Option premiums are Black-Scholes estimates with the stock's 20-day realised vol (no IV, skew or
    spreads). Capital = net debit for long-only positions, max loss for spreads/condors, margin_pct x
    contract value for futures and naked short options. cost_per_lot = round-trip costs per lot per leg.
    """
    if trades.empty:
        return trades
    out = []
    for t in trades.itertuples():
        lot = int(lots.get(t.symbol, 1)) * n_lots
        d = 1 if t.side == "LONG" else -1
        sigma = t.vol_20d / 100
        held = (pd.Timestamp(t.exit_date) - pd.Timestamp(t.entry_date)).days
        T_in, T_out = dte / 365, max(0, dte - held) / 365
        fees = cost_per_lot * (lot / max(1, int(lots.get(t.symbol, 1))))
        S = t.entry
        if instrument == "FUT":
            f_in, f_out = S * math.exp(rate * T_in), t.exit * math.exp(rate * T_out)
            pnl = (f_out - f_in) * d * lot - fees
            capital = margin_pct * f_in * lot
            desc, net_in, net_out = ("LONG FUT" if d > 0 else "SHORT FUT"), f_in, f_out
        else:
            legs = option_legs(instrument, d, S, otm_pct, width_pct)
            fees *= len(legs)
            val_in = sum(q * bs_price(S, k, T_in, sigma, call=c) for q, c, k in legs)
            val_out = sum(q * bs_price(t.exit, k, T_out, sigma, call=c) for q, c, k in legs)
            pnl = (val_out - val_in) * lot - fees
            shorts = [l for l in legs if l[0] < 0]
            longs = [l for l in legs if l[0] > 0]
            if not shorts:                       # pure debit
                capital = val_in * lot
            elif longs and instrument in ("BULL_BEAR_SPREAD", "IRON_CONDOR"):  # defined risk
                capital = max(width_pct / 100 * S * lot + val_in * lot, 1.0)  # width minus credit received
            else:                                 # naked short options
                capital = margin_pct * S * lot
            desc = " / ".join(f"{'BUY' if q > 0 else 'SELL'} {k:.0f}{'CE' if c else 'PE'}" for q, c, k in legs)
            net_in, net_out = val_in, val_out
        out.append({"symbol": t.symbol, "signal": t.side, "position": desc, "entry_date": t.entry_date,
                    "exit_date": t.exit_date, "days": held, "exit_reason": t.exit_reason,
                    "underlying_in": t.entry, "underlying_out": t.exit, "net_price_in": round(net_in, 2),
                    "net_price_out": round(net_out, 2), "qty": lot, "pnl_rs": round(pnl, 0),
                    "capital_rs": round(capital, 0),
                    "ret_on_capital_pct": round(pnl / capital * 100, 2) if capital else np.nan})
    return pd.DataFrame(out)


def option_legs(instrument: str, d: int, S: float, otm: float, width: float) -> list[tuple[int, bool, float]]:
    """(quantity sign, is_call, strike) for each leg. d = +1 long signal, -1 short signal."""
    up, dn = S * (1 + otm / 100), S * (1 - otm / 100)
    if instrument == "BUY_OPT":
        return [(1, True, up)] if d > 0 else [(1, False, dn)]
    if instrument == "SELL_OPT":
        return [(-1, False, dn)] if d > 0 else [(-1, True, up)]
    if instrument == "BULL_BEAR_SPREAD":   # debit spread in the signal's direction
        w = S * width / 100
        return [(1, True, up), (-1, True, up + w)] if d > 0 else [(1, False, dn), (-1, False, dn - w)]
    if instrument == "SHORT_STRADDLE":
        return [(-1, True, S), (-1, False, S)]
    if instrument == "SHORT_STRANGLE":
        return [(-1, True, up), (-1, False, dn)]
    if instrument == "IRON_CONDOR":
        w = S * width / 100
        return [(-1, True, up), (1, True, up + w), (-1, False, dn), (1, False, dn - w)]
    raise ValueError(instrument)


def rupee_metrics(ft: pd.DataFrame) -> dict:
    if ft.empty:
        return {}
    p = ft["pnl_rs"]
    eq = p.cumsum()
    wins, losses = p[p > 0], p[p <= 0]
    return {"Trades": len(p), "Win rate %": round(len(wins) / len(p) * 100, 1),
            "Net P&L (₹)": round(p.sum(), 0), "Avg P&L per trade (₹)": round(p.mean(), 0),
            "Avg win (₹)": round(wins.mean(), 0) if len(wins) else 0,
            "Avg loss (₹)": round(losses.mean(), 0) if len(losses) else 0,
            "Profit factor": round(wins.sum() / abs(losses.sum()), 2) if losses.sum() else float("inf"),
            "Max drawdown (₹)": round((eq - eq.cummax()).min(), 0),
            "Avg capital per trade (₹)": round(ft["capital_rs"].mean(), 0),
            "Avg return on capital %": round(ft["ret_on_capital_pct"].mean(), 2)}


def metrics(trades: pd.DataFrame, col: str = "stock_ret_pct") -> dict:
    if trades.empty:
        return {}
    r = trades[col].dropna()
    wins, losses = r[r > 0], r[r <= 0]
    eq = r.cumsum()
    dd = (eq - eq.cummax()).min()
    return {"Trades": len(r), "Win rate %": round(len(wins) / len(r) * 100, 1),
            "Avg return %": round(r.mean(), 2), "Avg win %": round(wins.mean(), 2) if len(wins) else 0,
            "Avg loss %": round(losses.mean(), 2) if len(losses) else 0,
            "Profit factor": round(wins.sum() / abs(losses.sum()), 2) if losses.sum() else float("inf"),
            "Sum of returns %": round(r.sum(), 1), "Max drawdown (sum) %": round(dd, 1)}
