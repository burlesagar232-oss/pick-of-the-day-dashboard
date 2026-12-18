"""Daily record: old dashboard (8501) vs new win-rate dashboard (8503), in rupees.

For one session it replays both dashboards' option rules on Upstox 5-minute candles and saves the result:
  reports/rules_compare_trades.csv   one row per trade (or skipped pick), both dashboards
  reports/rules_compare_daily.csv    one row per day: trades, wins, net P&L and running totals

8501  research picks from picks.json / pick_history.json, traded in their bias direction (Either side takes
      the side confirmed by 09:45, else no trade). Entry 09:45, skip if the gap in the bias direction is
      already > 0.5 ATR. 2 lots of the 1-strike-ITM option. Lot 1 at 1 ATR, lot 2 at 2 ATR, stop 1 ATR,
      lot 2's stop moves to entry after Target 1. Out at 15:15.
8503  09:45 opening-move scan of the 111 tested F&O stocks (wr_universe.json). Direction = 09:15-09:45 move.
      Needs: all 3 confirmation checks, gap <= 0.5 ATR, move >= 0.5 ATR since the open, 09:15-09:45 volume
      >= 35% of a normal day's, Nifty not already > 0.35% the same way. 2 lots of the 1-strike-ITM option,
      lot 1 at 0.25 ATR, lot 2 at 2 ATR, stop 1.5 ATR. "Top 3" = the 3 with the highest early volume.

Both use wr_engine.replay (the same engine the 65% research used): Black-Scholes premiums from 20-day
realised volatility, Rs 20 per order + 0.15% charges, plus 0.5% slippage per side. Estimates, not broker
fills. The results-day filter of 8503 is not applied here. Educational only, not advice.

    python compare_rules.py                 # latest session (today after 15:30 IST)
    python compare_rules.py 2026-12-18      # a given session
    python compare_rules.py --backfill      # every session in pick_history.json not yet recorded
"""

from __future__ import annotations

import datetime as dt
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import wr_engine as engine
import wr_feats as feats

HERE = Path(__file__).resolve().parent
REPORTS = HERE / "reports"
TRADES_CSV = REPORTS / "rules_compare_trades.csv"
DAILY_CSV = REPORTS / "rules_compare_daily.csv"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
API = "https://api.upstox.com/v3/historical-candle"
MASTER = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
NIFTY_KEY = "NSE_INDEX|Nifty 50"
EXTRA_KEYS = {"TRENT": "NSE_EQ|INE849A01020", "ITC": "NSE_EQ|INE154A01025",
              "ZYDUSLIFE": "NSE_EQ|INE010B01027", "JIOFIN": "NSE_EQ|INE758E01017"}
CFG_8501 = engine.Cfg(t1=1.0, t2=2.0, sl=1.0, slip_pct=0.5)
CFG_8503 = engine.Cfg(t1=0.25, t2=2.0, sl=1.5, slip_pct=0.5)
W_END, P0, P1, NSLOT = 6, 6, 72, 75   # 09:15-09:40 window, path 09:45..15:10, exit at the 15:15 open

S = requests.Session()
S.headers["Accept"] = "application/json"


# ---------------- data ----------------

def _get(url: str) -> list | None:
    for attempt in range(6):
        try:
            r = S.get(url, timeout=30)
        except requests.RequestException:
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(5 * (attempt + 1))
            continue
        if not r.ok:
            return None
        return (r.json().get("data") or {}).get("candles") or []
    return None


def _frame(c: list) -> pd.DataFrame:
    df = pd.DataFrame(c, columns=["ts", "open", "high", "low", "close", "volume", "oi"])
    df["ts"] = pd.to_datetime(df["ts"]).dt.tz_localize(None)
    return df.set_index("ts").sort_index()


def keys_for(symbols: set[str]) -> dict[str, str]:
    keys = {k.split(":", 1)[1]: v for k, v in json.loads((HERE / "instrument_keys.json").read_text()).items()
            if k.startswith("NSE_EQ:")}
    keys.update(EXTRA_KEYS)
    missing = symbols - set(keys)
    if missing:   # look the rest up in Upstox's public instrument file
        try:
            r = S.get(MASTER, timeout=60)
            for h in json.loads(gzip.decompress(r.content)):
                if h.get("segment") == "NSE_EQ" and h.get("trading_symbol") in missing:
                    keys[h["trading_symbol"]] = h["instrument_key"]
        except Exception as e:
            print("instrument file not available:", e)
    return {s: keys[s] for s in symbols if s in keys}


def candles(key: str, day: dt.date, today: dt.date) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """(5-minute bars of day, daily bars up to and including day)."""
    q = requests.utils.quote(key, safe="")
    if day == today:
        c5 = _get(f"{API}/intraday/{q}/minutes/5")
    else:
        c5 = _get(f"{API}/{q}/minutes/5/{day}/{day}")
    cd = _get(f"{API}/{q}/days/1/{day - dt.timedelta(days=1)}/{day - dt.timedelta(days=200)}")
    if not c5 or not cd:
        return None, None
    m5 = _frame(c5)
    m5 = m5[(m5.index.date == day) & (m5.index.time >= dt.time(9, 15)) & (m5.index.time <= dt.time(15, 25))]
    if m5.empty:
        return None, None
    d = _frame(cd)
    bar = pd.DataFrame({"open": [m5["open"].iloc[0]], "high": [m5["high"].max()], "low": [m5["low"].min()],
                        "close": [m5["close"].iloc[-1]], "volume": [m5["volume"].sum()], "oi": [0]},
                       index=[pd.Timestamp(day)])
    d = pd.concat([d[d.index.date < day], bar])
    return m5, d


def daily_feats(d: pd.DataFrame) -> pd.Series:
    """What is known before the last row's session (same as the research build)."""
    pc = d["close"].shift()
    tr = pd.concat([d["high"] - d["low"], (d["high"] - pc).abs(), (d["low"] - pc).abs()], axis=1).max(axis=1)
    f = pd.DataFrame(index=d.index)
    f["atr"] = tr.rolling(14, min_periods=5).mean()
    f["pc"] = d["close"]; f["ph"] = d["high"]; f["pl"] = d["low"]; f["po"] = d["open"]
    f["ppc"] = d["close"].shift(1); f["c5"] = d["close"].shift(5)
    f["ema20"] = d["close"].ewm(span=20, adjust=False).mean()
    f["ema50"] = d["close"].ewm(span=50, adjust=False).mean()
    f["avgvol"] = d["volume"].rolling(20, min_periods=5).mean()
    lr = np.log(d["close"]).diff()
    f["rv"] = (lr.rolling(20, min_periods=6).std() * np.sqrt(252)).clip(0.15, 1.2)
    rng = d["high"] - d["low"]
    f["nr7"] = (rng <= rng.rolling(7).min()).astype(float)
    f["inside"] = ((d["high"] <= d["high"].shift()) & (d["low"] >= d["low"].shift())).astype(float)
    f["hi20"] = d["high"].rolling(20).max(); f["lo20"] = d["low"].rolling(20).min()
    return f.shift(1).iloc[-1]


def grid(m5: pd.DataFrame) -> dict[str, np.ndarray]:
    slot = ((m5.index.hour * 60 + m5.index.minute) - 555) // 5
    out = {}
    for c in ("open", "high", "low", "close", "volume"):
        a = np.full(NSLOT, np.nan)
        for s_, v in zip(slot, m5[c].to_numpy(float)):
            if 0 <= s_ < NSLOT and np.isnan(a[s_]):
                a[s_] = v
        out[c] = a
    return out


def lot_size(sym: str, day: dt.date) -> float:
    fo = pd.read_csv(HERE / "fo_mktlots.csv", skipinitialspace=True, dtype=str)
    fo.columns = [c.strip() for c in fo.columns]
    fo = fo.apply(lambda c: c.str.strip()).set_index("SYMBOL")
    if sym not in fo.index:
        return np.nan
    col = f"{day:%b-%y}" if f"{day:%b-%y}" in fo.columns else fo.columns[1]
    return float(pd.to_numeric(fo.loc[sym, col], errors="coerce"))


def build(day: dt.date, symbols: set[str]) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    today = dt.datetime.now(IST).date()
    n5, nd = candles(NIFTY_KEY, day, today)
    ng = grid(n5) if n5 is not None else None
    n_pc = float(nd["close"].iloc[-2]) if nd is not None and len(nd) > 1 else np.nan
    rows, B, W, PX = [], [], [], []
    for s, key in sorted(keys_for(symbols).items()):
        m5, d = candles(key, day, today)
        time.sleep(0.12)
        if m5 is None or len(d) < 25:
            continue
        g = grid(m5)
        f = daily_feats(d)
        O, H, L, C, V = g["open"], g["high"], g["low"], g["close"], g["volume"]
        if np.isnan(O[:W_END]).any() or np.isnan(C[W_END - 1]) or np.isnan(H[P0:P1]).sum() > 3 or not f["atr"] > 0:
            continue
        tp = (H[:W_END] + L[:W_END] + C[:W_END]) / 3
        volw = np.nansum(V[:W_END])
        h, l, o, cc = H[P0:P1].copy(), L[P0:P1].copy(), O[P0:P1].copy(), C[P0:P1].copy()
        for j in range(len(h)):
            if np.isnan(h[j]):
                h[j] = l[j] = o[j] = cc[j] = cc[j - 1] if j else C[W_END - 1]
        eod = O[P1] if not np.isnan(O[P1]) else cc[-1]
        rows.append({"sym": s, "date": day, "lot": lot_size(s, day), "open": O[0], "px": C[W_END - 1],
                     "hw": np.nanmax(H[:W_END]), "lw": np.nanmin(L[:W_END]),
                     "vwap": np.nansum(tp * V[:W_END]) / volw if volw > 0 else np.nanmean(tp), "volw": volw,
                     "eod": eod, **f.to_dict(),
                     "n_o": ng["open"][0] if ng else np.nan, "n_c": ng["close"][W_END - 1] if ng else np.nan,
                     "n_pc": n_pc, "s_o": np.nan, "s_c": np.nan, "s_pc": np.nan, "vix": np.nan})
        B.append(h); W.append(l); PX.append(o)
    return pd.DataFrame(rows), np.array(B), np.array(W), np.array(PX)


# ---------------- picks ----------------

def picks_for(day: dt.date) -> dict[str, str]:
    """{symbol: bias} for the session: picks.json if it is that session, else pick_history.json."""
    try:
        pj = json.loads((HERE / "picks.json").read_text(encoding="utf-8"))
        sd = dt.datetime.strptime(" ".join(str(pj["session"]).split()[-3:]), "%d %b %Y").date()
        if sd == day:
            return {(p.get("nse_symbols") or [str(p["symbol"]).split(",")[0].strip()])[0]: p.get("bias", "")
                    for p in pj.get("picks", [])}
    except Exception:
        pass
    hist = json.loads((HERE / "pick_history.json").read_text(encoding="utf-8"))
    return {h["symbol"]: h.get("bias", "") for h in hist if h["date"] == day.isoformat()}


def history_dates() -> list[dt.date]:
    hist = json.loads((HERE / "pick_history.json").read_text(encoding="utf-8"))
    return sorted({dt.date.fromisoformat(h["date"]) for h in hist})


# ---------------- compare ----------------

def _trades(dash: str, T: pd.DataFrame, H, L, O, d, cfg, extra: dict | None = None) -> pd.DataFrame:
    if len(T) == 0:
        return pd.DataFrame()
    r = engine.replay(T.reset_index(drop=True), H, L, O, np.asarray(d, float), cfg)
    out = pd.DataFrame({"date": T["date"].values, "dashboard": dash, "symbol": T["sym"].values,
                        "option": np.where(np.asarray(d) > 0, "CE", "PE"), "entry_0945": T["px"].round(2).values,
                        "atr": T["atr"].round(2).values, "lot": T["lot"].values,
                        "lot1": r["r1"].values if "r1" in r else "", "lot2": r["r2"].values if "r2" in r else "",
                        "R": r["R"].round(2).values, "premium_paid": r["paid"].round(0).values,
                        "net_pnl": r["net"].round(0).values, "win": r["win"].values, "note": ""})
    for k, v in (extra or {}).items():
        out[k] = v
    return out


def compare(day: dt.date) -> tuple[pd.DataFrame, dict]:
    universe = set(json.loads((HERE / "wr_universe.json").read_text()))
    picks = picks_for(day)
    T, H, L, O = build(day, universe | set(picks))
    if T.empty:
        raise SystemExit(f"No candle data for {day} (holiday, or data not out yet).")
    rows = []
    # 8503
    U = T["sym"].isin(universe).to_numpy()
    d = np.sign(T["px"] - T["open"]).to_numpy()
    F = feats.features(T, d)
    ok = (U & (F["gap"] <= 0.5) & (F["confirm"] == "Confirmed") & (F["vol_share"] >= 0.35)
          & (F["nifty_dir"] <= 0.35).fillna(True) & (F["drive"] >= 0.5) & (d != 0) & T["lot"].notna()).to_numpy()
    t3 = _trades("8503", T[ok], H[ok], L[ok], O[ok], d[ok], CFG_8503, {"early_vol_share": F["vol_share"][ok].round(2).values})
    if not t3.empty:
        t3["top3"] = t3["early_vol_share"].rank(ascending=False, method="first") <= 3
        rows.append(t3)
    # 8501
    sel, dirs, skipped = [], [], []
    syms = list(T["sym"])
    for s, b in picks.items():
        if s not in syms:
            skipped.append((s, b, "no candle data"))
            continue
        i = syms.index(s)
        if np.isnan(T["lot"].iloc[i]):
            skipped.append((s, b, "no F&O options"))
            continue
        bl = (b or "").lower()
        dd = 1 if bl.startswith("up") else -1 if bl.startswith("down") else 0
        if dd == 0:
            dd = int(np.sign(T["px"].iloc[i] - T["open"].iloc[i]))
            st = feats.features(T.iloc[[i]], np.array([dd]))["confirm"].iloc[0] if dd else "Not"
            if st != "Confirmed":
                skipped.append((s, b, f"either side, no side confirmed by 09:45 ({st})"))
                continue
        g = dd * (T["open"].iloc[i] - T["pc"].iloc[i]) / T["atr"].iloc[i]
        if g > 0.5:
            skipped.append((s, b, f"gap already {g:.2f} ATR in the bias direction"))
            continue
        sel.append(i); dirs.append(dd)
    idx = np.array(sel, int)
    t1 = _trades("8501", T.iloc[idx], H[idx], L[idx], O[idx], np.array(dirs), CFG_8501,
                 {"bias": [picks[syms[i]] for i in idx]})
    if not t1.empty:
        rows.append(t1)
    if skipped:
        rows.append(pd.DataFrame([{"date": day, "dashboard": "8501", "symbol": s, "bias": b, "note": f"No trade: {why}"}
                                  for s, b, why in skipped]))
    tr = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    nifty30 = float((T["n_c"].iloc[0] / T["n_o"].iloc[0] - 1) * 100) if len(T) else np.nan

    def summ(x: pd.DataFrame) -> tuple[int, int, float, float]:
        x = x[x.get("net_pnl", pd.Series(dtype=float)).notna()] if "net_pnl" in x else x.iloc[0:0]
        return len(x), int(x["win"].sum()) if len(x) else 0, float(x["net_pnl"].sum()) if len(x) else 0.0, \
            float(x["premium_paid"].sum()) if len(x) else 0.0

    a = summ(t1) if not t1.empty else (0, 0, 0.0, 0.0)
    b_ = summ(t3) if not t3.empty else (0, 0, 0.0, 0.0)
    top = t3[t3["top3"]] if not t3.empty else pd.DataFrame()
    day_row = {"date": day, "nifty_0915_0945_pct": round(nifty30, 2),
               "8501_trades": a[0], "8501_wins": a[1], "8501_net": round(a[2]), "8501_premium": round(a[3]),
               "8503_trades": b_[0], "8503_wins": b_[1], "8503_net": round(b_[2]), "8503_premium": round(b_[3]),
               "8503_top3_net": round(float(top["net_pnl"].sum())) if len(top) else 0,
               "8501_picks": len(picks), "8501_skipped": len(skipped)}
    return tr, day_row


def save(day: dt.date, tr: pd.DataFrame, row: dict) -> pd.DataFrame:
    REPORTS.mkdir(exist_ok=True)
    old = pd.read_csv(TRADES_CSV) if TRADES_CSV.exists() else pd.DataFrame()
    if not old.empty:
        old = old[old["date"].astype(str) != day.isoformat()]
    pd.concat([old, tr], ignore_index=True).sort_values(["date", "dashboard"], kind="stable").to_csv(TRADES_CSV, index=False)
    dly = pd.read_csv(DAILY_CSV) if DAILY_CSV.exists() else pd.DataFrame()
    if not dly.empty:
        dly = dly[dly["date"].astype(str) != day.isoformat()]
    dly = pd.concat([dly, pd.DataFrame([row])], ignore_index=True)
    dly["date"] = dly["date"].astype(str)
    dly = dly.sort_values("date").reset_index(drop=True)
    for k in ("8501_net", "8503_net", "8503_top3_net"):
        dly[k.replace("_net", "_running")] = dly[k].cumsum()
    dly["leader_today"] = np.where(dly["8501_net"] > dly["8503_net"], "8501",
                                   np.where(dly["8503_net"] > dly["8501_net"], "8503", "tie"))
    dly.to_csv(DAILY_CSV, index=False)
    return dly


def latest_session() -> dt.date:
    now = dt.datetime.now(IST)
    d = now.date() if now.time() >= dt.time(15, 35) else now.date() - dt.timedelta(days=1)
    while d.weekday() >= 5:
        d -= dt.timedelta(days=1)
    return d


def run(day: dt.date) -> None:
    tr, row = compare(day)
    dly = save(day, tr, row)
    print(json.dumps({k: (str(v) if isinstance(v, dt.date) else v) for k, v in row.items()}))
    print(dly.tail(1).to_string(index=False))


def main(argv: list[str]) -> None:
    if "--backfill" in argv:
        done = set(pd.read_csv(DAILY_CSV)["date"].astype(str)) if DAILY_CSV.exists() else set()
        for d in history_dates():
            if d.isoformat() not in done:
                print("==", d)
                run(d)
    days = [dt.date.fromisoformat(a) for a in argv if a[:2] == "20"]
    if days:
        for d in days:
            run(d)
    elif "--backfill" not in argv:
        run(latest_session())


if __name__ == "__main__":
    main(sys.argv[1:])
