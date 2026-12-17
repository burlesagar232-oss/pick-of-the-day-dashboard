"""Daily performance report for the Pick of the Day stocks.

Writes Pick_of_the_Day_Performance.xlsx next to this file (CSV copies too if Excel can't be written):
  Summary   one row per day: picks, hits, hit rate, average move in the pick's direction, ATR-plan result
  Daily     one row per pick per day: open, high, low, close, % change, move in the bias direction,
            whether it went the right way, and the ATR stop/target plan's result (same rules as the
            dashboard's scorecard: stop 1 x ATR, target 1.5 x ATR, out at 15:15, 0.1% costs)
  By bias / By sector   hit rate and average move for each group, all days

Each run also adds the current picks.json to pick_history.json, so the history keeps growing as
picks.json is replaced each morning. Run it after the close (Task Scheduler runs it at 16:15 IST on
weekdays). Prices: Yahoo Finance daily candles, and 5-minute candles for the last month.

    python daily_performance.py
Educational only. Not financial advice.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import edge  # noqa: E402

OUT_XLSX = HERE / "Pick_of_the_Day_Performance.xlsx"
PICKS = HERE / "picks.json"
HISTORY = HERE / "pick_history.json"
REPORTS = HERE / "reports"
IST = edge.IST


def _session_date(d: dict) -> dt.date | None:
    try:
        return dt.datetime.strptime(" ".join(str(d["session"]).split()[-3:]), "%d %b %Y").date()
    except (KeyError, ValueError):
        return None


def update_history() -> list[dict]:
    hist = json.loads(HISTORY.read_text(encoding="utf-8")) if HISTORY.exists() else []
    try:
        d = json.loads(PICKS.read_text(encoding="utf-8"))
    except Exception:
        return hist
    day = _session_date(d)
    if day is None:
        return hist
    have = {(h["date"], h["symbol"]) for h in hist}
    added = 0
    for p in d.get("picks", []):
        sym = (p.get("nse_symbols") or [str(p["symbol"]).split(",")[0].strip()])[0]
        if (day.isoformat(), sym) not in have:
            hist.append({"date": day.isoformat(), "symbol": sym, "name": p.get("name", ""),
                         "sector": p.get("sector", ""), "bias": p.get("bias", "")})
            have.add((day.isoformat(), sym))
            added += 1
    if added:
        HISTORY.write_text(json.dumps(hist, indent=1), encoding="utf-8")
    print(f"pick_history.json: {len(hist)} picks ({added} added from picks.json, session {day})")
    return hist


def load_daily(symbols: list[str]) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    raw = yf.download([f"{s}.NS" for s in symbols], period="1y", interval="1d", group_by="ticker",
                      auto_adjust=False, progress=False, threads=True)
    out = {}
    for s in symbols:
        try:
            df = raw[f"{s}.NS"] if isinstance(raw.columns, pd.MultiIndex) else raw
            df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna(
                subset=["open", "high", "low", "close"])
            df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
            if not df.empty:
                out[s] = df.astype(float)
        except Exception:
            continue
    return out


def load_intraday(symbols: list[str]) -> dict[str, pd.DataFrame]:
    try:
        import intraday
        return intraday.load_yahoo_intraday(symbols, 5, days=30)
    except Exception as e:
        print(f"5-minute candles unavailable ({e}); using daily candles only")
        return {}


def build(hist: list[dict], now: dt.datetime) -> dict[str, pd.DataFrame]:
    today = now.date()
    done_today = now.time() >= dt.time(15, 35)
    recs = [h for h in hist if h["date"] < today.isoformat() or (h["date"] == today.isoformat() and done_today)]
    syms = sorted({h["symbol"] for h in recs})
    daily = load_daily(syms)
    recent = sorted({h["symbol"] for h in recs if h["date"] >= (today - dt.timedelta(days=28)).isoformat()})
    intra = load_intraday(recent) if recent else {}
    rows = []
    for h in sorted(recs, key=lambda r: (r["date"], r["symbol"])):
        s, day = h["symbol"], dt.date.fromisoformat(h["date"])
        d = daily.get(s)
        row = {"Date": day, "Symbol": s, "Name": h.get("name", ""), "Sector": h.get("sector", ""),
               "Bias": h.get("bias", "")}
        bar = d[d.index.date == day] if d is not None else None
        if bar is None or bar.empty:
            row["Note"] = "No price data for this day (holiday, symbol change or Yahoo gap)"
            rows.append(row)
            continue
        b = bar.iloc[0]
        prior = d[d.index.date < day]
        pc = float(prior["close"].iloc[-1]) if not prior.empty else None
        dirn = edge.direction_of(h.get("bias", ""))
        chg = (b["close"] / pc - 1) * 100 if pc else None
        row.update({"Prev close": pc, "Open": b["open"], "High": b["high"], "Low": b["low"], "Close": b["close"],
                    "Change %": chg, "Open to close %": (b["close"] / b["open"] - 1) * 100,
                    "Range %": (b["high"] / b["low"] - 1) * 100})
        if dirn and chg is not None:
            row["Move in bias direction %"] = dirn * chg
            row["Right way?"] = "Yes" if dirn * chg > 0 else "No"
        else:
            row["Move in bias direction %"] = None
            row["Right way?"] = "Either side"
        ev = edge.evaluate({**h, "date": day.isoformat()}, d, intra.get(s))
        if ev:
            row.update({"ATR": ev["atr"], "ATR plan %": ev.get("raw_ret"), "ATR plan exit": ev.get("raw_exit"),
                        "30-min confirmation": ev.get("confirm"), "Confirmed plan %": ev.get("conf_ret"),
                        "Confirmed plan exit": ev.get("conf_exit")})
        rows.append(row)
    det = pd.DataFrame(rows)
    import lot_pnl
    import pairs_confirm
    try:
        sig = pairs_confirm.signals(recs)
    except Exception as e:  # pairs are score points only: without pair data picks are still traded
        print(f"Pairs check failed ({e}); every pick is marked 'No pair data' (still traded)")
        sig = {(h["date"], h["symbol"]): {"Pairs check": "No pair data"} for h in recs}
    import option_rules
    cal = option_rules.results_calendar()
    opt = keep_options_record(lot_pnl.trades(recs, daily, intra, pairs=sig, rules=option_rules.DEFAULT, results=cal))
    prev = keep_options_record(lot_pnl.trades(recs, daily, intra, pairs=sig, rules=option_rules.PREVIOUS,
                                              results=cal), "options_trades_previous_rule.csv")
    print(f"Option rules: {option_rules.DEFAULT.label()}")
    led = lot_pnl.ledger(opt, prev)
    REPORTS.mkdir(exist_ok=True)
    if not led.empty:
        led.to_csv(REPORTS / "options_pnl_ledger.csv", index=False, encoding="utf-8-sig")
    if det.empty:
        return {"Daily": det}

    def agg(g: pd.DataFrame) -> pd.Series:
        m = g["Move in bias direction %"].dropna()
        plan = g["ATR plan %"].dropna() if "ATR plan %" in g else pd.Series(dtype=float)
        conf = g["Confirmed plan %"].dropna() if "Confirmed plan %" in g else pd.Series(dtype=float)
        return pd.Series({
            "Picks": len(g), "With a direction": len(m), "Went the right way": int((m > 0).sum()),
            "Hit rate %": round((m > 0).mean() * 100, 1) if len(m) else None,
            "Avg move in bias direction %": round(m.mean(), 2) if len(m) else None,
            "Best": (g.loc[m.idxmax(), "Symbol"] + f" {m.max():+.2f}%") if len(m) else "",
            "Worst": (g.loc[m.idxmin(), "Symbol"] + f" {m.min():+.2f}%") if len(m) else "",
            "ATR plan win rate %": round((plan > 0).mean() * 100, 1) if len(plan) else None,
            "ATR plan avg %": round(plan.mean(), 2) if len(plan) else None,
            "Confirmed trades": len(conf),
            "Confirmed win rate %": round((conf > 0).mean() * 100, 1) if len(conf) else None})

    summ = det.groupby("Date").apply(agg, include_groups=False).reset_index().sort_values("Date", ascending=False)
    total = agg(det)
    total["Date"] = "All days"
    summ["Date"] = summ["Date"].map(lambda d: d.strftime("%a %d %b %Y"))
    summ = pd.concat([pd.DataFrame([total]), summ], ignore_index=True)
    summ = summ[["Date"] + [c for c in summ.columns if c != "Date"]]
    det["Bias group"] = det["Bias"].map(edge.bias_group)
    by_bias = det.groupby("Bias group").apply(agg, include_groups=False).reset_index()
    by_sec = det.groupby("Sector").apply(agg, include_groups=False).reset_index().sort_values(
        "Hit rate %", ascending=False)
    det = det.drop(columns=["Bias group"]).sort_values(["Date", "Move in bias direction %"], ascending=[False, False])
    return {"Summary": summ, "P&L ledger": led, "ATM options 2 lots": opt, "Daily": det, "By bias": by_bias,
            "By sector": by_sec}


def keep_options_record(new: pd.DataFrame, name: str = "options_trades.csv") -> pd.DataFrame:
    """Append new option trades to reports/options_trades.csv. Rows already in the file are kept as they are
    (they were worked out with the 5-minute candles of their day, which Yahoo drops after about a month)."""
    path = REPORTS / name
    old = pd.read_csv(path, encoding="utf-8-sig") if path.exists() else pd.DataFrame()
    if not old.empty:
        old["Date"] = pd.to_datetime(old["Date"]).dt.date
        if "Expiry" in old:
            old["Expiry"] = pd.to_datetime(old["Expiry"]).dt.date
        have = set(zip(old["Date"], old["Symbol"]))
        if not new.empty:
            new = new[[(d, s) not in have for d, s in zip(new["Date"], new["Symbol"])]]
        allr = pd.concat([old, new], ignore_index=True) if not new.empty else old
    else:
        allr = new
    if allr.empty:
        return allr
    allr = allr.sort_values(["Date", "Symbol"], ascending=[False, True]).reset_index(drop=True)
    REPORTS.mkdir(exist_ok=True)
    allr.to_csv(path, index=False, encoding="utf-8-sig")
    return allr


def write(sheets: dict[str, pd.DataFrame], now: dt.datetime) -> Path:
    try:
        import openpyxl  # noqa: F401
        from openpyxl.styles import Font, PatternFill
        from openpyxl.utils import get_column_letter
    except ImportError:
        for name, df in sheets.items():
            p = HERE / f"Pick_of_the_Day_Performance - {name}.csv"
            df.to_csv(p, index=False)
        print("openpyxl is not installed (pip install openpyxl); wrote CSV files instead")
        return HERE
    green, red = PatternFill("solid", fgColor="D9F2E1"), PatternFill("solid", fgColor="F8D7D5")
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df = df.copy()
            for c in df.columns:
                if df[c].dtype.kind == "f":
                    df[c] = df[c].round(2)
            df.to_excel(xw, sheet_name=name, index=False, startrow=1)
            ws = xw.sheets[name]
            ws["A1"] = (f"Pick of the Day performance · updated {now:%d %b %Y %H:%M} IST · Yahoo Finance prices · "
                        "educational only, not advice")
            ws["A1"].font = Font(italic=True, color="666666")
            for cell in ws[2]:
                cell.font = Font(bold=True)
            ws.freeze_panes = "B3" if name == "Daily" else "A3"
            for i, col in enumerate(df.columns, 1):
                width = max([len(str(col))] + [len(str(v)) for v in df[col].head(200)]) + 2
                ws.column_dimensions[get_column_letter(i)].width = min(width, 45)
            key = {"Daily": ("Right way?", "Yes", "No"), "ATM options 2 lots": ("Result", "Profit", "Loss")}.get(name)
            if key and key[0] in df.columns:
                j = list(df.columns).index(key[0]) + 1
                for r in range(3, len(df) + 3):
                    v = ws.cell(r, j).value
                    fill = green if v == key[1] else red if v == key[2] else None
                    if fill:
                        for c in range(1, len(df.columns) + 1):
                            ws.cell(r, c).fill = fill
    return OUT_XLSX


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    now = dt.datetime.now(IST).replace(tzinfo=None)
    hist = update_history()
    sheets = build(hist, now)
    if sheets["Daily"].empty:
        print("No finished sessions to report yet.")
        return
    try:
        p = write(sheets, now)
    except PermissionError:  # the workbook is open in Excel: save a second copy instead of failing
        global OUT_XLSX
        OUT_XLSX = HERE / "Pick_of_the_Day_Performance (latest - close the open copy).xlsx"
        p = write(sheets, now)
    s = sheets["Summary"].iloc[0]
    print(f"Wrote {p} · {int(s['Picks'])} picks · hit rate {s['Hit rate %']}% · "
          f"ATR plan win rate {s['ATR plan win rate %']}%")
    led = sheets.get("P&L ledger")
    if led is not None and not led.empty:
        a = led.iloc[0]
        print(f"ATM options, 2 lots ({a['Date']}): {int(a['Trades'])} trades · win rate {a['Win rate %']}% · "
              f"net P&L ₹{a['Net P&L ₹']:,.0f} · return on premium {a['Return on premium %']}%")


if __name__ == "__main__":
    main()
