"""Daily performance report for the Pick of the Day research picks.

Run after the NSE close (the Windows task "PickOfTheDay Performance" does it at 16:15 IST, Mon-Fri):

    .venv\\Scripts\\python.exe pick_performance.py

It keeps a log of every session's picks (reports/picks_log.csv, seeded from pick_history.json and topped up
from picks.json each run, so a day is kept even after picks.json moves on), fetches daily prices from Yahoo
Finance and writes:

    reports/Pick_Performance.html          latest session + every session so far (open in any browser)
    reports/pick_performance_history.csv   one row per pick per session

Per pick: previous close, open, high, low, close, opening gap, day change, open-to-close move and the
"move with bias" (day change in the direction of the bias; Either-side picks are not scored). When the
dashboard's scorecard (scorecard.json) has the same pick, its stop/target replay is shown too.
Educational record only. Places no orders.
"""

from __future__ import annotations

import datetime as dt
import html
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "reports"
LOG = OUT / "picks_log.csv"
CSV = OUT / "pick_performance_history.csv"
HTML = OUT / "Pick_Performance.html"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
CLOSE_DONE = dt.time(15, 35)
HIT_FLAT = 0.0     # a move with bias above this counts as a hit


def _dir(bias: str) -> int:
    b = (bias or "").lower()
    return 1 if b.startswith("up") else -1 if b.startswith("down") else 0


def update_log() -> pd.DataFrame:
    cols = ["date", "symbol", "name", "sector", "bias"]
    rows = []
    if LOG.exists():
        rows += pd.read_csv(LOG, dtype=str).to_dict("records")
    hist = HERE / "pick_history.json"
    if hist.exists():
        rows += json.loads(hist.read_text(encoding="utf-8"))
    pj = json.loads((HERE / "picks.json").read_text(encoding="utf-8"))
    try:
        sess = dt.datetime.strptime(pj["session"].strip(), "%A %d %b %Y").date().isoformat()
    except Exception:
        sess = None
    if sess:
        for p in pj.get("picks", []):
            sym = (p.get("nse_symbols") or [p["symbol"]])[0]
            rows.append({"date": sess, "symbol": sym, "name": p.get("name", sym),
                         "sector": p.get("sector", ""), "bias": p.get("bias", "")})
    df = pd.DataFrame(rows, columns=cols).dropna(subset=["date", "symbol"])
    # picks.json is the latest word for its session: keep the last entry per date+symbol
    df = df.drop_duplicates(["date", "symbol"], keep="last").sort_values(["date", "symbol"])
    OUT.mkdir(exist_ok=True)
    df.to_csv(LOG, index=False)
    return df


def prices(symbols: list[str], start: dt.date) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    tick = [f"{s}.NS" for s in symbols]
    raw = yf.download(tick, start=(start - dt.timedelta(days=10)).isoformat(), interval="1d",
                      group_by="ticker", auto_adjust=False, progress=False, threads=True)
    out = {}
    for s, t in zip(symbols, tick):
        try:
            sub = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
            sub = sub[["Open", "High", "Low", "Close"]].dropna()
            sub.index = pd.to_datetime(sub.index).tz_localize(None).normalize()
            if not sub.empty:
                out[s] = sub
        except Exception:
            continue
    return out


def evaluate(log: pd.DataFrame, px: dict[str, pd.DataFrame], now: dt.datetime) -> pd.DataFrame:
    sc = {}
    scf = HERE / "scorecard.json"
    if scf.exists():
        for r in json.loads(scf.read_text(encoding="utf-8")).get("records", []):
            sc[(r.get("date"), r.get("symbol"))] = r
    rows = []
    for r in log.to_dict("records"):
        d = pd.Timestamp(r["date"])
        day = d.date()
        p = px.get(r["symbol"])
        row = {**r, "prev_close": None, "open": None, "high": None, "low": None, "close": None,
               "gap_pct": None, "chg_pct": None, "oc_pct": None, "with_bias_pct": None, "result": "", "status": ""}
        if p is None or d not in p.index:
            row["status"] = "No data yet" if day >= now.date() else "No data"
        else:
            i = p.index.get_loc(d)
            b = p.iloc[i]
            pc = float(p["Close"].iloc[i - 1]) if i > 0 else None
            row.update(open=float(b["Open"]), high=float(b["High"]), low=float(b["Low"]), close=float(b["Close"]),
                       prev_close=pc)
            if pc:
                row["gap_pct"] = (b["Open"] / pc - 1) * 100
                row["chg_pct"] = (b["Close"] / pc - 1) * 100
            row["oc_pct"] = (b["Close"] / b["Open"] - 1) * 100
            k = _dir(r["bias"])
            if k and row["chg_pct"] is not None:
                row["with_bias_pct"] = k * row["chg_pct"]
                row["result"] = "Hit" if row["with_bias_pct"] > HIT_FLAT else "Miss"
            else:
                row["result"] = "Not scored"
            final = day < now.date() or now.time() >= CLOSE_DONE
            row["status"] = "Final" if final else "Intraday (provisional)"
        s = sc.get((r["date"], r["symbol"]))
        row["plan_ret_pct"] = s.get("raw_ret") if s else None
        row["plan_exit"] = s.get("raw_exit", "") if s else ""
        row["confirm"] = s.get("confirm", "") if s else ""
        row["conf_ret_pct"] = s.get("conf_ret") if s else None
        rows.append(row)
    df = pd.DataFrame(rows)
    num = ["prev_close", "open", "high", "low", "close", "gap_pct", "chg_pct", "oc_pct", "with_bias_pct",
           "plan_ret_pct", "conf_ret_pct"]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce").round(2)
    return df


# ---------------- HTML ----------------

def _f(v, pct=False, sign=False):
    if v is None or pd.isna(v):
        return "–"
    s = f"{v:+,.2f}" if sign else f"{v:,.2f}"
    return s + ("%" if pct else "")


def _cls(v):
    if v is None or pd.isna(v):
        return ""
    return "pos" if v > 0 else "neg" if v < 0 else ""


def _summary(g: pd.DataFrame) -> dict:
    sc = g[g["result"].isin(["Hit", "Miss"])]
    hits = int((sc["result"] == "Hit").sum())
    return {"n": len(g), "scored": len(sc), "hits": hits,
            "rate": hits / len(sc) * 100 if len(sc) else None,
            "avg": sc["with_bias_pct"].mean() if len(sc) else None,
            "plan": g["plan_ret_pct"].dropna().mean() if g["plan_ret_pct"].notna().any() else None}


def _day_table(g: pd.DataFrame) -> str:
    head = ("<tr><th>Stock</th><th>Sector</th><th>Bias</th><th>Prev close</th><th>Open</th><th>High</th>"
            "<th>Low</th><th>Close</th><th>Gap</th><th>Day chg</th><th>Open→close</th><th>Move with bias</th>"
            "<th>Result</th><th>Plan replay</th><th>Status</th></tr>")
    body = []
    order = {"Hit": 0, "Miss": 1, "Not scored": 2, "": 3}
    g = g.assign(_o=g["result"].map(order).fillna(3)).sort_values(["_o", "with_bias_pct"], ascending=[True, False])
    for r in g.to_dict("records"):
        res = r["result"]
        badge = f'<span class="b {res.lower().replace(" ", "")}">{html.escape(res or "–")}</span>'
        plan = "–"
        if r["plan_exit"]:
            plan = f'<span class="{_cls(r["plan_ret_pct"])}">{_f(r["plan_ret_pct"], True, True)}</span> ' \
                   f'<small>{html.escape(str(r["plan_exit"]))}</small>'
        body.append(
            f'<tr><td><b>{html.escape(r["symbol"])}</b><br><small>{html.escape(str(r["name"]))}</small></td>'
            f'<td>{html.escape(str(r["sector"]))}</td><td>{html.escape(str(r["bias"]))}</td>'
            f'<td class="n">{_f(r["prev_close"])}</td><td class="n">{_f(r["open"])}</td>'
            f'<td class="n">{_f(r["high"])}</td><td class="n">{_f(r["low"])}</td><td class="n">{_f(r["close"])}</td>'
            f'<td class="n {_cls(r["gap_pct"])}">{_f(r["gap_pct"], True, True)}</td>'
            f'<td class="n {_cls(r["chg_pct"])}">{_f(r["chg_pct"], True, True)}</td>'
            f'<td class="n {_cls(r["oc_pct"])}">{_f(r["oc_pct"], True, True)}</td>'
            f'<td class="n {_cls(r["with_bias_pct"])}"><b>{_f(r["with_bias_pct"], True, True)}</b></td>'
            f'<td>{badge}</td><td>{plan}</td><td><small>{html.escape(r["status"])}</small></td></tr>')
    return f"<table>{head}{''.join(body)}</table>"


def write_html(df: pd.DataFrame, now: dt.datetime) -> None:
    dates = sorted(df["date"].unique(), reverse=True)
    have = [d for d in dates if (df[df["date"] == d]["close"].notna()).any()]
    latest = have[0] if have else (dates[0] if dates else None)
    parts = []
    if latest:
        g = df[df["date"] == latest]
        s = _summary(g)
        best = g.dropna(subset=["with_bias_pct"]).sort_values("with_bias_pct")
        tiles = [("Picks", s["n"]), ("Hit rate", f'{s["hits"]}/{s["scored"]}' + (f' ({s["rate"]:.0f}%)' if s["rate"] is not None else "")),
                 ("Avg move with bias", _f(s["avg"], True, True)),
                 ("Best", f'{best.iloc[-1]["symbol"]} {_f(best.iloc[-1]["with_bias_pct"], True, True)}' if len(best) else "–"),
                 ("Worst", f'{best.iloc[0]["symbol"]} {_f(best.iloc[0]["with_bias_pct"], True, True)}' if len(best) else "–")]
        day_name = pd.Timestamp(latest).strftime("%A %d %b %Y")
        parts.append(f'<h2>Latest session: {day_name}</h2><div class="tiles">' +
                     "".join(f'<div class="tile"><div class="k">{k}</div><div class="v">{v}</div></div>' for k, v in tiles)
                     + "</div>" + _day_table(g))
    # all sessions summary
    allsc = _summary(df[df["close"].notna()])
    rows = []
    for d in dates:
        g = df[df["date"] == d]
        s = _summary(g)
        rows.append(f'<tr><td>{pd.Timestamp(d):%a %d %b %Y}</td><td class="n">{s["n"]}</td>'
                    f'<td class="n">{s["hits"]}/{s["scored"]}</td><td class="n">{_f(s["rate"], True) if s["rate"] is not None else "–"}</td>'
                    f'<td class="n {_cls(s["avg"])}">{_f(s["avg"], True, True)}</td>'
                    f'<td class="n {_cls(s["plan"])}">{_f(s["plan"], True, True)}</td></tr>')
    parts.append(
        f'<h2>All sessions</h2><p>Overall: <b>{allsc["hits"]}/{allsc["scored"]}</b> directional picks moved the '
        f'right way ({_f(allsc["rate"], True) if allsc["rate"] is not None else "–"}), average move with bias '
        f'<b class="{_cls(allsc["avg"])}">{_f(allsc["avg"], True, True)}</b>.</p>'
        '<table><tr><th>Session</th><th>Picks</th><th>Hits</th><th>Hit rate</th><th>Avg move with bias</th>'
        '<th>Avg plan replay</th></tr>' + "".join(rows) + "</table>")
    led_path = OUT / "options_pnl_ledger.csv"
    if led_path.exists():
        led = pd.read_csv(led_path, encoding="utf-8-sig")
        if not led.empty:
            show = ["Date", "Trades", "Profitable", "Win rate %", "Premium paid ₹", "Costs ₹", "Net P&L ₹",
                    "Return on premium %", "Cumulative net P&L ₹"]
            show = [c for c in show if c in led.columns]
            body = []
            for r in led.to_dict("records"):
                cells = []
                for c in show:
                    v = r[c]
                    if c == "Date":
                        cells.append(f"<td>{'<b>All days</b>' if v == 'All days' else html.escape(str(v))}</td>")
                    elif isinstance(v, (int, float)) and not pd.isna(v):
                        txt = f"{v:,.1f}%" if c.endswith("%") else f"{v:,.0f}"
                        cl = _cls(v) if c in ("Net P&L ₹", "Cumulative net P&L ₹", "Return on premium %") else ""
                        cells.append(f'<td class="n {cl}">{txt}</td>')
                    else:
                        cells.append('<td class="n">–</td>')
                body.append("<tr>" + "".join(cells) + "</tr>")
            parts.append("<h2>ATM options, 2 lots: P&amp;L</h2><p><small>Buy 2 lots of the ATM CE (Upside) or PE "
                         "(Downside); lot 1 sold at Target 1 / Stop loss 1, lot 2 at Target 2 / Stop loss 2 (moves "
                         "to entry after T1). Premiums are Black-Scholes estimates. Trade-by-trade detail: "
                         "Pick_of_the_Day_Performance.xlsx, sheet \"ATM options 2 lots\".</small></p><table><tr>"
                         + "".join(f"<th>{html.escape(c)}</th>" for c in show) + "</tr>" + "".join(body) + "</table>")
    for d in dates[1:] if latest == dates[0] else dates:
        if d == latest:
            continue
        parts.append(f'<details><summary>{pd.Timestamp(d):%A %d %b %Y}</summary>'
                     f'{_day_table(df[df["date"] == d])}</details>')
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pick of the Day: performance</title><style>
body{{font:14px/1.45 system-ui,Segoe UI,sans-serif;margin:24px auto;max-width:1300px;padding:0 16px;color:#1f2937;background:#f8fafc}}
h1{{margin:0 0 4px}} h2{{margin:28px 0 10px;font-size:18px}} small{{color:#6b7280}}
table{{border-collapse:collapse;width:100%;background:#fff;border:1px solid #e5e7eb;margin:6px 0 10px}}
th,td{{padding:6px 8px;border-bottom:1px solid #eef0f3;text-align:left;vertical-align:top}}
th{{background:#f1f5f9;font-weight:600;font-size:12px;color:#475569}} td.n{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}
.pos{{color:#15803d}} .neg{{color:#b91c1c}}
.tiles{{display:flex;gap:10px;flex-wrap:wrap}} .tile{{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:10px 14px;min-width:150px}}
.tile .k{{font-size:12px;color:#6b7280}} .tile .v{{font-size:20px;font-weight:600}}
.b{{padding:2px 8px;border-radius:10px;font-size:12px;font-weight:600}} .hit{{background:#dcfce7;color:#166534}}
.miss{{background:#fee2e2;color:#991b1b}} .notscored{{background:#e5e7eb;color:#374151}}
details{{background:#fff;border:1px solid #e5e7eb;border-radius:6px;padding:6px 10px;margin:6px 0}} summary{{cursor:pointer;font-weight:600}}
.note{{color:#6b7280;font-size:12px;margin-top:24px}}
</style></head><body>
<h1>Pick of the Day: daily performance</h1>
<small>Updated {now:%a %d %b %Y %H:%M} IST · prices: Yahoo Finance daily bars · picks: picks.json / pick_history.json</small>
{''.join(parts)}
<p class="note"><b>Move with bias</b> = the day's change from the previous close, in the direction of the pick's bias
(up for Upside, down for Downside). <b>Hit</b> = it moved the right way. Either-side picks are not scored.
<b>Plan replay</b> = the dashboard scorecard's stop/target replay (entry at the open, net of 0.1% costs) when it
has recorded that pick. Research and education only: not financial advice.</p>
</body></html>"""
    HTML.write_text(doc, encoding="utf-8")


def main() -> int:
    now = dt.datetime.now(IST).replace(tzinfo=None)
    log = update_log()
    if log.empty:
        print("No picks to report.")
        return 1
    start = pd.Timestamp(log["date"].min()).date()
    px = prices(sorted(log["symbol"].unique()), start)
    df = evaluate(log, px, now)
    df.to_csv(CSV, index=False)
    write_html(df, now)
    last = df[df["close"].notna()]["date"].max()
    s = _summary(df[df["date"] == last]) if isinstance(last, str) else None
    print(f"{now:%Y-%m-%d %H:%M} IST: {len(df)} pick-days, {df['date'].nunique()} sessions; latest {last}"
          + (f": {s['hits']}/{s['scored']} hits, avg {s['avg']:+.2f}%" if s and s["avg"] is not None else ""))
    print(f"Wrote {HTML}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
