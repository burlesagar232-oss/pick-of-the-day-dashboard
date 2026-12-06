"""Headless 15-minute re-score of the pick-of-the-day stocks.

Run by GitHub Actions (.github/workflows/live-rescore.yml) every 15 minutes in Indian market hours.
Reads picks.json, pulls the latest Moneycontrol (via Google News) and Investing.com headlines, global
cues and today's prices from Yahoo Finance, scans the six trader strategies on daily candles, and writes
live_rank.json. The dashboard shows that file, so the ranking stays current even with no one watching.

Uses Upstox prices when the UPSTOX_ACCESS_TOKEN repository secret is set, otherwise Yahoo Finance.

    python update_live.py            # writes live_rank.json next to this file
"""

from __future__ import annotations

import datetime as dt
import json
import os
import sys
from pathlib import Path

import pandas as pd

import backtest as bt
import live_data as ld
import live_rank
import trader_strategies as ts
from market_config import EXTRA_TICKERS, INTL_FEEDS, MC_FALLBACK_FEEDS, REGIONS

HERE = Path(__file__).parent
OUT = HERE / "live_rank.json"
IST = live_rank.IST


def _news(cfg: dict) -> pd.DataFrame:
    frames = []
    local, _ = ld.fetch_news(cfg.get("news_feeds", {})) if cfg.get("news_feeds") else (pd.DataFrame(), [])
    if local.empty:
        local, _ = ld.fetch_news(cfg.get("news_feeds_fallback", MC_FALLBACK_FEEDS))
        if not local.empty:
            local["title"] = local["title"].str.replace(r"\s*[-–|]\s*Moneycontrol(\.com)?\s*$", "", regex=True)
    intl, _ = ld.fetch_news(cfg.get("intl_news_feeds", INTL_FEEDS))
    for d in (local, intl):
        if not d.empty:
            frames.append(d)
    return pd.concat(frames, ignore_index=True).drop_duplicates("title") if frames else pd.DataFrame()


def _global() -> dict:
    tk = {n: t for reg in REGIONS.values() for n, t in reg["indices"].items()}
    tk.update(EXTRA_TICKERS)
    df, _ = ld.fetch_global(tk)
    return {r.ticker: r for r in df.itertuples()} if not df.empty else {}


def _prices(syms: list[str]) -> dict:
    df, _ = ld.fetch_global({s: f"{s}.NS" for s in syms})
    out = {r.ticker[:-3]: (r.last, r.chg_pct) for r in df.itertuples()} if not df.empty else {}
    token = os.environ.get("UPSTOX_ACCESS_TOKEN", "").strip()
    if token:   # exchange-direct prices when the UPSTOX_ACCESS_TOKEN repository secret is set
        try:
            up = ld.Upstox(token)
            keys = {s: k for s in syms if (k := up.equity_key(s))}
            q = up.ltp(list(keys.values()))
            for s, k in keys.items():
                if k in q and q[k]["last_price"] is not None:
                    out[s] = (q[k]["last_price"], q[k]["chg_pct"])
        except Exception as e:
            print(f"Upstox prices unavailable, using Yahoo: {e}")
    return out


def _setups(syms: list[str], today: dt.date) -> list[dict]:
    rows = []
    for s in syms:
        try:
            daily = bt.load_yahoo(s, today - dt.timedelta(days=420), today)
        except Exception:
            continue
        if daily is None or len(daily) < 60:
            continue
        if pd.to_datetime(daily.index[-1]).date() == today:   # judge setups on completed bars
            daily = daily.iloc[:-1]
        for k in ts.STRATEGIES:
            try:
                r = ts.latest_setup(daily, k)
            except Exception:
                continue
            if r.get("Status") != "No setup":
                rows.append({"Pick": s, "Strategy": r.get("Strategy"), "Status": r.get("Status"),
                             "Side": r.get("Side"), "Trigger": r.get("Trigger"), "Stop": r.get("Stop"),
                             "Target": r.get("Target")})
    return rows


def main() -> int:
    data = json.loads((HERE / "picks.json").read_text())
    picks = data["picks"]
    now = dt.datetime.now(IST)
    pick_syms = [(p.get("nse_symbols") or [p["symbol"]])[0] for p in picks]
    all_syms = sorted(set(pick_syms) | {s for p in picks for s in p.get("peer_symbols", [])})

    news = _news(data.get("live", {}))
    gl_map = _global()
    prices = _prices(all_syms)
    setups = _setups(sorted(set(pick_syms)), now.date())
    df = live_rank.rank(picks, news, REGIONS, gl_map, prices, setups, now)

    out = {"as_of": now.isoformat(timespec="seconds"), "slot": live_rank.slot(now),
           "sources": {"headlines": int(len(news)), "global_tickers": len(gl_map), "prices": len(prices),
                       "setups": len(setups)},
           "rows": json.loads(df.to_json(orient="records")), "setups": setups}
    OUT.write_text(json.dumps(out, indent=1, default=str))
    top = df[df["Pick"] == "★"].head(3)
    print(f"{out['slot']} IST · {len(news)} headlines · {len(prices)} prices · {len(setups)} setups")
    print(top[["Rank", "Stock", "Live bias", "Score", "Drivers"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
