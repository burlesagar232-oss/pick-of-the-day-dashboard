# Pick of the Day / Spotlight Picks dashboard (Python / Streamlit) with live data

## Run
- **Windows:** double-click `run_dashboard.bat` (first run installs packages), or run `Start-Dashboard.ps1`
  to start it in the background and open the browser. `Stop-Dashboard.ps1` stops it.
- **Mac / Linux:** `bash run.sh`
- **Manual:** `pip install -r requirements.txt` then `streamlit run app.py`

Opens at http://localhost:8501. Paste your Upstox access token in the sidebar for live prices
(or set `UPSTOX_ACCESS_TOKEN`). It stays in memory for that session only and is never written to disk.
To let others on the same network open it: `Start-Dashboard.ps1 -Lan` or `bash run.sh --lan`.
See `SETUP.txt` for step-by-step instructions.

## Views
- **Dashboard** – two tabs: *Market overview* (live highlights, events, global cues incl. US/Europe/Asia →
  Indian sectors, a **News brief** that condenses Moneycontrol and Investing.com headlines into themes with
  their likely direction for Indian stocks, the sectors and stocks affected, and the picks/F&O stocks in the
  news, then the full news lists, seasonality) and *Pick of the day* (pick cards with
  reasons, peers, value alternatives; downside picks in red; an **intraday trade plan** and chart on each
  pick; commodities; strategies).
- **F&O market** – all NSE F&O stocks and indices with lot sizes and expiries, plus an option chain.
- **Paper trading** / **F&O paper trading** – local simulations (equity; futures and options in lots).
- **Backtest** – Pick of the day (trend check + bias test), F&O backtest (futures, options, spreads,
  straddles, condors in rupees) and a custom stock backtest.

## Live data sources
| Source | What it gives | How |
|---|---|---|
| Upstox API (official) | Real-time LTP and % change for every pick, its sector peers, Nifty / Bank Nifty / PSU Bank / VIX, and MCX front-month Gold, Silver, Crude, Natural gas | Read-only calls: instrument search + v3 LTP. No orders. |
| Moneycontrol RSS | Latest headlines; up to 3 matched to each pick; counted in the spotlight score | Public RSS feeds listed in `picks.json` → `live.news_feeds` |
| InvestingPro | Whatever columns you export (fair value, upside, health score, etc.) shown on each pick and in the ranking | No public API: export a watchlist or screener CSV from InvestingPro and upload it in the sidebar. Needs a Symbol or Ticker column. |

The **Live spotlight ranking** scores picks and peers by absolute % move plus 1 point per matching
headline. It is a screening aid, not a trading signal.

## Files
- `app.py` – Streamlit UI.
- `live_data.py` – Upstox, Moneycontrol and InvestingPro loaders.
- `picks.json` – research picks, reasons, peers, peer NSE symbols, index keys, MCX names, news feeds.
- `instrument_keys.json` – created on first run to cache Upstox instrument keys.
- `fno.py`, `pages_fno.py` – F&O contracts, pricing estimates, F&O market and F&O paper trading.
- `backtest.py`, `pages_extra.py`, `paper.py` – backtests and paper-trading engine.
- `intraday.py` – minute candles, VWAP, opening range, previous-day levels, trade plan and its live status.
- `edge.py`, `pages_edge.py`, `nse_data.py` – win-rate plan, pick scorecard (`scorecard.json`, seeded from `pick_history.json`).
- `news_brief.py` – rule-based news brief (themes, impact on Indian sectors/stocks, takeaway). No AI or API key.
- `fo_mktlots.csv` – NSE F&O lot sizes (fallback when the Upstox contract file can't be downloaded).
- `us_pairs.py` - NSE to US-listed ADRs and peers for the Pairs tab (Market & news > Pairs > US-listed pairs).

## Notes
- Upstox access tokens expire daily (around 3:30 AM IST). A 401 error means you need a new one.
- If a symbol can't be resolved (shown as a warning), fix its NSE symbol in `picks.json`.
- Moneycontrol currently refuses automated RSS requests (HTTP 403). The app then shows Moneycontrol
  articles found through Google News (Markets, Stocks, Economy & RBI, Business, IPOs, Earnings); links
  open the Moneycontrol article. Edit `live.news_feeds` / `live.news_feeds_fallback` in `picks.json`.

Not financial advice. Research and education only.

## Paper trading (View → Paper trading)
Local simulation only; nothing is sent to Upstox or any broker. Order types: MARKET, LIMIT,
SL (stop-limit), SL-M (stop-market), GTT (single trigger) and OCO (target + stop-loss exit).
Orders match against live Upstox prices or prices you type in. State: `paper_trades.json`.

## Backtest (View → Backtest)
Strategies for picking F&O stocks: breakout, RSI mean reversion, volume spike, momentum ranking.
Exits by holding days, stop-loss % and target %. Each trade also gets a Black-Scholes estimate of
an ATM option's return (CE for longs, PE for shorts) using 20-day realised volatility; this is a
rough proxy, not real option prices. History comes from Upstox (token) or Yahoo Finance.

## Auto refresh
The sidebar's **Auto refresh** box re-fetches live prices (Upstox), global markets (Yahoo Finance)
and headlines (Moneycontrol, Investing.com) on a timer: Off, 30 seconds, 1, 2 or 5 minutes
(default 1 minute). Each source keeps its own cache time (prices about 1 minute, global markets
2 minutes, news 5 minutes). **Refresh now** clears those caches and fetches at once.
Backtest pages are not auto-refreshed.

## Intraday trade plan (Dashboard → Pick of the day)
Each pick card shows an opening-range breakout plan and an intraday chart (5- or 15-minute candles,
set in the sidebar under **Intraday**). A table above the cards lists every plan and its status.
- **Levels:** opening range = high and low of 09:15-09:30. Long (upside bias) enters above the range high;
  short (downside bias) below the range low; "Either side" gets both.
- **Stop:** the other side of the range or 0.5 x the 14-day ATR, whichever is tighter.
- **Targets:** half booked at 1R, then the stop on the rest moves to entry and it targets 2R. Anything open is
  closed at 15:15.
- **Status:** replays today's candles: waiting, in trade, target hit, stopped out, closed at 15:15, not triggered.
  A note flags a trigger on the wrong side of VWAP and a previous-day high/low in the way of target 1.
- **Chart:** candles, VWAP, opening range, previous day's high/low/close, stop and targets, entry and exit marks.
- **Data:** Upstox minute candles with a token, otherwise Yahoo Finance (may be delayed). When the market is
  closed it replays the last session. Rule-based screening aid, not a signal to trade.

## Win-rate plan and pick scorecard (Dashboard → Pick of the day, top of the page)
Ranks the picks by a 0-100 confidence score and keeps a record of how every pick actually did.
Code: `edge.py` (rules), `pages_edge.py` (panel), `nse_data.py` (NSE filings, deals, results dates).

- **Scorecard:** every pick is logged (`scorecard.json`) and replayed on its own session after 15:35 with
  the same stop/target rules, net of 0.1% costs. It compares four rules: every research pick entered at the
  open, only confirmed picks, top-ranked picks, and top-ranked + confirmed. Sectors and biases with 5+
  trades and under 40% wins are marked down 8 points; over 60% are marked up 4. It starts with the research
  picks of 7-16 Dec (`pick_history.json`). Today's plan keeps updating until 10:00 IST, then it is frozen,
  so the top-ranked record is what the dashboard said in the morning.
- **Exits:** stop = entry -/+ 1.0 x 14-day ATR, target = entry +/- 1.5 x ATR, anything open closed at 15:15.
  Quantity = risk per trade / stop distance, scaled by the market mood. Change all of these in *Plan settings*.
- **Confirmation:** after the first 30 (or 15) minutes: price on the right side of VWAP, the opening gap holds
  (gap up not filled, or a flat/gap-down open moving away from the open), and volume at least a normal share of
  the 20-day average. Failing VWAP = not confirmed. "Either side" picks get the side that confirms, else no trade.
- **Market mood:** India VIX (level and change), GIFT Nifty gap, FII and FII+DII cash, S&P 500 and the Nifty's
  move today. Neutral or risk-on: up to 3 picks at full size; cautious: 2 at half size, longs -6;
  risk-off: 1 at quarter size, longs -12.
- **News:** recency-weighted headline tone, NSE announcements (orders, approvals, buybacks + ; resignations,
  penalties, pledges, plant shutdowns -), block and bulk deals (net buying +), and a *priced in* check:
  2+ ATRs already moved in the pick's direction over two sessions, or a 1+ ATR opening gap, costs 10 points.
- **F&O (needs an Upstox token):** futures OI buildup (long buildup, short covering, short buildup, long
  unwinding), option-chain PCR, today's put vs call writing, and distance from max pain in expiry week.
- **Seasonality:** the stock's record in this calendar month over ~10 years, expiry-week swings, results season,
  and results or board meetings in the next two days (-8: binary event).
- **Points:** start at 50; trend +/-6, global cues and trader setups (from the live ranking), headlines, filings,
  deals, confirmation (+15 confirmed, +3 partly, -20 not), mood, F&O, seasonality, track record. Only picks with a
  side, not failing confirmation and at or above the minimum confidence (55) can be traded; the top 1-3 are.
- **Limits:** NSE's site has no official API and often refuses automated or cloud requests; the panel then works
  without filings, deals and results dates. Replays use 5-minute candles for the last month and daily candles
  before that (a daily candle that touches both stop and target counts as a stop). A screening aid, not advice.

## Trader strategies (Dashboard → Pick of the day, and Backtest → Trader strategies)
Six setups modelled on the published methods of well-known traders. **Each one is a published
interpretation coded from books and public summaries, not the trader's exact system, and not
endorsed by them.** Code: `trader_strategies.py` (rules, backtest, live scan) and `pages_traders.py` (views).

| Strategy | Timeframe | Rules in brief |
|---|---|---|
| Toby Crabel: NR7 opening range breakout | Intraday | After the narrowest day of 7 (NR7, or NR4 / inside day), buy at open + stretch or sell at open - stretch; stop on the other side; exit by the close. |
| Linda Raschke: Holy Grail | Intraday | ADX(14) > 30; first pullback to the 20 EMA; buy above that bar's high (sell below its low); stop at the pullback low; target the 20-bar swing high or 2R. |
| Linda Raschke: 80-20 reversal | Intraday | Yesterday opened in the top 20% of its range and closed in the bottom 20%; buy when today trades below yesterday's low and comes back above it (short is the mirror). |
| Mark Minervini: Trend Template + VCP | Swing | Trend Template (price above the 50/150/200 DMAs in order, 200 DMA rising, ≥30% above the 52w low, within 25% of the 52w high) plus shrinking pullbacks and drying volume; buy-stop at the pivot, stop ≤ 8%, target 3R. The relative-strength rank criterion is left out. |
| Turtle Traders: Donchian breakout | Swing | Break of the 20-day (or 55-day) high/low; stop 2N (N = 20-day ATR); exit on the opposite 10-day (or 20-day) extreme. |
| Nicolas Darvas: box breakout | Swing | After a 52-week high, a box whose top and bottom each hold for 3 days; buy-stop above the top, stop below the bottom, trailing up to each new box's bottom. |

- **Dashboard:** under the intraday trade plans, *Trader strategy setups* checks every pick against all six
  (daily candles; Holy Grail also on the intraday candles). During the session, Crabel's levels come from
  today's actual open and the 80-20 shows whether the reclaim has happened. Each table has a form that
  sends a setup to Paper trading.
- **Backtest:** run one strategy with its own settings, or *Compare all six* on the same stocks. Results are in
  % and in R (multiples of the risk from entry to stop, with a floor of 25% of ATR so a tiny stop can't inflate R).
  Daily candles can't show the order of moves inside a day: a candle that touches the stop and the entry or
  target counts as a stop; when both Crabel sides trigger in one day, the usual open-low-high-close path
  (or open-high-low-close on a down day) decides which came first. Crabel and 80-20 are intraday methods,
  so their daily backtests are approximations.
- **Paper trading:** a setup is sent as a stop-market entry at its trigger. When it fills, an OCO exit
  (the setup's target, else 2R, and its stop) is attached automatically (new `then_target` / `then_stop`
  fields in `paper.py`).
- **Data:** the same as the rest of the app: Upstox daily candles with a token, otherwise Yahoo Finance.

## Android app

The `android/` folder is a small Android app that opens the hosted dashboard full screen.
GitHub Actions (`.github/workflows/build-apk.yml`) builds it on every change to `android/`,
or on demand from **Actions > Build Android APK > Run workflow**. The newest APK is attached
to the **latest** release of this repository.

- Dashboard address: repository variable `APP_URL` (Settings > Secrets and variables > Actions > Variables).
  Change it and re-run the workflow to point the app somewhere else.
- Signing key: repository secrets `ANDROID_KEYSTORE_B64` and `ANDROID_KEYSTORE_PASSWORD`, so each new
  APK installs over the previous one. Never commit a `.jks` file.
- Upstox token: still typed into the dashboard sidebar and kept in memory for that session only.
  It is never stored in this repository, in Streamlit Cloud, or in the APK.
- Paper trades on the hosted copy are saved to the server's disk, which Streamlit Cloud resets when
  the app restarts or sleeps. Use the PC version for paper-trade history you want to keep.

## Upstox token that lasts a year

Normal Upstox access tokens expire every morning. For read-only market data (live prices, quotes, option
chains, historical candles, which is all this dashboard and paper trading use) Upstox offers an
**Analytics Token** that is valid for one year. It cannot place orders.

1. Upstox Developer portal (account.upstox.com/developer/apps): open the **Analytics** tab and generate the token.
2. Streamlit Cloud: My apps > ⋮ > Settings > Secrets, add `UPSTOX_ACCESS_TOKEN = "your-token"` and save.
3. GitHub (for the 15-minute re-score job): Settings > Secrets and variables > Actions > New repository secret,
   name `UPSTOX_ACCESS_TOKEN`.
4. On your PC: create `.streamlit/secrets.toml` with the same line (this file is git-ignored).

The saved token stays on the server and is never sent to the browser. Never commit it to this repository.
