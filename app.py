"""Spotlight Picks dashboard (Streamlit) with live data.

Run:  pip install -r requirements.txt
      export UPSTOX_ACCESS_TOKEN="..."      # optional; or paste it in the sidebar
      streamlit run app.py

Live sources (see live_data.py):
- Upstox API: real-time prices for picks, peers, indices and MCX futures (read-only).
- Moneycontrol RSS: latest headlines, matched to each pick.
- Investing.com RSS: international headlines, matched to US / Europe / Asia and to each pick.
- InvestingPro: upload a CSV export in the sidebar; it is joined by symbol.

Without a token the app shows the research snapshot in picks.json.
Not financial advice. Research and education only.
"""

import datetime as dt
import json
import os
import re
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import live_data as ld
import picks_sync
import fno
import intraday
import news_brief
import pages_extra
import pages_fno
import pages_traders
import live_rank
import sector_movers
import pairs
import pages_edge
import best_picks
import big_movers
import pick_changes
import prob
import rupees

DATA_FILE = Path(__file__).with_name("picks.json")

st.set_page_config(page_title="Spotlight Picks", page_icon="📈", layout="wide")


@st.cache_data(ttl=300, show_spinner=False)
def sync_picks(path: str) -> str:
    """Every 5 minutes: fetch the newest picks.json from GitHub if it is newer (picks_sync.py)."""
    return picks_sync.refresh(path)


@st.cache_data
def _read_picks(path: str, mtime: float) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_data(path: str) -> dict:
    # Keyed on the file's modified time, so a new picks.json shows without a restart.
    st.session_state["picks_sync_status"] = sync_picks(path)
    return _read_picks(path, os.path.getmtime(path))


@st.cache_data(ttl=55, show_spinner=False)
def get_live(token: str, picks_json: str, live_json: str):
    return ld.live_board(token, json.loads(picks_json), json.loads(live_json))


@st.cache_data(ttl=120, show_spinner=False)
def get_global(tickers_json: str):
    return ld.fetch_global(json.loads(tickers_json))


@st.cache_data(ttl=55, show_spinner=False)
def get_indices(tickers_json: str):
    """Indian indices and key macro prices from Yahoo Finance, used when Upstox is not available.
    Short cache so they refresh with the auto-refresh timer."""
    df, errors = ld.fetch_global(json.loads(tickers_json))
    return df, errors, dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30)))


@st.cache_data(ttl=300, show_spinner=False)
def get_news(feeds_json: str):
    return ld.fetch_news(json.loads(feeds_json))


@st.cache_data(ttl=55, show_spinner=False)
def get_intraday(token: str, symbols_json: str, minutes: int):
    """Minute candles for each pick: Upstox when a token is set, Yahoo Finance for the rest."""
    syms = json.loads(symbols_json)
    out, src, errs = {}, {}, []
    if token:
        try:
            up = ld.Upstox(token)
            for sym in syms:
                try:
                    key = up.equity_key(sym)
                    df = intraday.load_upstox_intraday(token, key, minutes) if key else pd.DataFrame()
                    if not df.empty:
                        out[sym], src[sym] = df, "Upstox"
                except Exception as e:
                    errs.append(f"Upstox intraday {sym}: {e}")
        except Exception as e:
            errs.append(f"Upstox intraday: {e}")
    missing = [s for s in syms if s not in out]
    if missing:
        try:
            for sym, df in intraday.load_yahoo_intraday(missing, minutes).items():
                out[sym], src[sym] = df, "Yahoo Finance (may be delayed)"
        except Exception as e:
            errs.append(f"Yahoo intraday: {e}")
    return out, src, errs


def _pick_keywords(picks: list[dict]) -> dict[str, list[str]]:
    """{NSE symbol: keywords} for the news brief. A combined pick ("APLAPOLLO, TATASTEEL" /
    "APL Apollo Tubes / Tata Steel") is split so each company gets its own name as keywords."""
    out = {}
    for p in picks:
        syms = [s.strip() for s in str(p.get("symbol", "")).split(",") if s.strip()]
        if len(syms) == 1:
            out[syms[0]] = p.get("keywords", [])
            continue
        names = [n.strip() for n in str(p.get("name", "")).split("/")]
        for i, s in enumerate(syms):
            n = names[i] if i < len(names) and len(names) == len(syms) else ""
            out[s] = [k for k in {n, " ".join(n.split()[:2])} if len(k) >= 4]
    return out


@st.cache_data(ttl=300, show_spinner="Building the news brief...")
def get_brief(local: pd.DataFrame, glob: pd.DataFrame, pick_kw_json: str):
    try:
        cons, _ = pages_fno._contracts()
        unds = fno.underlyings(cons) if not cons.empty else None
    except Exception:
        unds = None
    return news_brief.build_brief(local, glob, unds, json.loads(pick_kw_json))


def fmt_inr(v, d=2):
    if v is None:
        return "n/a"
    # Indian digit grouping (12,34,567.89)
    neg = v < 0
    s = f"{abs(v):.{d}f}"
    whole, _, frac = s.partition(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        whole = ",".join(groups + [tail])
    return ("-" if neg else "") + whole + ("." + frac if frac else "")


def fmt_pct(v):
    if v is None:
        return ""
    return f"{'+' if v > 0 else ''}{v:.2f}%"


def ld_fmt(v):
    return fmt_inr(v) if v is not None and not pd.isna(v) else "n/a"


BIAS_COLOR = {"Either side": "orange", "Upside bias": "green", "Downside risk": "red", "Downside bias": "red",
              "Seasonal watch": "blue"}


def is_downside(bias: str) -> bool:
    return "downside" in (bias or "").lower()


from market_config import REGIONS, EXTRA_TICKERS, MC_FALLBACK_FEEDS, INTL_FEEDS, REGION_NEWS_KW  # noqa: E402

def cue(chg):
    """Label for a % move: Positive above +0.3%, Negative below -0.3%, else Neutral."""
    if chg is None or pd.isna(chg):
        return "No data", "gray"
    if chg > 0.3:
        return "Positive", "green"
    if chg < -0.3:
        return "Negative", "red"
    return "Neutral", "orange"

data = load_data(str(DATA_FILE))
macro = {m["key"]: m for m in data["macro"]}

# ---------- Sidebar ----------
# The four tabs of the app, at the top of the main area so they are one tap away on phones.
VIEWS = {"Market & news": ":material/public:", "Pick of the day": ":material/star:",
         "Big movers": ":material/bolt:", "Pick changes": ":material/swap_horiz:", "Paper trading": ":material/account_balance_wallet:",
         "Backtest": ":material/history:"}
view = st.segmented_control("View", list(VIEWS), default="Market & news", key="view_tab",
                            format_func=lambda v: f"{VIEWS[v]} {v}", label_visibility="collapsed") or "Market & news"
st.sidebar.header("Filters")
biases = sorted({p["bias"] for p in data["picks"]})
pick_bias = st.sidebar.multiselect("Bias", biases, default=biases)
sectors = sorted({p["sector"] for p in data["picks"]})
pick_sector = st.sidebar.multiselect("Sector", sectors, default=sectors)
st.sidebar.header("Live data")
def _saved_token() -> str:
    """Long-lived token kept on the server: Streamlit Cloud secret or environment variable. Never sent to the page."""
    try:
        v = st.secrets.get("UPSTOX_ACCESS_TOKEN", "")
    except Exception:
        v = ""
    return (v or os.environ.get("UPSTOX_ACCESS_TOKEN", "")).strip()


_saved = _saved_token()
_typed = st.sidebar.text_input(
    "Upstox access token", value="", type="password",
    placeholder="Using your saved token" if _saved else "Paste today's token",
    help=("A saved token (Upstox Analytics Token, valid 1 year) is in use. Paste another here to override it "
          "for this session." if _saved else
          "Read-only use. Kept in memory for this session only. For a token that lasts a year, save an Upstox "
          "Analytics Token as the UPSTOX_ACCESS_TOKEN secret (see README)."))
token = _typed.strip() or _saved
if _saved and not _typed:
    st.sidebar.caption(":material/key: Saved Upstox token in use")
use_news = st.sidebar.checkbox("Moneycontrol headlines", value=True)
use_intl = st.sidebar.checkbox("Investing.com international news", value=True)
use_global = st.sidebar.checkbox("Live global markets and ADRs (Yahoo Finance)", value=True)
ip_file = st.sidebar.file_uploader("InvestingPro CSV export", type=["csv"],
                                   help="Export a watchlist or screener from InvestingPro; needs a Symbol/Ticker column.")
st.sidebar.header("Intraday")
ic_minutes = st.sidebar.selectbox("Candle size", [5, 15], index=0, format_func=lambda m: f"{m} minutes",
                                  help="Used by the intraday chart and trade plan on each pick card.")
ic_open = st.sidebar.toggle("Open intraday charts", value=False,
                            help="Expand the chart on every pick card. You can still open each one by hand.")
st.sidebar.caption(f"Data file: {DATA_FILE.name}\nResearch snapshot as of {data['as_of']}")
st.sidebar.caption(st.session_state.get("picks_sync_status", ""))

# ---------- Auto refresh ----------
# Reruns the page on a timer so prices, global markets and headlines are re-fetched from their
# sources. Each source keeps its own cache time (Upstox ~1 min, Yahoo 2 min, news 5 min), so a
# refresh never calls a source more often than that. "Refresh now" clears those caches.
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
AR_OPTIONS = {"Off": 0, "30 seconds": 30, "1 minute": 60, "2 minutes": 120, "5 minutes": 300, "15 minutes": 900}
st.sidebar.header("Auto refresh")
ar_label = st.sidebar.selectbox("Refresh every", list(AR_OPTIONS), index=2, key="ar_every",
                                help="Re-fetches live prices, global markets and news on this timer. "
                                     "Backtest pages are not refreshed.")
ar_secs = AR_OPTIONS[ar_label]
if st.sidebar.button("Refresh now", icon=":material/refresh:"):
    for fn in (get_live, get_global, get_indices, get_news, get_brief, get_intraday, sector_movers.upstox_ltp,
               pages_edge._mood_quotes, pages_edge._fno_signals, pages_edge._nse):
        fn.clear()
    for fn in getattr(pages_fno, "LIVE_CACHES", []):
        fn.clear()
st.session_state["_ar_last_run"] = dt.datetime.now(IST)
_last = st.session_state["_ar_last_run"]
_ar_note = (" · auto refresh off" if not ar_secs else
            " · paused on Backtest" if view == "Backtest" else
            " · this view refreshes itself every minute in market hours" if view in ("Big movers", "Pick changes") else
            " · Paper trading uses its own live P&L timer" if view == "Paper trading" else f" · next in about {ar_label}")
st.sidebar.caption(f"Updated {_last:%H:%M:%S} IST{_ar_note}")

if ar_secs and view not in ("Backtest", "Paper trading", "Big movers", "Pick changes"):
    @st.fragment(run_every=ar_secs)
    def _auto_refresh():
        # The fragment ticks every ar_secs; rerun the whole app only when the last full run is
        # that old, so the first tick right after a full run does nothing.
        age = (dt.datetime.now(IST) - st.session_state.get("_ar_last_run", _last)).total_seconds()
        if age >= ar_secs * 0.9:
            st.rerun(scope="app")

    with st.sidebar:
        _auto_refresh()

if view == "Big movers":
    big_movers.render(token)
    st.stop()
if view == "Pick changes":
    pick_changes.render(token, data)
    st.stop()

live_cfg = data.get("live", {})
live, live_err = None, None
if token:
    try:
        with st.spinner("Fetching live prices from Upstox..."):
            live = get_live(token, json.dumps(data["picks"]), json.dumps(live_cfg))
    except Exception as e:
        live_err = str(e)
news, news_err = (pd.DataFrame(), [])
news_src = "Moneycontrol RSS"
if use_news:
    news, news_err = get_news(json.dumps(live_cfg.get("news_feeds", {})))
    if news.empty:  # Moneycontrol's own RSS refuses automated requests (HTTP 403): use Google News for its articles
        news, fb_err = get_news(json.dumps(live_cfg.get("news_feeds_fallback", MC_FALLBACK_FEEDS)))
        news_src = "Moneycontrol articles via Google News"
        news_err = [f"Moneycontrol RSS unavailable ({len(news_err)} feeds refused), showing {news_src}."] + fb_err
    if not news.empty:
        # Drop section/listing pages and error pages that Google News sometimes indexes, then tidy titles.
        junk = (r"^\d{3}:|Moneycontrol Hindi|Forum Discussion|IPO Date: Check Issue Date|\|\s*Moneycontrol\s*$"
                r"|^Moneycontrol Pro|^Business News, Economic News")
        news = news[~news["title"].str.contains(junk, regex=True, na=False)
                    | news["title"].str.contains("Panorama", na=False)].copy()
        news["title"] = news["title"].str.replace(r"\s*[-–|]\s*Moneycontrol(\.com)?\s*$", "", regex=True)
        news = news.drop_duplicates("title")
        news["ts"] = pd.to_datetime(news["published"], errors="coerce", utc=True)
        news = news.sort_values("ts", ascending=False)
intl, intl_err = (pd.DataFrame(), [])
if use_intl:
    intl, intl_err = get_news(json.dumps(live_cfg.get("intl_news_feeds", INTL_FEEDS)))
    if not intl.empty:
        intl["_ts"] = pd.to_datetime(intl["published"], errors="coerce")
        intl = intl.sort_values("_ts", ascending=False)
all_news = pd.concat([d for d in (news, intl) if not d.empty], ignore_index=True) if (
    not news.empty or not intl.empty) else news
ip = None
if ip_file is not None:
    try:
        ip = ld.read_investingpro_csv(ip_file)
    except Exception as e:
        st.sidebar.error(f"InvestingPro CSV: {e}")

# ---------- Index prices without Upstox: Yahoo Finance fallback ----------
# {macro key: (label, Yahoo ticker)}. Indices in picks.json live.indices are added by label.
YAHOO_INDEX = {
    "nifty": ("Nifty 50", "^NSEI"), "sensex": ("Sensex", "^BSESN"), "banknifty": ("Bank Nifty", "^NSEBANK"),
    "psubank": ("Nifty PSU Bank", "^CNXPSUBANK"), "vix": ("India VIX", "^INDIAVIX"),
    "niftyit": ("Nifty IT", "^CNXIT"),
}
YAHOO_MACRO = {"usdinr": ("USD/INR", "INR=X"), "brent": ("Brent", "BZ=F"), "dxy": ("Dollar index", "DX-Y.NYB")}
YAHOO_BY_LABEL = {"Nifty 50": "^NSEI", "Sensex": "^BSESN", "Bank Nifty": "^NSEBANK", "Nifty Bank": "^NSEBANK",
                  "Nifty PSU Bank": "^CNXPSUBANK", "India VIX": "^INDIAVIX", "Nifty IT": "^CNXIT",
                  "Nifty Midcap 50": "^NSEMDCP50", "Nifty Auto": "^CNXAUTO", "Nifty Pharma": "^CNXPHARMA",
                  "Nifty FMCG": "^CNXFMCG", "Nifty Metal": "^CNXMETAL", "Nifty Realty": "^CNXREALTY",
                  "Nifty Energy": "^CNXENERGY", "Nifty Fin Service": "^CNXFIN"}
for _n in live_cfg.get("indices", {}):
    if _n in YAHOO_BY_LABEL and YAHOO_BY_LABEL[_n] not in {t for _, t in YAHOO_INDEX.values()}:
        YAHOO_INDEX[_n.lower().replace(" ", "_")] = (_n, YAHOO_BY_LABEL[_n])


def nse_market_open(now: dt.datetime) -> bool:
    """09:15-15:30 IST, Monday to Friday (exchange holidays are not checked)."""
    return now.weekday() < 5 and dt.time(9, 15) <= now.time() <= dt.time(15, 30)


now_ist = dt.datetime.now(IST)
mkt_open = nse_market_open(now_ist)
upstox_idx = live is not None and not live["indices"].empty
yidx, yidx_err, yahoo_fetched_at = pd.DataFrame(), [], now_ist
if not upstox_idx:
    _ytk = {lbl: tk for lbl, tk in list(YAHOO_INDEX.values()) + list(YAHOO_MACRO.values())}
    try:
        yidx, yidx_err, yahoo_fetched_at = get_indices(json.dumps(_ytk))
    except Exception as e:
        yidx_err = [str(e)]
ymap = {r.ticker: r for r in yidx.itertuples()} if not yidx.empty else {}


def yahoo_source_note() -> str:
    last_day = None
    for _, tk in YAHOO_INDEX.values():
        if tk in ymap:
            last_day = pd.Timestamp(ymap[tk].as_of)
            break
    if mkt_open:
        return f"Yahoo Finance · as of {yahoo_fetched_at:%H:%M:%S} IST (may be delayed a few minutes)"
    day = f" {last_day:%a %d %b}" if last_day is not None else ""
    return f"Yahoo Finance · last close 15:30 IST{day}"


live_px = {}
if live is not None and not live["stocks"].empty:
    live_px = {r.symbol: (r.last_price, r.chg_pct) for r in live["stocks"].itertuples()}

if view == "Paper trading":
    pages_extra.render_paper_hub(data, live_px, token)
    st.stop()
if view == "Backtest":
    pages_extra.render_backtest(data, token)
    st.stop()
SHOW_MKT = view == "Market & news"
SHOW_PICKS = view == "Pick of the day"

# ---------- Header ----------
def _next_session(now: dt.datetime) -> dt.date:
    """The NSE session the dashboard should be preparing for: today until the 15:30 close, else the next weekday."""
    d = now.date()
    if now.weekday() < 5 and now.time() <= dt.time(15, 30):
        return d
    d += dt.timedelta(days=1)
    while d.weekday() >= 5:
        d += dt.timedelta(days=1)
    return d


try:
    _sess_date = dt.datetime.strptime(" ".join(str(data["session"]).split()[-3:]), "%d %b %Y").date()
except ValueError:
    _sess_date = None
_want = _next_session(now_ist)
_stale = bool(_sess_date and _sess_date < _want)
_live_day = f"{_want:%A %d %b %Y}".replace(" 0", " ")
_live_note = (f"Live data for {_live_day} (as of {now_ist:%H:%M} IST)" if mkt_open else
              f"Next session {_live_day} · live prices are the last close (checked {now_ist:%a %H:%M} IST)")
st.caption(f"NSE / BSE / MCX · {_live_note} · Research picks prepared {data['as_of']} for {data['session']}")
if _stale:
    st.warning(f"Research picks are from {data['as_of']} (for {data['session']}). Live prices, news and sector "
               "movers are current; the written reasons may be out of date.",
               icon=":material/update:", title="Research snapshot is out of date")
if SHOW_PICKS:
    st.title(f"Pick of the day for {data['session']}")
    if _stale:
        st.caption(f":material/history: Research date: {data['as_of']}. These picks were written for "
                   f"{data['session']}, not {_live_day}.")
else:
    st.title(f"Market position and news for {_live_day if _stale else data['session']}")
st.write(data["headline"])
st.warning(
    "**Not financial advice.** Research and education only, compiled from public news reports. "
    "Prices are a snapshot and will be stale by the open. Check live prices, size small, always use a "
    "stop-loss, and consult a SEBI-registered adviser. Derivatives can lose more than you invest."
)

# ---------- Market & news view: overview + F&O market; Pick of the day view: the picks ----------
if SHOW_MKT:
    t_ov, t_fo, t_sec, t_pair = st.tabs([":material/insights: Market position and news",
                                         ":material/candlestick_chart: F&O market",
                                         ":material/leaderboard: Sector movers", ":material/compare_arrows: Pairs"],
                                        key="mkt_tabs", on_change="rerun")
    if t_sec.open:
        with t_sec:
            sector_movers.render(token, all_news, macro, mkt_open)
        st.stop()
    if t_pair.open:
        with t_pair:
            pairs.render(token, data["picks"], mkt_open, all_news, ip)
        st.stop()
    if t_fo.open:
        with t_fo:
            pages_fno.render_fno_market(data, token)
        st.stop()
    with t_ov:
        sec_live = st.container()
        sec_events = st.container()
        sec_trends = st.container()
        sec_news = st.container()
        sec_context = st.container()
if SHOW_PICKS:
    sec_picks = st.container()
if SHOW_MKT:
    with sec_events:
        st.header("What moves the market today")
if SHOW_MKT:
    with sec_trends:
        st.header("Global and other market trends")
if SHOW_MKT:
    with sec_news:
        st.header("News")
        # ---------- News brief: what matters for Indian stocks ----------
        if not news.empty or not intl.empty:
            brief = get_brief(news[["title", "link", "feed", "published"]] if not news.empty else news,
                              intl[["title", "link", "feed", "published"]] if not intl.empty else intl,
                              json.dumps(_pick_keywords(data["picks"])))
            st.subheader("News brief: what matters for Indian stocks")
            cards = brief["sectors"]
            latest = brief["items"]["ts"].max() if not brief["items"].empty else None
            st.info(brief["takeaway"], title="Market takeaway", icon=":material/lightbulb:")
            st.caption(f"Built from {len(news)} Moneycontrol and {len(intl)} Investing.com headlines"
                       + (f" · latest {latest.tz_convert('Asia/Kolkata'):%d %b %H:%M IST}" if latest is not None
                          and not pd.isna(latest) else "")
                       + ". Automated keyword reading of headlines (themes, companies, rise/fall words), "
                         "not analysis or advice.")
            DIR_COLOR = {"Positive": "green", "Negative": "red", "Mixed": "orange"}
            top = cards.head(10)
            for i in range(0, len(top), 2):
                cols = st.columns(2)
                for col, c in zip(cols, top.iloc[i:i + 2].itertuples()):
                    with col.container(border=True):
                        clr = DIR_COLOR.get(c.direction, "gray")
                        src_txt = " · both sources" if c.both_sources else ""
                        st.markdown(f"**{c.theme}** · :{clr}-badge[{c.direction} for Indian stocks]")
                        st.caption(f"{c.headlines} headline{'s' if c.headlines != 1 else ''}{src_txt} · "
                                   f"importance {c.importance}")
                        for b in c.brief:
                            st.markdown(f"- {b}")
                        if c.affected:
                            st.markdown(f"**Impact:** {c.affected}")
                        if c.stocks:
                            st.markdown("**Stocks named:** " + ", ".join(
                                f":red[**{s}**]" if s in c.picks and c.direction == "Negative" else
                                (f"**{s} ★**" if s in c.picks else s) for s in c.stocks[:10]))
                        st.caption(" · ".join(f"[{src}]({lnk})" for _t, lnk, src in c.links))
            stocks_df = brief["stocks"]
            if not stocks_df.empty:
                st.markdown("**Picks and F&O stocks in the news**")
                show_s = stocks_df.head(25).drop(columns=["net tone"]).reset_index(drop=True)
                neg = show_s["read"] == "Negative"
                red = "background-color: rgba(209, 69, 59, 0.30); color: #ff8a80; font-weight: bold"
                st.dataframe(show_s.style.apply(lambda r: [red if neg.loc[r.name] else ""] * len(r), axis=1),
                             hide_index=True, width="stretch",
                             column_config={"pick": st.column_config.CheckboxColumn("Today's pick"),
                                            "link": st.column_config.LinkColumn("Article", display_text="Open")})
                st.caption("★ = today's pick. Red rows read negative from their headlines.")
            st.divider()

if SHOW_MKT:
    with sec_live:
        # ---------- Live board ----------
        st.header("Live highlights")
        if not mkt_open:
            st.caption(":material/schedule: Market closed (NSE trades 09:15–15:30 IST, Mon–Fri) — "
                       "prices are as of the last close.")
        if not upstox_idx:
            if ymap:
                shown = [(lbl, ymap[tk]) for lbl, tk in YAHOO_INDEX.values() if tk in ymap]
                cols = st.columns(max(1, len(shown)))
                for col, (lbl, r) in zip(cols, shown):
                    col.metric(lbl, ld_fmt(r.last), fmt_pct(r.chg_pct) or None,
                               help=f"Yahoo Finance {r.ticker} · last data point {r.as_of[:10]}")
                st.caption(f"Index prices: {yahoo_source_note()} · refreshes with auto refresh (cached ~1 min). "
                           "Add an Upstox token in the sidebar for exchange-direct prices.")
            else:
                st.caption("⚠ Could not load index prices from Yahoo Finance"
                           + (f": {yidx_err[0]}" if yidx_err else "") + ". Showing the research snapshot.")
        if live_err:
            st.error(f"Upstox: {live_err}")
        elif live is None:
            st.info("Add your Upstox access token in the sidebar (or set UPSTOX_ACCESS_TOKEN) to see live prices "
                    "for picks, peers and MCX futures.")
        else:
            st.caption(f"Upstox prices fetched {live['fetched_at']} · refresh the page to update (cached ~1 min)")
            cols = st.columns(max(1, len(live["indices"]) + len(live["mcx"])))
            i = 0
            for r in live["indices"].itertuples():
                cols[i].metric(r.index, ld_fmt(r.last_price), fmt_pct(r.chg_pct) or None); i += 1
            for r in live["mcx"].itertuples():
                cols[i].metric(f"MCX {r.commodity}", ld_fmt(r.last_price), fmt_pct(r.chg_pct) or None, help=r.contract); i += 1
            for e in live["errors"][:5]:
                st.caption(f"⚠ {e}")

            # Spotlight ranking across picks + peers: big % move plus news mentions
            st.markdown("**Live spotlight ranking** · picks and their peers, ranked by size of move and news mentions")
            rows = []
            owner = {}
            for p in data["picks"]:
                for s in p.get("nse_symbols", []):
                    owner[s] = (p["name"], "pick")
                for s in p.get("peer_symbols", []):
                    owner.setdefault(s, (p["name"], "peer"))
            for r in live["stocks"].itertuples():
                if r.chg_pct is None or pd.isna(r.chg_pct):
                    continue
                hits = len(ld.match_news(all_news, [r.symbol])) if not all_news.empty else 0
                rows.append({"Symbol": r.symbol, "Group": owner.get(r.symbol, ("", ""))[0],
                             "Role": owner.get(r.symbol, ("", ""))[1], "LTP": r.last_price,
                             "% chg": round(r.chg_pct, 2), "News hits": hits,
                             "Score": round(abs(r.chg_pct) + 1.0 * hits, 2),
                             "Direction": "Up" if r.chg_pct > 0 else "Down"})
            rank = pd.DataFrame(rows)
            if not rank.empty:
                if ip is not None:
                    rank = rank.merge(ip, left_on="Symbol", right_on="symbol", how="left").drop(columns=["symbol"])
                rank = rank.sort_values("Score", ascending=False)
                c1, c2 = st.columns(2)
                c1.markdown("Top up-movers")
                c1.dataframe(rank[rank["Direction"] == "Up"].head(8), hide_index=True, width="stretch")
                c2.markdown("Top down-movers")
                c2.dataframe(rank[rank["Direction"] == "Down"].head(8), hide_index=True, width="stretch")
                with st.expander("Full live table"):
                    st.dataframe(rank, hide_index=True, width="stretch")
            st.caption("Score = absolute % change + 1 per matching Moneycontrol or Investing.com headline. "
                       "A screening aid, not a signal.")

if SHOW_MKT:
    with sec_news:
        if use_news:
            st.markdown("#### Local news (Moneycontrol)")
            st.caption(f"Source: {news_src} · {len(news)} headlines from the last day · newest first · "
                       "refreshed every 5 minutes. Links open the Moneycontrol article.")
            for e in news_err[:1]:
                st.caption(f"ℹ {e}")
            if news.empty:
                st.info("No Moneycontrol headlines could be loaded right now.")
            else:
                present = set(news["feed"])
                mc_feeds = [f for f in list(live_cfg.get("news_feeds", {})) + list(
                    live_cfg.get("news_feeds_fallback", MC_FALLBACK_FEEDS)) if f in present]
                for tab, fd in zip(st.tabs([f.replace("Moneycontrol – ", "") for f in mc_feeds]), mc_feeds):
                    with tab:
                        with st.container(height=420):
                            for r in news[news["feed"] == fd].head(40).itertuples():
                                when = r.ts.tz_convert("Asia/Kolkata").strftime("%d %b %H:%M IST") \
                                    if not pd.isna(r.ts) else r.published
                                st.markdown(f"- [{r.title}]({r.link}) · {when}")

if SHOW_MKT:
    with sec_trends:
        # ---------- Global cues ----------
        st.subheader("Global cues and their impact on Indian stocks")
        gl, gl_err = (pd.DataFrame(), [])
        adr_df = pd.DataFrame()
        if use_global:
            tk = dict(data.get("global_tickers", {}))
            tk.update({f"ADR {a['adr']}": a["adr"] for a in data.get("adrs", [])})
            for reg in REGIONS.values():
                for n, t in reg["indices"].items():
                    if t not in tk.values():
                        tk[n] = t
            for n, t in EXTRA_TICKERS.items():
                if t not in tk.values():
                    tk[n] = t
            with st.spinner("Fetching global markets..."):
                gl, gl_err = get_global(json.dumps(tk))
        gl_map = {r.ticker: r for r in gl.itertuples()} if not gl.empty else {}
        if gl_map:
            shown_g = [n for n, t in data["global_tickers"].items() if t in gl_map]
            for i in range(0, len(shown_g), 5):
                cols = st.columns(5)
                for col, n in zip(cols, shown_g[i:i + 5]):
                    r = gl_map[data["global_tickers"][n]]
                    col.metric(n, f"{r.last:,.2f}", fmt_pct(r.chg_pct), help=f"Last data point {r.as_of}")
            st.caption("Live from Yahoo Finance (unofficial, may be delayed 15 min). Snapshot notes below are from Thursday's news.")
        elif use_global:
            st.caption("Live global data unavailable: " + "; ".join(gl_err[:2]))

        # ---------- US / Europe / Asia -> Indian shares ----------
        st.markdown("#### How US, European and Asian shares feed into Indian shares")
        pick_syms = {s for p in data["picks"] for s in p.get("nse_symbols", [])}
        if not gl_map:
            st.caption("Turn on live global markets in the sidebar to see today's regional cues.")
        else:
            reg_cols = st.columns(len(REGIONS))
            for col, (region, cfg) in zip(reg_cols, REGIONS.items()):
                moves = [gl_map[t].chg_pct for t in cfg["indices"].values() if t in gl_map]
                avg = sum(moves) / len(moves) if moves else None
                label, colr = cue(avg)
                with col.container(border=True):
                    st.markdown(f"**{region}** · :{colr}-badge[{label} cue for India]")
                    if avg is not None:
                        st.caption(f"Average index move {fmt_pct(avg)}. {cfg['timing']}")
                    for n, t in cfg["indices"].items():
                        if t in gl_map:
                            r = gl_map[t]
                            c = "green" if r.chg_pct >= 0 else "red"
                            st.markdown(f"{n}: {r.last:,.2f} :{c}[{fmt_pct(r.chg_pct)}]")
                    st.markdown("**Read for Indian shares**")
                    for tkr, inverse, sector, names in cfg["links"]:
                        r = gl_map.get(tkr)
                        if r is None:
                            continue
                        eff = -r.chg_pct if inverse else r.chg_pct
                        lab, c = cue(eff)
                        word = {"Positive": "Supportive", "Negative": "Pressure", "Neutral": "Neutral"}.get(lab, lab)
                        hit = [s for s in names if s in pick_syms]
                        hit_txt = f" · **Today's picks:** {', '.join(hit)}" if hit else ""
                        st.markdown(f":{c}[**{word}**] {sector}{hit_txt}")
                        st.caption(f"Driver {r.name} {fmt_pct(r.chg_pct)} · {', '.join(names)}")
            st.caption("Rule of thumb: a region is a positive cue when its indices average above +0.3%, negative below "
                       "-0.3%. 'Supportive' / 'Pressure' apply the driver's move to the Indian sector (rising US VIX or "
                       "US yields count as pressure). These are typical links, not forecasts.")

if SHOW_MKT:
    with sec_news:
        # ---------- International news (Investing.com) ----------
        if use_intl:
            st.markdown("#### International news (Investing.com)")
            if intl.empty:
                st.caption("No Investing.com headlines right now. " + "; ".join(intl_err[:2]))
            else:
                rcols = st.columns(len(REGION_NEWS_KW))
                for col, (region, kws) in zip(rcols, REGION_NEWS_KW.items()):
                    pat = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(k) for k in kws) + r")(?!\w)")  # case-sensitive
                    hits = intl[(intl["title"].fillna("") + " " + intl["summary"].fillna("")).str.contains(pat)]
                    with col.container(border=True):
                        st.markdown(f"**{region}** · {len(hits)} headline{'s' if len(hits) != 1 else ''}")
                        for r in hits.head(4).itertuples():
                            st.markdown(f"- [{r.title}]({r.link})")
                            st.caption(f"{r.feed.replace('Investing.com – ', '')} · {r.published}")
                        if hits.empty:
                            st.caption("No matching headlines.")
                with st.expander(f"All Investing.com headlines ({len(intl)})"):
                    for e in intl_err:
                        st.caption(f"⚠ {e}")
                    feeds = list(dict.fromkeys(intl["feed"]))
                    for tab, fd in zip(st.tabs([f.replace("Investing.com – ", "") for f in feeds]), feeds):
                        with tab:
                            for r in intl[intl["feed"] == fd].itertuples():
                                st.markdown(f"- [{r.title}]({r.link}) · {r.published}")
                st.caption("Source: Investing.com public RSS feeds, refreshed every 5 minutes. Times as published by "
                           "Investing.com. Headlines are matched to regions and picks by keyword.")

if SHOW_MKT:
    with sec_trends:
        for g in data.get("global_impacts", []):
            with st.container(border=True):
                live_txt = ""
                if g.get("ticker") and g["ticker"] in gl_map:
                    r = gl_map[g["ticker"]]
                    live_txt = f" · **Live:** {r.last:,.2f} ({fmt_pct(r.chg_pct)})"
                st.markdown(f"**{g['factor']}** · {g['reading']}  \n*Snapshot:* {g['snapshot']}{live_txt}")
                st.markdown(g["impact"])
                c1, c2 = st.columns(2)
                c1.markdown(f":green[**Gainers in India:**] {g['winners']}")
                c2.markdown(f":red[**Losers in India:**] {g['losers']}")

        st.markdown("**Indian stocks listed in the US (ADRs)**: their overnight move often previews the Indian open")
        adr_rows = []
        for a in data.get("adrs", []):
            r = gl_map.get(a["adr"])
            adr_rows.append({"Company": a["name"], "ADR": a["adr"], "NSE": a["nse"] or "-",
                             "ADR price ($)": round(r.last, 2) if r else None,
                             "ADR % chg": round(r.chg_pct, 2) if r else None, "Why it matters": a["why"]})
        st.dataframe(pd.DataFrame(adr_rows), hide_index=True, width="stretch")

if SHOW_MKT:
    with sec_events:
        # ---------- Events ----------
        st.subheader("What moves the market (IST)")
        cols = st.columns(len(data["events"]))
        for col, (t, txt) in zip(cols, data["events"]):
            col.markdown(f"**{t}**  \n{txt}")

if SHOW_MKT:
    with sec_live:
        # ---------- Tiles ----------
        st.subheader("Where things stand")
        tile_keys = ["nifty", "banknifty", "psubank", "vix", "fii", "usdinr", "brent", "dxy"]
        up_idx = {r.index: r for r in live["indices"].itertuples()} if upstox_idx else {}
        n_live = 0
        for row_keys in (tile_keys[:4], tile_keys[4:]):
            cols = st.columns(4)
            for col, k in zip(cols, row_keys):
                m = macro.get(k)
                lbl, tk = (YAHOO_INDEX.get(k) or YAHOO_MACRO.get(k) or (m["label"] if m else k, None))
                if m:
                    lbl = m["label"]
                if lbl in up_idx and up_idx[lbl].last_price is not None:
                    r = up_idx[lbl]
                    col.metric(lbl, ld_fmt(r.last_price), fmt_pct(r.chg_pct) or None, help="Upstox live")
                    n_live += 1
                elif tk in ymap:
                    r = ymap[tk]
                    col.metric(lbl, fmt_inr(r.last), fmt_pct(r.chg_pct) or None,
                               help=f"Yahoo Finance {tk} · last data point {r.as_of[:10]}")
                    n_live += 1
                elif m:
                    col.metric(lbl, fmt_inr(m["value"]), fmt_pct(m["chg_pct"]) or None,
                               help=f"Research snapshot as of {data['as_of']}")
        if n_live:
            src = "Upstox live" if up_idx else yahoo_source_note()
            st.caption(f"Prices: {src}. FII/DII flows and any tile without a live price are from the research "
                       f"snapshot ({data['as_of']}).")
        else:
            st.caption(f"Research snapshot as of {data['as_of']}.")

# ---------- Intraday chart and trade plan ----------
def pick_symbol(p: dict) -> str:
    return (p.get("nse_symbols") or [str(p["symbol"]).split(",")[0].strip()])[0]


def intraday_setups(picks: list[dict]) -> dict[str, intraday.Setup]:
    syms = list(dict.fromkeys(pick_symbol(p) for p in picks))
    if not syms:
        return {}
    with st.spinner("Loading intraday candles..."):
        candles, src, errs = get_intraday(token, json.dumps(syms), ic_minutes)
    if errs:
        with st.expander(f"Intraday data warnings ({len(errs)})"):
            for e in errs:
                st.caption(e)
    today = now_ist.date()
    now_naive = now_ist.replace(tzinfo=None)
    out = {}
    for p in picks:
        sym = pick_symbol(p)
        if sym in out:
            continue
        daily = pages_extra._load(sym, token, today - dt.timedelta(days=60), today) if sym in candles else None
        out[sym] = intraday.build_setup(sym, p["bias"], candles.get(sym), daily, now=now_naive,
                                        source=src.get(sym, ""))
    return out


def _px(v):
    return fmt_inr(v) if v is not None else "-"


def render_plan_summary(picks: list[dict], setups: dict[str, intraday.Setup]):
    rows = []
    for p in picks:
        s = setups.get(pick_symbol(p))
        if s is None or s.error:
            continue
        for pl in s.plans:
            q = rupees.qty(pick_symbol(p), s.session, pl.entry, abs(pl.entry - pl.stop) if pl.entry else None) \
                if pl.entry else None
            pnl = round(pl.r_multiple * abs(pl.entry - pl.stop) * q) if (q and pl.r_multiple is not None) else None
            rows.append({"Pick": pick_symbol(p), "Bias": p["bias"], "Side": pl.side, "Last": s.last,
                         "Entry": pl.entry, "Stop": pl.stop, "Target 1": pl.t1, "Target 2": pl.t2,
                         "Status": pl.status, "Qty": q, "P&L ₹": pnl, "R": pl.r_multiple})
    if not rows:
        st.caption("Intraday trade plans need minute candles from Upstox (token) or Yahoo Finance; none loaded.")
        return
    st.subheader("Intraday trade plans")
    sess = {s.session for s in setups.values() if s.session}
    last_sess = max(sess) if sess else None
    if last_sess and last_sess < now_ist.date():
        st.info(f"The market is closed. Plans below replay the last session ({last_sess:%a %d %b}). "
                f"New levels are set at 09:30 IST once the next session's opening range forms.",
                icon=":material/history:")
    df = pd.DataFrame(rows)

    def paint(row):
        tone = {"Stopped out": "rgba(209,69,59,0.18)"}.get(row["Status"])
        if tone is None and "hit" in row["Status"]:
            tone = "rgba(46,158,91,0.18)"
        if tone is None and row["Status"].startswith("In trade"):
            tone = "rgba(255,193,7,0.22)"
        return [f"background-color: {tone}" if tone else ""] * len(row)

    st.dataframe(df.style.apply(paint, axis=1).format(
        {c: "{:,.2f}" for c in ("Last", "Entry", "Stop", "Target 1", "Target 2")}
        | {"R": "{:+.2f}", "Qty": "{:,.0f}", "P&L ₹": rupees.fmt},
        na_rep="-"), hide_index=True, width="stretch", alt="Intraday trade plans with rupee P&L")
    st.caption(f"Opening-range breakout on {ic_minutes}-minute candles: enter on a break of the first "
               f"{intraday.OR_MINUTES} minutes' high (long) or low (short); stop at the other side of the range "
               f"or {intraday.ATR_STOP} x daily ATR, whichever is tighter; half booked at 1R, stop on the "
               f"rest moved to entry, rest targets 2R; everything is closed at 15:15. P&L ₹ = R x risk per share x quantity; " + rupees.CAPTION + " "
               f"A screening aid, not a signal to trade.")


def render_trade_plan(p: dict, s: intraday.Setup | None):
    st.markdown("**Intraday trade plan**")
    if s is None or s.error:
        st.caption(f"No intraday data for {pick_symbol(p)}" + (f": {s.error}" if s and s.error else "."))
        return
    for pl in s.plans:
        if pl.entry is None:
            st.markdown(f":{pl.tone}[**{pl.side}: {pl.status}**]")
        else:
            q = rupees.qty(pick_symbol(p), s.session, pl.entry, abs(pl.entry - pl.stop))
            r = (f" · {rupees.fmt(round(pl.r_multiple * abs(pl.entry - pl.stop) * q))} ({pl.r_multiple:+.2f}R, qty {q})"
                 if pl.r_multiple is not None and q else "")
            st.markdown(f":{pl.tone}[**{pl.side}: {pl.status}**{r}]  \n"
                        f"Entry ₹{_px(pl.entry)} · Stop ₹{_px(pl.stop)} · T1 ₹{_px(pl.t1)} · T2 ₹{_px(pl.t2)}")
        for n in pl.notes:
            st.caption(n)
    vw = s.day["vwap"].iloc[-1] if not s.day.empty else None
    bits = [f"Last ₹{_px(s.last)}"]
    if vw is not None and pd.notna(vw):
        bits.append(f"VWAP ₹{_px(float(vw))}")
    if s.or_high is not None:
        bits.append(f"OR ₹{_px(s.or_low)}-{_px(s.or_high)}")
    if s.pdh is not None:
        bits.append(f"Prev H/L/C ₹{_px(s.pdh)} / {_px(s.pdl)} / {_px(s.pdc)}")
    if s.atr:
        bits.append(f"ATR ₹{_px(s.atr)}")
    st.caption(" · ".join(bits) + f"  \nSession {s.session:%a %d %b} · {s.source}")
    with st.expander("Intraday chart", expanded=ic_open, icon=":material/candlestick_chart:"):
        st.plotly_chart(intraday.chart(s), width="stretch", key=f"ic_{s.symbol}",
                        config={"displayModeBar": False})
        st.caption("Candles with VWAP (purple), opening range (yellow), previous day's high, low and close "
                   "(dotted), and the plan's stop and targets (dashed). Triangles mark entries, crosses exits.")



@st.cache_data(ttl=600, show_spinner=False)
def get_pick_prices(syms_json: str) -> dict:
    """Daily % move for picks and peers from Yahoo Finance (used when no Upstox token is set)."""
    syms = json.loads(syms_json)
    df, _ = ld.fetch_global({s: f"{s}.NS" for s in syms})
    if df.empty:
        return {}
    return {r.ticker[:-3]: (r.last, r.chg_pct) for r in df.itertuples()}


def global_ticker_map() -> dict:
    tk = dict(data.get("global_tickers", {}))
    tk.update({f"ADR {a['adr']}": a["adr"] for a in data.get("adrs", [])})
    for reg in REGIONS.values():
        for n, t in reg["indices"].items():
            if t not in tk.values():
                tk[n] = t
    for n, t in EXTRA_TICKERS.items():
        if t not in tk.values():
            tk[n] = t
    return tk


def render_live_ranking(picks: list[dict], tr_rows: list[dict]):
    cur = live_rank.slot(now_ist)
    st.subheader("Live ranking: picks re-scored every 15 minutes")
    # The GitHub job re-scores every 15 minutes in market hours and commits live_rank.json; use it when it
    # is fresh and no Upstox token is set (with a token, score here so Upstox prices are used).
    srv = None
    srv_file = Path(__file__).with_name("live_rank.json")
    if srv_file.exists() and not token and not st.session_state.get("_live_rank_force"):
        try:
            j = json.loads(srv_file.read_text())
            at_srv = dt.datetime.fromisoformat(j["as_of"])
            if (now_ist - at_srv).total_seconds() <= 20 * 60 and j.get("rows"):
                srv = (j["slot"], pd.DataFrame(j["rows"]), at_srv, "server")
        except Exception:
            srv = None
    cache = st.session_state.get("_live_rank")
    if srv is not None:
        st.session_state["_live_rank"] = srv
    elif cache is None or cache[0] != cur or len(cache) < 4 or cache[3] != "here" \
            or st.session_state.get("_live_rank_force"):
        syms = sorted({s for p in picks for s in [pick_symbol(p)] + p.get("peer_symbols", [])})
        prices = get_pick_prices(json.dumps(syms))
        prices.update({k: v for k, v in live_px.items() if v and v[1] is not None})
        gl, _ = get_global(json.dumps(global_ticker_map())) if use_global else (pd.DataFrame(), [])
        gl_map = {r.ticker: r for r in gl.itertuples()} if not gl.empty else {}
        df = live_rank.rank(picks, all_news, REGIONS, gl_map, prices, tr_rows, now_ist)
        st.session_state["_live_rank"] = (cur, df, now_ist, "here")
        st.session_state["_live_rank_force"] = False
    _, df, at, where = st.session_state["_live_rank"]
    if df.empty:
        st.caption("No data to rank yet.")
        return
    st.session_state["_live_rank_order"] = list(df[df["Pick"] == "★"]["Stock"])
    nxt = (dt.datetime.strptime(cur, "%Y-%m-%d %H:%M") + dt.timedelta(minutes=live_rank.SLOT_MIN)).strftime("%H:%M")
    a, b = st.columns([4, 1])
    src = ("by the 15-minute GitHub job (runs even when no one has the app open)" if where == "server" else
           "in this page" + (" with Upstox prices" if token else ""))
    a.caption(f"Scored at {at:%H:%M} IST {src}, from live news, global cues, today's price move, trader setups "
              f"and the research bias. Next re-score at {nxt} IST.")
    if b.button("Re-score now", icon=":material/refresh:", key="rank_now"):
        st.session_state["_live_rank_force"] = True
        st.rerun()
    flips = df[df["Bias flipped"]]
    if not flips.empty:
        st.warning("Live signals now disagree with the research bias for: " + ", ".join(
            f"**{r['Stock']}** ({r['Research bias']} → {r['Live bias']})" for r in flips.to_dict("records")),
            icon=":material/swap_vert:")
    picks_df = df[df["Pick"] == "★"]
    top = picks_df.head(3)
    cols = st.columns(len(top) or 1)
    for col, r in zip(cols, top.to_dict("records")):
        lb = r["Live bias"]
        col.metric(f"#{r['Rank']} {r['Stock']}", f"{r['Score']:+.2f}", lb,
                   delta_color="normal" if lb == "Upside" else "inverse" if lb == "Downside" else "off",
                   help=r["Drivers"])
    peers = df[(df["Pick"] == "peer") & (df["Score"].abs() >= 2.5)]
    if not peers.empty:
        st.info("New candidates from the picks' sector peers with strong live signals: " + ", ".join(
            f"**{r['Stock']}** {r['Live bias'].lower()} ({r['Score']:+.1f})" for r in peers.head(5).to_dict("records")),
            icon=":material/new_releases:")
    show = st.segmented_control("Rank", ["Picks", "Picks and peers"], default="Picks", key="rank_scope")
    view_df = picks_df if show != "Picks and peers" else df
    cols_out = ["Rank", "Stock", "Pick", "Research bias", "Live bias", "Score", "News", "Headlines", "Global",
                "Price %", "Setups", "Drivers", "Top headline"]
    def paint(row):
        c = {"Upside": "rgba(46,158,91,0.18)", "Downside": "rgba(209,69,59,0.22)"}.get(row["Live bias"], "")
        return [f"background-color: {c}" if c else ""] * len(row)
    st.dataframe(view_df[cols_out].style.apply(paint, axis=1).format(
        {"Score": "{:+.2f}", "News": "{:+.2f}", "Global": "{:+.2f}", "Price %": "{:+.2f}", "Setups": "{:+.0f}"},
        na_rep="-"), hide_index=True, width="stretch")
    st.caption("Score = news tone + global cues + price move + trader setups + research bias. Above +1.5 reads as "
               "upside, below -1.5 as downside. The cards below follow this order. A rules-based screen, not advice.")


if SHOW_PICKS:
    with sec_picks:
        best_box = st.container()   # best picks: combines the win-rate plan, pairs and intraday plan (best_picks.py)
        edge_box = st.container()   # win-rate plan: top picks, mood, scorecard (needs setups + live ranking)
        rank_box = st.container()   # live ranking, filled once the trader setups are scanned
        # ---------- Chart ----------
        st.subheader("How the rate-sensitive watchlist closed")
        closes = [p for p in data["picks"] if p["chg_pct"] is not None]
        df = pd.DataFrame(closes).sort_values("chg_pct")
        if live_px:
            df["chg_pct"] = df.apply(lambda r: live_px.get(r["symbol"], (None, r["chg_pct"]))[1], axis=1)
            df = df.dropna(subset=["chg_pct"]).sort_values("chg_pct")
        fig = go.Figure(
            go.Bar(
                x=df["chg_pct"],
                y=df["symbol"],
                orientation="h",
                marker_color=["#2e9e5b" if v >= 0 else "#d1453b" for v in df["chg_pct"]],
                text=[fmt_pct(v) for v in df["chg_pct"]],
                textposition="outside",
                hovertext=[f"{n}: ₹{fmt_inr(c)}" for n, c in zip(df["name"], df["close"])],
                hoverinfo="text",
            )
        )
        fig.update_layout(height=40 * len(df) + 60, margin=dict(l=10, r=40, t=10, b=10), xaxis_title="% change")
        st.plotly_chart(fig, width="stretch")
        st.caption("Live % change vs previous close (Upstox)" if live_px else "Percent change on the snapshot day.")

        # ---------- Picks ----------
        st.subheader("Stock picks: why each was chosen, sector peers and value alternatives")
        shown = [p for p in data["picks"] if p["bias"] in pick_bias and p["sector"] in pick_sector]
        shown.sort(key=lambda p: not is_downside(p["bias"]))  # downside-bias picks first
        down_picks = [p for p in data["picks"] if is_downside(p["bias"])]
        if down_picks:
            st.error(", ".join(f"{p['name']} ({p['symbol']})" for p in down_picks),
                     title="Downside bias in today's research", icon=":material/trending_down:")
        else:
            st.caption("No pick carries a downside bias in today's research. See Backtest → Pick of the day for a "
                       "price-trend check that flags shares trending down.")
        setups = intraday_setups(shown)
        render_plan_summary(shown, setups)
        tr_rows = pages_traders.render_pick_setups(shown, token, setups, pick_symbol, now_ist.date()) or []
        # ---------- Live re-ranking every 15 minutes ----------
        with rank_box:
            render_live_ranking(shown, tr_rows)
        with edge_box:
            try:
                pages_edge.render(data, shown, token, setups, live, live_px, all_news, now_ist,
                                  bool(_sess_date and _sess_date == now_ist.date()), pick_symbol)
            except Exception as e:  # never let the new panel take the rest of the page down
                st.error(f"Win-rate plan could not be built: {e}")
            st.divider()
        with best_box:
            try:
                best_picks.render(token, setups, now_ist.replace(tzinfo=None))
            except Exception as e:
                st.error(f"Best picks could not be built: {e}")
            st.divider()
        _order = {s: i for i, s in enumerate(st.session_state.get("_live_rank_order", []))}
        shown.sort(key=lambda p: _order.get(pick_symbol(p), 999))
        for i in range(0, len(shown), 2):
            cols = st.columns(2)
            for col, p in zip(cols, shown[i : i + 2]):
                with col.container(border=True):
                    color = BIAS_COLOR.get(p["bias"], "gray")
                    st.markdown(f"#### {p['name']}  \n`{p['symbol']}` · {p['sector']} · :{color}[**{p['bias']}**]")
                    if is_downside(p["bias"]):
                        st.markdown(":red-background[:material/trending_down: **Downside bias**: the research leans "
                                    "lower for this share today.]")
                    lives = [(s, live_px[s]) for s in p.get("nse_symbols", []) if s in live_px]
                    for s, (lp, lc) in lives:
                        st.markdown(f"**Live {s}:** ₹{ld_fmt(lp)} ({fmt_pct(lc)})")
                    if lives:
                        pass
                    elif p["close"] is not None:
                        st.markdown(f"**Close:** ₹{fmt_inr(p['close'])} ({fmt_pct(p['chg_pct'])})")
                    else:
                        st.caption("No verified close in the sources used.")
                    for w in p["why"]:
                        st.markdown(f"- {w}")
                    _plan = st.session_state.get("_edge_plan") or {}
                    _dd = (_plan.get("details") or {}).get(pick_symbol(p)) if _plan.get("date") == now_ist.date() else None
                    if _dd and _dd.get("prob"):
                        _row = next((x for x in _plan["df"].to_dict("records") if x["Stock"] == pick_symbol(p)), {})
                        with st.popover(prob.badge(_dd["prob"], _plan.get("prov", False)), icon=":material/percent:"):
                            prob.explain(st, pick_symbol(p), _row, _dd, _dd["prob"], _plan.get("prov", False))
                    render_trade_plan(p, setups.get(pick_symbol(p)))
                    pages_traders.render_pick_strategies(pick_symbol(p), token, now_ist.date(), tr_rows)
                    st.markdown(f"**Sector peers:** {p['peers']}")
                    va = p.get("value_alt")
                    if va:
                        st.markdown(f":blue[**Value alternative:**] {va['alts']}  \n{va['reason']}")
                        if va.get("source"):
                            st.caption(f"Valuation source: {va['source']}. Check current P/E before acting.")
                    peer_live = [f"{s} {fmt_pct(live_px[s][1])}" for s in p.get("peer_symbols", []) if s in live_px and live_px[s][1] is not None]
                    if peer_live:
                        st.caption("Peers live: " + " · ".join(peer_live))
                    if ip is not None:
                        iprow = ip[ip["symbol"].isin(p.get("nse_symbols", []))]
                        if not iprow.empty:
                            st.dataframe(iprow, hide_index=True, width="stretch")
                    if use_news and not news.empty:
                        hits = ld.match_news(news, p.get("keywords", []))
                        for r in hits.head(3).itertuples():
                            st.markdown(f"📰 [{r.title}]({r.link})")
                    if use_intl and not intl.empty:
                        for r in ld.match_news(intl, p.get("keywords", [])).head(2).itertuples():
                            st.markdown(f":material/public: [{r.title}]({r.link}) · Investing.com")

if SHOW_PICKS:
    with sec_picks:
        # ---------- Commodities ----------
        st.subheader("Commodity picks (MCX)")
        cols = st.columns(2)
        for idx, c in enumerate(data["commodities"]):
            with cols[idx % 2].container(border=True):
                color = BIAS_COLOR.get(c["bias"], "gray")
                st.markdown(f"#### {c['name']}  \n:{color}[**{c['bias']}**]")
                if c["price"] is not None:
                    st.markdown(f"**{fmt_inr(c['price'])} {c['unit']}** ({fmt_pct(c['chg_pct'])})")
                for w in c["why"]:
                    st.markdown(f"- {w}")
                st.markdown(f"**Related stocks:** {c['related']}")

if SHOW_MKT:
    with sec_events:
        # ---------- RBI map ----------
        st.subheader("RBI outcome map")
        st.table(pd.DataFrame(data["rbi_map"], columns=["Outcome", "Likely winners", "Likely losers"]))

if SHOW_PICKS:
    with sec_picks:
        # ---------- Strategies ----------
        st.subheader("Strategy by market scenario")
        lv = lambda k: fmt_inr(macro[k]["value"], 0) if k in macro else "?"
        st.caption(
            f"Nifty support {lv('nifty_s1')} then {lv('nifty_s2')}; resistance {lv('nifty_r1')} then {lv('nifty_r2')}; "
            f"highest call OI {lv('nifty_callwall')}. Bank Nifty support {lv('bank_s1')}, needs {lv('bank_r1')} to turn up."
        )
        tabs = st.tabs(list(data["strategies"].keys()))
        for tab, (name, steps) in zip(tabs, data["strategies"].items()):
            with tab:
                for s in steps:
                    st.markdown(f"- {s}")

if SHOW_MKT:
    with sec_context:
        # ---------- Context ----------
        st.header("Seasonality, policy and results backdrop")
        cols = st.columns(len(data["context"]))
        for col, (title, items) in zip(cols, data["context"].items()):
            with col.container(border=True):
                st.markdown(f"**{title}**")
                for it in items:
                    st.markdown(f"- {it}")

        with st.expander("Sources"):
            srcs = sorted({m["source"] for m in data["macro"]} | {p.get("source", "") for p in data["commodities"]} - {""})
            for s in srcs:
                st.markdown(f"- {s}")
