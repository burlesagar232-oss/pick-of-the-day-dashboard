"""US-listed pairs: NSE stocks against their US-listed ADRs and their closest US-listed peers.

The US market closes at about 02:30 IST, after India has closed and before it opens, so a US move
can only show up in Indian prices in the next Indian session. For every pair this measures, on one
year of daily closes (Yahoo Finance):

  same-day corr   US return on day t vs the Indian return on day t (US trades after India: mostly shared news)
  lead corr       US return on the last US session before Indian day t vs the Indian return on day t
  gap corr        that US return vs the Indian opening gap on day t (open t / close t-1)
  beta            how much of the US move the Indian stock has carried into its next session, on average
  implied move    beta x the latest US session's move: what history says for the next Indian session
  ADR spread z    for ADRs of the same company: ADR price in rupees / NSE price, against its 60-day average
                  (ratio-free, so the ADR-to-share ratio does not matter)

Educational only. Correlation describes the past; it is not a forecast. Places no orders.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

# NSE symbol -> [(US ticker, relation, why)]. relation "ADR" = the same company listed in the US.
US_PAIRS: dict[str, list[tuple[str, str, str]]] = {
    # IT services: ADRs and US-listed rivals whose results and guidance move the whole sector
    "INFY": [("INFY", "ADR", "Infosys ADR (NYSE)"), ("ACN", "Peer", "Accenture: IT services bellwether"),
             ("CTSH", "Peer", "Cognizant: closest US-listed rival")],
    "WIPRO": [("WIT", "ADR", "Wipro ADR (NYSE)"), ("ACN", "Peer", "Accenture"), ("CTSH", "Peer", "Cognizant")],
    "TCS": [("ACN", "Peer", "Accenture"), ("CTSH", "Peer", "Cognizant"), ("INFY", "Peer", "Infosys ADR")],
    "HCLTECH": [("ACN", "Peer", "Accenture"), ("CTSH", "Peer", "Cognizant"), ("INFY", "Peer", "Infosys ADR")],
    "TECHM": [("ACN", "Peer", "Accenture"), ("CTSH", "Peer", "Cognizant"), ("INFY", "Peer", "Infosys ADR")],
    "LTIM": [("ACN", "Peer", "Accenture"), ("EPAM", "Peer", "EPAM: digital engineering")],
    "MPHASIS": [("ACN", "Peer", "Accenture"), ("CTSH", "Peer", "Cognizant")],
    "COFORGE": [("EPAM", "Peer", "EPAM"), ("ACN", "Peer", "Accenture")],
    "PERSISTENT": [("EPAM", "Peer", "EPAM"), ("GLOB", "Peer", "Globant")],
    "LTTS": [("EPAM", "Peer", "EPAM: engineering services")],
    "TATAELXSI": [("EPAM", "Peer", "EPAM: engineering services")],
    "KPITTECH": [("APTV", "Peer", "Aptiv: auto software and electronics")],
    # Banks and financials
    "HDFCBANK": [("HDB", "ADR", "HDFC Bank ADR (NYSE)"), ("IBN", "Peer", "ICICI Bank ADR"),
                 ("INDA", "Peer", "iShares MSCI India ETF: US money flowing into India")],
    "ICICIBANK": [("IBN", "ADR", "ICICI Bank ADR (NYSE)"), ("HDB", "Peer", "HDFC Bank ADR"),
                  ("INDA", "Peer", "iShares MSCI India ETF")],
    "AXISBANK": [("IBN", "Peer", "ICICI Bank ADR"), ("HDB", "Peer", "HDFC Bank ADR")],
    "KOTAKBANK": [("HDB", "Peer", "HDFC Bank ADR"), ("IBN", "Peer", "ICICI Bank ADR")],
    "SBIN": [("IBN", "Peer", "ICICI Bank ADR"), ("INDA", "Peer", "iShares MSCI India ETF")],
    "BAJFINANCE": [("HDB", "Peer", "HDFC Bank ADR"), ("INDA", "Peer", "iShares MSCI India ETF")],
    "HDFCLIFE": [("MET", "Peer", "MetLife"), ("PRU", "Peer", "Prudential Financial")],
    "SBILIFE": [("MET", "Peer", "MetLife"), ("PRU", "Peer", "Prudential Financial")],
    "ICICIPRULI": [("MET", "Peer", "MetLife"), ("PRU", "Peer", "Prudential Financial")],
    "BSE": [("CME", "Peer", "CME Group: exchange"), ("NDAQ", "Peer", "Nasdaq Inc.: exchange")],
    "MCX": [("CME", "Peer", "CME Group: commodity futures exchange"), ("ICE", "Peer", "Intercontinental Exchange")],
    "ANGELONE": [("HOOD", "Peer", "Robinhood: retail broker"), ("SCHW", "Peer", "Charles Schwab")],
    # Pharma and healthcare (US generics exposure)
    "DRREDDY": [("RDY", "ADR", "Dr Reddy's ADR (NYSE)"), ("TEVA", "Peer", "Teva: US generics"),
                ("VTRS", "Peer", "Viatris: US generics")],
    "SUNPHARMA": [("TEVA", "Peer", "Teva: generics and specialty"), ("VTRS", "Peer", "Viatris")],
    "CIPLA": [("TEVA", "Peer", "Teva"), ("VTRS", "Peer", "Viatris")],
    "LUPIN": [("TEVA", "Peer", "Teva"), ("AMRX", "Peer", "Amneal: US generics")],
    "AUROPHARMA": [("TEVA", "Peer", "Teva"), ("AMRX", "Peer", "Amneal")],
    "ZYDUSLIFE": [("TEVA", "Peer", "Teva"), ("VTRS", "Peer", "Viatris")],
    "GLENMARK": [("TEVA", "Peer", "Teva"), ("AMRX", "Peer", "Amneal")],
    "APOLLOHOSP": [("HCA", "Peer", "HCA Healthcare: hospitals")],
    "FORTIS": [("HCA", "Peer", "HCA Healthcare: hospitals")],
    # Energy, oil and gas
    "RELIANCE": [("XOM", "Peer", "ExxonMobil: oil and chemicals"), ("VLO", "Peer", "Valero: refining margins")],
    "ONGC": [("XOM", "Peer", "ExxonMobil"), ("COP", "Peer", "ConocoPhillips: upstream")],
    "OIL": [("COP", "Peer", "ConocoPhillips: upstream")],
    "BPCL": [("VLO", "Peer", "Valero: refining"), ("MPC", "Peer", "Marathon Petroleum: refining")],
    "HINDPETRO": [("VLO", "Peer", "Valero"), ("MPC", "Peer", "Marathon Petroleum")],
    "IOC": [("VLO", "Peer", "Valero"), ("MPC", "Peer", "Marathon Petroleum")],
    "PETRONET": [("LNG", "Peer", "Cheniere: LNG")],
    "GAIL": [("LNG", "Peer", "Cheniere: LNG")],
    "ADANIGREEN": [("NEE", "Peer", "NextEra: renewables"), ("FSLR", "Peer", "First Solar")],
    "WAAREEENER": [("FSLR", "Peer", "First Solar"), ("ENPH", "Peer", "Enphase")],
    "PREMIERENE": [("FSLR", "Peer", "First Solar")],
    # Metals and mining
    "TATASTEEL": [("NUE", "Peer", "Nucor: steel"), ("MT", "Peer", "ArcelorMittal (NYSE)"), ("CLF", "Peer", "Cleveland-Cliffs")],
    "JSWSTEEL": [("NUE", "Peer", "Nucor"), ("MT", "Peer", "ArcelorMittal")],
    "SAIL": [("NUE", "Peer", "Nucor"), ("MT", "Peer", "ArcelorMittal")],
    "JINDALSTEL": [("NUE", "Peer", "Nucor"), ("MT", "Peer", "ArcelorMittal")],
    "HINDALCO": [("AA", "Peer", "Alcoa: aluminium"), ("CENX", "Peer", "Century Aluminum")],
    "NATIONALUM": [("AA", "Peer", "Alcoa"), ("CENX", "Peer", "Century Aluminum")],
    "VEDL": [("FCX", "Peer", "Freeport: copper"), ("AA", "Peer", "Alcoa"), ("TECK", "Peer", "Teck: zinc")],
    "HINDZINC": [("TECK", "Peer", "Teck: zinc"), ("FCX", "Peer", "Freeport")],
    "NMDC": [("VALE", "Peer", "Vale: iron ore (NYSE ADR)"), ("RIO", "Peer", "Rio Tinto (NYSE ADR)")],
    "COALINDIA": [("BTU", "Peer", "Peabody: coal")],
    # Autos and parts
    "MARUTI": [("TM", "Peer", "Toyota ADR (Suzuki's partner)"), ("HMC", "Peer", "Honda ADR")],
    "TMPV": [("TM", "Peer", "Toyota ADR"), ("GM", "Peer", "General Motors")],
    "TMCV": [("PCAR", "Peer", "Paccar: trucks"), ("CMI", "Peer", "Cummins: engines")],
    "M&M": [("DE", "Peer", "Deere: tractors"), ("GM", "Peer", "General Motors")],
    "ESCORTS": [("DE", "Peer", "Deere: tractors")],
    "EICHERMOT": [("HOG", "Peer", "Harley-Davidson: premium bikes")],
    "HEROMOTOCO": [("HMC", "Peer", "Honda ADR"), ("HOG", "Peer", "Harley-Davidson (Hero partner)")],
    "BAJAJ-AUTO": [("HOG", "Peer", "Harley-Davidson")],
    "MOTHERSON": [("APTV", "Peer", "Aptiv"), ("BWA", "Peer", "BorgWarner")],
    "SONACOMS": [("BWA", "Peer", "BorgWarner"), ("APTV", "Peer", "Aptiv")],
    "BHARATFORG": [("BWA", "Peer", "BorgWarner"), ("ATI", "Peer", "ATI: aerospace forgings")],
    # Consumer and internet
    "HINDUNILVR": [("UL", "ADR", "Unilever (parent) ADR"), ("PG", "Peer", "Procter & Gamble")],
    "NESTLEIND": [("NSRGY", "ADR", "Nestle (parent) ADR, OTC")],
    "COLPAL": [("CL", "ADR", "Colgate-Palmolive (parent)")],
    "ITC": [("BTI", "Peer", "British American Tobacco ADR (ITC shareholder)"), ("PM", "Peer", "Philip Morris")],
    "TITAN": [("SIG", "Peer", "Signet: jewellery"), ("TPR", "Peer", "Tapestry")],
    "ASIANPAINT": [("SHW", "Peer", "Sherwin-Williams: paints")],
    "ULTRACEMCO": [("VMC", "Peer", "Vulcan Materials"), ("MLM", "Peer", "Martin Marietta")],
    "ETERNAL": [("DASH", "Peer", "DoorDash: food delivery"), ("UBER", "Peer", "Uber")],
    "SWIGGY": [("DASH", "Peer", "DoorDash: food delivery"), ("UBER", "Peer", "Uber")],
    "NAUKRI": [("ZIP", "Peer", "ZipRecruiter: job portal")],
    "NYKAA": [("ULTA", "Peer", "Ulta Beauty")],
    "INDIGO": [("DAL", "Peer", "Delta Air Lines"), ("UAL", "Peer", "United Airlines")],
    "BHARTIARTL": [("TMUS", "Peer", "T-Mobile US"), ("VZ", "Peer", "Verizon")],
    "DIXON": [("JBL", "Peer", "Jabil: electronics manufacturing"), ("FLEX", "Peer", "Flex")],
    "KAYNES": [("JBL", "Peer", "Jabil"), ("FLEX", "Peer", "Flex")],
    "AMBER": [("JBL", "Peer", "Jabil"), ("FLEX", "Peer", "Flex")],
    # Capital goods and defence
    "LT": [("FLR", "Peer", "Fluor: engineering and construction"), ("J", "Peer", "Jacobs")],
    "BEL": [("LMT", "Peer", "Lockheed Martin"), ("RTX", "Peer", "RTX")],
    "HAL": [("LMT", "Peer", "Lockheed Martin"), ("GE", "Peer", "GE Aerospace (engines partner)")],
    "DATAPATTNS": [("LMT", "Peer", "Lockheed Martin"), ("RTX", "Peer", "RTX")],
    "SIEMENS": [("SIEGY", "ADR", "Siemens (parent) ADR, OTC")],
    "ABB": [("ABBNY", "ADR", "ABB (parent) ADR, OTC")],
    "CUMMINSIND": [("CMI", "ADR", "Cummins Inc. (parent)")],
}
ALSO_INDEX = ("INDA", "Nifty 50 via the iShares MSCI India ETF")

MIN_LEAD = 0.25       # lead correlation at or above this counts as a usable link
IMPLIED_FLAG = 0.5    # |implied move| (%) at or above this is flagged


def pairs_for(symbols: list[str]) -> list[tuple[str, str, str, str]]:
    """[(NSE symbol, US ticker, relation, why)] for the symbols that have US-listed partners."""
    out = []
    for s in dict.fromkeys(symbols):
        for t, rel, why in US_PAIRS.get(s, []):
            out.append((s, t, rel, why))
    return out


def load(nse: list[str], us: list[str]) -> dict:
    """One year of daily OHLC from Yahoo Finance: {"nse_close", "nse_open", "us_close", "usdinr"} frames
    (dates as index, one column per symbol)."""
    import yfinance as yf

    def grab(tickers, field):
        if not tickers:
            return {}
        df = yf.download(tickers, period="14mo", interval="1d", group_by="ticker", auto_adjust=False,
                         progress=False, threads=True)
        out = {}
        for t in tickers:
            try:
                sub = df[t] if isinstance(df.columns, pd.MultiIndex) else df
                out[t] = {f: sub[f].astype(float) for f in field}
            except Exception:
                continue
        frames = {f: pd.DataFrame({t: v[f] for t, v in out.items()}) for f in field}
        for f in frames.values():
            if not f.empty:
                f.index = pd.to_datetime(f.index).tz_localize(None).normalize()
        return frames

    n = grab([f"{s}.NS" for s in nse], ("Open", "Close"))
    u = grab(list(us) + ["INR=X"], ("Close",))
    nse_close = n["Close"].rename(columns=lambda c: c[:-3]) if n else pd.DataFrame()
    nse_open = n["Open"].rename(columns=lambda c: c[:-3]) if n else pd.DataFrame()
    uc = u["Close"] if u else pd.DataFrame()
    fx = uc.pop("INR=X") if "INR=X" in uc else pd.Series(dtype=float)
    return {"nse_close": nse_close.dropna(how="all"), "nse_open": nse_open.dropna(how="all"),
            "us_close": uc.dropna(how="all"), "usdinr": fx.dropna()}


def _prev_us(us: pd.Series, india_dates: pd.DatetimeIndex) -> pd.Series:
    """For each Indian date, the US return of the last US session that closed before it (strictly earlier date)."""
    r = us.dropna().pct_change().dropna() * 100
    left = pd.DataFrame({"d": india_dates}).sort_values("d")
    right = pd.DataFrame({"d": r.index, "us": r.to_numpy()}).sort_values("d")
    m = pd.merge_asof(left, right, on="d", allow_exact_matches=False, direction="backward")
    return pd.Series(m["us"].to_numpy(), index=pd.DatetimeIndex(m["d"]))


def pair_stats(nse_close: pd.Series, nse_open: pd.Series, us_close: pd.Series, relation: str,
               usdinr: pd.Series | None = None, days: int = 250) -> dict | None:
    c = nse_close.dropna()
    if len(c) < 60 or us_close.dropna().shape[0] < 60:
        return None
    ret = (c.pct_change() * 100).dropna()
    o = nse_open.reindex(c.index)
    gap = ((o / c.shift() - 1) * 100).dropna()
    us_prev = _prev_us(us_close, ret.index)
    df = pd.DataFrame({"ret": ret, "gap": gap.reindex(ret.index), "us_prev": us_prev}).dropna().tail(days)
    us_r = (us_close.dropna().pct_change() * 100).dropna()
    same = pd.concat([ret, us_r], axis=1, join="inner").tail(days)
    if len(df) < 40:
        return None
    lead = float(df["ret"].corr(df["us_prev"]))
    gcorr = float(df["gap"].corr(df["us_prev"]))
    var = float(df["us_prev"].var())
    beta = float(df["ret"].cov(df["us_prev"]) / var) if var else np.nan
    gbeta = float(df["gap"].cov(df["us_prev"]) / var) if var else np.nan
    # agreement: share of big US moves (|move| > 1%) followed by an Indian move in the same direction
    big = df[df["us_prev"].abs() > 1]
    agree = float((np.sign(big["us_prev"]) == np.sign(big["ret"])).mean() * 100) if len(big) >= 8 else np.nan
    last_us_date = us_r.index[-1]
    last_us = float(us_r.iloc[-1])
    out = {"same_corr": float(same.iloc[:, 0].corr(same.iloc[:, 1])) if len(same) > 40 else np.nan,
           "lead_corr": lead, "gap_corr": gcorr, "beta": beta, "gap_beta": gbeta, "agree": agree,
           "n": int(len(df)), "last_us": last_us, "last_us_date": last_us_date.date(),
           "implied": beta * last_us if not np.isnan(beta) else np.nan,
           "implied_gap": gbeta * last_us if not np.isnan(gbeta) else np.nan,
           "nse_last_date": c.index[-1].date(), "nse_chg": float(ret.iloc[-1]),
           "already_in": c.index[-1] > last_us_date, "adr_z": np.nan, "adr_prem": np.nan}
    if relation == "ADR" and usdinr is not None and not usdinr.empty:
        j = pd.concat([us_close.dropna(), usdinr, c], axis=1, join="inner").dropna()
        j.columns = ["adr", "fx", "nse"]
        if len(j) > 70:
            lr = np.log(j["adr"] * j["fx"] / j["nse"])
            w = lr.tail(60)
            out["adr_z"] = float((lr.iloc[-1] - w.mean()) / w.std()) if w.std() > 0 else np.nan
            out["adr_prem"] = float((np.exp(lr.iloc[-1] - w.mean()) - 1) * 100)
    return out


def table(data: dict, pairs: list[tuple[str, str, str, str]]) -> pd.DataFrame:
    rows = []
    nc, no, uc, fx = data["nse_close"], data["nse_open"], data["us_close"], data["usdinr"]
    for s, t, rel, why in pairs:
        if s not in nc or t not in uc:
            continue
        st_ = pair_stats(nc[s], no[s] if s in no else nc[s], uc[t], rel, fx)
        if st_ is None:
            continue
        rows.append({"NSE": s, "US": t, "Relation": rel, "Why": why, **st_})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["signal"] = [
        ("up" if imp > 0 else "down") if (abs(lead) >= MIN_LEAD and abs(imp) >= IMPLIED_FLAG and not done) else ""
        for lead, imp, done in zip(df["lead_corr"], df["implied"].fillna(0), df["already_in"])]
    return df.sort_values("lead_corr", ascending=False).reset_index(drop=True)


def series(data: dict, s: str, t: str) -> pd.DataFrame:
    """One year of both legs rebased to 100 (US shifted to the Indian session it feeds into)."""
    c = data["nse_close"][s].dropna().tail(251)
    u = data["us_close"][t].dropna()
    u = u[u.index >= c.index[0] - pd.Timedelta(days=5)]
    df = pd.concat([c.rename("nse"), u.rename("us")], axis=1).sort_index().ffill().dropna()
    return df / df.iloc[0] * 100
