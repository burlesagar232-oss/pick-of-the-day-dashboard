"""Market wiring shared by the dashboard and the 15-minute live re-score job."""

# How each overseas region usually feeds through to Indian shares. Indices are fetched live from Yahoo;
# each "link" maps one driver index to the Indian sectors and NSE names that tend to follow it.
# inverse=True means a rise in the driver is bad for those Indian shares (VIX, bond yields).
REGIONS = {
    "US": {
        "indices": {"Dow Jones": "^DJI", "S&P 500": "^GSPC", "Nasdaq": "^IXIC"},
        "timing": "Closes 2:30 AM IST, so it sets GIFT Nifty and the Indian open.",
        "links": [
            ("^IXIC", False, "IT services and ER&D (US tech spending)",
             ["INFY", "TCS", "WIPRO", "HCLTECH", "CYIENT", "LTTS", "KPITTECH"]),
            ("^GSPC", False, "FII-heavy large caps (risk appetite)",
             ["HDFCBANK", "ICICIBANK", "RELIANCE", "BHARTIARTL"]),
            ("^TNX", True, "Banks, NBFCs and realty (US yields pull FII money out)",
             ["SBIN", "BAJFINANCE", "DLF", "GODREJPROP"]),
            ("^VIX", True, "High-beta stocks (US fear gauge)", ["MCX", "ANGELONE", "TATASTEEL"]),
        ],
    },
    "Europe": {
        "indices": {"Euro Stoxx 50": "^STOXX50E", "DAX": "^GDAXI", "FTSE 100": "^FTSE", "CAC 40": "^FCHI"},
        "timing": "Trades during the Indian afternoon; moves Indian stocks after about 1:30 PM IST.",
        "links": [
            ("^STOXX50E", False, "IT and ER&D with European clients",
             ["CYIENT", "LTTS", "TATAELXSI", "INFY"]),
            ("^GDAXI", False, "Autos and auto parts (German car demand, JLR)",
             ["TMCV", "MOTHERSON", "SONACOMS", "BHARATFORG"]),
            ("^FTSE", False, "Metals and miners (FTSE is miner-heavy)",
             ["VEDL", "HINDALCO", "TATASTEEL"]),
        ],
    },
    "Asia": {
        "indices": {"Nikkei 225": "^N225", "Hang Seng": "^HSI", "Shanghai": "000001.SS",
                    "KOSPI": "^KS11", "Taiwan": "^TWII"},
        "timing": "Opens before India (5:30–7:15 AM IST), so it is the freshest cue at 9:15 AM.",
        "links": [
            ("000001.SS", False, "Metals (China steel and aluminium demand)",
             ["TATASTEEL", "JSWSTEEL", "HINDALCO", "VEDL", "NMDC"]),
            ("^HSI", False, "EM risk appetite (FII flows across Asia)",
             ["HDFCBANK", "ICICIBANK", "RELIANCE"]),
            ("^KS11", False, "Electronics and components (Korea/Taiwan chip cycle)",
             ["DIXON", "AMBER", "KAYNES"]),
            ("^N225", False, "Autos with Japanese parents (Suzuki, Honda, Toyota)",
             ["MARUTI", "HEROMOTOCO"]),
        ],
    },
}
EXTRA_TICKERS = {"US VIX": "^VIX", "US 10Y yield": "^TNX"}

# Moneycontrol articles from Google News RSS (used when Moneycontrol's own RSS refuses the request).
# Override with live.news_feeds_fallback in picks.json.
_GN = "https://news.google.com/rss/search?hl=en-IN&gl=IN&ceid=IN:en&q=site:moneycontrol.com/news/business"
MC_FALLBACK_FEEDS = {
    "Moneycontrol – Markets": _GN + "/markets+when:1d",
    "Moneycontrol – Stocks & brokerage calls": _GN + "/stocks+when:1d",
    "Moneycontrol – Economy & RBI": _GN + "/economy+when:1d",
    "Moneycontrol – Business": _GN + "+when:1d",
    "Moneycontrol – IPOs": _GN + "/ipo+when:2d",
    "Moneycontrol – Earnings": _GN + "/earnings+when:2d",
}

# Investing.com public RSS feeds for international news. Override with live.intl_news_feeds in picks.json.
INTL_FEEDS = {
    "Investing.com – Stock market": "https://www.investing.com/rss/news_25.rss",
    "Investing.com – Economy": "https://www.investing.com/rss/news_14.rss",
    "Investing.com – Economic indicators": "https://www.investing.com/rss/news_95.rss",
    "Investing.com – Commodities & futures": "https://www.investing.com/rss/news_11.rss",
    "Investing.com – Forex": "https://www.investing.com/rss/news_1.rss",
}
# Headline keywords that tie international news to each region card.
REGION_NEWS_KW = {
    "US": ["Fed", "Federal Reserve", "Powell", "Wall Street", "S&P", "Nasdaq", "Dow", "Treasury", "Treasuries",
           "U.S.", "US", "payrolls", "jobs report", "jobless", "Nvidia", "Apple", "Microsoft", "Salesforce",
           "Tesla", "Bessent"],
    "Europe": ["ECB", "Lagarde", "Europe", "European", "euro", "eurozone", "DAX", "FTSE", "Stoxx", "Germany",
               "German", "France", "French", "UK", "Britain", "BoE", "Bank of England"],
    "Asia": ["China", "Chinese", "Beijing", "yuan", "PBOC", "Japan", "Japanese", "yen", "BOJ", "Nikkei",
             "Hang Seng", "Hong Kong", "Korea", "KOSPI", "Taiwan", "Asia", "Asian", "Suzuki", "Katayama"],
}
