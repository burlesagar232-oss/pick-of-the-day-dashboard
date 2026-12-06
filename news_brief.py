"""Turn Moneycontrol (local) and Investing.com (global) headlines into a short brief of what matters for
Indian stocks. Rule-based: each headline is checked against themes (crude, RBI, Fed, dollar/rupee, gold,
US tech, China/metals, ...) and against NSE F&O company names, then given a direction from the words it
uses (rises / falls, hike / cut, beats / misses ...). It is an automated keyword reading, not analysis.
"""

from __future__ import annotations

import re

import pandas as pd

UP_WORDS = (r"rise|rises|rising|rose|surge|surges|surged|jump|jumps|jumped|gain|gains|gained|rally|rallies|"
            r"rallied|soar|soars|soared|climb|climbs|climbed|record high|52-week high|beat|beats|upgrade|"
            r"upgraded|buy|accumulate|outperform|wins|win|bags|secures|order|orders|approval|approves|"
            r"approved|profit rises|strong|boost|boosts|higher|up \d|extends gains|rebound|rebounds|recover")
DOWN_WORDS = (r"fall|falls|falling|fell|drop|drops|dropped|slump|slumps|slumped|plunge|plunges|plunged|"
              r"sink|sinks|sank|slide|slides|slid|tumble|tumbles|tumbled|crash|crashes|decline|declines|"
              r"declined|lower|loss|losses|miss|misses|downgrade|downgraded|sell|reduce|underperform|"
              r"cut|cuts|probe|ban|banned|penalty|fine|default|grounds|grounded|weak|weaker|slows|slowdown|"
              r"stress|fears|warning|warns|selloff|sell-off|outflow|outflows|down \d|52-week low|lowest")


def tone(text: str) -> int:
    t = text.lower()
    up = len(re.findall(rf"\b(?:{UP_WORDS})\b", t))
    dn = len(re.findall(rf"\b(?:{DOWN_WORDS})\b", t))
    return (up > dn) - (dn > up)


# theme: (pattern, sectors helped when the theme's driver goes UP, sectors hurt when it goes UP, weight)
# The headline's tone says whether the driver went up (+1) or down (-1); effects flip when it went down.
THEMES = {
    "Crude oil": (r"\b(crude|oil prices?|brent|wti|opec)\b",
                  "ONGC, Oil India, Reliance (upstream)",
                  "OMCs (BPCL, HPCL, IOC), IndiGo, paints, tyres, chemicals", 3),
    "RBI / rates": (r"\b(rbi|repo|monetary policy|rate hike|rate cut|mpc)\b",
                    "Bank deposits, defensives (pharma, FMCG)",
                    "Banks, NBFCs, housing finance, realty, autos", 3),
    "Fed / US yields": (r"\b(fed|federal reserve|fomc|powell|warsh|treasury yields?|us yields?|10-year)\b",
                        "Dollar earners (IT, pharma exporters)",
                        "FII-heavy large caps, banks, emerging-market flows", 3),
    "Dollar / rupee": (r"\b(dollar|rupee|usd/inr|forex|dxy)\b",
                       "IT services, pharma exporters, textiles",
                       "OMCs, airlines, electronics importers, firms with dollar debt", 2),
    "Gold / silver": (r"\b(gold|silver|bullion)\b",
                      "Muthoot, Manappuram, MCX, Hindustan Zinc",
                      "Jewellery volumes (Titan, Kalyan)", 2),
    "US tech / AI": (r"\b(nvidia|microsoft|apple|google|alphabet|amazon|openai|salesforce|ai|chip|chips|semiconductor|tech)\b",
                     "Indian IT and ER&D (Infosys, TCS, Cyient, LTTS)", "", 2),
    "China / metals": (r"\b(china|chinese|steel|aluminium|aluminum|copper|iron ore|metal|metals)\b",
                       "Tata Steel, JSW Steel, Hindalco, Vedanta, NMDC", "", 2),
    "FII / flows": (r"\b(fii|fpi|foreign investors?|foreign portfolio|outflows?|inflows?)\b",
                    "Large caps, Nifty, Bank Nifty", "", 3),
    "Inflation / data": (r"\b(cpi|inflation|gdp|jobs report|payrolls|jobless|pmi|gst collections?)\b",
                         "Broad market (better growth / softer inflation)", "", 2),
    "Monsoon / rural": (r"\b(monsoon|rabi|kharif|tractor|rural)\b",
                        "FMCG, tractors, two-wheelers, fertilisers", "", 1),
    "IPO / listings": (r"\b(ipo|listing|anchor investors?|price band)\b", "Primary market sentiment", "", 1),
    "Brokerage calls": (r"\b(target of rs|target price|buy .*; target|motilal|kotak institutional|jefferies|"
                        r"morgan stanley|goldman|nomura|clsa|prabhudas)\b", "", "", 2),
    "Geopolitics": (r"\b(war|attack|attacks|missile|sanction|sanctions|hormuz|tariff|tariffs|trade deal)\b",
                    "Defence, oil producers (on supply risk)", "Airlines, OMCs, broad market risk appetite", 2),
    "Europe": (r"\b(ecb|lagarde|europe|european|eurozone|euro stoxx|dax|ftse|germany|german|uk|britain)\b",
               "IT/ER&D with European clients (Cyient, LTTS, Tata Elxsi), auto parts (Motherson, Sona)", "", 1),
    "Banks / NBFCs": (r"\b(bank|banks|banking|nbfc|lender|lenders|loan|loans|credit|deposit|sbi|hdfc bank|icici)\b",
                      "SBI, HDFC Bank, ICICI Bank, Axis, Bajaj Finance, Shriram Finance", "", 2),
    "Autos": (r"\b(auto|autos|car|cars|vehicle|vehicles|ev|two-wheeler|maruti|mahindra|tata motors|hyundai|sales volume)\b",
              "Maruti, M&M, Tata Motors, TVS, Bajaj Auto, Eicher", "", 2),
    "Pharma / healthcare": (r"\b(pharma|drug|drugs|usfda|fda|hospital|hospitals|healthcare|medtech)\b",
                            "Sun Pharma, Dr. Reddy's, Cipla, Max Healthcare, Apollo Hospitals", "", 2),
    "Realty": (r"\b(realty|real estate|housing|home loan|property|developer)\b",
               "DLF, Godrej Properties, Oberoi, Prestige, LIC Housing Finance", "", 2),
    "FMCG / consumer": (r"\b(fmcg|consumer|consumption|demand|retail|ac makers?|air conditioners?|durables)\b",
                        "HUL, ITC, Nestle, Voltas, Blue Star, Havells", "", 1),
    "Capital goods / defence / infra": (r"\b(defence|defense|infra|infrastructure|capex|railway|railways|power|"
                                        r"energy storage|transmission|contract|orders?)\b",
                                        "L&T, BEL, HAL, Siemens, Tata Power, NTPC, RVNL", "", 2),
    "IT services": (r"\b(it services|infosys|tcs|wipro|hcltech|tech mahindra|cyient|ltts|deal win|outsourcing)\b",
                    "Infosys, TCS, Wipro, HCLTech, Cyient, LTTS", "", 2),
    "Aviation": (r"\b(airline|airlines|aviation|spicejet|indigo|air india|flights?)\b",
                 "IndiGo (InterGlobe), SpiceJet", "", 1),
}
# For these themes a rising driver is bad for most Indian stocks, so the overall effect is inverted.
INVERSE_THEMES = {"Crude oil", "RBI / rates", "Fed / US yields", "Dollar / rupee"}


GENERIC = {"BANK", "POWER", "STEEL", "CEMENT", "FINANCE", "OIL", "GAS", "ENERGY", "CAPITAL", "INDUSTRIES",
           "MOTORS", "HOUSING", "FINANCIAL SERVICES", "LIFE INSURANCE", "PETROLEUM"}


def _company_index(unds: pd.DataFrame | None, pick_kw: dict[str, list[str]] | None = None
                   ) -> list[tuple[str, re.Pattern]]:
    """(symbol, pattern) for F&O companies and today's picks: matches the cleaned company name, the NSE
    symbol, or the pick's keywords from picks.json."""
    out = []
    for sym, kws in (pick_kw or {}).items():
        alts = [re.escape(k) for k in kws if len(k) >= 3]
        if alts:
            out.append((sym, re.compile(rf"(?<![\w-])(?:{'|'.join(alts)})(?![\w-])")))
    done = {s for s, _ in out}  # picks without own keywords fall back to F&O name matching
    if unds is None or unds.empty:
        return out
    for sym, name, typ in unds[["underlying", "name", "type"]].itertuples(index=False):
        if typ == "INDEX" or sym in done:
            continue
        clean = re.sub(r"\b(LIMITED|LTD|INDIA|CORPORATION|CORP|COMPANY|CO|OF|THE|AND|&)\b\.?", " ", str(name).upper())
        clean = " ".join(clean.split())
        alts = []
        if len(clean) >= 4 and clean not in GENERIC:
            alts.append(re.escape(clean.title()))
        if len(sym) >= 4 and sym.isalpha():
            alts.append(re.escape(sym))
        if alts:
            out.append((sym, re.compile(rf"(?<![\w-])(?:{'|'.join(alts)})(?![\w-])", re.I if len(clean) >= 6 else 0)))
    return out


def build_brief(local: pd.DataFrame, glob: pd.DataFrame, unds: pd.DataFrame | None = None,
                picks: dict[str, list[str]] | None = None) -> dict:
    """picks: {NSE symbol: [keywords]} for today's picks.
    Return {'items', 'sectors' (theme cards), 'stocks', 'takeaway'}."""
    picks = picks or {}
    frames = []
    if local is not None and not local.empty:
        frames.append(local.assign(scope="India"))
    if glob is not None and not glob.empty:
        frames.append(glob.assign(scope="Global"))
    if not frames:
        return {"items": pd.DataFrame(), "sectors": pd.DataFrame(), "stocks": pd.DataFrame(),
                "takeaway": "No headlines loaded."}
    df = pd.concat(frames, ignore_index=True).drop_duplicates("title")
    comps = _company_index(unds, picks)

    rows = []
    for r in df.itertuples():
        text = f"{r.title}"
        tn = tone(text)
        themes = [t for t, (pat, *_r) in THEMES.items() if re.search(pat, text, re.I)]
        stocks = [s for s, pat in comps if pat.search(text)]
        score = sum(THEMES[t][3] for t in themes) + 2 * len(stocks) + 3 * sum(s in picks for s in stocks)
        if r.scope == "India":
            score += 1
        if not themes and not stocks:
            continue
        effects = []
        for t in themes:
            _, helped, hurt, _w = THEMES[t]
            if t == "Brokerage calls":
                continue
            if tn > 0:
                if helped:
                    effects.append(("up", helped))
                if hurt:
                    effects.append(("down", hurt))
            elif tn < 0:
                if helped:
                    effects.append(("down", helped))
                if hurt:
                    effects.append(("up", hurt))
            else:
                effects.append(("watch", helped or hurt))
        for s in stocks:
            effects.append(("up" if tn > 0 else "down" if tn < 0 else "watch", s + (" ★" if s in picks else "")))
        rows.append({"title": r.title, "link": r.link, "feed": r.feed, "scope": r.scope,
                     "published": getattr(r, "published", ""), "tone": tn, "themes": themes,
                     "stocks": stocks, "effects": effects, "score": score})
    items = pd.DataFrame(rows)
    if items.empty:
        return {"items": items, "sectors": pd.DataFrame(), "stocks": pd.DataFrame(),
                "takeaway": "No market-moving themes found in the latest headlines."}
    items = items.sort_values("score", ascending=False).reset_index(drop=True)

    # Theme cards: brief from the top headlines, direction for Indian stocks, who is affected, importance
    items["ts"] = pd.to_datetime(items["published"], errors="coerce", utc=True, format="mixed")
    th = []
    for t in THEMES:
        sub = items[items["themes"].apply(lambda x: t in x)]
        if sub.empty:
            continue
        net = int(sub["tone"].sum())
        india = -net if t in INVERSE_THEMES else net
        direction = "Positive" if india > 0 else "Negative" if india < 0 else "Mixed"
        both = sub["scope"].nunique() > 1
        recent = sub["ts"].max()
        importance = int(sub["score"].sum() + 3 * both + min(len(sub), 10))
        stocks_hit = sorted({s for x in sub["stocks"] for s in x})
        pick_hit = [s for s in stocks_hit if s in picks]
        helped, hurt = THEMES[t][1], THEMES[t][2]
        if t in INVERSE_THEMES:
            affected = (f"If the driver rose: {hurt} lose; {helped} gain" if net > 0 else
                        f"If the driver fell: {hurt} gain; {helped} lose" if net < 0 else
                        f"Gainers if it rises: {helped}. Losers: {hurt}")
        else:
            affected = helped or hurt
        th.append({"theme": t, "direction": direction, "headlines": len(sub), "importance": importance,
                   "both_sources": both, "latest": recent,
                   "brief": [x for x in sub.sort_values("score", ascending=False)["title"].head(2)],
                   "affected": affected, "stocks": stocks_hit, "picks": pick_hit,
                   "links": [(x.title, x.link, "Moneycontrol" if x.scope == "India" else "Investing.com")
                             for x in sub.sort_values("score", ascending=False).head(3).itertuples()]})
    sectors = pd.DataFrame(th).sort_values("importance", ascending=False).reset_index(drop=True) if th else pd.DataFrame()

    st_rows = {}
    for it in items.itertuples():
        for s in it.stocks:
            d = st_rows.setdefault(s, {"symbol": s, "pick": s in picks, "headlines": 0, "net tone": 0,
                                       "latest headline": it.title, "link": it.link})
            d["headlines"] += 1
            d["net tone"] += it.tone
    stocks = pd.DataFrame(st_rows.values())
    if not stocks.empty:
        stocks["read"] = stocks["net tone"].map(lambda v: "Positive" if v > 0 else "Negative" if v < 0 else "Mixed")
        stocks = stocks.sort_values(["pick", "headlines"], ascending=[False, False])
    return {"items": items, "sectors": sectors, "stocks": stocks, "takeaway": takeaway(sectors)}


def takeaway(sectors: pd.DataFrame) -> str:
    if sectors.empty:
        return "No market-moving themes found in the latest headlines."
    top = sectors.head(6)
    pos = [r.theme for r in top.itertuples() if r.direction == "Positive"]
    neg = [r.theme for r in top.itertuples() if r.direction == "Negative"]
    parts = []
    if neg:
        parts.append("headwinds from " + ", ".join(neg))
    if pos:
        parts.append("support from " + ", ".join(pos))
    mood = ("Mixed tone" if pos and neg else "Cautious tone" if neg else "Constructive tone" if pos
            else "No clear direction")
    return f"{mood} for Indian stocks: " + ("; ".join(parts) if parts else
                                            "top themes are " + ", ".join(top["theme"].head(3))) + "."
