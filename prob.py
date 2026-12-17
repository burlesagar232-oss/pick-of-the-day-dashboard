"""Probability that a pick of the day moves in its bias direction, with the reasons behind it.

P(move in bias direction) is built from two things:
  prior      the win-rate plan's confidence score (pages_edge.py, 0-100, starts at 50), mapped gently:
             P = 50% + 0.4 x (confidence - 50), kept between 25% and 75%.
  evidence   the pick scorecard's real outcomes: the share of logged picks that closed (open -> close) in
             their bias direction. Once 30+ scored picks carry a confidence score, picks are binned by
             confidence and each bin's hit rate is used; until then the hit rate of picks with the same
             bias group and the same 30-minute confirmation status is used.
The two are blended with SHRINK pseudo-picks on the prior, so a small sample stays close to the prior:
  P = (hits + SHRINK x prior) / (n + SHRINK)
A research screen, not advice.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd

import edge

SHRINK = 20
MIN_BINNED = 30
BINS = [0, 40, 55, 70, 101]

REASONS = {
    "Trend (20/50-day)": ("The 20- and 50-day moving-average trend points the same way as the bias.",
                          "The 20- and 50-day trend points against the bias."),
    "Global cues": ("Overnight global markets (US, Asia, crude, dollar) favour this side.",
                    "Overnight global markets lean against this side."),
    "Trader setups": ("Classic trader setups (breakouts, pullbacks, reversals) line up with the bias.",
                      "Trader setups point the other way."),
    "Headlines": ("Recent headlines about the stock are positive for the bias.",
                  "Recent headlines work against the bias."),
    "NSE filings": ("Fresh NSE filings (results, orders, buybacks) support the bias.",
                    "Fresh NSE filings work against the bias."),
    "Block/bulk deals": ("Block or bulk deals show big money moving the bias way.",
                         "Block or bulk deals show big money moving against the bias."),
    "Priced in": ("", "The stock already moved a lot in the bias direction (gap or run-up), so part of the move "
                      "may be priced in."),
    "Confirmation": ("The first 30 minutes confirmed the bias (price, VWAP and volume checks).",
                     "The first 30 minutes did not confirm the bias."),
    "Market mood": ("The market mood (VIX, GIFT Nifty gap, FII flows) favours this side.",
                    "The market mood (VIX, GIFT Nifty gap, FII flows) leans against this side."),
    "F&O": ("F&O positioning (open interest buildup, PCR, max pain) supports the bias.",
            "F&O positioning (open interest, PCR, max pain) works against the bias."),
    "Seasonality": ("This stock has tended to move this way at this time of year / month.",
                    "Seasonality has tended to go the other way."),
    "Track record": ("Picks like this (same sector / bias) have done well on the scorecard.",
                     "Picks like this (same sector / bias) have kept losing on the scorecard."),
}


def _outcomes(records: list[dict]) -> pd.DataFrame:
    rows = []
    for r in records:
        if r.get("result") != "done" or not r.get("open") or not r.get("close"):
            continue
        d = edge.direction_of(r.get("bias", ""))
        if not d and r.get("conf_side"):
            d = 1 if str(r["conf_side"]).lower().startswith(("long", "up")) else -1
        if not d:
            continue
        rows.append({"hit": (r["close"] - r["open"]) * d > 0, "confidence": r.get("confidence"),
                     "group": edge.bias_group(r.get("bias", "")), "confirm": r.get("confirm") or "-"})
    return pd.DataFrame(rows)


def prior(conf: float) -> float:
    return min(0.75, max(0.25, 0.5 + 0.004 * (conf - 50)))


def model(records: list[dict]) -> dict:
    return {"o": _outcomes(records)}


def probability(m: dict, conf: float, bias: str, confirm: str) -> dict:
    """Returns {"p", "prior", "n", "hits", "basis"}."""
    o = m["o"]
    p0 = prior(conf)
    sub, basis = pd.DataFrame(), "no scored picks yet"
    if not o.empty:
        withc = o[o["confidence"].notna()]
        if len(withc) >= MIN_BINNED:
            b = pd.cut([conf], BINS, right=False)[0]
            sub = withc[pd.cut(withc["confidence"], BINS, right=False) == b]
            basis = f"scored picks with confidence {b.left:g}-{b.right - 1:g}"
        else:
            g = edge.bias_group(bias)
            sub = o[(o["group"] == g) & (o["confirm"] == confirm)]
            basis = f"{g} picks whose 30-minute check was '{confirm}'"
            if len(sub) < 5:
                sub = o[o["group"] == g]
                basis = f"all {g} picks"
    n, hits = int(len(sub)), int(sub["hit"].sum()) if len(sub) else 0
    p = (hits + SHRINK * p0) / (n + SHRINK)
    return {"p": p, "prior": p0, "n": n, "hits": hits, "basis": basis}


def provisional(now: dt.datetime, window: int = edge.CONFIRM_MIN) -> bool:
    end = (dt.datetime.combine(now.date(), edge.OPEN) + dt.timedelta(minutes=window)).time()
    return now.time() < end


def badge(pr: dict, prov: bool) -> str:
    return f"P(bias move) {pr['p'] * 100:.0f}%" + (" (provisional)" if prov else "")


def explain(st, sym: str, row: dict, dd: dict, pr: dict, prov: bool) -> None:
    """Render the explanation (call inside st.popover / st.expander)."""
    side = row.get("Side") or "-"
    st.markdown(f"**{sym}: {pr['p'] * 100:.0f}% chance of moving in the bias direction** ({row.get('Bias', '')}"
                f"{', side ' + side if side not in ('-', None) else ''})" + (" · provisional until 09:45" if prov else ""))
    st.caption(f"How: the confidence score {row.get('Confidence')} maps to a starting estimate of "
               f"{pr['prior'] * 100:.0f}%. That is blended with the real record of {pr['basis']}: "
               f"{pr['hits']} of {pr['n']} closed in their bias direction. With {pr['n']} picks the record counts "
               f"as {pr['n']} votes against {SHRINK} for the starting estimate, so the result stays near it "
               "until the scorecard grows.")
    if dd.get("breakdown"):
        st.markdown("**What moved the score** (from 50)")
        for k, v in dd["breakdown"]:
            good, bad = REASONS.get(k, ("Supports the bias.", "Works against the bias."))
            st.markdown(f"- **{k} {v:+.0f}**: {good if v > 0 else bad or good}")
    else:
        st.caption("No factor moved the score yet (it starts at 50).")
    notes = []
    if dd.get("top_h"):
        notes.append(f"Headline: {dd['top_h']}")
    notes += (dd.get("f_notes") or []) + (dd.get("dl_notes") or []) + ([dd["pi"]] if dd.get("pi") else [])
    notes += (dd.get("fo") or {}).get("notes", []) + (dd.get("sea") or {}).get("notes", []) + (dd.get("h_notes") or [])
    cf = dd.get("cf")
    if cf is not None:
        notes += [f"30-minute check: {cf.status}"] + list(cf.notes or [])
    if notes:
        st.markdown("**Details**")
        for n in notes[:12]:
            st.caption(f"- {n}")
    why = (dd.get("p") or {}).get("why") or []
    if why:
        st.markdown("**Research reasons**")
        for w in why:
            st.caption(f"- {w}")
    pairs = row.get("Pairs check")
    if pairs:
        st.caption(f"Pair stocks (US-listed and NSE): {pairs}.")
    st.caption("A probability from a small, early sample, not a forecast or advice.")
