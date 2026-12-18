"""Vectorised replay of the dashboard's 2-lot option rules on 5-minute paths (09:45 -> 15:15).
Lot 1: Target 1 or Stop loss 1. Lot 2: Target 2 or Stop loss 1; after Target 1, lot 2's stop moves to the
entry (+lock) from the next candle. Candle touching stop and target = stop. Open lots sold at 15:15 (open of
the 15:15 bar). Premiums: Black-Scholes, 20-day realised vol (x iv_mult), r=6.5%, strike = ATM -/+ itm steps,
monthly expiry (last Tuesday from Sep 2025, last Thursday before), rolled when <= roll days are left.
Costs: Rs 20 per order x 4 + 0.15% of premium traded (+ optional slippage % of premium per side)."""
import datetime as dt, math
from dataclasses import dataclass
import numpy as np, pandas as pd

M = 66   # path bars 09:45 .. 15:10

@dataclass(frozen=True)
class Cfg:
    t1: float = 1.0
    t2: float = 2.0
    sl: float = 1.0
    lock: float = 0.0          # lot-2 stop after T1 = entry + lock x ATR (in the trade's favour)
    itm: int = 1
    roll: int = 7
    time_stop: int | None = None   # path bar index (0 = 09:45) at which both lots exit if T1 not hit
    iv_mult: float = 1.0
    slip_pct: float = 0.0      # % of premium lost per side (bid-ask), on top of charges
    lots: int = 2

def _erf(x):
    # Abramowitz-Stegun 7.1.26 (|error| < 1.5e-7)
    s = np.sign(x); x = np.abs(x)
    t = 1 / (1 + 0.3275911 * x)
    y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-x * x)
    return s * y

def ncdf(x):
    return 0.5 * (1 + _erf(x / math.sqrt(2)))

def bs(S, K, T, vol, call, r=0.065):
    S, K, T, vol = (np.asarray(a, float) for a in (S, K, T, vol))
    T = np.maximum(T, 1e-6)
    sq = vol * np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * vol ** 2) * T) / sq
    d2 = d1 - sq
    c = S * ncdf(d1) - K * np.exp(-r * T) * ncdf(d2)
    p = K * np.exp(-r * T) * ncdf(-d2) - S * ncdf(-d1)
    return np.where(call, c, p)

def strike_step(s):
    s = np.asarray(s, float)
    out = np.full(s.shape, 250.0)
    for lim, st in reversed(((100, 1), (250, 2.5), (500, 5), (1000, 10), (2500, 20), (5000, 50), (10000, 100))):
        out = np.where(s <= lim, st, out)
    return out

def _last_wd(y, m, wd):
    nxt = dt.date(y + (m == 12), m % 12 + 1, 1)
    d = nxt - dt.timedelta(days=1)
    while d.weekday() != wd:
        d -= dt.timedelta(days=1)
    return d

def monthly_expiry(d):
    e = _last_wd(d.year, d.month, 1 if d >= dt.date(2025, 9, 1) else 3)
    if e < d:
        nm = dt.date(d.year + (d.month == 12), d.month % 12 + 1, 1)
        e = _last_wd(nm.year, nm.month, 1 if nm >= dt.date(2025, 9, 1) else 3)
    return e

_EXP = {}
def expiry(d, roll):
    k = (d, roll)
    if k not in _EXP:
        e = monthly_expiry(d)
        if (e - d).days <= roll:
            e = monthly_expiry(e + dt.timedelta(days=1))
        _EXP[k] = e
    return _EXP[k]

def first(mask, m=M):
    a = mask.any(1)
    return np.where(a, mask.argmax(1), m)

def replay(T, H, L, O, d, cfg: Cfg):
    """T: DataFrame rows (px, atr, eod, rv, lot, date) aligned with H/L/O path arrays (N x 66); d: +1/-1 array.
    Returns DataFrame with per-trade results."""
    E = T['px'].to_numpy(float); A = T['atr'].to_numpy(float); d = np.asarray(d, float)
    dc = d[:, None]
    best = np.where(dc > 0, H - E[:, None], E[:, None] - L) / A[:, None]
    worst = np.where(dc > 0, E[:, None] - L, H - E[:, None]) / A[:, None]
    n, m = best.shape
    cols = np.arange(m)[None, :]
    lim = m if cfg.time_stop is None else cfg.time_stop
    i_sl = first(worst >= cfg.sl); i_t1 = first(best >= cfg.t1); i_t2 = first(best >= cfg.t2)
    eod_x = d * (T['eod'].to_numpy(float) - E) / A
    # time stop: exit at open of bar `lim` if T1 not hit before it
    if cfg.time_stop is not None:
        ts_x = d * (O[:, min(lim, m - 1)] - E) / A
    # ---- lot 1 ----
    t1_hit = (i_t1 < i_sl) & (i_t1 < lim)
    sl_hit1 = (i_sl <= i_t1) & (i_sl < lim)
    x1 = np.where(t1_hit, cfg.t1, np.where(sl_hit1, -cfg.sl, eod_x if cfg.time_stop is None else ts_x))
    j1 = np.where(t1_hit, i_t1, np.where(sl_hit1, i_sl, m if cfg.time_stop is None else lim))
    r1 = np.where(t1_hit, 'T1', np.where(sl_hit1, 'SL1', 'EOD' if cfg.time_stop is None else 'TIME'))
    # ---- lot 2 ----
    k = np.where(t1_hit, i_t1, m)
    # phase A (bars <= k): stop sl or T2 (adverse first)
    a_sl = first((worst >= cfg.sl) & (cols <= k[:, None]))
    a_t2 = first((best >= cfg.t2) & (cols <= k[:, None]))
    # phase B (bars > k, only when T1 hit): stop at entry+lock or T2
    b_be = first((worst >= -cfg.lock) & (cols > k[:, None]))
    b_t2 = first((best >= cfg.t2) & (cols > k[:, None]))
    x2 = np.empty(n); j2 = np.empty(n, int); r2 = np.empty(n, object)
    # no T1: same as lot 1 except T2 can't happen before T1 (T2 > T1), so lot2 = lot1 outcome
    nt = ~t1_hit
    x2[nt] = x1[nt]; j2[nt] = j1[nt]; r2[nt] = r1[nt]
    th = t1_hit
    # T2 in the same bar as T1 (or before the trail) -> T2
    aA = th & (a_t2 <= k) & (a_t2 < m)
    x2[aA] = cfg.t2; j2[aA] = a_t2[aA]; r2[aA] = 'T2'
    rest = th & ~aA
    be_first = rest & (b_be <= b_t2) & (b_be < m)
    t2_first = rest & (b_t2 < b_be) & (b_t2 < m)
    none_ = rest & ~be_first & ~t2_first
    x2[be_first] = cfg.lock; j2[be_first] = b_be[be_first]; r2[be_first] = 'BE'
    x2[t2_first] = cfg.t2; j2[t2_first] = b_t2[t2_first]; r2[t2_first] = 'T2'
    x2[none_] = eod_x[none_]; j2[none_] = m; r2[none_] = 'EOD'
    # ---- options ----
    dates = T['date'].to_numpy()
    exp = np.array([expiry(x, cfg.roll) for x in dates])
    base = np.array([dt.datetime.combine(x, dt.time(9, 45)) for x in dates])
    exp_dt = np.array([dt.datetime.combine(e, dt.time(15, 30)) for e in exp])
    yrs = np.array([(e - b).total_seconds() for e, b in zip(exp_dt, base)]) / (365 * 86400)
    t_in = yrs
    t_1 = yrs - j1 * 300 / (365 * 86400)
    t_2 = yrs - j2 * 300 / (365 * 86400)
    call = d > 0
    step = strike_step(E)
    K = np.round(E / step) * step - d * cfg.itm * step
    vol = np.clip(T['rv'].to_numpy(float), 0.15, 1.2) * cfg.iv_mult
    S1, S2 = E + d * A * x1, E + d * A * x2
    p0 = bs(E, K, t_in, vol, call); p1 = bs(S1, K, t_1, vol, call); p2 = bs(S2, K, t_2, vol, call)
    lot = T['lot'].to_numpy(float)
    slip = cfg.slip_pct / 100
    buy = p0 * (1 + slip); s1 = p1 * (1 - slip); s2 = p2 * (1 - slip)
    if cfg.lots == 2:
        pnl = (s1 - buy) * lot + (s2 - buy) * lot
        cost = 4 * 20 + 0.0015 * (2 * p0 + p1 + p2) * lot
        paid = 2 * p0 * lot
    else:
        pnl = (s1 - buy) * lot; cost = 2 * 20 + 0.0015 * (p0 + p1) * lot; paid = p0 * lot
    net = pnl - cost
    return pd.DataFrame({'date': dates, 'sym': T['sym'].to_numpy(), 'd': d, 'x1': x1, 'x2': x2, 'r1': r1, 'r2': r2,
                         'R': x1 + (x2 if cfg.lots == 2 else 0), 'prem': p0, 'paid': paid, 'net': net, 'win': net > 0})

def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)

def stats(r: pd.DataFrame, label=''):
    n = len(r)
    if n == 0:
        return {'label': label, 'trades': 0}
    w = r['win'].sum()
    lo, hi = wilson(w, n)
    s = r.sort_values('date')
    eq = s['net'].cumsum(); dd = (eq - eq.cummax()).min()
    gw, gl = s.loc[s.net > 0, 'net'].sum(), -s.loc[s.net <= 0, 'net'].sum()
    return {'label': label, 'trades': n, 'days': s['date'].nunique(), 'win%': round(100 * w / n, 1),
            'win95lo': round(100 * lo, 1), 'win95hi': round(100 * hi, 1), 'net': round(s['net'].sum()),
            'avg': round(s['net'].mean()), 'avg_win': round(s.loc[s.net > 0, 'net'].mean()) if w else 0,
            'avg_loss': round(s.loc[s.net <= 0, 'net'].mean()) if w < n else 0, 'pf': round(gw / gl, 2) if gl else np.inf,
            'maxdd': round(dd), 'R_avg': round(s['R'].mean(), 3), 'ret_prem%': round(100 * s['net'].sum() / s['paid'].sum(), 2)}
