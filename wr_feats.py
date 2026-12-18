import numpy as np, pandas as pd

def confirm(D, d):
    """Mirror of edge._check_side + grade for direction d (array). Returns status array and checks."""
    o, last, vw, pc = D['open'].to_numpy(), D['px'].to_numpy(), D['vwap'].to_numpy(), D['pc'].to_numpy()
    lw, hw = D['lw'].to_numpy(), D['hw'].to_numpy()
    gap = (o / pc - 1) * 100
    vwap_ok = np.where(d > 0, last > vw, last < vw)
    up = np.where(gap > 0.25, (lw > pc) & (last >= o * 0.997), last > o)
    dn = np.where(gap < -0.25, (hw < pc) & (last <= o * 1.003), last < o)
    gap_ok = np.where(d > 0, up, dn)
    vol_ok = D['volw'].to_numpy() >= D['avgvol'].to_numpy() * 0.20
    allok = vwap_ok & gap_ok & vol_ok
    n_ok = vwap_ok.astype(int) + gap_ok.astype(int) + vol_ok.astype(int)
    status = np.where(~vwap_ok, 'Not', np.where(allok, 'Confirmed', np.where(n_ok >= 2, 'Partly', 'Not')))
    return status, vwap_ok, gap_ok, vol_ok

def features(D, d):
    d = np.asarray(d, float)
    A = D['atr'].to_numpy(); px = D['px'].to_numpy(); o = D['open'].to_numpy(); pc = D['pc'].to_numpy()
    F = pd.DataFrame(index=D.index)
    F['gap'] = d * (o - pc) / A
    F['drive'] = d * (px - o) / A
    F['move'] = d * (px - pc) / A
    F['vwap_dist'] = d * (px - D['vwap'].to_numpy()) / A
    rngw = (D['hw'] - D['lw']).to_numpy()
    F['or_pos'] = np.where(rngw > 0, np.where(d > 0, px - D['lw'].to_numpy(), D['hw'].to_numpy() - px) / np.where(rngw > 0, rngw, 1), 0.5)
    F['or_width'] = rngw / A
    F['vol_share'] = D['volw'].to_numpy() / D['avgvol'].to_numpy()
    n30 = (D['n_c'] / D['n_o'] - 1).to_numpy() * 100
    F['nifty_dir'] = d * n30
    F['nifty_gap'] = d * (D['n_o'] / D['n_pc'] - 1).to_numpy() * 100
    F['rs_nifty'] = d * ((px / o - 1) * 100 - n30)
    F['rs_nifty_pc'] = d * ((px / pc - 1) * 100 - (D['n_c'] / D['n_pc'] - 1).to_numpy() * 100)
    F['sector_dir'] = d * (D['s_c'] / D['s_o'] - 1).to_numpy() * 100
    F['rs_sector'] = d * ((px / o - 1) * 100) - F['sector_dir']
    F['trend'] = d * (pc - D['ema20'].to_numpy()) / A
    F['ema_stack'] = d * (D['ema20'] - D['ema50']).to_numpy() / A
    F['ret1'] = d * (pc - D['ppc'].to_numpy()) / A
    F['ret5'] = d * (pc - D['c5'].to_numpy()) / A
    prng = (D['ph'] - D['pl']).to_numpy()
    F['clv'] = np.where(prng > 0, np.where(d > 0, pc - D['pl'].to_numpy(), D['ph'].to_numpy() - pc) / np.where(prng > 0, prng, 1), 0.5)
    F['nr7'] = D['nr7'].to_numpy(); F['inside'] = D['inside'].to_numpy()
    F['atr_pct'] = A / pc * 100
    F['vix'] = D['vix'].to_numpy()
    F['dist_hi20'] = np.where(d > 0, (D['hi20'].to_numpy() - px), (px - D['lo20'].to_numpy())) / A   # room to the 20-day extreme
    F['dow'] = pd.to_datetime(D['date']).dt.dayofweek.to_numpy()
    st, v, g, vo = confirm(D, d)
    F['confirm'] = st; F['vwap_ok'] = v; F['gap_ok'] = g; F['vol_ok'] = vo
    return F
