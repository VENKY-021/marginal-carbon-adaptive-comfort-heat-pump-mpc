"""Closed-loop (receding-horizon) simulation of electro-thermal energy management for the ThermBuild house.
Each hour the controller solves a 24-h linear programme with forecasts available at that time, applies the first
hour, and the 15-min plant model advances with the measured weather, measured internal gains and real grid data.

usage: python 05_simulate.py <controller> [--kappa K] [--house H] [--pv KWP] [--bat KWH] [--period test|cal]
                             [--oracle] [--tag NAME] [--cscale S]
controllers: RBC, MPC-C, MPC-A-F, MPC-M-F, MPC-A-A, AETEM   (A/M = average/marginal carbon, F/A = fixed/adaptive band)
Writes results/runs/<tag>.json and data/processed/runs/<tag>.parquet"""
import argparse, json, os, time, numpy as np, pandas as pd
import scipy.sparse as sp
from scipy.optimize import linprog
from scipy.linalg import expm
from common import PROC, RES, SPLIT, load_json, poa_irradiance, pv_power

ap = argparse.ArgumentParser()
ap.add_argument('ctrl'); ap.add_argument('--kappa', type=float, default=345.0)      # EUR per tonne CO2
ap.add_argument('--house', type=int, default=1); ap.add_argument('--pv', type=float, default=10.0)
ap.add_argument('--bat', type=float, default=10.0); ap.add_argument('--period', default='test')
ap.add_argument('--oracle', action='store_true'); ap.add_argument('--tag', default=None)
ap.add_argument('--cscale', type=float, default=1.0)        # scale of building heat capacity (robustness)
ap.add_argument('--wc', type=float, default=2.0)            # comfort penalty EUR per K h
ap.add_argument('--tlo', type=float, default=20.0)          # lower limit of the fixed band
ap.add_argument('--sigfile', default='signals_hourly.parquet')   # option 1: signals of another grid year
ap.add_argument('--radiator', action='store_true')          # option 2: radiators (heat to air node, higher supply T)
ap.add_argument('--scen', type=int, default=0)              # option 3: scenario (stochastic) MPC, number of scenarios
ap.add_argument('--seed', type=int, default=1)
a = ap.parse_args()
tag = a.tag or a.ctrl
os.makedirs(os.path.join(RES, 'runs'), exist_ok=True); os.makedirs(os.path.join(PROC, 'runs'), exist_ok=True)

# ------------------------------------------------------------------ settings
N = 24                                   # horizon (h)
P_FIX = 0.20                             # EUR/kWh non-energy part of the dynamic household tariff (net of VAT)
VAT = 1.19
P_EXP = 0.0794                           # EUR/kWh feed-in remuneration (EEG, <=10 kWp, partial feed-in, 2025)
ETA = 0.95                               # battery one-way efficiency
SOC_MIN = 0.1
T_FIX = (a.tlo, 25.0)                     # fixed band, EN 16798-1 Cat. II heating season, living spaces
GRID = 30.0                              # kW grid connection limit (also bounds the LP)
T_RBC = 21.0                             # thermostat set point of the rule-based baseline

# ------------------------------------------------------------------ data
m = load_json(f'model_house{a.house}.json'); P = m['params']
Ci, Cm = P['Ci_kWh_K'] * a.cscale, P['Cm_kWh_K'] * a.cscale
Rim, Rio, As, fg = P['Rim_K_kW'], P['Rio_K_kW'], P['As_m2'], P['fgain']
c0, c1 = m['cop']['c0'], m['cop']['c1']; PMAX = m['Pel_max_kW']
Ac = np.array([[-1 / (Ci * Rim) - 1 / (Ci * Rio), 1 / (Ci * Rim)], [1 / (Cm * Rim), -1 / (Cm * Rim)]])
Bc = np.array([[0, 1 / (Ci * Rio), As / Ci, fg / Ci], [1 / Cm, 0, 0, 0]])
if a.radiator:                                              # radiators deliver heat to the room-air node
    Bc[0, 0], Bc[1, 0] = 1 / Ci, 0.0


def tsup(T, rad):
    """Heating-curve supply temperature (C): floor heating 25-35 C, radiators 30-55 C."""
    return np.clip(20 + 0.5 * (20 - T), 25, 35) if not rad else np.clip(20 + 1.0 * (20 - T), 30, 55)


def cop_fn(T):
    """Identified COP; for radiators scaled by the ratio of Carnot COPs at the higher supply temperature."""
    T = np.asarray(T, dtype=float); c = c0 + c1 * T
    if a.radiator:
        carnot = lambda ts: (ts + 273.15) / (ts + 5.0 - T)
        c = c * carnot(tsup(T, True)) / carnot(tsup(T, False))
    return c


def disc(dt):
    M = expm(np.block([[Ac, Bc], [np.zeros((4, 6))]]) * dt)
    return M[:2, :2], M[:2, 2:]
A1, B1 = disc(1.0); A4, B4 = disc(0.25)

tb = pd.read_parquet(os.path.join(PROC, f'tb_house{a.house}_15min.parquet'))
tb['Ig'] = (tb.Ib + tb.Id) / 1000
sig = pd.read_parquet(os.path.join(PROC, a.sigfile))
fc = pd.read_parquet(os.path.join(PROC, 'forecast_hourly.parquet'))
h25 = pd.read_parquet(os.path.join(PROC, 'h25_hourly.parquet'))['base']

if a.period == 'test':
    t0, t1 = SPLIT, tb.index[-1].floor('h') - pd.Timedelta(hours=N + 2)
else:
    t0, t1 = pd.Timestamp('2025-02-08 00:00', tz='UTC'), pd.Timestamp('2025-05-15 00:00', tz='UTC')
hours = pd.date_range(t0, t1, freq='1h')
H = pd.date_range(t0, t1 + pd.Timedelta(hours=N + 1), freq='1h')

# true hourly quantities
tbh = tb.resample('1h').mean().reindex(H).interpolate(limit=4)
pv_true15 = pv_power(poa_irradiance(tb.index, tb.Ib.values, tb.Id.values), tb.Tout.values, a.pv)
pv_true = pd.Series(pv_true15, index=tb.index).resample('1h').mean().reindex(H).fillna(0).values
fch = fc.reindex(H).interpolate(limit=6)
pv_fc = pv_power(poa_irradiance(H, fch.Ib_fc.values, fch.Id_fc.values), fch.Tout_fc.values, a.pv)
base = h25.reindex(H).values
S = sig.reindex(H).interpolate(limit=3)
price_imp = VAT * (S.price.values / 1000 + P_FIX)
gain_true = tbh.gain.values
gain_fc = tbh.gain.shift(24).bfill().values                    # same hour yesterday
Tout_true, Ig_true = tbh.Tout.values, tbh.Ig.values
Tout_fc = fch.Tout_fc.values; Ig_fc = (fch.Ib_fc + fch.Id_fc).values / 1000
if a.oracle:
    pv_fc, gain_fc, Tout_fc, Ig_fc = pv_true, gain_true, Tout_true, Ig_true

# running-mean outdoor temperature (EN 16798-1, alpha = 0.8) from daily means of measured data
dm = tb.Tout.resample('1D').mean()
trm = dm.copy(); trm.iloc[0] = dm.iloc[0]
for i in range(1, len(dm)):
    trm.iloc[i] = 0.2 * dm.iloc[i - 1] + 0.8 * trm.iloc[i - 1]
Trm = trm.reindex(H.floor('D')).values
Trm_x = np.maximum(Trm, 10.0)                                   # horizontally extended below 10 C
lo_ad, hi_ad = 0.33 * Trm_x + 18.8 - 3.0, 0.33 * Trm_x + 18.8 + 3.0
lo_fx, hi_fx = np.full(len(H), T_FIX[0]), np.full(len(H), T_FIX[1])

ctrl = a.ctrl
adaptive = ctrl in ('MPC-A-A', 'AETEM')
LO, HI = (lo_ad, hi_ad) if adaptive else (lo_fx, hi_fx)
use = {'MPC-C': None, 'MPC-A-F': 'avg', 'MPC-A-A': 'avg', 'MPC-M-F': 'mef', 'AETEM': 'mef'}.get(ctrl)
kap = a.kappa / 1e6                                             # EUR per g
sig_fc = {'avg': (S.avg_true if a.oracle else S.avg_fc).values, 'mef': (S.mef_true if a.oracle else S.mef_fc).values}

EBAT = a.bat; PBAT = 0.5 * a.bat
nv = 10 * N
iu, ic, ie, ip, im_, il, ih = [np.arange(k * N, (k + 1) * N) for k in range(7)]
iTi, iTm, iS = np.arange(7 * N, 8 * N), np.arange(8 * N, 9 * N), np.arange(9 * N, 10 * N)


def build(k, x0, s0, Tf, If, Gf, PVf, SGf):
    """LP blocks at hour index k for one disturbance realisation (arrays of length N)."""
    cop = cop_fn(Tf)
    dist = np.c_[Tf, If, Gf]                                    # inputs except Q
    rows, cols, vals, beq = [], [], [], []
    r = 0
    for j in range(N):                                          # power balance
        for col, v in ((ip[j], 1), (im_[j], -1), (iu[j], -1), (ic[j], -1), (ie[j], 1)):
            rows.append(r); cols.append(col); vals.append(v)
        beq.append(base[k + j] - PVf[j]); r += 1
    for j in range(N):                                          # thermal dynamics (2 rows)
        rhs = B1[:, 1:] @ dist[j]
        if j == 0:
            rhs = rhs + A1 @ x0
        for i2, (iT) in enumerate((iTi, iTm)):
            rows.append(r + i2); cols.append(iT[j]); vals.append(1.0)
            rows.append(r + i2); cols.append(iu[j]); vals.append(-B1[i2, 0] * cop[j])
            if j > 0:
                rows += [r + i2, r + i2]; cols += [iTi[j - 1], iTm[j - 1]]; vals += [-A1[i2, 0], -A1[i2, 1]]
        beq += list(rhs); r += 2
    for j in range(N):                                          # battery
        rows += [r, r, r]; cols += [iS[j], ic[j], ie[j]]; vals += [1.0, -ETA, 1 / ETA]
        if j > 0:
            rows.append(r); cols.append(iS[j - 1]); vals.append(-1.0)
        beq.append(s0 if j == 0 else 0.0); r += 1
    Aeq = sp.csr_matrix((vals, (rows, cols)), shape=(r, nv))
    # comfort: -Ti - sl <= -lo ; Ti - sh <= hi  (state j is the temperature at the end of hour j)
    rr = np.r_[np.arange(N), np.arange(N), N + np.arange(N), N + np.arange(N)]
    cc = np.r_[iTi, il, iTi, ih]
    vv = np.r_[-np.ones(N), -np.ones(N), np.ones(N), -np.ones(N)]
    Aub = sp.csr_matrix((vv, (rr, cc)), shape=(2 * N, nv))
    bub = np.r_[-LO[k + 1:k + 1 + N], HI[k + 1:k + 1 + N]]
    sl = slice(k, k + N)
    cost = np.zeros(nv)
    cost[ip] = price_imp[sl]; cost[im_] = -P_EXP
    if use == 'avg':
        cost[ip] += kap * SGf                                   # attributional: imports only
    elif use == 'mef':
        cost[ip] += kap * SGf                                   # consequential: net exchange
        cost[im_] -= kap * SGf
    cost[il] = a.wc; cost[ih] = a.wc
    cost[ic] += 1e-4; cost[ie] += 1e-4
    bnd = [(0, None)] * nv
    for j in range(N):
        bnd[iu[j]] = (0, PMAX); bnd[ic[j]] = (0, PBAT); bnd[ie[j]] = (0, PBAT)
        bnd[ip[j]] = (0, GRID); bnd[im_[j]] = (0, GRID)
        bnd[iTi[j]] = (None, None); bnd[iTm[j]] = (None, None); bnd[iS[j]] = (SOC_MIN * EBAT, EBAT)
    if EBAT == 0:
        for j in range(N):
            bnd[ic[j]] = (0, 0); bnd[ie[j]] = (0, 0); bnd[iS[j]] = (0, 0)
    return Aeq, np.array(beq), Aub, bub, cost, bnd


def lp(cost, Aub, bub, Aeq, beq, bnd):
    """HiGHS; on a numerical failure (status 4) retry with dual simplex, then interior point."""
    global retries
    res = linprog(cost, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=bnd, method='highs')
    for m_ in ('highs-ds', 'highs-ipm'):
        if res.status != 4:
            break
        retries += 1
        res = linprog(cost, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=bnd, method=m_)
    return res


retries = 0


def nominal(k):
    sl = slice(k, k + N)
    sg = sig_fc[use][sl] if use else np.zeros(N)
    return Tout_fc[sl], Ig_fc[sl], gain_fc[sl], pv_fc[sl], sg


def solve(k, x0, s0):
    """Deterministic LP (a.scen == 0) or scenario LP with a shared first hour (a.scen > 0)."""
    if a.scen <= 0:
        Aeq, beq, Aub, bub, cost, bnd = build(k, x0, s0, *nominal(k))
        res = lp(cost, Aub, bub, Aeq, beq, bnd)
        if res.status != 0:
            if fails < 3: print('LP status', res.status, res.message, k, flush=True)
            return None
        z = res.x
        return z[iu[0]], z[ic[0]], z[ie[0]]
    Tf, If, Gf, PVf, SGf = nominal(k)
    hod = hours[k].hour
    starts = rng.choice(pool_starts[hod], size=a.scen - 1, replace=True)
    blocks = [build(k, x0, s0, Tf, If, Gf, PVf, SGf)]                  # scenario 0: the nominal forecast
    for st in starts:                                                  # scenarios 1..S-1: forecast + sampled error day
        e = slice(st, st + N)
        blocks.append(build(k, x0, s0, Tf + err_T[e], np.maximum(If + err_I[e], 0), Gf + err_G[e],
                            np.maximum(PVf + err_PV[e], 0), np.maximum(SGf + err_SG[e], 0)))
    S_ = len(blocks)
    Aeq = sp.block_diag([b[0] for b in blocks], format='csr'); beq = np.concatenate([b[1] for b in blocks])
    Aub = sp.block_diag([b[2] for b in blocks], format='csr'); bub = np.concatenate([b[3] for b in blocks])
    cost = np.concatenate([b[4] for b in blocks]) / S_
    bnd = sum((b[5] for b in blocks), [])
    na = []                                                            # non-anticipativity of the applied hour
    for s_ in range(1, S_):
        for idx in (iu[0], ic[0], ie[0]):
            row = sp.csr_matrix(([1.0, -1.0], ([0, 0], [idx, s_ * nv + idx])), shape=(1, S_ * nv)); na.append(row)
    Aeq = sp.vstack([Aeq] + na, format='csr'); beq = np.r_[beq, np.zeros(len(na))]
    res = lp(cost, Aub, bub, Aeq, beq, bnd)
    if res.status != 0:
        if fails < 3: print('LP status', res.status, res.message, k, flush=True)
        return None
    z = res.x
    return z[iu[0]], z[ic[0]], z[ie[0]]


if a.scen > 0:
    # forecast-error pool from the calibration heating period only (no test data): 8 Feb - 15 May 2025
    Hp = pd.date_range('2025-02-08 00:00', '2025-05-15 00:00', freq='1h', tz='UTC')
    tbp = tb.resample('1h').mean().reindex(Hp).interpolate(limit=4)
    fcp = fc.reindex(Hp).interpolate(limit=6)
    pvp_true = pd.Series(pv_true15, index=tb.index).resample('1h').mean().reindex(Hp).fillna(0).values
    pvp_fc = pv_power(poa_irradiance(Hp, fcp.Ib_fc.values, fcp.Id_fc.values), fcp.Tout_fc.values, a.pv)
    Sp = sig.reindex(Hp).interpolate(limit=3)
    err_T = np.nan_to_num(tbp.Tout.values - fcp.Tout_fc.values)
    err_I = np.nan_to_num(tbp.Ig.values - (fcp.Ib_fc + fcp.Id_fc).values / 1000)
    err_G = np.nan_to_num(tbp.gain.values - tbp.gain.shift(24).bfill().values)
    err_PV = np.nan_to_num(pvp_true - pvp_fc)
    key = 'avg' if use == 'avg' else 'mef'
    err_SG = np.nan_to_num(Sp[f'{key}_true'].values - Sp[f'{key}_fc'].values) if use else np.zeros(len(Hp))
    pool_starts = {h_: np.array([i for i in range(len(Hp) - N) if Hp[i].hour == h_]) for h_ in range(24)}
    rng = np.random.default_rng(a.seed)


# ------------------------------------------------------------------ closed loop
k0 = 0
x = np.array([tbh.Tin.values[0]] * 2)
soc = 0.5 * EBAT
log = []
fails = 0
tic = time.time()
for k, t in enumerate(hours):
    if ctrl == 'RBC':
        u = float(np.clip(PMAX * (T_RBC - x[0]) / 1.0, 0, PMAX))
        net = base[k] + u - pv_true[k]
        if net < 0:
            c_ = min(-net, PBAT, (EBAT - soc) / ETA); e_ = 0.0
        else:
            e_ = min(net, PBAT, max(soc - SOC_MIN * EBAT, 0) * ETA); c_ = 0.0
    else:
        sol = solve(k, x, soc)
        if sol is None:
            fails += 1; u, c_, e_ = (PMAX if x[0] < LO[k] else 0.0), 0.0, 0.0
        else:
            u, c_, e_ = sol
            u = float(np.clip(u, 0, PMAX)); c_ = max(c_, 0.0); e_ = max(e_, 0.0)
    # plant: four 15-min steps with measured disturbances
    q15 = tb.loc[t:t + pd.Timedelta(minutes=45)]
    tis = []
    for _, row in q15.iterrows():
        cop_t = float(cop_fn(row.Tout))
        x = A4 @ x + B4 @ np.array([cop_t * u, row.Tout, row.Ig, row.gain])
        tis.append(x[0])
    if len(tis) == 0:
        cop_t = float(cop_fn(Tout_true[k]))
        x = A1 @ x + B1 @ np.array([cop_t * u, Tout_true[k], Ig_true[k], gain_true[k]]); tis = [x[0]]
    soc = float(np.clip(soc + ETA * c_ - e_ / ETA, 0, EBAT))
    gnet = base[k] + u + c_ - e_ - pv_true[k]
    gp, gm = max(gnet, 0.0), max(-gnet, 0.0)
    log.append((t, u, c_, e_, gp, gm, pv_true[k], base[k], float(np.mean(tis)), float(np.min(tis)), soc,
                price_imp[k], S.mef_true.values[k], S.avg_true.values[k], S.mef2_true.values[k], 20.0, lo_ad[k], hi_ad[k], Tout_true[k]))
    if k % 500 == 0:
        print(tag, k, len(hours), round(time.time() - tic, 1), 's', flush=True)

L = pd.DataFrame(log, columns=['t', 'u', 'c', 'e', 'gp', 'gm', 'pv', 'base', 'Ti', 'Ti_min', 'soc', 'pimp', 'mef', 'aef', 'mef2',
                               'lo_fx', 'lo_ad', 'hi_ad', 'Tout']).set_index('t')
L['cost'] = L.gp * L.pimp - L.gm * P_EXP
L['em_cons'] = (L.gp - L.gm) * L.mef / 1000          # kg, consequential (marginal, net exchange)
L['em_attr'] = L.gp * L.aef / 1000                   # kg, attributional (average, imports)
L['em_cons2'] = (L.gp - L.gm) * L.mef2 / 1000       # kg, consequential, fixed-imports MEF variant
L['dis_fx'] = np.maximum(L.lo_fx - L.Ti, 0)          # K h below the fixed band
L['dis_ad'] = np.maximum(L.lo_ad - L.Ti, 0)          # K h below the adaptive band
L['over_ad'] = np.maximum(L.Ti - L.hi_ad, 0)
L.to_parquet(os.path.join(PROC, 'runs', f'{tag}.parquet'))
hp_kwh = float(L.u.sum())
cop_mean = float(cop_fn(L.Tout.values).mean())
out = dict(tag=tag, ctrl=ctrl, args=vars(a), hours=int(len(L)), lp_failures=fails, lp_retries=retries, runtime_s=time.time() - tic,
           cost_EUR=float(L.cost.sum()), em_cons_kg=float(L.em_cons.sum()), em_attr_kg=float(L.em_attr.sum()), em_cons2_kg=float(L.em_cons2.sum()),
           import_kWh=float(L.gp.sum()), export_kWh=float(L.gm.sum()), hp_kWh=hp_kwh, cop_mean=cop_mean, heat_kWh=float((L.u * cop_fn(L.Tout.values)).sum()), pv_kWh=float(L.pv.sum()),
           base_kWh=float(L.base.sum()), self_consumption=float(1 - L.gm.sum() / max(L.pv.sum(), 1e-9)),
           dis_fx_Kh=float(L.dis_fx.sum()), dis_ad_Kh=float(L.dis_ad.sum()), over_ad_Kh=float(L.over_ad.sum()),
           Ti_mean=float(L.Ti.mean()), Ti_min=float(L.Ti_min.min()), hours_below_fx_05=int((L.lo_fx - L.Ti > 0.5).sum()),
           hours_below_ad_05=int((L.lo_ad - L.Ti > 0.5).sum()), bat_throughput_kWh=float(L.e.sum()),
           hp_weighted_mef=float((L.u * L.mef).sum() / max(hp_kwh, 1e-9)), mean_mef=float(L.mef.mean()),
           hp_weighted_aef=float((L.u * L.aef).sum() / max(hp_kwh, 1e-9)), mean_aef=float(L.aef.mean()))
json.dump(out, open(os.path.join(RES, 'runs', f'{tag}.json'), 'w'), indent=1)
print(json.dumps(out))
