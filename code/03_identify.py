"""Grey-box identification of the ThermBuild house (2R2C: room air + floor/building mass) and of the heat-pump COP.
Calibration: 2025-02-07..2025-05-15 (heating period of the first season); validation: 2025-10-01..2026-04-26.
Reads data/processed/tb_house{h}_15min.parquet; writes results/model_house{h}.json"""
import sys, numpy as np, pandas as pd, os
from scipy.optimize import least_squares
from scipy.linalg import expm
from common import PROC, save_json

H = int(sys.argv[1]) if len(sys.argv) > 1 else 1
d = pd.read_parquet(os.path.join(PROC, f'tb_house{H}_15min.parquet'))
d['Ig'] = (d.Ib + d.Id) / 1000.0                 # kW/m2
d['Q'] = d.Qdist                                  # heat delivered to the floor heating loop (kW, negative = cooling)
CAL = ('2025-02-07 11:00', '2025-05-15 23:45')
VAL = ('2025-10-01 00:00', '2026-04-26 10:00')
dt = 0.25                                         # h


def disc(p):
    Ci, Cm, Rim, Rio, As, fg = p
    A = np.array([[-1 / (Ci * Rim) - 1 / (Ci * Rio), 1 / (Ci * Rim)],
                  [1 / (Cm * Rim), -1 / (Cm * Rim)]])
    B = np.array([[0, 1 / (Ci * Rio), As / Ci, fg / Ci],     # inputs: Q, Tout, Ig, gain
                  [1 / Cm, 0, 0, 0]])
    M = expm(np.block([[A, B], [np.zeros((4, 6))]]) * dt)
    return M[:2, :2], M[:2, 2:]


def simulate(p, x, horizon=None):
    Ad, Bd = disc(p)
    U = x[['Q', 'Tout', 'Ig', 'gain']].values
    Ti = x.Tin.values
    out = np.empty(len(x))
    s = np.array([Ti[0], Ti[0]])
    for k in range(len(x)):
        if horizon and k % horizon == 0:
            s = np.array([Ti[k], s[1] if k else Ti[k]])   # reset measured air temperature, keep mass state
        out[k] = s[0]
        s = Ad @ s + Bd @ U[k]
    return out


def resid(lp, x):
    return simulate(np.exp(lp), x) - x.Tin.values


x0 = np.log([2.0, 15.0, 1.0, 8.0, 3.0, 0.8])     # kWh/K, kWh/K, K/kW, K/kW, m2, -
cal = d.loc[CAL[0]:CAL[1]]
LB = np.log([0.3, 3.0, 0.02, 2.0, 0.0001, 0.2])    # physical bounds (lightweight air node, heavy floor slab)
UB = np.log([15.0, 80.0, 2.0, 25.0, 20.0, 1.5])
fit = least_squares(resid, x0, args=(cal,), method='trf', bounds=(LB, UB), max_nfev=600)
p = np.exp(fit.x)
names = ['Ci_kWh_K', 'Cm_kWh_K', 'Rim_K_kW', 'Rio_K_kW', 'As_m2', 'fgain']
val = d.loc[VAL[0]:VAL[1]]
r_cal = simulate(p, cal) - cal.Tin.values
r_val = simulate(p, val) - val.Tin.values
r_val24 = simulate(p, val, horizon=96) - val.Tin.values
UA = 1 / p[3]

# ---- heat pump COP from measured thermal and electrical power (heating mode, compressor clearly on) ----
hp = d[(d.Pel > 0.3) & (d.Qhp > 0.5) & (d.cool < 0.5)]
cop = hp.Qhp / hp.Pel
ok = (cop > 1) & (cop < 8)
X = np.c_[np.ones(ok.sum()), hp.Tout[ok]]
c, *_ = np.linalg.lstsq(X, cop[ok].values, rcond=None)
cop_pred = X @ c
cop_r2 = 1 - ((cop[ok] - cop_pred) ** 2).sum() / ((cop[ok] - cop[ok].mean()) ** 2).sum()
Pmax = float(d.Pel.quantile(0.999))

res = dict(house=H, params=dict(zip(names, map(float, p))), UA_kW_K=float(UA), tau_air_h=float(p[0] * p[2]),
           cal_period=CAL, val_period=VAL, n_cal=int(len(cal)), n_val=int(len(val)),
           rmse_cal=float(np.sqrt(np.mean(r_cal ** 2))), rmse_val=float(np.sqrt(np.mean(r_val ** 2))),
           rmse_val_24h=float(np.sqrt(np.mean(r_val24 ** 2))), mae_val_24h=float(np.mean(np.abs(r_val24))),
           bias_val=float(np.mean(r_val)),
           cop=dict(c0=float(c[0]), c1=float(c[1]), r2=float(cop_r2), n=int(ok.sum()), mean=float(cop[ok].mean()),
                    at_m10=float(c[0] - 10 * c[1]), at_7=float(c[0] + 7 * c[1])),
           Pel_max_kW=Pmax, fit_status=int(fit.status), fit_cost=float(fit.cost))
save_json(res, f'model_house{H}.json')
pd.DataFrame({'Tin': val.Tin.values, 'sim': simulate(p, val), 'sim24': simulate(p, val, 96)},
             index=val.index).to_parquet(os.path.join(PROC, f'val_house{H}.parquet'))
print(res)
