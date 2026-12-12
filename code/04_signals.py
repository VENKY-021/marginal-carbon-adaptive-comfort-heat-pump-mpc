"""Carbon signals for Germany.
Average signal  : Energy-Charts CO2-eq intensity of public net generation (g/kWh).
Marginal signal : change of generation emissions per change of load, estimated by binned first-difference
                  regression (Hawkes 2010; Siler-Evans et al. 2012) on residual-load deciles, calibration data only.
Forecasts       : both signals predicted from TSO day-ahead forecasts of load, solar and wind (Energy-Charts),
                  with the same binning, so each controller receives only information available the day before.
Reads data/processed/grid_hourly.parquet, data/raw/energycharts/fc_*.json, public_power_*.json
Writes data/processed/signals_hourly.parquet, results/signals.json"""
import glob, json, os, numpy as np, pandas as pd
from common import RAW, PROC, SPLIT, save_json

g = pd.read_parquet(os.path.join(PROC, 'grid_hourly.parquet'))

# generation for the emissions total (domestic public net generation)
fr = []
for f in sorted(glob.glob(os.path.join(RAW, 'energycharts', 'public_power_*.json'))):
    j = json.load(open(f))
    idx = pd.to_datetime(j['unix_seconds'], unit='s', utc=True)
    skip = ('Load', 'Residual load', 'Renewable share of load', 'Renewable share of generation',
            'Cross border electricity trading', 'Hydro pumped storage consumption')
    fr.append(pd.DataFrame({t['name']: t['data'] for t in j['production_types'] if t['name'] not in skip}, index=idx))
pp = pd.concat(fr); pp = pp[~pp.index.duplicated()].sort_index().astype(float)
g['gen'] = pp.sum(axis=1).resample('1h').mean()
g['E'] = g['co2'] * g['gen'] / 1e3                      # t/h
g = g.interpolate(limit=3)


def fc_series(t):
    fr = []
    for f in sorted(glob.glob(os.path.join(RAW, 'energycharts', f'fc_{t}_*.json'))):
        j = json.load(open(f))
        k = [k for k in j if k not in ('unix_seconds', 'deprecated', 'forecast_type', 'production_type')]
        fr.append(pd.Series(j[k[0]], index=pd.to_datetime(j['unix_seconds'], unit='s', utc=True), dtype=float))
    s = pd.concat(fr); s = s[~s.index.duplicated()].sort_index()
    return s.resample('1h').mean()

fc = pd.DataFrame({t: fc_series(t) for t in ['load', 'solar', 'wind_onshore', 'wind_offshore']})
g['resload_fc'] = (fc['load'] - fc['solar'] - fc['wind_onshore'] - fc['wind_offshore']).reindex(g.index)
g['resload_fc'] = g['resload_fc'].interpolate(limit=6)
g['resload_true'] = g['load'] - g['solar'] - g['wind']
fc_miss = float(g['resload_fc'].isna().mean())
g['resload_fc'] = g['resload_fc'].fillna(g['resload_true'].shift(24))   # rare gaps: same hour yesterday

cal = g[g.index < SPLIT].copy()
NB = 10
edges = np.quantile(cal['resload_true'].dropna(), np.linspace(0, 1, NB + 1)); edges[0], edges[-1] = -1e9, 1e9


def bin_of(x):
    return np.clip(np.searchsorted(edges, x, side='right') - 1, 0, NB - 1)

# first-difference regression per residual-load decile, controlling for exogenous wind and solar changes:
#   dE = mef_b * dL + a_b * dSolar + w_b * dWind + c_b          (main: domestic MEF, imports respond freely)
#   variant 'fixed imports' adds dNetImport as a regressor (domestic plants assumed to serve the change)
d = pd.DataFrame({'dE': g['E'].diff(), 'dL': g['load'].diff(), 'dS': g['solar'].diff(), 'dW': g['wind'].diff(),
                  'dI': g['net_import'].diff(), 'b': bin_of(g['resload_true'].values)}, index=g.index)
dc = d[d.index < SPLIT].dropna()


def fit(cols):
    mef, r2, nobs = np.zeros(NB), np.zeros(NB), np.zeros(NB, int)
    for b in range(NB):
        x = dc[dc.b == b]
        X = np.c_[x[cols].values, np.ones(len(x))]
        coef, *_ = np.linalg.lstsq(X, x.dE.values, rcond=None)
        mef[b] = coef[0] * 1e3                            # t/MWh -> g/kWh
        pred = X @ coef
        r2[b] = 1 - ((x.dE - pred) ** 2).sum() / ((x.dE - x.dE.mean()) ** 2).sum(); nobs[b] = len(x)
    return mef, r2, nobs

mef, r2, nobs = fit(['dL', 'dS', 'dW'])
mef2, r2b, _ = fit(['dL', 'dS', 'dW', 'dI'])
mef0, r20, _ = fit(['dL'])
X = np.c_[dc[['dL', 'dS', 'dW']].values, np.ones(len(dc))]; cp, *_ = np.linalg.lstsq(X, dc.dE.values, rcond=None)

# average intensity per decile (for the forecast of the average signal)
avg_bin = np.array([cal['co2'][bin_of(cal['resload_true'].values) == b].mean() for b in range(NB)])

g['mef_true'] = mef[bin_of(g['resload_true'].values)]
g['mef_fc'] = mef[bin_of(g['resload_fc'].values)]
g['mef2_true'] = mef2[bin_of(g['resload_true'].values)]
g['mef2_fc'] = mef2[bin_of(g['resload_fc'].values)]
g['avg_true'] = g['co2']
# average forecast: decile mean shifted by the hour-of-day residual learnt on calibration data
cal_res = (cal['co2'] - avg_bin[bin_of(cal['resload_true'].values)]).groupby(cal.index.hour).mean()
g['avg_fc'] = avg_bin[bin_of(g['resload_fc'].values)] + cal_res.reindex(g.index.hour).values

test = g[g.index >= SPLIT]
err = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
out = dict(n_bins=NB, edges_MW=[float(e) for e in edges[1:-1]], mef_g_kWh=list(map(float, mef)), r2=list(map(float, r2)),
           n=list(map(int, nobs)), mef_fixed_imports=list(map(float, mef2)), r2_fixed_imports=list(map(float, r2b)),
           mef_load_only=list(map(float, mef0)), r2_load_only=list(map(float, r20)), mef2_test_mean=float(test.mef2_true.mean()), mef_pooled=float(cp[0] * 1e3), avg_bin=list(map(float, avg_bin)),
           mef_test_mean=float(test.mef_true.mean()), avg_test_mean=float(test.avg_true.mean()),
           mef_cal_mean=float(cal.index.size and g.loc[g.index < SPLIT, 'mef_true'].mean()),
           corr_mef_avg_test=float(test.mef_true.corr(test.avg_true)),
           rmse_mef_fc=err(test.mef_fc, test.mef_true), rmse_avg_fc=err(test.avg_fc, test.avg_true),
           bin_hit_rate=float((bin_of(test.resload_fc.values) == bin_of(test.resload_true.values)).mean()),
           resload_fc_rmse_MW=err(test.resload_fc, test.resload_true), resload_fc_missing=fc_miss,
           mef_std_test=float(test.mef_true.std()), avg_std_test=float(test.avg_true.std()),
           price_corr_mef=float(test.mef_true.corr(test.price)), price_corr_avg=float(test.avg_true.corr(test.price)))
save_json(out, 'signals.json')
g[['co2', 'price', 'load', 'resload_true', 'resload_fc', 'mef_true', 'mef_fc', 'mef2_true', 'mef2_fc', 'avg_true', 'avg_fc', 'E', 'gen']].to_parquet(
    os.path.join(PROC, 'signals_hourly.parquet'))
print(json.dumps(out, indent=0)[:2500])
