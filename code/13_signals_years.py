"""Option 1: average and marginal signals (with day-ahead forecasts) for the grid years 2022/23, 2023/24, 2024/25.
Same method as 04_signals.py: MEF per residual-load decile by first-difference regression with wind and solar controls,
fitted on 1 Jan - 30 Sep of year Y only; heating season Oct Y - Apr Y+1 is shifted by whole 52-week steps onto the
2025/26 test season of the house (weekdays preserved), so the house, weather and forecasts stay as measured.
Writes data/processed/signals_hourly_g<Y>.parquet and results/signals_years.json"""
import glob, json, os, numpy as np, pandas as pd
from common import RAW, PROC, RES, save_json, load_json

D = os.path.join(RAW, 'energycharts_hist')


def ec(kind):
    fr = []
    for f in sorted(glob.glob(os.path.join(D, f'{kind}_*.json'))):
        j = json.load(open(f))
        idx = pd.to_datetime(j['unix_seconds'], unit='s', utc=True)
        if kind == 'co2eq':
            fr.append(pd.DataFrame({'co2': j['co2eq']}, index=idx))
        elif kind == 'price':
            fr.append(pd.DataFrame({'price': j['price']}, index=idx))
        elif kind.startswith('fc_'):
            k = [k for k in j if k not in ('unix_seconds', 'deprecated', 'forecast_type', 'production_type')]
            fr.append(pd.DataFrame({'v': j[k[0]]}, index=idx))
        else:
            fr.append(pd.DataFrame({t['name']: t['data'] for t in j['production_types']}, index=idx))
    x = pd.concat(fr)
    return x[~x.index.duplicated()].sort_index().astype(float)


co2, pp, pr = ec('co2eq'), ec('public_power'), ec('price')
skip = ('Load', 'Residual load', 'Renewable share of load', 'Renewable share of generation',
        'Cross border electricity trading', 'Hydro pumped storage consumption')
g = pd.DataFrame({'co2': co2.co2.resample('1h').mean(), 'price': pr.price.resample('1h').mean(),
                  'load': pp['Load'].resample('1h').mean(), 'solar': pp['Solar'].resample('1h').mean(),
                  'wind': (pp['Wind onshore'] + pp['Wind offshore']).resample('1h').mean(),
                  'net_import': pp['Cross border electricity trading'].resample('1h').mean(),
                  'gen': pp[[c for c in pp.columns if c not in skip]].sum(axis=1).resample('1h').mean()})
g = g.interpolate(limit=3)
g['E'] = g['co2'] * g['gen'] / 1e3
fc = {t: ec('fc_' + t)['v'].resample('1h').mean() for t in ['load', 'solar', 'wind_onshore', 'wind_offshore']}
g['resload_fc'] = (fc['load'] - fc['solar'] - fc['wind_onshore'] - fc['wind_offshore']).reindex(g.index).interpolate(limit=6)
g['resload_true'] = g['load'] - g['solar'] - g['wind']
NB = 10
import sys
YEARS = [int(v) for v in sys.argv[1:]] or [2022, 2023, 2024]
out = load_json('signals_years.json') if os.path.exists(os.path.join(RES, 'signals_years.json')) else {}
for Y in YEARS:
    c0_, c1_ = pd.Timestamp(f'{Y}-01-01', tz='UTC'), pd.Timestamp(f'{Y}-10-01', tz='UTC')
    t1_ = pd.Timestamp(f'{Y+1}-05-08', tz='UTC')
    gy = g[(g.index >= c0_) & (g.index < t1_)].copy()
    fc_miss = float(gy.loc[gy.index >= c1_, 'resload_fc'].isna().mean())
    gy['resload_fc'] = gy['resload_fc'].fillna(gy['resload_true'].shift(24))
    cal = gy[gy.index < c1_]
    edges = np.quantile(cal['resload_true'].dropna(), np.linspace(0, 1, NB + 1)); edges[0], edges[-1] = -1e9, 1e9
    bin_of = lambda x: np.clip(np.searchsorted(edges, x, side='right') - 1, 0, NB - 1)
    d = pd.DataFrame({'dE': gy['E'].diff(), 'dL': gy['load'].diff(), 'dS': gy['solar'].diff(), 'dW': gy['wind'].diff(),
                      'dI': gy['net_import'].diff(), 'b': bin_of(gy['resload_true'].values)}, index=gy.index)
    dc = d[d.index < c1_].dropna()

    def fit(cols):
        mef, r2 = np.zeros(NB), np.zeros(NB)
        for b in range(NB):
            x = dc[dc.b == b]; X = np.c_[x[cols].values, np.ones(len(x))]
            coef, *_ = np.linalg.lstsq(X, x.dE.values, rcond=None)
            mef[b] = coef[0] * 1e3; pred = X @ coef
            r2[b] = 1 - ((x.dE - pred) ** 2).sum() / ((x.dE - x.dE.mean()) ** 2).sum()
        return mef, r2
    mef, r2 = fit(['dL', 'dS', 'dW']); mef2, _ = fit(['dL', 'dS', 'dW', 'dI'])
    avg_bin = np.array([cal['co2'][bin_of(cal['resload_true'].values) == b].mean() for b in range(NB)])
    gy['mef_true'] = mef[bin_of(gy['resload_true'].values)]; gy['mef_fc'] = mef[bin_of(gy['resload_fc'].values)]
    gy['mef2_true'] = mef2[bin_of(gy['resload_true'].values)]; gy['mef2_fc'] = mef2[bin_of(gy['resload_fc'].values)]
    gy['avg_true'] = gy['co2']
    cal_res = (cal['co2'] - avg_bin[bin_of(cal['resload_true'].values)]).groupby(cal.index.hour).mean()
    gy['avg_fc'] = avg_bin[bin_of(gy['resload_fc'].values)] + cal_res.reindex(gy.index.hour).values
    test = gy[(gy.index >= c1_) & (gy.index < pd.Timestamp(f'{Y+1}-04-27', tz='UTC'))]
    err = lambda u, v: float(np.sqrt(np.mean((u - v) ** 2)))
    shift = pd.Timedelta(days=364 * (2025 - Y))
    sh = gy[gy.index >= c1_ - pd.Timedelta(days=7)].copy(); sh.index = sh.index + shift
    sh[['co2', 'price', 'load', 'resload_true', 'resload_fc', 'mef_true', 'mef_fc', 'mef2_true', 'mef2_fc', 'avg_true',
        'avg_fc', 'E', 'gen']].to_parquet(os.path.join(PROC, f'signals_hourly_g{Y}.parquet'))
    out[str(Y)] = dict(season=f'{Y}/{str(Y+1)[2:]}', shift_days=364 * (2025 - Y), mef_g_kWh=list(map(float, mef)),
                       r2=list(map(float, r2)), mef_test_mean=float(test.mef_true.mean()), avg_test_mean=float(test.avg_true.mean()),
                       mef2_test_mean=float(test.mef2_true.mean()), corr_mef_avg=float(test.mef_true.corr(test.avg_true)),
                       price_test_mean=float(test.price.mean()), price_corr_mef=float(test.mef_true.corr(test.price)),
                       price_corr_avg=float(test.avg_true.corr(test.price)), rmse_mef_fc=err(test.mef_fc, test.mef_true),
                       rmse_avg_fc=err(test.avg_fc, test.avg_true), resload_fc_missing=fc_miss,
                       bin_hit=float((bin_of(test.resload_fc.values) == bin_of(test.resload_true.values)).mean()),
                       hours_test=int(len(test)))
    print(Y, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[str(Y)].items() if not isinstance(v, list)},
          [round(m) for m in mef], flush=True)
save_json(out, 'signals_years.json')
