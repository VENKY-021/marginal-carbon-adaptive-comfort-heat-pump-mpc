"""Prepare all inputs on a common UTC time axis.
Reads data/raw/{thermbuild,energycharts,openmeteo,bdew}; writes data/processed/*.parquet and results/data_stats.json"""
import glob, json, os, numpy as np, pandas as pd
from common import RAW, PROC, save_json

stats = {}

# ---------------- ThermBuild measured houses (15 min) ----------------
files = sorted(glob.glob(os.path.join(RAW, 'thermbuild', 'imputed', '*.csv')))
for h, f in enumerate(files, 1):
    d = pd.read_csv(f)
    d.columns = [c.replace('\xa0', '').strip() for c in d.columns]
    # rows are contiguous 15-min values; the UTC start was found by maximising the correlation of measured
    # global horizontal irradiance with archived NWP irradiance (see 02b_align.py, r = 0.974)
    ts = pd.date_range('2025-02-07 10:45', periods=len(d), freq='15min', tz='UTC')
    rooms = [c for c in d.columns if c.endswith('_Tair')]
    gains = [c for c in d.columns if c.endswith('_ihs')]
    sets = [c for c in d.columns if c.endswith('_Tset')]
    o = pd.DataFrame({'Tin': d[rooms].mean(axis=1).values,
                      'Qdist': d['dist_thP'].values, 'Qhp': d['hp_thP'].values, 'Pel': d['hp_elP'].values,
                      'Tflow': d['hp_Tflow_hp_store'].values,
                      'Tout': d['wea_Tair_out'].values, 'Ib': d['wea_IbeamHor'].values, 'Id': d['wea_IdiffHor'].values,
                      'gain': d[gains].sum(axis=1).values / 1000.0, 'Tset': d[sets].mean(axis=1).values,
                      'heat': d['mode_heat'].values, 'cool': d['mode_cool'].values}, index=ts)
    o = o[~o.index.duplicated()].sort_index()
    o.to_parquet(os.path.join(PROC, f'tb_house{h}_15min.parquet'))
    stats[f'house{h}'] = dict(file=os.path.basename(f), n_rows=int(len(o)), start=str(o.index[0]), end=str(o.index[-1]),
                              days=int(d['consecutive_days'].nunique()),
                              Tin_mean=float(o.Tin.mean()), Tout_min=float(o.Tout.min()), Tout_max=float(o.Tout.max()),
                              Pel_max=float(o.Pel.max()), Qhp_max=float(o.Qhp.max()),
                              E_el_kWh=float(o.Pel.sum() * 0.25), Q_th_kWh=float(o.Qhp.clip(lower=0).sum() * 0.25))
    print('house', h, stats[f'house{h}'])

# ---------------- Energy-Charts grid data ----------------
def ec(kind):
    fr = []
    for f in sorted(glob.glob(os.path.join(RAW, 'energycharts', f'{kind}_*.json'))):
        j = json.load(open(f))
        idx = pd.to_datetime(j['unix_seconds'], unit='s', utc=True)
        if kind == 'co2eq':
            fr.append(pd.DataFrame({'co2': j['co2eq']}, index=idx))
        elif kind == 'price':
            fr.append(pd.DataFrame({'price': j['price']}, index=idx))
        else:
            fr.append(pd.DataFrame({t['name']: t['data'] for t in j['production_types']}, index=idx))
    x = pd.concat(fr)
    return x[~x.index.duplicated()].sort_index().astype(float)

co2, pp, pr = ec('co2eq'), ec('public_power'), ec('price')
g = pd.DataFrame({'co2': co2.co2.resample('1h').mean(), 'price': pr.price.resample('1h').mean(),
                  'load': pp['Load'].resample('1h').mean(), 'resload': pp['Residual load'].resample('1h').mean(),
                  'solar': pp['Solar'].resample('1h').mean(),
                  'wind': (pp['Wind onshore'] + pp['Wind offshore']).resample('1h').mean()})
fossil = [c for c in pp.columns if c.startswith('Fossil')]
g['fossil'] = pp[fossil].sum(axis=1).resample('1h').mean()
g['net_import'] = pp['Cross border electricity trading'].resample('1h').mean()
g['emis'] = g['co2'] * g['load'] / 1e3          # t/h  (g/kWh * MW / 1000)
miss = g.isna().mean()
g = g.interpolate(limit=3)
g.to_parquet(os.path.join(PROC, 'grid_hourly.parquet'))
stats['grid'] = dict(start=str(g.index[0]), end=str(g.index[-1]), hours=int(len(g)), missing_share={k: float(v) for k, v in miss.items()},
                     co2_mean=float(g.co2.mean()), co2_min=float(g.co2.min()), co2_max=float(g.co2.max()),
                     price_mean=float(g.price.mean()), fossil_types=fossil)
print('grid', stats['grid'])

# ---------------- Open-Meteo archived forecasts ----------------
j = json.load(open(os.path.join(RAW, 'openmeteo', 'forecast.json')))['hourly']
fc = pd.DataFrame({'Tout_fc': j['temperature_2m'], 'Ib_fc': j['direct_radiation'], 'Id_fc': j['diffuse_radiation']},
                  index=pd.to_datetime(j['time']).tz_localize('UTC')).astype(float)
# Open-Meteo radiation is the mean of the preceding hour; shift to hour-beginning convention
fc[['Ib_fc', 'Id_fc']] = fc[['Ib_fc', 'Id_fc']].shift(-1)
fc = fc.interpolate(limit=3)
fc.to_parquet(os.path.join(PROC, 'forecast_hourly.parquet'))
stats['forecast'] = dict(hours=int(len(fc)), missing=int(fc.isna().sum().sum()))

# ---------------- BDEW H25 household profile ----------------
x = pd.read_excel(os.path.join(RAW, 'bdew', 'slp2025.xlsx'), 'H25', header=None)
months = pd.to_datetime(x.iloc[2, 2:].values).month
dtypes = x.iloc[3, 2:].values
vals = x.iloc[4:100, 2:].astype(float).values           # 96 quarter hours x (12*3)
prof = {(m, t): vals[:, i] for i, (m, t) in enumerate(zip(months, dtypes))}
hol = pd.to_datetime(['2025-01-01', '2025-01-06', '2025-04-18', '2025-04-21', '2025-05-01', '2025-05-29', '2025-06-09',
                      '2025-06-19', '2025-08-15', '2025-10-03', '2025-11-01', '2025-12-25', '2025-12-26',
                      '2026-01-01', '2026-01-06', '2026-04-03', '2026-04-06', '2026-05-01'])   # Bavaria
days = pd.date_range('2025-01-01', '2026-05-31', freq='D')
q = []
for dday in days:
    if dday in hol or dday.dayofweek == 6:
        t = 'FT'
    elif dday.dayofweek == 5 or (dday.month == 12 and dday.day in (24, 31)):
        t = 'SA'
    else:
        t = 'WT'
    doy = dday.dayofyear
    fdyn = -3.92e-10 * doy ** 4 + 3.2e-7 * doy ** 3 - 7.02e-5 * doy ** 2 + 2.1e-3 * doy + 1.24
    q.append(prof[(dday.month, t)] * fdyn)
q = np.concatenate(q)                                       # kWh per 15 min for 1e6 kWh/a
qi = pd.date_range('2025-01-01', periods=len(q), freq='15min')   # local standard time
s = pd.Series(q, index=(qi - pd.Timedelta(hours=1)).tz_localize('UTC'))
year = s['2024-12-31 23:00':'2025-12-31 22:45'].sum()
ANNUAL = 3500.0                                             # kWh/a, typical German single-family household without heating
h25 = (s / year * ANNUAL).resample('1h').sum()               # kWh per hour = kW mean
h25.name = 'base'
h25.to_frame().to_parquet(os.path.join(PROC, 'h25_hourly.parquet'))
stats['h25'] = dict(annual_kWh=ANNUAL, peak_kW=float(h25.max()), mean_kW=float(h25.mean()), dyn_year_sum=float(year))
save_json(stats, 'data_stats.json')
print('done')
