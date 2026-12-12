"""Find the UTC start of the contiguous ThermBuild 15-min series by correlating measured GHI with archived
NWP irradiance (Open-Meteo). Writes results/alignment.json"""
import glob, numpy as np, pandas as pd, json, os
from common import RAW, PROC, save_json
fc = pd.read_parquet(os.path.join(PROC, 'forecast_hourly.parquet')); y = fc.Ib_fc + fc.Id_fc
out = {}
for h, f in enumerate(sorted(glob.glob(os.path.join(RAW, 'thermbuild', 'imputed', '*.csv'))), 1):
    d = pd.read_csv(f); d.columns = [c.replace('\xa0', '').strip() for c in d.columns]
    gh = (d.wea_IbeamHor + d.wea_IdiffHor).values
    res = []
    for off in range(0, 192):
        t0 = pd.Timestamp('2025-02-06 00:00', tz='UTC') + pd.Timedelta(minutes=15 * off)
        s = pd.Series(gh, index=pd.date_range(t0, periods=len(gh), freq='15min')).resample('1h').mean()
        res.append((float(s.corr(y)), str(t0)))
    best = max(res)
    out[f'house{h}'] = dict(best_start_utc=best[1], r=best[0])
    print(h, best)
save_json(out, 'alignment.json')
