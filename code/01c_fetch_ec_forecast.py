"""Fetch Energy-Charts day-ahead forecasts (load, solar, wind onshore/offshore) for Germany, 2025-01..2026-05.
Writes data/raw/energycharts/fc_<type>_<month>.json"""
import requests, os, time, datetime as dt
OUT = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw', 'energycharts')
U = 'https://api.energy-charts.info/public_power_forecast?country=de&production_type={t}&forecast_type=day-ahead&start={s}&end={e}'
m = dt.date(2025, 1, 1)
while m < dt.date(2026, 6, 1):
    n = (m.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    for t in ['load', 'solar', 'wind_onshore', 'wind_offshore']:
        f = os.path.join(OUT, f'fc_{t}_{m:%Y%m}.json')
        if os.path.exists(f): continue
        for a in range(5):
            r = requests.get(U.format(t=t, s=m.isoformat(), e=n.isoformat()), timeout=120)
            if r.status_code == 200: open(f, 'w').write(r.text); break
            time.sleep(10 * (a + 1))
        print(t, m, r.status_code, len(r.text), flush=True); time.sleep(1.5)
    m = n
