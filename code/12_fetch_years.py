"""Option 1 (grid-year robustness): fetch Energy-Charts grid data and TSO day-ahead forecasts for 2022-01..2025-05.
Writes data/raw/energycharts_hist/{co2eq,public_power,price,fc_<type>}_<month>.json (separate from the main data)."""
import requests, os, time, datetime as dt
OUT = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw', 'energycharts_hist'); os.makedirs(OUT, exist_ok=True)
EP = {'co2eq': 'https://api.energy-charts.info/co2eq?country=de&start={s}&end={e}',
      'public_power': 'https://api.energy-charts.info/public_power?country=de&start={s}&end={e}',
      'price': 'https://api.energy-charts.info/price?bzn=DE-LU&start={s}&end={e}'}
for t in ['load', 'solar', 'wind_onshore', 'wind_offshore']:
    EP['fc_' + t] = ('https://api.energy-charts.info/public_power_forecast?country=de&production_type=' + t +
                     '&forecast_type=day-ahead&start={s}&end={e}')
m = dt.date(2022, 1, 1)
while m < dt.date(2025, 6, 1):
    n = (m.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    for k, u in EP.items():
        f = os.path.join(OUT, f'{k}_{m:%Y%m}.json')
        if os.path.exists(f): continue
        r = None
        for a in range(5):
            try:
                r = requests.get(u.format(s=m.isoformat(), e=n.isoformat()), timeout=120)
                if r.status_code == 200: open(f, 'w').write(r.text); break
            except Exception as ex:
                print('err', ex, flush=True)
            time.sleep(10 * (a + 1))
        print(k, m, r.status_code if r is not None else None, flush=True); time.sleep(1.5)
    m = n
open(os.path.join(OUT, 'SOURCE.txt'), 'w').write('Energy-Charts API, Fraunhofer ISE, https://api.energy-charts.info, CC BY 4.0, fetched 2026-12-12\n')
print('FETCH DONE', flush=True)
