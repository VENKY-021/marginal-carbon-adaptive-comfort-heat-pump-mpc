"""Fetch German grid data from Energy-Charts API (Fraunhofer ISE, CC BY 4.0) for 2025-01-15..2026-05-05.
Writes data/raw/energycharts/{co2eq,public_power,price}_<month>.json"""
import requests, json, os, time, datetime as dt
OUT = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw', 'energycharts'); os.makedirs(OUT, exist_ok=True)
EP = {'co2eq': 'https://api.energy-charts.info/co2eq?country=de&start={s}&end={e}',
      'public_power': 'https://api.energy-charts.info/public_power?country=de&start={s}&end={e}',
      'price': 'https://api.energy-charts.info/price?bzn=DE-LU&start={s}&end={e}'}
m = dt.date(2025, 1, 1)
while m < dt.date(2026, 6, 1):
    n = (m.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    for k, u in EP.items():
        f = os.path.join(OUT, f'{k}_{m:%Y%m}.json')
        if os.path.exists(f): continue
        for a in range(5):
            r = requests.get(u.format(s=m.isoformat(), e=n.isoformat()), timeout=120)
            if r.status_code == 200: open(f, 'w').write(r.text); break
            time.sleep(10 * (a + 1))
        print(k, m, r.status_code, len(r.text), flush=True); time.sleep(2)
    m = n
open(os.path.join(OUT, 'SOURCE.txt'), 'w').write('Energy-Charts API, Fraunhofer ISE, https://api.energy-charts.info, CC BY 4.0, fetched 2026-12-12\n')
