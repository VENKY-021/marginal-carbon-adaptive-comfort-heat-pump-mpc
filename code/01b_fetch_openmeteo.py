"""Fetch archived NWP forecasts (Open-Meteo historical forecast API, CC BY 4.0) for the ThermBuild site
(Holzkirchen, 47.88 N, 11.70 E) for 2025-02-01..2026-04-30. Writes data/raw/openmeteo/forecast.json"""
import requests, os, json
OUT = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw', 'openmeteo'); os.makedirs(OUT, exist_ok=True)
u = ('https://historical-forecast-api.open-meteo.com/v1/forecast?latitude=47.88&longitude=11.70'
     '&start_date=2025-02-01&end_date=2026-04-30&hourly=temperature_2m,shortwave_radiation,direct_radiation,diffuse_radiation&timezone=GMT')
r = requests.get(u, timeout=300); r.raise_for_status()
open(os.path.join(OUT, 'forecast.json'), 'w').write(r.text)
open(os.path.join(OUT, 'SOURCE.txt'), 'w').write('Open-Meteo historical forecast API, ' + u + ', CC BY 4.0, fetched 2026-12-12\n')
print(len(json.loads(r.text)['hourly']['time']))
