# Marginal carbon signals and adaptive comfort for heat-pump MPC (measured house, Germany)

Code, data and results of a closed-loop study of **adaptive electro-thermal energy management (AETEM)** for a single-family
house with an air-to-water heat pump, rooftop PV and a home battery. Every hour, a 24-h linear MPC schedules the heat pump
and the battery to minimize electricity cost plus priced **marginal** CO2 emissions within the **adaptive comfort band of
EN 16798-1**. The study asks which of the two choices, the carbon signal or the comfort band, actually reduces emissions,
and under which accounting convention.

What makes the set-up realistic:
- **Measured building**: grey-box 2R2C model and COP model identified from 15-min field data of the ThermBuild test house
  (24-h-ahead RMSE 0.56 K on a validation season the fit never saw).
- **Marginal emission factor for Germany** estimated from public Energy-Charts data (first-difference regression per
  residual-load decile with wind and solar controls; 84-362 g/kWh).
- **Day-ahead forecasts only**: the controller sees TSO load/wind/solar forecasts, day-ahead prices and archived weather
  forecasts, never the realized values.
- **Matched ablations**: six controllers that differ only in the signal (average/marginal) and the band (fixed/adaptive),
  evaluated under both marginal (consequential) and average (attributional) accounting with paired daily Wilcoxon tests.

## Key results (206-day 2025/26 heating season, house 1, 10 kWp PV, 10 kWh battery, 345 EUR/t CO2)

| Controller | Avoided CO2, marginal basis (kg) | CO2, average basis (kg) | Cost (EUR) | K h below 20 C | K h below adaptive band |
|---|---|---|---|---|---|
| RBC | 142 | 595 | 313 | 0 | 0.0 |
| MPC-C | 231 | 514 | 253 | 7 | 0.0 |
| MPC-A-F | 226 | 493 | 248 | 11 | 0.0 |
| MPC-M-F | 273 | 506 | 251 | 6 | 0.0 |
| MPC-A-A | 264 | 465 | 217 | 3884 | 11.1 |
| AETEM (proposed) | 312 | 478 | 222 | 3852 | 5.7 |

- **The marginal signal is the part that matters.** Replacing the average signal with the marginal signal avoids 48 kg more CO2
  on the marginal basis with the adaptive band (p < 0.001) and 47 kg with the fixed band, at a
  non-significant extra cost of 4.3 EUR (p = 0.747). About 70% of the gain comes from battery timing.
- **The adaptive band is a lower winter set point.** It adds 39 kg, but a fixed band at the same 19.1 C
  limit gives exactly the same result (AETEM 312 kg, level-matched 312 kg), with
  3852 K h below 20 C. In spring its time-varying limit cuts discomfort from 147.6 to 3.0 K h at equal emissions.
- **Combined**, AETEM avoids 86 kg more than MPC with the average signal and a fixed band, and 170 kg more than
  rule-based control at 29% lower cost.

### Robustness: other grid years, a radiator house, stochastic MPC

| Case | Signal gain, fixed band (kg) | Signal gain, adaptive band (kg) | p (adaptive) | Extra cost (EUR) | Extra avg-basis CO2 (kg) |
|---|---|---|---|---|---|
| Base case, grid 2025/26 | 47 | 48 | < 0.001 | +4.3 | +13 |
| Grid data 2022/23 | 19 | 18 | 0.162 | +26.2 | +48 |
| Grid data 2023/24 | 43 | 42 | < 0.001 | +3.3 | +9 |
| Grid data 2024/25 | 61 | 62 | < 0.001 | +10.0 | +27 |
| Light house with radiators | 53 | 52 | < 0.001 | -10.1 | -4 |
| Scenario (stochastic) MPC, 10 scenarios | 49 | 48 | < 0.001 | -4.5 | -1 |

The gain stays positive everywhere, but in the 2022/23 grid year (energy-crisis prices, marginal factor anti-correlated
with the average intensity) it is small and **not significant**. The radiator house is a parameterized variant of
house 1 (20% heat capacity, heat to the air node, Carnot-scaled COP), not a measured building. The stochastic MPC lowers
cost but avoids fewer marginal-basis emissions than the deterministic one.

## Limits
Marginal factor = domestic German response only (imports not counted, so a lower bound); household demand is the BDEW H25
standard profile; PV and battery are simulated; one measured building type and one season of weather; comfort is judged
on the room air temperature of a two-node model.

## Repository layout
| Path | Content |
|---|---|
| `code/01*`, `12_fetch_years.py` | download Energy-Charts grid data, TSO forecasts and Open-Meteo forecasts |
| `code/02_prepare.py`, `02b_align.py` | common UTC time axis; ThermBuild time alignment by irradiance correlation |
| `code/03_identify.py` | 2R2C model and COP identification, validation |
| `code/04_signals.py`, `13_signals_years.py` | average and marginal signals with day-ahead forecasts (2025/26 and 2022-2024 grid years) |
| `code/05_simulate.py` | closed-loop receding-horizon simulation (flags: `--kappa --pv --bat --house --cscale --tlo --oracle --period --sigfile --radiator --scen`) |
| `code/06_runall.py` | run queue (3 parallel, low priority); `06_runall.py options` for the robustness runs |
| `code/07_analysis.py`, `14_options_analysis.py` | seasonal and paired daily statistics -> `results/summary.json`, `results/options.json` |
| `data/raw/` | Energy-Charts (2022-2026), Open-Meteo forecasts, ThermBuild imputed measurements |
| `data/processed/` | hourly/15-min inputs, signals, and every run's hourly trajectory (`runs/*.parquet`) |
| `results/` | model, signal and run results (`runs/*.json`, one per simulation), summaries |
| `logs/` | run and download logs |

Run order: `01* -> 02 -> 02b -> 03 -> 04 -> 06 -> 07`, then `12 -> 13 -> 06 options -> 14`. Python 3 with numpy,
pandas, scipy (HiGHS), pyarrow, requests. Each simulation takes 30-170 s on one core. `02_prepare.py` also needs the BDEW
H25 profile (`data/raw/bdew/slp2025.xlsx`, download from the URL in `data/raw/bdew/SOURCE.txt`; not redistributed here).

## Data sources and licenses
- ThermBuild measurements: Fordatis, doi:10.24406/fordatis/445.2, **CC BY-SA 4.0** (redistributed unchanged under the same license).
- Energy-Charts API, Fraunhofer ISE (https://api.energy-charts.info): CC BY 4.0.
- Open-Meteo archived forecasts (https://open-meteo.com): CC BY 4.0.
- BDEW H25 standard load profile: see `data/raw/bdew/SOURCE.txt`.
