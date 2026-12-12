"""Shared paths, constants and small physical models used by all scripts."""
import os, json, numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
RAW = os.path.join(ROOT, 'data', 'raw')
PROC = os.path.join(ROOT, 'data', 'processed')
RES = os.path.join(ROOT, 'results')
FIG = os.path.join(ROOT, 'figures')
for _d in (PROC, RES, FIG):
    os.makedirs(_d, exist_ok=True)

LAT, LON = 47.88, 11.70          # ThermBuild test site (Holzkirchen, Bavaria)
TZ_OFFSET_H = 1                  # ThermBuild time stamps taken as UTC+1 (assumption, stated in paper)
SPLIT = pd.Timestamp('2025-10-01 00:00', tz='UTC')   # calibration period before, test period after


def save_json(obj, name):
    with open(os.path.join(RES, name), 'w') as f:
        json.dump(obj, f, indent=1, default=float)


def load_json(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def solar_position(ts_utc):
    """Solar zenith (deg) and azimuth (deg from north, clockwise) - NOAA/Spencer formulas."""
    ts = pd.DatetimeIndex(ts_utc)
    doy = ts.dayofyear.values
    hr = ts.hour.values + ts.minute.values / 60.0
    g = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g)
                    - 0.040849 * np.sin(2 * g))
    tst = hr * 60 + eqt + 4 * LON
    ha = np.radians(tst / 4 - 180)
    lat = np.radians(LAT)
    cz = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ha)
    zen = np.degrees(np.arccos(np.clip(cz, -1, 1)))
    az = np.degrees(np.arctan2(np.sin(ha), np.cos(ha) * np.sin(lat) - np.tan(decl) * np.cos(lat))) + 180
    return zen, az % 360


def poa_irradiance(ts_utc, beam_h, diff_h, tilt=30.0, azim=180.0, albedo=0.2):
    """Plane-of-array irradiance (W/m2) from horizontal beam and diffuse, isotropic sky model."""
    zen, az = solar_position(ts_utc)
    zr, tr = np.radians(zen), np.radians(tilt)
    cos_inc = np.cos(zr) * np.cos(tr) + np.sin(zr) * np.sin(tr) * np.cos(np.radians(az - azim))
    cz = np.maximum(np.cos(zr), 0.087)                      # limit at 85 deg zenith
    rb = np.where(zen < 85, np.maximum(cos_inc, 0) / cz, 0.0)
    ghi = beam_h + diff_h
    return np.maximum(beam_h * rb + diff_h * (1 + np.cos(tr)) / 2 + ghi * albedo * (1 - np.cos(tr)) / 2, 0)


def pv_power(poa, t_out, kwp, gamma=-0.004, noct=45.0, eta_sys=0.86):
    """PV AC power (kW): linear temperature model with NOCT cell temperature, lumped system losses."""
    tcell = t_out + poa / 800.0 * (noct - 20.0)
    return np.maximum(kwp * poa / 1000.0 * (1 + gamma * (tcell - 25.0)) * eta_sys, 0.0)
