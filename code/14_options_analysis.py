"""Analysis of the strengthening runs: other grid years (g2022/g2023/g2024), light house with radiators (rad),
scenario MPC (stoch). Same paired daily statistics as 07_analysis.py. Writes results/options.json"""
import glob, json, os, numpy as np, pandas as pd
from scipy.stats import wilcoxon
from common import RES, PROC, save_json, load_json

R = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(RES, 'runs', '*.json'))}
L = lambda t: pd.read_parquet(os.path.join(PROC, 'runs', f'{t}.parquet'))
C6 = ['RBC', 'MPC-C', 'MPC-A-F', 'MPC-M-F', 'MPC-A-A', 'AETEM']


def row(t):
    r = R[t]
    return dict(cost=r['cost_EUR'], em_cons=r['em_cons_kg'], em_attr=r['em_attr_kg'], hp=r['hp_kWh'], dis_fx=r['dis_fx_Kh'],
                dis_ad=r['dis_ad_Kh'], Ti=r['Ti_mean'], fails=r['lp_failures'], retries=r.get('lp_retries', 0),
                bat=r['bat_throughput_kWh'], cop=r.get('cop_mean'), heat=r.get('heat_kWh'), runtime=r['runtime_s'], hours=r['hours'])


def paired(a, b, k='em_cons'):
    da = L(a).resample('1D').sum(numeric_only=True); db = L(b).resample('1D').sum(numeric_only=True)
    d = (da[k] - db[k]).dropna()
    rng = np.random.default_rng(1)
    bs = [rng.choice(d.values, len(d)).sum() for _ in range(2000)]
    return dict(sum=float(d.sum()), p=float(wilcoxon(d.values).pvalue) if np.any(d.values != 0) else 1.0,
                ci_lo=float(np.percentile(bs, 2.5)), ci_hi=float(np.percentile(bs, 97.5)), better=float((d < 0).mean()))


def case(suffix, ctrls=C6):
    t = lambda c: c + suffix
    if not all(t(c) in R for c in ctrls):
        return None
    rows = {c: row(t(c)) for c in ctrls}
    o = dict(rows=rows)
    if 'MPC-A-F' in rows and 'MPC-M-F' in rows:
        o['sig_fixed'] = rows['MPC-A-F']['em_cons'] - rows['MPC-M-F']['em_cons']
    o['sig_adapt'] = rows['MPC-A-A']['em_cons'] - rows['AETEM']['em_cons']
    o['attr_pen'] = rows['AETEM']['em_attr'] - rows['MPC-A-A']['em_attr']
    o['cost_pen'] = rows['AETEM']['cost'] - rows['MPC-A-A']['cost']
    o['p_sig'] = paired(t('AETEM'), t('MPC-A-A'))
    o['p_cost'] = paired(t('AETEM'), t('MPC-A-A'), 'cost')
    if 'MPC-A-F' in rows:
        o['total_vs_af'] = rows['MPC-A-F']['em_cons'] - rows['AETEM']['em_cons']
        o['p_af'] = paired(t('AETEM'), t('MPC-A-F'))
        o['band_mef'] = rows['MPC-M-F']['em_cons'] - rows['AETEM']['em_cons'] if 'MPC-M-F' in rows else None
    if 'RBC' in rows:
        o['vs_rbc_av'] = rows['RBC']['em_cons'] - rows['AETEM']['em_cons']
        o['vs_rbc_cost_pct'] = 100 * (1 - rows['AETEM']['cost'] / rows['RBC']['cost'])
    return o


out = {}
base = case('')
out['base'] = base
for y in (2022, 2023, 2024):
    c = case(f'_g{y}')
    if c: out[f'g{y}'] = c
c = case('_rad')
if c:
    out['rad'] = c
    for lv in ('MPC-M-L', 'MPC-A-L'):
        if lv + '_rad' in R: c['rows'][lv] = row(lv + '_rad')
    if 'MPC-M-L_rad' in R:
        c['level_diff_em'] = c['rows']['MPC-M-L']['em_cons'] - c['rows']['AETEM']['em_cons']
        c['level_diff_cost'] = c['rows']['MPC-M-L']['cost'] - c['rows']['AETEM']['cost']
c = case('_stoch', ['MPC-A-F', 'MPC-M-F', 'MPC-A-A', 'AETEM'])
if c:
    out['stoch'] = c
    c['vs_det'] = {k: {m: c['rows'][k][m] - base['rows'][k][m] for m in ('cost', 'em_cons', 'em_attr', 'dis_ad', 'dis_fx')}
                   for k in c['rows']}
    c['p_vs_det_cost'] = paired('AETEM_stoch', 'AETEM', 'cost')
    c['p_vs_det_em'] = paired('AETEM_stoch', 'AETEM')
    c['p_vs_det_dis'] = paired('AETEM_stoch', 'AETEM', 'dis_ad')
if os.path.exists(os.path.join(RES, 'signals_years.json')):
    out['signals_years'] = load_json('signals_years.json')
save_json(out, 'options.json')
for k, v in out.items():
    if k == 'signals_years' or v is None: continue
    print(k, {m: (round(v[m], 2) if isinstance(v.get(m), float) else None) for m in
              ('sig_fixed', 'sig_adapt', 'attr_pen', 'cost_pen', 'total_vs_af', 'band_mef', 'vs_rbc_av', 'vs_rbc_cost_pct')},
          'p_sig', round(v['p_sig']['p'], 4))
