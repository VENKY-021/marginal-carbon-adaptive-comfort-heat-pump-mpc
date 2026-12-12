"""Analysis: reads every results/runs/*.json and data/processed/runs/*.parquet plus the data/model/signal statistics,
writes results/summary.json (the only source of numbers for the paper) and results/table_*.csv"""
import glob, json, os, numpy as np, pandas as pd
from scipy.stats import wilcoxon
from common import RES, PROC, load_json, save_json

R = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(RES, 'runs', '*.json'))}
L = lambda t: pd.read_parquet(os.path.join(PROC, 'runs', f'{t}.parquet'))
C6 = ['RBC', 'MPC-C', 'MPC-A-F', 'MPC-M-F', 'MPC-A-A', 'AETEM']
S = dict(data=load_json('data_stats.json'), model=load_json('model_house1.json'), model2=load_json('model_house2.json'),
         signals=load_json('signals.json'), alignment=load_json('alignment.json'))


def row(t):
    r = R[t]
    return dict(cost=r['cost_EUR'], em_cons=r['em_cons_kg'], em_cons2=r['em_cons2_kg'], em_attr=r['em_attr_kg'],
                hp=r['hp_kWh'], imp=r['import_kWh'], exp=r['export_kWh'], sc=r['self_consumption'],
                dis_fx=r['dis_fx_Kh'], dis_ad=r['dis_ad_Kh'], over_ad=r['over_ad_Kh'], Ti=r['Ti_mean'], Ti_min=r['Ti_min'],
                h_ad05=r['hours_below_ad_05'], h_fx05=r['hours_below_fx_05'], fails=r['lp_failures'],
                hp_mef=r['hp_weighted_mef'], hp_aef=r['hp_weighted_aef'], mean_mef=r['mean_mef'], mean_aef=r['mean_aef'],
                bat=r['bat_throughput_kWh'], runtime=r['runtime_s'], hours=r['hours'])

main = {t: row(t) for t in C6}
S['main'] = main
S['hours_test'] = main['AETEM']['hours']; S['days_test'] = round(main['AETEM']['hours'] / 24)
S['pv_kWh'] = R['AETEM']['pv_kWh']; S['base_kWh'] = R['AETEM']['base_kWh']
for k in ('em_cons', 'em_attr', 'cost', 'hp', 'em_cons2'):
    for t in C6:
        main[t][f'd_{k}_rbc'] = main[t][k] - main['RBC'][k]
# percentages of the RBC heat-pump electricity and of the RBC net consequential emission reduction
for t in C6:
    main[t]['hp_pct_rbc'] = 100 * (main[t]['hp'] / main['RBC']['hp'] - 1)
    main[t]['cost_pct_rbc'] = 100 * (main[t]['cost'] / main['RBC']['cost'] - 1)
    main[t]['attr_pct_rbc'] = 100 * (main[t]['em_attr'] / main['RBC']['em_attr'] - 1)

# daily paired statistics: AETEM vs each controller
days = {t: L(t).resample('1D').sum(numeric_only=True) for t in C6}
S['daily'] = {}
for t in C6:
    if t == 'AETEM':
        continue
    out = {}
    for k in ('em_cons', 'em_attr', 'cost'):
        dlt = (days['AETEM'][k] - days[t][k]).dropna()
        w = wilcoxon(dlt.values)
        rng = np.random.default_rng(1)
        bs = [rng.choice(dlt.values, len(dlt)).sum() for _ in range(2000)]
        out[k] = dict(sum=float(dlt.sum()), mean_day=float(dlt.mean()), p=float(w.pvalue), n=int(len(dlt)),
                      ci_lo=float(np.percentile(bs, 2.5)), ci_hi=float(np.percentile(bs, 97.5)),
                      share_days_better=float((dlt < 0).mean()))
    S['daily'][t] = out

# oracle and level-matched variants
S['oracle'] = {t: row(t + '_oracle') for t in ['MPC-A-F', 'MPC-M-F', 'MPC-A-A', 'AETEM'] if t + '_oracle' in R}
S['level'] = {t: row(t) for t in ['MPC-M-L', 'MPC-A-L', 'MPC-M-L_cal', 'MPC-A-L_cal'] if t in R}
S['identical_level_test'] = bool(abs(row('MPC-M-L')['em_cons'] - row('AETEM')['em_cons']) < 1e-6) if 'MPC-M-L' in R else None

# carbon-price sweep
S['sweep'] = {}
for c in ['MPC-A-F', 'MPC-M-F', 'MPC-A-A', 'AETEM']:
    pts = []
    for kp in [50, 100, 200, 345, 990, 2000, 5000]:
        t = c if kp == 345 else f'{c}_k{kp}'
        if t in R:
            r = row(t); pts.append(dict(kappa=kp, cost=r['cost'], em_cons=r['em_cons'], em_attr=r['em_attr'], dis_fx=r['dis_fx'], dis_ad=r['dis_ad']))
    S['sweep'][c] = pts
S['sweep_ref'] = dict(MPC_C=row('MPC-C'), RBC=row('RBC'))

# sensitivity cases
S['sens'] = {}
for case in ['bat0', 'bat5', 'bat20', 'pv5', 'pv15', 'house2', 'c050', 'c025', 'cal']:
    S['sens'][case] = {c: row(f'{c}_{case}') for c in C6 if f'{c}_{case}' in R}

# decomposition of the AETEM gain over MPC-A-F (state-of-practice: average signal, fixed band)
m = main
S['decomp'] = dict(total=m['AETEM']['em_cons'] - m['MPC-A-F']['em_cons'],
                   signal_fixed=m['MPC-M-F']['em_cons'] - m['MPC-A-F']['em_cons'],
                   band_avg=m['MPC-A-A']['em_cons'] - m['MPC-A-F']['em_cons'],
                   signal_adaptive=m['AETEM']['em_cons'] - m['MPC-A-A']['em_cons'],
                   band_mef=m['AETEM']['em_cons'] - m['MPC-M-F']['em_cons'])
if 'MPC-M-L' in R:
    S['decomp']['level_only'] = row('MPC-M-L')['em_cons'] - m['MPC-M-F']['em_cons']
    S['decomp']['adaptive_vs_level'] = m['AETEM']['em_cons'] - row('MPC-M-L')['em_cons']

# where does the marginal-signal gain come from: battery vs heat-pump timing
a, b = L('AETEM'), L('MPC-A-A')
S['mechanism'] = dict(hp_mef_aetem=float((a.u * a.mef).sum() / a.u.sum()), hp_mef_avgctrl=float((b.u * b.mef).sum() / b.u.sum()),
                      bat_dis_mef_aetem=float((a.e * a.mef).sum() / max(a.e.sum(), 1e-9)), bat_ch_mef_aetem=float((a.c * a.mef).sum() / max(a.c.sum(), 1e-9)),
                      bat_dis_mef_avgctrl=float((b.e * b.mef).sum() / max(b.e.sum(), 1e-9)), bat_ch_mef_avgctrl=float((b.c * b.mef).sum() / max(b.c.sum(), 1e-9)),
                      exp_mef_aetem=float((a.gm * a.mef).sum() / max(a.gm.sum(), 1e-9)), exp_mef_avgctrl=float((b.gm * b.mef).sum() / max(b.gm.sum(), 1e-9)),
                      imp_mef_aetem=float((a.gp * a.mef).sum() / max(a.gp.sum(), 1e-9)), imp_mef_avgctrl=float((b.gp * b.mef).sum() / max(b.gp.sum(), 1e-9)))
for pair, (x, y) in {'aa': ('AETEM', 'MPC-A-A'), 'af': ('MPC-M-F', 'MPC-A-F')}.items():
    A_, B_ = L(x), L(y)
    S['mechanism'][f'd_hp_{pair}'] = float(-((A_.u * A_.mef).sum() - (B_.u * B_.mef).sum()) / 1000)
    S['mechanism'][f'd_bat_{pair}'] = float(-(((A_.c - A_.e) * A_.mef).sum() - ((B_.c - B_.e) * B_.mef).sum()) / 1000)
    S['mechanism'][f'd_tot_{pair}'] = float(-(A_.em_cons.sum() - B_.em_cons.sum()))
    S['mechanism'][f'd_hpkwh_{pair}'] = float(A_.u.sum() - B_.u.sum())
S['cal_band'] = dict(aetem=row('AETEM_cal'), level=row('MPC-M-L_cal'), avg_adapt=row('MPC-A-A_cal'), avg_level=row('MPC-A-L_cal'))
z = L('AETEM_cal')
S['cal_band']['lo_ad_max'] = float(z.lo_ad.max()); S['cal_band']['hours_lo_above_191'] = int((z.lo_ad > 19.1001).sum())
# monthly breakdown for the main pair
mon = {}
for t in ['RBC', 'MPC-A-F', 'AETEM']:
    x = L(t).resample('MS').sum(numeric_only=True)
    mon[t] = {str(i.date())[:7]: dict(em_cons=float(v.em_cons), hp=float(v.u), dis_ad=float(v.dis_ad)) for i, v in x.iterrows()}
S['monthly'] = mon
# adaptive band statistics over the test period
z = L('AETEM')
S['band'] = dict(lo_ad_min=float(z.lo_ad.min()), lo_ad_max=float(z.lo_ad.max()), lo_ad_mean=float(z.lo_ad.mean()),
                 hours_lo_ad_above_20=int((z.lo_ad > 20).sum()), hi_ad_min=float(z.hi_ad.min()))
save_json(S, 'summary.json')
pd.DataFrame(main).T.to_csv(os.path.join(RES, 'table_main.csv'))
print(json.dumps({k: S[k] for k in ('decomp', 'mechanism', 'band')}, indent=1))
print(pd.DataFrame(main).T[['cost', 'em_cons', 'em_attr', 'hp', 'dis_fx', 'dis_ad', 'Ti']].round(1))
for t, v in S['daily'].items():
    print(t, {k: (round(x['sum'], 1), f"{x['p']:.1e}") for k, x in v.items()})
