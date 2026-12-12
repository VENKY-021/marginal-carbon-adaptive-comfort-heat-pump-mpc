"""Run queue: all planned closed-loop simulations, 3 parallel jobs at below-normal priority, 1 thread each.
Skips runs whose results file exists. Writes logs/run_log.txt"""
import subprocess, os, sys, time, psutil
from common import RES, ROOT
PY = sys.executable
C6 = ['RBC', 'MPC-C', 'MPC-A-F', 'MPC-M-F', 'MPC-A-A', 'AETEM']
C4 = ['MPC-A-F', 'MPC-M-F', 'MPC-A-A', 'AETEM']
jobs = []
for c in C6:
    jobs.append((c, [c]))                                           # main comparison
for c in C4:
    jobs.append((c + '_oracle', [c, '--oracle']))                   # perfect forecasts
jobs.append(('MPC-M-L', ['MPC-M-F', '--tlo', '19.1']))             # fixed band at the winter adaptive limit
jobs.append(('MPC-A-L', ['MPC-A-F', '--tlo', '19.1']))
jobs.append(('MPC-M-L_cal', ['MPC-M-F', '--tlo', '19.1', '--period', 'cal']))
jobs.append(('MPC-A-L_cal', ['MPC-A-F', '--tlo', '19.1', '--period', 'cal']))
for kp in [50, 100, 200, 990, 2000, 5000]:
    for c in C4:
        jobs.append((f'{c}_k{kp}', [c, '--kappa', str(kp)]))
for name, extra in [('bat0', ['--bat', '0']), ('bat5', ['--bat', '5']), ('bat20', ['--bat', '20']),
                    ('pv5', ['--pv', '5']), ('pv15', ['--pv', '15']), ('house2', ['--house', '2']),
                    ('c050', ['--cscale', '0.5']), ('c025', ['--cscale', '0.25']), ('cal', ['--period', 'cal'])]:
    for c in (C6 if name in ('house2', 'cal', 'c025') else C4):
        jobs.append((f'{c}_{name}', [c] + extra))
import sys as _s
if len(_s.argv) > 1 and _s.argv[1] == 'options':
    jobs = []
    C6L = C6 + ['MPC-M-L', 'MPC-A-L']
    for c in C6L:                                                   # option 2: light house with radiators
        base_c = {'MPC-M-L': 'MPC-M-F', 'MPC-A-L': 'MPC-A-F'}.get(c, c)
        extra = ['--tlo', '19.1'] if c.endswith('-L') else []
        jobs.append((f'{c}_rad', [base_c, '--radiator', '--cscale', '0.2'] + extra))
    for c in C4:                                                    # option 3: scenario MPC, 10 scenarios
        jobs.append((f'{c}_stoch', [c, '--scen', '10']))
    for y in (2022, 2023, 2024):                                    # option 1: grid years
        if os.path.exists(os.path.join(ROOT, 'data', 'processed', f'signals_hourly_g{y}.parquet')):
            for c in C6:
                jobs.append((f'{c}_g{y}', [c, '--sigfile', f'signals_hourly_g{y}.parquet']))
todo = [(t, a) for t, a in jobs if not os.path.exists(os.path.join(RES, 'runs', t + '.json'))]
log = open(os.path.join(ROOT, 'logs', 'run_log.txt'), 'a')
print(f'{len(jobs)} planned, {len(todo)} to run', file=log, flush=True)
env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
running, done = [], len(jobs) - len(todo)
while todo or running:
    while todo and len(running) < 3:
        t, a = todo.pop(0)
        p = subprocess.Popen([PY, '05_simulate.py'] + a + ['--tag', t], cwd=os.path.dirname(os.path.abspath(__file__)),
                             stdout=open(os.path.join(ROOT, 'logs', f'sim_{t}.log'), 'w'), stderr=subprocess.STDOUT, env=env,
                             creationflags=0x4000)
        running.append((t, p, time.time()))
    for r in running[:]:
        if r[1].poll() is not None:
            running.remove(r); done += 1
            ok = os.path.exists(os.path.join(RES, 'runs', r[0] + '.json'))
            print(f'{time.strftime("%H:%M:%S")} {r[0]} rc={r[1].returncode} ok={ok} {time.time()-r[2]:.0f}s  [{done}/{len(jobs)}]', file=log, flush=True)
    time.sleep(1)
print('ALL DONE', file=log, flush=True)
