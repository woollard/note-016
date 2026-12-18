"""Independent verification for the Note 16 package (numpy + stdlib only; no project code imported).

Run from the package root:  python3 scripts/verify.py
Recomputes from raw simulator states and raw latent costs:
  - d_native from terminal states and goal states (vs recorded phys)
  - native success <=> d_native < 1
  - per-family agreement A for the primary (C1 excluded), all-8 and C1+C8-excluded sets
  - S1 (enc vs phys), S2 (pred vs enc), reversal rates, family inclusion
  - means and the 10,000-resample percentile bootstrap CIs (seed 16999)
  - the C1 positive-control rank counts
and checks every value against results/analysis.json and summary_stats.json. Prints ALL_PASS or FAIL lines.
"""
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parents[1]
TAU, LREL, LABS, MINP = 0.115, 1e-6, 1e-6, 7
POS, ANG = 20.0, math.pi / 9
SETS = {'noC1': {'C1_expert'}, 'all': set(), 'noC1C8': {'C1_expert', 'C8_expert_rev'}}
fails = []


def check(name, ok, detail=''):
    if not ok:
        fails.append(name)
    print(('PASS ' if ok else 'FAIL ') + name + (f'  {detail}' if detail and not ok else ''))


def ang_err(g, c):
    d = abs(g[4] - c[4]) % (2 * math.pi)
    return min(d, 2 * math.pi - d)


def d_native(g, c):
    return max(float(np.linalg.norm(g[:4] - c[:4])) / POS, ang_err(g, c) / ANG)


def tied(a, b):
    return abs(a - b) <= LREL * max(abs(a), abs(b)) + LABS


def agree(ref, lat, ref_latent=False):
    conc = disc = lt = 0
    for i, j in itertools.combinations(range(len(ref)), 2):
        if (tied(ref[i], ref[j]) if ref_latent else abs(ref[i] - ref[j]) < TAU):
            continue
        if tied(lat[i], lat[j]):
            lt += 1
        elif np.sign(ref[i] - ref[j]) == np.sign(lat[i] - lat[j]):
            conc += 1
        else:
            disc += 1
    n = conc + disc + lt
    return ((conc + 0.5 * lt) / n if n else float('nan')), (disc / n if n else float('nan')), n


def boot(v, n):
    idx = np.random.default_rng(16999).integers(0, n, size=(10000, n))
    bs = np.asarray(v, float)[idx].mean(1)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return float(np.mean(v)), float(lo), float(hi)


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(b))


rec = json.loads((P / 'data/raw/families.json').read_text())
frozen = {f['episode']: f for f in json.loads((P / 'data/frozen/confirmatory_final.json').read_text())['families']}
ana = json.loads((P / 'results/analysis.json').read_text())
summ = json.loads((P / 'results/summary_stats.json').read_text())
check('96 confirmatory families recorded', len(rec) == 96 and {r['episode'] for r in rec} == set(frozen))

bad_phys, bad_succ = 0, 0
rows = []
for r in rec:
    g = np.asarray(frozen[r['episode']]['sg'], float)
    z = np.load(P / 'data/raw' / f"ep{r['episode']:05d}.npz")
    v = r['valid']
    dn = {}
    for n in v:
        c = z[f'{n}__states'][-1]
        dn[n] = d_native(g, c)
        bad_phys += not close(dn[n], r['phys'][n]['d_native'], 1e-9)
        bad_succ += (dn[n] < 1) != bool(r['phys'][n]['success_native'])
    row = {'ep': r['episode']}
    for tag, ex in SETS.items():
        names = [n for n in v if n not in ex]
        d = [dn[n] for n in names]
        cp = [r['C_pred'][n] for n in names]
        ce = [r['C_enc'][n] for n in names]
        A, rev, nret = agree(d, cp)
        row[tag] = {'A': A, 'rev': rev, 'ret': nret, 'S1': agree(d, ce)[0], 'S2': agree(ce, cp, True)[0]}
    if 'C1_expert' in v:
        i = v.index('C1_expert')
        cpa = [r['C_pred'][n] for n in v]
        row['c1_rank_pred'] = 1 + sum(x < cpa[i] for x in cpa)
        row['c1_success'] = dn['C1_expert'] < 1
    rows.append(row)
check('d_native recomputed from raw states matches records', bad_phys == 0, f'{bad_phys} mismatches')
check('native success <=> d_native < 1', bad_succ == 0, f'{bad_succ} mismatches')
inc = [x for x in rows if x['noC1']['ret'] >= MINP]
check('family inclusion count', len(inc) == ana['n_included'], f"{len(inc)} vs {ana['n_included']}")
for tag in SETS:
    for k in ('A', 'S1', 'S2', 'rev'):
        m, lo, hi = boot([x[tag][k] for x in inc], len(inc))
        a = ana[tag][k]
        check(f'{tag}.{k} mean/CI', close(m, a['mean']) and close(lo, a['ci_lo']) and close(hi, a['ci_hi']),
              f"{(m, lo, hi)} vs {(a['mean'], a['ci_lo'], a['ci_hi'])}")
check('primary is the C1-excluded set', close(ana['primary']['mean'], ana['noC1']['A']['mean']))
check('summary_stats primary matches analysis', close(summ['primary']['mean'], ana['primary']['mean']))
pc = ana['positive_control_C1']
cnt = {str(k): sum(1 for x in inc if x.get('c1_rank_pred') == k) for k in range(1, 9)}
check('C1 rank-under-C_pred counts', cnt == pc['rank_C_pred_counts'], f'{cnt}')
check('C1 success rate', close(float(np.mean([x['c1_success'] for x in inc])), pc['success_rate']))
print('ALL_PASS' if not fails else f'FAIL ({len(fails)}): {fails}')
sys.exit(0 if not fails else 1)
