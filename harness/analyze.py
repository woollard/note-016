"""Note 16 analysis (pre-registered; PROPOSED). Runs unchanged on calibration-format records.

Usage: .venv/bin/python -W ignore harness/analyze.py <records_dir> <out_json>
  records_dir must contain families.json (+ ep*.npz) as written by run_calibration / run_confirmatory.

Unit: start-state family (one per dataset episode); all uncertainty by resampling families.

PRIMARY (Amendment 1: candidates C2-C8, C1 excluded; all-8 and no-C1/C8 are secondaries; C1 = positive control).
  For family s with valid candidates (K_s >= 6):
  d_i = d_native at t=25; c_i = native C_pred; retained pairs P_s = {i<j : |d_i-d_j| >= tau=0.115};
  A_s = (#concordant + 0.5 #latent-ties) / |P_s|  (latent tie |dc| <= 1e-6 max|c| + 1e-6);
  families with |P_s| < 7 are excluded and counted ("no meaningful physical variation");
  estimand = unweighted mean of A_s; 95% percentile bootstrap over families, B=10000, seed 16999.
  Reference values: 0.5 = no ordering information, 1.0 = identical ordering. No NHST decision;
  P(A_s > 0.5) reported as an interpretation aid.
SECONDARY (same families/pairs/ties/bootstrap):
  S1 A(d_native, C_enc)  latent geometry (encoded ACTUAL outcome, same cost function)
  S2 A(C_enc, C_pred)    predictor fidelity (reference ties use the latent rule)
  S3 strict reversal rate = discordant/|P_s|
  S4 regret = d(argmin C_pred) - min d; fraction within tau; native success of argmin C_pred
  S5 A(d_block, C_pred); agent-weight sweep A(d_w, C_pred), w in {0,.25,.5,1,2,4};
     paired bootstrap A(w=1) - A(w=0)
  S6 attribution cross-tab over physically untied pairs without latent ties:
     (C_enc correct?) x (C_pred correct?) -> both_ok / enc_wrong_pred_ok / enc_ok_pred_wrong / both_wrong,
     family-averaged proportions with bootstrap CIs; co-occurrence frequencies only, NOT additive
     contributions, no independence assumed.
  S7 primary excluding pairs with C1, and with C1 or C8 (expert-derived)
  S8 primary with C_pred against the dataset goal frame
  S9 per-block ||z_pred_b - z(o_5b)||^2, b=1..5 (median, IQR)
  S10 sensitivity rows: angle x0.5/x2, agent-only, block-position-only, hypot
  Paired contrasts S1-primary and S2-primary: paired family bootstrap (same resampled indices).
Fixed-horizon scope: these characterise ranking of 8 fixed 25-step sequences by terminal cost,
not CEM planning success; a locally worse candidate may be a useful first leg of a longer plan.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lewm_harness as H  # noqa: E402
from n16 import metrics as M  # noqa: E402

B, SEED = 10000, 16999


def _boot_idx(n):
    return np.random.default_rng(SEED).integers(0, n, size=(B, n))


def _ci(vals, idx):
    v = np.asarray(vals, float)
    bs = v[idx].mean(1)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return {'mean': float(v.mean()), 'ci_lo': float(lo), 'ci_hi': float(hi), 'sd': float(v.std(ddof=1)), 'n': len(v)}


# Candidate sets (AMENDMENT-1, owner decision 2026-11-26, calibration-informed, before any confirmatory inference)
SETS = {'noC1': {'C1_expert'},                      # PRIMARY
        'all': set(),                               # secondary (reported prominently)
        'noC1C8': {'C1_expert', 'C8_expert_rev'}}   # secondary (expert-derived sensitivity)
PRIMARY_SET = 'noC1'
SCALARS = ['A', 'S1', 'S2', 'rev', 'S8', 'regret', 'sens_hypot', 'sens_ang_x0.5', 'sens_ang_x2', 'sens_agent_only',
           'sens_block_pos_only'] + [f'w{w}' for w in M.AGENT_WEIGHTS] + \
          ['att_both_ok', 'att_enc_wrong_pred_ok', 'att_enc_ok_pred_wrong', 'att_both_wrong']


def _rank(vals, i):
    """1 = lowest value; ties share the best rank."""
    return int(1 + sum(v < vals[i] for v in vals))


def _set_row(r, names, sg, states):
    dn = [r['phys'][n]['d_native'] for n in names]
    cp = [r['C_pred'][n] for n in names]
    ce = [r['C_enc'][n] for n in names]
    prim = M.agreement(dn, cp)
    row = {'K': len(names), 'retained': prim['retained'], 'A': prim['A'], 'rev': prim['reversal_rate'],
           'S1': M.agreement(dn, ce)['A'], 'S2': M.agreement(ce, cp, phys_is_latent=True)['A'],
           'S8': M.agreement(dn, [r['C_pred_dsgoal'][n] for n in names])['A']}
    for w in M.AGENT_WEIGHTS:
        row[f'w{w}'] = M.agreement([M.d_weighted(sg, states[n], w) for n in names], cp)['A']
    for k in ('sens_hypot', 'sens_ang_x0.5', 'sens_ang_x2', 'sens_agent_only', 'sens_block_pos_only'):
        row[k] = M.agreement([r['phys'][n][k] for n in names], cp)['A']
    rg = M.regret(dn, cp)
    row['regret'] = rg['regret']
    row['regret_within_tau'] = rg['picked_is_best_within_tau']
    row['pick'] = names[rg['pick']]
    row['pick_success'] = r['phys'][names[rg['pick']]]['success_native']
    row['any_success'] = any(r['phys'][n]['success_native'] for n in names)
    att = M.attribution(dn, ce, cp)
    tot = sum(att[k] for k in ('both_ok', 'enc_wrong_pred_ok', 'enc_ok_pred_wrong', 'both_wrong'))
    for k in ('both_ok', 'enc_wrong_pred_ok', 'enc_ok_pred_wrong', 'both_wrong'):
        row[f'att_{k}'] = att[k] / tot if tot else float('nan')
        row[f'attn_{k}'] = att[k]
    return row


def analyze(rec_dir: Path) -> dict:
    R = json.loads((rec_dir / 'families.json').read_text())
    fams = {}
    for k in ('calibration', 'confirmatory', 'dev', 'calibration_r2'):
        for f in json.loads((H.ROOT / 'freeze/families.json').read_text())[k]:
            fams[f['episode']] = f
    per = []
    for r in R:
        v = r['valid']
        sg = np.asarray(fams[r['episode']]['sg'])
        z = np.load(rec_dir / f"ep{r['episode']:05d}.npz")
        states = {n: z[f'{n}__states'][-1] for n in v}
        row = {'episode': r['episode'], 'valid': v}
        for tag, ex in SETS.items():
            row[tag] = _set_row(r, [n for n in v if n not in ex], sg, states)
        # family inclusion is decided once, on the PRIMARY set, and applied to every set (paired comparisons)
        row['included'] = row[PRIMARY_SET]['retained'] >= M.MIN_UNTIED_PAIRS
        # positive control: C1 (always valid by family rule)
        if 'C1_expert' in v:
            dn = [r['phys'][n]['d_native'] for n in v]
            i = v.index('C1_expert')
            row['C1'] = {'success_native': bool(r['phys']['C1_expert']['success_native']),
                         'd_native': float(r['phys']['C1_expert']['d_native']),
                         'rank_phys': _rank(dn, i), 'rank_C_enc': _rank([r['C_enc'][n] for n in v], i),
                         'rank_C_pred': _rank([r['C_pred'][n] for n in v], i), 'K': len(v)}
        row['horizon'] = np.median([r['pred_vs_enc_per_block'][n] for n in v], axis=0).tolist()
        per.append(row)
    inc = [p for p in per if p['included']]
    idx = _boot_idx(len(inc))
    out = {'n_families': len(per), 'n_included': len(inc), 'n_excluded_no_variation': len(per) - len(inc),
           'excluded_episodes': [p['episode'] for p in per if not p['included']],
           'primary_set': PRIMARY_SET, 'sets': {k: sorted(v) for k, v in SETS.items()},
           'bootstrap': {'B': B, 'seed': SEED, 'type': 'percentile, families'}}
    for tag in SETS:
        col = lambda k: [p[tag][k] for p in inc]  # noqa: E731
        o = {k: _ci(col(k), idx) for k in SCALARS}
        o['A']['frac_families_above_0.5'] = float(np.mean([a > 0.5 for a in col('A')]))
        for name, a, b in (('S1_minus_A', 'S1', 'A'), ('S2_minus_A', 'S2', 'A'), ('w1_minus_w0', 'w1.0', 'w0.0')):
            o[name] = _ci(np.asarray(col(a)) - np.asarray(col(b)), idx)
        o['regret_within_tau_frac'] = float(np.mean(col('regret_within_tau')))
        o['pick_success_rate'] = float(np.mean(col('pick_success')))
        o['any_success_rate'] = float(np.mean(col('any_success')))
        o['retained_pairs_total'] = int(sum(col('retained')))
        o['pairs_total'] = int(sum(k * (k - 1) // 2 for k in col('K')))
        o['attribution_counts_pooled'] = {k: int(sum(col(f'attn_{k}'))) for k in
                                          ('both_ok', 'enc_wrong_pred_ok', 'enc_ok_pred_wrong', 'both_wrong')}
        o['retained_below_min_in_this_set'] = int(sum(p[tag]['retained'] < M.MIN_UNTIED_PAIRS for p in inc))
        out[tag] = o
    out['primary'] = out[PRIMARY_SET]['A']
    out['all_minus_primary'] = _ci(np.asarray([p['all']['A'] for p in inc]) - np.asarray([p['noC1']['A'] for p in inc]), idx)
    c1 = [p['C1'] for p in inc if 'C1' in p]
    out['positive_control_C1'] = {
        'n': len(c1), 'success_rate': float(np.mean([c['success_native'] for c in c1])),
        'd_native_median': float(np.median([c['d_native'] for c in c1])),
        'rank1_phys_frac': float(np.mean([c['rank_phys'] == 1 for c in c1])),
        'rank1_C_enc_frac': float(np.mean([c['rank_C_enc'] == 1 for c in c1])),
        'rank1_C_pred_frac': float(np.mean([c['rank_C_pred'] == 1 for c in c1])),
        'rank_C_pred_counts': {str(k): int(sum(c['rank_C_pred'] == k for c in c1)) for k in range(1, 9)},
        'rank_C_enc_counts': {str(k): int(sum(c['rank_C_enc'] == k for c in c1)) for k in range(1, 9)}}
    h = np.asarray([p['horizon'] for p in inc])
    out['S9_horizon_median'] = np.median(h, 0).tolist()
    out['S9_horizon_iqr'] = [np.quantile(h, 0.25, 0).tolist(), np.quantile(h, 0.75, 0).tolist()]
    out['per_family'] = per
    return out


if __name__ == '__main__':
    rec, dst = Path(sys.argv[1]), Path(sys.argv[2])
    res = analyze(rec)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ('n_families', 'n_included', 'primary', 'all_minus_primary', 'positive_control_C1')}, indent=1))
