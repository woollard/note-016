"""Note 16 calibration runner. CALIBRATION DATA ONLY (never pooled with confirmatory).

Usage: .venv/bin/python -W ignore harness/run_calibration.py calibration calib/v1
Evaluates the pre-registered criteria K1-K7 of docs/CALIBRATION-PLAN.md (tag calib-criteria-v1).
Refuses the confirmatory set (scoring.assert_allowed).
"""
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lewm_harness as H  # noqa: E402
from n16 import candidates as C  # noqa: E402
from n16 import metrics as M  # noqa: E402
from n16.scoring import assert_allowed, score_family  # noqa: E402

CRIT = {  # mirrors docs/CALIBRATION-PLAN.md section 3; changing these requires a new tag
    'K1_cost_rel_tol': 1e-5, 'K1_goal_atol': 1e-5,
    'K2_overall_valid_frac': 0.85, 'K2_min_valid_per_family': 6, 'K2_families_needed': 14,
    'K3_families_needed': 14,
    'K4_latent_ratio_max': 0.10, 'K4_families_needed': 14,
    'K5_ratio_max': 0.50,
    'K6_sd_max': 0.375,
    'K7_latent_tie_frac_max': 0.01,
}
PHYS_KEYS = ['d_native', 'd_block', 'sens_hypot', 'sens_ang_x0.5', 'sens_ang_x2', 'sens_agent_only', 'sens_block_pos_only']


def fetch_dataset_frames(rows):
    import lance
    from PIL import Image
    ds = lance.dataset('hf://datasets/galilai-group/lewm-pusht/pusht_expert_train.lance')
    tb = ds.take(sorted(rows), columns=['episode_idx', 'step_idx', 'pixels'])
    out = {}
    for r, b in zip(sorted(rows), tb.column('pixels')):
        out[r] = np.array(Image.open(io.BytesIO(b.as_py())).convert('RGB'))
    return out


def record_family(model, scaler, env, f, cands, set_name, ds_goal_frame, out):
    """Score one family with already-generated (model-free) candidates; save raw npz; return record."""
    s0, sg = np.asarray(f['s0']), np.asarray(f['sg'])
    valid = [n for n in C.NAMES if cands[n]['valid']]
    resim_ok = all(np.array_equal(C.replay(env, s0, sg, cands[n]['actions']), cands[n]['states']) for n in C.NAMES)
    _, rinfo = H.reset_to(env, s0, sg)
    sc = score_family(model, scaler, env, f, {n: cands[n] for n in valid}, set_name)
    sc_ds = score_family(model, scaler, env, f, {n: cands[n] for n in valid}, set_name, goal_frame=ds_goal_frame)
    sim_goal = H.render_state(env, sg)
    z = H.encode_frames(model, np.stack([sim_goal, ds_goal_frame]))
    phys = {n: M.physical(sg, cands[n]['states'][-1]) for n in C.NAMES}
    start_phys = M.physical(sg, s0)
    rec = {
        'episode': f['episode'], 'start_row': f['start_row'], 'valid': valid,
        'invalid': {n: cands[n]['reason'] for n in C.NAMES if not cands[n]['valid']},
        'variants': {n: cands[n]['variant'] for n in C.NAMES},
        'resim_byte_identical': resim_ok,
        'block_speed_after_reset': rinfo['block_speed_after_reset'],
        'goal_emb_native_matches': sc['goal_emb_native_matches'],
        'cost_rel_err_max': max(abs(c['C_pred'] - c['C_pred_decomposed']) / max(1.0, abs(c['C_pred']))
                                for c in sc['cand'].values()),
        'goal_sim_vs_dataset_latent': float(H.sqdist(z[0], z[1])),
        'goal_sim_vs_dataset_px': float(np.abs(sim_goal.astype(int) - ds_goal_frame.astype(int)).mean()),
        'C_enc_start': float(sc['cand'][valid[0]]['C_enc_start']),
        'start_phys': start_phys,
        'phys': {n: phys[n] for n in valid},
        'C_pred': {n: sc['cand'][n]['C_pred'] for n in valid},
        'C_enc': {n: sc['cand'][n]['C_enc'] for n in valid},
        'C_pred_dsgoal': {n: sc_ds['cand'][n]['C_pred'] for n in valid},
        'pred_vs_enc_per_block': {n: sc['cand'][n]['pred_vs_enc_per_block'] for n in valid},
    }
    dn = [phys[n]['d_native'] for n in valid]
    cp = [rec['C_pred'][n] for n in valid]
    ce = [rec['C_enc'][n] for n in valid]
    rec['agree'] = {
        'primary_dnative_vs_pred': M.agreement(dn, cp),
        'dnative_vs_enc': M.agreement(dn, ce),
        'enc_vs_pred': M.agreement(ce, cp, phys_is_latent=True),
        'dnative_vs_pred_dsgoal': M.agreement(dn, [rec['C_pred_dsgoal'][n] for n in valid]),
    }
    for k in PHYS_KEYS[1:]:
        rec['agree'][f'{k}_vs_pred'] = M.agreement([phys[n][k] for n in valid], cp)
    rec['attribution'] = M.attribution(dn, ce, cp)
    rec['regret_pred'] = M.regret(dn, cp)
    rec['regret_enc'] = M.regret(dn, ce)
    np.savez_compressed(out / f"ep{f['episode']:05d}.npz",
                        **{f'{n}__actions': cands[n]['actions'] for n in C.NAMES},
                        **{f'{n}__states': cands[n]['states'] for n in C.NAMES},
                        **{f'{n}__z_act': sc['cand'][n]['z_act'] for n in valid},
                        **{f'{n}__z_pred': sc['cand'][n]['z_pred'] for n in valid},
                        z_goal=sc['z_goal'], ds_goal_frame=ds_goal_frame)
    return rec


def main(set_name, out_dir):
    assert_allowed(set_name)
    torch.manual_seed(0)
    torch.set_num_threads(4)
    out = H.ROOT / out_dir
    out.mkdir(parents=True, exist_ok=True)
    fams = json.loads((H.ROOT / 'freeze/families.json').read_text())[set_name]
    d = np.load(H.LOWDIM)
    act = d['action'].astype(np.float64)
    env = H.make_env()
    env.reset(seed=0)
    model = H.build_model('cpu')
    scaler = H.ActionScaler()
    t0 = time.time()
    ds_goal = fetch_dataset_frames([f['goal_row'] for f in fams])
    t_fetch = time.time() - t0

    rows = []
    t0 = time.time()
    for f in fams:
        s0, sg = np.asarray(f['s0']), np.asarray(f['sg'])
        cands = C.generate(env, s0, sg, act[f['start_row']:f['start_row'] + 25])
        rows.append(record_family(model, scaler, env, f, cands, set_name, ds_goal[f['goal_row']], out))
    t_run = time.time() - t0

    # ---------------- criteria
    nf = len(rows)
    nvalid = [len(r['valid']) for r in rows]
    prim = [r['agree']['primary_dnative_vs_pred'] for r in rows]
    untied = [p['retained'] for p in prim]
    A = [p['A'] for p, u in zip(prim, untied) if u >= M.MIN_UNTIED_PAIRS]
    lt = sum(p['latent_ties'] for p in prim) / max(1, sum(untied))
    ratio_goal = [r['goal_sim_vs_dataset_latent'] / r['C_enc_start'] for r in rows]
    k5 = [r['pred_vs_enc_per_block']['C1_expert'][-1] / r['C_enc_start'] for r in rows if 'C1_expert' in r['pred_vs_enc_per_block']]
    sdA = float(np.std(A, ddof=1)) if len(A) > 1 else float('nan')
    K = {
        'K1_integrity': all(r['resim_byte_identical'] and r['goal_emb_native_matches'] and
                            r['cost_rel_err_max'] <= CRIT['K1_cost_rel_tol'] and r['block_speed_after_reset'] == 0.0
                            for r in rows),
        'K2_validity': (sum(nvalid) / (8 * nf) >= CRIT['K2_overall_valid_frac'] and
                        sum(v >= CRIT['K2_min_valid_per_family'] for v in nvalid) >= CRIT['K2_families_needed'] and
                        all('C1_expert' in r['valid'] for r in rows)),
        'K3_physical_variation': sum(u >= M.MIN_UNTIED_PAIRS for u in untied) >= CRIT['K3_families_needed'],
        'K4_goal_image': sum(x <= CRIT['K4_latent_ratio_max'] for x in ratio_goal) >= CRIT['K4_families_needed'],
        'K5_action_norm_sanity': bool(np.median(k5) <= CRIT['K5_ratio_max']),
        'K6_precision': bool(sdA <= CRIT['K6_sd_max']),
        'K7_latent_ties': bool(lt <= CRIT['K7_latent_tie_frac_max']),
    }
    summary = {
        'label': 'CALIBRATION DATA - not confirmatory, never pooled',
        'set': set_name, 'n_families': nf, 'criteria_values': CRIT, 'criteria_pass': K,
        'all_pass': all(K.values()),
        'valid_candidates': sum(nvalid), 'valid_frac': sum(nvalid) / (8 * nf),
        'invalid_by_candidate': {n: sum(n in r['invalid'] for r in rows) for n in C.NAMES},
        'invalid_reasons': [r['invalid'] for r in rows],
        'untied_pairs_per_family': untied, 'phys_ties_per_family': [p['ref_ties'] for p in prim],
        'latent_tie_frac': lt, 'sd_A_primary': sdA, 'n_A': len(A),
        'projected_halfwidth_n96': 1.96 * sdA / np.sqrt(96),
        'goal_latent_ratio': ratio_goal, 'goal_px_diff': [r['goal_sim_vs_dataset_px'] for r in rows],
        'k5_ratio': k5,
        'seconds': {'fetch': t_fetch, 'run': t_run},
    }
    (out / 'families.json').write_text(json.dumps(rows, indent=1, default=float))
    (out / 'summary.json').write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({k: summary[k] for k in ('criteria_pass', 'all_pass', 'valid_frac', 'sd_A_primary',
                                              'latent_tie_frac', 'untied_pairs_per_family', 'seconds')}, indent=1, default=float))


if __name__ == '__main__':
    main(*sys.argv[1:])
