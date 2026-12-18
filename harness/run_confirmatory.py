"""Note 16 CONFIRMATORY runner. NOT AUTHORISED until the owner approves the frozen protocol.

  .venv/bin/python -W ignore harness/run_confirmatory.py results/n16-v1
Refuses to run unless (1) freeze/AUTHORIZATION.json has confirmatory_authorized=true,
(2) verify_freeze passes (all hashes), (3) the frozen candidates replay byte-identically.
Integrity stop: any mismatch aborts before analysis. Single complete run; no interim looks.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lewm_harness as H  # noqa: E402
from n16 import candidates as C  # noqa: E402
from n16.scoring import assert_allowed  # noqa: E402
from run_calibration import fetch_dataset_frames, record_family  # noqa: E402
from verify_freeze import verify  # noqa: E402


def load_frozen(ep):
    z = np.load(H.ROOT / 'freeze/candidates' / f'ep{ep:05d}.npz')
    names = [str(x) for x in z['names']]
    assert tuple(names) == C.NAMES
    return {n: {'actions': z[f'{n}__actions'], 'states': z[f'{n}__states'], 'valid': bool(z['valid'][i]),
                'reason': None, 'variant': int(z['variant'][i])} for i, n in enumerate(names)}


def main(out_dir):
    assert_allowed('confirmatory')
    rep = verify()
    if not rep['all_pass']:
        raise SystemExit(f'INTEGRITY STOP: freeze verification failed: {rep}')
    torch.manual_seed(0)
    torch.set_num_threads(4)
    out = H.ROOT / out_dir
    out.mkdir(parents=True, exist_ok=False)
    fams = json.loads((H.ROOT / 'freeze/confirmatory_final.json').read_text())['families']
    env = H.make_env()
    env.reset(seed=0)
    model = H.build_model('cpu')
    scaler = H.ActionScaler()
    ds_goal = fetch_dataset_frames([f['goal_row'] for f in fams])
    rows = []
    for f in fams:
        cands = load_frozen(f['episode'])
        for n, c in cands.items():
            if not np.array_equal(C.replay(env, f['s0'], f['sg'], c['actions']), c['states']):
                raise SystemExit(f"INTEGRITY STOP: replay mismatch ep {f['episode']} {n}")
        rec = record_family(model, scaler, env, f, cands, 'confirmatory', ds_goal[f['goal_row']], out)
        if not (rec['resim_byte_identical'] and rec['goal_emb_native_matches'] and rec['cost_rel_err_max'] <= 1e-5):
            raise SystemExit(f"INTEGRITY STOP: ep {f['episode']}")
        rows.append(rec)
    (out / 'families.json').write_text(json.dumps(rows, indent=1, default=float))
    print('confirmatory records written:', len(rows))


if __name__ == '__main__':
    main(*sys.argv[1:])
