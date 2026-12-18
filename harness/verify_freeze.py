"""Verify the Note 16 freeze manifest (model-free except the checkpoint hash).

  .venv/bin/python -W ignore harness/verify_freeze.py      -> prints ALL_PASS / FAIL
Checks: every hashed source/doc/candidate file/families list; checkpoint hash; set disjointness;
frozen candidates replay byte-identically and satisfy validity rules; d_native<1 <=> native success.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lewm_harness as H  # noqa: E402

MAN = H.ROOT / 'freeze/MANIFEST-n16-v1.json'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify(replay_all: bool = True) -> dict:
    from n16 import candidates as C
    from n16 import metrics as M
    root = H.ROOT
    m = json.loads(MAN.read_text())
    checks = {}
    checks['sources'] = all(sha(root / p) == h for p, h in m['sources'].items())
    checks['docs'] = all(h != 'MISSING' and (root / p).exists() and sha(root / p) == h for p, h in m['docs'].items())
    checks['families_json'] = sha(root / 'freeze/families.json') == m['families_json_sha256']
    checks['confirmatory_final'] = sha(root / 'freeze/confirmatory_final.json') == m['confirmatory_final_sha256']
    checks['candidate_files'] = all(sha(root / 'freeze/candidates' / k) == v for k, v in m['candidate_files'].items())
    checks['weights'] = sha(root / 'checkpoints/lewm-pusht/weights.pt') == m['model']['weights_sha256']
    checks['lowdim'] = sha(H.LOWDIM) == m['data']['lowdim_npz_sha256']
    sets = json.loads((root / 'freeze/families.json').read_text())
    conf = set(m['confirmatory_episodes'])
    other = {f['episode'] for k in ('calibration', 'dev', 'calibration_r2') for f in sets[k]}
    checks['disjoint'] = not (conf & other) and len(conf) == 96 == m['n_confirmatory']
    fams = json.loads((root / 'freeze/confirmatory_final.json').read_text())['families']
    env = H.make_env()
    env.reset(seed=0)
    ok_replay = ok_valid = ok_succ = True
    for f in (fams if replay_all else fams[:8]):
        z = np.load(root / 'freeze/candidates' / f"ep{f['episode']:05d}.npz")
        valid = z['valid']
        if not valid[0] or valid.sum() < 6:
            ok_valid = False
        for i, n in enumerate(C.NAMES):
            acts, states = z[f'{n}__actions'], z[f'{n}__states']
            if not np.array_equal(C.replay(env, f['s0'], f['sg'], acts), states):
                ok_replay = False
            if valid[i]:
                amax = C.AMAX_EXPERT if n in ('C1_expert', 'C8_expert_rev') else C.AMAX
                if np.any(np.linalg.norm(acts, axis=1) > amax + 1e-9) or \
                        np.any(states[:, :4] <= C.ARENA_LO) or np.any(states[:, :4] >= C.ARENA_HI):
                    ok_valid = False
            ph = M.physical(f['sg'], states[-1])
            if (ph['d_native'] < 1) != ph['success_native']:
                ok_succ = False
    checks['replay_byte_identical'] = ok_replay
    checks['candidate_validity'] = ok_valid
    checks['dnative_iff_native_success'] = ok_succ
    return {'checks': checks, 'all_pass': all(checks.values())}


if __name__ == '__main__':
    r = verify()
    print(json.dumps(r, indent=1))
    print('ALL_PASS' if r['all_pass'] else 'FAIL')
    sys.exit(0 if r['all_pass'] else 1)
