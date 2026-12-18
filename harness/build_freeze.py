"""Build the PROPOSED freeze: confirmatory candidate arrays (simulator only, no model) and the manifest.

  .venv/bin/python -W ignore harness/build_freeze.py
Writes freeze/candidates/ep*.npz, freeze/confirmatory_final.json, freeze/MANIFEST-n16-v1.json.
Generation-time family exclusion (C1 invalid or < 6 valid) -> replaced by the next reserve episode.
"""
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lewm_harness as H  # noqa: E402
from n16 import candidates as C  # noqa: E402

FREEZE = H.ROOT / 'freeze'
HASHED_SOURCES = [
    'harness/lewm_harness.py', 'harness/n16/__init__.py', 'harness/n16/states.py', 'harness/n16/candidates.py',
    'harness/n16/metrics.py', 'harness/n16/scoring.py', 'harness/build_sets.py', 'harness/build_freeze.py',
    'harness/run_calibration.py', 'harness/run_confirmatory.py', 'harness/analyze.py', 'harness/verify_freeze.py',
]
HASHED_DOCS = ['docs/PROTOCOL.md', 'docs/PHYSICAL-OBJECTIVE.md', 'docs/CALIBRATION-PLAN.md', 'docs/FIGURES.md',
               'docs/ANALYSIS-PLAN.md', 'docs/AMENDMENT-1.md', 'calib/CALIBRATION-RESULTS.md', 'docs/requirements-lock.txt']


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def family_ok(cands) -> tuple[bool, str | None]:
    nv = sum(c['valid'] for c in cands.values())
    if not cands['C1_expert']['valid']:
        return False, 'C1 invalid'
    if nv < 6:
        return False, f'only {nv} valid candidates'
    return True, None


def generate_frozen():
    sets = json.loads((FREEZE / 'families.json').read_text())
    d = np.load(H.LOWDIM)
    act = d['action'].astype(np.float64)
    env = H.make_env()
    env.reset(seed=0)
    out_dir = FREEZE / 'candidates'
    out_dir.mkdir(parents=True, exist_ok=True)
    final, replaced = [], []
    reserve = list(sets['reserve'])
    queue = list(sets['confirmatory'])
    while len(final) < 96:
        if not queue:
            if not reserve:
                raise RuntimeError('reserve exhausted')
            queue.append(reserve.pop(0))
        f = queue.pop(0)
        cands = C.generate(env, f['s0'], f['sg'], act[f['start_row']:f['start_row'] + 25])
        ok, why = family_ok(cands)
        if not ok:
            replaced.append({'episode': f['episode'], 'reason': why})
            continue
        np.savez_compressed(out_dir / f"ep{f['episode']:05d}.npz",
                            **{f'{n}__actions': c['actions'] for n, c in cands.items()},
                            **{f'{n}__states': c['states'] for n, c in cands.items()},
                            valid=np.array([cands[n]['valid'] for n in C.NAMES]),
                            variant=np.array([cands[n]['variant'] for n in C.NAMES]),
                            names=np.array(C.NAMES))
        final.append({**f, 'invalid': {n: c['reason'] for n, c in cands.items() if not c['valid']}})
    (FREEZE / 'confirmatory_final.json').write_text(json.dumps(
        {'families': final, 'replaced_at_generation': replaced,
         'reserve_used': len(sets['reserve']) - len(reserve)}, indent=1))
    return final, replaced


def build_manifest(final, replaced):
    root = H.ROOT
    sets = json.loads((FREEZE / 'families.json').read_text())
    import torch
    import transformers
    man = {
        'manifest': 'MANIFEST-n16-v1', 'status': 'PROPOSED - not frozen; confirmatory run NOT authorised',
        'created': '2026-11-26',
        'model': {'repo': 'quentinll/lewm-pusht', 'revision': '22b330c28c27ead4bfd1888615af1340e3fe9052',
                  'weights_sha256': H.EXPECTED_WEIGHTS_SHA256,
                  'config_sha256': sha(root / 'checkpoints/lewm-pusht/config.json')},
        'code': {'stable-worldmodel': '21446f1ede6d5284e981bd7b47f432b994e6d812',
                 'le-wm': '8edfeb336732b5f3ce7b8b210d0ba370a09e2cac'},
        'env': {'python': platform.python_version(), 'torch': torch.__version__,
                'transformers': transformers.__version__, 'platform': platform.platform()},
        'data': {'lowdim_npz_sha256': sha(H.LOWDIM), 'lance_revision': 'ea321e392348e3c65a18ab0d685f00e57be2c3e0'},
        'seeds': {'family_permutation': 16100, 'bootstrap': 16999, 'torch_manual_seed': 0},
        'families_json_sha256': sha(FREEZE / 'families.json'),
        'confirmatory_final_sha256': sha(FREEZE / 'confirmatory_final.json'),
        'n_confirmatory': len(final), 'replaced_at_generation': replaced,
        'calibration_episodes': [f['episode'] for f in sets['calibration']],
        'confirmatory_episodes': [f['episode'] for f in final],
        'candidate_files': {f"ep{f['episode']:05d}.npz": sha(FREEZE / 'candidates' / f"ep{f['episode']:05d}.npz")
                            for f in final},
        'sources': {p: sha(root / p) for p in HASHED_SOURCES},
        'docs': {p: (sha(root / p) if (root / p).exists() else 'MISSING') for p in HASHED_DOCS},
        'tags': {'criteria': 'calib-criteria-v1', 'calibration': 'calib-v1-run', 'freeze': 'n16-v1-frozen'},
        'amendments': ['docs/AMENDMENT-1.md (C1 excluded from primary; owner 2026-11-26, pre-confirmatory)'],
    }
    (FREEZE / 'MANIFEST-n16-v1.json').write_text(json.dumps(man, indent=1))
    return man


if __name__ == '__main__':
    final, replaced = generate_frozen()
    m = build_manifest(final, replaced)
    print('confirmatory families:', m['n_confirmatory'], 'replaced at generation:', replaced,
          'missing docs:', [k for k, v in m['docs'].items() if v == 'MISSING'])
