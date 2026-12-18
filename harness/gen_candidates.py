"""Generate (model-free) candidate actions for one family set; writes an npz per family + index json."""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lewm_harness as H  # noqa: E402
from n16 import candidates as C  # noqa: E402
from n16.metrics import physical  # noqa: E402

def main(set_name, out_dir):
    fams = json.loads((H.ROOT / 'freeze/families.json').read_text())[set_name]
    d = np.load(H.LOWDIM)
    act = d['action'].astype(np.float64)
    env = H.make_env()
    out = H.ROOT / out_dir
    out.mkdir(parents=True, exist_ok=True)
    index = []
    t0 = time.time()
    for f in fams:
        r = f['start_row']
        cands = C.generate(env, f['s0'], f['sg'], act[r:r + 25])
        np.savez_compressed(out / f"ep{f['episode']:05d}.npz",
                            **{f'{n}__actions': c['actions'] for n, c in cands.items()},
                            **{f'{n}__states': c['states'] for n, c in cands.items()})
        row = {'episode': f['episode'], 'cands': {}}
        for n, c in cands.items():
            ph = physical(f['sg'], c['states'][-1])
            row['cands'][n] = {'valid': c['valid'], 'reason': c['reason'], 'variant': c['variant'],
                               'd_native': ph['d_native'], 'd_block': ph['d_block'],
                               'success_native': ph['success_native'],
                               'block_moved_px': float(np.linalg.norm(c['states'][-1, 2:4] - c['states'][0, 2:4]))}
        index.append(row)
    (out / 'index.json').write_text(json.dumps({'set': set_name, 'families': index,
                                                 'seconds': time.time() - t0}, indent=1))
    for row in index:
        print(row['episode'], ' '.join(f"{n[:3]}:{'ok' if c['valid'] else 'X('+c['reason']+')'}{c['d_native']:.2f}"
                                       for n, c in row['cands'].items()))

if __name__ == '__main__':
    main(*sys.argv[1:])
