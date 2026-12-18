"""Build the disjoint dev / calibration / confirmatory / reserve family lists (model-free)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lewm_harness as H  # noqa: E402
from n16 import states as S  # noqa: E402

def main(out='freeze/families.json'):
    d = np.load(H.LOWDIM)
    env = H.make_env()
    env.reset(seed=0)  # creates the pymunk space (block shapes used for clearance checks)
    sets = S.build_sets(d, env)
    p = H.ROOT / out
    p.write_text(json.dumps(sets, indent=1))
    print({k: len(v) for k, v in sets.items() if k != 'meta'}, sets['meta'])

if __name__ == '__main__':
    main(*sys.argv[1:])
