"""Workflow I: check the frozen design materials against the freeze manifest without the simulator (NEW).

  python verification/verify_freeze_offline.py

Runs the checks of the original harness/verify_freeze.py that need neither the simulator, the checkpoint nor the
dataset: manifest hashes of the frozen sources, protocol documents, family lists, confirmatory family file and the
96 frozen candidate files; disjointness of the confirmatory families from every other set; candidate validity
rules on the stored actions and states; d_native < 1 <=> native success on the stored terminal states.
Checks that need upstream material are reported as "not run" unless that material is present:
  weights / lowdim hashes -> experiment/setup_upstream.py
  byte-identical replay   -> python experiment/run.py replay   (or harness/verify_freeze.py, which runs all checks)
The candidate and metric code is the original (harness/n16/), imported offline (analysis/common.py).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import common as Cm  # noqa: E402


def main():
    C, M = Cm.import_offline("n16.candidates", "n16.metrics")
    root, m = Cm.ROOT, Cm.manifest()
    checks = {}
    checks["sources"] = all(Cm.sha256(root / p) == h for p, h in m["sources"].items())
    checks["docs"] = all(h != "MISSING" and (root / p).exists() and Cm.sha256(root / p) == h for p, h in m["docs"].items())
    checks["families_json"] = Cm.sha256(root / "freeze/families.json") == m["families_json_sha256"]
    checks["confirmatory_final"] = Cm.sha256(root / "freeze/confirmatory_final.json") == m["confirmatory_final_sha256"]
    checks["candidate_files"] = (len(m["candidate_files"]) == 96 and
                                 all(Cm.sha256(root / "freeze/candidates" / k) == v for k, v in m["candidate_files"].items()))
    for name, p, h in (("weights", root / "checkpoints/lewm-pusht/weights.pt", m["model"]["weights_sha256"]),
                       ("lowdim", root / "data/pusht_expert_train_lowdim.npz", m["data"]["lowdim_npz_sha256"])):
        checks[name] = (Cm.sha256(p) == h) if p.exists() else "not run (file absent; experiment/setup_upstream.py)"
    sets = Cm.load_json(root / "freeze/families.json")
    conf = set(m["confirmatory_episodes"])
    other = {f["episode"] for k in ("calibration", "dev", "calibration_r2") for f in sets[k]}
    checks["disjoint"] = not (conf & other) and len(conf) == 96 == m["n_confirmatory"]
    ok_valid = ok_succ = True
    for f in Cm.confirmatory_families():
        z = np.load(root / "freeze/candidates" / f"ep{f['episode']:05d}.npz")
        valid = z["valid"]
        if not valid[0] or valid.sum() < 6:
            ok_valid = False
        for i, n in enumerate(C.NAMES):
            acts, states = z[f"{n}__actions"], z[f"{n}__states"]
            if valid[i]:
                amax = C.AMAX_EXPERT if n in ("C1_expert", "C8_expert_rev") else C.AMAX
                if np.any(np.linalg.norm(acts, axis=1) > amax + 1e-9) or \
                        np.any(states[:, :4] <= C.ARENA_LO) or np.any(states[:, :4] >= C.ARENA_HI):
                    ok_valid = False
            ph = M.physical(f["sg"], states[-1])
            if (ph["d_native"] < 1) != ph["success_native"]:
                ok_succ = False
    checks["replay_byte_identical"] = "not run (needs the simulator; python experiment/run.py replay)"
    checks["candidate_validity"] = ok_valid
    checks["dnative_iff_native_success"] = ok_succ
    ok = all(v is True for v in checks.values() if not isinstance(v, str))
    print(json.dumps({"checks": checks, "all_run_checks_pass": ok}, indent=1))
    print("ALL_PASS (offline checks)" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
