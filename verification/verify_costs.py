"""Workflow G: recompute every recorded latent cost from the stored latent vectors (NEW; numpy only).

  python verification/verify_costs.py

For each confirmatory family and valid candidate, results/n16-v1/ep*.npz stores the goal embedding z_goal (192),
the encoded latents of the simulated frames at t = 0, 5, ..., 25 (z_act, 6 x 192) and the predictor's rollout
(z_pred, 6 x 192, entry 0 being the encoded start). The records state
  C_enc  = ||z_act[-1]  - z_goal||^2    (encoded terminal frame vs goal)
  C_pred = ||z_pred[-1] - z_goal||^2    (native planning cost; equal to the decomposed cost in the original run)
  pred_vs_enc_per_block[k] = ||z_pred[k] - z_act[k]||^2
This recomputes them in float64 from the float32 vectors and reports the largest relative difference from the
recorded float32-computed values, and whether recomputed rankings within each family equal the recorded ones.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import common as Cm  # noqa: E402

TOL = 1e-5  # relative; float32 accumulation order differs from torch


def main():
    rec = Cm.load_json(Cm.FROZEN_RECORDS / "families.json")
    worst = {"C_enc": 0.0, "C_pred": 0.0, "pred_vs_enc_per_block": 0.0}
    rank_ok, n = True, 0
    for r in rec:
        z = np.load(Cm.FROZEN_RECORDS / f"ep{r['episode']:05d}.npz")
        zg = z["z_goal"].astype(np.float64)
        new = {"C_enc": {}, "C_pred": {}}
        for c in r["valid"]:
            za, zp = z[f"{c}__z_act"].astype(np.float64), z[f"{c}__z_pred"].astype(np.float64)
            new["C_enc"][c] = float(((za[-1] - zg) ** 2).sum())
            new["C_pred"][c] = float(((zp[-1] - zg) ** 2).sum())
            per = ((zp - za) ** 2).sum(1)
            for k in ("C_enc", "C_pred"):
                worst[k] = max(worst[k], abs(new[k][c] - r[k][c]) / max(1.0, abs(r[k][c])))
            old = np.asarray(r["pred_vs_enc_per_block"][c])
            worst["pred_vs_enc_per_block"] = max(worst["pred_vs_enc_per_block"], float(np.max(np.abs(per - old) / np.maximum(1.0, np.abs(old)))))
            n += 1
        for k in ("C_enc", "C_pred"):
            rank_ok &= sorted(r["valid"], key=lambda c: (new[k][c], c)) == sorted(r["valid"], key=lambda c: (r[k][c], c))
    ok = all(v <= TOL for v in worst.values()) and rank_ok
    print(json.dumps({"candidates": n, "families": len(rec), "max_relative_difference": worst, "tolerance": TOL,
                      "within_family_orderings_identical": rank_ok}, indent=1))
    print("ALL_PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
