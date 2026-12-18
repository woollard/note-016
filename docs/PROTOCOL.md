# Note 16 — Confirmatory Protocol (FROZEN with Amendment 1; see `docs/AMENDMENT-1.md`)

**Status:** approved by the owner on 2026-11-26, together with Amendment 1 (C1 excluded from the primary). It is frozen at tag `n16-v1-frozen`, on the commit whose hashes match `freeze/MANIFEST-n16-v1.json`. Execution is authorised by `freeze/AUTHORIZATION.json`.

**Working title:** Knowing What Matters: Physical Task Progress in a Joint-Embedding Predictive World Model

## 1. Question

At the native 25-step horizon, starting from the same state, does LeWM's **native predicted planning cost** rank fixed candidate action sequences in the same order as their **actual simulated physical outcomes**, measured by the native goal-reaching objective?

Where it does not, does the disagreement appear already in the latent geometry (the encoded cost of the actual outcome), in the prediction, or in both?

**Scope.** This is a claim about **fixed-horizon candidate ranking** only:
- It is not planning success.
- It is not physical understanding.
- It is not longer-horizon competence.

A candidate that is locally worse at t = 25 may still be the right first leg of a longer plan. We report disagreement, not "planning failure".

## 2. Materials

| Item | Pin |
|---|---|
| Model | `quentinll/lewm-pusht` @ `22b330c`, `weights.pt` sha256 `48938400…b607`, built by hand from swm classes, `strict=True` (`harness/lewm_harness.py`) |
| Code | `stable-worldmodel` @ `21446f1`, `le-wm` @ `8edfeb3`; transformers 4.57.1; torch 2.15.0 CPU; lock in `docs/requirements-lock.txt` |
| Native cost | `ShootingCostEvaluator(model, GoalMSE())`, unmodified: ‖ẑ₂₅ − z_goal‖² (`objective.py:68-81`). History 1 (native Push-T planning config). |
| Actions | z-scored with the training-table StandardScaler (mean (−0.00781, 0.00686), std (0.20847, 0.20675)); 25 raw actions → 5 blocks of 10 |
| Images | sim render at 224 px of start, goal and outcomes. The dataset goal frame is the sensitivity analysis (K4 showed ≤ 0.9% latent difference). |
| Families | `freeze/families.json`: **96 confirmatory** episodes (disjoint from 16 calibration, 6 dev and 16 calibration_r2), plus 24 reserve episodes in order |
| Candidates | 8 per family, generated **from the simulator only** before the freeze and stored in `freeze/candidates/ep*.npz`, with hashes in the manifest (`docs/CALIBRATION-PLAN.md` §2). Frozen set: 751/768 valid (C3 invalid in 15 families, C6 in 1, C8 in 1). No family needed replacement; reserve unused. |

## 3. Procedure (per family; `harness/run_confirmatory.py`)

1. Verify the manifest, every hash and every frozen candidate file.
2. Reset the simulator to s0, then replay each frozen candidate and check that the resulting states equal the frozen states byte for byte.
3. Render the start, goal and t = 25 outcome frames.
4. Encode them: z_goal, and z(o₂₅) for each candidate.
5. Compute the native cost for all valid candidates of the family in one batch.
6. Compute d_native, d_block and the sensitivity variants from the simulator states.
7. Save the raw records.

No step uses the model to choose, alter or drop a candidate.

## 4. Endpoints

See `docs/ANALYSIS-PLAN.md` for the exact statistics.

**Primary (Amendment 1):** the mean over families of the within-family pairwise agreement A between d_native and C_pred **over candidates C2–C8 (C1 excluded)**, with a 95% family-bootstrap CI.

**Secondary, reported prominently:** the same over all 8 candidates. **Secondary:** excluding C1 and C8.

**Positive control:** C1's native success and d_native, and its rank under C_enc and under C_pred.

Every secondary below is computed for the C1-excluded set (headline) and for the all-candidate and C1+C8-excluded sets.

The agent-weight sweep and the expert-exclusion analyses are **calibration-informed, pre-confirmatory** secondaries.

**Secondary:**
1. A(d_native, C_enc), the latent geometry.
2. A(C_enc, C_pred), predictor fidelity.
3. Strict reversal rate.
4. Regret of argmin C_pred in d_native, and the native success of the model-preferred candidate.
5. Block-only A(d_block, C_pred) and the agent-weight sweep A(w).
6. The attribution cross-tab.
7. Excluding the expert-derived pairs (C1, C8).
8. The dataset-goal-frame variant.
9. Per-block predicted-vs-encoded error (horizon).

## 5. Rules

| Rule | Definition |
|---|---|
| Physical tie | \|Δd\| < τ = 0.115. The pair is excluded from A and counted. |
| Latent tie | \|ΔC\| ≤ 1e-6·max\|C\| + 1e-6. It scores 0.5 and is counted. |
| Candidate exclusion | Frozen before the run (invalid in the frozen generation). No candidate is excluded after the run except for a replay mismatch, which would be a defect: **stop**. |
| Family exclusion | (a) C1 invalid, or < 6 valid candidates: applied at generation time and replaced by the next reserve episode before the freeze. (b) < 7 physically untied pairs **among the primary (C1-excluded) candidates, of at most 21**: excluded from every set and reported. **No replacement**, because the exclusion depends on outcomes. |
| Integrity stop | Stop the whole run without analysing if any of these occur: replay mismatch; native cost ≠ decomposed cost (rel. > 1e-5); goal embedding mismatch; manifest or hash mismatch. |
| Completeness | All 96 families are scored in a single run. No interim looks, no early stopping, no additional families. |
| Calibration data | Never pooled. |

## 6. Expected cost

About 4 min of local CPU (≈ 2.5 s per family), **$0**.
