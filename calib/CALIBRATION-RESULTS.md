# Note 16 — Calibration Results (v1)

**CALIBRATION DATA — not confirmatory, never pooled.**

| | |
|---|---|
| Criteria | `docs/CALIBRATION-PLAN.md` at tag `calib-criteria-v1` (commit `f3700c7`), fixed before this run |
| Run | `harness/run_calibration.py calibration calib/v1` |
| Families | 16 calibration families (`freeze/families.json`) |
| Time | 40 s local CPU, plus a 1.7 s fetch of 16 dataset goal frames |
| Spend | $0 |
| Raw outputs | `calib/v1/ep*.npz`: actions, states, actual and predicted latents, goal latent, dataset goal frame |
| Per-family records | `calib/v1/families.json` |
| Summary | `calib/v1/summary.json` |

## 1. Acceptance criteria

**All seven passed. No redesign is needed, and `calibration_r2` is unused.**

| ID | Criterion | Observed | Pass |
|---|---|---|---|
| K1 | Integrity | Re-simulation byte-identical 128/128. Native cost = decomposed cost, rel. err ≤ 1e-5 in all 16 families. Native goal embedding = encoded goal in 16/16. Block speed 0 after reset in 16/16. | ✅ |
| K2 | Validity | 127/128 valid (99.2%). 16/16 families have ≥ 6 valid. C1 valid 16/16. The one invalid candidate is C3 in one family (touched the block on all 6 paths). | ✅ |
| K3 | Physical variation | Untied pairs per family: 21–28 of 28 (median 27). 16/16 families have ≥ 7. | ✅ |
| K4 | Goal image | Sim-render vs dataset frame latent sq. distance / start→goal: median 0.2%, max 0.9% (threshold 10%). Mean pixel difference ≤ 0.72 / 255. | ✅ |
| K5 | Action-norm sanity | Median ratio 0.069 (threshold 0.5). Max is 1.42, in one family, and is reported. | ✅ |
| K6 | Precision | SD of per-family A = 0.156, which projects to a 95% CI half-width of **±0.031** at n = 96 (threshold SD ≤ 0.375) | ✅ |
| K7 | Latent ties | 0 of 431 retained pairs | ✅ |

## 2. Ties and family variation

- **Physical ties:** 0–2 per family (10 of 448 pairs in total).
- **Latent ties:** 0.
- No family lacks meaningful physical variation.

## 3. Calibration values of the agreement measures

Descriptive only. Per the plan, these were used for no decision except the K6 SD.

| Measure (mean of per-family A, n = 16) | A | SD | 95% bootstrap CI |
|---|---|---|---|
| **Primary:** d_native vs C_pred | 0.802 | 0.156 | [0.727, 0.874] |
| d_native vs C_enc (latent geometry) | 0.838 | 0.139 | [0.773, 0.901] |
| C_enc vs C_pred (predictor fidelity) | 0.889 | 0.081 | [0.850, 0.927] |
| d_native vs C_pred, dataset goal frame | 0.798 | 0.165 | [0.717, 0.873] |
| d_block vs C_pred | 0.736 | 0.125 | [0.677, 0.795] |
| Primary excluding C1 pairs | 0.756 | 0.182 | [0.670, 0.841] |
| Primary excluding C1 and C8 pairs | 0.753 | 0.216 | [0.650, 0.853] |

**Attribution** (431 physically untied pairs, pooled over families, descriptive):

| Cell | Pairs |
|---|---|
| Both ordered correctly | 331 |
| Encoded correct, predicted wrong | 29 |
| Encoded wrong, predicted correct | 15 |
| Both wrong | 56 |

**Regret:**
- The argmin of C_pred is the physically best candidate (within τ) in 12/16 families. The regrets in d_native units were 0.57, 0.77, 0.78 and 0.93.
- The argmin of C_enc is always the best (16/16). This is expected: C1's actual outcome reproduces the goal state, which is the expert's +25 state; see §5.

**Per-block prediction error.** Median ‖ẑ − z(actual)‖² at blocks 0…5 is 0, 3.6, 7.1, 12.1, 16.8, 16.9. This is the horizon secondary (B4-D); it comes free with the data.

## 4. Native binary success vs continuous d_native

- **Success counts per candidate** (of 16):

| C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 |
|---|---|---|---|---|---|---|---|
| 16 | 0 | 2 | 0 | 0 | 0 | 2 | 4 |

- **Coarseness.** Binary success leaves 280 of the 431 physically untied pairs tied, so it is too coarse to rank candidates. It is used descriptively only.
- **No contradictions.** No pair is ordered one way by success and the other way by d_native. This holds by construction: d_native < 1 ⇔ success.
- **hypot variant.** It disagrees with native success in 2 candidates, which is why the `max` form is primary.
- **Agent-only failures.** 15 candidates fail native success only because of the agent term: d_block < 1 but d_native ≥ 1.

## 5. Agent relevance and weighting

- **The native goal is a full future state.** The goal is the dataset state at +25, agent included (`world.py:643-690`), and the goal image is that frame, which shows the agent. Success requires ‖(agent, block)_xy − goal‖ < 20 px (`env.py:353-372`).
- **So the agent is task-relevant by definition in this goal-reaching formulation.** It is *not* relevant to the original Push-T manipulation task (block-onto-target coverage), which swm does not implement. See `docs/PHYSICAL-OBJECTIVE.md`.
- **Agent-weight sensitivity.** The position term is sqrt(w·dA² + dB²); the native equal pixel weighting is w = 1. Calibration A(w):

| w | 0 (block only) | 0.25 | 0.5 | 1 (native) | 2 | 4 |
|---|---|---|---|---|---|---|
| A | 0.736 | 0.799 | 0.812 | 0.802 | 0.801 | 0.790 |

- **Reading.** Agreement is flat for w ∈ [0.25, 4] and drops only when the agent is removed entirely (w = 0). The primary is therefore not sensitive to the exact agent weight; the substantive contrast is *agent included vs excluded*.
- **Angle weight.** Rescaling the angle term ×0.5 or ×2 changes A by ≤ 0.002, because the position term dominates the max at the 25-step horizon.
- **Expert anchor.** C1 replays the expert, so its outcome is essentially the goal state (d_native 0.03–0.26) and C_enc(C1) ≈ 0. Pairs involving C1 are easy. The protocol adds a pre-declared secondary that excludes the expert-derived candidates C1 and C8.

## 6. Changes proposed for the protocol

**Primary:** unchanged.

**Secondary additions**, made after seeing calibration and documented as such:
- the agent-weight sweep w ∈ {0, 0.25, 0.5, 1, 2, 4}, which the owner requested as a sensitivity analysis;
- agreement excluding the expert-derived pairs (C1, C8).

**Unchanged from the plan:** n = 96 is retained. The precision at n = 96 (±0.031) is far better than the K6 requirement.
