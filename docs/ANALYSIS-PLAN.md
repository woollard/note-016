# Note 16 — Statistical Analysis Plan (FROZEN, with Amendment 1)

Implementation: `harness/analyze.py` (its module docstring is the normative short form). It runs unchanged on calibration-format and confirmatory records. Usage:

```bash
.venv/bin/python -W ignore harness/analyze.py <records_dir> <out_json>
```

## 1. Unit and data

- **Unit:** one start-state family, one per distinct dataset episode. There are 96 confirmatory families, disjoint from every calibration, dev and reserve episode (`freeze/families.json`).
- **Within a unit:** 8 frozen candidates (C1–C8), each with:
  - terminal physical state at t = 25;
  - native predicted cost C_pred = ‖ẑ₂₅ − z_goal‖²;
  - encoded cost of the actual outcome C_enc = ‖z(o₂₅) − z_goal‖².
- **Not units:** candidates, candidate pairs and rollouts are never treated as independent. All uncertainty comes from resampling families.

## 2. Physical objective

Defined in `docs/PHYSICAL-OBJECTIVE.md`:

| Role | Measure |
|---|---|
| Primary | d_native = max(pos4_err / 20 px, angle_err / (π/9)); d_native < 1 ⇔ native success |
| Secondary | d_block (agent term removed) |
| Sensitivity | agent-weight sweep d_w, w ∈ {0, 0.25, 0.5, 1, 2, 4}; angle ×0.5 / ×2; agent-only; block-position-only; hypot |

## 3. Primary endpoint

> **Amendment 1** (owner, 2026-11-26, calibration-informed, before any confirmatory inference; `docs/AMENDMENT-1.md`):
> - The primary is computed over candidates **C2–C8** (C1 excluded; at most 21 pairs).
> - The all-candidate version and the C1+C8-excluded version are secondaries.
> - C1 is a positive control.
> - Family inclusion (≥ 7 untied pairs) is decided on the C1-excluded set and applied to all sets.


For family s with K_s ≥ 6 valid candidates:

1. **Retained pairs:** P_s = {i < j : |d_i − d_j| ≥ τ}, with **τ = 0.115**. A physically tied pair has |Δd| < τ; it is excluded from A and counted.
2. **Latent tie:** |C_i − C_j| ≤ 1e-6·max|C| + 1e-6. It scores 0.5 and is counted.
3. **Per-family agreement:** A_s = (#concordant + 0.5 · #latent ties) / |P_s|. A pair is concordant when the lower-cost candidate has the lower d.
4. **No meaningful physical variation:** a family with |P_s| < 7 is excluded from the primary, counted and listed. It is **not replaced**, because the exclusion depends on outcomes.
5. **Estimand:** the unweighted mean of A_s over included families. The 95% CI is a percentile bootstrap over families, B = 10,000, seed 16999.
6. **Reading.** A = 0.5 means no ordering information and A = 1.0 means identical ordering. No null-hypothesis decision is made; the share of families with A_s > 0.5 is reported as an interpretation aid.

**Sample-size justification** (updated for Amendment 1 using existing calibration data only). The calibration SD of A_s over 16 families projects these 95% CI half-widths at n = 96:

| Set | SD | Half-width at n = 96 |
|---|---|---|
| C1 excluded (primary) | 0.182 | ≈ **0.036** |
| All candidates | 0.156 | ≈ 0.031 |
| C1+C8 excluded | 0.216 | ≈ 0.043 |

n = 96 is retained.

## 4. Secondary measures

Each row is reported for three candidate sets: C1-excluded (the headline), all 8, and C1+C8-excluded. The **all-candidate primary analogue** and the paired difference (all − C1-excluded) are reported prominently.

**Positive control (C1):**
- native success rate and median d_native;
- the fraction of families in which C1 ranks first physically, under C_enc and under C_pred;
- the full rank distributions.


These use the same families, pairs, ties and bootstrap.

| # | Measure | Interpretation |
|---|---|---|
| S1 | A(d_native, C_enc) | latent-geometry alignment: the encoded actual outcome under the same cost function |
| S2 | A(C_enc, C_pred) | predictor fidelity as ranking agreement; reference ties use the latent tie rule |
| S3 | strict reversal rate = discordant / \|P_s\| | |
| S4 | regret = d(argmin C_pred) − min d; fraction of families with regret < τ; native success of the model-preferred candidate | |
| S5 | A(d_block, C_pred) and the agent-weight sweep A(d_w, C_pred); paired bootstrap A(w=1) − A(w=0) | |
| S6 | attribution cross-tab (below) | |
| S7 | primary excluding pairs involving C1, and excluding pairs involving C1 or C8 | the expert-derived candidates; C1's outcome is ≈ the goal state |
| S8 | primary with C_pred computed against the dataset goal frame instead of the sim render | |
| S9 | per-block ‖ẑ_b − z(o_5b)‖², b = 1…5, median and IQR | prediction error versus horizon |
| S10 | sensitivity rows: angle ×0.5 / ×2, agent-only, block-position-only, hypot | |

**Paired contrasts.** S1 − primary and S2 − primary use a paired family bootstrap: the same resampled family indices for both quantities.

**S6 attribution cross-tab.** Over physically untied pairs without latent ties, classify each pair as (C_enc correct?) × (C_pred correct?):
- both_ok;
- enc_wrong_pred_ok;
- enc_ok_pred_wrong;
- both_wrong.

Report family-averaged proportions with bootstrap CIs. These are **co-occurrence frequencies, not additive contributions**; no independence is assumed.

**Calibration-informed, pre-confirmatory secondaries.** The agent-weight sweep (S5) and the expert-candidate exclusions (S7, now realised as the candidate-set hierarchy) were added after seeing calibration data. They remain labelled as such.

## 5. Rules

| Rule | Definition |
|---|---|
| Ties | τ = 0.115 for physical ties; the latent tie rule as above |
| Candidate exclusions | frozen at generation time (751/768 valid). Any post-run exclusion other than a replay mismatch is not allowed. |
| Integrity stop (whole run, no analysis) | replay mismatch; native cost ≠ decomposed cost (rel. > 1e-5); goal-embedding mismatch; manifest or hash mismatch |
| Completeness | one complete run of all 96 families; no interim looks; no added families |
| Pooling | calibration data are never pooled |

## 6. Scope of claims

- **Task.** This is **full-state, goal-conditioned Push-T**: the goal is a complete future state, agent included, as defined by the environment's native success test. It is not conventional block-only Push-T, which scores block placement or coverage.
- **Block-only results.** Disagreements under the block-only secondary (d_block) are **not** failures of the model's native task objective. They describe how the latent cost relates to a different, object-only objective that the model was not given.

These analyses characterise how the native terminal cost **ranks 8 fixed 25-step sequences**. They do not measure CEM planning success, physical understanding, or longer-horizon competence. A locally worse candidate may be a useful first leg of a longer plan, so disagreements are reported as disagreements, not as planning failures.
