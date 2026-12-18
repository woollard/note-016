# Note 16 — Results (confirmatory, single run)

**Coverage.** All 96 families were scored and all 96 were included; there were no low-variation exclusions.
- Integrity: re-simulation byte-identical in every family; native cost equals the decomposed cost (max relative error 0.0); native goal embedding equals the encoded goal in all families.
- Uncertainty: 95% percentile bootstrap over families, B = 10,000.

## Primary

**Agreement between the native predicted planning cost and physical outcome ranking, C1 excluded:**

**A = 0.751 [0.715, 0.785]** (SD across families 0.179; 85.4% of families have A > 0.5)

On the reference scale, 0.5 means no ordering information and 1.0 means identical ordering. No null-hypothesis test was pre-specified.

## Full candidate set (secondary, reported prominently)

**All 8 candidates, C1 included: A = 0.808 [0.781, 0.833].**

The paired difference, all-8 minus C1-excluded, is **0.057 [0.046, 0.069]**. Agreement is higher when the expert-replay candidate is included.

## Candidate-set hierarchy

| Candidate set | A(d_native, C_pred) | S1: A(d_native, C_enc) | S2: A(C_enc, C_pred) | Strict reversal rate | Retained/total pairs |
|---|---|---|---|---|---|
| C1 excluded (PRIMARY) | 0.751 [0.715, 0.785] | 0.753 [0.718, 0.785] | 0.845 [0.821, 0.868] | 0.249 [0.215, 0.285] | 1857/1915 |
| all 8 candidates | 0.808 [0.781, 0.833] | 0.818 [0.792, 0.842] | 0.876 [0.857, 0.894] | 0.192 [0.167, 0.219] | 2510/2570 |
| C1 and C8 excluded | 0.748 [0.709, 0.785] | 0.745 [0.709, 0.779] | 0.856 [0.832, 0.877] | 0.252 [0.215, 0.291] | 1328/1361 |

## Decomposition (C1-excluded headline; the other sets are in the table above)

| Contrast | Value |
|---|---|
| Latent geometry vs physics, S1 | 0.753 [0.718, 0.785] |
| S1 − primary (paired) | 0.002 [-0.024, 0.028] |
| Predictor vs encoder, S2 | 0.845 [0.821, 0.868] |
| S2 − primary (paired) | 0.095 [0.058, 0.133] |

**Attribution** over physically untied, latent-untied pairs. Cells are family-mean proportions, with the pooled pair count in parentheses. These are co-occurrence frequencies, not additive contributions.

| Set | Both correct | Encoded wrong, predicted correct | Encoded correct, predicted wrong | Both wrong |
|---|---|---|---|---|
| C1 excluded (PRIMARY) | 0.675 (1257) | 0.076 (141) | 0.078 (145) | 0.172 (314) |
| all 8 candidates | 0.752 (1888) | 0.056 (141) | 0.066 (167) | 0.126 (314) |
| C1 and C8 excluded | 0.675 (900) | 0.073 (96) | 0.070 (94) | 0.183 (238) |

**Interpretation of the decomposition** (owner caution, 2026-11-26; wording only, no new analysis). Every number below is a frozen pre-registered output: S1, S2 and the S6 attribution cross-tab.
- **S1 ≈ primary.** Physical–encoded agreement (S1) and physical–predicted agreement (primary) are nearly identical. That shows *substantial disagreement with physics already exists before prediction*, in the latent geometry itself.
- **It does not show the predictor adds none.** The joint cross-tab, C1 excluded, family-mean proportions:
  - both rankings agree with physics: 0.675;
  - encoded agrees, predicted disagrees (disagreement introduced by prediction): 0.078 [0.060, 0.096];
  - encoded disagrees, predicted agrees (prediction reverses a latent-geometry error): 0.076 [0.059, 0.094];
  - both disagree: 0.172.
- **Net effect.** The predictor both introduces and removes disagreement on comparable fractions of pairs, and the two roughly cancel in the net agreement rate.
- **Direct agreement.** Direct encoded-vs-predicted ranking agreement is S2 = 0.845 [0.821, 0.868]. The predicted ranking departs from the encoded ranking on about 15% of comparable pairs.
- **Status of the cells.** These are co-occurrence frequencies, not additive contributions, and the cells are not independent.

## Regret and native success of the model-preferred candidate

| Set | Regret in d_native (argmin C_pred) | Fraction within τ of best | Native success of the preferred candidate | Any candidate succeeds |
|---|---|---|---|---|
| C1 excluded (PRIMARY) | 0.926 [0.630, 1.253] | 0.562 | 0.177 | 0.229 |
| all 8 candidates | 0.217 [0.083, 0.404] | 0.854 | 0.906 | 1.000 |
| C1 and C8 excluded | 0.995 [0.654, 1.377] | 0.604 | 0.094 | 0.115 |

## Block-only objective and agent-weight sweep (calibration-informed, pre-confirmatory)

**Block-only.** C1 excluded: A(d_block, C_pred) = 0.629 [0.582, 0.674].

**Interpretive rule.** This describes the latent cost's relation to an object-only objective the model was not given. It is **not** a failure of the native, agent-inclusive task objective.

| Set | w=0 (block) | 0.25 | 0.5 | 1 (native) | 2 | 4 | A(w=1) − A(w=0) |
|---|---|---|---|---|---|---|---|
| C1 excluded (PRIMARY) | 0.629 | 0.749 | 0.756 | 0.751 | 0.747 | 0.742 | 0.122 [0.075, 0.166] |
| all 8 candidates | 0.735 | 0.807 | 0.812 | 0.808 | 0.805 | 0.801 | 0.073 [0.041, 0.104] |
| C1 and C8 excluded | 0.625 | 0.744 | 0.755 | 0.748 | 0.747 | 0.749 | 0.123 [0.069, 0.174] |

## Positive control: C1 (expert replay; goal = the expert's +25 state)

| Measure | Value |
|---|---|
| Native success | 100.0% of 96 families |
| Median d_native | 0.072 |
| Ranked first physically | 99.0% |
| Ranked first under C_enc | 99.0% |
| Ranked first under C_pred | 85.4% |

**Rank of C1 among the valid candidates**, number of families:

| Rank | C_pred | C_enc |
|---|---|---|
| 1 | 82 | 95 |
| 2 | 10 | 1 |
| 3 | 1 | 0 |
| 4 | 2 | 0 |
| 5 | 1 | 0 |
| 6 | 0 | 0 |
| 7 | 0 | 0 |
| 8 | 0 | 0 |

## Other frozen secondaries

**Dataset goal frame** instead of the sim render (S8), C1 excluded: A = 0.752 [0.716, 0.787]. All 8: 0.809 [0.783, 0.835].

**Sensitivity rows** (mean A vs C_pred):

| Set | hypot | angle ×0.5 | angle ×2 | agent only | block position only |
|---|---|---|---|---|---|
| C1 excluded (PRIMARY) | 0.747 | 0.742 | 0.748 | 0.720 | 0.607 |
| all 8 candidates | 0.805 | 0.802 | 0.806 | 0.782 | 0.713 |
| C1 and C8 excluded | 0.746 | 0.743 | 0.745 | 0.739 | 0.603 |

**Prediction error vs horizon** (S9): median ‖ẑ_b − z(o_5b)‖² at blocks 0–5 (env steps 0, 5, …, 25) is 0.00, 3.19, 6.29, 9.66, 13.94, 18.04.

## Descriptive tabulation (not a frozen endpoint): outcomes by candidate type

| Candidate | n valid | Native successes | Median d_native | Median agent error (px) | Median block error (px) |
|---|---|---|---|---|---|
| C1_expert | 96 | 96 | 0.072 | 1.1 | 0.7 |
| C2_zero | 96 | 0 | 8.178 | 152.4 | 47.4 |
| C3_agent_goal | 81 | 6 | 3.385 | 20.0 | 48.2 |
| C4_agent_decoy | 96 | 0 | 12.565 | 232.4 | 47.4 |
| C5_push_toward | 96 | 1 | 4.838 | 70.7 | 18.8 |
| C6_push_away | 95 | 0 | 6.147 | 91.3 | 71.3 |
| C7_push_offset | 96 | 4 | 4.824 | 82.6 | 21.5 |
| C8_expert_rev | 95 | 19 | 2.661 | 3.2 | 44.9 |

C8 reproduces the expert's agent endpoint, because net agent displacement does not depend on action order. Its block outcome is path-dependent. See `protocol/AMENDMENT-1.md`.

## Example family for Figure 1

The pre-declared rule picks the family whose primary A_s is closest to the median (0.762), with ties broken by episode id: **episode 8859**.
