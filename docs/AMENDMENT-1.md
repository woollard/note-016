# Note 16 — Amendment 1: candidate-set hierarchy (C1 excluded from the primary)

**Status:** calibration-informed design decision, made by the owner on 2026-11-26 **before any confirmatory inference**. No confirmatory model output existed when this was written; `runs/` was absent.

## Decision (owner)

**C1 stays in the execution manifest.** It is generated, simulated, encoded and scored exactly as before.

**Analysis hierarchy:**

| Role | Analysis |
|---|---|
| Primary | candidate-ranking agreement A(d_native, C_pred) **excluding C1**: 7 candidates, at most 21 pairs per family |
| Secondary | the same over **all 8 candidates** (at most 28 pairs). Reported prominently; its stronger agreement is neither concealed nor minimised. |
| Secondary | the same **excluding C1 and C8** (6 candidates, at most 15 pairs), the expert-derived sensitivity analysis |
| Positive control | C1's physical goal attainment (native success, d_native) and its rank under C_enc and C_pred among the valid candidates (1 = lowest cost) |

**The same inclusion rule applies to the decomposition** (S1 encoded vs physical, S2 predicted vs encoded, strict reversals, regret, attribution, block-only, agent-weight sweep, sensitivity rows, dataset-goal frame).
- The C1-excluded set is primary.
- The all-candidate and C1+C8-excluded versions are reported for every measure.

**Family inclusion** is decided once, on the primary (C1-excluded) set, and applied to all sets so that comparisons stay paired.

**Why.**
- The goal is the expert's own future state at +25 steps, and C1 replays the expert, so C1 reaches the goal by construction.
- With C1 included, 7 of the 28 pairs in each family involve this privileged candidate.
- The scientific question is whether the learned objective discriminates among *alternative* actions, not whether it recognises a known goal-reaching trajectory.

## C8: construction and relation to the expert

**Construction** (`harness/n16/candidates.py:248`): `fixed('C8_expert_rev', exp[::-1].copy(), AMAX_EXPERT)`. These are the expert's 25 recorded raw actions in reverse time order, with the same action multiset.

**How it relates to the goal.**
- Actions are relative PD targets (target = agent + 100·a), so the agent's net displacement is approximately the sum of the actions, which does not depend on their order.
- **By construction, C8 therefore lands the agent near the expert's final agent position, i.e. the goal's agent component.**
- In calibration, the C8 terminal agent error was 0.5–7.3 px (C1: 0.3–2.6 px).
- The block outcome is path-dependent and not privileged: C8 block error was 1.0–172 px (C1: 0.2–2.7 px).
- C8 reached native success in 4/16 calibration families, against 16/16 for C1.

**Conclusion: C8 does *not* have C1's privileged goal-reaching construction**, so the freeze was not stopped.
- It shares only the agent endpoint.
- C3 (agent to goal agent position, block untouched) also reaches the goal's agent component, deliberately, by design.
- C8 is therefore not uniquely privileged among the remaining candidates.

**Why C8 stays in the primary.**
- Its full-state outcome is not determined by the goal.
- It provides a physically meaningful contrast to C1: the same actions in a different order.

**Why the C1+C8-excluded sensitivity analysis is useful.** It removes every candidate derived from the expert's actions. Any residual dependence of the primary on expert-derived action statistics, including C8's inherited agent endpoint, then shows up as a C1+C8 vs C1-only difference.

## Precision update (existing calibration data only)

| Candidate set | Calibration SD of per-family A (n = 16) | Projected 95% half-width at n = 96 (1.96·SD/√96) |
|---|---|---|
| **Primary (excluding C1)** | 0.182 | **±0.036** |
| All 8 candidates | 0.156 | ±0.031 |
| Excluding C1 and C8 | 0.216 | ±0.043 |

Calibration retained-pair minima per family were 15 (excluding C1), 21 (all) and 10 (excluding C1 and C8).

**The 7-pair family-exclusion threshold is kept.**
- It is 1/3 of the 21 possible pairs.
- In calibration no family came near it in any set.
- It is applied only to the primary set.

n = 96 is retained.

## Labels kept

The agent-weight sweep and the expert-exclusion analyses were added after seeing calibration. They remain identified as **calibration-informed, pre-confirmatory secondary analyses**.

## Code

`harness/analyze.py`: `SETS`, `PRIMARY_SET = 'noC1'`, the positive-control block, and the paired difference `all_minus_primary`.

The code was run on calibration records only as a **code test** (`calib/v1/analysis_codetest_amendment1.json`). It reproduces the calibration numbers above.
