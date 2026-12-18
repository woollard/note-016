# Note 16 — Calibration Plan (pre-registered)

**Status:** fixed before any calibration data exist (git tag `calib-criteria-v1`). Owner authorised calibration on 2026-11-26. The confirmatory run is **not** authorised. `harness/n16/scoring.py` refuses the confirmatory set unless `freeze/AUTHORIZATION.json` says otherwise, and that file does not exist.

**Data separation.**

| Directory | Contents |
|---|---|
| `smoke/` | Feasibility outputs, untouched |
| `dev/` | Engineering states, used to debug the candidate generator. 6 episodes from the end of the permutation; simulator only; no model scoring before this tag. |
| `calib/` | Calibration outputs |

Calibration data are never pooled with confirmatory data.

## 1. Family (start-state) selection — `harness/n16/states.py`, `harness/build_sets.py`

- **Unit.** One family is one dataset episode of `galilai-group/lewm-pusht` `pusht_expert_train` (low-dimensional columns, sha256 `96d0ac15…`). Each family has:
  - one start row r;
  - its native goal, the same episode at r + 25 (`le-wm/config/eval/pusht.yaml: goal_offset_steps: 25`).
- **Ordering.** A single permutation of all 18,685 episode ids, `default_rng(16100)`. Episodes are visited in that order:
  - dev (6, taken from the end);
  - **calibration** (first 16 eligible);
  - **confirmatory** (next 96);
  - **reserve** (next 24, used in order as replacements);
  - **calibration_r2** (next 16, used only after a documented redesign).
  - The sets are disjoint by construction and asserted disjoint. List: `freeze/families.json`.
- **Start row.** Within an episode, chosen by `default_rng([16100, episode])` among rows that satisfy all of:
  - `step ≤ len − 26` (the native rule, `le-wm/eval.py:110`);
  - the expert segment moves the block ≥ 10 px or rotates it ≥ 10° (start → goal);
  - all 26 states have agent and block centres in [20, 491] px (walls at 5/506);
  - at the start the agent disc (r = 15) clears the T by > 1 px (shapely), with up to 20 tries.
- **Semantic duplicates.** An episode is rejected if both its start and goal are within 2 px (4-d position) and 2° of an already chosen family's.

## 2. Candidates — `harness/n16/candidates.py` (model-independent)

There are 8 fixed sequences of **25 raw env actions** (= 5 model blocks with frameskip 5, the native horizon). Each action is a 2-d relative PD target (`target = agent + 100·a`).

| # | Name | Definition |
|---|---|---|
| C1 | expert | the dataset's recorded actions r..r+24 |
| C2 | zero | 25 × (0, 0) |
| C3 | agent_goal | agent moves toward the goal agent position along a block-avoiding path. If that position has < 25 px clearance from the start-pose block, it is moved radially out to ≥ 25 px. |
| C4 | agent_decoy | as C3, but the target is the goal agent position reflected through the agent's start position (rotated 90° if within 40 px of the goal agent position; clipped to [40, 471]) |
| C5 | push_toward | approach behind the block, then push along start-block → goal-block until the block has travelled D = ‖goal_block − start_block‖, then hold |
| C6 | push_away | as C5, opposite direction, same D |
| C7 | push_offset | as C5 with a lateral contact offset (translation plus rotation) |
| C8 | expert_rev | C1's actions in reverse time order (identical action multiset) |

- **Generation.** Scripted candidates come from closed-loop controllers that read only simulator state. They are recorded, then re-executed open-loop, and the open-loop replay must equal the closed-loop trajectory byte for byte.
- **Constraints:**
  - scripted |a| ≤ 1.0 (dataset p99 = 0.76);
  - expert actions are kept as recorded and must have |a| ≤ 2.1 (dataset max 2.04);
  - horizon 25 steps for every candidate.
- **Validity, all candidates:**
  - finite states;
  - agent and block centres in [20, 491] at every step, which also catches wall tunnelling.
- **Type checks** (model-independent definitions of what each candidate is):
  - C3/C4 must move the block ≤ 2 px and ≤ 2° at every step;
  - C5–C7 must move the block ≥ 5 px or ≥ 5° by t = 25.
- **Replacement.** A failed scripted candidate is regenerated with the next controller variant in a fixed order:
  - C3/C4: up to 6 shortest block-avoiding paths (direct, 1 or 2 ring waypoints);
  - C5/C6: (standoff, speed) = (55, 0.4), (70, 0.4), (55, 0.25);
  - C7: lateral offsets +30, −30, +45, −45 px.
  - If every variant fails, the candidate is **invalid** and dropped from that family. C1/C2/C8 have no variants.
- **Family exclusion.** A family is excluded if C1 is invalid or fewer than 6 candidates are valid. In the confirmatory run it would be replaced by the next reserve episode; in calibration it is only counted.
- **Model independence.** Candidate selection uses physical outcomes only through the type checks and validity rules above. These are fixed parts of the instrument, never model output.
- **Engineering history.** The generator was revised three times on the 6 dev episodes only, before this tag:
  - C3 target clearance;
  - push travel limited to D (pushes had overshot out of the arena);
  - a geometric path planner replacing fixed perpendicular detours.
  - Dev validity afterwards was 47/48.

## 3. Acceptance criteria (fixed now)

All are evaluated by `harness/run_calibration.py` on the 16 calibration families.

| ID | Criterion | Threshold | Rationale |
|---|---|---|---|
| K1 | Instrument integrity | 100%: byte-identical re-simulation and open-loop replay; native cost = separately decomposed `‖ẑ₂₅ − z_goal‖²` (rel. err ≤ 1e-5); native goal embedding = separately encoded goal (atol 1e-5); block speed 0 after reset | The measurement chain is exact or it is wrong |
| K2 | Candidate validity | ≥ 85% of the 128 candidates valid, **and** ≥ 14/16 families with ≥ 6 valid, **and** C1 valid in 16/16 | Enough within-family contrasts; the expert anchor is always present |
| K3 | Physical variation | ≥ 14/16 families with ≥ 7 physically untied pairs (τ below) | The primary is defined only on untied pairs |
| K4 | Goal-image substitution | sim-rendered goal vs dataset goal frame: latent sq. distance ≤ 10% of the encoded start→goal sq. distance, in ≥ 14/16 families | We render goals in the simulator (consistent with how outcomes are rendered); the native eval uses dataset frames |
| K5 | Action-normalisation sanity | median over families of C1's final-block ‖ẑ − z(actual)‖² ≤ 0.5 × encoded start→goal sq. distance | Wrong normalisation inflated this 7× in smoke. This is a sanity bound, not an outcome. |
| K6 | Precision | SD of per-family primary agreement A ≤ 0.375, which gives a projected 95% CI half-width ≤ 0.075 at n = 96 | Sample-size justification |
| K7 | Latent-tie rarity | latent ties ≤ 1% of retained pairs | The 0.5 tie rule must not drive the statistic |

**Tolerances**, fixed in `harness/n16/metrics.py`:
- **Physical tie:** |Δd_native| < **τ = 0.115**. That is one rendered pixel (512/224 = 2.29 px) over the 20-px native threshold, or about 2.1° on the angle term. This replaces the 0.15 suggested in the feasibility report: one pixel is the defensible resolution limit.
- **Latent tie:** |ΔC| ≤ 1e-6·max|C| + 1e-6.
- **No meaningful physical variation:** a family with < 7 untied pairs (out of 28) has none.

**What calibration may change**, once and documented, followed by fresh calibration on `calibration_r2`:

| Failed criterion | Allowed change |
|---|---|
| K2 | controller variants |
| K3 | eligibility thresholds |
| K4 | goal-image source: switch the primary to dataset goal frames |
| K6 | n, upward only |
| K1, K5, K7 | stop and report: these indicate a defect, not a design parameter |

**What calibration may not change:**
- the primary endpoint and its statistic;
- d_native and d_block;
- τ and the tie rules;
- the candidate roles;
- the native cost and horizon;
- the unit.

**Calibration A values are not used for any decision** except the K6 SD. If the redesigned calibration also fails, stop and recommend an alternative.
