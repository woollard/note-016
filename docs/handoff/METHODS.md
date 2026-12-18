# Note 16 — Methods

## Model

- **LeWorldModel (LeWM), Push-T checkpoint:** `quentinll/lewm-pusht` @ `22b330c`, `weights.pt` sha256 `48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607`, MIT licence.
- **Size and latent:** 18.03M parameters. The encoder is a ViT-tiny/14 at 224 px producing one 192-d latent per frame (projected CLS token). The predictor is an action-conditioned causal transformer.
- **Code:** `stable-worldmodel` @ `21446f1` and `le-wm` @ `8edfeb3`, both MIT.
- **Inference:** local CPU (Apple M2), fp32, torch 2.15.0, transformers 4.57.1.

## Task: full-state, goal-conditioned Push-T

- **Native evaluation** (swm, DINO-WM convention):
  - the goal is the dataset state of the same episode **25 steps ahead**, a full 7-d state that includes the agent;
  - native success requires ‖(agent, block)_xy − goal‖ < 20 px **and** block-angle error < π/9.
- **Not the conventional task.** This is not block-only Push-T (block placement or coverage).
- **Fixed decoration.** The decorative green T in every frame is a fixed overlay, not the goal.

## Units and candidates

- **Families:** 96 confirmatory start-state families, one per distinct dataset episode.
  - They are disjoint from the 16 calibration, 16 unused calibration-r2, 6 development and 24 reserve episodes.
  - Selection rule: the block moves in the expert segment; the arena margin is respected; no overlap.
- **Candidates:** 8 fixed 25-step raw action sequences per family (5 model blocks, frameskip 5). They were generated from the **simulator only**, before the freeze, and hashed:

| # | Construction |
|---|---|
| C1 | expert replay |
| C2 | zero actions |
| C3 | agent to the goal agent position along a block-avoiding path |
| C4 | agent to a decoy position |
| C5 | push the block toward the goal block position |
| C6 | push it away from the goal block position |
| C7 | push with a lateral offset |
| C8 | the expert's actions in reverse time order |

- **Validity checks** (frozen): finite states; agent and block centres in [20, 491]; type checks.
- **Valid counts:** 8 valid in 80 families, 7 in 15, 6 in 1. Invalid candidates by type: {'C3_agent_goal': 15, 'C6_push_away': 1, 'C8_expert_rev': 1}. No family needed replacement.

## Measures, per candidate (t = 25)

| Quantity | Definition |
|---|---|
| Physical | **d_native = max(pos4_err / 20 px, angle_err / (π/9))**. d_native < 1 ⇔ native success; 0 at the goal. Secondary: d_block, the same with the agent term removed. |
| Encoded cost | C_enc = ‖z(o₂₅) − z_goal‖², the encoded *actual* outcome |
| Predicted cost | **C_pred**, the native planning cost: ‖ẑ₂₅ − z_goal‖², from `ShootingCostEvaluator(model, GoalMSE())` unmodified, history 1 |

The goal image is a simulator render of the goal state. The dataset goal frame is a sensitivity variant (S8).

## Statistics (frozen, `protocol/ANALYSIS-PLAN.md`, with Amendment 1)

**Within-family pairwise agreement A.**
- Pairs with |Δd| < τ = 0.115 are physical ties and are dropped.
- A latent tie (|ΔC| ≤ 1e-6·max|C| + 1e-6) scores 0.5.
- A = (concordant + 0.5 × latent ties) / retained pairs.

**Primary.** The mean over families of A(d_native, C_pred) over candidates **C2–C8 (C1 excluded)**, with a 95% percentile bootstrap over families (B = 10,000, seed 16999).
- Families with fewer than 7 untied primary pairs would be excluded and not replaced. None were excluded.

**Secondaries** (each computed for the C1-excluded, all-8 and C1+C8-excluded sets):
- S1: A(d_native, C_enc);
- S2: A(C_enc, C_pred);
- strict reversal rate;
- regret;
- block-only and the agent-weight sweep, w ∈ {0, 0.25, 0.5, 1, 2, 4}. **Calibration-informed, pre-confirmatory.**
- expert-candidate exclusions. **Calibration-informed, pre-confirmatory.**
- the attribution cross-tab (co-occurrence frequencies, not additive contributions);
- dataset-goal frame;
- sensitivity rows;
- per-block prediction error.

**Positive control:** C1's native success, d_native, and rank under C_enc and C_pred.

The unit of inference is always the family; candidates and pairs are never treated as independent.
