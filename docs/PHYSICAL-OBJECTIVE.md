# Note 16 — Physical Task Objective

## 1. Native success criterion (exact)

Source: `stable_worldmodel/envs/pusht/env.py:353-372` @ `21446f1`, `PushT.eval_state(goal_state, cur_state)`. The comment there says it follows the DINO-WM convention.

```python
pos_diff   = np.linalg.norm(goal_state[:4] - cur_state[:4])          # agent x,y + block x,y (px)
symmetry   = shape_symmetry_angles.get(block_shape, 2*np.pi)         # 'T' -> 2*pi (not in the dict)
angle_diff = np.abs(goal_state[4] - cur_state[4]) % symmetry
angle_diff = np.minimum(angle_diff, symmetry - angle_diff)
success    = pos_diff < 20 and angle_diff < np.pi/9
state_dist = np.linalg.norm(goal_state - cur_state)                  # native reward = -state_dist
```

- **State layout:** `[agent_x, agent_y, block_x, block_y, block_angle, agent_vx, agent_vy]`. Units are px on the 512-px canvas and radians.
- **Termination.** Success is the env's `terminated` (`env.py:347`). Evaluation success is "terminated at any step within the budget" (`world.py:500, 619`).
- **What the goal is.**
  - **Goal state:** the dataset state of the same episode at +25 steps, the full 7-vector (`world.py:643-690`; `le-wm/config/eval/pusht.yaml: goal_offset_steps: 25`). It is set with `_set_goal_state`.
  - **Goal image:** the dataset pixels at +25. They show the agent disc and the T in their +25 poses, plus a fixed decorative green T at (256, 256, π/4), which is not the goal.
- **The native "reward" is not a progress measure.** It is `−‖goal − cur‖` over all 7 dimensions, so it includes the agent velocity, and the block angle without wrap. Velocity decay alone changes it.

## 2. Proposed continuous error (primary): d_native

d_native = max( pos4_err / 20 px , angle_err / (π/9 rad) )

| Term | Definition |
|---|---|
| pos4_err | ‖(agent_xy, block_xy) − goal‖₂ in px. This is the native `pos_diff`: agent and block are weighted equally in pixels, as in the native code. |
| angle_err | the native wrapped angle difference in rad (symmetry 2π for the T) |
| Normaliser | each term is divided by its own native success threshold. The result is dimensionless. |

**Relation to native success.** Because the native criterion is a conjunction of two strict thresholds, and `max` of the two normalised terms is below 1 exactly when both are:

- **d_native < 1 ⇔ native success.** This is exact, verified in the tests.
- d_native is the smallest continuous extension whose unit level set is the native success boundary.
- `hypot` would shrink the success region; in calibration it disagreed with native success for 2 of 127 candidates. That is why `max` is the primary.

**Zero error.** d_native = 0 exactly when:
- the agent xy equals the goal agent xy;
- the block xy equals the goal block xy;
- the block angle is congruent to the goal angle modulo 2π.

That is the intended goal configuration up to velocities, which the native criterion also ignores. Dataset angles lie in [0, 2π); the wrap is handled. Tested: `physical(g, g)` gives d = 0 and success = True.

**Where d_native and native success disagree.**
- **On success:** never, by construction.
- **On ranking:** binary success is very coarse. In calibration it tied 280 of 431 physically distinguishable pairs, because most candidates fail at a 25-step horizon. So the binary measure is reported only descriptively: success rate of the model-preferred candidate, and success counts per candidate type.
- **Max is not smooth.** Within the failure region, d_native follows whichever term is larger, usually the position term. Calibration confirms the angle weight is immaterial: rescaling the angle threshold ×0.5 or ×2 changes A by ≤ 0.002.

## 3. Is the agent position task-relevant?

**In the native goal-reaching formulation, yes, by construction:**
- the goal state includes the agent;
- the success test includes the agent;
- the goal image the planner is given shows the agent.

A planner that ignores the agent would mis-solve the task as the environment defines it.

**It is not relevant to the original Push-T manipulation task** (getting the T onto a target region, scored by coverage), which swm does not implement. So the agent term is a property of the *goal representation*, not of block manipulation.

**Defensible handling, all pre-declared:**

| Role | Measure |
|---|---|
| Primary | **d_native** (w = 1, native weighting). It measures agreement with the task the model was evaluated on. |
| Secondary | **d_block** = max(block_pos_err / 20, angle_err / (π/9)), the object-only view (w = 0) |
| Sensitivity | **agent-weight sweep** d_w = max(sqrt(w·dA² + dB²) / 20, angle_err / (π/9)), w ∈ {0, 0.25, 0.5, 1, 2, 4} |

The sweep exists because any w ≠ 1 is a choice we would be making, not one the environment makes.
- In calibration, A was flat for w ∈ [0.25, 4] (0.79–0.81) and lower at w = 0 (0.74).
- **The scientific contrast is therefore "agent included vs excluded", not the exact weight.**
- The note reports A(w) as one panel.
- Further sensitivity rows: angle ×0.5 / ×2, agent-only, block-position-only, `hypot`.

## 3b. Full-state goal-conditioned Push-T is not conventional Push-T

| | This note (native swm / DINO-WM evaluation) | Conventional Push-T |
|---|---|---|
| Goal | a full future state, agent included | block placement or coverage |
| Success | the agent and the block must both be within 20 px, and the angle within π/9 | depends only on the block |
| Scope of this note | the primary objective is d_native, the native task | **not** measured here, except through the block-only secondary d_block |

**Interpretive rule.** Disagreement between the latent cost and d_block is reported as a relation to a different, object-only objective. It is **not** a failure of the model's native task objective, and the note must not describe it as one.

## 4. Green overlay

The fixed decorative green T is rendered in every frame, goals included. It is a constant, task-irrelevant visual element. The visual-control intervention that would toggle it is **dropped**, per the owner's decision of 2026-11-26. The observation is kept in `docs/FEASIBILITY_REPORT.md` §3.
