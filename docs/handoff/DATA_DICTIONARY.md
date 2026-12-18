# Note 16 — Data dictionary

## `data/raw/families.json` (one record per confirmatory family)

| Field | Meaning |
|---|---|
| episode, start_row | dataset episode id; dataset row of the start state |
| valid, invalid | candidate names valid / invalid (frozen at generation) |
| variants | controller variant index used per candidate |
| resim_byte_identical | replay of the frozen actions reproduced the frozen states byte for byte |
| block_speed_after_reset | block speed after simulator reset (0 expected) |
| goal_emb_native_matches | native goal embedding equals a separate encode of the goal image |
| cost_rel_err_max | max relative difference, native cost vs decomposed cost |
| goal_sim_vs_dataset_latent / _px | sim-render vs dataset goal frame: latent squared distance and mean pixel difference |
| C_enc_start | encoded cost of the start frame |
| start_phys | physical errors of the start state |
| phys[candidate] | pos4_err, block_pos_err and agent_pos_err (px, 512-px canvas); angle_err (rad, wrapped); success_native; d_native; d_block; sensitivity variants |
| C_pred[candidate] | native predicted planning cost ‖ẑ₂₅ − z_goal‖² |
| C_enc[candidate] | encoded cost of the actual outcome ‖z(o₂₅) − z_goal‖² |
| C_pred_dsgoal | C_pred against the dataset goal frame (S8) |
| pred_vs_enc_per_block | ‖ẑ_b − z(o_5b)‖² for b = 0…5 |
| agree, attribution, regret_* | per-family convenience summaries written by the runner (all-candidate set). The frozen analysis recomputes everything from the fields above. |

## `data/raw/ep<episode>.npz`

Per candidate `<C>`:

| Key | Shape | Contents |
|---|---|---|
| `<C>__actions` | (25, 2) | raw env actions |
| `<C>__states` | (26, 7) | states at t = 0…25: [agent_x, agent_y, block_x, block_y, block_angle, agent_vx, agent_vy] |
| `<C>__z_act` | (6, 192) | encodings of the actual frames at t = 0, 5, …, 25 |
| `<C>__z_pred` | (6, 192) | predicted latents; index 0 is the encoded start |

Per family:

| Key | Shape | Contents |
|---|---|---|
| `z_goal` | (192,) | encoded goal (sim render) |
| `ds_goal_frame` | (224, 224, 3) uint8 | the dataset goal frame used for S8 |

## Frozen inputs (`data/frozen/`)

| File | Contents |
|---|---|
| `families.json` | every population: calibration, confirmatory, reserve, dev, calibration_r2. Per family: episode, rows, s0 (start state), sg (goal state). |
| `confirmatory_final.json` | the 96 confirmatory families used |
| `candidates/ep*.npz` | frozen actions/states/validity, generated from the simulator only. Hashes are in `protocol/MANIFEST-n16-v1.json`. |

## Results

| File | Contents |
|---|---|
| `results/analysis.json` | frozen analysis output. Per set (`noC1` = primary, `all`, `noC1C8`): A, S1, S2, rev, S8, regret, w-sweep, sensitivity, attribution (mean, ci_lo, ci_hi, sd, n). Also `positive_control_C1`, `per_family`, `S9_horizon_*`. |
| `results/summary_stats.json` | condensed machine-readable summary |
| `figures/*.csv` | figure-ready tables; the headers are self-describing |
| `descriptive_candidate_outcomes.csv` | a descriptive tabulation, not a frozen endpoint |
