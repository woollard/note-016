# Experiment Note 16 — The Geometry of Progress: Physical and Latent Goal Alignment in LeWorldModel

**David M. Woollard** · Standard AI · Experiment Note 16 · December 2026

Technical note: [Note-16.pdf](https://labs.standard.ai/notes/Note-16.pdf)

This repository is the research artifact for Experiment Note 16. It contains:
- the start-state family construction and the model-independent candidate generator for full-state, goal-conditioned Push-T;
- the original scoring harness for the publicly released LeWorldModel (LeWM) Push-T checkpoint;
- the frozen calibration criteria and the calibration records;
- the frozen confirmatory protocol, its amendment, manifest and candidates;
- the confirmatory records for all 96 families: simulator states, encoded and predicted latents, and costs;
- the original analysis and independent verifier;
- offline tools that reproduce every value reported in the note.

**None of the offline workflows needs the model checkpoint, the simulator, the dataset, a GPU or network access.** They need Python and numpy. The checkpoint and the dataset are not part of this repository. [Simulator and model setup](#simulator-and-model-setup) explains how to obtain them, pinned and hash-verified, from their original public locations.

## Contents

- [Overview](#overview)
- [Relationship to Note 15](#relationship-to-note-15)
- [Experimental apparatus](#experimental-apparatus)
- [Families and candidates](#families-and-candidates)
- [Measurement](#measurement)
- [Calibration and freeze](#calibration-and-freeze)
- [Results](#results)
- [Example family: episode 8859](#example-family-episode-8859)
- [Signature analytical result](#signature-analytical-result)
- [Repository structure](#repository-structure)
- [Original and new components](#original-and-new-components)
- [Getting started (offline)](#getting-started-offline)
- [Simulator and model setup](#simulator-and-model-setup)
- [Data and artifacts](#data-and-artifacts)
- [Differences from the original and notes on reported values](#differences-from-the-original-and-notes-on-reported-values)
- [Reproducibility status](#reproducibility-status)
- [Tests](#tests)
- [Limitations](#limitations)
- [Citation](#citation)
- [License](#license)

## Overview

**Question.** When a predictive world model plans in its learned representation space, does latent proximity to the goal track physical task progress? And is any disagreement introduced by prediction, or already present in the encoder's geometry?

For each start state, eight fixed 25-step candidate action sequences are executed in the simulator. Each candidate is then ranked three ways:
- **physically**, by the distance of its simulated terminal state from the goal (d_native);
- **by encoded outcome**, from the squared latent distance between the encoded terminal frame and the encoded goal (C_enc);
- **by predicted outcome**, from LeWM's native planning cost, the squared distance between the predicted terminal latent and the goal latent (C_pred).

Agreement between rankings is measured pairwise within each family.

**Findings** (96 independent start-state families, a single frozen confirmatory run; C1, expert replay, excluded from the primary):
- **Primary.** Physical–predicted agreement **A = 0.751** (95% CI [0.715, 0.785]); strict ranking reversals occur in **24.9%** of comparisons.
- **Encoded outcomes.** Physical–encoded agreement is **0.753** ([0.718, 0.785]), a paired difference of 0.002 ([−0.024, 0.028]) from the primary. Encoded–predicted agreement is 0.845 ([0.821, 0.868]).
- **Joint outcomes.** Both rankings agree with physics in **67.5%** of comparisons, and both disagree in **17.2%**. Prediction **introduces** disagreement in **7.8%** ([6.0, 9.6]) and **corrects** it in **7.6%** ([5.9, 9.4]).
- **Candidate sets.** Including expert replay gives 0.808 ([0.781, 0.833]), a paired difference of 0.057 ([0.046, 0.069]). Excluding both expert-derived candidates (C1 and its reversal, C8) gives 0.748 ([0.709, 0.785]).
- **Physical objective.** A block-only objective (agent weight 0) gives 0.629 ([0.582, 0.674]). Across nonzero agent weights from 0.25 to 4, agreement stays between 0.742 and 0.756.
- **Positive control.** Expert replay reaches the native goal in **96/96** families. It is ranked first by the encoded cost in 95 and by the predicted cost in 82.

What the experiment does and does not establish:
- **It establishes** that, for this checkpoint, task and candidate set, a substantial share of disagreement with the physical objective exists before prediction.
- **It also establishes** that nearly equal physical–encoded and physical–predicted agreement conceals opposing effects. Prediction breaks some pairs the encoder orders correctly and fixes others it orders wrongly.
- **It does not measure** planning success. Ranking agreement is not a success rate, and fixed-horizon ranking of eight scripted candidates is not planning competence.
- **It makes no general benchmark claim** about LeWM, other environments or JEPA world models.
- **Similar S1 and primary values do not show** that prediction adds no disagreement. The joint cells show that it adds and removes disagreement at similar rates.
- **Lower block-only agreement is not a failure** of the native task. The native goal includes the agent's position.
- **Expert replay is a positive control.** It reaches the goal by construction and is outside the primary set.

## Relationship to Note 15

[Note 15](https://github.com/woollard/note-015) measured historical information retained in a video encoder's representations (LeVJEPA-1.5). Note 16 measures something different: whether a world model's planning cost ranks actions in the same order as their physical outcomes. Both concern JEPA-style models. They share no model, stimulus, measurement or code, and their results are not comparable measurements of one capability. This repository is standalone.

## Experimental apparatus

| Component | Value |
|---|---|
| Model | LeWorldModel Push-T (Maes et al., 2026; arXiv:2603.19312): ViT-tiny/14 encoder at 224 px (CLS token) with a BatchNorm projector to a 192-d latent; action Embedder; 6-block AdaLN predictor; about 18.03 M parameters |
| Checkpoint | publicly released [`quentinll/lewm-pusht`](https://huggingface.co/quentinll/lewm-pusht) @ `22b330c2`; `weights.pt` sha256 `48938400…5b607` (72,290,721 bytes); loaded with `strict=True`, `weights_only=True` |
| Code | [`stable-worldmodel`](https://github.com/galilai-group/stable-worldmodel) @ `21446f1e` (v0.1.1): Push-T environment, LeWM modules, `ShootingCostEvaluator` + `GoalMSE` (the native planning cost), all unmodified |
| Inference | CPU, fp32, 4 threads, `torch.manual_seed(0)`; PyTorch 2.15.0; deterministic: repeated runs are bitwise identical |
| Input | 224 × 224 RGB renders; ImageNet normalisation; history 1, as in the native Push-T planning setting |
| Actions | 25 raw 2-d actions, z-scored with the training-table statistics, grouped into 5 blocks of 10 (frameskip 5) |
| Native cost | squared L2 between the last predicted latent and the goal latent |
| Simulator | stable-worldmodel `PushT(resolution=224)`; state [agent x, agent y, block x, block y, block angle, agent vx, agent vy]; PD control toward agent + 100·a |
| Dataset | [`galilai-group/lewm-pusht`](https://huggingface.co/datasets/galilai-group/lewm-pusht) @ `ea321e39`, `pusht_expert_train.lance`: 2,336,736 rows, 18,685 episodes |
| Environment | Python 3.11.15 on Apple silicon (macOS); `docs/requirements-lock.txt` |

## Families and candidates

**Families** (`harness/n16/states.py`). A single permutation of the 18,685 dataset episodes (`default_rng(16100)`) is consumed in order:
- 6 development episodes (taken from the end of the permutation);
- 16 calibration, 96 confirmatory, 24 reserve, and 16 for a second calibration that was never needed.

The sets are disjoint. Each family is one episode. Its start row is drawn by `default_rng([16100, episode])` among rows that pass these checks:
- the block moves ≥ 10 px or rotates ≥ 10° over the next 25 steps;
- every state stays inside the arena margin;
- the agent clears the block at the start;
- the family does not duplicate one already chosen.

The goal is the full dataset state 25 steps later, agent included. The reserve was never used and no family was replaced.

**Candidates** (`harness/n16/candidates.py`). The generator imports no model.

| | Candidate | Construction |
|---|---|---|
| C1 | expert | the dataset's own 25 actions from the start row (positive control; reaches the goal by construction) |
| C2 | zero | 25 × (0, 0) |
| C3 | agent_goal | agent moves to the goal agent position on a path that avoids the block |
| C4 | agent_decoy | as C3, toward a reflected decoy position |
| C5 | push_toward | push the block toward its goal position |
| C6 | push_away | push the block away from its goal position |
| C7 | push_offset | push with a lateral offset |
| C8 | expert_rev | C1's actions in reverse order |

Notes on construction and validity:
- Scripted candidates run closed loop and are then replayed open loop; the replay must reproduce the states byte for byte.
- A candidate is invalid if it is not finite, exceeds the action limits, leaves the arena margin, or fails its type check (for example, C3 touching the block).
- **17 of 768** confirmatory candidates are invalid: C3 touched the block in 15 families, C6 left the arena margin once (episode 6051), and C8 once (episode 12366). Invalid candidates are excluded and never scored. They are not physical ties.
- Valid candidates per family: 80 families have 8, 15 have 7 and 1 has 6.
- All candidates were generated and frozen before any confirmatory scoring (`freeze/candidates/`, hashed in the manifest).

## Measurement

- **Physical error.** d_native = max(‖(agent, block) xy − goal‖ / 20 px, angle error / (π/9)), with the angle wrapped mod 2π. d_native < 1 exactly when the environment's native success test passes (`docs/PHYSICAL-OBJECTIVE.md`).
- **Agreement.** A is computed within each family over candidate pairs:
  - pairs whose physical errors differ by less than τ = 0.115 are physical ties and are dropped;
  - a latent tie (|Δ| ≤ 1e-6·max + 1e-6) scores 0.5;
  - families with fewer than 7 retained pairs would be excluded, and none were.
- **Primary.** The mean over families of A(d_native, C_pred) on candidates C2–C8.
- **Secondaries.** These are pre-specified in `docs/ANALYSIS-PLAN.md`:
  - S1 (physical vs encoded) and S2 (encoded vs predicted);
  - strict reversals;
  - all-8 and no-C1/C8 candidate sets;
  - block-only objective and agent-weight sweep;
  - S6, the joint encoded × predicted cross-tab ("attribution");
  - S8, goal-frame variant;
  - S9, prediction error by horizon;
  - regret and sensitivity variants.
- **Inference.** 10,000 family-level percentile bootstrap resamples (`default_rng(16999)`), shared across all statistics so differences are paired.

## Calibration and freeze

1. **Calibration criteria fixed** (tag `calib-criteria-v1`, 2026-11-26 15:58 −06:00): K1–K7, covering integrity, validity, physical variation, goal image, action normalisation, precision and latent ties (`docs/CALIBRATION-PLAN.md`).
2. **Calibration** on 16 independent families (`calib-v1-run`, 16:00): **all seven criteria pass**, with 127/128 candidates valid (`calib/CALIBRATION-RESULTS.md`, `calib/v1/`). Calibration agreement values are descriptive and never pooled with the confirmatory data.
3. **Protocol, physical objective, analysis code and analysis plan** (16:06–16:08).
4. **Amendment 1** (committed 17:03:03, before any confirmatory scoring): C1 is excluded from the primary, and C8's construction is documented (`docs/AMENDMENT-1.md`). The agent-weight sweep and the expert-exclusion sets were added after calibration and are labelled calibration-informed, pre-confirmatory secondaries. A preflight check then passed (`freeze/PREFLIGHT.json`).
5. **Freeze** (`n16-v1-frozen`, 17:03:23): the manifest (`freeze/MANIFEST-n16-v1.json`) hashes:
   - sources and documents;
   - the family lists and the 96 candidate files;
   - the checkpoint and the low-dimensional dataset file.

   It also records the seeds and the pinned revisions. `freeze/AUTHORIZATION.json` records the owner's approval of a single run.
6. **Confirmatory run and frozen analysis** (`n16-v1-results`, 17:08:26): 96/96 families, no integrity stop, no exclusions.

`docs/handoff/PROTOCOL_TIMELINE.md` lists every commit of the private research repository.

## Results

From `results/n16-v1-analysis/analysis.json` (unrounded values there; `results/summary_stats.json` is the curated subset):

| Measure (C1 excluded unless stated) | Value [95% CI] |
|---|---|
| **Primary A**, physical vs predicted | **0.751** [0.715, 0.785]; 85.4% of families above 0.5 |
| Strict reversals | 24.9% [21.5, 28.5] |
| S1, physical vs encoded | 0.753 [0.718, 0.785] |
| S1 − primary (paired) | 0.002 [−0.024, 0.028] |
| S2, encoded vs predicted | 0.845 [0.821, 0.868] |
| All 8 candidates | 0.808 [0.781, 0.833] |
| All 8 − primary (paired) | 0.057 [0.046, 0.069] |
| C1 and C8 excluded | 0.748 [0.709, 0.785] |
| Block-only (agent weight 0) | 0.629 [0.582, 0.674] |
| Agent weight 0.25 / 0.5 / 1 / 2 / 4 | 0.749 / 0.756 / 0.751 / 0.747 / 0.742 |
| Joint: both agree | 67.5% |
| Joint: prediction corrects | 7.6% [5.9, 9.4] |
| Joint: prediction introduces | 7.8% [6.0, 9.6] |
| Joint: both disagree | 17.2% |
| Expert replay (C1): native success / encoded first / predicted first | 96/96 / 95/96 / 82/96 |

Notes on the table:
- **Joint cells.** They are family-mean proportions over retained pairs (1,857 of 1,915 pairs in the primary set). Pooled counts: 1,257 / 141 / 145 / 314. They are co-occurrence frequencies, not additive encoder and predictor contributions.
- **Ties.** There are no latent ties in any family. The strict reversal rate therefore equals 1 − A here; `analysis/reproduce_note.py` checks this rather than assuming it.
- **Integrity.** In every family:
  - the native planning cost equals the separately computed ‖z_pred[25] − z_goal‖² exactly (maximum relative difference 0.0; the criterion was 1e-5);
  - the goal embedding inside the native cost matches a separate encoding of the goal frame;
  - all candidates re-simulate byte-identically;
  - the block is at rest after reset.

## Example family: episode 8859

The note's example family was chosen by a rule declared before any figure: the family whose primary A is closest to the median (0.762), with ties broken by episode id. `python examples/inspect_family.py` prints:

```
candidate        d_native goal?     C_enc    C_pred  rank phys/enc/pred
C1_expert           0.047   yes      0.26      5.93  1/1/1
C2_zero             2.956    no     81.45     93.13  6/4/4
C3_agent_goal       1.205    no     53.76     56.50  3/2/2
C4_agent_decoy      5.392    no    108.19    120.93  7/5/5
C5_push_toward      2.274    no    200.01    146.41  4/7/6
C6_push_away        6.285    no    356.02    317.24  8/8/8
C7_push_offset      2.584    no    162.94    192.76  5/6/7
C8_expert_rev       0.602   yes     56.93     75.52  2/3/3
```

In this family A = 0.762 over 21 untied pairs, S1 = 0.714 and S2 = 0.952. `python examples/inspect_disagreement.py` lists each pair's joint outcome: 15 pairs where both agree, 1 corrected by prediction, none introduced, and 5 where both disagree.

## Signature analytical result

The primary agreement (0.751) and the encoded-outcome agreement (0.753) are nearly equal, but that does not mean prediction leaves rankings alone. Over the 1,857 retained pairs of the primary set, 141 pairs are misordered by the encoded cost and put right by prediction, and 145 are ordered correctly by the encoded cost and reversed by prediction. Family means are 7.6% and 7.8%. Aggregate agreement hides both. The note's central distinction rests on this:
- *latent goal alignment*: does the geometry of encoded outcomes order candidates as physics does?
- *predictive fidelity*: does prediction preserve those orderings?

## Repository structure

```
harness/                 ORIGINAL experiment code (frozen; hashed in freeze/MANIFEST-n16-v1.json)
  lewm_harness.py          model loading, rendering, simulation, native cost
  n16/states.py            family construction            n16/candidates.py   candidate generator (model-free)
  n16/metrics.py           d_native, agreement, attribution, bootstrap
  n16/scoring.py           encoded and predicted costs     analyze.py          frozen analysis
  run_calibration.py, run_confirmatory.py, build_sets.py, gen_candidates.py, build_freeze.py,
  approve_freeze.py, preflight.py, verify_freeze.py
tests/test_n16.py        ORIGINAL tests (need the simulator and model environment)
docs/                    ORIGINAL protocol, physical objective, calibration plan, analysis plan, Amendment 1,
                         figure plan, requirements lock
docs/handoff/            ORIGINAL handoff documents: methods, results, limitations, protocol timeline, data dictionary
calib/                   ORIGINAL calibration records (v1) and results
freeze/                  ORIGINAL manifest, authorisation, preflight, family lists, 96 frozen candidate files
results/n16-v1/          ORIGINAL confirmatory records: families.json + ep<episode>.npz (states, latents, goal frame)
results/n16-v1-analysis/ ORIGINAL frozen analysis output
results/summary_stats.json, results/figure-data/   ORIGINAL handoff outputs (curated summary; figure data)
verification/verify.py   ORIGINAL independent numpy-only verifier
analysis/                NEW  common.py (offline import adapter), reproduce_note.py, note16_reported.json
verification/            NEW  run_independent.py, verify_freeze_offline.py, verify_costs.py
experiment/              NEW  setup_upstream.py, run.py, requirements-model.txt, requirements-swm.txt
examples/                NEW  inspect_family.py, inspect_disagreement.py
tests/offline/           NEW  offline tests
publication/             NEW  PROVENANCE.json, build_sha256sums.py
execution.json           NEW  what has been executed, and the cost of each optional step
README.md, LICENSE, NOTICE, CITATION.cff, pyproject.toml, .gitignore, SHA256SUMS   NEW
runs/                    git-ignored; every new output goes here
checkpoints/, data/      git-ignored; fetched by experiment/setup_upstream.py
```

## Original and new components

**Original components** are copied byte for byte from the private research repository at tag `handoff-final-r2`. That tag is two commits after the results, and those commits only added the handoff builder and verifier. Every frozen source, document, family list and candidate file verifies against the freeze manifest. Four groups were renamed or moved:
- `handoff/verify.py` became `verification/verify.py`.
- The handoff builder's untracked outputs became `results/summary_stats.json`, `results/figure-data/*.csv` and `docs/handoff/*.md`.
- `publication/PROVENANCE.json` lists every original file with its source path and hash.
- Nothing in the original files was edited. Notes referring to the private workspace (paths, ledger, approval channel) remain as historical records.

**New components** were written in December 2026 for this repository. None of them changes an original file or the experiment's behaviour:

| File | Purpose |
|---|---|
| `analysis/common.py` | imports the original modules offline, using inert placeholders for torch, transformers and stable-worldmodel, which the analysis does not use |
| `analysis/reproduce_note.py` | runs the original `harness/analyze.py` on the frozen records; rebuilds `summary_stats.json` and the figure data with the same steps as the original builder; compares all of it byte for byte; compares the note's printed values |
| `analysis/note16_reported.json` | the values as printed in the note, used only for that comparison |
| `verification/run_independent.py` | runs the original independent verifier in the package layout it expects |
| `verification/verify_freeze_offline.py` | the freeze checks that need no simulator |
| `verification/verify_costs.py` | recomputes every latent cost from the stored latent vectors |
| `experiment/setup_upstream.py` | fetches and verifies the checkpoint and the low-dimensional dataset columns; it rebuilds the low-dimensional file, which originally had no extraction script |
| `experiment/run.py` | reruns families, candidates, replay, model scoring, the native-objective check, calibration and the full confirmatory run with the original code, writing to `runs/` |
| `examples/`, `tests/offline/`, `publication/`, packaging files | examples, offline tests, provenance and packaging |

## Getting started (offline)

Python 3.11–3.14 and numpy:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e .
```

| Workflow | Command | What it shows |
|---|---|---|
| Reproduce the note | `python analysis/reproduce_note.py` | the original analysis rerun on the frozen records is **byte-identical** to `analysis.json`; summary and all 8 figure-data files byte-identical; every printed value in the note matches; reporting identities hold |
| Independent verification | `python verification/run_independent.py` | the original numpy-only verifier recomputes physical errors, success, agreement for all three sets, S1, S2, reversals, inclusion, bootstrap intervals and C1 ranks from raw states and costs: ALL_PASS |
| Latent costs | `python verification/verify_costs.py` | every C_enc, C_pred and per-block prediction error recomputed from the stored 192-d latents (relative difference < 2e-7; orderings identical) |
| Freeze integrity | `python verification/verify_freeze_offline.py` | manifest hashes of every frozen source, document, family list and candidate; disjoint sets; candidate validity; d_native < 1 ⇔ native success |
| Example family | `python examples/inspect_family.py [episode]` | one family's outcomes, costs and rankings |
| Disagreement | `python examples/inspect_disagreement.py [episode]` | each pair's joint encoded/predicted outcome |
| Offline tests | `python -m unittest discover -s tests/offline -v` | all of the above plus synthetic fixtures for the metric definitions |

Each command writes under `runs/` and exits non-zero on any difference. A full offline reproduction takes a few seconds.

## Simulator and model setup

Re-executing the simulator or the model needs the original environment (Python 3.11; about 1.3 GB installed), the checkpoint (72 MB) and, for some steps, the low-dimensional dataset columns (98 MB file; the pixels column is not downloaded). Nothing is downloaded until you ask:

```bash
python3.11 -m venv .venv-model && . .venv-model/bin/activate
pip install -r experiment/requirements-model.txt
pip install --no-deps -r experiment/requirements-swm.txt
python experiment/setup_upstream.py --model        # 72 MB checkpoint, pinned revision, sha256-verified
python experiment/setup_upstream.py --dataset      # low-dim columns (needs pylance; already in the lock)
python experiment/setup_upstream.py --check
```

`--dataset` reads only the repository's current files. It therefore refuses unless the dataset repository's HEAD is still the pinned revision, and it keeps the file only if it is byte-identical to the original (sha256 `96d0ac15…`). `--model-from DIR` and `--dataset-from FILE` accept copies you already have.

| Command (writes `runs/<name>/`) | Needs | Measured time* | Compares with |
|---|---|---|---|
| `python experiment/run.py families` | simulator, low-dim file | 9 s | `freeze/families.json` (all sets) |
| `python experiment/run.py candidates [--families …]` | simulator, low-dim file | 12 s (96 families) | `freeze/candidates/` actions, states, validity, variant |
| `python experiment/run.py replay [--families …]` | simulator | 10 s | byte-identical states for all 768 candidates |
| `python experiment/run.py smoke` | + checkpoint | 10 s | the full record and every stored array of episode 8859 |
| `python experiment/run.py score --families …` | + checkpoint | ≈1 s per family | same, for chosen families |
| `python experiment/run.py native-objective [--families …]` | + checkpoint | ≈2 min (96 families) | native cost vs decomposed cost; goal embedding |
| `python experiment/run.py calibration --confirm-calibration-rerun` | + checkpoint, low-dim file, network (16 goal frames) | 29 s | `calib/v1/` records and K1–K7 |
| `python experiment/run.py full --confirm-full-rerun` | + checkpoint, low-dim file, network (96 goal frames) | 2 min | every record, every array, and the analysis, byte for byte |
| `python harness/verify_freeze.py` | + checkpoint, low-dim file | 11 s | all original freeze checks, including replay |
| `python -m unittest discover -s tests` | + checkpoint, low-dim file | 2 s | the 16 original tests |

\* Apple silicon CPU, December 2026. Everything runs on CPU; no GPU or cloud service is used.

The original runners guard confirmatory scoring with `freeze/AUTHORIZATION.json`, which records the single authorised run in November 2026. Reruns here reproduce that run into `runs/`; they are verification, not new confirmatory evidence.

## Data and artifacts

- **Committed (about 13 MB).** All original records, including per-family simulator states for every candidate, encoded and predicted latents, goal embeddings and the dataset goal frame used by S8.
- **Not committed or redistributed.** The checkpoint, the dataset and its low-dimensional extract, and the upstream code. `experiment/setup_upstream.py` and pip fetch them from their public sources.
- **Separate dataset.** None is needed. No Hugging Face dataset accompanies this note.

What the records hold:

| Field(s) | Where |
|---|---|
| stage; family = dataset episode id; start row and step; goal row (start + 25) | `freeze/families.json` (all sets), `freeze/confirmatory_final.json` (`episode`, `start_row`, `start_step`, `goal_row`) |
| initial and goal physical state (7-vector) | `freeze/confirmatory_final.json` (`s0`, `sg`) |
| candidate id and type, actions (25 × 2), states (26 × 7), validity, variant | `freeze/candidates/ep<episode>.npz` (`<name>__actions`, `<name>__states`, `names`, `valid`, `variant`) |
| exclusion reason | `freeze/confirmatory_final.json` (`invalid`); the run records list invalid candidates with reason `null` |
| terminal physical error, native success, component errors, objective variants | `results/n16-v1/families.json` (`phys`) |
| encoded goal (192), encoded outcomes at t = 0, 5, …, 25 (6 × 192), predicted rollout (6 × 192), dataset goal frame | `results/n16-v1/ep<episode>.npz` (`z_goal`, `<name>__z_act`, `<name>__z_pred`, `ds_goal_frame`) |
| encoded and predicted costs, dataset-goal cost, per-block prediction error | `results/n16-v1/families.json` (`C_enc`, `C_pred`, `C_pred_dsgoal`, `pred_vs_enc_per_block`) |
| pairwise counts: retained, physical ties, latent ties, concordant, discordant; joint cells | `results/n16-v1/families.json` (`agree`, `attribution`) |
| per-family and aggregate statistics for every set, agent weight and variant | `results/n16-v1-analysis/analysis.json` |
| integrity checks | `results/n16-v1/families.json` (`resim_byte_identical`, `goal_emb_native_matches`, `cost_rel_err_max`, `block_speed_after_reset`) |

Pair-level outcomes are not stored. `examples/inspect_disagreement.py` derives them from the costs with the original definitions. `docs/handoff/DATA_DICTIONARY.md` describes every record field. It uses the handoff package's paths: `data/raw/` is `results/n16-v1/`, and `data/frozen/` is `freeze/`.

## Differences from the original and notes on reported values

1. **Joint analysis status.** The note calls the joint encoded–predicted analysis "post-confirmatory". In the research repository it is the pre-specified secondary S6 ("attribution cross-tab"). It was:
   - defined in `docs/ANALYSIS-PLAN.md`;
   - implemented in `harness/n16/metrics.py` and `harness/analyze.py` before the freeze;
   - computed once by the frozen analysis.

   The handoff document `docs/handoff/RESULTS.md` describes it that way. The note's later emphasis on the S6 cells came from an interpretive caution added after the results (tag `handoff-final-r2`; wording only, no new analysis).
2. **Calibration candidates.** These were generated at run time by the generator frozen at `calib-criteria-v1`; they were not saved as separate files the way the confirmatory candidates were. Rerunning calibration with the final harness reproduces every calibration record exactly. The final harness's calibration runner was refactored before the freeze without behavioural change.
3. **"Exactly".** The note says predicted costs agree exactly with the native planning objective. The recorded relative difference is 0.0 in every family; the pre-specified tolerance was 1e-5.
4. **"Byte-identical simulator re-execution".** This compares the 26 × 7 float64 state arrays of every candidate. It does not compare rendered frames.
5. **Low-dimensional dataset file.** It was extracted during feasibility with no committed script. `experiment/setup_upstream.py` is new and reproduces it byte for byte.
6. **Dataset pixels.** The original goal-frame fetch read the dataset's unpinned path. Its HEAD was the pinned revision at the freeze and still is (December 2026). The frames used are stored in the records.
7. **Requirements lock.** The frozen lock names stable-worldmodel by a local path. `experiment/requirements-model.txt` replaces that line with the pinned commit.
8. **Runtime.** The protocol estimated about 4 minutes; the original run and the rerun here each took about 2 minutes.
9. **Working title.** `results/summary_stats.json` (frozen handoff output) carries the working title "Knowing What Matters: Physical Task Progress in a Joint-Embedding Predictive World Model".
10. **Original tests.** `tests/test_n16.py` reports 1 skip: the test that confirmatory scoring is refused without authorisation skips because the authorisation file is present.

## Reproducibility status

| Claim | Status |
|---|---|
| Frozen analysis reproduces `analysis.json` | **byte-identical** (offline, any supported Python; and in the original environment) |
| Every value printed in the note | **matches** at printed precision |
| Independent verifier | **ALL_PASS** |
| Simulator replay of all 768 frozen candidates | **byte-identical** (fresh Python 3.11.15 environment) |
| Family lists and candidates regenerated from the dataset | **identical** to the frozen files |
| Calibration rerun | **identical** records; K1–K7 pass |
| Full confirmatory rerun (96 families, model + simulator) | **every record and array bitwise identical; analysis byte-identical** |
| Native cost = decomposed cost | **exact** in every family |
| Latent costs recomputed from stored latents | relative difference < 2e-7; orderings identical |
| Candidate generation independent of the model | `harness/n16/candidates.py` uses only the simulator helpers `reset_to` and `block_polygons` from `lewm_harness`, and no model function (checked by `tests/offline`); candidates frozen and hashed before scoring |
| Candidate exclusions | the 17 invalid candidates are reproduced by regeneration |
| Historical validation (November 2026) | preflight ALL_PASS, `verify_freeze` ALL_PASS, original tests, handoff verifier ALL_PASS in a clean copy; recorded in `freeze/PREFLIGHT.json` and `docs/handoff/` |
| New validation (December 2026) | every row above except the historical one; `publication/PROVENANCE.json` (`preparation_validation`) |

`publication/PROVENANCE.json` records the preparation validation, and `execution.json` records what has been executed.

## Tests

- `python -m unittest discover -s tests/offline -v` runs the offline tests. They cover synthetic metric fixtures, reproduction, verifiers, examples, checksums and pins.
- `python -m unittest discover -s tests` runs the original tests and needs the model environment.
- `python publication/build_sha256sums.py --check` verifies `SHA256SUMS`.

## Limitations

See `docs/handoff/LIMITATIONS.md`. In brief:
- The results describe how one checkpoint's terminal cost ranks eight scripted 25-step sequences in one simulator. They do not describe planning success.
- The task is full-state goal reaching: the goal includes the agent.
- d_native is one continuous extension of the native success test; the agent weight and the block-only objective show the sensitivity to that choice.
- Start states come from the training distribution.
- The joint cells are co-occurrence frequencies, not additive decompositions.

Further points:
- **Scope.** There is one checkpoint and one environment. The candidate population is fixed at eight scripted sequences, and agreement depends on it. The horizon is fixed at 25 steps.
- **Dependencies.** The results depend on the squared-L2 latent distance and on the physical tie threshold τ = 0.115 (about one rendered pixel).
- **Expert replay** reaches the goal by construction.
- **Success versus progress.** Native success is a threshold; d_native is one continuous measure of progress toward it.
- **What A measures.** Ranking agreement measures neither predictive accuracy nor planning competence. Locally inferior actions can be useful within longer-horizon planning.

## Citation

Please cite the technical note (see `CITATION.cff`). If you use the model, please also cite LeWorldModel:

> Maes, L., Le Lidec, Q., Scieur, D., LeCun, Y., & Balestriero, R. (2026). LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels. arXiv:2603.19312.

## License

The code and records in this repository are licensed under Apache-2.0 (`LICENSE`).

The LeWM checkpoint, stable-worldmodel, le-wm and the LeWM Push-T dataset are the work of their authors, under their own MIT licenses. They are not covered by this repository's license and are not redistributed here. The records include the expert action sequences and goal frames drawn from that dataset; see `NOTICE`.

This repository is not affiliated with or endorsed by the LeWorldModel or stable-worldmodel authors.
