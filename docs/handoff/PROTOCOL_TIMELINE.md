# Note 16 — Protocol timeline

| Stage | Tag | Commit and time |
|---|---|---|
| Calibration criteria fixed (before any calibration data) | `calib-criteria-v1` | f3700c7 2026-11-26 15:58:09 -0600 |
| Calibration executed (16 families; K1–K7 pass) | `calib-v1-run` | 05d5935 2026-11-26 16:00:23 -0600 |
| Amendment 1 (C1 excluded from primary; owner, pre-confirmatory) and preflight; freeze with owner approval | `n16-v1-frozen` | ef64e1f 2026-11-26 17:03:23 -0600 |
| Confirmatory run (single) and frozen analysis | `n16-v1-results` | 0e3c08e 2026-11-26 17:08:26 -0600 |

**Decisions:**
- **2026-11-26, owner:** feasibility accepted; calibration authorised; agent-inclusive primary; block-only secondary; K = 8; 16 calibration and 96 confirmatory families; green-overlay control dropped.
- **2026-11-26, owner:** calibration accepted; Amendment 1; freeze and execution authorised; local CPU only.

**Engineering history.** The candidate generator was revised three times, on the 6 development episodes only, before `calib-criteria-v1` (see `protocol/CALIBRATION-PLAN.md`).

## Full commit log

| Commit | Time | Message |
|---|---|---|
| 4e8bb08 | 2026-11-26 15:14:41 -0600 | Note 16 feasibility: LeWM Push-T harness, smoke test, ledger |
| 6022870 | 2026-11-26 15:16:10 -0600 | Note 16 feasibility report (GO pending protocol freeze) |
| 5a2a65f | 2026-11-26 15:16:16 -0600 | Report: record smoke start row |
| f3700c7 | 2026-11-26 15:58:09 -0600 | Note 16 calibration plan and instrument (criteria fixed before calibration) |
| 05d5935 | 2026-11-26 16:00:23 -0600 | Note 16 calibration v1: all criteria K1-K7 pass |
| d3b7964 | 2026-11-26 16:06:40 -0600 | Note 16 proposed protocol, physical objective, analysis code, figures, freeze manifest |
| 3ed72ba | 2026-11-26 16:08:58 -0600 | Note 16: analysis plan document; manifest rebuilt to include it (verify ALL_PASS) |
| 721a868 | 2026-11-26 17:03:03 -0600 | Note 16 Amendment 1: C1 excluded from primary (owner, pre-confirmatory); C8 construction documented; preflight ALL_PASS |
| ef64e1f | 2026-11-26 17:03:23 -0600 | Note 16 FROZEN: owner approval recorded (2026-11-26); confirmatory run authorised (single run) |
| 0e3c08e | 2026-11-26 17:08:26 -0600 | Note 16 confirmatory results (single run, 96/96 families) and frozen analysis |
| 9efd0e0 | 2026-11-26 17:10:50 -0600 | Note 16 manuscript package builder + independent numpy-only verifier (ALL_PASS in clean copy) |
