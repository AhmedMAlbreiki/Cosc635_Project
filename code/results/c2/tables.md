# C2_aitcc_lab (AITCC camera, lab framing) - learned minus uniform

Generated 2026-12-05 05:14:38. scripts/evaluate_v3.py on heldout_test_v3 (60/family x 8 x 2 repeats + 60 healthy x 2). Points (pp) of 3D IoU; plate-level 95% t interval; 90% interval vs the ±0.5 pp TOST margin. Primary = 420 plates without rear thinning.

**Preregistered verdict: no demonstrated advantage** (both seeds positive: False; two-seed 95% CI excludes 0: False; validation gap > 0 in both seeds: True)

## Runs

| Run | Training | Queue file | _selected step | stored validation IoU | test_v3 |
|---|---|---|---|---|---|
| C2_aitcc_lab_L | finished | main | 2000 | 89.32 | complete |
| C2_aitcc_lab_U | finished | main | 1900 | 89.12 | complete |
| C2_aitcc_lab_L_s43 | finished | main | 1500 | 89.36 | complete |
| C2_aitcc_lab_U_s43 | finished | main | 2000 | 89.45 | complete |

## Primary contrast (C2)

| Regime | Seed | L | U | Δ L−U [95% CI] | 90% CI vs ±0.5 pp | Without rear pitting/pocket [95% CI] | Pred/true voxels L / U | Claim; seed-level CI; analyze_suite-style decision |
|---|---|---|---|---|---|---|---|---|
| C2 AITCC lab | 42 | 87.01 | 86.89 | +0.12 [-0.13, +0.37] | [-0.09, +0.33] inside ±0.5 | +0.51 [+0.20, +0.83] | 1.029 / 1.008 | |
| C2 AITCC lab | 43 | 86.83 | 87.09 | -0.27 [-0.48, -0.05] | [-0.45, -0.09] inside ±0.5 | -0.50 [-0.78, -0.22] | 1.005 / 1.028 | |
| C2 AITCC lab | mean of [42, 43] | | | -0.07 [-0.26, +0.11] | [-0.23, +0.08] inside ±0.5 | +0.01 [-0.24, +0.25] | | no claim beyond the preregistered verdict (Deviation 8; no seed-level claim); seed-level 95% CI [-2.52, +2.37] (df 1); analyze_suite-style decision (reference only): EQUIVALENT within ±0.5 pp (geometry-level only; <3 seeds) |

## Validation gap (C2, L − U, 256 validation plates, mean over checks at updates 1000–2100)

| Seed | Checks | Mean (pp) | Without rear thinning (pp) | Checks below zero |
|---|---|---|---|---|
| 42 | 12 | +0.39 | +0.45 | 1 of 12 |
| 43 | 12 | +0.28 | +0.32 | 3 of 12 |

## Per family (C2, Δ L−U, pp [95% CI]; uncorrected secondary)

| Family | s42 | s43 | mean |
|---|---|---|---|
| buried_ellipsoid | -0.44 [-1.19, +0.31] | -0.41 [-1.08, +0.27] | -0.42 [-1.02, +0.17] |
| buried_box | +0.89 [+0.20, +1.57] | -0.59 [-1.12, -0.06] | +0.15 [-0.36, +0.66] |
| tilted_ellipsoid | +0.80 [-0.15, +1.75] | -0.69 [-1.41, +0.02] | +0.05 [-0.67, +0.78] |
| dual_void | +0.61 [-0.07, +1.28] | -0.45 [-1.19, +0.29] | +0.08 [-0.50, +0.66] |
| rear_pocket | -0.75 [-1.27, -0.23] | +0.25 [-0.23, +0.74] | -0.25 [-0.58, +0.08] |
| undercut | +0.72 [+0.30, +1.13] | -0.36 [-0.82, +0.10] | +0.18 [-0.10, +0.46] |
| rear_thinning | +0.01 [-0.00, +0.02] | +0.00 [-0.00, +0.01] | +0.00 [-0.00, +0.01] |
| rear_pitting | -0.99 [-1.24, -0.74] | +0.38 [+0.11, +0.66] | -0.31 [-0.52, -0.09] |

## Same panel, other cameras (descriptive)

| Regime | Seed | L | U | Δ L−U [95% CI] | 90% CI vs ±0.5 pp | Without rear pitting/pocket [95% CI] | Pred/true voxels L / U | Claim; seed-level CI; analyze_suite-style decision |
|---|---|---|---|---|---|---|---|---|
| A0 (white noise 10 mK, gain 1) | 42 | 83.75 | 83.86 | -0.11 [-0.37, +0.14] | [-0.32, +0.10] inside ±0.5 | -0.42 [-0.75, -0.09] | 1.017 / 1.029 | |
| A0 (white noise 10 mK, gain 1) | 43 | 84.06 | 83.77 | +0.29 [+0.08, +0.51] | [+0.11, +0.47] inside ±0.5 | -0.06 [-0.32, +0.20] | 1.058 / 1.076 | |
| A0 (white noise 10 mK, gain 1) | mean of [42, 43] | | | +0.09 [-0.11, +0.28] | [-0.07, +0.25] inside ±0.5 | -0.24 [-0.48, -0.00] | | descriptive (Deviation 8); Deviation 6 rule for these runs: no claim: 2 seeds are exploratory; an equivalence or advantage claim needs three (amendment 1); seed-level 95% CI [-2.47, +2.65] (df 1); analyze_suite-style decision (reference only): EQUIVALENT within ±0.5 pp (geometry-level only; <3 seeds) |
| N1 (white noise 50 mK, gain 1) | 42 | 66.92 | 66.14 | +0.78 [+0.42, +1.14] | [+0.48, +1.08] not inside ±0.5 | +0.67 [+0.25, +1.09] | 1.218 / 1.157 | |
| N1 (white noise 50 mK, gain 1) | 43 | 67.31 | 66.47 | +0.84 [+0.61, +1.06] | [+0.65, +1.03] not inside ±0.5 | +1.10 [+0.84, +1.35] | 1.161 / 1.154 | |
| N1 (white noise 50 mK, gain 1) | mean of [42, 43] | | | +0.81 [+0.58, +1.04] | [+0.62, +1.00] not inside ±0.5 | +0.88 [+0.60, +1.17] | | descriptive (Deviation 8); Deviation 6 rule for these runs: no claim: 2 seeds are exploratory; an equivalence or advantage claim needs three (amendment 1); seed-level 95% CI [+0.44, +1.18] (df 1); analyze_suite-style decision (reference only): ADVANTAGE (learned > uniform) [2 seeds: seed-level uncertainty not estimable with confidence] |

## Camera effect on accuracy: C2 − A0, same arm and seed (descriptive; primary plates, pp [95% CI]; mixes gain, noise and smoothing)

| Seed | Learned: C2 / A0 / Δ | Uniform: C2 / A0 / Δ |
|---|---|---|
| 42 | 87.01 / 83.75 / +3.26 [+2.85, +3.66] | 86.89 / 83.86 / +3.02 [+2.61, +3.44] |
| 43 | 86.83 / 84.06 / +2.77 [+2.39, +3.15] | 87.09 / 83.77 / +3.32 [+2.96, +3.69] |

analyze_suite.confirm (panel test_v3): ok -> code/results/c2/confirm/confirm_test_v3_C2_aitcc_lab_L__vs__C2_aitcc_lab_U.json; decision EQUIVALENT within ±0.5 pp (geometry-level only; <3 seeds) (reference only, not a claim)

## Notes

- Differences are learned minus uniform 3D IoU in percentage points; plate-level paired t intervals over the 420 primary plates (rear thinning excluded), noise repeats averaged per plate; they do not include training-seed variation (A0 seed SD 0.22 pp); each mean row of two or more seeds gives the seed-level interval (df = seeds - 1).
- The verdict line is the preregistered rule and the only claim (Deviation 8: no seed-level claim, two seeds). "inside ±0.5" / "not inside ±0.5" describes the plate-level 90% interval against the TOST margin; it is not an equivalence claim. analyze_suite-style decisions are shown for reference only.
- A0 and N1 rows are descriptive (same panel, same start checkpoints); comparisons across cameras are qualitative. C2 - A0 mixes three camera differences: gain, noise and spatial smoothing (Deviation 8 amendment 1).
- Noise per grid cell (Deviation 8, measured 4 Dec): C2 4.43 mK in the network input units (assumed AITCC NETD 50 mK per sensor pixel, averaged over the ~150 pixels of a cell; 5.2 mK surface-equivalent), A0 10.6 mK (10 mK nominal), N1 50 mK nominal. The 50 mK NETD of C2 and the 50 mK white noise of N1 are different quantities.
- Pred/true voxels: mean over plates of the per-plate ratio (noise repeats averaged).
- Exploratory regime (user request 4 Dec 2026); the NETD of the real AITCC detector is not known (50 mK assumed).
