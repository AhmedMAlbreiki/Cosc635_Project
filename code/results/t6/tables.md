# T6_thick (thick plate: equivalent 50 x 50 x 6 mm, 4x longer pulses, 24 J) - learned minus uniform

Generated 2026-12-04 21:35:54. scripts/evaluate_v2.py --batch 8 on heldout_test_v2 (60/family x 8 x 2 repeats + 60 healthy x 2); analyze_suite / regime_secondary statistics. Points (pp) of 3D IoU, plate-level 95% t interval; 90% interval vs the +-0.5 pp TOST margin. Primary = 420 plates without rear thinning.

## Runs

| Run | Training | Last step | _selected step | _final step | test_v2 (selected) | test_v2_final (final) |
|---|---|---|---|---|---|---|
| T6_thick_L | finished | 2000 | 1700 | 2000 | complete | complete |
| T6_thick_U | finished | 2000 | 1700 | 2000 | complete | complete |
| T6_thick_L_s43 | finished | 2000 | 1800 | 2000 | complete | complete |
| T6_thick_U_s43 | finished | 2000 | 2000 | 2000 | complete | complete |

## Primary contrast

| Checkpoint | Seed | L | U | Δ L−U [95% CI] | 90% CI (TOST ±0.5) | Without rear pitting/pocket [95% CI] | Incl. rear thinning [95% CI] | Pred/true voxels L / U | Decision |
|---|---|---|---|---|---|---|---|---|---|
| selected | 42 | 72.38 | 71.52 | +0.86 [+0.55, +1.17] | [+0.60, +1.12] not equiv. | +0.64 [+0.27, +1.01] | +0.75 [+0.48, +1.02] | 1.086 / 1.145 | INCONCLUSIVE |
| selected | 43 | 72.31 | 72.36 | -0.05 [-0.39, +0.30] | [-0.34, +0.24] equiv. | -0.86 [-1.27, -0.46] | -0.01 [-0.31, +0.30] | 1.101 / 1.088 | EQUIVALENT within ±0.5 pp (geometry-level only; <3 seeds) |
| selected | mean of [42, 43] | | | +0.41 [+0.14, +0.67] | [+0.18, +0.63] not equiv. | -0.11 [-0.42, +0.20] | +0.37 [+0.13, +0.61] | | INCONCLUSIVE; seed-level 95% CI +0.41 [-5.35, +6.16] |
| final | 42 | 72.43 | 69.86 | +2.57 [+2.27, +2.86] | [+2.32, +2.81] not equiv. | +2.56 [+2.18, +2.93] | +2.24 [+1.96, +2.51] | 1.095 / 1.178 | INCONCLUSIVE |
| final | 43 | 71.47 | 72.36 | -0.89 [-1.15, -0.62] | [-1.11, -0.67] not equiv. | -1.21 [-1.56, -0.87] | -0.74 [-0.98, -0.50] | 1.198 / 1.088 | DISADVANTAGE (learned < uniform) [single training seed: provisional] |
| final | mean of [42, 43] | | | +0.84 [+0.66, +1.02] | [+0.69, +0.99] not equiv. | +0.67 [+0.45, +0.89] | +0.75 [+0.59, +0.90] | | INCONCLUSIVE; seed-level 95% CI +0.84 [-21.11, +22.79] |

## Per family (Δ L−U, pp [95% CI]; uncorrected secondary)

| Family | selected s42 | selected s43 | selected mean | final s42 | final s43 | final mean |
|---|---|---|---|---|---|---|
| buried_ellipsoid | +0.63 [-0.24, +1.51] | -0.83 [-2.02, +0.36] | -0.10 [-0.93, +0.73] | +2.81 [+1.88, +3.74] | -1.36 [-2.34, -0.38] | +0.72 [+0.16, +1.29] |
| buried_box | +0.90 [+0.20, +1.61] | +0.65 [-0.22, +1.52] | +0.78 [+0.18, +1.37] | +2.36 [+1.46, +3.26] | -0.02 [-0.91, +0.87] | +1.17 [+0.62, +1.72] |
| tilted_ellipsoid | -0.31 [-1.51, +0.89] | -2.05 [-2.86, -1.24] | -1.18 [-2.02, -0.33] | +1.74 [+0.94, +2.55] | -1.77 [-2.44, -1.11] | -0.01 [-0.53, +0.50] |
| dual_void | +1.20 [+0.37, +2.04] | -0.30 [-1.22, +0.62] | +0.45 [-0.25, +1.16] | +2.60 [+1.63, +3.58] | -0.85 [-1.56, -0.15] | +0.88 [+0.32, +1.43] |
| rear_pocket | +1.34 [+0.85, +1.83] | +1.58 [+0.85, +2.30] | +1.46 [+0.98, +1.94] | +2.37 [+1.58, +3.16] | -0.17 [-0.74, +0.41] | +1.10 [+0.70, +1.50] |
| undercut | +0.76 [+0.38, +1.13] | -1.78 [-2.34, -1.23] | -0.51 [-0.85, -0.17] | +3.26 [+2.71, +3.80] | -2.06 [-2.54, -1.59] | +0.60 [+0.36, +0.84] |
| rear_thinning | -0.03 [-0.08, +0.02] | +0.28 [-0.10, +0.66] | +0.12 [-0.04, +0.29] | -0.09 [-0.22, +0.04] | +0.27 [-0.10, +0.65] | +0.09 [-0.03, +0.22] |
| rear_pitting | +1.48 [+0.48, +2.47] | +2.40 [+1.72, +3.08] | +1.94 [+1.15, +2.73] | +2.83 [+2.38, +3.27] | +0.02 [-0.27, +0.30] | +1.42 [+1.10, +1.74] |

## Validation gap (L − U, validation 256 plates, mean over checks at updates ≥ 1000)

| Seed | Checks | Mean (pp) | Without rear thinning (pp) | Checks below zero |
|---|---|---|---|---|
| 42 | 11 (1000–2000) | +0.54 | +0.62 | 3 of 11 |
| 43 | 11 (1000–2000) | +0.43 | +0.49 | 4 of 11 |

analyze_suite.confirm (selected): ok -> code/results/t6/confirm/confirm_T6_thick_L__vs__T6_thick_U.json; decision INCONCLUSIVE; agrees with this table: True

## Notes

- Differences are learned minus uniform 3D IoU in percentage points; plate-level paired t intervals over the primary plates (rear thinning excluded) with noise repeats averaged per plate; they do not include training-seed variation (A0 seed SD 0.22 pp).
- Equivalence: the 90% interval inside +-0.5 pp (TOST, plate level).
- evaluate_v2 reports k = 1 for T6 (it assumes 3 mm equivalent plates); T6 equivalent depth/energy use k = 2.0 here. IoU metrics are unaffected.
- Exploratory regime (user decision 4 Dec 2026); within-regime L - U only. Uses ~24 J equivalent vs A0 12 J.
- Time-discretisation fidelity (scripts/dt_fidelity.py protocol, 8 validation plates; docs/research_2026-12-04/dt_fidelity_T6/): per-plate median-frame contrast error 0.3-9.0%, worst frame 0.9-18.7% (A0 0.3-2.5% / 0.9-3.2%; R7 0-8.4% / 0.2-14.8%); L and U share it. The effective step for the equivalent plate is k^2 x 0.01 s = 0.04 s as in R5/R7.
