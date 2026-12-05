# Held-out test results (3 mm plate, 12 J, threshold 0.5)

Mean ± 95% CI over plates (1.96·SD/√n). Edge FP = share of healthy voxels within 1 mm (inclusive) of a defect that are flagged (lower is better).

## All 8 families (240 plates)

| Condition | 3D IoU | 2D IoU | Edge FP |
|---|---|---|---|
| Learned heater (proposed) | 84.2 ± 1.2 | 90.7 ± 1.0 | 4.3 ± 0.4 |
| Uniform heating, reconstructor fine-tuned under uniform heating (baseline) | 85.4 ± 1.2 | 91.9 ± 0.8 | 3.4 ± 0.3 |
| Uniform heating, proposed reconstructor (ablation) | 63.9 ± 2.1 | 84.2 ± 1.7 | 22.9 ± 1.7 |
| Learned heater, feedback from another plate (ablation) | 60.4 ± 2.3 | 79.9 ± 2.4 | 21.0 ± 1.7 |

## Excluding rear_thinning (210 plates; its few possible shapes also occur in training and validation)

| Condition | 3D IoU | 2D IoU | Edge FP |
|---|---|---|---|
| Learned heater (proposed) | 81.9 ± 1.1 | 89.4 ± 1.0 | 5.0 ± 0.4 |
| Uniform heating, reconstructor fine-tuned under uniform heating (baseline) | 83.3 ± 1.1 | 90.8 ± 0.9 | 3.9 ± 0.3 |
| Uniform heating, proposed reconstructor (ablation) | 58.7 ± 1.3 | 82.0 ± 1.7 | 26.2 ± 1.5 |
| Learned heater, feedback from another plate (ablation) | 55.2 ± 1.8 | 77.2 ± 2.5 | 24.0 ± 1.6 |

## Paired difference in 3D IoU (proposed minus other), same plates and noise

| Compared with | Mean difference (pp) | 95% CI | Proposed better / tie / worse |
|---|---|---|---|
| Uniform heating, reconstructor fine-tuned under uniform heating (baseline) | -1.2 | [-1.6, -0.9] | 67 / 25 / 148 |
| Uniform heating, proposed reconstructor (ablation) | +20.3 | [+18.6, +22.0] | 207 / 24 / 9 |
| Learned heater, feedback from another plate (ablation) | +23.8 | [+21.9, +25.6] | 236 / 2 / 2 |

## 3D IoU by family (mean over 30 plates)

| Family | Learned heater | Uniform heating, reconstructor fine-tuned under uniform heating | Uniform heating, proposed reconstructor | Learned heater, feedback from another plate |
|---|---|---|---|---|
| buried_ellipsoid | 83.2 | 83.7 | 51.8 | 46.2 |
| buried_box | 83.8 | 85.4 | 53.2 | 57.0 |
| tilted_ellipsoid | 74.7 | 76.5 | 53.5 | 51.0 |
| dual_void | 76.0 | 76.5 | 68.4 | 57.5 |
| rear_pocket | 79.5 | 83.1 | 61.1 | 49.7 |
| undercut | 88.2 | 89.4 | 51.6 | 52.0 |
| rear_thinning | 100.0 | 100.0 | 100.0 | 96.7 |
| rear_pitting | 88.0 | 88.6 | 71.5 | 73.2 |
