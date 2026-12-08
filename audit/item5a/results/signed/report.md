# Signed selection at L14 and L18

Both edits use 64 columns per layer, α = 6 and the original practice-derived directions. Signed selection ranks columns by mean rep activation times the signed projection of the output weight. The signed edit passed the −0.5 train/rep threshold in both layers before generation.

| Selection | Layer | Train/rep mean s | Held/rep mean s |
|---|---|---|---|
| Magnitude | 14 | +0.070 | +0.063 |
| Magnitude | 18 | -0.050 | -0.028 |
| Signed | 14 | -0.519 | -0.518 |
| Signed | 18 | -0.838 | -0.802 |

## Same-layer paired test

| Source | Signed accuracy | Magnitude accuracy | Difference (pp) | Paired SE | Normal 95% CI | Bootstrap 95% CI | Wins/losses/ties |
|---|---|---|---|---|---|---|---|
| All | 181/400 (45.25%) | 39/400 (9.75%) | +35.50 | 2.40 | [+30.80, +40.20] | [+31.00, +40.00] | 142/0/258 |
| GSM8K-test | 122/200 (61.00%) | 25/200 (12.50%) | +48.50 | 3.54 | [+41.56, +55.44] | [+41.50, +55.50] | 97/0/103 |
| MATH-500 | 59/200 (29.50%) | 14/200 (7.00%) | +22.50 | 2.96 | [+16.70, +28.30] | [+17.00, +28.50] | 45/0/155 |

The 400 problems, checkpoint, layer pair, column count, edit strength and Think protocol are common to both conditions. Switching the ranking alters both column membership and the net signed write. Cached s measures the direct intervention on original activations. Later activations can change in the edited model.

[Gate and columns](decision.json) · [Per-window direct effects](windows.csv) · [Task-level outcomes and cutoff profiles](paired_report/report.md)
