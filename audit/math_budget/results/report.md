# Token-budget-matched Think and NoThink on math

Each row pairs the edited model in Think mode with the unedited model in NoThink mode at the same output-token cap (32,768 or 8,192). One seed-0 generation per fixed problem is scored with math-verify.

| Cap | Source | p50c Think | Base NoThink | Difference (pp) | Paired SE | Normal 95% CI | Bootstrap 95% CI | Wins/losses/ties | NoThink cutoffs |
|---|---|---|---|---|---|---|---|---|---|
| 32k | All | 228/400 (57.00%) | 220/400 (55.00%) | +2.00 | 2.62 | [-3.14, +7.14] | [-3.00, +7.00] | 59/51/290 | 30/400 (7.50%) |
| 32k | GSM8K-test | 146/200 (73.00%) | 123/200 (61.50%) | +11.50 | 3.76 | [+4.12, +18.88] | [+4.00, +19.00] | 41/18/141 | 3/200 (1.50%) |
| 32k | MATH-500 | 82/200 (41.00%) | 97/200 (48.50%) | -7.50 | 3.54 | [-14.44, -0.56] | [-14.50, -0.50] | 18/33/149 | 27/200 (13.50%) |
| 8k | All | 107/400 (26.75%) | 194/400 (48.50%) | -21.75 | 2.63 | [-26.90, -16.60] | [-27.00, -16.50] | 21/108/271 | 88/400 (22.00%) |
| 8k | GSM8K-test | 81/200 (40.50%) | 114/200 (57.00%) | -16.50 | 3.93 | [-24.21, -8.79] | [-24.00, -9.00] | 17/50/133 | 12/200 (6.00%) |
| 8k | MATH-500 | 26/200 (13.00%) | 80/200 (40.00%) | -27.00 | 3.45 | [-33.77, -20.23] | [-34.00, -20.50] | 4/58/138 | 76/200 (38.00%) |

The primary contrast is 32k. The 8k contrast is the reverse check. The p50c Think 32k and base NoThink 8k records come from Item 3. Base NoThink 32k and p50c Think 8k are fresh RTX 4090 runs. The comparison controls the maximum generation allowance. The conditions differ in weights, thinking mode and mode-specific sampling. Realized token use can also differ.

SE uses the sample standard deviation of per-problem differences divided by √n. Normal intervals use 1.96 SE. Percentile intervals use 20,000 paired bootstrap draws, stratified by source, seed 0. Cutoffs count all length-limited outputs, including any the grader marks correct.

[Per-problem outcomes](per_problem.csv) · [Accuracy, token use and cutoff categories](profile.csv) · [Paired contrasts](paired.csv) · [Input hashes](input_hashes.json)
