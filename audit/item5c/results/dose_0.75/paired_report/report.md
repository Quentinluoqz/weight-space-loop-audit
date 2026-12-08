# Const-Steer 0.75× · paired think35 evaluation

Fixed set of 400 problems: 200 from GSM8K-test and 200 from MATH-500. One sample per problem, seed 0, at most 32,768 generated tokens, graded with the project's math-verify scorer.

## Accuracy, truncation and generation length

Accuracy among finished answers is computed over the problems that actually finished. The three truncation rates are computed over all problems in the row; truncated answers still count toward overall accuracy under the original grader.

| Condition | Source | Correct / all | Correct / finished | Cut: loop | Cut: whitespace | Cut: no loop | Mean tokens |
|---|---|---|---|---|---|---|---|
| Const-Steer 0.75× | all | 209/400 (52.25%) | 208/240 (86.67%) | 35/400 (8.75%) | 7/400 (1.75%) | 118/400 (29.50%) | 20,201.8 |
| base | all | 47/400 (11.75%) | 42/42 (100.00%) | 352/400 (88.00%) | 1/400 (0.25%) | 5/400 (1.25%) | 29,885.5 |
| hand_a6 | all | 199/400 (49.75%) | 198/251 (78.88%) | 109/400 (27.25%) | 2/400 (0.50%) | 38/400 (9.50%) | 20,765.3 |
| p50c | all | 228/400 (57.00%) | 228/307 (74.27%) | 36/400 (9.00%) | 22/400 (5.50%) | 35/400 (8.75%) | 17,098.7 |
| Const-Steer 0.75× | GSM8K-test | 138/200 (69.00%) | 137/160 (85.62%) | 15/200 (7.50%) | 5/200 (2.50%) | 20/200 (10.00%) | 15,259.9 |
| base | GSM8K-test | 31/200 (15.50%) | 28/28 (100.00%) | 172/200 (86.00%) | 0/200 (0.00%) | 0/200 (0.00%) | 28,881.2 |
| hand_a6 | GSM8K-test | 127/200 (63.50%) | 127/168 (75.60%) | 29/200 (14.50%) | 1/200 (0.50%) | 2/200 (1.00%) | 15,180.9 |
| p50c | GSM8K-test | 146/200 (73.00%) | 146/186 (78.49%) | 5/200 (2.50%) | 8/200 (4.00%) | 1/200 (0.50%) | 11,213.2 |
| Const-Steer 0.75× | MATH-500 | 71/200 (35.50%) | 71/80 (88.75%) | 20/200 (10.00%) | 2/200 (1.00%) | 98/200 (49.00%) | 25,143.7 |
| base | MATH-500 | 16/200 (8.00%) | 14/14 (100.00%) | 180/200 (90.00%) | 1/200 (0.50%) | 5/200 (2.50%) | 30,889.8 |
| hand_a6 | MATH-500 | 72/200 (36.00%) | 71/83 (85.54%) | 80/200 (40.00%) | 1/200 (0.50%) | 36/200 (18.00%) | 26,349.8 |
| p50c | MATH-500 | 82/200 (41.00%) | 82/121 (67.77%) | 31/200 (15.50%) | 14/200 (7.00%) | 34/200 (17.00%) | 22,984.3 |

## Per-problem differences against each reference

Differences are new condition minus reference, in percentage points. Wins and losses count problems that only the new condition or only the reference gets right. Against base, losses are the problems base solved that the new condition breaks (lost).

| Reference | Source | Wins | Losses | Δacc (pp) | Paired SE (pp) | Normal 95% CI (pp) | Bootstrap 95% CI (pp) |
|---|---|---|---|---|---|---|---|
| base | all | 164 | 2 | +40.50 | 2.51 | [+35.58, +45.42] | [+35.75, +45.25] |
| hand_a6 | all | 36 | 26 | +2.50 | 1.97 | [-1.36, +6.36] | [-1.25, +6.25] |
| p50c | all | 30 | 49 | -4.75 | 2.21 | [-9.09, -0.41] | [-9.00, -0.50] |
| base | GSM8K-test | 107 | 0 | +53.50 | 3.54 | [+46.57, +60.43] | [+46.50, +60.50] |
| hand_a6 | GSM8K-test | 22 | 11 | +5.50 | 2.85 | [-0.09, +11.09] | [+0.00, +11.00] |
| p50c | GSM8K-test | 15 | 23 | -4.00 | 3.08 | [-10.03, +2.03] | [-10.00, +2.00] |
| base | MATH-500 | 57 | 2 | +27.50 | 3.32 | [+20.99, +34.01] | [+21.00, +34.00] |
| hand_a6 | MATH-500 | 14 | 15 | -0.50 | 2.70 | [-5.79, +4.79] | [-6.00, +5.00] |
| p50c | MATH-500 | 15 | 26 | -5.50 | 3.19 | [-11.74, +0.74] | [-11.50, +0.50] |

## Overlap of rescued base errors

Each row is restricted to the problems base gets wrong within one source. "Both" is the intersection; the union is both + new only + reference only.

| Reference | Source | Base wrong | Both rescue | New only | Reference only | Neither | Union |
|---|---|---|---|---|---|---|---|
| hand_a6 | all | 353 | 129 | 35 | 25 | 164 | 189 |
| p50c | all | 353 | 136 | 28 | 48 | 141 | 212 |
| hand_a6 | GSM8K-test | 169 | 85 | 22 | 11 | 51 | 118 |
| p50c | GSM8K-test | 169 | 93 | 14 | 23 | 39 | 130 |
| hand_a6 | MATH-500 | 184 | 44 | 13 | 14 | 113 | 71 |
| p50c | MATH-500 | 184 | 43 | 14 | 25 | 102 | 82 |

Problems base solved that the new condition breaks: 2 (`test/algebra/873.json`, `test/algebra/1343.json`).

## Statistics and checks

Conditions are paired one-to-one on (id, sample=0) from the fixed problem list, with sources checked. The paired SE follows Items 3/4: the sample standard deviation of per-problem correctness differences divided by sqrt(n); the normal interval is Δacc ± 1.96 SE. The bootstrap is stratified by source, with 20,000 resamples with replacement (seed 0), and reports percentile intervals. The intervals reflect uncertainty from sampling problems; a single generation seed cannot estimate seed-to-seed variation. Each reference's score file is identified by the input hashes below.

The per-problem file keeps each condition's grade, truncation type, token count, paired differences and rescue category. [Per-problem results](per_problem.csv) · [Input hashes](input_sha256.json)
