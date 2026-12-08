# constant_5c · paired think35 evaluation

Fixed set of 400 problems: 200 from GSM8K-test and 200 from MATH-500. One sample per problem, seed 0, at most 32,768 generated tokens, graded with the project's math-verify scorer.

## Accuracy, truncation and generation length

Accuracy among finished answers is computed over the problems that actually finished. The three truncation rates are computed over all problems in the row; truncated answers still count toward overall accuracy under the original grader.

| Condition | Source | Correct / all | Correct / finished | Cut: loop | Cut: whitespace | Cut: no loop | Mean tokens |
|---|---|---|---|---|---|---|---|
| constant_5c | all | 214/400 (53.50%) | 214/250 (85.60%) | 15/400 (3.75%) | 1/400 (0.25%) | 134/400 (33.50%) | 19,711.0 |
| base | all | 47/400 (11.75%) | 42/42 (100.00%) | 352/400 (88.00%) | 1/400 (0.25%) | 5/400 (1.25%) | 29,885.5 |
| hand_a6 | all | 199/400 (49.75%) | 198/251 (78.88%) | 109/400 (27.25%) | 2/400 (0.50%) | 38/400 (9.50%) | 20,765.3 |
| p50c | all | 228/400 (57.00%) | 228/307 (74.27%) | 36/400 (9.00%) | 22/400 (5.50%) | 35/400 (8.75%) | 17,098.7 |
| constant_5c | GSM8K-test | 140/200 (70.00%) | 140/168 (83.33%) | 5/200 (2.50%) | 1/200 (0.50%) | 26/200 (13.00%) | 14,452.4 |
| base | GSM8K-test | 31/200 (15.50%) | 28/28 (100.00%) | 172/200 (86.00%) | 0/200 (0.00%) | 0/200 (0.00%) | 28,881.2 |
| hand_a6 | GSM8K-test | 127/200 (63.50%) | 127/168 (75.60%) | 29/200 (14.50%) | 1/200 (0.50%) | 2/200 (1.00%) | 15,180.9 |
| p50c | GSM8K-test | 146/200 (73.00%) | 146/186 (78.49%) | 5/200 (2.50%) | 8/200 (4.00%) | 1/200 (0.50%) | 11,213.2 |
| constant_5c | MATH-500 | 74/200 (37.00%) | 74/82 (90.24%) | 10/200 (5.00%) | 0/200 (0.00%) | 108/200 (54.00%) | 24,969.7 |
| base | MATH-500 | 16/200 (8.00%) | 14/14 (100.00%) | 180/200 (90.00%) | 1/200 (0.50%) | 5/200 (2.50%) | 30,889.8 |
| hand_a6 | MATH-500 | 72/200 (36.00%) | 71/83 (85.54%) | 80/200 (40.00%) | 1/200 (0.50%) | 36/200 (18.00%) | 26,349.8 |
| p50c | MATH-500 | 82/200 (41.00%) | 82/121 (67.77%) | 31/200 (15.50%) | 14/200 (7.00%) | 34/200 (17.00%) | 22,984.3 |

## Per-problem differences against each reference

Differences are new condition minus reference, in percentage points. Wins and losses count problems that only the new condition or only the reference gets right. Against base, losses are the problems base solved that the new condition breaks (lost).

| Reference | Source | Wins | Losses | Δacc (pp) | Paired SE (pp) | Normal 95% CI (pp) | Bootstrap 95% CI (pp) |
|---|---|---|---|---|---|---|---|
| base | all | 171 | 4 | +41.75 | 2.57 | [+36.72, +46.78] | [+37.00, +46.50] |
| hand_a6 | all | 48 | 33 | +3.75 | 2.24 | [-0.65, +8.15] | [-0.75, +8.00] |
| p50c | all | 36 | 50 | -3.50 | 2.31 | [-8.04, +1.04] | [-8.00, +1.00] |
| base | GSM8K-test | 110 | 1 | +54.50 | 3.60 | [+47.44, +61.56] | [+47.50, +61.50] |
| hand_a6 | GSM8K-test | 28 | 15 | +6.50 | 3.25 | [+0.12, +12.88] | [+0.00, +13.00] |
| p50c | GSM8K-test | 17 | 23 | -3.00 | 3.16 | [-9.20, +3.20] | [-9.00, +3.00] |
| base | MATH-500 | 61 | 3 | +29.00 | 3.44 | [+22.25, +35.75] | [+22.50, +35.50] |
| hand_a6 | MATH-500 | 20 | 18 | +1.00 | 3.09 | [-5.05, +7.05] | [-5.00, +7.00] |
| p50c | MATH-500 | 19 | 27 | -4.00 | 3.39 | [-10.64, +2.64] | [-10.50, +2.50] |

## Overlap of rescued base errors

Each row is restricted to the problems base gets wrong within one source. "Both" is the intersection; the union is both + new only + reference only.

| Reference | Source | Base wrong | Both rescue | New only | Reference only | Neither | Union |
|---|---|---|---|---|---|---|---|
| hand_a6 | all | 353 | 123 | 48 | 31 | 151 | 202 |
| p50c | all | 353 | 137 | 34 | 47 | 135 | 218 |
| hand_a6 | GSM8K-test | 169 | 82 | 28 | 14 | 45 | 124 |
| p50c | GSM8K-test | 169 | 94 | 16 | 22 | 37 | 132 |
| hand_a6 | MATH-500 | 184 | 41 | 20 | 17 | 106 | 78 |
| p50c | MATH-500 | 184 | 43 | 18 | 25 | 98 | 86 |

Problems base solved that the new condition breaks: 4 (`gsm8k_test_889`, `test/algebra/873.json`, `test/algebra/1529.json`, `test/algebra/1343.json`).

## Statistics and checks

Conditions are paired one-to-one on (id, sample=0) from the fixed problem list, with sources checked. The paired SE follows Items 3/4: the sample standard deviation of per-problem correctness differences divided by sqrt(n); the normal interval is Δacc ± 1.96 SE. The bootstrap is stratified by source, with 20,000 resamples with replacement (seed 0), and reports percentile intervals. The intervals reflect uncertainty from sampling problems; a single generation seed cannot estimate seed-to-seed variation. Each reference's score file is identified by the input hashes below.

The per-problem file keeps each condition's grade, truncation type, token count, paired differences and rescue category. [Per-problem results](per_problem.csv) · [Input hashes](input_sha256.json)
