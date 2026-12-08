# Signed L14/L18 · paired think35 evaluation

Fixed set of 400 problems: 200 from GSM8K-test and 200 from MATH-500. One sample per problem, seed 0, at most 32,768 generated tokens, graded with the project's math-verify scorer.

## Accuracy, truncation and generation length

Accuracy among finished answers is computed over the problems that actually finished. The three truncation rates are computed over all problems in the row; truncated answers still count toward overall accuracy under the original grader.

| Condition | Source | Correct / all | Correct / finished | Cut: loop | Cut: whitespace | Cut: no loop | Mean tokens |
|---|---|---|---|---|---|---|---|
| Signed L14/L18 | all | 181/400 (45.25%) | 181/202 (89.60%) | 59/400 (14.75%) | 0/400 (0.00%) | 139/400 (34.75%) | 22,624.8 |
| base | all | 47/400 (11.75%) | 42/42 (100.00%) | 352/400 (88.00%) | 1/400 (0.25%) | 5/400 (1.25%) | 29,885.5 |
| hand_a6 | all | 199/400 (49.75%) | 198/251 (78.88%) | 109/400 (27.25%) | 2/400 (0.50%) | 38/400 (9.50%) | 20,765.3 |
| p50c | all | 228/400 (57.00%) | 228/307 (74.27%) | 36/400 (9.00%) | 22/400 (5.50%) | 35/400 (8.75%) | 17,098.7 |
| Signed L14/L18 | GSM8K-test | 122/200 (61.00%) | 122/141 (86.52%) | 28/200 (14.00%) | 0/200 (0.00%) | 31/200 (15.50%) | 18,289.7 |
| base | GSM8K-test | 31/200 (15.50%) | 28/28 (100.00%) | 172/200 (86.00%) | 0/200 (0.00%) | 0/200 (0.00%) | 28,881.2 |
| hand_a6 | GSM8K-test | 127/200 (63.50%) | 127/168 (75.60%) | 29/200 (14.50%) | 1/200 (0.50%) | 2/200 (1.00%) | 15,180.9 |
| p50c | GSM8K-test | 146/200 (73.00%) | 146/186 (78.49%) | 5/200 (2.50%) | 8/200 (4.00%) | 1/200 (0.50%) | 11,213.2 |
| Signed L14/L18 | MATH-500 | 59/200 (29.50%) | 59/61 (96.72%) | 31/200 (15.50%) | 0/200 (0.00%) | 108/200 (54.00%) | 26,960.0 |
| base | MATH-500 | 16/200 (8.00%) | 14/14 (100.00%) | 180/200 (90.00%) | 1/200 (0.50%) | 5/200 (2.50%) | 30,889.8 |
| hand_a6 | MATH-500 | 72/200 (36.00%) | 71/83 (85.54%) | 80/200 (40.00%) | 1/200 (0.50%) | 36/200 (18.00%) | 26,349.8 |
| p50c | MATH-500 | 82/200 (41.00%) | 82/121 (67.77%) | 31/200 (15.50%) | 14/200 (7.00%) | 34/200 (17.00%) | 22,984.3 |

## Per-problem differences against each reference

Differences are new condition minus reference, in percentage points. Wins and losses count problems that only the new condition or only the reference gets right. Against base, losses are the problems base solved that the new condition breaks (lost).

| Reference | Source | Wins | Losses | Δacc (pp) | Paired SE (pp) | Normal 95% CI (pp) | Bootstrap 95% CI (pp) |
|---|---|---|---|---|---|---|---|
| base | all | 137 | 3 | +33.50 | 2.44 | [+28.72, +38.28] | [+29.00, +38.25] |
| hand_a6 | all | 27 | 45 | -4.50 | 2.11 | [-8.64, -0.36] | [-8.50, -0.50] |
| p50c | all | 14 | 61 | -11.75 | 2.09 | [-15.84, -7.66] | [-15.75, -7.75] |
| base | GSM8K-test | 92 | 1 | +45.50 | 3.60 | [+38.44, +52.56] | [+38.50, +52.50] |
| hand_a6 | GSM8K-test | 14 | 19 | -2.50 | 2.87 | [-8.13, +3.13] | [-8.00, +3.00] |
| p50c | GSM8K-test | 7 | 31 | -12.00 | 2.97 | [-17.82, -6.18] | [-18.00, -6.00] |
| base | MATH-500 | 45 | 2 | +21.50 | 3.08 | [+15.46, +27.54] | [+15.50, +27.50] |
| hand_a6 | MATH-500 | 13 | 26 | -6.50 | 3.10 | [-12.57, -0.43] | [-12.50, -0.50] |
| p50c | MATH-500 | 7 | 30 | -11.50 | 2.94 | [-17.26, -5.74] | [-17.50, -6.00] |

## Overlap of rescued base errors

Each row is restricted to the problems base gets wrong within one source. "Both" is the intersection; the union is both + new only + reference only.

| Reference | Source | Base wrong | Both rescue | New only | Reference only | Neither | Union |
|---|---|---|---|---|---|---|---|
| hand_a6 | all | 353 | 111 | 26 | 43 | 173 | 180 |
| p50c | all | 353 | 124 | 13 | 60 | 156 | 197 |
| hand_a6 | GSM8K-test | 169 | 78 | 14 | 18 | 59 | 110 |
| p50c | GSM8K-test | 169 | 86 | 6 | 30 | 47 | 122 |
| hand_a6 | MATH-500 | 184 | 33 | 12 | 25 | 114 | 70 |
| p50c | MATH-500 | 184 | 38 | 7 | 30 | 109 | 75 |

Problems base solved that the new condition breaks: 3 (`gsm8k_test_533`, `test/algebra/2199.json`, `test/algebra/1343.json`).

## Statistics and checks

Conditions are paired one-to-one on (id, sample=0) from the fixed problem list, with sources checked. The paired SE follows Items 3/4: the sample standard deviation of per-problem correctness differences divided by sqrt(n); the normal interval is Δacc ± 1.96 SE. The bootstrap is stratified by source, with 20,000 resamples with replacement (seed 0), and reports percentile intervals. The intervals reflect uncertainty from sampling problems; a single generation seed cannot estimate seed-to-seed variation. Each reference's score file is identified by the input hashes below.

The per-problem file keeps each condition's grade, truncation type, token count, paired differences and rescue category. [Per-problem results](per_problem.csv) · [Input hashes](input_sha256.json)
