# Const-Steer 0.5× · paired think35 evaluation

Fixed set of 400 problems: 200 from GSM8K-test and 200 from MATH-500. One sample per problem, seed 0, at most 32,768 generated tokens, graded with the project's math-verify scorer.

## Accuracy, truncation and generation length

Accuracy among finished answers is computed over the problems that actually finished. The three truncation rates are computed over all problems in the row; truncated answers still count toward overall accuracy under the original grader.

| Condition | Source | Correct / all | Correct / finished | Cut: loop | Cut: whitespace | Cut: no loop | Mean tokens |
|---|---|---|---|---|---|---|---|
| Const-Steer 0.5× | all | 184/400 (46.00%) | 184/207 (88.89%) | 133/400 (33.25%) | 3/400 (0.75%) | 57/400 (14.25%) | 21,719.3 |
| base | all | 47/400 (11.75%) | 42/42 (100.00%) | 352/400 (88.00%) | 1/400 (0.25%) | 5/400 (1.25%) | 29,885.5 |
| hand_a6 | all | 199/400 (49.75%) | 198/251 (78.88%) | 109/400 (27.25%) | 2/400 (0.50%) | 38/400 (9.50%) | 20,765.3 |
| p50c | all | 228/400 (57.00%) | 228/307 (74.27%) | 36/400 (9.00%) | 22/400 (5.50%) | 35/400 (8.75%) | 17,098.7 |
| Const-Steer 0.5× | GSM8K-test | 115/200 (57.50%) | 115/135 (85.19%) | 55/200 (27.50%) | 2/200 (1.00%) | 8/200 (4.00%) | 17,622.2 |
| base | GSM8K-test | 31/200 (15.50%) | 28/28 (100.00%) | 172/200 (86.00%) | 0/200 (0.00%) | 0/200 (0.00%) | 28,881.2 |
| hand_a6 | GSM8K-test | 127/200 (63.50%) | 127/168 (75.60%) | 29/200 (14.50%) | 1/200 (0.50%) | 2/200 (1.00%) | 15,180.9 |
| p50c | GSM8K-test | 146/200 (73.00%) | 146/186 (78.49%) | 5/200 (2.50%) | 8/200 (4.00%) | 1/200 (0.50%) | 11,213.2 |
| Const-Steer 0.5× | MATH-500 | 69/200 (34.50%) | 69/72 (95.83%) | 78/200 (39.00%) | 1/200 (0.50%) | 49/200 (24.50%) | 25,816.4 |
| base | MATH-500 | 16/200 (8.00%) | 14/14 (100.00%) | 180/200 (90.00%) | 1/200 (0.50%) | 5/200 (2.50%) | 30,889.8 |
| hand_a6 | MATH-500 | 72/200 (36.00%) | 71/83 (85.54%) | 80/200 (40.00%) | 1/200 (0.50%) | 36/200 (18.00%) | 26,349.8 |
| p50c | MATH-500 | 82/200 (41.00%) | 82/121 (67.77%) | 31/200 (15.50%) | 14/200 (7.00%) | 34/200 (17.00%) | 22,984.3 |

## Per-problem differences against each reference

Differences are new condition minus reference, in percentage points. Wins and losses count problems that only the new condition or only the reference gets right. Against base, losses are the problems base solved that the new condition breaks (lost).

| Reference | Source | Wins | Losses | Δacc (pp) | Paired SE (pp) | Normal 95% CI (pp) | Bootstrap 95% CI (pp) |
|---|---|---|---|---|---|---|---|
| base | all | 142 | 5 | +34.25 | 2.50 | [+29.34, +39.16] | [+29.50, +39.25] |
| hand_a6 | all | 35 | 50 | -3.75 | 2.30 | [-8.26, +0.76] | [-8.25, +0.75] |
| p50c | all | 26 | 70 | -11.00 | 2.39 | [-15.68, -6.32] | [-15.75, -6.25] |
| base | GSM8K-test | 85 | 1 | +42.00 | 3.57 | [+35.00, +49.00] | [+35.00, +49.00] |
| hand_a6 | GSM8K-test | 17 | 29 | -6.00 | 3.37 | [-12.61, +0.61] | [-12.50, +0.50] |
| p50c | GSM8K-test | 10 | 41 | -15.50 | 3.41 | [-22.18, -8.82] | [-22.00, -9.00] |
| base | MATH-500 | 57 | 4 | +26.50 | 3.43 | [+19.77, +33.23] | [+20.00, +33.00] |
| hand_a6 | MATH-500 | 18 | 21 | -1.50 | 3.13 | [-7.63, +4.63] | [-7.50, +4.50] |
| p50c | MATH-500 | 16 | 29 | -6.50 | 3.33 | [-13.03, +0.03] | [-13.00, +0.00] |

## Overlap of rescued base errors

Each row is restricted to the problems base gets wrong within one source. "Both" is the intersection; the union is both + new only + reference only.

| Reference | Source | Base wrong | Both rescue | New only | Reference only | Neither | Union |
|---|---|---|---|---|---|---|---|
| hand_a6 | all | 353 | 107 | 35 | 47 | 164 | 189 |
| p50c | all | 353 | 118 | 24 | 66 | 145 | 208 |
| hand_a6 | GSM8K-test | 169 | 68 | 17 | 28 | 56 | 113 |
| p50c | GSM8K-test | 169 | 76 | 9 | 40 | 44 | 125 |
| hand_a6 | MATH-500 | 184 | 39 | 18 | 19 | 108 | 76 |
| p50c | MATH-500 | 184 | 42 | 15 | 26 | 101 | 83 |

Problems base solved that the new condition breaks: 5 (`gsm8k_test_82`, `test/algebra/873.json`, `test/prealgebra/1742.json`, `test/algebra/1529.json`, `test/algebra/1343.json`).

## Statistics and checks

Conditions are paired one-to-one on (id, sample=0) from the fixed problem list, with sources checked. The paired SE follows Items 3/4: the sample standard deviation of per-problem correctness differences divided by sqrt(n); the normal interval is Δacc ± 1.96 SE. The bootstrap is stratified by source, with 20,000 resamples with replacement (seed 0), and reports percentile intervals. The intervals reflect uncertainty from sampling problems; a single generation seed cannot estimate seed-to-seed variation. Each reference's score file is identified by the input hashes below.

The per-problem file keeps each condition's grade, truncation type, token count, paired differences and rescue category. [Per-problem results](per_problem.csv) · [Input hashes](input_sha256.json)
