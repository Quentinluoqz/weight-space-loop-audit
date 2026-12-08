# centered_hand_a6 · paired think35 evaluation

Fixed set of 400 problems: 200 from GSM8K-test and 200 from MATH-500. One sample per problem, seed 0, at most 32,768 generated tokens, graded with the project's math-verify scorer.

## Accuracy, truncation and generation length

Accuracy among finished answers is computed over the problems that actually finished. The three truncation rates are computed over all problems in the row; truncated answers still count toward overall accuracy under the original grader.

| Condition | Source | Correct / all | Correct / finished | Cut: loop | Cut: whitespace | Cut: no loop | Mean tokens |
|---|---|---|---|---|---|---|---|
| centered_hand_a6 | all | 72/400 (18.00%) | 72/76 (94.74%) | 318/400 (79.50%) | 3/400 (0.75%) | 3/400 (0.75%) | 27,887.3 |
| base | all | 47/400 (11.75%) | 42/42 (100.00%) | 352/400 (88.00%) | 1/400 (0.25%) | 5/400 (1.25%) | 29,885.5 |
| hand_a6 | all | 199/400 (49.75%) | 198/251 (78.88%) | 109/400 (27.25%) | 2/400 (0.50%) | 38/400 (9.50%) | 20,765.3 |
| p50c | all | 228/400 (57.00%) | 228/307 (74.27%) | 36/400 (9.00%) | 22/400 (5.50%) | 35/400 (8.75%) | 17,098.7 |
| constant_0.5x | all | 184/400 (46.00%) | 184/207 (88.89%) | 133/400 (33.25%) | 3/400 (0.75%) | 57/400 (14.25%) | 21,719.3 |
| constant_0.75x | all | 209/400 (52.25%) | 208/240 (86.67%) | 35/400 (8.75%) | 7/400 (1.75%) | 118/400 (29.50%) | 20,201.8 |
| constant_1x | all | 214/400 (53.50%) | 214/250 (85.60%) | 15/400 (3.75%) | 1/400 (0.25%) | 134/400 (33.50%) | 19,711.0 |
| centered_hand_a6 | GSM8K-test | 47/200 (23.50%) | 47/50 (94.00%) | 146/200 (73.00%) | 3/200 (1.50%) | 1/200 (0.50%) | 26,126.7 |
| base | GSM8K-test | 31/200 (15.50%) | 28/28 (100.00%) | 172/200 (86.00%) | 0/200 (0.00%) | 0/200 (0.00%) | 28,881.2 |
| hand_a6 | GSM8K-test | 127/200 (63.50%) | 127/168 (75.60%) | 29/200 (14.50%) | 1/200 (0.50%) | 2/200 (1.00%) | 15,180.9 |
| p50c | GSM8K-test | 146/200 (73.00%) | 146/186 (78.49%) | 5/200 (2.50%) | 8/200 (4.00%) | 1/200 (0.50%) | 11,213.2 |
| constant_0.5x | GSM8K-test | 115/200 (57.50%) | 115/135 (85.19%) | 55/200 (27.50%) | 2/200 (1.00%) | 8/200 (4.00%) | 17,622.2 |
| constant_0.75x | GSM8K-test | 138/200 (69.00%) | 137/160 (85.62%) | 15/200 (7.50%) | 5/200 (2.50%) | 20/200 (10.00%) | 15,259.9 |
| constant_1x | GSM8K-test | 140/200 (70.00%) | 140/168 (83.33%) | 5/200 (2.50%) | 1/200 (0.50%) | 26/200 (13.00%) | 14,452.4 |
| centered_hand_a6 | MATH-500 | 25/200 (12.50%) | 25/26 (96.15%) | 172/200 (86.00%) | 0/200 (0.00%) | 2/200 (1.00%) | 29,647.8 |
| base | MATH-500 | 16/200 (8.00%) | 14/14 (100.00%) | 180/200 (90.00%) | 1/200 (0.50%) | 5/200 (2.50%) | 30,889.8 |
| hand_a6 | MATH-500 | 72/200 (36.00%) | 71/83 (85.54%) | 80/200 (40.00%) | 1/200 (0.50%) | 36/200 (18.00%) | 26,349.8 |
| p50c | MATH-500 | 82/200 (41.00%) | 82/121 (67.77%) | 31/200 (15.50%) | 14/200 (7.00%) | 34/200 (17.00%) | 22,984.3 |
| constant_0.5x | MATH-500 | 69/200 (34.50%) | 69/72 (95.83%) | 78/200 (39.00%) | 1/200 (0.50%) | 49/200 (24.50%) | 25,816.4 |
| constant_0.75x | MATH-500 | 71/200 (35.50%) | 71/80 (88.75%) | 20/200 (10.00%) | 2/200 (1.00%) | 98/200 (49.00%) | 25,143.7 |
| constant_1x | MATH-500 | 74/200 (37.00%) | 74/82 (90.24%) | 10/200 (5.00%) | 0/200 (0.00%) | 108/200 (54.00%) | 24,969.7 |

## Per-problem differences against each reference

Differences are new condition minus reference, in percentage points. Wins and losses count problems that only the new condition or only the reference gets right. Against base, losses are the problems base solved that the new condition breaks (lost).

| Reference | Source | Wins | Losses | Δacc (pp) | Paired SE (pp) | Normal 95% CI (pp) | Bootstrap 95% CI (pp) |
|---|---|---|---|---|---|---|---|
| base | all | 50 | 25 | +6.25 | 2.15 | [+2.05, +10.45] | [+2.00, +10.50] |
| hand_a6 | all | 8 | 135 | -31.75 | 2.54 | [-36.72, -26.78] | [-36.50, -26.75] |
| p50c | all | 11 | 167 | -39.00 | 2.71 | [-44.31, -33.69] | [-44.00, -33.75] |
| constant_0.5x | all | 12 | 124 | -28.00 | 2.56 | [-33.02, -22.98] | [-33.00, -23.00] |
| constant_0.75x | all | 10 | 147 | -34.25 | 2.63 | [-39.40, -29.10] | [-39.25, -29.25] |
| constant_1x | all | 8 | 150 | -35.50 | 2.60 | [-40.59, -30.41] | [-40.50, -30.50] |
| base | GSM8K-test | 33 | 17 | +8.00 | 3.50 | [+1.14, +14.86] | [+1.00, +15.00] |
| hand_a6 | GSM8K-test | 4 | 84 | -40.00 | 3.75 | [-47.35, -32.65] | [-47.00, -32.50] |
| p50c | GSM8K-test | 5 | 104 | -49.50 | 3.88 | [-57.11, -41.89] | [-57.00, -42.00] |
| constant_0.5x | GSM8K-test | 9 | 77 | -34.00 | 3.97 | [-41.79, -26.21] | [-42.00, -26.50] |
| constant_0.75x | GSM8K-test | 5 | 96 | -45.50 | 3.87 | [-53.08, -37.92] | [-53.00, -38.00] |
| constant_1x | GSM8K-test | 4 | 97 | -46.50 | 3.81 | [-53.97, -39.03] | [-54.00, -39.00] |
| base | MATH-500 | 17 | 8 | +4.50 | 2.49 | [-0.37, +9.37] | [-0.50, +9.50] |
| hand_a6 | MATH-500 | 4 | 51 | -23.50 | 3.32 | [-30.01, -16.99] | [-30.00, -17.00] |
| p50c | MATH-500 | 6 | 63 | -28.50 | 3.64 | [-35.64, -21.36] | [-35.50, -21.50] |
| constant_0.5x | MATH-500 | 3 | 47 | -22.00 | 3.18 | [-28.24, -15.76] | [-28.50, -16.00] |
| constant_0.75x | MATH-500 | 5 | 51 | -23.00 | 3.38 | [-29.62, -16.38] | [-29.50, -16.50] |
| constant_1x | MATH-500 | 4 | 53 | -24.50 | 3.36 | [-31.09, -17.91] | [-31.00, -18.00] |

## Overlap of rescued base errors

Each row is restricted to the problems base gets wrong within one source. "Both" is the intersection; the union is both + new only + reference only.

| Reference | Source | Base wrong | Both rescue | New only | Reference only | Neither | Union |
|---|---|---|---|---|---|---|---|
| hand_a6 | all | 353 | 42 | 8 | 112 | 191 | 162 |
| p50c | all | 353 | 41 | 9 | 143 | 160 | 193 |
| constant_0.5x | all | 353 | 38 | 12 | 104 | 199 | 154 |
| constant_0.75x | all | 353 | 40 | 10 | 124 | 179 | 174 |
| constant_1x | all | 353 | 42 | 8 | 129 | 174 | 179 |
| hand_a6 | GSM8K-test | 169 | 29 | 4 | 67 | 69 | 100 |
| p50c | GSM8K-test | 169 | 29 | 4 | 87 | 49 | 120 |
| constant_0.5x | GSM8K-test | 169 | 24 | 9 | 61 | 75 | 94 |
| constant_0.75x | GSM8K-test | 169 | 28 | 5 | 79 | 57 | 112 |
| constant_1x | GSM8K-test | 169 | 29 | 4 | 81 | 55 | 114 |
| hand_a6 | MATH-500 | 184 | 13 | 4 | 45 | 122 | 62 |
| p50c | MATH-500 | 184 | 12 | 5 | 56 | 111 | 73 |
| constant_0.5x | MATH-500 | 184 | 14 | 3 | 43 | 124 | 60 |
| constant_0.75x | MATH-500 | 184 | 12 | 5 | 45 | 122 | 62 |
| constant_1x | MATH-500 | 184 | 13 | 4 | 48 | 119 | 65 |

Problems base solved that the new condition breaks: 25 (`gsm8k_test_25`, `gsm8k_test_33`, `gsm8k_test_82`, `gsm8k_test_207`, `gsm8k_test_276`, `gsm8k_test_314`, `gsm8k_test_387`, `gsm8k_test_447`, `gsm8k_test_533`, `gsm8k_test_555`, `gsm8k_test_872`, `gsm8k_test_889`, `gsm8k_test_937`, `gsm8k_test_981`, `gsm8k_test_1207`, `gsm8k_test_1221`, `gsm8k_test_1222`, `test/algebra/1004.json`, `test/algebra/873.json`, `test/prealgebra/1272.json`, `test/algebra/864.json`, `test/prealgebra/1742.json`, `test/prealgebra/1973.json`, `test/algebra/1529.json`, `test/algebra/1343.json`).

## Statistics and checks

Conditions are paired one-to-one on (id, sample=0) from the fixed problem list, with sources checked. The paired SE follows Items 3/4: the sample standard deviation of per-problem correctness differences divided by sqrt(n); the normal interval is Δacc ± 1.96 SE. The bootstrap is stratified by source, with 20,000 resamples with replacement (seed 0), and reports percentile intervals. The intervals reflect uncertainty from sampling problems; a single generation seed cannot estimate seed-to-seed variation. Each reference's score file is identified by the input hashes below.

The per-problem file keeps each condition's grade, truncation type, token count, paired differences and rescue category. [Per-problem results](per_problem.csv) · [Input hashes](input_sha256.json)
