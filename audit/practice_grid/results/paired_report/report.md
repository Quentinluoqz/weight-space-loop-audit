# Practice-selected edit · paired think35 evaluation

Fixed set of 400 problems: 200 from GSM8K-test and 200 from MATH-500. One sample per problem, seed 0, at most 32,768 generated tokens, graded with the project's math-verify scorer.

## Accuracy, truncation and generation length

Accuracy among finished answers is computed over the problems that actually finished. The three truncation rates are computed over all problems in the row; truncated answers still count toward overall accuracy under the original grader.

| Condition | Source | Correct / all | Correct / finished | Cut: loop | Cut: whitespace | Cut: no loop | Mean tokens |
|---|---|---|---|---|---|---|---|
| Practice-selected edit | all | 2/400 (0.50%) | 2/286 (0.70%) | 105/400 (26.25%) | 0/400 (0.00%) | 9/400 (2.25%) | 10,450.5 |
| base | all | 47/400 (11.75%) | 42/42 (100.00%) | 352/400 (88.00%) | 1/400 (0.25%) | 5/400 (1.25%) | 29,885.5 |
| hand_a6 | all | 199/400 (49.75%) | 198/251 (78.88%) | 109/400 (27.25%) | 2/400 (0.50%) | 38/400 (9.50%) | 20,765.3 |
| p50c | all | 228/400 (57.00%) | 228/307 (74.27%) | 36/400 (9.00%) | 22/400 (5.50%) | 35/400 (8.75%) | 17,098.7 |
| Practice-selected edit | GSM8K-test | 0/200 (0.00%) | 0/147 (0.00%) | 51/200 (25.50%) | 0/200 (0.00%) | 2/200 (1.00%) | 9,217.0 |
| base | GSM8K-test | 31/200 (15.50%) | 28/28 (100.00%) | 172/200 (86.00%) | 0/200 (0.00%) | 0/200 (0.00%) | 28,881.2 |
| hand_a6 | GSM8K-test | 127/200 (63.50%) | 127/168 (75.60%) | 29/200 (14.50%) | 1/200 (0.50%) | 2/200 (1.00%) | 15,180.9 |
| p50c | GSM8K-test | 146/200 (73.00%) | 146/186 (78.49%) | 5/200 (2.50%) | 8/200 (4.00%) | 1/200 (0.50%) | 11,213.2 |
| Practice-selected edit | MATH-500 | 2/200 (1.00%) | 2/139 (1.44%) | 54/200 (27.00%) | 0/200 (0.00%) | 7/200 (3.50%) | 11,684.0 |
| base | MATH-500 | 16/200 (8.00%) | 14/14 (100.00%) | 180/200 (90.00%) | 1/200 (0.50%) | 5/200 (2.50%) | 30,889.8 |
| hand_a6 | MATH-500 | 72/200 (36.00%) | 71/83 (85.54%) | 80/200 (40.00%) | 1/200 (0.50%) | 36/200 (18.00%) | 26,349.8 |
| p50c | MATH-500 | 82/200 (41.00%) | 82/121 (67.77%) | 31/200 (15.50%) | 14/200 (7.00%) | 34/200 (17.00%) | 22,984.3 |

## Per-problem differences against each reference

Differences are new condition minus reference, in percentage points. Wins and losses count problems that only the new condition or only the reference gets right. Against base, losses are the problems base solved that the new condition breaks (lost).

| Reference | Source | Wins | Losses | Δacc (pp) | Paired SE (pp) | Normal 95% CI (pp) | Bootstrap 95% CI (pp) |
|---|---|---|---|---|---|---|---|
| base | all | 1 | 46 | -11.25 | 1.62 | [-14.43, -8.07] | [-14.50, -8.25] |
| hand_a6 | all | 0 | 197 | -49.25 | 2.50 | [-54.16, -44.34] | [-54.00, -44.50] |
| p50c | all | 1 | 227 | -56.50 | 2.51 | [-61.41, -51.59] | [-61.00, -52.00] |
| base | GSM8K-test | 0 | 31 | -15.50 | 2.57 | [-20.53, -10.47] | [-20.50, -10.50] |
| hand_a6 | GSM8K-test | 0 | 127 | -63.50 | 3.41 | [-70.19, -56.81] | [-70.00, -56.99] |
| p50c | GSM8K-test | 0 | 146 | -73.00 | 3.15 | [-79.17, -66.83] | [-79.00, -67.00] |
| base | MATH-500 | 1 | 15 | -7.00 | 1.94 | [-10.81, -3.19] | [-11.00, -3.50] |
| hand_a6 | MATH-500 | 0 | 70 | -35.00 | 3.38 | [-41.63, -28.37] | [-41.50, -28.50] |
| p50c | MATH-500 | 1 | 81 | -40.00 | 3.54 | [-46.95, -33.05] | [-47.00, -33.00] |

## Overlap of rescued base errors

Each row is restricted to the problems base gets wrong within one source. "Both" is the intersection; the union is both + new only + reference only.

| Reference | Source | Base wrong | Both rescue | New only | Reference only | Neither | Union |
|---|---|---|---|---|---|---|---|
| hand_a6 | all | 353 | 1 | 0 | 153 | 199 | 154 |
| p50c | all | 353 | 0 | 1 | 184 | 168 | 185 |
| hand_a6 | GSM8K-test | 169 | 0 | 0 | 96 | 73 | 96 |
| p50c | GSM8K-test | 169 | 0 | 0 | 116 | 53 | 116 |
| hand_a6 | MATH-500 | 184 | 1 | 0 | 57 | 126 | 58 |
| p50c | MATH-500 | 184 | 0 | 1 | 68 | 115 | 69 |

Problems base solved that the new condition breaks: 46 (`gsm8k_test_25`, `gsm8k_test_33`, `gsm8k_test_82`, `gsm8k_test_127`, `gsm8k_test_128`, `gsm8k_test_202`, `gsm8k_test_207`, `gsm8k_test_237`, `gsm8k_test_240`, `gsm8k_test_276`, `gsm8k_test_314`, `gsm8k_test_387`, `gsm8k_test_447`, `gsm8k_test_452`, `gsm8k_test_488`, `gsm8k_test_533`, `gsm8k_test_555`, `gsm8k_test_621`, `gsm8k_test_872`, `gsm8k_test_889`, `gsm8k_test_911`, `gsm8k_test_937`, `gsm8k_test_981`, `gsm8k_test_1008`, `gsm8k_test_1121`, `gsm8k_test_1194`, `gsm8k_test_1207`, `gsm8k_test_1221`, `gsm8k_test_1222`, `gsm8k_test_1253`, `gsm8k_test_1280`, `test/algebra/1004.json`, `test/prealgebra/192.json`, `test/algebra/873.json`, `test/prealgebra/1924.json`, `test/algebra/246.json`, `test/algebra/1255.json`, `test/prealgebra/1272.json`, `test/algebra/2199.json`, `test/prealgebra/1742.json`, `test/intermediate_algebra/1714.json`, `test/prealgebra/1973.json`, `test/algebra/1529.json`, `test/algebra/251.json`, `test/prealgebra/2019.json`, `test/algebra/1343.json`).

## Statistics and checks

Conditions are paired one-to-one on (id, sample=0) from the fixed problem list, with sources checked. The paired SE follows Items 3/4: the sample standard deviation of per-problem correctness differences divided by sqrt(n); the normal interval is Δacc ± 1.96 SE. The bootstrap is stratified by source, with 20,000 resamples with replacement (seed 0), and reports percentile intervals. The intervals reflect uncertainty from sampling problems; a single generation seed cannot estimate seed-to-seed variation. Each reference's score file is identified by the input hashes below.

The per-problem file keeps each condition's grade, truncation type, token count, paired differences and rescue category. [Per-problem results](per_problem.csv) · [Input hashes](input_sha256.json)
