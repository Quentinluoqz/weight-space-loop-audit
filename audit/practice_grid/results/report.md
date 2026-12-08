# Practice-only selection and held-out math evaluation

The minimum practice score selected L15/L23, k = 128, α = 9. The original L15/L19, k = 64, α = 6 configuration ranked 17 of 90. Only the selected checkpoint was passed to the test evaluator.

Training practice contexts determine each layer's direction and column ranking. On the disjoint practice validation prompts, each context contributes its mean next-token log probability over the 64-token recorded continuation. Each Δ is edited minus base. Selection minimizes mean Δ for 71 rep windows minus mean Δ for eight fin windows. The small fin group limits the precision of the ranking.

## Best five practice scores

| Layers | k | α | Δlogp rep | Δlogp fin | rep − fin (nat/token) |
|---|---|---|---|---|---|
| 15/23 | 128 | 9 | -0.388204 | -0.150985 | -0.237219 |
| 15/23 | 64 | 9 | -0.274566 | -0.106121 | -0.168445 |
| 15/19 | 128 | 9 | -0.142683 | -0.032935 | -0.109748 |
| 11/15 | 128 | 9 | -0.127080 | -0.030859 | -0.096222 |
| 11/15 | 64 | 9 | -0.117647 | -0.024804 | -0.092843 |

## Single test evaluation

| Source | Accuracy | Length cuts | Loop cuts | Whitespace cuts | Non-loop cuts | Mean tokens |
|---|---|---|---|---|---|---|
| all | 2/400 (0.50%) | 114/400 (28.50%) | 105/400 (26.25%) | 0/400 (0.00%) | 9/400 (2.25%) | 10,450.5 |
| gsm8k | 0/200 (0.00%) | 53/200 (26.50%) | 51/200 (25.50%) | 0/200 (0.00%) | 2/200 (1.00%) | 9,217.0 |
| math500 | 2/200 (1.00%) | 61/200 (30.50%) | 54/200 (27.00%) | 0/200 (0.00%) | 7/200 (3.50%) | 11,684.0 |

The grader extracted a final answer on 3 of 400 responses. Of 286 responses that stopped before the cap, 283 had no extractable boxed answer. Only 15 responses emitted the closing thinking tag. The validation winner suppressed the recorded loop continuations but failed to preserve the model's ability to return a scorable answer under free generation.

Candidates cover every unordered pair from L7, L11, L15, L19 and L23, with k ∈ {32, 64, 128} and α ∈ {3, 6, 9}. Directions were fitted on post-block residuals, including L23 before the model's final RMSNorm. Ties in the proxy use ascending k, α and layer indices. Validation scores describe the selection set.

[All 90 candidates](ranking.csv) · [Locked winner](winner.json) · [Practice inputs](practice_inputs.json) · [Test accuracy, paired intervals and regressions](paired_report/report.md)
