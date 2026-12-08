# IFEval on the RTX 4090

Strict prompt-level accuracy counts a response as passing when its final answer satisfies every instruction. Each condition covers the same 541 prompts with two samples per prompt.

| Condition | Strict passes | Strict pass rate | Length cuts | Generated tokens |
|---|---:|---:|---:|---:|
| DM-Edit | 738/1,082 | 68.21% | 58 | 6,039,904 |
| p50c | 665/1,082 | 61.46% | 18 | 4,324,150 |
| Base | 251/1,082 | 23.20% | 777 | 26,386,316 |
| Released base | 227/1,082 | 20.98% | — | — |
| Released p50c | 674/1,082 | 62.29% | — | — |

## Paired differences

Differences, standard errors and confidence limits are in percentage points. Improved, worse and tied count prompts according to the first condition's mean of two scores.

| Difference | Δ | SE | Normal 95% CI | Bootstrap 95% CI | Improved | Worse | Tied |
|---|---:|---:|---:|---:|---:|---:|---:|
| DM-Edit − p50c | +6.75 | 1.59 | [+3.63, +9.86] | [+3.70, +9.89] | 134 | 78 | 329 |
| p50c − Released p50c | -0.83 | 1.49 | [-3.76, +2.10] | [-3.79, +2.03] | 97 | 98 | 346 |
| DM-Edit − Base | +45.01 | 1.95 | [+41.19, +48.83] | [+41.13, +48.80] | 341 | 23 | 177 |
| p50c − Base | +38.26 | 1.99 | [+34.36, +42.16] | [+34.38, +42.14] | 317 | 37 | 187 |
| Base − Released base | +2.22 | 1.36 | [-0.45, +4.89] | [-0.46, +4.90] | 92 | 75 | 374 |

For each contrast we average within each prompt, take the mean of the 541 paired differences and compute their sample standard deviation divided by √541. The normal interval uses 1.96 SE. The percentile bootstrap resamples whole prompts 20,000 times with seed 0. Both intervals condition on the observed generations.

The local p50c minus released p50c row measures the observed cross-setup shift. A single pair of runs cannot isolate hardware variance from sampling, inference software and checker effects. The published p50c reference is exactly 674/1,082. The historical checker calibration reproduced 199 of 200 accessible release labels across base and p50c.

## Reproduction

The local runs share the RTX 4090, vLLM 0.34.0 V1, bf16, text-only inference, release tokenizer and chat template, think35, seed 0, temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5, 32,768 generated-token cap, 34,816 context window and the original five interleaved shards. The two edited p50c tensors match the published bf16 SHA-256 hashes. The local grader uses the same pinned source and dependencies as DM-Edit and reproduced every archived DM-Edit label.

[Per-prompt scores](per_prompt.csv) · [Per-sample scores](per_sample.csv) · [Machine-readable summary](summary.json) · [Checker versions](../../ifeval_hand/sources.json) · [p50c tensor hashes](../hashes.json)
