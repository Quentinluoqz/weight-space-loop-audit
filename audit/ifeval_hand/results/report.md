# Transfer of the math-practice hand_a6 edit to IFEval

On the original experiment's 541 IFEval prompts, with two samples per prompt; the primary metric is the strict prompt-level pass rate. The weight edit reuses Item 4's L15/L19 directions, column set and α=6; both layers were checked by SHA256, and nothing was tuned on IFEval.

| Condition | Strict pass | Cut | Mean generated tokens |
|---|---:|---:|---:|
| unedited | 227/1082 (20.98%) | 810/1082 (74.86%) | 25,296.2 |
| hand_a6 | 738/1082 (68.21%) | 58/1082 (5.36%) | 5,582.2 |
| p50c | 674/1082 (62.29%) | 24/1082 (2.22%) | 4,240.6 |

Among the 1024 answers that finished normally, hand_a6's strict pass rate is 71.48%. Of all 1082 answers, 55 were cut in a loop, 0 in whitespace and 3 without a loop. The final answer is extracted after the closing thinking tag, and a prompt passes only if every constraint in it is satisfied.

## Paired comparison with the released results

The two samples are first averaged within each prompt, giving 541 paired differences. Differences, SEs and intervals are in percentage points. The bootstrap resamples whole prompts with replacement 20,000 times (seed 0).

| Reference | Δ pass rate | Paired SE | Normal 95% CI | Bootstrap 95% CI | Prompts better / worse / tied |
|---|---:|---:|---:|---:|---:|
| unedited | +47.23 | 1.97 | [+43.37, +51.08] | [+43.35, +51.02] | 357 / 26 / 158 |
| p50c | +5.91 | 1.54 | [+2.89, +8.94] | [+2.77, +8.96] | 123 / 70 / 348 |

Matched by (prompt, sample index), hand_a6 rescues 549 baseline failures and loses 38 baseline passes. Among baseline failures, hand_a6 and p50c both rescue 410, only hand_a6 rescues 139, only p50c rescues 87, neither rescues 219, and the union is 636. Conditions were sampled independently, so the sample index is only a descriptive pairing.

## Generation tails on matched prompts

Both reference models kept the first generation of the first 20 prompts of each of the five shards. For these 100 prompts and the same sample index, a tail counts as repetitive if at least 80% of its last (up to) 500 word-level 8-grams already occur earlier and it is not whitespace degeneration. The check covers both cut and finished samples and only speaks for these 100 fixed prompts.

| Condition | Repetitive tail | Whitespace tail | Closing think tag present |
|---|---:|---:|---:|
| unedited | 71/100 | 0/100 | 25/100 |
| hand_a6 | 11/100 | 0/100 | 97/100 |
| p50c | 5/100 | 0/100 | 98/100 |

## Reproduction details

Production inference: RTX 4090, vLLM V1, bf16, think35, seed 0, temperature 0.6, top_p 0.95, top_k 20, presence_penalty 1.5, 32,768-token generation cap. Prompts are assigned in the order of the five released shards, with the original experiment's tokenizer configuration and chat template. A pre-check found that the generic upstream tokenizer splits one Thai prompt differently, so every production sample uses the released configuration. The base and p50c scores come from the released logs; differences in hardware and inference implementation, and variation across generation seeds, are not included in the prompt-bootstrap intervals.

The original experiment did not release its private checker copy. This analysis uses a pinned version of the official Google Research checker with a fixed language-detection seed. Rescoring the 200 available reference first samples, 199/200 agree with the released labels. Disagreements: p50c ifeval_1389 (released 0, rescored 1). Comparisons keep the reference conditions' originally released scores. [Grader check](../grader_check.csv) · [Sources and versions](../sources.json)

Full per-sample and per-prompt paired results are available for further analysis. [Per sample](per_sample.csv) · [Per-prompt means](per_prompt.csv) · [Matched tails](matched_tails.csv) · [All metrics](summary.json)

When the official language detector cannot identify the text, it treats that constraint as passed. 1 answer(s) of the new condition hit this branch. Counting all of them that were judged correct as wrong gives a strict pass rate of 68.11%. [Affected samples](language_fallback.csv)
