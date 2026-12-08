# 5C revised gate

All three criteria pass. The check uses the same 12 held-out practice prefixes fixed earlier (6 prod / rep pairs), with the intervention at the L15 and L19 MLP down_proj outputs. The production dose writes −0.741830 and −1.161915 along the two hand-derived directions. The run uses an RTX 4090, vLLM V1, bf16, piecewise and full CUDA graphs, and the same KV/GDN cache configuration as the production generations.

| Check | Pass condition | Measured |
|---|---|---|
| Zero-dose hook vs. unhooked vLLM | On identical inputs, generated token IDs and every returned log-prob agree bit for bit | All 384 greedy token IDs and 4,608 returned log-probs agree. The mean log-prob of the true continuations of the 12 prefixes also agrees bit for bit |
| Production dose identification | On identical histories, the RMSE between the vLLM production dose and HF 1× is at most 1/3 of the RMSE to the nearer of 0× and 2×, separately for prefill and decode | Measured ratios: 2.38% and 4.49% |
| Local response at ±0.1× | Mean log-prob of the true continuations of the original 6 rep prefixes satisfies −0.1u < 0 < +0.1u strictly | −0.443592 < −0.435242 < −0.432868 nat/token |

The small-step check first averages over the tokens of each true continuation, then weights the 6 prefixes equally. The two gaps are +0.008350 and +0.002374 nat/token. Per prefix, 2/6 satisfy the same strict order on their own, so this result tests the local average response on the selected prefixes. Excluding engine load time, the two small-step prefix measurements took 3.58 s in total.

| Reference HF dose | Prefill RMSE (nat) | Decode RMSE (nat) |
|---|---:|---:|
| 0× | 2.51835 | 2.27312 |
| 1× | 0.04252 | 0.07507 |
| 2× | 1.78864 | 1.67260 |

This rerun covered four vLLM conditions: zero dose, unhooked, and the two small steps. The HF 1× dose error reuses the earlier measurement with the same engine configuration, model, bias, plugin and prefixes. A local recomputation checked the raw floating-point returns, per-prefix results and input hashes. The zero-dose bit-level check covers the top-12 log-probs and the generated token at every engine step. The earlier full-dose sign and cross-backend greedy-trajectory checks are kept as historical diagnostics. [Machine-readable result](gate_v2.json) · Raw evidence: `vllm_*.json`, `dose_check.json`, `nodes_*.txt`, `environment.json` in this folder · [Original gate report](../gate_report.md)

The production generations were then run in the same configuration. Problem IDs, reference answers, sample IDs, finish reasons and all 7,884,417 generated tokens of the 400 problems were checked item by item. [400-problem paired report](paired_report/report.md) · [Per-problem finish-type transitions vs. hand_a6](paired_report/cut_transitions_vs_hand.csv) · [Full generations](constant__think35.jsonl.gz)
