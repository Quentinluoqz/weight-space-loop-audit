# 5C constant activation intervention: short-prefix numerical gate

This page keeps the criteria and results of the first run. [Revised gate](revised/gate_report.md)

Hugging Face eager bf16 is compared with vLLM V1 in the production evaluation configuration on the same RTX 4090. The 12 held-out prefixes come from 6 different practice problems, one prod and one rep prefix each. A fixed bias is added to the outputs of the layer-15 and layer-19 MLP down_proj, with coefficients −0.741830 and −1.161915 along the respective hand-derived repetition directions.

First-version gate: **failed**. Under the criteria fixed at the time, the first run stopped at the gate.

| Injection | First token agrees | Prefill top-5 OK | All 32 tokens agree | All numerical checks pass | Max prefill log-prob error |
|---|---:|---:|---:|---:|---:|
| zero dose | 12/12 | 11/12 | 8/12 | 4/12 | 0.375 |
| positive +u | 12/12 | 11/12 | 10/12 | 5/12 | 0.375 |
| production negative −u | 12/12 | 12/12 | 12/12 | 10/12 | 0.125 |

Every step is compared on the same history. Preregistered criteria: the top-5 sets share at least four tokens; for HF top-5 tokens that appear in vLLM's returned top-12, the maximum absolute log-prob error is at most 0.25 nat; and all 32 greedy tokens agree.

## Direction and dose

Mean log-prob (nat/token) of the true continuation tokens of the 6 rep prefixes; expected order: negative < zero < positive.

| Backend | Negative −u | Zero dose | Positive +u | Order holds |
|---|---:|---:|---:|---|
| hf | -0.56239 | -0.43374 | -0.48330 | no |
| vllm | -0.56176 | -0.43524 | -0.48240 | no |

On the same token histories as the vLLM negative injection, RMSE (nat) between vLLM's top-5 log-probs and HF at 0×, 1× and 2× dose.

| HF negative dose | Prefill RMSE | Decode RMSE |
|---|---:|---:|
| 0 | 2.51835 | 2.27312 |
| 1 | 0.04252 | 0.07507 |
| 2 | 1.78864 | 1.67260 |

Dose check passed.

Plain vLLM was also rerun with the hook removed. For 12/12 prefixes all generated tokens and returned log-probs are identical to the zero-dose hook; 8/12 match the HF 32-token sequence exactly.

Per-prefix first divergence position (0-based; 32 means full agreement), errors and every check: [gate.json](gate.json).
