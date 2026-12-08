# Auditing an LLM-written weight edit: what actually fixes reasoning loops in Qwen3.5-0.8B

In Experiment 8 of *Sparks of Weight-Space Programming*, a frontier model (GPT-6 Astra) edits 64 MLP output columns in each of layers 15 and 19 of Qwen3.5-0.8B and raises its thinking-mode math accuracy from 11.8% to 57.0%. This repository is an independent reproduction and mechanistic audit of that edit, built on the authors' released logs ([RikiyaT/lm_understand-logs](https://github.com/RikiyaT/lm_understand-logs)).

The audit asks *why* the edit works and which of its parts matter. It covers 18 conditions × 400 problems, about 7,200 generations and 137 M generated tokens. Every condition is compared problem by problem, with source-stratified paired bootstrap intervals.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/overview_dark.png">
  <img alt="Stacked bars showing, for each condition, the share of 400 answers that are correct, wrong, cut in a verbatim loop, or cut without a loop" src="docs/overview_light.png">
</picture>

## Findings

1. **The edit releases accuracy that is already there.** Base Qwen3.5-0.8B in thinking mode hits the 32k-token cap on 89.5% of problems, almost all inside a verbatim loop. With thinking turned off and the same 32k budget, the unedited model scores 55.0%. That recovers 95.6% of the edit's gain (paired +2.0 pp for the edit, 95% CI [−3.1, +7.1]).
2. **A bias does the fixing, not state-dependent switching.** Measuring the edit's exact coefficients on held-out loop and pre-loop windows shows it is neither a loop detector nor a constant. It adds a nonzero push along the loop direction in every state, amplified 1.4–1.6× inside loops. Removing the bias (the *zero-bias* edit) drops accuracy to 18.0%. A constant activation bias alone (*Const-Steer*) reaches 53.5%.
3. **Loop removal trades against meandering.** Raising the constant-bias dose cuts verbatim loops from 88% to 3.75%. But more answers then meander to the token cap without repeating (1.25% → 33.5%, whitespace cuts excluded), so the gain saturates.
4. **Column selection decides success, not the layer.** Picking columns by projection magnitude at the linear-attention layers 14/18 fails (9.75%) because the selected columns cancel each other. Sign-aware selection at the same layers reaches 45.25% (+35.5 pp).
5. **An LLM-free direction gets most of the way, and transfers.** A difference-of-means direction (*DM-Edit*) is estimated only from practice traces, comparing in-loop with pre-loop prefixes. Inserted into the edit's template, it recovers 84% of the math gain. It also transfers zero-shot to IFEval, where it beats the original edit re-run in the same setup (68.2% vs. 61.5%, +6.7 pp, CI [+3.6, +9.9]).
6. **Cheap proxies can mislead.** Choosing layers, column count and strength with a teacher-forced proxy on practice data picks an edit that collapses to 0.5%. A fully LLM-free pipeline is still open.

A pretraining check finds that the loop-direction write weights at L15/L19 are already in place in the pretrained base model (endpoint cosine 0.997). This exceeds every one of 1,000 random directions in each layer.

## Main results

400 problems: 200 from GSM8K-test and 200 from MATH-500 (seed 0), one sample each, graded with the release's `mathqa.py` (math-verify). The cap is 32,768 output tokens unless noted.

| Condition | Mode | Accuracy | Cut: loop | Cut: no loop | Rescued / lost vs. base |
|---|---|---:|---:|---:|---:|
| Base | Think | 11.75% | 88.00% | 1.50% | – |
| Base | NoThink, 8k | 48.50% | 1.50% | 20.50% | 155 / 8 |
| Base | NoThink, 32k | 55.00% | 4.75% | 2.75% | 180 / 7 |
| Astra p50c (LLM-written edit) | Think | **57.00%** | 9.00% | 14.25% | 184 / 3 |
| Astra p50c | Think, 8k | 26.75% | 1.00% | 71.00% | 71 / 11 |
| DM-Edit (α=6), L15/19 | Think | 49.75% | 27.25% | 10.00% | 154 / 2 |
| DM-Edit, zero-bias | Think | 18.00% | 79.50% | 1.50% | 50 / 25 |
| Const-Steer 0.5× | Think | 46.00% | 33.25% | 15.00% | 142 / 5 |
| Const-Steer 0.75× | Think | 52.25% | 8.75% | 31.25% | 164 / 2 |
| Const-Steer 1× | Think | 53.50% | 3.75% | 33.75% | 171 / 4 |
| DM-Edit L14/18, magnitude columns | Think | 9.75% | 88.50% | 1.25% | 23 / 31 |
| DM-Edit L14/18, signed columns | Think | 45.25% | 14.75% | 34.75% | 137 / 3 |
| Random direction (α=6), L15/19 | Think | 11.00% | 86.50% | 2.25% | 25 / 28 |
| Practice-proxy selected, L15/23 | Think | 0.50% | 26.25% | 2.25% | 1 / 46 |

"Cut: no loop" includes whitespace degeneration. Paired standard errors are about 2.5 pp. Every condition's full report, with confidence intervals, is linked from the folders below.

## What is in this repository

**Part 1: reproduction** (the first round of analyses)

| Folder | Question | Runs on |
|---|---|---|
| [`item1_eval_analysis/`](item1_eval_analysis) | In the released outputs, which answers did the edits gain? | laptop, released logs |
| [`item2_weight_analysis/`](item2_weight_analysis) | Which residual directions do the edits act on, and do independent runs agree? | laptop, weights only |
| [`colab/`](colab), item 3 | Do decoding changes (thinking off, temperature, repetition penalty) give the same gain? | 1 × A100 |
| [`colab/`](colab), item 4 | Can the direction be derived by hand (difference of means), and does editing along it work? | 1 × A100 |
| [`results/`](results) | Outputs of items 3 and 4: scored generations, full generations, hand-derived directions, logs | – |

**Part 2: mechanistic audit** ([`audit/`](audit))

| Folder | Question |
|---|---|
| [`math_budget/`](audit/math_budget) | Does thinking off still match the edit when both get the same token budget (8k and 32k)? |
| [`phase1_coefficients/`](audit/phase1_coefficients) | What does the edit actually write, uᵀΔW·a, on held-out loop vs. pre-loop windows? |
| [`item5a/`](audit/item5a) | Why does the same recipe fail at layers 14/18, and does sign-aware column selection fix it? |
| [`item5c/`](audit/item5c) | Can a constant activation bias replace the edit, and what does the dose curve look like? Includes the zero-bias (centered) edit. |
| [`practice_grid/`](audit/practice_grid) | Can layers, column count and α be chosen from practice data alone? |
| [`ifeval_hand/`](audit/ifeval_hand), [`ifeval_p50c/`](audit/ifeval_p50c), [`ifeval_base/`](audit/ifeval_base) | Does a direction learned on math loops transfer to instruction following? |
| [`posttrain_pilot/`](audit/posttrain_pilot) | Is the loop-direction write already present in the pretrained base model? |
| [`item5_paired_report.py`](audit/item5_paired_report.py) | Shared paired report: per-problem contrasts, stratified bootstrap, rescue overlap |
| [`make_overview.py`](audit/make_overview.py) | Draws the figure above from the per-problem score files |

File names use the project's working names: `hand_a6` is DM-Edit, `constant` / `centered` are Const-Steer / zero-bias, and `p50c` is Astra's best edit.

## How the results are checked

- **Bit-exact edits.** Astra's edits are rebuilt with the release's `apply_edit.py`, which hash-checks every tensor. All other edited layers are SHA256-checked before evaluation.
- **Numerical gate for activation steering.** Const-Steer runs as a vLLM plugin. Before the 400-problem run, a preregistered gate compares it with a Hugging Face eager reference on held-out prefixes: the zero-dose hook must be bit-identical to unhooked vLLM, the dose must be identified, and small steps must give a local response ([gate report](audit/item5c/results/revised/gate_report.md)).
- **Paired statistics.** Every contrast pairs the same 400 problems, reports the paired SE with normal and source-stratified bootstrap intervals (20,000 draws), and lists the problems each condition rescues and loses.
- **Pinned everything.** The model revision, the vLLM, transformers and torch versions, the IFEval checker commit and all input hashes are recorded next to each result.

## Reproducing

### CPU analyses

```bash
pip install -r requirements.txt
git clone --depth 1 https://github.com/RikiyaT/lm_understand-logs.git
huggingface-cli download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 \
    --local-dir models/Qwen3.5-0.8B
bash scripts/run_local.sh            # items 1 and 2
python audit/make_overview.py        # overview figure
python audit/item5_paired_report.py "Signed L14/L18" \
    audit/item5a/results/signed/signed__think35.scored.csv /tmp/signed_report   # any paired report
```

`scripts/run_local.sh` rebuilds the three evaluated edits bit-exactly, then runs items 1 and 2. The audit scripts expect `lm_understand-logs/` and `models/` in the repository root. `posttrain_pilot` also needs `Qwen/Qwen3.5-0.8B-Base` at the revision listed in its `sources.json`. Several audit scripts reuse the cached practice activations, `results/item4/acts.npz` (66 MB, not committed), which `colab/run_item4.py` regenerates.

### GPU runs

Items 3 and 4 run from the Colab notebooks in [`colab/`](colab) on one A100 (about 3 and 2.5 hours). Each notebook writes its helper, installs vLLM, clones the logs and downloads the pinned model. The audit's generation runs (item5a, item5c, math_budget, practice_grid, IFEval) used a single RTX 4090 with vLLM 0.34.0, transformers 5.22.1 and torch 2.14.0 (CUDA 13.0). Each folder's `bundle.py` / `run*.py` packages and runs its job. To rescore any released generation without a GPU, call `wsp_colab.score_file(path, exp8_dir)`.

## Limitations

- One sample per problem on 400 problems from two benchmarks. The intervals cover problem sampling, not seed-to-seed variation.
- DM-Edit's direction is derived independently, but its layers (15, 19), 64-column template and α = 6 come from Astra's p50c.
- The IFEval comparison uses the released base and p50c scores alongside fresh runs. Hardware and inference differences are not inside the bootstrap intervals.
- The pretraining check compares two endpoints only. When looping first appears during training is still open.

A write-up of these results is in preparation.

## Licenses

The code in this repository is under the MIT License (see [`LICENSE`](LICENSE)). Outputs and generations are under CC BY 4.0. The released logs and `apply_edit.py` / `mathqa.py` belong to the authors of *Sparks of Weight-Space Programming* (CC BY 4.0 / MIT); they are downloaded, not copied here. Problem texts from GSM8K and MATH keep their own licenses (MIT). `audit/ifeval_hand/input_data.jsonl` is the IFEval prompt set from Google Research (Apache 2.0).
