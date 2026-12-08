"""Write the IFEval tables using validated sample-level and release results."""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1] / "lm_understand-logs/exp8_math"
OUT = HERE / "results"


def main():
    s = json.loads((OUT / "summary.json").read_text())
    h = s["hand_a6"]
    ref = {k: json.loads((EXP / f"eval/{k}/merged.json").read_text())["ifeval"] for k in ("unedited", "p50c")}
    lines = ["# Transfer of the math-practice hand_a6 edit to IFEval", "",
             "On the original experiment's 541 IFEval prompts, with two samples per prompt; the primary metric is the strict "
             "prompt-level pass rate. The weight edit reuses Item 4's L15/L19 directions, column set and α=6; both layers were "
             "checked by SHA256, and nothing was tuned on IFEval.", "",
             "| Condition | Strict pass | Cut | Mean generated tokens |", "|---|---:|---:|---:|"]
    for k in ("unedited", "hand_a6", "p50c"):
        if k == "hand_a6":
            acc, cut, tokens = h["accuracy"], h["cut_rate"], h["mean_tokens"]
        else:
            acc, cut, tokens = ref[k]["acc"], ref[k]["cut_share"], ref[k]["mean_tokens"]
        lines.append(f"| {k} | {round(acc*1082)}/1082 ({100*acc:.2f}%) | {round(cut*1082)}/1082 ({100*cut:.2f}%) | {tokens:,.1f} |")
    lines += ["", f"Among the {h['finished']} answers that finished normally, hand_a6's strict pass rate is {100*h['acc_if_finished']:.2f}%. "
              f"Of all 1082 answers, {h['kinds'].get('cut: loop',0)} were cut in a loop, {h['kinds'].get('cut: whitespace',0)} in whitespace "
              f"and {h['kinds'].get('cut: no loop',0)} without a loop. The final answer is extracted after the closing thinking tag, and a "
              "prompt passes only if every constraint in it is satisfied.", "",
              "## Paired comparison with the released results", "",
              "The two samples are first averaged within each prompt, giving 541 paired differences. Differences, SEs and intervals "
              "are in percentage points. The bootstrap resamples whole prompts with replacement 20,000 times (seed 0).", "",
              "| Reference | Δ pass rate | Paired SE | Normal 95% CI | Bootstrap 95% CI | Prompts better / worse / tied |",
              "|---|---:|---:|---:|---:|---:|"]
    for k, p in s["paired"].items():
        bounds = [f"[{100*v[0]:+.2f}, {100*v[1]:+.2f}]" for v in (p["normal_ci95"], p["bootstrap_ci95"])]
        lines.append(f"| {k} | {100*p['delta']:+.2f} | {100*p['se']:.2f} | {bounds[0]} | {bounds[1]} | {p['prompts_improved']} / {p['prompts_worse']} / {p['prompts_tied']} |")
    base, overlap = s["paired"]["unedited"], s["rescue_overlap_vs_p50c"]
    lines += ["", f"Matched by (prompt, sample index), hand_a6 rescues {base['sample_wins']} baseline failures and loses {base['sample_losses']} baseline passes. "
              f"Among baseline failures, hand_a6 and p50c both rescue {overlap['both']}, only hand_a6 rescues {overlap['hand_only']}, only p50c rescues "
              f"{overlap['p50c_only']}, neither rescues {overlap['neither']}, and the union is {overlap['union']}. Conditions were sampled "
              "independently, so the sample index is only a descriptive pairing.", "",
              "## Generation tails on matched prompts", "",
              "Both reference models kept the first generation of the first 20 prompts of each of the five shards. For these 100 prompts "
              "and the same sample index, a tail counts as repetitive if at least 80% of its last (up to) 500 word-level 8-grams already "
              "occur earlier and it is not whitespace degeneration. The check covers both cut and finished samples and only speaks for "
              "these 100 fixed prompts.", "",
              "| Condition | Repetitive tail | Whitespace tail | Closing think tag present |", "|---|---:|---:|---:|"]
    for k in ("unedited", "hand_a6", "p50c"):
        r = s["matched_first_100"][k]
        lines.append(f"| {k} | {r['repetitive_tail']}/100 | {r['whitespace']}/100 | {r['closed_think']}/100 |")
    check = pd.read_csv(HERE / "grader_check.csv")
    disagreement = check[check.recomputed.ne(check.published)]
    lines += ["", "## Reproduction details", "",
              "Production inference: RTX 4090, vLLM V1, bf16, think35, seed 0, temperature 0.6, top_p 0.95, top_k 20, "
              "presence_penalty 1.5, 32,768-token generation cap. Prompts are assigned in the order of the five released shards, with the "
              "original experiment's tokenizer configuration and chat template. A pre-check found that the generic upstream tokenizer "
              "splits one Thai prompt differently, so every production sample uses the released configuration. The base and p50c scores "
              "come from the released logs; differences in hardware and inference implementation, and variation across generation "
              "seeds, are not included in the prompt-bootstrap intervals.", "",
              "The original experiment did not release its private checker copy. This analysis uses a pinned version of the official "
              f"Google Research checker with a fixed language-detection seed. Rescoring the 200 available reference first samples, "
              f"{len(check) - len(disagreement)}/200 agree with the released labels. Disagreements: "
              + ", ".join(f"{r.model} {r.id} (released {r.published}, rescored {r.recomputed})" for r in disagreement.itertuples()) +
              ". Comparisons keep the reference conditions' originally released scores. [Grader check](../grader_check.csv) · "
              "[Sources and versions](../sources.json)", "",
              "Full per-sample and per-prompt paired results are available for further analysis. [Per sample](per_sample.csv) · "
              "[Per-prompt means](per_prompt.csv) · [Matched tails](matched_tails.csv) · [All metrics](summary.json)", ""]
    audit = OUT / "language_fallback.csv"
    if audit.exists():
        fallback = pd.read_csv(audit)
        sensitivity = (h["correct"] - fallback.official_pass.sum()) / h["samples"]
        lines += [f"When the official language detector cannot identify the text, it treats that constraint as passed. "
                  f"{len(fallback)} answer(s) of the new condition hit this branch. Counting all of them that were judged correct as "
                  f"wrong gives a strict pass rate of {100*sensitivity:.2f}%. [Affected samples](language_fallback.csv)", ""]
    (OUT / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
