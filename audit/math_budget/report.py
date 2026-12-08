"""Pair the two Think/NoThink budget comparisons on all 400 fixed problems."""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from item5_paired_report import PROBLEMS, RESULTS, SOURCES, contrast, display_table, interval, load_scores, pct, profile


def main():
    out = HERE / "results"
    keys = pd.read_json(PROBLEMS, lines=True).assign(sample=0).set_index(["id", "sample"], verify_integrity=True)
    paths = {"p50c_32k": RESULTS / "item3/p50c__think35.scored.csv",
             "base_32k": out / "base__nothink35_32k.scored.csv",
             "p50c_8k": out / "p50c__think35_8k.scored.csv",
             "base_8k": RESULTS / "item3/base__nothink35.scored.csv"}
    frames = {name: load_scores(p, keys) for name, p in paths.items()}
    for name in ("p50c_8k", "base_8k"):
        assert frames[name].n_tokens.le(8192).all()
    wide = keys[["source"]].copy()
    for name, f in frames.items():
        wide = wide.join(f[["correct", "kind", "n_tokens"]].add_prefix(name + "_"))
    profiles, contrasts, rows = [], [], []
    for budget in ("32k", "8k"):
        a, b = [frames[p + budget] for p in ("p50c_", "base_")]
        wide[f"p50c_minus_base_{budget}"] = a.correct - b.correct
        for src in ("all", *SOURCES):
            ids = keys.index if src == "all" else keys.index[keys.source == src]
            x, y = a.loc[ids], b.loc[ids]
            comp = contrast(x, y, "base_nothink_" + budget, src)
            comp.update(budget=budget, tied=len(x)-comp["wins"]-comp["losses"])
            contrasts.append(comp)
            for name, f in [("p50c_think", x), ("base_nothink", y)]:
                profiles.append(dict(budget=budget, **profile(f, name, src)))
            rows.append([budget, SOURCES.get(src, "All"), pct(x.correct.sum(), len(x)), pct(y.correct.sum(), len(y)),
                         f"{100*comp['delta_acc']:+.2f}", f"{100*comp['paired_se']:.2f}",
                         interval(comp["normal_lo"], comp["normal_hi"]), interval(comp["bootstrap_lo"], comp["bootstrap_hi"]),
                         f"{comp['wins']}/{comp['losses']}/{comp['tied']}", pct(y.cut.sum(), len(y))])
    wide.to_csv(out / "per_problem.csv")
    pd.DataFrame(profiles).to_csv(out / "profile.csv", index=False)
    pd.DataFrame(contrasts).to_csv(out / "paired.csv", index=False)
    hashes = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in {"problems": PROBLEMS, **paths}.items()}
    (out / "input_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    lines = ["# Token-budget-matched Think and NoThink on math", "",
             "Each row pairs the edited model in Think mode with the unedited model in NoThink mode "
             "at the same output-token cap (32,768 or 8,192). One seed-0 generation per fixed problem is scored with math-verify.",
             ""]
    lines += display_table(["Cap", "Source", "p50c Think", "Base NoThink", "Difference (pp)", "Paired SE",
                            "Normal 95% CI", "Bootstrap 95% CI", "Wins/losses/ties", "NoThink cutoffs"], rows)
    lines += ["", "The primary contrast is 32k. The 8k contrast is the reverse check. "
              "The p50c Think 32k and base NoThink 8k records come from Item 3. Base NoThink 32k and p50c Think 8k "
              "are fresh RTX 4090 runs. The comparison controls the maximum generation allowance. The conditions "
              "differ in weights, thinking mode and mode-specific sampling. Realized token use can also differ.",
              "", "SE uses the sample standard deviation of per-problem differences divided by √n. "
              "Normal intervals use 1.96 SE. Percentile intervals use 20,000 paired bootstrap draws, stratified by source, seed 0. "
              "Cutoffs count all length-limited outputs, including any the grader marks correct.",
              "", "[Per-problem outcomes](per_problem.csv) · [Accuracy, token use and cutoff categories](profile.csv) · "
              "[Paired contrasts](paired.csv) · [Input hashes](input_hashes.json)", ""]
    (out / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
