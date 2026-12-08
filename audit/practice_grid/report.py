"""Summarize practice-only selection and its single 400-problem evaluation."""
import hashlib
import json
import sys
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from item5_paired_report import display_table, pct


def main():
    out = HERE / "results"
    winner = json.loads((out / "winner.json").read_text())
    assert hashlib.sha256((out/"ranking.csv").read_bytes()).hexdigest() == winner["ranking_sha256"]
    ranking = pd.read_csv(out / "ranking.csv")
    keys = ["layer1", "layer2", "k", "alpha"]
    expected = {(a,b,k,amp) for (a,b),k,amp in product(combinations((7,11,15,19,23),2), (32,64,128),(3,6,9))}
    assert len(ranking)==90 and set(ranking[keys].itertuples(index=False,name=None)) == expected
    assert list(ranking.loc[0,keys]) == [winner[k] for k in keys]
    contexts = json.loads((out / "practice_inputs.json").read_text())
    assert hashlib.sha256((out/"practice_inputs.json").read_bytes()).hexdigest() == winner["practice_manifest_sha256"]
    held = [c for c in contexts if c["split"]=="held"]
    groups = np.array([c["kind"] for c in held])
    assert [(groups == k).sum() for k in ("rep","fin")] == [71,8]
    with np.load(out / "validation/base.npz") as f:
        base = f["logp"]
    for r in ranking.itertuples():
        with np.load(out / f"validation/L{r.layer1}_L{r.layer2}_k{r.k}_a{r.alpha}.npz") as f:
            d = f["logp"] - base
        x,y = (d[groups == g].mean() for g in ("rep","fin"))
        np.testing.assert_allclose((x,y,x-y),(r.dlogp_rep,r.dlogp_fin,r.proxy),atol=1e-14)
    assert ranking.proxy.is_monotonic_increasing
    old_rank = np.flatnonzero((ranking[keys] == [15,19,64,6]).all(axis=1))[0]+1
    scores = pd.read_csv(out / "paired_report/profile.csv")
    selected = scores.loc[scores.condition == "Practice-selected edit"]
    lines = ["# Practice-only selection and held-out math evaluation", "",
             f"The minimum practice score selected L{winner['layer1']}/L{winner['layer2']}, "
             f"k = {winner['k']}, α = {winner['alpha']}. The original L15/L19, k = 64, α = 6 configuration "
             f"ranked {old_rank} of 90. Only the selected checkpoint was passed to the test evaluator.", "",
             "Training practice contexts determine each layer's direction and column ranking. "
             "On the disjoint practice validation prompts, each context contributes its mean next-token log probability "
             "over the 64-token recorded continuation. Each Δ is edited minus base. Selection minimizes mean Δ for 71 "
             "rep windows minus mean Δ for eight fin windows. The small fin group limits the precision of the ranking.",
             "", "## Best five practice scores", ""]
    lines += display_table(["Layers","k","α","Δlogp rep","Δlogp fin","rep − fin (nat/token)"],
                           [[f"{r.layer1}/{r.layer2}",r.k,r.alpha,f"{r.dlogp_rep:+.6f}",f"{r.dlogp_fin:+.6f}",f"{r.proxy:+.6f}"]
                            for r in ranking.head(5).itertuples()])
    lines += ["", "## Single test evaluation", ""]
    lines += display_table(["Source","Accuracy","Length cuts","Loop cuts","Whitespace cuts","Non-loop cuts","Mean tokens"],
                           [[r.source,pct(r.correct,r.n),pct(r.cut,r.n),pct(r.cut_loop,r.n),pct(r.cut_whitespace,r.n),
                             pct(r.cut_no_loop,r.n),f"{r.mean_tokens:,.1f}"] for r in selected.itertuples()])
    outcomes = pd.read_csv(out / "winner__think35.scored.csv", keep_default_na=False)
    stopped = outcomes[outcomes.cut == 0]
    lines += ["", f"The grader extracted a final answer on {outcomes.pred.ne('').sum()} of 400 responses. "
              f"Of {len(stopped)} responses that stopped before the cap, {stopped.pred.eq('').sum()} had no extractable "
              f"boxed answer. Only {outcomes.closed_think.sum()} responses emitted the closing thinking tag. "
              "The validation winner suppressed the recorded loop continuations but failed to preserve the model's "
              "ability to return a scorable answer under free generation."]
    lines += ["", "Candidates cover every unordered pair from L7, L11, L15, L19 and L23, with k ∈ {32, 64, 128} "
              "and α ∈ {3, 6, 9}. Directions were fitted on post-block residuals, including L23 before the model's final RMSNorm. "
              "Ties in the proxy use ascending k, α and layer indices. Validation scores describe the selection set.",
              "", "[All 90 candidates](ranking.csv) · [Locked winner](winner.json) · [Practice inputs](practice_inputs.json) "
              "· [Test accuracy, paired intervals and regressions](paired_report/report.md)", ""]
    (out / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
