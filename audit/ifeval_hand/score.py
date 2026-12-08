"""Score IFEval with Google's strict checks and the release's thinking-answer extraction."""
import argparse
import gzip
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from instruction_following_eval import instructions_registry
from langdetect import DetectorFactory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "lm_understand-logs/exp8_math"
sys.path.insert(0, str(ROOT / "colab"))
import wsp_colab as wsp


def strict(row, text):
    # This is the IFEval branch of exp8_math/code/evaluate.py:grade_other.
    resp = text.split("</think>")[-1].strip() if "</think>" in text else ""
    follow = []
    for iid, kw in zip(row["instruction_id_list"], row["kwargs"], strict=True):
        ins = instructions_registry.INSTRUCTION_DICT[iid](iid)
        ins.build_description(**{k: v for k, v in (kw or {}).items() if v is not None})
        args = ins.get_instruction_args()
        if args and "prompt" in args:
            ins.build_description(prompt=row["prompt"])
        follow.append(bool(resp) and bool(ins.check_following(resp)))
    return int(all(follow)), sum(follow), len(follow)


def read_refs(items):
    refs, calibration = [], []
    for model in ("unedited", "p50c"):
        for i in range(5):
            part = EXP / f"eval/{model}/parts/ifeval_s{i}of5"
            scores = {r["id"]: r["correct"] for r in json.loads((part / "ifeval_per_problem.json").read_text())}
            for ident, grades in scores.items():
                for j, g in enumerate(grades):
                    refs.append(dict(model=model, id=ident, sample=j, correct=g))
            with gzip.open(part / "ifeval_first_samples.jsonl.gz", "rt") as f:
                for r in map(json.loads, f):
                    g, _, _ = strict(items[r["id"]], r["text"])
                    stats = wsp.loop_stats(r["text"])
                    calibration.append(dict(model=model, id=r["id"], published=scores[r["id"]][0], recomputed=g,
                                            closed_think="</think>" in r["text"], dup_tail=stats["dup_tail"],
                                            whitespace=stats["ws_tail"]))
    c = pd.DataFrame(calibration)
    c.to_csv(HERE / "grader_check.csv", index=False)
    assert len(c) == 200 and not c.duplicated(["model", "id"]).any()
    print(c.assign(agree=c.published == c.recomputed).groupby("model").agree.agg(["sum", "count"]).to_string())
    return pd.DataFrame(refs).pivot(index=["id", "sample"], columns="model", values="correct")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibrate-only", action="store_true")
    args = parser.parse_args()
    # Stabilize the official language checker across repeated local rescoring.
    DetectorFactory.seed = 0
    random.seed(0)
    rows = list(map(json.loads, (HERE / "input_data.jsonl").read_text().splitlines()))
    items = {"ifeval_" + str(r["key"]): r for r in rows}
    refs = read_refs(items)
    if args.calibrate_only:
        return
    out = HERE / "results"
    records = []
    matched = pd.read_csv(HERE / "grader_check.csv")
    keys = set(matched.loc[matched.model.eq("unedited"), "id"])
    assert keys == set(matched.loc[matched.model.eq("p50c"), "id"]) and len(keys) == 100
    tails = [matched[["model", "id", "closed_think", "dup_tail", "whitespace"]]]
    sample_tails = []
    for i in range(5):
        with gzip.open(out / f"shard_{i}.jsonl.gz", "rt") as f:
            for r in map(json.loads, f):
                g, ok, total = strict(items[r["id"]], r["text"])
                cut = r["finish"] == "length"
                kind = "finished"
                if cut:
                    st = wsp.loop_stats(r["text"])
                    kind = "cut: whitespace" if st["ws_tail"] else ("cut: loop" if st["dup_tail"] >= .8 else "cut: no loop")
                if r["sample"] == 0 and r["id"] in keys:
                    st = st if cut else wsp.loop_stats(r["text"])
                    sample_tails.append(dict(model="hand_a6", id=r["id"], closed_think="</think>" in r["text"],
                                             dup_tail=st["dup_tail"], whitespace=st["ws_tail"]))
                records.append(dict(id=r["id"], sample=r["sample"], correct=g, instructions_ok=ok, instructions=total,
                                    n_tokens=r["n_tokens"], cut=cut, kind=kind, closed_think="</think>" in r["text"]))
    df = pd.DataFrame(records).set_index(["id", "sample"], verify_integrity=True).sort_index()
    assert len(df) == 1082 and df.index.equals(refs.sort_index().index) and df.index.get_level_values("id").nunique() == 541
    joined = df.join(refs).reset_index()
    joined.to_csv(out / "per_sample.csv", index=False)
    tails.append(pd.DataFrame(sample_tails))
    tail_table = pd.concat(tails, ignore_index=True)
    assert len(tail_table) == 300 and not tail_table.duplicated(["model", "id"]).any()
    tail_table["repetitive_tail"] = tail_table.dup_tail.ge(.8) & ~tail_table.whitespace
    tail_table.to_csv(out / "matched_tails.csv", index=False)
    means = joined.groupby("id")[["correct", "unedited", "p50c"]].mean()
    means.to_csv(out / "per_prompt.csv")
    summary = dict(prompts=len(means), samples=len(df), correct=int(df.correct.sum()), accuracy=df.correct.mean(),
                   cut=int(df.cut.sum()), cut_rate=df.cut.mean(), mean_tokens=df.n_tokens.mean(),
                   finished=int((~df.cut).sum()), acc_if_finished=df.loc[~df.cut, "correct"].mean(),
                   instruction_accuracy=df.instructions_ok.sum()/df.instructions.sum(), kinds=df.kind.value_counts().to_dict())
    pair = {}
    for model in ("unedited", "p50c"):
        d = (means.correct - means[model]).to_numpy()
        rng = np.random.default_rng(0)
        draws = np.concatenate([rng.choice(d, size=(1000, len(d))).mean(axis=1) for _ in range(20)])
        se = d.std(ddof=1) / np.sqrt(len(d))
        pair[model] = dict(reference=means[model].mean(), delta=d.mean(), se=se,
                           normal_ci95=(d.mean() + np.array([-1.96, 1.96]) * se).tolist(),
                           bootstrap_ci95=np.quantile(draws, [.025,.975]).tolist(), prompts_improved=int((d>0).sum()),
                           prompts_worse=int((d<0).sum()), prompts_tied=int((d==0).sum()),
                           sample_wins=int((joined.correct > joined[model]).sum()),
                           sample_losses=int((joined.correct < joined[model]).sum()))
    tail_counts = tail_table.groupby("model")[["repetitive_tail", "whitespace", "closed_think"]].sum()
    base_wrong = joined[joined.unedited.eq(0)]
    new, old = base_wrong.correct.eq(1), base_wrong.p50c.eq(1)
    overlap = dict(both=int((new & old).sum()), hand_only=int((new & ~old).sum()),
                   p50c_only=int((~new & old).sum()), neither=int((~new & ~old).sum()), union=int((new | old).sum()))
    result = dict(hand_a6=summary, paired=pair, rescue_overlap_vs_p50c=overlap,
                  matched_first_100=tail_counts.to_dict(orient="index"))
    (out / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
