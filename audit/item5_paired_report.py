"""Generate one paired think35 report using the locked Item 3/4 reference scores."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
PROBLEMS = RESULTS / "problems_test.jsonl"
REFERENCES = {
    "base": RESULTS / "item3/base__think35.scored.csv",
    "hand_a6": RESULTS / "item4/hand_a6__think35.scored.csv",
    "p50c": RESULTS / "item3/p50c__think35.scored.csv",
}
KINDS = {"finished", "cut: loop", "cut: whitespace", "cut: no loop"}
SOURCES = {"gsm8k": "GSM8K-test", "math500": "MATH-500"}
DRAWS = 20000


def load_scores(path, keys):
    df = pd.read_csv(path).set_index(["id", "sample"], verify_integrity=True)
    if len(df) != 400 or not df.index.sort_values().equals(keys.index.sort_values()):
        raise ValueError(f"{path} does not match the fixed 400 problem/sample keys")
    df = df.loc[keys.index]
    if not df.source.equals(keys.source) or not df.correct.isin([0, 1]).all():
        raise ValueError(f"{path} has inconsistent sources or grades")
    if not df.kind.isin(KINDS).all() or not (df.cut == df.kind.ne("finished")).all():
        raise ValueError(f"{path} has inconsistent finish labels")
    if not (df.n_tokens.between(1, 32768) & df.n_tokens.mod(1).eq(0)).all():
        raise ValueError(f"{path} has invalid lengths")
    return df


def profile(df, condition, source):
    finished = df.loc[df.cut.eq(0)]
    row = dict(condition=condition, source=source, n=len(df), correct=df.correct.sum(),
               accuracy=df.correct.mean(), finished=len(finished), correct_finished=finished.correct.sum(),
               acc_if_finished=finished.correct.mean(), cut=df.cut.sum(), mean_tokens=df.n_tokens.mean())
    for name in ("loop", "whitespace", "no loop"):
        count = df.kind.eq(f"cut: {name}").sum()
        column = "cut_" + name.replace(" ", "_")
        row[column] = count
        row[column + "_rate"] = count / len(df)
    return row


def contrast(df, ref, name, source):
    diff = df.correct - ref.correct
    se = diff.std(ddof=1) / np.sqrt(len(diff))
    # A multinomial over (-1, 0, +1) is the same paired bootstrap for the mean
    # difference as resampling individual problem keys within each source.
    rng = np.random.default_rng(0)
    totals = np.zeros(DRAWS, dtype=int)
    for _, values in diff.groupby(df.source, sort=True):
        counts = np.bincount(values.to_numpy(dtype=int) + 1, minlength=3)
        draws = rng.multinomial(len(values), counts / len(values), size=DRAWS)
        totals += draws[:, 2] - draws[:, 0]
    lo, hi = np.quantile(totals / len(diff), [0.025, 0.975])
    delta = diff.mean()
    return dict(reference=name, source=source, n=len(diff), delta_acc=delta, paired_se=se,
                normal_lo=delta - 1.96 * se, normal_hi=delta + 1.96 * se,
                bootstrap_lo=lo, bootstrap_hi=hi, wins=diff.eq(1).sum(), losses=diff.eq(-1).sum())


def overlap(df, ref, base, name, source):
    base_wrong = base.correct.eq(0)
    new = df.correct.loc[base_wrong].eq(1)
    old = ref.correct.loc[base_wrong].eq(1)
    return dict(reference=name, source=source, base_wrong=len(new), both=(new & old).sum(),
                new_only=(new & ~old).sum(), reference_only=(~new & old).sum(),
                neither=(~new & ~old).sum(), union=(new | old).sum())


def display_table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]]


def pct(count, total):
    return f"{count}/{total} ({100 * count / total:.2f}%)" if total else "0/0 (no samples)"


def interval(low, high):
    return f"[{low * 100:+.2f}, {high * 100:+.2f}]"


def report(out, name, metrics, contrasts, overlaps, wide):
    labels = {"all": "all", **SOURCES}
    lines = [f"# {name} · paired think35 evaluation", "",
             "Fixed set of 400 problems: 200 from GSM8K-test and 200 from MATH-500. One sample per problem, seed 0, "
             "at most 32,768 generated tokens, graded with the project's math-verify scorer.",
             "", "## Accuracy, truncation and generation length", "",
             "Accuracy among finished answers is computed over the problems that actually finished. The three truncation "
             "rates are computed over all problems in the row; truncated answers still count toward overall accuracy "
             "under the original grader.", ""]
    lines += display_table(["Condition", "Source", "Correct / all", "Correct / finished", "Cut: loop", "Cut: whitespace",
                            "Cut: no loop", "Mean tokens"],
                           [[r.condition, labels[r.source], pct(r.correct, r.n), pct(r.correct_finished, r.finished),
                             pct(r.cut_loop, r.n), pct(r.cut_whitespace, r.n), pct(r.cut_no_loop, r.n), f"{r.mean_tokens:,.1f}"]
                            for r in metrics.itertuples()])
    lines += ["", "## Per-problem differences against each reference", "",
              "Differences are new condition minus reference, in percentage points. Wins and losses count problems that "
              "only the new condition or only the reference gets right. Against base, losses are the problems base "
              "solved that the new condition breaks (lost).", ""]
    lines += display_table(["Reference", "Source", "Wins", "Losses", "Δacc (pp)", "Paired SE (pp)", "Normal 95% CI (pp)",
                            "Bootstrap 95% CI (pp)"],
                           [[r.reference, labels[r.source], r.wins, r.losses, f"{100*r.delta_acc:+.2f}", f"{100*r.paired_se:.2f}",
                             interval(r.normal_lo, r.normal_hi), interval(r.bootstrap_lo, r.bootstrap_hi)] for r in contrasts.itertuples()])
    lines += ["", "## Overlap of rescued base errors", "",
              "Each row is restricted to the problems base gets wrong within one source. \"Both\" is the intersection; "
              "the union is both + new only + reference only.", ""]
    lines += display_table(["Reference", "Source", "Base wrong", "Both rescue", "New only", "Reference only", "Neither",
                            "Union"],
                           [[r.reference, labels[r.source], r.base_wrong, r.both, r.new_only, r.reference_only, r.neither, r.union]
                            for r in overlaps.itertuples()])
    lost = wide.index[wide["lost_vs_base"]].get_level_values("id")
    lines += ["", f"Problems base solved that the new condition breaks: {len(lost)}"
              + (" (" + ", ".join(f"`{i}`" for i in lost) + ")" if len(lost) else "") + ".",
              "", "## Statistics and checks", "",
              "Conditions are paired one-to-one on (id, sample=0) from the fixed problem list, with sources checked. "
              "The paired SE follows Items 3/4: the sample standard deviation of per-problem correctness differences "
              "divided by sqrt(n); the normal interval is Δacc ± 1.96 SE. The bootstrap is stratified by source, "
              "with 20,000 resamples with replacement (seed 0), and reports percentile intervals. The intervals reflect "
              "uncertainty from sampling problems; a single generation seed cannot estimate seed-to-seed variation. "
              "Each reference's score file is identified by the input hashes below.", "",
              "The per-problem file keeps each condition's grade, truncation type, token count, paired differences and "
              "rescue category. [Per-problem results](per_problem.csv) · [Input hashes](input_sha256.json)", ""]
    (out / "report.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("scored", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--constant-doses", action="store_true", help="Include existing Item 5C dose controls")
    args = parser.parse_args()
    refs = dict(REFERENCES)
    if args.constant_doses:
        root = Path(__file__).resolve().parent / "item5c/results"
        for dose, folder in (("0.5", "dose_0.5"), ("0.75", "dose_0.75"), ("1", "revised")):
            refs[f"constant_{dose}x"] = root / folder / "constant__think35.scored.csv"
    if args.name in refs:
        raise ValueError("The new condition needs a distinct name")
    keys = pd.read_json(PROBLEMS, lines=True).assign(sample=0).set_index(["id", "sample"], verify_integrity=True)
    assert keys.source.value_counts().to_dict() == {"gsm8k": 200, "math500": 200}
    paths = {args.name: args.scored, **refs}
    scores = {k: load_scores(p, keys) for k, p in paths.items()}
    new, base = scores[args.name], scores["base"]
    wide = keys[["source"]].copy()
    for label, frame in scores.items():
        wide = wide.join(frame[["correct", "kind", "n_tokens"]].add_prefix(label + "_"))
    for ref in refs:
        wide["delta_vs_" + ref] = new.correct - scores[ref].correct
    wide["lost_vs_base"] = wide.delta_vs_base.eq(-1)
    wide["rescued_vs_base"] = wide.delta_vs_base.eq(1)
    for ref in (name for name in refs if name != "base"):
        categories = np.array(["neither", "reference_only", "new_only", "both"])
        wide["rescue_vs_" + ref] = np.where(base.correct.eq(1), "base_correct",
                                              categories[2 * new.correct + scores[ref].correct])
    metrics, comparisons, overlaps = [], [], []
    for source in ("all", *SOURCES):
        idx = keys.index if source == "all" else keys.index[keys.source.eq(source)]
        for label, frame in scores.items():
            metrics.append(profile(frame.loc[idx], label, source))
        for ref in refs:
            comparisons.append(contrast(new.loc[idx], scores[ref].loc[idx], ref, source))
            if ref != "base":
                overlaps.append(overlap(new.loc[idx], scores[ref].loc[idx], base.loc[idx], ref, source))
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    metrics, comparisons, overlaps = map(pd.DataFrame, (metrics, comparisons, overlaps))
    for label, frame in [("profile", metrics), ("paired", comparisons), ("rescue_overlap", overlaps)]:
        frame.to_csv(out / f"{label}.csv", index=False)
    wide.to_csv(out / "per_problem.csv")
    hashes = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in {"problems": PROBLEMS, **paths}.items()}
    (out / "input_sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")
    report(out, args.name, metrics, comparisons, overlaps, wide)


if __name__ == "__main__":
    main()
