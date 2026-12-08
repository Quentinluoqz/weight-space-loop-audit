"""Pair strict IFEval outcomes by prompt across the RTX 4090 runs and the release."""
import argparse
import gzip
import hashlib
import json
import random
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DM = HERE.parent / "ifeval_hand"
EXP = HERE.parents[1] / "lm_understand-logs/exp8_math"
sys.path.insert(0, str(DM))
from score import DetectorFactory, strict
from instruction_following_eval import instructions, instructions_registry, instructions_util


def verify_checker():
    spec = json.loads((DM / "sources.json").read_text())
    paths = [DM / "input_data.jsonl"] + [Path(m.__file__) for m in (instructions, instructions_registry, instructions_util)]
    for path in paths:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == spec["files"][path.name], path
    for name, wanted in spec["python_packages"].items():
        assert version(name) == wanted, name
    import nltk
    archive = Path(nltk.data.find("tokenizers/punkt_tab.zip").zipfile.filename)
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == spec["punkt_tab_archive_sha256"]


def release_scores(items):
    """Reproduce the original checker warm-up and retain its per-sample release labels."""
    random.seed(0)
    DetectorFactory.seed = 0
    ids = list(items)
    data = {}
    for model in ("unedited", "p50c"):
        scores = {}
        for i in range(5):
            part = EXP / f"eval/{model}/parts/ifeval_s{i}of5"
            grades = json.loads((part / "ifeval_per_problem.json").read_text())
            assert [r["id"] for r in grades] == ids[i::5]
            for r in grades:
                assert len(r["correct"]) == 2 and set(r["correct"]) <= {0, 1}
                scores.update({(r["id"], j): g for j, g in enumerate(r["correct"])})
            with gzip.open(part / "ifeval_first_samples.jsonl.gz", "rt") as f:
                for r in map(json.loads, f):
                    strict(items[r["id"]], r["text"])
        data["released_" + ("base" if model == "unedited" else model)] = pd.Series(scores)
    refs = pd.DataFrame(data).rename_axis(["id", "sample"]).sort_index()
    assert len(refs) == 1082 and refs.sum().to_dict() == {"released_base": 227, "released_p50c": 674}
    return refs


def score_run(directory, items, rng_state):
    random.setstate(rng_state)
    DetectorFactory.seed = 0
    ids = list(items)
    records = []
    for i in range(5):
        observed = []
        with gzip.open(directory / f"shard_{i}.jsonl.gz", "rt") as f:
            for r in map(json.loads, f):
                key = (r["id"], r["sample"])
                observed.append(key)
                assert r["finish"] in ("stop", "length") and 0 < r["n_tokens"] <= 32768
                assert r["finish"] != "length" or r["n_tokens"] == 32768
                g, ok, total = strict(items[r["id"]], r["text"])
                records.append((*key, g, ok, total, r["n_tokens"], r["finish"] == "length"))
        expected = [(ident, j) for ident in ids[i::5] for j in (0, 1)]
        assert observed == expected, f"Wrong prompt or sample order in shard {i}"
    return pd.DataFrame(records, columns=["id", "sample", "correct", "instructions_ok", "instructions",
                                          "n_tokens", "cut"]).set_index(["id", "sample"], verify_integrity=True).sort_index()


def paired(first, second):
    d = (first - second).to_numpy()
    assert len(d) == 541
    mean = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(len(d)))
    rng = np.random.default_rng(0)
    boots = np.concatenate([rng.choice(d, size=(1000, len(d))).mean(axis=1) for _ in range(20)])
    return dict(delta_pp=100 * mean, se_pp=100 * se,
                normal95_pp=[100 * (mean - 1.96 * se), 100 * (mean + 1.96 * se)],
                bootstrap95_pp=(100 * np.quantile(boots, [.025, .975])).tolist(),
                improved=int((d > 0).sum()), worse=int((d < 0).sum()), tied=int((d == 0).sum()))


def write_report(folder, summary):
    names = {"dm_edit": "DM-Edit", "p50c": "p50c", "base": "Base",
             "released_p50c": "Released p50c", "released_base": "Released base"}
    lines = ["# IFEval on the RTX 4090", "",
             "Strict prompt-level accuracy counts a response as passing when its final answer satisfies every "
             "instruction. Each condition covers the same 541 prompts with two samples per prompt.", "",
             "| Condition | Strict passes | Strict pass rate | Length cuts | Generated tokens |",
             "|---|---:|---:|---:|---:|"]
    for key, r in summary["rates"].items():
        cuts = f"{r['cut']:,}" if "cut" in r else "—"
        tokens = f"{r['tokens']:,}" if "tokens" in r else "—"
        lines.append(f"| {names[key]} | {r['passed']:,}/{r['samples']:,} | {r['rate_pct']:.2f}% | {cuts} | {tokens} |")
    lines.extend(["", "## Paired differences", "",
                  "Differences, standard errors and confidence limits are in percentage points. "
                  "Improved, worse and tied count prompts according to the first condition's mean of two scores.",
                  "", "| Difference | Δ | SE | Normal 95% CI | Bootstrap 95% CI | Improved | Worse | Tied |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for key, r in summary["paired"].items():
        a, b = key.split("_minus_")
        nlo, nhi = r["normal95_pp"]
        blo, bhi = r["bootstrap95_pp"]
        lines.append(f"| {names[a]} − {names[b]} | {r['delta_pp']:+.2f} | {r['se_pp']:.2f} | "
                     f"[{nlo:+.2f}, {nhi:+.2f}] | [{blo:+.2f}, {bhi:+.2f}] | "
                     f"{r['improved']} | {r['worse']} | {r['tied']} |")
    lines.extend(["", "For each contrast we average within each prompt, take the mean of the 541 paired "
                  "differences and compute their sample standard deviation divided by √541. The normal interval "
                  "uses 1.96 SE. The percentile bootstrap resamples whole prompts 20,000 times with seed 0. "
                  "Both intervals condition on the observed generations.", "",
                  "The local p50c minus released p50c row measures the observed cross-setup shift. A single "
                  "pair of runs cannot isolate hardware variance from sampling, inference software and checker effects. "
                  "The published p50c reference is exactly 674/1,082. The historical checker calibration reproduced "
                  "199 of 200 accessible release labels across base and p50c.", "",
                  "## Reproduction", "",
                  "The local runs share the RTX 4090, vLLM 0.34.0 V1, bf16, text-only inference, release tokenizer "
                  "and chat template, think35, seed 0, temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5, "
                  "32,768 generated-token cap, 34,816 context window and the original five interleaved shards. "
                  "The two edited p50c tensors match the published bf16 SHA-256 hashes. The local grader uses "
                  "the same pinned source and dependencies as DM-Edit and reproduced every archived DM-Edit label.",
                  "", "[Per-prompt scores](per_prompt.csv) · [Per-sample scores](per_sample.csv) · "
                  "[Machine-readable summary](summary.json) · [Checker versions](../../ifeval_hand/sources.json) · "
                  "[p50c tensor hashes](../hashes.json)", ""])
    (folder / "report.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-base", action="store_true")
    parser.add_argument("--check-dm-only", action="store_true")
    args = parser.parse_args()
    verify_checker()
    items = {"ifeval_" + str(r["key"]): r for r in map(json.loads, (DM / "input_data.jsonl").read_text().splitlines())}
    assert len(items) == 541
    refs = release_scores(items)
    rng_state = random.getstate()
    dm = score_run(DM / "results", items, rng_state)
    historic = pd.read_csv(DM / "results/per_sample.csv").set_index(["id", "sample"]).sort_index()
    pd.testing.assert_frame_equal(dm, historic[dm.columns])
    assert dm.correct.sum() == 738
    print("Re-scored 1082 archived DM-Edit samples: all matched.", flush=True)
    if args.check_dm_only:
        return
    folder = HERE / "results"
    runs = {"dm_edit": dm, "p50c": score_run(folder, items, rng_state)}
    if args.with_base:
        runs["base"] = score_run(HERE.parent / "ifeval_base/results", items, rng_state)
    joined = refs.copy()
    rates = {}
    for name, frame in runs.items():
        assert frame.index.equals(refs.index)
        joined = joined.join(frame.add_prefix(f"{name}_"))
        rates[name] = dict(passed=int(frame.correct.sum()), samples=len(frame), rate_pct=100 * frame.correct.mean(),
                           cut=int(frame.cut.sum()), tokens=int(frame.n_tokens.sum()))
    for name in refs:
        rates[name] = dict(passed=int(refs[name].sum()), samples=len(refs), rate_pct=100 * refs[name].mean())
    labels = [f"{k}_correct" for k in runs] + list(refs.columns)
    means = joined[labels].groupby("id").mean().rename(columns={f"{k}_correct": k for k in runs})
    pairs = [("dm_edit", "p50c"), ("p50c", "released_p50c")]
    if args.with_base:
        pairs += [("dm_edit", "base"), ("p50c", "base"), ("base", "released_base")]
    comparisons = {f"{a}_minus_{b}": paired(means[a], means[b]) for a, b in pairs}
    joined.to_csv(folder / "per_sample.csv")
    means.to_csv(folder / "per_prompt.csv")
    summary = dict(prompts=len(means), samples=len(joined), bootstrap_replicates=20000, bootstrap_seed=0,
                   unit="prompt (mean of two strict pass indicators)", rates=rates, paired=comparisons)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_report(folder, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
