"""Compare signed and magnitude-ranked edits at the same two linear-attention blocks."""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from item5_paired_report import PROBLEMS, SOURCES, contrast, display_table, interval, load_scores, pct


def main():
    root = HERE / "results"
    out = root / "signed"
    gate = json.loads((out / "decision.json").read_text())
    keys = pd.read_json(PROBLEMS, lines=True).assign(sample=0).set_index(["id", "sample"], verify_integrity=True)
    unsigned = load_scores(root / "linear_hand_a6__think35.scored.csv", keys)
    signed = load_scores(out / "signed__think35.scored.csv", keys)
    assert gate["passed"]
    groups = []
    for mode, directory in [("Magnitude", root), ("Signed", out)]:
        magnitudes = pd.read_csv(directory / "coefficient_magnitude.csv")
        for layer in (14, 18):
            reps = magnitudes.query("layer == @layer and kind == 'rep'").set_index("split")
            groups.append([mode, layer, f"{reps.loc['train','mean_s']:+.3f}", f"{reps.loc['held','mean_s']:+.3f}"])
    lines = ["# Signed selection at L14 and L18", "",
             "Both edits use 64 columns per layer, α = 6 and the original practice-derived directions. "
             "Signed selection ranks columns by mean rep activation times the signed projection of the output weight. "
             "The signed edit passed the −0.5 train/rep threshold in both layers before generation.", ""]
    lines += display_table(["Selection","Layer","Train/rep mean s","Held/rep mean s"], groups)
    rows = []
    for src in ("all", *SOURCES):
        idx = keys.index if src == "all" else keys.index[keys.source == src]
        a, b = signed.loc[idx], unsigned.loc[idx]
        c = contrast(a, b, "magnitude", src)
        rows.append([SOURCES.get(src, "All"), pct(a.correct.sum(), len(a)), pct(b.correct.sum(), len(b)),
                     f"{100*c['delta_acc']:+.2f}", f"{100*c['paired_se']:.2f}", interval(c["normal_lo"], c["normal_hi"]),
                     interval(c["bootstrap_lo"], c["bootstrap_hi"]), f"{c['wins']}/{c['losses']}/{len(a)-c['wins']-c['losses']}"])
    lines += ["", "## Same-layer paired test", ""]
    lines += display_table(["Source","Signed accuracy","Magnitude accuracy","Difference (pp)","Paired SE","Normal 95% CI",
                            "Bootstrap 95% CI","Wins/losses/ties"], rows)
    lines += ["", "The 400 problems, checkpoint, layer pair, column count, edit strength and Think protocol "
              "are common to both conditions. Switching the ranking alters both column membership and the net signed write. "
              "Cached s measures the direct intervention on original activations. Later activations can change in the edited model.",
              "", "[Gate and columns](decision.json) · [Per-window direct effects](windows.csv) · "
              "[Task-level outcomes and cutoff profiles](paired_report/report.md)", ""]
    (out / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
