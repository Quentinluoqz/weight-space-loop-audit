"""Summarize measured steering doses and plot the appendix figure."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from item5_paired_report import PROBLEMS, REFERENCES, load_scores


def main():
    results = HERE / "results"
    keys = pd.read_json(PROBLEMS, lines=True).assign(sample=0).set_index(["id", "sample"], verify_integrity=True)
    paths = {0.: REFERENCES["base"],
             .5: results / "dose_0.5/constant__think35.scored.csv",
             .75: results / "dose_0.75/constant__think35.scored.csv",
             1.: results / "revised/constant__think35.scored.csv"}
    rows = []
    for scale, p in paths.items():
        s = load_scores(p, keys)
        row = dict(dose=scale, n=len(s), accuracy=s.correct.sum())
        for kind in ("loop", "no loop", "whitespace"):
            row[kind] = s.kind.eq("cut: "+kind).sum()
        assert sum(row[k] for k in ("loop", "no loop", "whitespace")) == s.cut.sum()
        rows.append(row)
    df = pd.DataFrame(rows).set_index("dose")
    for col in ("accuracy", "loop", "no loop", "whitespace"):
        df[col + "_pct"] = df[col] * 100 / df.n
    df.to_csv(results / "dose_curve.csv")
    with plt.rc_context({"font.family":"DejaVu Sans", "font.size":9, "pdf.fonttype":42,
                         "axes.spines.top":False, "axes.spines.right":False}):
        fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.6), layout="constrained")
        for ax, series in ((a, [("accuracy","Accuracy","#0072B2","o")]),
                           (b, [("loop","Loop","#C0392B","o"),("no loop","No loop","#A35B00","s"),
                                ("whitespace","Whitespace","#8B5192","^")])):
            for key, label, color, marker in series:
                ax.plot(df.index, df[key+"_pct"], marker=marker, markersize=5, linewidth=1.6, color=color, label=label)
            ax.set_xlabel("Multiplier of calibrated dose")
            ax.set_xticks(df.index, ["0", "0.5", "0.75", "1"])
            ax.set_xlim(-.055, 1.055)
            ax.set_ylim(-3, 100)
            ax.set_yticks(range(0,101,20))
            ax.grid(axis="y", alpha=.2)
        a.set_ylabel("Accuracy (%)")
        b.set_ylabel("Cutoffs (% of problems)")
        b.legend(frameon=False, loc="upper right", fontsize=8)
        fig.savefig(HERE / "results/fig_const_dose.pdf", bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
