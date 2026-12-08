"""Draw the README overview: how each condition's 400 answers end (correct, wrong, cut in a loop, cut otherwise)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
A = REPO / "audit"
CONDITIONS = [  # (label, group, scored file)
    ("Base", "Baselines", REPO / "results/item3/base__think35.scored.csv"),
    ("Base, thinking off (32k)", "Baselines", A / "math_budget/results/base__nothink35_32k.scored.csv"),
    ("Astra p50c (LLM-written edit)", "Baselines", REPO / "results/item3/p50c__think35.scored.csv"),
    ("DM-Edit L15/19", "Release: bias vs. state", REPO / "results/item4/hand_a6__think35.scored.csv"),
    ("DM-Edit, zero-bias", "Release: bias vs. state", A / "item5c/results/centered/centered_hand_a6__think35.scored.csv"),
    ("Const-Steer 0.5×", "Release: bias vs. state", A / "item5c/results/dose_0.5/constant__think35.scored.csv"),
    ("Const-Steer 0.75×", "Release: bias vs. state", A / "item5c/results/dose_0.75/constant__think35.scored.csv"),
    ("Const-Steer 1×", "Release: bias vs. state", A / "item5c/results/revised/constant__think35.scored.csv"),
    ("DM-Edit L14/18, magnitude", "Selection", A / "item5a/results/linear_hand_a6__think35.scored.csv"),
    ("DM-Edit L14/18, signed", "Selection", A / "item5a/results/signed/signed__think35.scored.csv"),
    ("Random direction", "Controls", REPO / "results/item4/random_a6__think35.scored.csv"),
    ("Practice-proxy selected", "Controls", A / "practice_grid/results/winner__think35.scored.csv"),
]
PARTS = ["Correct", "Wrong (finished)", "Cut: verbatim loop", "Cut: no loop"]
THEMES = {
    "light": dict(surface="#ffffff", text="#191919", muted="#666666", grid="#e6e6e6",
                  colors=["#257de0", "#f47230", "#00b894", "#f2a600"]),
    "dark": dict(surface="#191919", text="#efefef", muted="#9c9c9c", grid="#333333",
                 colors=["#338ced", "#e76624", "#00a888", "#d28e05"]),
}


def shares(path):
    df = pd.read_csv(path)
    assert len(df) == 400, path
    finished = df.kind.eq("finished")
    counts = [df.correct.sum(), (finished & df.correct.eq(0)).sum(), df.kind.eq("cut: loop").sum(),
              df.kind.isin(["cut: no loop", "cut: whitespace"]).sum()]
    # correct answers can also be cut; count them as correct and remove them from the cut bins
    cut_correct_loop = (df.kind.eq("cut: loop") & df.correct.eq(1)).sum()
    cut_correct_other = (df.kind.isin(["cut: no loop", "cut: whitespace"]) & df.correct.eq(1)).sum()
    counts[2] -= cut_correct_loop
    counts[3] -= cut_correct_other
    assert sum(counts) == 400, (path, counts)
    return [100 * c / 400 for c in counts]


def draw(theme, out):
    t = THEMES[theme]
    data = [(label, group, shares(path)) for label, group, path in CONDITIONS]
    fig, ax = plt.subplots(figsize=(9, 6.2), dpi=200)
    fig.patch.set_facecolor(t["surface"])
    ax.set_facecolor(t["surface"])
    y, ticks, labels, prev = 0, [], [], None
    for label, group, parts in data:
        if group != prev:
            y += 0.6 if prev else 0
            ax.text(-1, y - 0.62, group.upper(), ha="right", va="center", fontsize=7.5, color=t["muted"],
                    fontweight="bold")
            prev = group
        left = 0
        for value, color in zip(parts, t["colors"]):
            ax.barh(y, value, left=left, height=0.62, color=color, edgecolor=t["surface"], linewidth=1.2)
            left += value
        ax.text(102, y, f"{parts[0]:.1f}%", ha="left", va="center", fontsize=8.5, color=t["text"],
                fontweight="bold", clip_on=False)
        ticks.append(y)
        labels.append(label)
        y += 1
    ax.set_yticks(ticks, labels, fontsize=8.5, color=t["text"])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.text(102, -0.75, "Accuracy", ha="left", va="center", fontsize=7.5, color=t["muted"], fontweight="bold")
    ax.set_xticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)], fontsize=8, color=t["muted"])
    ax.xaxis.grid(True, color=t["grid"], linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in t["colors"]]
    ax.legend(handles, PARTS, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.01), frameon=False, fontsize=8.5,
              labelcolor=t["text"], handlelength=1.2, columnspacing=1.4)
    ax.set_title("How 400 math answers end (Qwen3.5-0.8B, 32k-token cap, thinking on unless noted)", loc="left", fontsize=10.5,
                 color=t["text"], pad=26)
    fig.tight_layout()
    fig.savefig(out, facecolor=t["surface"])
    plt.close(fig)


if __name__ == "__main__":
    docs = REPO / "docs"
    docs.mkdir(exist_ok=True)
    for theme in THEMES:
        draw(theme, docs / f"overview_{theme}.png")
    for label, _, path in CONDITIONS:
        print(f"{label:32s} " + " ".join(f"{v:5.1f}" for v in shares(path)))
