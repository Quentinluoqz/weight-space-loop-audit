"""Build the held-out validation inputs and signed biases from Item 4 and Phase 1."""
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPO = ROOT
sys.path.insert(0, str(REPO / "colab"))
import wsp_colab as wsp

def main():
    cache = REPO / "results/item4"
    directions = np.load(cache / "hand_directions.npz")
    with (ROOT / "audit/phase1_coefficients/window_summary.csv").open() as f:
        calibration = {int(r["layer"]): float(r["mean"]) for r in csv.DictReader(f)
                       if (r["edit"], r["split"], r["kind"]) == ("hand_a6", "train", "rep")}
    assert set(calibration) == {15, 19} and max(calibration.values()) < 0
    np.savez(HERE / "bias.npz", **{str(layer): np.float32(value) * directions[f"U{layer}"]
                                  for layer, value in calibration.items()})
    index = json.loads((ROOT / "results/item4/contexts_index.json").read_text())
    held = {r["gid"] for r in index if r["split"] == "held" and r["kind"] == "rep"}
    problems = {r["id"]: r["problem"] for r in wsp.read_jsonl(cache / "practice_problems.jsonl")}
    candidates = []
    with gzip.open(cache / "generations/practice_base.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            gid = f"{r['id']}#{r['sample']}"
            if gid not in held:
                continue
            text = r["text"]
            stats = wsp.loop_stats(text)
            onset = stats["onset_char"]
            into = min(len(text)-400, onset + max(300, int(18*stats["period"])))
            assert onset >= 1500 and into > onset
            pair = [dict(gid=gid, kind=kind, problem=problems[r["id"]], prefix=text[:end],
                         continuation=text[end:end+500]) for kind, end in [("prod", onset//2), ("rep", into)]]
            candidates.append((into+len(problems[r["id"]]), gid, r["id"], pair))
    chosen, seen = [], set()
    for _, _, pid, pair in sorted(candidates):
        if pid not in seen:
            chosen.extend(pair)
            seen.add(pid)
        if len(chosen) == 12:
            break
    assert len(chosen) == 12
    (HERE / "prefixes.json").write_text(json.dumps(chosen, ensure_ascii=False))
    print("prefixes:",len(chosen),"calibration:", calibration)

if __name__ == "__main__":
    main()
