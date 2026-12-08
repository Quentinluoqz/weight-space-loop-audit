"""Reconstruct the Item 4 hand edit and check the official IFEval prompt manifest."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "lm_understand-logs/exp8_math"
CACHE = ROOT / "results/item4"
sys.path.insert(0, str(ROOT / "colab"))
sys.path.insert(0, str(EXP / "code"))
import wsp_colab as wsp
import st_numpy as st


def main():
    rows = list(map(json.loads, (HERE / "input_data.jsonl").read_text().splitlines()))
    ids = ["ifeval_" + str(r["key"]) for r in rows]
    assert len(set(ids)) == len(ids) == 541
    for label in ("unedited", "p50c"):
        for i in range(5):
            f = EXP / f"eval/{label}/parts/ifeval_s{i}of5/ifeval_per_problem.json"
            assert [r["id"] for r in json.loads(f.read_text())] == ids[i::5]
    model = next((ROOT / "models/Qwen3.5-0.8B").glob("*.safetensors"))
    layers = (15, 19)
    names = {l: f"{wsp.P}layers.{l}.mlp.down_proj.weight" for l in layers}
    weights = st.load(model, set(names.values()))
    meta = pd.read_json(CACHE / "contexts_index.json")
    rep = (meta.kind.eq("rep") & meta.split.eq("train")).to_numpy()
    patch, hashes = {}, {}
    with np.load(CACHE / "hand_directions.npz") as dirs, np.load(CACHE / "acts.npz") as acts:
        for l in layers:
            dtype, bits = weights[names[l]]
            assert dtype == "BF16" and rep.sum() == 289
            w0 = st.bf16_to_f32(bits).astype(float)
            edited, cols = wsp.top_k_edit(w0, dirs[f"U{l}"], acts[f"N{l}"][rep].mean(0), k=64, alpha=6)
            new_bits = st.bf16_bits(edited)
            assert np.array_equal(np.flatnonzero((bits != new_bits).any(axis=0)), np.sort(cols))
            patch[f"bits{l}"] = new_bits[:, cols]
            patch[f"cols{l}"] = cols
            hashes[names[l]] = [hashlib.sha256(m.tobytes()).hexdigest() for m in (bits, new_bits)]
    np.savez_compressed(HERE / "patch.npz", **patch)
    (HERE / "hashes.json").write_text(json.dumps(hashes, indent=2))


if __name__ == "__main__":
    main()
