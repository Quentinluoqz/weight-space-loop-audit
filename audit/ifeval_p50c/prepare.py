"""Rebuild the two published p50c tensors and pack their edited bf16 columns."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "lm_understand-logs/exp8_math"
sys.path.insert(0, str(EXP / "code"))
import apply_edit
import st_numpy


def main():
    edit = EXP / "runs/p50c/edit"
    manifest = json.loads((edit / "manifest.json").read_text())["tensors"]
    names = {t["name"] for t in manifest}
    assert names == {f"model.language_model.layers.{i}.mlp.down_proj.weight" for i in (15, 19)}
    weights = st_numpy.load(next((ROOT / "models/Qwen3.5-0.8B").glob("*.safetensors")), names)
    hashes, patch = {}, {}
    with np.load(edit / "edit.npz") as archive:
        for i, t in enumerate(manifest):
            name = t["name"]
            layer = name.split(".")[3]
            dtype, base = weights[name]
            assert dtype == "BF16" and list(base.shape) == t["shape"]
            edited = apply_edit.rebuild(base, t, archive, i)
            hashes[name] = [hashlib.sha256(a.tobytes()).hexdigest() for a in (base, edited)]
            assert hashes[name] == [t["base_sha256"], t["edited_sha256"]]
            changed = base != edited
            cols = np.flatnonzero(changed.any(axis=0))
            assert len(cols) == t["changed_columns"] == 64 and changed.sum() == t["changed_entries"]
            patch[f"bits{layer}"], patch[f"cols{layer}"] = edited[:, cols], cols
    np.savez_compressed(HERE / "patch.npz", **patch)
    (HERE / "hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    print("Both p50c tensors matched the released checkpoint hashes.")


if __name__ == "__main__":
    main()
