"""Reconstruct the ideal hand_a6 readout, center it on practice train/prod, and audit the hook."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "lm_understand-logs/exp8_math/code"), str(ROOT / "colab"), str(HERE.parent)]
import st_numpy as st
import wsp_colab as wsp
from steering_plugin import install_centered


def main():
    cache = ROOT / "results/item4"
    meta = json.loads((cache / "contexts_index.json").read_text())
    kinds = np.array([r["kind"] for r in meta])
    train = np.array([r["split"] == "train" for r in meta])
    weights = next((ROOT / "models/Qwen3.5-0.8B").glob("*.safetensors"))
    manifest = json.loads((ROOT / "lm_understand-logs/exp8_math/runs/p50c/edit/manifest.json").read_text())
    tensors = st.load(weights, {t["name"] for t in manifest["tensors"]})
    arrays, summary = {}, {}
    with np.load(cache / "acts.npz") as acts, np.load(cache / "hand_directions.npz") as dirs:
        for t in manifest["tensors"]:
            layer = int(t["name"].split(".")[3])
            dtype, bits = tensors[t["name"]]
            assert dtype == "BF16" and hashlib.sha256(bits.tobytes()).hexdigest() == t["base_sha256"]
            W = st.bf16_to_f32(bits).astype(float)
            u = dirs[f"U{layer}"]
            a = acts[f"N{layer}"]
            assert a.shape == (len(meta), W.shape[1])
            edited, cols = wsp.top_k_edit(W, u, a[train & (kinds == "rep")].mean(0), k=64, alpha=6)
            q = 6 * (u @ W[:, cols])
            g = a[:, cols] @ q
            center = g[train & (kinds == "prod")].mean()
            s = center - g
            # Verify against the original dense rank-one weight edit on each cached window.
            np.testing.assert_allclose(s[:, None] * u, a[:, cols] @ (edited[:, cols] - W[:, cols]).T + center*u,
                                       atol=1e-10)
            arrays.update({f"u{layer}": u.astype("f"), f"cols{layer}": cols,
                           f"q{layer}": q.astype("f"), f"center{layer}": np.float32(center)})
            summary[layer] = {"g_prod": center, "columns": cols.tolist(), "windows": {}}
            for label, mask in [("train", train), ("held", ~train)]:
                for kind in ("prod", "rep", "fin"):
                    v = s[mask & (kinds == kind)]
                    summary[layer]["windows"][f"{label}/{kind}"] = {"n": len(v), "mean_s": v.mean()}
            # Execute the production hook on cached windows and compare its output with the dense reference.
            class ProjectionStub(torch.nn.Module):
                def forward(self, inputs, zeros):
                    return zeros, None

            probe = ProjectionStub()
            install_centered(probe, arrays, layer, "cpu")
            reference = (s[:, None] * u).astype("f")
            x = torch.from_numpy(a.astype("f"))
            zeros = torch.zeros(len(x), len(u))
            for idx in (slice(None), slice(0, 1)):
                y, aux = probe(x[idx], zeros[idx])
                np.testing.assert_allclose(y.numpy(), reference[idx], rtol=2e-5, atol=1e-6)
                assert aux is None
            assert abs(s[train & (kinds == "prod")].mean()) < 1e-12
    with weights.open("rb") as f:
        arrays["base_sha256"] = np.array(hashlib.file_digest(f, "sha256").hexdigest())
    np.savez(HERE / "centered.npz", **arrays)
    (HERE / "calibration.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
