"""Measure the realized 5A update on the same cached windows used in Phase 1."""
import argparse
import io
import hashlib
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "audit/phase1_coefficients"))
from analyze import CACHE, st, summarize, wsp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", choices=("signed", "magnitude"), default="signed")
    signed = parser.parse_args().selection == "signed"
    out = HERE / "results"
    model = next((ROOT / "models/Qwen3.5-0.8B").glob("*.safetensors"))
    layers = (14, 18)
    names = {l: f"{wsp.P}layers.{l}.mlp.down_proj.weight" for l in layers}
    weights = st.load(model, set(names.values()))
    audited = {r["layer"]: r for r in json.loads((out / "checkpoint_audit.json").read_text())["changed"]}
    meta = pd.read_json(CACHE / "contexts_index.json")
    rep = (meta.split.eq("train") & meta.kind.eq("rep")).to_numpy()
    windows = []
    selected = {}
    with tarfile.open(out / "5a-activations.tar.gz", "r:gz") as archive:
        saved = json.load(archive.extractfile("selected_columns.json"))
        raw = io.BytesIO(archive.extractfile("N14_N18.npz").read())
    with np.load(raw) as activations, np.load(CACHE / "hand_directions.npz") as directions:
        for l in layers:
            dtype, bits = weights[names[l]]
            assert dtype == "BF16"
            w0 = st.bf16_to_f32(bits).astype(float)
            n = activations[f"N{l}"]
            u = directions[f"U{l}"]
            assert rep.sum() == 289 and n.shape == (len(meta), w0.shape[1])
            if signed:
                projection = u @ w0
                contribution = n[rep].mean(0) * projection
                cols = np.argsort(-contribution, kind="stable")[:64]
                assert (contribution[cols] > 0).all()
                edited = w0.copy()
                edited[:, cols] -= 6 * np.outer(u, projection[cols])
            else:
                edited, cols = wsp.top_k_edit(w0, u, n[rep].mean(0), k=64, alpha=6)
                assert cols.tolist() == saved[str(l)]
            edited_bits = st.bf16_bits(edited)
            assert hashlib.sha256(bits.tobytes()).hexdigest() == audited[l]["sha256_base"]
            edited_hash = hashlib.sha256(edited_bits.tobytes()).hexdigest()
            if not signed:
                assert edited_hash == audited[l]["sha256_edited"]
            selected[l] = dict(columns=cols.tolist(), sha256_edited=edited_hash)
            delta = st.bf16_to_f32(edited_bits[:, cols]) - w0[:, cols]
            s = n[:, cols].astype(float) @ ((u.astype(float) / np.linalg.norm(u.astype(float))) @ delta)
            windows.append(meta.assign(layer=l, edit="linear_signed_a6" if signed else "linear_hand_a6", s=s))
    all_windows = pd.concat(windows)
    if signed:
        out = out / "signed"
        out.mkdir(exist_ok=True)
        all_windows.to_csv(out / "windows.csv", index=False)
        rep_means = all_windows.query("split == 'train' and kind == 'rep'").groupby("layer").s.mean()
        gate = dict(rule="Each edited layer must have train/rep mean_s <= -0.5", threshold=-0.5,
                    means=rep_means.to_dict(), passed=bool(rep_means.le(-0.5).all()), selected=selected)
        (out / "decision.json").write_text(json.dumps(gate, indent=2) + "\n")
        print(gate["rule"], gate["means"], gate["passed"])
    _, pairs = summarize(all_windows)
    pairs.to_csv(out / "paired_coefficients.csv", index=False)
    original = pd.read_csv(ROOT / "audit/phase1_coefficients/windows.csv")
    combined = pd.concat([all_windows, original.loc[original.edit.eq("hand_a6")]])
    summarized = combined.assign(abs_s=combined.s.abs()).groupby(["edit", "layer", "split", "kind"]).agg(
        windows=("s", "size"), mean_s=("s", "mean"), mean_abs_s=("abs_s", "mean"),
        fraction_negative=("s", lambda s: s.lt(0).mean()))
    summarized.to_csv(out / "coefficient_magnitude.csv")


if __name__ == "__main__":
    main()
