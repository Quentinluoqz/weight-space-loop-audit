"""Run from any directory with Python, NumPy, pandas and Matplotlib."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
CACHE = ROOT / "results/item4"
EXP = ROOT / "lm_understand-logs/exp8_math"
sys.path.insert(0, str(EXP / "code"))
sys.path.insert(0, str(ROOT / "colab"))
import apply_edit
import st_numpy as st
import wsp_colab as wsp


def compute_windows(model):
    meta = pd.read_json(CACHE / "contexts_index.json")
    assert not meta.duplicated(["gid", "kind"]).any()
    assert meta.groupby("gid").id.nunique().max() == meta.groupby("id").split.nunique().max() == 1
    edit_dir = EXP / "runs/p50c/edit"
    manifest = json.loads((edit_dir / "manifest.json").read_text())["tensors"]
    tensors = st.load(model, {t["name"] for t in manifest})
    train = meta.split.eq("train").to_numpy()
    rep = meta.kind.eq("rep").to_numpy()
    records = []
    audit = []
    with np.load(CACHE / "acts.npz") as acts, np.load(CACHE / "hand_directions.npz") as saved, np.load(edit_dir / "edit.npz") as patch:
        for i, t in enumerate(manifest):
            layer = int(t["name"].split(".")[3])
            dtype, bits = tensors[t["name"]]
            edited = apply_edit.rebuild(bits, t, patch, i)
            for raw, key in [(bits, "base_sha256"), (edited, "edited_sha256")]:
                assert hashlib.sha256(raw.tobytes()).hexdigest() == t[key]
            assert dtype == "BF16"
            w0 = st.bf16_to_f32(bits).astype(float)
            pdelta = st.bf16_to_f32(edited) - w0
            cols = np.flatnonzero(pdelta.any(axis=0))
            pu = np.linalg.svd(pdelta[:, cols], full_matrices=False)[0][:, 0]
            h = acts[f"H{layer}"]
            n = acts[f"N{layer}"]
            assert h.shape == (len(meta), 1024) and n.shape == (len(meta), 3584)
            hu = saved[f"U{layer}"]
            np.testing.assert_allclose(hu, wsp.diff_direction(h[train], meta.kind.to_numpy()[train]), atol=1e-6)
            hand, hcols = wsp.top_k_edit(w0, hu, n[train & rep].mean(0))
            hu = hu.astype(float)
            hu /= np.linalg.norm(hu)
            pu *= np.sign(pu @ hu)
            hand_delta = st.bf16_to_f32(st.bf16_bits(hand[:, hcols])) - w0[:, hcols]
            for label, u, delta, selected in [
                ("p50c", pu, pdelta[:, cols], cols),
                ("hand_a6", hu, hand_delta, hcols),
            ]:
                a = n[:, selected].astype(float)
                update = a @ delta.T
                s = update @ u
                np.testing.assert_allclose(s, a @ (u @ delta), atol=1e-12)
                norm = np.linalg.norm(update, axis=1)
                orth = np.linalg.norm(update - s[:, None] * u, axis=1)
                ratio = np.divide(orth, norm, where=norm > 0, out=np.full_like(norm, np.nan))
                records.append(meta.assign(cache_row=meta.index, layer=layer, edit=label,
                                           s=s, update_norm=norm, orth_norm=orth, orth_ratio=ratio))
                audit.append(dict(layer=layer, edit=label, cosine=pu @ hu, overlap=len(set(cols) & set(hcols)),
                                  zero_norm=int((norm == 0).sum()), median=np.nanmedian(ratio),
                                  p95=np.nanquantile(ratio, .95), maximum=np.nanmax(ratio),
                                  pooled_ratio=np.linalg.norm(orth)/np.linalg.norm(norm)))
    return pd.concat(records, ignore_index=True), pd.DataFrame(audit)


def summarize(windows):
    groups = ["edit", "layer", "split"]
    pairs = windows.pivot(index=groups + ["id", "gid"], columns="kind", values="s")
    pairs = pairs.dropna(subset=["prod", "rep"])[["prod", "rep"]].reset_index()
    pairs["difference"] = pairs["rep"] - pairs["prod"]
    rows = []
    for key, g in pairs.groupby(groups):
        # Sample problems, retaining all paired generations of each sampled problem.
        clusters = g.groupby("id").difference.agg(["sum", "count"])
        rng = np.random.default_rng(2026)
        indices = rng.integers(len(clusters), size=(10000, len(clusters)))
        draws = clusters["sum"].to_numpy()[indices].sum(1) / clusters["count"].to_numpy()[indices].sum(1)
        low, high = np.quantile(draws, [.025, .975])
        rows.append(dict(zip(groups, key), pairs=len(g), problems=len(clusters),
                         prod=g["prod"].mean(), rep=g.rep.mean(), delta=g.difference.mean(),
                         ci_low=low, ci_high=high, fraction_negative=(g.difference < 0).mean()))
    return pairs, pd.DataFrame(rows)


def plot(pairs):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True, layout="constrained")
    for ax, (layer, g) in zip(axes, pairs[pairs.split == "held"].groupby("layer")):
        for i, (name, data) in enumerate(g.groupby("edit")):
            values = np.sort(data.difference)
            ax.scatter(i + np.random.default_rng(0).uniform(-.12, .12, len(values)),
                       values, s=12, alpha=.5, color=["#307ba2", "#ac512d"][i])
            ax.plot([i-.2, i+.2], [values.mean()]*2, color="black", linewidth=2)
            ax.set_xticks([0, 1], sorted(g.edit.unique()))
        ax.axhline(0, color="gray", linestyle="--", linewidth=1)
        ax.set_title(f"Layer {layer}")
    axes[0].set_ylabel("Signed coefficient change (rep − prod)")
    fig.suptitle("Held-out paired windows · one dot per generation, bar = mean")
    fig.savefig(OUT / "paired_coefficients.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=next((ROOT / "models/Qwen3.5-0.8B").glob("*.safetensors"), None),
                        help="Base safetensors containing both edited tensors")
    windows, audit = compute_windows(parser.parse_args().model)
    pairs, summary = summarize(windows)
    by_kind = windows.groupby(["edit", "layer", "split", "kind"]).s.agg(["count", "mean", "median", "std"]).reset_index()
    for name, table in [("windows", windows), ("pairs", pairs), ("paired_summary", summary),
                        ("window_summary", by_kind), ("orthogonal_residual", audit)]:
        table.to_csv(OUT / f"{name}.csv", index=False)
    plot(pairs)
