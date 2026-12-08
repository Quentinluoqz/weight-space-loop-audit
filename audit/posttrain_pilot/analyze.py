"""Measure the checkpoint displacement and its projections in the post-trained residual coordinates."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "lm_understand-logs/exp8_math"
CACHE = ROOT / "results/item4"
sys.path.insert(0, str(EXP / "code"))
import apply_edit
import st_numpy as st

REVS = {"pre": "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68", "post": "2fc06364715b967f1860aea9cf38778875588b17"}
PRE_SHA = "c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c"


def floats(a, dtype):
    return st.bf16_to_f32(a) if dtype == "BF16" else np.asarray(a, dtype=np.float32)


def mm(path, offset, info):
    return np.memmap(path, mode="r", dtype=st.DT[info["dtype"]],
                     offset=offset + info["data_offsets"][0], shape=tuple(info["shape"]))


def norm(a):
    return float(np.sqrt(np.sum(np.square(a, dtype=np.float64))))


def projection_metrics(x, y, cols=None):
    """Rowwise cosine; for a subset, shares of squared projection in each full row."""
    xs, ys = x, y
    if cols is not None:
        xs = np.take_along_axis(x, cols, axis=1)
        ys = np.take_along_axis(y, cols, axis=1)
    xx, yy = [np.einsum("ij,ij->i", a, a) for a in (xs, ys)]
    metrics = {"cosine": np.einsum("ij,ij->i", xs, ys) / np.sqrt(xx * yy)}
    if cols is not None:
        metrics["pre_energy"] = xx / np.einsum("ij,ij->i", x, x)
        metrics["post_energy"] = yy / np.einsum("ij,ij->i", y, y)
    return metrics


def top_projection_cols(y):
    return np.argpartition(np.abs(y), -64, axis=1)[:, -64:]


def run_nulls(checkpoints, directions, selection):
    n = 1000
    # Share spherical draws across writers; each draw uses one u for BOTH checkpoints.
    direction_seed, *column_seeds = np.random.SeedSequence(0).spawn(3)
    U = np.random.default_rng(direction_seed).standard_normal((n, 1024))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    draws, ranks = [], []

    def compare(writer, null, distribution, observations):
        frame = pd.DataFrame(distribution).assign(writer=writer, null=null, draw=np.arange(n))
        assert len(frame) == n and np.isfinite(frame[list(distribution)]).all().all()
        draws.append(frame)
        for label, metrics in observations.items():
            for metric, measured in metrics.items():
                v = float(measured.item())
                dist = frame[metric].to_numpy()
                low, median, high = np.quantile(dist, [.025, .5, .975])
                nge = int(np.count_nonzero(dist >= v))
                ranks.append(dict(writer=writer, observed_group=label, null=null, metric=metric,
                                  observed=v, null_q025=low, null_median=median, null_q975=high,
                                  draws=n, percentile=100 * np.mean(dist <= v),
                                  n_ge=nge, upper_tail_plus_one=(1 + nge) / (n + 1)))

    for i, (layer, op) in enumerate([(15, "mlp.down_proj"), (19, "mlp.down_proj"), (15, "self_attn.o_proj")]):
        head = op == "self_attn.o_proj"
        writer = f"L{layer}_" + ("head7" if head else "MLP")
        name = f"model.language_model.layers.{layer}.{op}.weight"
        weights = []
        for path, header, offset in checkpoints:
            info = header[name]
            assert info["dtype"] == "BF16" and info["shape"] == [1024, 2048 if head else 3584]
            bits = mm(path, offset, info)
            if head:
                bits = bits[:, 7 * 256:8 * 256]
            weights.append(floats(bits, info["dtype"]).astype(np.float64))
        a, b = weights
        x, y = U @ a, U @ b
        full = {}
        for k in (directions if head else [layer]):
            u = directions[k][None, :]
            full[f"u{k}_all"] = projection_metrics(u @ a, u @ b)
        compare(writer, "spherical", projection_metrics(x, y), full)
        if head:
            continue
        u = directions[layer][None, :]
        px, py = u @ a, u @ b
        observations = {g: projection_metrics(px, py, cols[None, :]) for g, cols in selection[layer].items()}
        # Also compare like-for-like under literal post |p| selection on the observed u.
        observations["observed_u_top64_abs_post"] = projection_metrics(px, py, top_projection_cols(py))
        rng = np.random.default_rng(column_seeds[i])
        cols = np.stack([rng.choice(a.shape[1], 64, replace=False) for _ in range(n)])
        fixed_x, fixed_y = (np.broadcast_to(z, (n, a.shape[1])) for z in (px, py))
        compare(writer, "fixed_u_random64", projection_metrics(fixed_x, fixed_y, cols), observations)
        compare(writer, "spherical_top64_abs_post", projection_metrics(x, y, top_projection_cols(y)), observations)
    pd.concat(draws, ignore_index=True).to_csv(HERE / "null_draws.csv", index=False)
    pd.DataFrame(ranks).to_csv(HERE / "null_percentiles.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nulls-only", action="store_true", help="Only recompute the 1,000-draw nulls")
    args = parser.parse_args()
    pre, post = [next((ROOT / "models" / name).glob("*.safetensors")) for name in ("Qwen3.5-0.8B-Base", "Qwen3.5-0.8B")]
    sha = {}
    for name, path in [("pre", pre), ("post", post)]:
        with path.open("rb") as f:
            sha[name] = hashlib.file_digest(f, "sha256").hexdigest()
    assert sha["pre"] == PRE_SHA and sha["post"] == "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"
    (ah, aoff), (bh, boff) = [st.read_header(p) for p in (pre, post)]
    keys = sorted(set(ah) - {"__metadata__"})
    assert set(keys) == set(bh) - {"__metadata__"}
    with np.load(CACHE / "hand_directions.npz") as dirs:
        directions = {l: dirs[f"U{l}"].astype(float) for l in (15, 19)}
    directions = {l: u / np.linalg.norm(u) for l, u in directions.items()}
    manifest = json.loads((EXP / "runs/p50c/edit/manifest.json").read_text())["tensors"]
    selection = {}
    with np.load(ROOT / "audit/ifeval_hand/patch.npz") as hand, np.load(EXP / "runs/p50c/edit/edit.npz") as patch:
        for i, t in enumerate(manifest):
            name = t["name"]
            l = int(name.split(".")[3])
            bits = mm(post, boff, bh[name])
            edited = apply_edit.rebuild(bits, t, patch, i)
            assert hashlib.sha256(bits.tobytes()).hexdigest() == t["base_sha256"]
            assert hashlib.sha256(edited.tobytes()).hexdigest() == t["edited_sha256"]
            selection[l] = {"p50c64": np.flatnonzero((bits != edited).any(axis=0)), "hand64": hand[f"cols{l}"]}
            assert all(len(s) == 64 for s in selection[l].values())
    run_nulls([(pre, ah, aoff), (post, bh, boff)], directions, selection)
    if args.nulls_only:
        return
    tensors, projections, columns, fixed = [], [], [], []
    meta = pd.read_json(CACHE / "contexts_index.json")
    with np.load(CACHE / "acts.npz") as acts:
        for name in keys:
            info = ah[name]
            assert all(info[k] == bh[name][k] for k in ("shape", "dtype"))
            raw_a, raw_b = mm(pre, aoff, info), mm(post, boff, bh[name])
            a1, b1 = raw_a.reshape(-1), raw_b.reshape(-1)
            pre2 = delta2 = 0.
            changed = 0
            for i in range(0, len(a1), 2**20):
                ai, bi = a1[i:i + 2**20], b1[i:i + 2**20]
                av = floats(ai, info["dtype"])
                dv = floats(bi, info["dtype"]) - av
                changed += np.count_nonzero(ai != bi)
                pre2 += np.sum(np.square(av, dtype=np.float64))
                delta2 += np.sum(np.square(dv, dtype=np.float64))
            tensors.append(dict(name=name, n=raw_a.size, changed=changed, pre_norm=np.sqrt(pre2), delta_norm=np.sqrt(delta2)))
            m = re.fullmatch(r"model\.language_model\.layers\.(\d+)\.(mlp\.down_proj|self_attn\.o_proj|linear_attn\.out_proj)\.weight", name)
            if not m:
                continue
            l, kind = int(m[1]), m[2]
            a, b = [floats(v, info["dtype"]).astype(float) for v in (raw_a, raw_b)]
            assert a.shape[0] == 1024
            d = b - a
            groups = {"all": slice(None)}
            if l in selection and kind == "mlp.down_proj":
                groups.update(selection[l])
            if l == 15 and kind == "self_attn.o_proj":
                assert a.shape[1] == 8 * 256
                groups.update({f"head{h}": slice(h*256, (h+1)*256) for h in range(8)})
            for ul, u in directions.items():
                x, y = u @ a, u @ b
                z = y - x
                for group, cols in groups.items():
                    nx, ny, nz = [norm(v[cols]) for v in (x, y, z)]
                    nd = norm(d[:, cols])
                    projections.append(dict(layer=l, writer=kind, direction=ul, group=group, ncols=len(x[cols]),
                                            pre_proj_norm=nx, post_proj_norm=ny, delta_proj_norm=nz, delta_frob=nd,
                                            proj_cos=float(x[cols] @ y[cols] / (nx * ny)), post_pre_ratio=ny / nx,
                                            delta_over_isotropic_rms=nz * np.sqrt(len(u)) / nd if nd else np.nan))
                    if ul == l and kind == "mlp.down_proj":
                        dose = acts[f"N{l}"][:, cols].astype(float) @ z[cols]
                        for (split, k), idx in meta.groupby(["split", "kind"]).groups.items():
                            fixed.append(dict(layer=l, group=group, split=split, kind=k, n=len(idx),
                                              mean_delta_write=dose[idx].mean(), mean_abs_delta_write=np.abs(dose[idx]).mean()))
                if l == ul and kind == "mlp.down_proj":
                    for j in range(len(x)):
                        columns.append(dict(layer=l, column=j, pre=x[j], post=y[j], delta=z[j],
                                            hand64=j in selection[l]["hand64"], p50c64=j in selection[l]["p50c64"]))
    for label, rows in [("tensor_norms", tensors), ("projections", projections), ("mlp_columns", columns), ("fixed_activation", fixed)]:
        pd.DataFrame(rows).to_csv(HERE / f"{label}.csv", index=False)
    assert len(projections) >= 96
    (HERE / "sources.json").write_text(json.dumps(dict(revisions=REVS, weights_sha256=sha, tensors=len(keys)), indent=2))


if __name__ == "__main__":
    main()
