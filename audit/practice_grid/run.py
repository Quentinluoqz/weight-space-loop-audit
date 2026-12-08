"""Fit the manual edit on practice-train, rank 90 edits on practice-held, evaluate one winner."""
import argparse
import gc
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
INPUTS = HERE.parent / "item5a"
sys.path.insert(0, str(INPUTS))
import wsp_colab as wsp
from run_5a import reconstruct

LAYERS = (7, 11, 15, 19, 23)
COUNTS = (32, 64, 128)
STRENGTHS = (3, 6, 9)
BASE = INPUTS / "models/Qwen3.5-0.8B"


def save_npz(path, **arrays):
    tmp = path.with_suffix(".partial.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def edited_columns(w, u, act, k, alpha):
    # Keep only the k replacement columns in memory for each of the 45 layer edits.
    full, cols = wsp.top_k_edit(w, u, act, k, alpha)
    return cols, np.ascontiguousarray(full[:, cols])


@torch.inference_mode()
def continuation_logp(model, contexts):
    values = []
    for c in contexts:
        continuation = c["cont_ids"]
        ids = torch.tensor([c["ids"] + continuation], device="cuda")
        # Identical next-token positions to wsp.logprob_test, with only 65 LM-head outputs.
        logits = model(ids, logits_to_keep=len(continuation)+1).logits[0, :-1]
        assert logits.shape[0] == len(continuation)
        targets = ids[0, -len(continuation):, None]
        values.append(logits.float().log_softmax(-1).gather(1, targets).mean().item())
    return np.array(values)


def search():
    model, tok = wsp.load_hf(str(BASE))
    model.eval()
    types = model.config.text_config.layer_types if hasattr(model.config, "text_config") else model.config.layer_types
    assert all(types[l] == "full_attention" for l in LAYERS)
    contexts = reconstruct(tok)
    train = [c for c in contexts if c["split"] == "train" and c["kind"] in ("rep", "prod")]
    held = [c for c in contexts if c["split"] == "held" and c["kind"] in ("rep", "fin")]
    assert {c["id"] for c in train}.isdisjoint(c["id"] for c in held)
    kinds = np.array([c["kind"] for c in train])
    groups = np.array([c["kind"] for c in held])
    assert (kinds == "rep").sum() == 289 and [(groups == k).sum() for k in ("rep", "fin")] == [71, 8]
    manifest = [dict(id=c["id"], gid=c["gid"], kind=c["kind"], split=c["split"],
                     ids_sha256=hashlib.sha256(np.asarray(c["ids"]+c["cont_ids"], dtype="<i4").tobytes()).hexdigest(),
                     continuation_len=len(c["cont_ids"])) for c in train+held]
    assert all(r["continuation_len"] == 64 for r in manifest)
    fp = HERE / "practice_inputs.json"
    if fp.exists():
        assert json.loads(fp.read_text()) == manifest
    fp.write_text(json.dumps(manifest, indent=1) + "\n")
    fit = HERE / "fit.npz"
    if not fit.exists():
        # HF's last hidden_states entry can include final RMSNorm. For L23 use the
        # actual block output so all five directions occupy the pre-normalization residual stream.
        last_block = []
        def capture_last(_module, _args, output):
            residual = output[0] if isinstance(output, tuple) else output
            last_block.append(residual[0, -32:].float().mean(0).detach().cpu().numpy())
        hook = model.get_submodule("model.layers.23").register_forward_hook(capture_last)
        try:
            h, n = wsp.collect_acts(model, train, layers=LAYERS[:-1], neuron_layers=LAYERS, K=32)
        finally:
            hook.remove()
        h[23] = np.stack(last_block)
        assert h[23].shape == (len(train), 1024)
        fitted = {}
        for l in LAYERS:
            fitted[f"u{l}"] = wsp.diff_direction(h[l], kinds, "rep", "prod")
            fitted[f"a{l}"] = n[l][kinds == "rep"].mean(0)
        save_npz(fit, **fitted)
    weights = {l: model.get_submodule(f"model.layers.{l}.mlp.down_proj").weight for l in LAYERS}
    edits = {}
    with np.load(fit) as fitted:
        for l, w in weights.items():
            w0 = w.detach().double().cpu().numpy()
            for k, alpha in itertools.product(COUNTS, STRENGTHS):
                cols, data = edited_columns(w0, fitted[f"u{l}"], fitted[f"a{l}"], k, alpha)
                idx = torch.tensor(cols, device=w.device)
                replacement = torch.as_tensor(data.astype(np.float32), device=w.device, dtype=w.dtype)
                edits[l, k, alpha] = (idx, replacement, w.detach().index_select(1, idx))
    scores = HERE / "validation"
    scores.mkdir(exist_ok=True)
    baseline = scores / "base.npz"
    probes = [held[np.flatnonzero(groups == g)[0]] for g in ("rep", "fin")]
    reference = wsp.logprob_test(model, probes)
    suffix = continuation_logp(model, probes)
    tolerance = 0.0001  # nats per token
    use_suffix = bool(np.max(np.abs(reference - suffix)) <= tolerance)
    score = continuation_logp if use_suffix else wsp.logprob_test
    (HERE / "proxy_check.json").write_text(json.dumps(dict(reference=reference.tolist(), suffix=suffix.tolist(),
        tolerance=tolerance, used_suffix=use_suffix), indent=2) + "\n")
    if not baseline.exists():
        save_npz(baseline, logp=score(model, held))
    with np.load(baseline) as z:
        base_lp = z["logp"]
    rows = []
    for (a, b), k, alpha in itertools.product(itertools.combinations(LAYERS, 2), COUNTS, STRENGTHS):
        trial = scores / f"L{a}_L{b}_k{k}_a{alpha}.npz"
        if not trial.exists():
            try:
                with torch.no_grad():
                    for l in (a, b):
                        idx, new, _old = edits[l, k, alpha]
                        weights[l].index_copy_(1, idx, new)
                lp = score(model, held)
            finally:
                with torch.no_grad():
                    for l in (a, b):
                        idx, _new, old = edits[l, k, alpha]
                        weights[l].index_copy_(1, idx, old)
            save_npz(trial, logp=lp)
        with np.load(trial) as z:
            delta = z["logp"] - base_lp
        assert delta.shape == (79,) and np.isfinite(delta).all()
        rep, fin = [float(delta[groups == g].mean()) for g in ("rep", "fin")]
        rows.append(dict(layer1=a, layer2=b, k=k, alpha=alpha, dlogp_rep=rep, dlogp_fin=fin, proxy=rep-fin))
        print(f"{len(rows)}/90 {trial.stem} rep {rep:.6f} fin {fin:.6f} difference {rep-fin:.6f}", flush=True)
    assert len(rows) == 90
    ranking = pd.DataFrame(rows).sort_values(["proxy", "k", "alpha", "layer1", "layer2"])
    ranking.to_csv(HERE / "ranking.csv", index=False)
    winner = ranking.to_dict("records")[0]
    winner["selection_rule"] = "minimize edited-minus-base mean dlogp_rep minus mean dlogp_fin; ties: k, alpha, layer1, layer2"
    winner["ranked_candidates"] = len(rows)
    winner["practice_manifest_sha256"] = hashlib.sha256(fp.read_bytes()).hexdigest()
    winner["ranking_sha256"] = hashlib.sha256((HERE/"ranking.csv").read_bytes()).hexdigest()
    temp = HERE / "winner.partial"
    temp.write_text(json.dumps(winner, indent=2) + "\n")
    temp.replace(HERE / "winner.json")
    print("LOCKED", winner, flush=True)


def evaluate():
    winner = json.loads((HERE / "winner.json").read_text())
    assert winner["ranking_sha256"] == hashlib.sha256((HERE / "ranking.csv").read_bytes()).hexdigest()
    from safetensors.torch import load_file
    weights = load_file(wsp.base_st(str(BASE)))
    changes = {}
    with np.load(HERE / "fit.npz") as fit:
        for l in (winner["layer1"], winner["layer2"]):
            name = f"{wsp.P}layers.{l}.mlp.down_proj.weight"
            changes[name], _ = wsp.top_k_edit(weights[name].double().numpy(), fit[f"u{l}"], fit[f"a{l}"],
                                             winner["k"], winner["alpha"])
    ckpt = wsp.make_ckpt(str(BASE), str(HERE / "winner_checkpoint"), changes)
    tensors = load_file(wsp.base_st(ckpt))
    for name, value in changes.items():
        assert torch.equal(tensors[name], torch.from_numpy(value.astype(np.float32)).to(tensors[name].dtype))
    del tensors, weights, changes
    gc.collect()
    path = str(HERE / "winner__think35.jsonl")
    wsp.generate(ckpt, str(INPUTS / "problems_test.jsonl"), "think35", path)
    scores = wsp.score_file(path, str(INPUTS / "exp8_math"))
    assert len(scores) == 400
    print(scores[["correct", "cut", "n_tokens"]].mean(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("search", "evaluate"))
    if parser.parse_args().step == "search":
        search()
    else:
        evaluate()
