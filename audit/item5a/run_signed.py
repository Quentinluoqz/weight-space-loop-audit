"""Build the signed L14/L18 edit after the coefficient gate and evaluate it once."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

import wsp_colab as wsp


def main():
    out = Path(__file__).resolve().parent
    inputs = out.parent / "item5a"
    base = inputs / "models/Qwen3.5-0.8B"
    decision = json.loads((out / "decision.json").read_text())
    assert decision["passed"] and set(decision["means"]) == {"14", "18"}
    assert all(v <= -0.5 for v in decision["means"].values())
    weights = load_file(wsp.base_st(str(base)))
    edits = {}
    with np.load(inputs / "hand_directions.npz") as dirs:
        for layer in (14, 18):
            name = f"{wsp.P}layers.{layer}.mlp.down_proj.weight"
            w, u = weights[name].double().numpy(), dirs[f"U{layer}"]
            selection = decision["selected"][str(layer)]
            cols = np.asarray(selection["columns"])
            assert len(set(cols)) == 64
            projected = u @ w
            w[:, cols] -= 6 * np.outer(u, projected[cols])
            edits[name] = w
    ckpt = wsp.make_ckpt(str(base), str(out / "checkpoint"), edits)
    edited = load_file(wsp.base_st(ckpt))
    for name in edits:
        bits = edited[name].view(torch.int16).numpy()
        assert hashlib.sha256(bits.tobytes()).hexdigest() == decision["selected"][name.split(".")[3]]["sha256_edited"]
    path = str(out / "signed__think35.jsonl")
    wsp.generate(ckpt, str(inputs / "problems_test.jsonl"), "think35", path)
    scores = wsp.score_file(path, str(inputs / "exp8_math"))
    assert len(scores) == 400
    print(scores[["correct", "cut", "n_tokens"]].mean(), flush=True)


if __name__ == "__main__":
    main()
