"""Reproduce Item 4 on the neighboring linear-attention blocks, using its fixed inputs."""
import gc
import gzip
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import wsp_colab as W

HERE = Path(__file__).resolve().parent
LAYERS = (14, 18)
BASE = HERE / "models/Qwen3.5-0.8B"
CKPT = HERE / "hand_L14_L18_a6"
ACTS = HERE / "N14_N18.npz"
GENERATIONS = HERE / "linear_hand_a6__think35.jsonl"


def reconstruct(tokenizer):
    archive = HERE / "practice_base.jsonl.gz"
    raw = HERE / "practice_base.jsonl"
    with gzip.open(archive, "rb") as src, raw.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    records = []
    for r in W.read_jsonl(raw):
        stats = W.loop_stats(r["text"])
        kind = "finished"
        if r["finish"] == "length":
            kind = "cut: whitespace" if stats["ws_tail"] else ("cut: loop" if stats["dup_tail"] >= 0.8 else "cut: no loop")
        records.append(dict(id=r["id"], sample=r["sample"], kind=kind, closed_think="</think>" in r["text"], **stats))
    contexts = W.build_contexts(str(raw), pd.DataFrame(records))
    problems = W.read_jsonl(HERE / "practice_problems.jsonl")
    contexts = W.tokenize_contexts(contexts, tokenizer, problems, max_ctx_tokens=8000)
    original = json.loads((HERE / "contexts_index.json").read_text())
    assert len(original) == len(contexts) == 769
    for context, row in zip(contexts, original, strict=True):
        assert all(context[k] == row[k] for k in ("kind","gid","id"))
        context["split"] = row["split"]
    return contexts


def build_edit():
    model, tokenizer = W.load_hf(str(BASE))
    types = model.config.text_config.layer_types if hasattr(model.config, "text_config") else model.config.layer_types
    assert all(types[l] == "linear_attention" for l in LAYERS), types
    contexts = reconstruct(tokenizer)
    select = np.array([c["kind"] == "rep" and c["split"] == "train" for c in contexts])
    assert select.sum() == 289
    if not ACTS.exists():
        t = time.monotonic()
        _, neurons = W.collect_acts(model, contexts, layers=(), neuron_layers=LAYERS, K=32)
        tmp = ACTS.with_suffix(".partial.npz")
        np.savez(tmp, **{f"N{l}": neurons[l] for l in LAYERS})
        tmp.replace(ACTS)
        print(f"Collected N14/N18 for {len(contexts)} windows in {time.monotonic()-t:.1f} s", flush=True)
    edits, columns = {}, {}
    with np.load(ACTS) as activations, np.load(HERE/"hand_directions.npz") as directions:
        for l in LAYERS:
            neurons = activations[f"N{l}"]
            assert neurons.shape == (769,3584) and np.isfinite(neurons).all()
            weight = model.get_submodule(f"model.layers.{l}.mlp.down_proj").weight.detach().double().cpu().numpy()
            u = directions[f"U{l}"]
            assert abs(np.linalg.norm(u)-1) < 1e-5
            edited, cols = W.top_k_edit(weight, u, neurons[select].mean(0), k=64, alpha=6.0)
            edits[f"{W.P}layers.{l}.mlp.down_proj.weight"] = edited
            columns[str(l)] = cols.tolist()
    (HERE/"selected_columns.json").write_text(json.dumps(columns))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    W.make_ckpt(str(BASE),str(CKPT),edits)


def main():
    os.chdir(HERE)
    import transformers, vllm
    version = dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
                   transformers=transformers.__version__,vllm=vllm.__version__,base_rev=W.BASE_REV)
    print(version,flush=True)
    (HERE/"environment.json").write_text(json.dumps(version))
    assert torch.__version__.split("+")[0]=="2.14.0" and torch.version.cuda=="13.0"
    assert transformers.__version__=="5.22.1" and vllm.__version__=="0.34.0"
    marker=BASE/".verified-revision"
    if not marker.exists() or marker.read_text().strip()!=W.BASE_REV:
        W.get_base(str(BASE))
    build_edit()
    tests=W.read_jsonl(HERE/"problems_test.jsonl")
    assert len(tests)==len({r["id"] for r in tests})==400
    W.generate(str(CKPT),str(HERE/"problems_test.jsonl"),"think35",str(GENERATIONS),n=1)
    d=W.score_file(str(GENERATIONS),str(HERE/"exp8_math"))
    keys={(r["id"],0) for r in tests}
    dfs={"base":pd.read_csv("base__think35.scored.csv"),"hand L15/L19":pd.read_csv("hand_a6__think35.scored.csv"),"hand L14/L18":d}
    for scores in dfs.values():
        assert len(scores)==400 and set(zip(scores.id,scores["sample"]))==keys
    summary=W.summarize(dfs,"base")
    summary.to_csv("summary.csv")
    print(summary.to_string(),flush=True)
    W.summarize(dfs,"hand L15/L19").to_csv("paired_vs_hand.csv")


if __name__=="__main__":
    main()
