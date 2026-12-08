"""Generate two samples per IFEval prompt with the selected checkpoint."""
import argparse
import gzip
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "item5a/models/Qwen3.5-0.8B"
CKPT = HERE / "hand_a6"


def checkpoint(patch_dir=HERE, ckpt=CKPT):
    weights_path = next(BASE.glob("*.safetensors"))
    basis = json.loads((patch_dir / "hashes.json").read_text())
    ckpt.mkdir(exist_ok=True)
    for p in BASE.iterdir():
        if p.is_file() and p.suffix != ".safetensors" and not (ckpt / p.name).exists():
            (ckpt / p.name).symlink_to(p)
    dst = ckpt / weights_path.name
    if dst.exists():
        from safetensors import safe_open
        with safe_open(str(dst), framework="pt") as f:
            for name, (_, expected) in basis.items():
                bits = f.get_tensor(name).view(torch.int16).numpy()
                assert hashlib.sha256(bits.tobytes()).hexdigest() == expected
        return
    tensors = load_file(str(weights_path))
    with np.load(patch_dir / "patch.npz") as patch:
        for name, (old, new) in basis.items():
            l = int(name.split(".")[3])
            bits = tensors[name].view(torch.int16).numpy().view(np.uint16)
            assert hashlib.sha256(bits.tobytes()).hexdigest() == old
            bits[:, patch[f"cols{l}"]] = patch[f"bits{l}"]
            assert hashlib.sha256(bits.tobytes()).hexdigest() == new
    temp = dst.with_suffix(".partial")
    save_file(tensors, str(temp), metadata={"format": "pt"})
    temp.replace(dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=["hand_a6", "p50c", "base"], default="hand_a6")
    condition = parser.parse_args().condition
    out = HERE if condition == "hand_a6" else HERE.parent / f"ifeval_{condition}"
    out.mkdir(exist_ok=True)
    model = BASE
    if condition != "base":
        model = out / condition
        checkpoint(out, model)
    from wsp_colab import PROTOCOLS
    cfg = dict(PROTOCOLS["think35"])
    assert cfg.pop("thinking") and cfg.pop("max_tokens") == 32768
    rows = list(map(json.loads, (HERE / "input_data.jsonl").read_text().splitlines()))
    assert len({r["key"] for r in rows}) == len(rows) == 541
    tokenizer_path = HERE / "release_tokenizer"
    tok = AutoTokenizer.from_pretrained(tokenizer_path)
    llm = LLM(model=str(model), tokenizer=str(tokenizer_path), dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=34816,
              seed=0, language_model_only=True)
    params = SamplingParams(n=2, seed=0, max_tokens=32768, **cfg)
    for i in range(5):
        path = out / f"shard_{i}.jsonl.gz"
        if path.exists():
            continue
        items = rows[i::5]
        prompts = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                   add_generation_prompt=True, enable_thinking=True) for r in items]
        start = time.monotonic()
        ids = [{"prompt_token_ids": tok.encode(p, add_special_tokens=False)} for p in prompts]
        outs = llm.generate(ids, params, use_tqdm=False)
        ntok = 0
        with gzip.open(path.with_suffix(".partial"), "wt", compresslevel=3) as f:
            for r, o in zip(items, outs, strict=True):
                assert len(o.outputs) == 2 and {x.index for x in o.outputs} == {0, 1}
                for x in o.outputs:
                    assert x.finish_reason in ("stop", "length")
                    ntok += len(x.token_ids)
                    f.write(json.dumps(dict(id=f"ifeval_{r['key']}", sample=x.index, text=x.text,
                                            finish=x.finish_reason, n_tokens=len(x.token_ids))) + "\n")
        path.with_suffix(".partial").replace(path)
        print(f"Shard {i+1}/5 finished, prompts={len(items)}, tokens={ntok}, seconds={time.monotonic()-start:.1f}", flush=True)


if __name__ == "__main__":
    main()
