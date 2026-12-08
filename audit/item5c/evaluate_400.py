"""Evaluate the fixed 400 questions once revision 2 of the 5C gate passes."""
import json
import os
import time
from pathlib import Path

from validate import BASE, HERE, check_nodes, engine
from revised_gate import assess
import wsp_colab as wsp


def main():
    gate = json.loads((HERE / "gate_v2.json").read_text())
    if not gate["passed"] or gate != assess(HERE):
        raise RuntimeError("The revised gate must pass on these exact inputs")
    scale = float(os.environ["WSP5C_SCALE"])
    if scale not in (0.5, 0.75, 1.0) or Path(os.environ["WSP5C_DIR"]).resolve() != HERE:
        raise RuntimeError("Unexpected dose or bias directory")
    out = HERE if scale == 1 else HERE / f"dose_{scale:g}"
    evaluate(out, "constant")


def evaluate(out, condition):
    out.mkdir(exist_ok=True)
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    rows = wsp.read_jsonl(HERE / "problems_test.jsonl")
    assert len({r["id"] for r in rows}) == len(rows) == 400
    llm = engine()
    check_nodes()
    cfg = dict(wsp.PROTOCOLS["think35"])
    thinking = cfg.pop("thinking")
    sp = SamplingParams(n=1, seed=0, **cfg)
    tok = AutoTokenizer.from_pretrained(BASE)
    parts = out / f"{condition}_batches"
    parts.mkdir(exist_ok=True)
    all_rows = []
    for i in range(0, len(rows), 50):
        chunk = rows[i:i+50]
        part = parts / f"{i:03d}.jsonl"
        if not part.exists():
            start = time.monotonic()
            prompts = [wsp.prompt_text(tok, r["problem"], thinking) for r in chunk]
            results = llm.generate(prompts, sp, use_tqdm=False)
            batch = []
            for r, o in zip(chunk, results, strict=True):
                x, = o.outputs
                if x.finish_reason not in ("stop", "length"):
                    raise RuntimeError(f"Incomplete generation for {r['id']}")
                batch.append(dict(id=r["id"], source=r["source"], answer=r["answer"], sample=0, text=x.text,
                                  finish=x.finish_reason, n_tokens=len(x.token_ids)))
            wsp._write_jsonl(str(part), batch)
            print(f"{i+len(chunk)}/400, {sum(r['n_tokens'] for r in batch)} tokens in {time.monotonic()-start:.1f}s", flush=True)
        batch = wsp.read_jsonl(part)
        for q, r in zip(chunk, batch, strict=True):
            assert all(q[k] == r[k] for k in ("id", "source", "answer")) and r["sample"] == 0
            assert r["finish"] in ("stop", "length") and 0 < r["n_tokens"] <= cfg["max_tokens"]
        all_rows.extend(batch)
    path = out / f"{condition}__think35.jsonl"
    wsp._write_jsonl(str(path), all_rows)
    result = wsp.score_file(str(path), str(HERE / "exp8_math"))
    print(result[["correct", "cut", "n_tokens"]].mean().to_string())


if __name__ == "__main__":
    main()
